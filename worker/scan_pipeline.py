"""
Scan Pipeline cho Doc Forge AI Worker.

Ghép toàn bộ chuỗi xử lý một trang ảnh chụp từ camera:
  ảnh gốc
    -> DocumentScanner (DocumentCornerSegNet tự train: bắt 4 góc tờ giấy, nắn phẳng, xoay đúng chiều)
    -> ImagePreprocessor (deskew, denoise, Magic Color khử bóng / làm trắng nền)
    -> DocumentRestorationUNet (RestorationService: khôi phục chất lượng ảnh, làm trắng nền & rõ nét chữ)
    -> OCREngine (PaddleOCR + VietOCR + 5 mô hình PyTorch thống nhất tự train)
    -> rawLayoutJson

Dùng chung cho real_worker.py và scripts/evaluate_scanner.py.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from typing import Any, Callable

# Tắt MKLDNN & PIR API cho PaddlePaddle trên CPU Windows để không bị lỗi xung đột OneDnnContext
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_pir_api"] = "0"

import numpy as np

# Đảm bảo có thể import app.services.restoration_service từ thư mục gốc dự án
WORKER_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(WORKER_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if WORKER_DIR not in sys.path:
    sys.path.insert(0, WORKER_DIR)

from document_scanner import DocumentScanner, ScanGeometry, map_layout_to_original, rotate_image, rotation_matrix
from job_progress import parse_job_options, parse_scan_options
from ocr_engine import OCREngine
from preprocessor import ImagePreprocessor

LOG = logging.getLogger("scan_pipeline")


@dataclass
class PageScanResult:
    layout: dict  # toạ độ theo ảnh đã xử lý (restored_image)
    restored_image: np.ndarray  # ảnh đã nắn phẳng + khôi phục bằng U-Net, chính là ảnh đưa vào OCR
    geometry: ScanGeometry
    transform: np.ndarray  # 3x3: ảnh gốc -> restored_image

    def layout_in_original_coords(self) -> dict:
        """Bản sao layout với bbox ánh xạ về ảnh gốc (khi frontend chỉ có ảnh gốc)."""
        import copy
        return map_layout_to_original(copy.deepcopy(self.layout), self.transform, self.geometry.original_size)


class ScanPipeline:
    def __init__(
        self,
        ocr_engine: OCREngine | None = None,
        preprocessor: ImagePreprocessor | None = None,
        scanner: DocumentScanner | None = None,
        restoration_service: Any | None = None,
        enable_document_scan: bool = True,
        enable_restoration: bool = True,
    ):
        self.ocr_engine = ocr_engine or OCREngine(lang="vi")
        self.preprocessor = preprocessor or ImagePreprocessor()
        self.enable_document_scan = enable_document_scan
        self.enable_restoration = enable_restoration
        self.restoration_service = restoration_service

        if self.enable_restoration and self.restoration_service is None:
            try:
                from app.services.restoration_service import RestorationService
                self.restoration_service = RestorationService.get_instance()
            except Exception as exc:
                LOG.warning("Không nạp được RestorationService trong ScanPipeline: %s", exc)

        scorer = self.ocr_engine.score_orientation if self.ocr_engine.can_score_orientation else None
        self.scanner = scanner or DocumentScanner(orientation_scorer=scorer)

    def _ensure_restoration_service(self) -> Any | None:
        if self.restoration_service is None:
            try:
                from app.services.restoration_service import RestorationService
                self.restoration_service = RestorationService.get_instance()
            except Exception as exc:
                LOG.warning("Không nạp được RestorationService theo yêu cầu: %s", exc)
        return self.restoration_service

    @staticmethod
    def _build_stroke_preserved_ocr_input(
        pre_unet_bgr: np.ndarray,
        unet_restored_bgr: np.ndarray,
        preprocessor: ImagePreprocessor,
        precomputed_soft_norm: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        """
        Tạo ảnh đầu vào tối ưu cho OCREngine (PaddleOCR + VietOCR) khi bật khôi phục ảnh:
        - Tái sử dụng trực tiếp `(soft_norm, bg_safe)` đã tính ở bước khôi phục (bỏ tính trùng 100%, tiết kiệm 1.5-3s/ảnh).
        - Chỉ mượn tín hiệu nền trắng từ ảnh khôi phục tại vùng nền thực sự không chứa nét chữ
          (nhằm triệt tiêu watermark/thấu mực nhẹ mà không làm gãy hay bết chữ).
        """
        import cv2

        u_gray = cv2.cvtColor(unet_restored_bgr, cv2.COLOR_BGR2GRAY) if unet_restored_bgr.ndim == 3 else unet_restored_bgr
        h, w = u_gray.shape[:2]

        if (
            precomputed_soft_norm is not None
            and precomputed_soft_norm[0] is not None
            and precomputed_soft_norm[1] is not None
            and precomputed_soft_norm[0].shape[:2] == (h, w)
            and precomputed_soft_norm[1].shape[:2] == (h, w)
        ):
            soft_norm, bg_safe = precomputed_soft_norm
        else:
            soft_norm, bg_safe = preprocessor.soft_normalize_luma(pre_unet_bgr, mode="dilate")
        stroke_conf, local_drop, _ = preprocessor.compute_stroke_protection(soft_norm, h, w)

        u_f = u_gray.astype(np.float32)
        bg_only = (
            np.clip((0.025 - stroke_conf) / 0.025, 0.0, 1.0)
            * np.clip((6.0 - local_drop) / 6.0, 0.0, 1.0)
            * np.clip((soft_norm - 182.0) / 25.0, 0.0, 1.0)
            * np.clip((232.0 - soft_norm) / 18.0, 0.0, 1.0)
            * np.clip((u_f - 244.0) / 10.0, 0.0, 1.0)
        )
        soft_target = np.clip(soft_norm + 0.45 * np.maximum(0.0, u_f - soft_norm), 0.0, 252.0)
        ocr_gray_f = (1.0 - bg_only) * soft_norm + bg_only * soft_target
        # Trong vùng bóng tối (bg_safe < 155, vd đáy trang job15/job7/job9): `soft_norm` đã được NLM khử nhiễu hạt và giữ 1:1 độ mảnh nét chữ;
        # chỉ hòa trộn nhẹ 28% từ `u_f` và mượn nền trắng 255 của `u_f` tại vùng bẩn rìa (u_f >= 248) để DBNet & VietOCR nhìn thấy
        # nét chữ mảnh gọn sắc nét nhất trên nền trắng tinh 255!
        shadow_ocr_w = np.clip((155.0 - bg_safe) / 55.0, 0.0, 1.0)
        sh_blend = 0.72 * ocr_gray_f + 0.28 * u_f
        sh_blend = np.where((u_f >= 248.0) & (soft_norm >= 220.0), 255.0, sh_blend)
        ocr_gray_f = (1.0 - shadow_ocr_w) * ocr_gray_f + shadow_ocr_w * sh_blend
        ocr_gray = np.clip(ocr_gray_f, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(ocr_gray, cv2.COLOR_GRAY2BGR)

    def process_image(
        self,
        img: np.ndarray,
        page_number: int,
        options: dict | None = None,
        progress_cb: Callable[[str], None] | None = None,
    ) -> PageScanResult:
        def _notify(stage: str) -> None:
            if progress_cb is not None:
                try:
                    progress_cb(stage)
                except Exception as cb_exc:
                    LOG.debug("progress_cb(%s) lỗi: %s", stage, cb_exc)

        _notify("PREPROCESSING")
        h, w = img.shape[:2]
        if self.enable_document_scan:
            # Cắt & nắn phẳng tờ giấy thông minh:
            # - Tự động phát hiện 4 góc tờ giấy khi ảnh chụp có nền bàn tối / khung chụp rộng / giấy nghiêng
            #   (area_ratio ∈ [0.18..0.92] và vùng ngoài tứ giác thực sự tối hơn nền giấy), nới nhẹ +1.2% tránh cắt lẹm chữ.
            # - Giữ nguyên toàn khung nếu tờ giấy đã lấp kín khung camera (>92%) để không bao giờ cắt lẹm lề văn bản.
            import cv2 as _cv2

            warped_img = img
            warp_transform = np.eye(3, dtype=np.float64)
            method = "original"
            conf = 1.0
            corners_list = None

            try:
                corners, det_method, det_conf = self.scanner.detect_corners(img)
                if corners is not None:
                    quad_area = float(_cv2.contourArea(corners.astype(np.float32)))
                    area_ratio = quad_area / float(max(1, w * h))
                    # Chỉ cắt & nắn phối cảnh khi tờ giấy thực sự nằm gọn bên trong nền bàn rộng (0.16 <= area_ratio <= 0.84)
                    # Nếu trang giấy đã lấp gần đầy khung camera (> 84%, có >= 2 góc sát mép ảnh), giữ nguyên 100% khung
                    # để tuyệt đối KHÔNG cắt mất tiêu đề đầu trang hay số trang cuối trang đang nằm trong bóng tối!
                    near_border_corners = sum(
                        1
                        for cx_p, cy_p in corners
                        if cx_p <= w * 0.035 or cx_p >= w * 0.965 or cy_p <= h * 0.035 or cy_p >= h * 0.965
                    )
                    x_span = float(corners[:, 0].max() - corners[:, 0].min()) / float(max(1, w))
                    y_span = float(corners[:, 1].max() - corners[:, 1].min()) / float(max(1, h))
                    if 0.16 <= area_ratio <= 0.84 and near_border_corners <= 1 and x_span <= 0.92 and y_span <= 0.92:
                        gray_chk = _cv2.cvtColor(img, _cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
                        q_mask = np.zeros((h, w), dtype=np.uint8)
                        _cv2.fillConvexPoly(q_mask, np.round(corners).astype(np.int32), 255)
                        in_vals = gray_chk[q_mask > 0]
                        out_vals = gray_chk[q_mask == 0]
                        if in_vals.size > 100 and out_vals.size > 100:
                            in_med = float(np.median(in_vals))
                            out_med = float(np.median(out_vals))
                            if (in_med - out_med) >= 20.0 or (out_med < 118.0 and in_med >= 125.0):
                                # Nới nhẹ 1.8% ra ngoài tâm để tuyệt đối không cắt lẹm ký tự sát mép giấy
                                center_q = corners.mean(axis=0, keepdims=True)
                                expanded = center_q + (corners - center_q) * 1.018
                                expanded[:, 0] = np.clip(expanded[:, 0], 0.0, float(w - 1))
                                expanded[:, 1] = np.clip(expanded[:, 1], 0.0, float(h - 1))
                                warped_img, warp_transform = self.scanner.warp(img, expanded)
                                method = det_method
                                conf = det_conf if det_conf > 0 else 0.90
                                corners_list = expanded.tolist()
            except Exception as exc:
                LOG.warning("Lỗi khi phát hiện & cắt khung giấy: %s — giữ nguyên khung ảnh.", exc)

            rotation = self.scanner.orient(warped_img)
            if rotation:
                rh, rw = warped_img.shape[:2]
                warp_transform = rotation_matrix(rotation, rw, rh) @ warp_transform
                warped_img = rotate_image(warped_img, rotation)

            try:
                warped_img = self.preprocessor.dewarp_curved_page(warped_img)
            except Exception as exc:
                LOG.warning("Lỗi khi nắn phẳng trang cong 2D: %s", exc)

            try:
                # Wave 17: Khi bật U-Net v5.1, tuyệt đối truyền clean_dark_borders=False để KHÔNG đục mảng trắng
                # lên biên tối trước bước làm sáng (vốn làm hỏng fig_mask bảo vệ ảnh minh họa và tách rời viền sách đáy!).
                _pre_opts = options if isinstance(options, dict) else {}
                if "useUnet" in _pre_opts:
                    _pre_want_unet = bool(_pre_opts.get("useUnet"))
                elif str(_pre_opts.get("restoreMode") or "").strip().lower() in ("unet", "unet_v5_1", "unet_hybrid"):
                    _pre_want_unet = True
                else:
                    _pre_want_unet = bool(self.enable_restoration)
                warped_img = self.preprocessor.clean_handwriting_and_book_gutter(
                    warped_img, clean_dark_borders=(not _pre_want_unet)
                )
            except Exception as exc:
                LOG.warning("Lỗi khi lọc chữ viết tay / gáy sách: %s", exc)

            LOG.info(
                "  [ScanPipeline] method=%s conf=%.2f rotation=%d° (%dx%d -> %dx%d)",
                method, conf, rotation, w, h, warped_img.shape[1], warped_img.shape[0],
            )
            geometry = ScanGeometry(
                image=warped_img,
                transform=warp_transform,
                original_size=(w, h),
                method=method,
                detection_confidence=conf,
                corners=corners_list,
                rotation=rotation,
            )
        else:
            geometry = ScanGeometry(image=img, transform=np.eye(3), original_size=(w, h), method="disabled")

        _notify("RESTORING")
        opts_dict = options if isinstance(options, dict) else {}
        if "useUnet" in opts_dict:
            want_unet = bool(opts_dict.get("useUnet"))
        elif str(opts_dict.get("restoreMode") or "").strip().lower() in ("unet", "unet_v5_1", "unet_hybrid"):
            want_unet = True
        else:
            want_unet = bool(self.enable_restoration)

        if want_unet and self.restoration_service is None:
            self._ensure_restoration_service()

        use_unet = (
            want_unet
            and self.restoration_service is not None
            and getattr(self.restoration_service, "is_available", False)
        )
        actual_restoration_mode = "opencv_magic"

        if use_unet:
            # Khi có DocumentRestorationUNet v5.1: chỉ xoay thẳng hình học (deskew),
            # giữ nguyên phân bố pixel tự nhiên đưa vào U-Net v5.1
            if getattr(self.preprocessor, "enable_deskew", True):
                try:
                    restored, deskew_matrix = self.preprocessor.deskew_with_matrix(geometry.image)
                except Exception as exc:
                    LOG.warning("Lỗi khi deskew ảnh: %s", exc)
                    restored, deskew_matrix = geometry.image, np.eye(3, dtype=np.float64)
            else:
                restored, deskew_matrix = geometry.image, np.eye(3, dtype=np.float64)
            transform = deskew_matrix @ geometry.transform
            pre_unet_table_img = restored

            try:
                LOG.info("  -> Khôi phục & làm sạch ảnh bằng DocumentRestorationUNet...")
                restored_h, restored_w = restored.shape[:2]
                _rest_cache: dict = {}
                try:
                    unet_restored = self.restoration_service.restore_image_bgr(
                        restored,
                        tile_size=512,
                        overlap=64,
                        preserve_color=True,
                        max_side=None,
                        pre_cleaned=self.enable_document_scan,
                        force=True,
                        out_cache=_rest_cache,
                    )
                except TypeError:
                    unet_restored = self.restoration_service.restore_image_bgr(
                        restored,
                        tile_size=512,
                        overlap=64,
                        preserve_color=True,
                        max_side=None,
                        pre_cleaned=self.enable_document_scan,
                        force=True,
                    )
                if unet_restored.shape[:2] != (restored_h, restored_w):
                    import cv2
                    unet_restored = cv2.resize(
                        unet_restored,
                        (restored_w, restored_h),
                        interpolation=cv2.INTER_LANCZOS4,
                    )
                restored = unet_restored
                _cached_sn = (
                    (_rest_cache["soft_norm_raw"], _rest_cache["bg_safe"])
                    if ("soft_norm_raw" in _rest_cache and "bg_safe" in _rest_cache)
                    else None
                )
                ocr_input_img = self._build_stroke_preserved_ocr_input(
                    pre_unet_table_img, restored, self.preprocessor, precomputed_soft_norm=_cached_sn
                )
                actual_restoration_mode = "unet_v5_1"
            except Exception as exc:
                LOG.warning("  Cảnh báo: Khôi phục ảnh U-Net v5.1 gặp lỗi (%s), giữ nguyên ảnh camera tự nhiên cho OCR.", exc)
                restored, deskew_matrix = self.preprocessor.enhance(geometry.image)
                transform = deskew_matrix @ geometry.transform
                if max(pre_unet_table_img.shape[:2]) >= 900:
                    ocr_input_img = self._build_stroke_preserved_ocr_input(
                        pre_unet_table_img, restored, self.preprocessor
                    )
                else:
                    ocr_input_img = pre_unet_table_img
        else:
            # Tắt bilateralFilter + cắt ngưỡng cứng cho OCR: giữ trọn nét dấu thanh tiếng Việt sắc nét từ ảnh camera gốc
            import cv2
            restored, deskew_matrix = self.preprocessor.enhance(geometry.image)
            transform = deskew_matrix @ geometry.transform
            pre_unet_table_img = cv2.warpAffine(
                geometry.image,
                deskew_matrix[:2],
                (restored.shape[1], restored.shape[0]),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            if max(pre_unet_table_img.shape[:2]) >= 900:
                ocr_input_img = self._build_stroke_preserved_ocr_input(
                    pre_unet_table_img, restored, self.preprocessor
                )
            else:
                ocr_input_img = pre_unet_table_img

        _notify("OCR")
        layout = self.ocr_engine.process_image(
            ocr_input_img,
            page_number,
            table_ref_img=pre_unet_table_img,
            restored_img=restored,
        )
        scan_meta = geometry.to_metadata()
        scan_meta["restorationMode"] = actual_restoration_mode
        layout["scan"] = scan_meta

        return PageScanResult(layout=layout, restored_image=restored, geometry=geometry, transform=transform)

    def process_bytes(
        self,
        image_bytes: bytes,
        page_number: int,
        options: dict | None = None,
        progress_cb: Callable[[str], None] | None = None,
    ) -> PageScanResult:
        return self.process_image(
            self.preprocessor.decode_image(image_bytes),
            page_number,
            options=options,
            progress_cb=progress_cb,
        )
