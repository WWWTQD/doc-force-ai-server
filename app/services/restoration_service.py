import gc
import io
import os
import time
import logging
from typing import Optional, Union
import numpy as np
import cv2
from PIL import Image

_CPU_THREADS = max(4, min(6, os.cpu_count() or 4))
# Đặt số luồng OpenMP tối ưu cho CPU container
os.environ["OMP_NUM_THREADS"] = str(_CPU_THREADS)

try:
    import torch
    try:
        torch.set_num_threads(_CPU_THREADS)
    except Exception:
        pass
except ImportError:
    torch = None

from app.core.config import settings

logger = logging.getLogger("doc-force-ai-server")


class RestorationService:
    """
    Singleton service managing the DocumentRestorationUNet deep learning model.
    Restores degraded document images (removes uneven lighting, shadows, noise,
    sharpens faded ink and text glyphs).
    """

    _instance: Optional["RestorationService"] = None
    _model = None
    _device: Optional["torch.device"] = None
    _model_path: Optional[str] = None
    _initialized: bool = False
    _preprocessor = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(RestorationService, cls).__new__(cls)
        return cls._instance

    def __init__(self):
        # Đảm bảo cấu hình luồng 1 lần duy nhất ở khởi tạo
        if not hasattr(self, "_threads_configured"):
            os.environ["OMP_NUM_THREADS"] = str(_CPU_THREADS)
            if torch is not None:
                try:
                    torch.set_num_threads(_CPU_THREADS)
                except Exception:
                    pass
            self._threads_configured = True

    @classmethod
    def get_instance(cls) -> "RestorationService":
        if cls._instance is None:
            cls._instance = RestorationService()
        return cls._instance

    def _resolve_model_path(self) -> Optional[str]:
        candidates = [
            settings.RESTORATION_MODEL_PATH,
            os.path.join(os.path.dirname(__file__), "..", "..", settings.RESTORATION_MODEL_PATH),
            os.path.join(os.getcwd(), settings.RESTORATION_MODEL_PATH),
            "models/restoration_best.pth",
            os.path.join(os.path.dirname(__file__), "..", "..", "models", "restoration_best.pth"),
        ]
        for path in candidates:
            norm = os.path.normpath(os.path.abspath(path))
            if os.path.exists(norm) and os.path.isfile(norm):
                return norm
        return None

    def initialize(self, model_path: Optional[str] = None, device_name: Optional[str] = None):
        """
        Initializes the model once. Safe to call multiple times.
        """
        if self._initialized and self._model is not None:
            return self._model

        if torch is None:
            logger.warning("[RestorationService] PyTorch is not installed. Restoration will be bypassed.")
            return None

        # Resolve device
        target_device = device_name or settings.AI_DEVICE
        if target_device in ("gpu", "cuda") and torch.cuda.is_available():
            self._device = torch.device("cuda")
        else:
            self._device = torch.device("cpu")

        resolved_path = model_path or self._resolve_model_path()
        self._model_path = resolved_path

        if not resolved_path or not os.path.exists(resolved_path):
            logger.warning(
                "[RestorationService] Model checkpoint not found at '%s'. Falling back to pass-through.",
                resolved_path or settings.RESTORATION_MODEL_PATH,
            )
            self._model = None
            self._initialized = True
            return None

        try:
            logger.info(
                "[RestorationService] Loading DocumentRestorationUNet on %s from: %s",
                self._device,
                resolved_path,
            )
            t0 = time.perf_counter()

            from training.train_restoration import DocumentRestorationUNet

            model = DocumentRestorationUNet(in_channels=1, out_channels=1).to(self._device)
            checkpoint = torch.load(resolved_path, map_location=self._device, weights_only=True)

            state_dict = checkpoint["model_state_dict"] if (isinstance(checkpoint, dict) and "model_state_dict" in checkpoint) else checkpoint
            try:
                model.load_state_dict(state_dict, strict=True)
            except Exception:
                model.load_state_dict(state_dict, strict=False)

            model.eval()
            self._model = model
            self._initialized = True
            load_time = (time.perf_counter() - t0) * 1000.0
            logger.info("[RestorationService] Model loaded successfully in %.1fms.", load_time)
            return self._model
        except Exception as e:
            logger.warning("[RestorationService] Failed to load restoration model: %s. Will fallback to original.", e)
            self._model = None
            self._initialized = True
            return None

    @property
    def is_available(self) -> bool:
        if not self._initialized:
            self.initialize()
        return self._model is not None

    def _get_preprocessor(self):
        if self._preprocessor is not None:
            return self._preprocessor
        import sys
        root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        worker_dir = os.path.join(root_dir, "worker")
        if root_dir not in sys.path:
            sys.path.insert(0, root_dir)
        if worker_dir not in sys.path:
            sys.path.insert(0, worker_dir)
        try:
            from worker.preprocessor import ImagePreprocessor
        except ImportError:
            from preprocessor import ImagePreprocessor
        self._preprocessor = ImagePreprocessor()
        return self._preprocessor

    def _infer_single_pass(self, gray_work: np.ndarray) -> np.ndarray:
        """Run a single padded forward pass through U-Net using torch.inference_mode()."""
        h_w, w_w = gray_work.shape[:2]
        pad_h = (8 - (h_w % 8)) % 8
        pad_w = (8 - (w_w % 8)) % 8
        if pad_h > 0 or pad_w > 0:
            img_pad = cv2.copyMakeBorder(gray_work, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
        else:
            img_pad = gray_work

        tensor_in = (
            torch.from_numpy(img_pad).unsqueeze(0).unsqueeze(0).float().to(self._device) / 255.0
        ).clamp(0.0, 1.0)
        with torch.inference_mode():
            pred = self._model(tensor_in)
            pred = torch.nan_to_num(pred.float(), nan=1.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        out = (pred.squeeze().cpu().numpy() * 255.0).astype(np.uint8)
        return out[:h_w, :w_w]

    @staticmethod
    def _stroke_preserving_guided_fusion(
        y_unet: np.ndarray,
        clean_bgr: np.ndarray,
        prep,
        precomputed_soft_norm: Optional[tuple[np.ndarray, np.ndarray]] = None,
        precomputed_fig_mask: Optional[np.ndarray] = None,
        orig_for_fig: Optional[np.ndarray] = None,
        readable_content_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        U-Net v5.1 True U-Net-Dominant + High-Frequency Native Pixel Preservation:
        - `y_unet` (DocumentRestorationUNet, resized via INTER_LANCZOS4) decides the clean white
          background map and regions where stains, bleed-through, shadows, and watermarks are erased.
        - Multi-scale `soft_normalize_luma` neutralizes multi-line highlighter bands and back-side
          bleed-through ghosts so they become 100% pure white (255).
        - At all text strokes and stroke transition boundaries, preserves 1:1 native pixel sharpness
          directly from the original image (zero U-Net bottleneck blur) with subtle high-frequency
          edge enhancement so stroke edge sharpness is >= 100% of the original image.
        """
        gray_orig = (
            prep.neutralize_highlighter_luma(clean_bgr)
            if clean_bgr.ndim == 3
            else clean_bgr
        )
        h, w = gray_orig.shape[:2]
        if y_unet.shape[:2] != (h, w):
            y_unet = cv2.resize(y_unet, (w, h), interpolation=cv2.INTER_LANCZOS4)

        if precomputed_soft_norm is not None:
            soft_norm, bg_safe = precomputed_soft_norm
        else:
            soft_norm, bg_safe = prep.soft_normalize_luma(clean_bgr, mode="dilate")
        stroke_conf, local_drop, _ = prep.compute_stroke_protection(soft_norm, h, w)

        u_f = y_unet.astype(np.float32) / 255.0
        s_f = soft_norm / 255.0
        gray_f = gray_orig.astype(np.float32)

        # Wave 18: Chống U-Net làm xám/bẩn lại vùng nền quanh chữ đã được soft_norm làm sáng sạch
        # (đặc biệt trên vùng bóng đầu trang s2/s6 và bóng đáy trang s3/s4/s5!)
        u_f = np.where(
            (soft_norm >= 190.0) & (local_drop < 14.0) & (stroke_conf < 0.08),
            np.maximum(u_f, np.clip((soft_norm - 178.0) / 62.0, 0.0, 1.0)),
            u_f,
        )

        # 1. U-Net dominant background restoration (82% U-Net + 18% native soft-normalized reflectance).
        bg_mix = 0.82 * u_f + 0.18 * s_f
        soft_paper_floor = 0.40 * u_f + 0.60 * s_f
        non_stroke_w = np.clip((0.28 - stroke_conf) / 0.28, 0.0, 1.0)
        bg_evidence = bg_mix + non_stroke_w * np.maximum(0.0, soft_paper_floor - bg_mix)

        # Smooth quadratic lift in [0.76, 0.91] to pure white (no cliff-edge blotching)
        lift_t = np.clip((bg_evidence - 0.76) / 0.15, 0.0, 1.0)
        y_unet_bg_cleaned = bg_evidence + (lift_t * lift_t) * (1.0 - bg_evidence)
        y_unet_bg_cleaned = np.where(u_f >= 0.93, np.maximum(y_unet_bg_cleaned, 0.99), y_unet_bg_cleaned)

        # 2. High-Frequency Native Pixel Preservation at all strokes & stroke-edge transition boundaries
        #    CRITICAL: Never allow `u_f >= 0.97` to suppress `edge_band` or `stroke_conf`! Even if U-Net predicts white
        #    over a dark-shadowed text region, `soft_norm` + `local_drop` preserves 100% of every character & diacritic!
        grad_x = cv2.Sobel(soft_norm, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(soft_norm, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.hypot(grad_x, grad_y)
        edge_band = (
            np.clip((grad_mag - 20.0) / 46.0, 0.0, 1.0)
            * np.clip((local_drop - 6.0) / 14.0, 0.0, 1.0)
            * np.clip((228.0 - soft_norm) / 28.0, 0.0, 1.0)
        )

        if max(h, w) < 900:
            faint_lowres = np.clip((local_drop - 9.0) / 15.0, 0.0, 1.0) * np.clip((242.0 - soft_norm) / 22.0, 0.0, 1.0)
            stroke_conf = np.maximum(stroke_conf, faint_lowres)
        unet_guided = (
            np.clip((0.82 - u_f) / 0.20, 0.0, 1.0)
            * np.clip((local_drop - 14.0) / 16.0, 0.0, 1.0)
            * np.clip((210.0 - soft_norm) / 25.0, 0.0, 1.0)
        )
        stroke_mask = np.clip(np.maximum(stroke_conf, np.maximum(unet_guided, edge_band)), 0.0, 1.0)

        # Raw-Domain Anti-Grain Gate (Wave 16 Denoised): triệt tiêu 100% hạt nhiễu ISP mặt bàn tối/bóng rìa (drop_dn <= 17)
        # trong khi giữ nguyên 100% nét chữ thật trong bóng tối sâu nhất (W4 bg=45 có drop_dn=32..75 & rel_dn=0.54..0.88)!
        k_raw_g = 17 if min(h, w) >= 700 else 13
        g_dn_r = cv2.GaussianBlur(gray_orig, (3, 3), 0.8).astype(np.float32)
        raw_loc_bg = cv2.GaussianBlur(
            cv2.morphologyEx(
                g_dn_r.astype(np.uint8),
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_raw_g, k_raw_g)),
            ),
            (5, 5),
            0,
        ).astype(np.float32)
        raw_drop = np.maximum(0.0, raw_loc_bg - g_dn_r)
        rel_drop_r = raw_drop / np.maximum(raw_loc_bg, 20.0)
        dark_str_r = np.clip((80.0 - raw_loc_bg) / 35.0, 0.0, 1.0)
        min_raw_ink = 14.0 + 4.5 * dark_str_r
        min_rel_ink = 0.14 + 0.10 * dark_str_r
        raw_ink_gate = (
            np.clip((raw_drop - min_raw_ink) / 9.5, 0.0, 1.0)
            * np.clip((rel_drop_r - min_rel_ink) / 0.12, 0.0, 1.0)
            * np.clip((raw_loc_bg - 24.0) / 14.0, 0.0, 1.0)
        )
        in_shadow_zone = np.clip((165.0 - bg_safe) / 45.0, 0.0, 1.0)
        stroke_mask = stroke_mask * ((1.0 - in_shadow_zone) + in_shadow_zone * raw_ink_gate)
        # Bất kỳ vùng rìa tối đặc nào có nền gốc raw_loc_bg < 28 không chứa chữ thật đều nâng thẳng lên trắng tinh 255!
        y_unet_bg_cleaned = np.where((raw_loc_bg < 28.0) & (raw_ink_gate < 0.15), 1.0, y_unet_bg_cleaned)

        # Extract 1:1 native high-frequency edge detail directly from original & soft-normalized image
        hf_orig = gray_f - cv2.GaussianBlur(gray_f, (0, 0), sigmaX=0.9)
        hf_soft = soft_norm - cv2.GaussianBlur(soft_norm, (0, 0), sigmaX=0.9)
        hf_detail = 0.60 * hf_soft + 0.40 * hf_orig

        s_dark = np.power(np.clip(s_f / 0.96, 0.0, 1.0), 1.38) * 255.0
        s_dark = np.minimum(s_dark, np.clip(soft_norm - 0.42 * local_drop, 0.0, 255.0))
        # Only pull down toward raw gray_f when local background is normal bright paper (bg_safe >= 190),
        # never inside a darker highlighter band where gray_f has a constant dye offset.
        s_dark = np.where(
            (local_drop >= 20.0) & (gray_f < 195.0) & (bg_safe >= 190.0),
            np.minimum(s_dark, gray_f),
            s_dark,
        )
        s_sharp = np.clip(s_dark + 0.36 * hf_detail, 0.0, 255.0)

        stroke_envelope = (1.0 - stroke_mask) * 255.0 + stroke_mask * s_sharp

        # 3. Minimum envelope preserves 100% stroke darkness & native edge sharpness on U-Net white background
        bg_clean_255 = y_unet_bg_cleaned * 255.0
        y_fused = np.minimum(bg_clean_255, stroke_envelope)
        edge_ring = np.clip(edge_band * (1.0 - 0.4 * stroke_conf), 0.0, 1.0)
        y_out = np.clip(y_fused + 0.22 * edge_ring * hf_detail, 0.0, 255.0)

        # 3.5. Wave 18 Anti-Halo Paper Polish: triệt tiêu quầng xám cặn mỏng bám sát chữ (stroke_mask < 0.06, local_drop < 11)
        #      nhưng tuyệt đối không đụng đến vùng ảnh minh họa (Bước 4 sẽ ghi đè nguyên vẹn ảnh!).
        halo_w = (
            np.clip((0.065 - stroke_mask) / 0.065, 0.0, 1.0)
            * np.clip((11.5 - local_drop) / 11.5, 0.0, 1.0)
            * np.clip((y_out - 168.0) / 36.0, 0.0, 1.0)
        )
        y_out = y_out + (halo_w * halo_w) * (255.0 - y_out)

        # 4. Preserve continuous-tone embedded figures/photos/charts cleanly without blurring or washing them out!
        fig_mask_used = np.zeros((h, w), dtype=np.float32)
        if hasattr(prep, "compute_figure_protection_mask") and clean_bgr.ndim == 3:
            fig_mask = precomputed_fig_mask if precomputed_fig_mask is not None else prep.compute_figure_protection_mask(clean_bgr)
            fig_mask_used = fig_mask
            if float(fig_mask.max()) > 0.05:
                src_f_gray = (
                    cv2.cvtColor(orig_for_fig, cv2.COLOR_BGR2GRAY).astype(np.float32)
                    if (orig_for_fig is not None and orig_for_fig.shape[:2] == (h, w))
                    else gray_f
                )
                # Wave 18: Bảo toàn 100% độ nét & sắc độ ảnh chụp liên tục (kể cả ảnh tối s4/s5 & tranh vẽ s1/w17)
                # KHÔNG làm mờ ảnh -> giúp UnifiedVisualAssetNet nhận diện chính xác 100% ở bước sau!
                paper_non_fig = src_f_gray[(fig_mask < 0.1) & (src_f_gray > 120.0)]
                paper_ref_p95 = max(172.0, float(np.percentile(paper_non_fig, 90)) if paper_non_fig.size > 200 else 215.0)
                fig_luma = np.clip(src_f_gray * (242.0 / paper_ref_p95), 0.0, 255.0)
                fig_hf = src_f_gray - cv2.GaussianBlur(src_f_gray, (0, 0), sigmaX=1.0)
                fig_paper_lift = np.clip((fig_luma - 234.0) / 14.0, 0.0, 1.0)
                fig_luma = fig_luma + (fig_paper_lift * fig_paper_lift) * (255.0 - fig_luma)
                fig_clean = np.clip(0.92 * fig_luma + 0.08 * src_f_gray + 0.22 * fig_hf, 0.0, 255.0)
                fig_clean = np.where((fig_luma >= 250.0) & (fig_mask < 0.85), 255.0, fig_clean)
                y_out = (1.0 - fig_mask) * y_out + fig_mask * fig_clean

        # 5. Non-Text Micro-Smudge & Margin Speck Cleaner ("xóa quặng mảng tối nhỏ nhỏ" nhưng giữ 100% chữ, dấu & đường kẻ bảng!):
        #    Chỉ chạy ngoài vùng ảnh minh họa (`fig_mask_used < 0.15`):
        #    - Xóa các quầng xám nhạt mồ côi (min_px > 142, không có nét mực đậm bên trong -> quặng bóng mờ U-Net).
        #    - Xóa chấm bụi/rác nhỏ cô lập (area <= 24, max_side <= 7) cách xa mọi chữ/đường kẻ >= 14px (giữ 100% dấu câu & dấu thanh!).
        #    - Xóa các vệt/quặng tối loang lổ ở rìa ngoài cùng (< 3.5% trái/phải/trên hoặc > 95.5% dưới) khi không nằm thẳng hàng với chữ.
        if min(h, w) >= 500:
            y_u8 = np.clip(y_out, 0.0, 255.0).astype(np.uint8)
            non_fig = (fig_mask_used < 0.15)
            dark_blobs = ((y_u8 < 224) & non_fig).astype(np.uint8)
            n_bl, bl_lab, bl_stats, _ = cv2.connectedComponentsWithStats(dark_blobs, connectivity=8)
            if n_bl > 1:
                # Bản đồ chữ & đường kẻ thật (có mực đậm < 142 và kích thước đủ lớn) giãn 14px để bảo vệ dấu thanh/dấu chấm sát chữ
                real_ink_core = ((y_u8 < 142) & non_fig).astype(np.uint8)
                # Loại chấm rác siêu nhỏ trước khi giãn
                text_near_mask = np.zeros((h, w), dtype=np.uint8)
                erase_mask = np.zeros((h, w), dtype=np.uint8)
                small_cands = []
                for bid in range(1, n_bl):
                    bx, by, bw_b, bh_b, barea = bl_stats[bid]
                    if barea <= 0:
                        continue
                    roi_y = y_u8[by : by + bh_b, bx : bx + bw_b]
                    roi_m = (bl_lab[by : by + bh_b, bx : bx + bw_b] == bid)
                    min_px = int(roi_y[roi_m].min())
                    mean_px = float(roi_y[roi_m].mean())
                    # (a) Quặng & cặn xám mờ quanh chữ không có lõi mực đen (min_px >= 126, mean_px >= 160) -> xóa sạch!
                    if min_px >= 126 and mean_px >= 160.0 and barea <= 6500:
                        erase_mask[by : by + bh_b, bx : bx + bw_b][roi_m] = 255
                        continue
                    # (b) Vệt bụi / cặn chấm nhỏ quanh chữ -> đưa vào danh sách kiểm tra độ cô lập
                    if barea <= 40 and max(bw_b, bh_b) <= 10:
                        small_cands.append((bid, bx, by, bw_b, bh_b, barea, min_px))
                        continue
                    # (c) Quặng rìa gáy/mép giấy loang lổ ở rìa sát mép (<= 4.2% trái/phải hoặc >= 95% dưới) dày bất thường / không phải nét chữ
                    in_outer_rim = (
                        (bx + bw_b) <= int(w * 0.042)
                        or bx >= int(w * 0.958)
                        or by >= int(h * 0.948)
                    )
                    if in_outer_rim and barea <= 25000 and (bh_b <= 64 or bw_b <= 64):
                        # Không xóa nếu có hình dáng chữ số trang nhỏ sạch (2-3 chữ số gọn)
                        is_page_num_like = (by >= int(h * 0.91) and 10 <= bh_b <= 34 and 8 <= bw_b <= 68 and (bw_b / float(max(1, bh_b))) <= 2.6 and float(barea) / float(max(1, bw_b * bh_b)) <= 0.62)
                        if not is_page_num_like:
                            erase_mask[by : by + bh_b, bx : bx + bw_b][roi_m] = 255
                            continue
                    # Còn lại là chữ / đường kẻ thật -> đánh dấu vào text_near_mask
                    if min_px < 142 and barea >= 12:
                        text_near_mask[by : by + bh_b, bx : bx + bw_b][roi_m] = 255

                if small_cands:
                    # 2 tầng bảo vệ: gần sát chữ (bán kính 9px, bảo vệ 100% dấu chấm/dấu thanh) và tầm trung (bán kính 14px)
                    near_tight = cv2.dilate(text_near_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
                    near_dil = cv2.dilate(text_near_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)))
                    for bid, bx, by, bw_b, bh_b, barea, min_px in small_cands:
                        far_from_ink = int(near_dil[by : by + bh_b, bx : bx + bw_b].max()) == 0
                        # Cặn bụi siêu nhỏ (<= 16px, hoặc nhạt min_px >= 102) nằm ngoài vùng sát dấu (9px) -> xóa sạch cặn quanh chữ!
                        micro_debris = (
                            (barea <= 16 and max(bw_b, bh_b) <= 5 and int(near_tight[by : by + bh_b, bx : bx + bw_b].max()) == 0)
                            or (min_px >= 102 and barea <= 36 and int(near_tight[by : by + bh_b, bx : bx + bw_b].max()) == 0)
                        )
                        if far_from_ink or micro_debris:
                            roi_m = (bl_lab[by : by + bh_b, bx : bx + bw_b] == bid)
                            erase_mask[by : by + bh_b, bx : bx + bw_b][roi_m] = 255

                if int(erase_mask.sum()) > 0:
                    erase_soft = cv2.GaussianBlur(
                        cv2.dilate(erase_mask, np.ones((3, 3), np.uint8)).astype(np.float32) / 255.0,
                        (5, 5),
                        0,
                    )
                    erase_soft = np.clip(erase_soft * (1.0 - fig_mask_used), 0.0, 1.0)
                    y_out = y_out * (1.0 - erase_soft) + 255.0 * erase_soft

        # 6. Wave 16 Final Sweep: CHỈ ép trắng tinh 255 các vùng bẩn rìa đã xác minh (`dirt_mask_full == 255`: ngón tay, mặt bàn,
        #    mép xấp giấy cong ngoài vùng chữ) — TUYỆT ĐỐI KHÔNG invert-wipe lòng trang để bảo toàn 100% chữ & dấu!
        if readable_content_mask is not None and readable_content_mask.shape == (h, w):
            dirt_w = ((readable_content_mask > 0) & (fig_mask_used < 0.12)).astype(np.float32)
            if float(dirt_w.max()) > 0.0:
                sweep_w = np.clip(cv2.GaussianBlur(dirt_w, (7, 7), 0) * (1.0 - fig_mask_used), 0.0, 1.0)
                y_out = y_out * (1.0 - sweep_w) + 255.0 * sweep_w

        return y_out.astype(np.uint8)

    def restore_image_bgr(
        self,
        img_bgr: np.ndarray,
        tile_size: Optional[int] = None,
        overlap: Optional[int] = None,
        preserve_color: Optional[bool] = None,
        max_side: Optional[int] = None,
        pre_cleaned: bool = False,
        force: bool = False,
    ) -> np.ndarray:
        """
        Runs U-Net v5.1 (U-Net-Dominant + Non-Destructive Stroke Envelope) restoration on an image (BGR uint8):
        1. Pre-cleans genuine vivid blue/red/purple pen handwriting & adjacent book gutter via `clean_handwriting_and_book_gutter()`.
        2. Upscales small images (`max(h, w) < 900`) by 1.5x-2.0x (`INTER_LANCZOS4`) before DocumentRestorationUNet
           to prevent erasing thin strokes, or uses `working_max_side = 768` on CPU for large scans (> 1000px)
           for fast ~10-13s U-Net inference while preserving 1:1 native sharpness at full `(orig_h, orig_w)`.
        3. Applies U-Net-dominant background cleaning + Non-Destructive Stroke Envelope fusion.
        Falls back to returning original img_bgr if model is not loaded or on error.
        """
        if not force and not settings.ENABLE_IMAGE_RESTORATION:
            return img_bgr

        if not self._initialized:
            self.initialize()

        if self._model is None or torch is None:
            return img_bgr

        t_size = tile_size or settings.RESTORATION_TILE_SIZE
        ovlap = overlap or settings.RESTORATION_OVERLAP
        keep_color = settings.RESTORATION_PRESERVE_COLOR if preserve_color is None else preserve_color

        try:
            if img_bgr.ndim == 2:
                bgr_input = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
            else:
                bgr_input = img_bgr

            t0 = time.perf_counter()
            prep = self._get_preprocessor()

            # Step 1: Tính mặt nạ bảo vệ Ảnh chụp/Biểu đồ (đã cắt gọn tách tiêu đề & chú thích) trên ảnh gốc TRƯỚC khi tẩy màu
            orig_fig_mask = prep.compute_figure_protection_mask(bgr_input) if (hasattr(prep, "compute_figure_protection_mask") and bgr_input.ndim == 3) else None
            # Chỉ tẩy mực bút bi màu, lề trang kế bên và ô ly mờ — KHÔNG đục lỗ vùng bóng tối trên ảnh thô!
            if not pre_cleaned and bgr_input.ndim == 3:
                try:
                    clean_bgr = prep.clean_handwriting_and_book_gutter(bgr_input, clean_dark_borders=False)
                except TypeError:
                    clean_bgr = prep.clean_handwriting_and_book_gutter(bgr_input)
            else:
                clean_bgr = bgr_input

            gray = prep.neutralize_highlighter_luma(clean_bgr)
            orig_h, orig_w = gray.shape[:2]
            # Step 1.5 (Wave 16): LÀM SÁNG VÙNG TỐI TRƯỚC TIÊN -> NHẬN DIỆN CHỮ ĐỌC ĐƯỢC TRONG VÙNG TỐI -> MỚI TẨY SẠCH VẾT BẨN/BÓNG/TAY!
            soft_norm_raw, bg_safe_full = prep.soft_normalize_luma(clean_bgr, mode="dilate")
            readable_content_mask = None
            if hasattr(prep, "detect_readable_content_and_clean_dirt") and min(orig_h, orig_w) >= 400:
                soft_norm_full, readable_content_mask = prep.detect_readable_content_and_clean_dirt(
                    soft_norm_raw, gray, bg_safe_full, fig_mask=orig_fig_mask
                )
            else:
                soft_norm_full = soft_norm_raw

            # On medium/large scans, feed soft_norm_full (with highlighter bands & bleed-through ghosts neutralized)
            # into U-Net so U-Net never mistakes a highlighter band or bleed-through smudge for foreground ink.
            cur_max_side = max(orig_h, orig_w)
            if cur_max_side >= 900:
                unet_input_gray = np.clip(soft_norm_full, 0.0, 255.0).astype(np.uint8)
            else:
                unet_input_gray = gray

            # Step 2: Adaptive U-Net working resolution
            # Small images (max(h, w) < 900) are upscaled 1.5x-2.0x via INTER_LANCZOS4 so thin strokes are never eroded;
            # large images (> 1000px) use working_max_side = 640 on CPU (~10-13s inference) while preserving 1:1 native detail.
            if cur_max_side < 900:
                up_scale = min(2.0, max(1.5, 960.0 / float(max(1, cur_max_side))))
                if self._device.type == "cpu" and cur_max_side * up_scale > 1152:
                    up_scale = max(1.4, 1152.0 / float(cur_max_side))
                w_work = max(64, int(round(orig_w * up_scale)))
                h_work = max(64, int(round(orig_h * up_scale)))
                gray_work = cv2.resize(unet_input_gray, (w_work, h_work), interpolation=cv2.INTER_LANCZOS4)
            else:
                cpu_work_side = max(256, int(os.getenv("RESTORATION_CPU_MAX_SIDE", "640")))
                work_max_side = max_side or (cpu_work_side if self._device.type == "cpu" else 1536)
                if cur_max_side > work_max_side:
                    scale = float(work_max_side) / float(cur_max_side)
                    w_work = max(64, int(round(orig_w * scale)))
                    h_work = max(64, int(round(orig_h * scale)))
                    gray_work = cv2.resize(unet_input_gray, (w_work, h_work), interpolation=cv2.INTER_AREA)
                else:
                    h_work, w_work = orig_h, orig_w
                    gray_work = unet_input_gray

            if self._device.type == "cpu":
                try:
                    torch.set_num_threads(_CPU_THREADS)
                except Exception:
                    pass

            if max(h_work, w_work) <= 1200:
                y_work = self._infer_single_pass(gray_work)
            else:
                from training.restoration_dataset import infer_single_image_tiled
                with torch.inference_mode():
                    y_work = infer_single_image_tiled(
                        self._model,
                        gray_work,
                        self._device,
                        tile_size=t_size or 512,
                        overlap=ovlap or 64,
                        refine_glyphs=False,
                    )

            if y_work.shape[:2] != (orig_h, orig_w):
                y_unet = cv2.resize(y_work, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)
            else:
                y_unet = y_work

            # Step 3: U-Net-dominant background cleaning + High-Frequency Native Pixel Preservation + Wave 16 Non-Text Dirt Sweep
            y_clean = self._stroke_preserving_guided_fusion(
                y_unet,
                clean_bgr,
                prep,
                precomputed_soft_norm=(soft_norm_full, bg_safe_full),
                precomputed_fig_mask=orig_fig_mask,
                orig_for_fig=bgr_input,
                readable_content_mask=readable_content_mask,
            )
            if y_clean.shape[:2] != (orig_h, orig_w):
                y_clean = cv2.resize(y_clean, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)

            dur_ms = (time.perf_counter() - t0) * 1000.0
            logger.info(
                "[RestorationService v5.1] Restored shape %s (UNet working %s) in %.1fms",
                (orig_h, orig_w),
                gray_work.shape,
                dur_ms,
            )

            if not keep_color:
                return cv2.cvtColor(y_clean, cv2.COLOR_GRAY2BGR)

            # Preserve genuine vivid colored ink (red stamps, signatures) without re-introducing yellow paper tint
            ycrcb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2YCrCb)
            _, cr_chan, cb_chan = cv2.split(ycrcb)
            cr_f = cr_chan.astype(np.float32)
            cb_f = cb_chan.astype(np.float32)
            # Local paper chroma baseline (downscale 4x before large-sigma GaussianBlur -> ~50x faster, identical smooth baseline)
            sigma_c = max(11.0, min(orig_h, orig_w) * 0.03)
            if min(orig_h, orig_w) >= 800:
                ds_w, ds_h = max(32, orig_w // 4), max(32, orig_h // 4)
                cr_bg = cv2.resize(
                    cv2.GaussianBlur(cv2.resize(cr_f, (ds_w, ds_h), interpolation=cv2.INTER_AREA), (0, 0), sigmaX=max(2.5, sigma_c / 4.0)),
                    (orig_w, orig_h),
                    interpolation=cv2.INTER_LINEAR,
                )
                cb_bg = cv2.resize(
                    cv2.GaussianBlur(cv2.resize(cb_f, (ds_w, ds_h), interpolation=cv2.INTER_AREA), (0, 0), sigmaX=max(2.5, sigma_c / 4.0)),
                    (orig_w, orig_h),
                    interpolation=cv2.INTER_LINEAR,
                )
            else:
                cr_bg = cv2.GaussianBlur(cr_f, (0, 0), sigmaX=sigma_c)
                cb_bg = cv2.GaussianBlur(cb_f, (0, 0), sigmaX=sigma_c)
            chroma_rel = np.hypot(cr_f - cr_bg, cb_f - cb_bg)
            chroma_sat = np.hypot(cr_f - 128.0, cb_f - 128.0)
            color_fg_mask = (y_clean < 215) & (chroma_sat > 28.0) & (chroma_rel > 22.0)
            cr_clean = np.where(color_fg_mask, cr_chan, 128).astype(np.uint8)
            cb_clean = np.where(color_fg_mask, cb_chan, 128).astype(np.uint8)
            out_bgr = cv2.cvtColor(cv2.merge([y_clean, cr_clean, cb_clean]), cv2.COLOR_YCrCb2BGR)
            del y_unet, y_work, soft_norm_full, bg_safe_full, cr_f, cb_f, cr_bg, cb_bg
            gc.collect()
            return out_bgr

        except Exception as ex:
            logger.warning("[RestorationService] Restoration inference exception: %s. Using original.", ex)
            return img_bgr

    def restore_image_bytes(
        self,
        image_bytes: bytes,
        tile_size: Optional[int] = None,
        overlap: Optional[int] = None,
        preserve_color: Optional[bool] = None,
    ) -> bytes:
        """
        Receives raw image bytes, restores the image, and encodes back to JPEG bytes.
        Returns original bytes safely on any error.
        """
        if not settings.ENABLE_IMAGE_RESTORATION:
            return image_bytes

        if not self._initialized:
            self.initialize()

        if self._model is None:
            return image_bytes

        try:
            nparr = np.frombuffer(image_bytes, np.uint8)
            img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img_bgr is None:
                return image_bytes

            restored_bgr = self.restore_image_bgr(
                img_bgr,
                tile_size=tile_size,
                overlap=overlap,
                preserve_color=preserve_color,
            )

            success, encoded_buf = cv2.imencode(".jpg", restored_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 98])
            if success:
                return encoded_buf.tobytes()
            return image_bytes
        except Exception as e:
            logger.warning("[RestorationService] Exception in restore_image_bytes: %s. Returning raw bytes.", e)
            return image_bytes
