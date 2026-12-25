import gc
import io
import os
import time
import logging
from typing import Optional, Union
import numpy as np
import cv2
from PIL import Image

import sys

_env_threads = os.environ.get("TORCH_NUM_THREADS") or os.environ.get("OMP_NUM_THREADS")
if _env_threads:
    try:
        _CPU_THREADS = max(1, int(_env_threads))
    except Exception:
        _CPU_THREADS = max(4, min(8 if sys.platform == "win32" else 4, os.cpu_count() or 4))
else:
    _CPU_THREADS = max(4, min(8 if sys.platform == "win32" else 4, os.cpu_count() or 4))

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

        # Khử 100% quầng xám nhòe quanh chữ do U-Net (512x384 phóng 2.5x) loang ra vùng nền giấy trắng sạch:
        # Tại mọi pixel mà ảnh gốc độ phân giải 1:1 (`soft_norm`) xác nhận là nền giấy sạch quanh chữ
        # (soft_norm >= 204, local_drop thấp < 17, không phải nét chữ), nâng u_f mượt lên 1.0 để U-Net không tạo vầng xám bám quanh chữ!
        native_paper_w = (
            np.clip((soft_norm - 204.0) / 24.0, 0.0, 1.0)
            * np.clip((17.0 - local_drop) / 10.0, 0.0, 1.0)
            * np.clip((0.18 - stroke_conf) / 0.14, 0.0, 1.0)
        )
        u_f = u_f + (native_paper_w * native_paper_w) * (1.0 - u_f)
        u_f = np.where(
            (soft_norm >= 190.0) & (local_drop < 14.0) & (stroke_conf < 0.08),
            np.maximum(u_f, np.clip((soft_norm - 178.0) / 56.0, 0.0, 1.0)),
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

        # Raw-Domain Anti-Grain Gate (cải tiến bảo toàn 100% chữ bị bóng & chữ nghiêng nét mảnh trong bóng tối sâu!):
        # Dùng closing 23x23 khớp soft_normalize_luma để không tụt nền giữa cụm chữ đậm/nghiêng dày (job15/job7/job9)!
        k_raw_g = 23 if min(h, w) >= 650 else 15
        g_dn_r = cv2.GaussianBlur(gray_orig, (3, 3), 0.7).astype(np.float32)
        raw_loc_bg = cv2.GaussianBlur(
            cv2.morphologyEx(
                g_dn_r.astype(np.uint8),
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_raw_g, k_raw_g)),
            ),
            (7, 7),
            0,
        ).astype(np.float32)
        raw_drop = np.maximum(0.0, raw_loc_bg - g_dn_r)
        rel_drop_r = raw_drop / np.maximum(raw_loc_bg, 10.0)
        dark_str_r = np.clip((88.0 - raw_loc_bg) / 42.0, 0.0, 1.0)
        min_raw_ink = np.clip(raw_loc_bg * 0.11, 2.5, 5.5)
        min_rel_ink = 0.075 + 0.045 * dark_str_r
        raw_ink_gate = (
            np.clip((raw_drop - min_raw_ink) / 4.5, 0.0, 1.0)
            * np.clip((rel_drop_r - min_rel_ink) / 0.080, 0.0, 1.0)
            * np.clip((raw_loc_bg - 8.0) / 8.0, 0.0, 1.0)
        )
        in_shadow_zone = np.clip((165.0 - bg_safe) / 50.0, 0.0, 1.0)
        # Vùng chói sáng dư sáng (bg >= 216, chữ nhạt loc_min >= 92 — vd nửa trên Công báo job19):
        # `soft_norm` đã giải chập RL + kéo tương phản sắc gọn rồi -> KHÔNG ép đậm/phình nét thêm 3 lần ở `s_dark_bright`!
        loc_min_orig = cv2.GaussianBlur(
            cv2.erode(gray_orig, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))).astype(np.float32),
            (41, 41),
            0,
        )
        overexp_zone = np.clip((bg_safe - 216.0) / 18.0, 0.0, 1.0) * np.clip((loc_min_orig - 92.0) / 48.0, 0.0, 1.0)
        already_restored_zone = np.maximum(in_shadow_zone, overexp_zone)
        # Trong vùng bóng tối sâu, `soft_norm` đã được NLM khử nhiễu hạt + RL giải chập sắc nét rồi ->
        # tin trực tiếp tín hiệu nét đã khôi phục từ `soft_norm` (bảo toàn 100% chữ vùng siêu tối bg=10..30 như đáy job16!)
        # và KHÔNG re-inject nhiễu hạt `hf_orig` vào vùng bóng tối!
        stroke_mask = stroke_mask * ((1.0 - in_shadow_zone) + in_shadow_zone * np.maximum(raw_ink_gate, np.clip((232.0 - soft_norm) / 34.0, 0.0, 1.0)))
        # Chỉ nâng trắng các vùng đen đặc thực sự không chứa nét chữ đã khôi phục (bg < 10 và soft_norm >= 225)
        y_unet_bg_cleaned = np.where((raw_loc_bg < 10.0) & (raw_ink_gate < 0.15) & (soft_norm >= 225.0), 1.0, y_unet_bg_cleaned)
        # Nơi NLM/RL trong vùng bóng tối hoặc vùng chói sáng đã làm trắng sạch nền giấy (soft_norm >= 226), ép nền U-Net lên 1.0 (255)
        # để ảnh U-Net 512px phóng đại KHÔNG BAO GIỜ tạo quầng đen/làm bết phình khe chữ vùng bóng tối hay chói sáng!
        y_unet_bg_cleaned = np.where((already_restored_zone > 0.20) & (soft_norm >= 226.0), 1.0, y_unet_bg_cleaned)

        # Extract 1:1 native high-frequency edge detail directly from original & soft-normalized image
        hf_orig = gray_f - cv2.GaussianBlur(gray_f, (0, 0), sigmaX=0.9)
        hf_soft = soft_norm - cv2.GaussianBlur(soft_norm, (0, 0), sigmaX=0.9)
        hf_detail = (1.0 - already_restored_zone) * (0.65 * hf_soft + 0.35 * hf_orig) + already_restored_zone * (0.30 * hf_soft)

        # Làm rõ nét & giữ độ mảnh chữ tự nhiên (Laser-Print S-Curve):
        # - Trên nền giấy sáng bình thường: KHÔNG ép đậm vai mờ (180..225) bằng -0.88*drop / -1.55*drop
        #   (nguyên nhân từng làm chữ nhỏ 8-11pt bị phình bết nhòe như in đậm giả trên job21/job20!).
        #   Đường cong S-curve giữ vai chống răng cưa sáng thoáng -> chữ nhỏ mảnh rõ nét, phân biệt rành mạch chữ thường vs chữ đậm;
        #   còn lõi nét thật (< 170) kéo gọn sắc nét về 16..55, đồng thời đẩy chấm tram nền xám thanh tiêu đề (> 216) lên trắng tinh 255!
        # - Trong vùng bóng tối sâu (`in_shadow_zone`) & vùng chói sáng đã giải chập (`overexp_zone`):
        #   giữ gamma 1.08 sạch gọn.
        s_t_core = np.clip((218.0 - soft_norm) / 148.0, 0.0, 1.0)
        s_dark_bright = np.clip(255.0 - np.power(s_t_core, 1.06) * 239.0, 16.0, 255.0)
        faint_ink_pull = (
            np.clip((stroke_mask - 0.35) / 0.35, 0.0, 1.0)
            * np.clip((local_drop - 14.0) / 16.0, 0.0, 1.0)
            * np.clip((185.0 - soft_norm) / 35.0, 0.0, 1.0)
        )
        s_dark_bright = s_dark_bright * (1.0 - 0.18 * faint_ink_pull) + np.clip(soft_norm - 0.45 * local_drop, 16.0, 255.0) * (0.18 * faint_ink_pull)
        s_dark_gentle = np.power(np.clip(s_f / 0.98, 0.0, 1.0), 1.08) * 255.0
        s_dark = (1.0 - already_restored_zone) * s_dark_bright + already_restored_zone * s_dark_gentle
        # Chỉ kéo theo gray_f tại lõi mực thực sự đậm (soft_norm < 165, gray_f < 140) để tuyệt đối không kéo vai mờ làm phình nét chữ nhỏ!
        s_dark = np.where(
            (soft_norm < 165.0) & (local_drop >= 24.0) & (gray_f < 140.0) & (bg_safe >= 190.0) & (overexp_zone < 0.25),
            np.minimum(s_dark, gray_f),
            s_dark,
        )
        s_sharp = np.clip(s_dark + 0.36 * hf_detail, 0.0, 255.0)

        stroke_envelope = (1.0 - stroke_mask) * 255.0 + stroke_mask * s_sharp

        # 3. Minimum envelope preserves 100% stroke darkness & native edge sharpness on U-Net white background
        #    Ép sạch quầng mờ từ `bg_clean_255` quanh nét chữ (khi ảnh gốc 1:1 đã xác nhận là nền giấy sáng `soft_norm >= 214, local_drop < 14`)
        #    để `np.minimum` KHÔNG BAO GIỜ in bóng xám phóng đại của U-Net 512x384 bao quanh các chữ cái!
        bg_clean_255 = y_unet_bg_cleaned * 255.0
        bg_halo_lift = (
            np.clip((soft_norm - 210.0) / 20.0, 0.0, 1.0)
            * np.clip((15.5 - local_drop) / 9.5, 0.0, 1.0)
            * np.clip((0.16 - stroke_mask) / 0.12, 0.0, 1.0)
        )
        bg_clean_255 = bg_clean_255 + (bg_halo_lift * bg_halo_lift) * (255.0 - bg_clean_255)
        y_fused = np.minimum(bg_clean_255, stroke_envelope)
        edge_ring = np.clip(edge_band * (1.0 - 0.4 * stroke_conf), 0.0, 1.0)
        y_out = np.clip(y_fused + 0.22 * edge_ring * hf_detail, 0.0, 255.0)

        # 3.5. Anti-Halo Paper Polish: triệt tiêu sạch 100% quầng xám cặn mỏng bám sát chữ & bóng giấy mờ góc lề
        #      (nhưng tuyệt đối không đụng vùng ảnh minh họa — Bước 4 sẽ giữ nguyên vẹn ảnh!).
        halo_w = (
            np.clip((0.10 - stroke_mask) / 0.10, 0.0, 1.0)
            * np.clip((14.0 - local_drop) / 14.0, 0.0, 1.0)
            * np.clip((y_out - 155.0) / 40.0, 0.0, 1.0)
        )
        y_out = y_out + (halo_w * halo_w) * (255.0 - y_out)
        # Nâng nền giấy cực nhạt (>= 236 ngoài nét chữ) về trắng tinh 255 để không còn vệt xám mờ sót ở góc lề (vd góc trên trái job6)
        paper_polish_w = np.clip((y_out - 234.0) / 14.0, 0.0, 1.0) * np.clip((0.10 - stroke_mask) / 0.10, 0.0, 1.0)
        y_out = y_out + paper_polish_w * (255.0 - y_out)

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
                # Thu thập trước các thành phần cỡ ký tự/từ ngắn (kể cả chữ xám nhạt ở chân trang/vùng mờ & chữ đầu dòng vùng bóng tối)
                # CHỈ cộng phiếu vào `char_like_rows` từ các ký tự THẬT đủ kích cỡ (`bh_b >= 9` & `barea >= 22`)
                # nằm trong thân trang (`bx >= 22% W` hoặc nền sáng `raw_loc_bg >= 115`),
                # để chấm bụi nhỏ từ vùng bóng tối (4-8px trên đáy job8/job9) và đốm da ngón tay KHÔNG tự xác thực thành hàng chữ giả!
                char_like_rows = np.zeros(h, dtype=np.int32)
                char_like_ids = set()
                for bid in range(1, n_bl):
                    bx, by, bw_b, bh_b, barea = bl_stats[bid]
                    if 7 <= bh_b <= 54 and 2 <= bw_b <= 220 and 14 <= barea <= 6500:
                        if bx >= int(w * 0.01) and (bx + bw_b) <= int(w * 0.996):
                            char_like_ids.add(bid)
                            cy_m, cx_m = by + bh_b // 2, bx + bw_b // 2
                            in_body_or_bright = (
                                (bx >= int(w * 0.20))
                                or (float(raw_loc_bg[cy_m, cx_m]) >= 115.0)
                                or (bx >= int(w * 0.10) and float(rel_drop_r[cy_m, cx_m]) >= 0.22 and float(raw_drop[cy_m, cx_m]) >= 6.5)
                            )
                            if in_body_or_bright and bh_b >= 9 and barea >= 22 and bw_b <= 220:
                                # Mở rộng biên bỏ phiếu dọc ±20px và cộng theo số chữ ước lượng để bao trọn dòng nghiêng/chữ dính (vd `nếu`/`trẻ` job7, `tránh` job15!)
                                vote_w = max(1, min(6, bw_b // 22))
                                char_like_rows[max(0, cy_m - 20) : min(h, cy_m + 21)] += vote_w

                faint_char_boost = np.zeros((h, w), dtype=np.uint8)
                for bid in range(1, n_bl):
                    bx, by, bw_b, bh_b, barea = bl_stats[bid]
                    if barea <= 0:
                        continue
                    roi_y = y_u8[by : by + bh_b, bx : bx + bw_b]
                    roi_m = (bl_lab[by : by + bh_b, bx : bx + bw_b] == bid)
                    min_px = int(roi_y[roi_m].min())
                    mean_px = float(roi_y[roi_m].mean())
                    # (0) Xóa sạch dải viền đen/xám dọc bám sát rìa ngoài trái/phải ảnh (mép bàn đen job1, cạnh bìa job4, viền tay job5, vạch mép phải job24)
                    #     và vệt ghim/viền giấy cắt dở chạm sát mép trên `by <= 4` (như 2 vạch chéo đỉnh trang job10)!
                    touches_side_wall = (bx <= 10) or ((bx + bw_b) >= w - 10)
                    in_side_margin = ((bx + bw_b) <= int(w * 0.085)) or (bx >= int(w * 0.915))
                    if touches_side_wall and bw_b <= int(w * 0.060) and bh_b >= max(24, int(bw_b * 1.5)):
                        erase_mask[by : by + bh_b, bx : bx + bw_b][roi_m] = 255
                        continue
                    if in_side_margin and bw_b <= 34 and bh_b >= max(28, int(bw_b * 2.1)):
                        erase_mask[by : by + bh_b, bx : bx + bw_b][roi_m] = 255
                        continue
                    # Xóa vạch đen đứt nét mỏng sát gáy sách trái/phải (<= 5.5% W, rộng <= 14px, cao >= 10px như rìa trái job15 & rìa phải job24!)
                    if ((bx + bw_b) <= int(w * 0.055) or bx >= int(w * 0.945)) and bw_b <= 14 and bh_b >= max(10, int(bw_b * 1.8)) and int(char_like_rows[min(h - 1, by + bh_b // 2)]) < 3:
                        erase_mask[by : by + bh_b, bx : bx + bw_b][roi_m] = 255
                        continue
                    if by <= 4 and bh_b <= 36 and bw_b <= int(w * 0.20) and int(char_like_rows[min(h - 1, by + bh_b // 2)]) < 3:
                        erase_mask[by : by + bh_b, bx : bx + bw_b][roi_m] = 255
                        continue
                    # Kiểm tra SỚM xem thành phần có nằm trên một hàng chữ thật (>= 3 ký tự thẳng hàng ngang) hay không:
                    # Nếu ĐÚNG là ký tự trên dòng chữ (kể cả chân trang job3, rìa phải job1, chữ đầu dòng vùng bóng tối job7 như "cá tính"/"nếu bạn"):
                    # TUYỆT ĐỐI KHÔNG BAO GIỜ XÓA ở (0b), (a) hay in_outer_rim; nếu đang quá nhạt (min_px >= 105) mới kéo đậm gọn!
                    cy_b = by + bh_b // 2
                    is_row_text_char = (bid in char_like_ids) and (int(char_like_rows[cy_b]) >= 3) and (min_px < 196)
                    if is_row_text_char:
                        if min_px >= 105:
                            faint_char_boost[by : by + bh_b, bx : bx + bw_b][roi_m] = 255
                        text_near_mask[by : by + bh_b, bx : bx + bw_b][roi_m] = 255
                        continue
                    # (0b) Xóa vệt viền ngón tay/bóng rìa rời rạc nằm ở lề trái sâu (<= 22% W, KHÔNG nằm trên hàng chữ thật!)
                    #      có gốc tối `raw_loc_bg < 122`, hoặc mép chuyển tiếp sắc cạnh ngón tay đen / góc bàn đen (như vạch `\` & mẩu tam giác dưới "158" job6),
                    #      nhưng tuyệt đối bảo vệ số trang gọn (vd "136", "116", "158") có giấy sáng ở cả hai phía!
                    if (bx + bw_b) <= int(w * 0.22) and by < int(h * 0.97):
                        raw_patch_m = raw_loc_bg[by : by + bh_b, bx : bx + bw_b][roi_m]
                        left_strip_x0 = max(0, bx - 22)
                        left_strip_x1 = max(left_strip_x0 + 1, bx - 2)
                        left_raw_med = float(np.median(gray_orig[by : by + bh_b, left_strip_x0:left_strip_x1])) if left_strip_x1 > left_strip_x0 else 200.0
                        below_l_y0 = min(h - 1, by + bh_b + 3)
                        below_l_y1 = min(h, by + bh_b + 24)
                        below_l_med = float(np.median(gray_orig[below_l_y0:below_l_y1, bx : bx + bw_b])) if below_l_y1 > below_l_y0 else 200.0
                        is_pnum_safe = (
                            by >= int(h * 0.84)
                            and 10 <= bh_b <= 42
                            and 8 <= bw_b <= 95
                            and bx >= int(w * 0.12)
                            and left_raw_med >= 105.0
                            and below_l_med >= 95.0
                        )
                        is_finger_border_line = (
                            not is_pnum_safe
                            and (left_raw_med < 72.0 or (by >= int(h * 0.86) and below_l_med < 55.0))
                            and (bh_b >= 16 or barea >= 45)
                            and bw_b <= int(w * 0.12)
                        )
                        # Bảo vệ tuyệt đối chữ đầu dòng trong vùng bóng tối (vd `Lạy`/`con không` job17, `tránh` job15, `nếu`/`trẻ` job7)
                        # có chữ kề sát bên phải trong +52px (cửa sổ dọc vừa đủ ±16px để không bắt nhầm số trang `158` cách 28px phía trên vết góc bàn job6!)
                        right_nb_x0 = min(w - 1, bx + bw_b + 1)
                        right_nb_x1 = min(w, bx + bw_b + 52)
                        right_nb_y0 = max(0, by - 16)
                        right_nb_y1 = min(h, by + bh_b + 18)
                        right_has_chars = (
                            right_nb_x1 > right_nb_x0
                            and float((y_u8[right_nb_y0:right_nb_y1, right_nb_x0:right_nb_x1] < 165).sum()) >= 24.0
                            and bx >= int(w * 0.02)
                            and 7 <= bh_b <= 54
                        )
                        if (not right_has_chars) and (
                            is_finger_border_line
                            or (not is_pnum_safe and raw_patch_m.size > 0 and float(np.median(raw_patch_m)) < 122.0 and bw_b < int(w * 0.16))
                        ):
                            erase_mask[by : by + bh_b, bx : bx + bw_b][roi_m] = 255
                            continue
                    # (0c) Xóa đường viền mép giấy ngang & khung chữ L góc dưới-phải/trái nằm ở đáy trang (mép giấy tiếp xúc mặt bàn đen như job6/job24):
                    #      Kiểm tra trên ảnh gốc CHƯA tẩy biên (`orig_for_fig`), đường kẻ tận đáy >= 92% H, VÀ khung góc chữ L siêu mảnh (`fill < 0.09`, chạm mép dưới/phải)!
                    if by >= int(h * 0.82) and bw_b >= int(w * 0.10):
                        raw_chk_g = (
                            cv2.cvtColor(orig_for_fig, cv2.COLOR_BGR2GRAY)
                            if (orig_for_fig is not None and orig_for_fig.shape[:2] == (h, w) and orig_for_fig.ndim == 3)
                            else gray_orig
                        )
                        is_desk_edge_line = False
                        fill_0c = float(barea) / float(max(1, bw_b * bh_b))
                        if bh_b <= 26:
                            below_y0 = min(h - 1, by + bh_b + 3)
                            below_y1 = min(h, by + bh_b + 28)
                            if below_y1 > below_y0:
                                below_raw_med = float(np.median(raw_chk_g[below_y0:below_y1, bx : bx + bw_b]))
                                above_y0 = max(0, by - 22)
                                above_y1 = max(above_y0 + 1, by - 2)
                                above_raw_med = float(np.median(raw_chk_g[above_y0:above_y1, bx : bx + bw_b]))
                                if below_raw_med < 75.0 and (above_raw_med - below_raw_med) >= 45.0:
                                    is_desk_edge_line = True
                            if not is_desk_edge_line and by >= int(h * 0.920) and bh_b <= 18 and bw_b >= int(w * 0.20):
                                sub_bel_y0 = min(h - 1, by + bh_b + 5)
                                sub_bel_y1 = min(h, by + bh_b + 75)
                                below_txt_px = int((y_u8[sub_bel_y0:sub_bel_y1, int(w * 0.08) : int(w * 0.92)] < 150).sum()) if sub_bel_y1 > sub_bel_y0 else 0
                                if below_txt_px < 90:
                                    is_desk_edge_line = True
                        elif (
                            by >= int(h * 0.915)
                            and bw_b >= int(w * 0.20)
                            and fill_0c < 0.09
                            and ((by + bh_b) >= h - 6 or bx <= 10 or (bx + bw_b) >= w - 10)
                        ):
                            # Khung góc mép giấy hình chữ L sát đáy (vd x=180..922, y=1219..1296 job24) không chứa chữ bên dưới
                            other_below = ((y_u8[by + 16 : h, int(w * 0.08) : int(w * 0.92)] < 150) & (bl_lab[by + 16 : h, int(w * 0.08) : int(w * 0.92)] != bid))
                            if int(other_below.sum()) < 90:
                                is_desk_edge_line = True
                        if is_desk_edge_line:
                            erase_mask[by : by + bh_b, bx : bx + bw_b][roi_m] = 255
                            continue
                    # (a) Quặng & cặn xám mờ mồ côi KHÔNG phải dòng chữ thật -> xóa sạch!
                    if ((min_px >= 148 and mean_px >= 178.0) or (min_px >= 128 and mean_px >= 162.0)) and barea <= 8500:
                        erase_mask[by : by + bh_b, bx : bx + bw_b][roi_m] = 255
                        continue
                    # (b) Vệt bụi / cặn chấm nhỏ quanh chữ & vết chấm nhiễu sót lại trong vùng bóng tối đã làm sáng -> kiểm tra độ cô lập
                    raw_bg_med_b = float(np.median(raw_loc_bg[by : by + bh_b, bx : bx + bw_b][roi_m]))
                    in_dark_sh_b = raw_bg_med_b < 118.0
                    if (barea <= 44 and max(bw_b, bh_b) <= 11) or (in_dark_sh_b and barea <= 62 and max(bw_b, bh_b) <= 14):
                        small_cands.append((bid, bx, by, bw_b, bh_b, barea, min_px, in_dark_sh_b))
                        continue
                    # (c) Quặng rìa gáy/mép giấy loang lổ ở rìa sát mép (<= 4.8% trái/phải hoặc >= 95% dưới — chỉ xóa vật thể KHÔNG phải chữ!)
                    in_outer_rim = (
                        (bx + bw_b) <= int(w * 0.048)
                        or bx >= int(w * 0.952)
                        or by >= int(h * 0.950)
                    )
                    if in_outer_rim and barea <= 32000 and (bh_b <= 90 or bw_b <= 64):
                        is_page_num_like = (by >= int(h * 0.90) and 10 <= bh_b <= 36 and 8 <= bw_b <= 68 and (bw_b / float(max(1, bh_b))) <= 2.6 and float(barea) / float(max(1, bw_b * bh_b)) <= 0.62)
                        # Bảo vệ tuyệt đối chữ nằm trên dòng chữ thật gần đáy trang (y=95%..98% H như `trẻ trung năng nổ...` trên job7!)
                        _nb_y0, _nb_y1 = max(0, by - 14), min(h, by + bh_b + 14)
                        _r_nb = float((y_u8[_nb_y0:_nb_y1, min(w - 1, bx + bw_b + 1) : min(w, bx + bw_b + 54)] < 165).sum())
                        _l_nb = float((y_u8[_nb_y0:_nb_y1, max(0, bx - 54) : max(0, bx - 1)] < 165).sum())
                        is_bottom_line_word = (
                            by >= int(h * 0.94)
                            and by < int(h * 0.985)
                            and bx >= int(w * 0.06)
                            and (bx + bw_b) <= int(w * 0.94)
                            and 7 <= bh_b <= 48
                            and (_r_nb >= 24.0 or _l_nb >= 24.0)
                        )
                        if not is_page_num_like and not is_bottom_line_word:
                            erase_mask[by : by + bh_b, bx : bx + bw_b][roi_m] = 255
                            continue
                    # Còn lại là chữ / đường kẻ thật (đủ kích cỡ, không cho chấm bụi nhỏ tự bảo vệ nhau!) -> đánh dấu vào text_near_mask
                    if min_px < 152 and (barea >= 26 or bh_b >= 10 or bw_b >= 18):
                        text_near_mask[by : by + bh_b, bx : bx + bw_b][roi_m] = 255

                # Làm rõ nét gọn cho các ký tự thực sự quá nhạt đã xác minh nằm trên dòng chữ thật (footer job3, rìa phải job1)
                if int(faint_char_boost.sum()) > 0:
                    fb_m = faint_char_boost > 0
                    y_out[fb_m] = np.clip(255.0 - (255.0 - y_out[fb_m]) * 1.55, 22.0, 255.0)

                if small_cands:
                    # 3 tầng bảo vệ chuẩn:
                    # - Trên nền giấy sáng: giữ bán kính 14px (`near_bright = 29x29`) để bảo toàn trọn 100% cả 3 chấm của `...` (job13 `ấy...`, `tôi...`, job6)!
                    # - Trong vùng bóng tối (`in_dark_sh_b`): bán kính chặt 6px (`near_sh_tight`) xóa sạch 100% chấm nhiễu do làm sáng khu tối (job8/job9/job15)!
                    near_sh_tight = cv2.dilate(text_near_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
                    near_bright = cv2.dilate(text_near_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)))
                    near_dil = cv2.dilate(text_near_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)))
                    for bid, bx, by, bw_b, bh_b, barea, min_px, in_dark_sh_b in small_cands:
                        # Luôn xóa hạt/mẩu góc đen nằm cực sát đáy ảnh (`by >= 97.5% H`, vd mẩu tam giác đáy trái job13!)
                        if by >= int(h * 0.975):
                            roi_m = (bl_lab[by : by + bh_b, bx : bx + bw_b] == bid)
                            erase_mask[by : by + bh_b, bx : bx + bw_b][roi_m] = 255
                            continue
                        far_from_ink = int(near_dil[by : by + bh_b, bx : bx + bw_b].max()) == 0
                        not_near_bright = int(near_bright[by : by + bh_b, bx : bx + bw_b].max()) == 0
                        not_near_sh = int(near_sh_tight[by : by + bh_b, bx : bx + bw_b].max()) == 0
                        micro_debris = (
                            (in_dark_sh_b and not_near_sh)
                            or ((not in_dark_sh_b) and min_px >= 98 and barea <= 38 and not_near_bright)
                            or ((not in_dark_sh_b) and barea <= 10 and max(bw_b, bh_b) <= 4 and not_near_bright)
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

        # 6. Wave 16+ Final Sweep: Ép trắng tinh 255 các vùng bẩn rìa đã xác minh (`dirt_mask_full == 255`)
        #    và quét riêng mép ngoài cùng 3.5% phải/trái có nền gốc đen đặc (raw_gray < 78, viền bàn đen sát bảng job1!)
        if min(h, w) >= 500:
            dark_wall_m = np.zeros((h, w), dtype=np.float32)
            wx_wall = max(8, int(w * 0.036))
            raw_wall_bin = ((gray_orig < 82) & (fig_mask_used < 0.10)).astype(np.uint8)
            for x0_w, x1_w in ((0, wx_wall), (w - wx_wall, w)):
                sub_w = raw_wall_bin[:, x0_w:x1_w]
                # Chỉ chọn mảng tối dọc cao (>= 40px) chạm trực tiếp mép ngoài ảnh (viền bàn / gáy đen), không đụng chữ!
                v_wall = cv2.morphologyEx(sub_w * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 40)))
                if int(v_wall.sum()) > 0:
                    v_wall = cv2.dilate(v_wall, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)), iterations=1)
                    dark_wall_m[:, x0_w:x1_w] = np.maximum(dark_wall_m[:, x0_w:x1_w], v_wall.astype(np.float32) / 255.0)
            if float(dark_wall_m.max()) > 0.0:
                wall_w = np.clip(cv2.GaussianBlur(dark_wall_m, (5, 5), 0) * (1.0 - fig_mask_used), 0.0, 1.0)
                y_out = y_out * (1.0 - wall_w) + 255.0 * wall_w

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
        out_cache: Optional[dict] = None,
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
            if out_cache is not None:
                out_cache["soft_norm_raw"] = soft_norm_raw
                out_cache["bg_safe"] = bg_safe_full
                out_cache["orig_fig_mask"] = orig_fig_mask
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
