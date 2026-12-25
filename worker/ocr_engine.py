"""
OCR Engine Module cho Doc Forge AI Worker.

Tích hợp PaddleOCR (hoặc Fallback Engine nếu chưa cài PaddleOCR)
để nhận dạng chữ tiếng Việt/Anh và xây dựng Layout JSON cho Backend.
"""

import os
import re
import logging
import uuid

try:
    from vietnamese_normalizer import (
        normalize_vietnamese_text,
        is_gibberish_or_handwriting_text,
        punct_anomaly_score,
        sanitize_punctuation_and_symbols,
        fuse_paddle_punctuation,
        finalize_paragraph_punctuation,
    )
except ImportError:
    try:
        from worker.vietnamese_normalizer import (
            normalize_vietnamese_text,
            is_gibberish_or_handwriting_text,
            punct_anomaly_score,
            sanitize_punctuation_and_symbols,
            fuse_paddle_punctuation,
            finalize_paragraph_punctuation,
        )
    except ImportError:
        def normalize_vietnamese_text(t: str) -> str:
            return t

        def is_gibberish_or_handwriting_text(t: str) -> bool:
            return not bool(t and t.strip())

        def punct_anomaly_score(t: str) -> int:
            return 0

        def sanitize_punctuation_and_symbols(cand_t: str, peer_t: str = "") -> str:
            return cand_t

        def fuse_paddle_punctuation(viet_txt: str, pad_txt: str, pad_conf: float, peer_viet_txt: str = "") -> str:
            return viet_txt

        def finalize_paragraph_punctuation(text: str) -> str:
            return text

# Đặt KMP_DUPLICATE_LIB_OK và import torch trước paddle để tránh xung đột OpenMP DLL trên Windows
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys as _sys


def _resolve_torch_num_threads() -> int:
    """Số luồng PyTorch tối ưu: đọc TORCH_NUM_THREADS nếu có; mặc định 8 trên Windows gốc (P-cores), 4 trên Docker Linux."""
    env_val = os.environ.get("TORCH_NUM_THREADS") or os.environ.get("OMP_NUM_THREADS")
    if env_val:
        try:
            return max(1, int(env_val))
        except Exception:
            pass
    if _sys.platform == "win32":
        return max(4, min(8, os.cpu_count() or 4))
    return 4


def _restore_torch_threads() -> None:
    """
    Khôi phục lại số luồng PyTorch sau mỗi lần gọi PaddleOCR (`text_detector`/`text_recognizer`),
    vì runtime C++ OpenMP của PaddlePaddle tự ép `omp_set_num_threads(1)` trên toàn tiến trình,
    làm VietOCR/Typography/Table/Visual sau đó chạy đơn nhân chậm gấp 2.5-4 lần!
    """
    if torch is not None:
        try:
            target = _resolve_torch_num_threads()
            if torch.get_num_threads() != target:
                torch.set_num_threads(target)
        except Exception:
            pass


try:
    import torch
    torch.set_num_threads(_resolve_torch_num_threads())
except Exception:
    torch = None

import cv2
import numpy as np

try:
    from table_structure import NET_H, NET_W, TableLineNet, extract_tables, predict_line_maps
    TABLE_NET_AVAILABLE = True
except Exception:
    TABLE_NET_AVAILABLE = False

LOG = logging.getLogger("ocr_engine")
LOG.setLevel(logging.INFO)

PADDLE_AVAILABLE = False
try:
    from paddleocr import PaddleOCR
    PADDLE_AVAILABLE = True
except Exception as e:
    LOG.warning("Không thể nạp PaddleOCR: %s. OCR Engine sẽ chạy ở chế độ Fallback Engine.", e)

# VietOCR: mô hình nhận dạng chữ tiếng Việt (đủ dấu, đ/ư/ơ) — dùng thay bộ nhận dạng Latin của PaddleOCR.
# PaddleOCR khi đó chỉ làm nhiệm vụ phát hiện vị trí dòng chữ.
VIETOCR_AVAILABLE = False
try:
    from PIL import Image
    from vietocr.tool.predictor import Predictor as VietOCRPredictor
    from vietocr.tool.config import Cfg as VietOCRCfg
    VIETOCR_AVAILABLE = True
except Exception as e:
    LOG.warning("Không thể nạp VietOCR: %s. Dùng bộ nhận dạng Latin của PaddleOCR (kém chính xác với tiếng Việt).", e)

# vgg_seq2seq: nhanh (~0.6s/dòng CPU); vgg_transformer: chậm hơn ~5 lần
VIETOCR_MODEL = os.environ.get("VIETOCR_MODEL", "vgg_seq2seq")
USE_VIETOCR = os.environ.get("OCR_RECOGNIZER", "vietocr").lower() == "vietocr"
# Dòng có tỉ lệ rộng/cao lớn hơn ngưỡng này sẽ được tách đôi tại khoảng trắng giữa hai từ,
# vì mô hình seq2seq hay bỏ sót chữ trên chuỗi quá dài.
MAX_LINE_ASPECT = float(os.environ.get("VIETOCR_MAX_ASPECT", "16"))


def _order_poly(pts) -> np.ndarray:
    """Sắp xếp 4 đỉnh tứ giác theo thứ tự chuẩn: top-left, top-right, bottom-right, bottom-left."""
    pts = np.array(pts, dtype=np.float32).reshape(4, 2)
    idx = np.argsort(pts[:, 0])
    left = pts[idx[:2]]
    right = pts[idx[2:]]
    tl, bl = left[np.argsort(left[:, 1])]
    tr, br = right[np.argsort(right[:, 1])]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _rotate_crop(img: np.ndarray, pts, pad_x: int = 8, pad_y: int | None = None) -> np.ndarray:
    """Cắt dòng chữ theo đúng tứ giác (kể cả dòng nghiêng/cong nhẹ) với đệm thực thông minh giữ trọn gạch đầu dòng (-/–/—) nhưng KHÔNG ăn vào đường kẻ dọc bảng."""
    pts = _order_poly(pts).copy()
    ih_c, iw_c = img.shape[:2]
    # Mở rộng nhẹ ±4px theo trục ngang trên ảnh gốc để cứu dấu gạch đầu dòng (-/–/—) bị DBNet cắt sát mép,
    # NHƯNG tự kiểm tra dải 5px sát ngoài mép: nếu có vạch dọc bảng (mực kéo dài >= 65% chiều cao) thì KHÔNG mở rộng phía đó!
    top_vec = pts[1] - pts[0]
    bot_vec = pts[2] - pts[3]
    top_len = float(np.linalg.norm(top_vec))
    bot_len = float(np.linalg.norm(bot_vec))
    ext_x = 4.0
    if top_len > 8.0 and bot_len > 8.0:
        u_top = top_vec / top_len
        u_bot = bot_vec / bot_len
        g_rc = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

        def _side_has_vertical_bar(p_top: np.ndarray, p_bot: np.ndarray, u_dir: np.ndarray) -> bool:
            x_a = int(round(min(p_top[0], p_bot[0], p_top[0] + u_dir[0] * 5.0, p_bot[0] + u_dir[0] * 5.0)))
            x_b = int(round(max(p_top[0], p_bot[0], p_top[0] + u_dir[0] * 5.0, p_bot[0] + u_dir[0] * 5.0)))
            y_a = int(round(min(p_top[1], p_bot[1])))
            y_b = int(round(max(p_top[1], p_bot[1])))
            x_a, x_b = max(0, x_a), min(iw_c, max(x_a + 1, x_b + 1))
            y_a, y_b = max(0, y_a), min(ih_c, max(y_a + 1, y_b))
            strip = g_rc[y_a:y_b, x_a:x_b]
            if strip.size == 0 or strip.shape[0] < 8:
                return False
            dark_rows = (strip.min(axis=1) < max(95.0, float(np.percentile(strip, 90)) - 35.0)).mean()
            return float(dark_rows) >= 0.65

        if not _side_has_vertical_bar(pts[0], pts[3], -u_top):
            pts[0] = np.clip(pts[0] - u_top * ext_x, [0.0, 0.0], [float(iw_c - 1), float(ih_c - 1)])
            pts[3] = np.clip(pts[3] - u_bot * ext_x, [0.0, 0.0], [float(iw_c - 1), float(ih_c - 1)])
        if not _side_has_vertical_bar(pts[1], pts[2], u_top):
            pts[1] = np.clip(pts[1] + u_top * ext_x, [0.0, 0.0], [float(iw_c - 1), float(ih_c - 1)])
            pts[2] = np.clip(pts[2] + u_bot * ext_x, [0.0, 0.0], [float(iw_c - 1), float(ih_c - 1)])
    w = int(max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[2] - pts[3])))
    h = int(max(np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2])))
    w, h = max(w, 1), max(h, 1)
    py = pad_y if pad_y is not None else max(6, min(14, int(round(h * 0.16))))
    px = max(6, pad_x)
    dst = np.array([
        [px, py],
        [w + px, py],
        [w + px, h + py],
        [px, h + py],
    ], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(
        img, M, (w + 2 * px, h + 2 * py),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def _resolve_model_path(filenames: tuple[str, ...]) -> str | None:
    """Tìm tệp checkpoint model trong các thư mục `models/` tiêu chuẩn."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(base_dir)
    for root in (base_dir, project_root, "/app"):
        models_dir = os.path.join(root, "models")
        for name in filenames:
            cand = os.path.join(models_dir, name)
            if os.path.exists(cand):
                return cand
    return None


def _resolve_typography_model_path() -> str | None:
    return _resolve_model_path(("unified_typography_net.pth", "typography_real_best.pth", "typography_best.pth"))


def _resolve_unified_layout_model_path() -> str | None:
    return _resolve_model_path(("unified_layout_net.pth",))


def _resolve_unified_table_model_path() -> str | None:
    return _resolve_model_path(("unified_table_net.pth",))


def _resolve_unified_visual_asset_model_path() -> str | None:
    return _resolve_model_path(("unified_visual_asset_net.pth",))


def _resolve_orientation_model_path() -> str | None:
    return _resolve_model_path(("orientation_net.pth",))


def _resolve_table_model_path() -> str | None:
    return _resolve_model_path(("table_line_net.pth",))


def _resolve_vietocr_ft_path() -> str | None:
    return _resolve_model_path(("vietocr_camera_ft.pth",))


def _resolve_grouping_model_path() -> str | None:
    return _resolve_model_path(("layout_grouping_net.pth",))


def _resolve_logo_model_path() -> str | None:
    return _resolve_model_path(("logo_detector_net.pth",))


def _resolve_indent_model_path() -> str | None:
    return _resolve_model_path(("indent_alignment_net.pth",))


def _resolve_cell_linebreak_model_path() -> str | None:
    return _resolve_model_path(("table_cell_linebreak_net.pth",))


if torch is not None:
    import torch.nn as nn
    import torch.nn.functional as F

    class _ResidualBlock(nn.Module):
        def __init__(self, channels: int):
            super().__init__()
            self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(channels)
            self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(channels)

        def forward(self, x):
            out = F.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            return F.relu(out + x)

    class DeepDocumentTypographyResNet(nn.Module):
        """Mạng Deep ResNet 5 khối dự đoán Bold, Italic, Font Family (Serif/Sans) và Font Size (pt)."""

        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(),
            )
            self.res1 = _ResidualBlock(32)
            self.down1 = nn.Sequential(
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(),
            )
            self.res2 = _ResidualBlock(64)
            self.down2 = nn.Sequential(
                nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(),
            )
            self.res3 = _ResidualBlock(128)
            self.down3 = nn.Sequential(
                nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(),
            )
            self.res4 = _ResidualBlock(256)
            self.res5 = _ResidualBlock(256)
            self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
            self.dropout = nn.Dropout(0.3)

            self.head_bold = nn.Sequential(
                nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 2)
            )
            self.head_italic = nn.Sequential(
                nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 2)
            )
            self.head_serif = nn.Sequential(
                nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 2)
            )
            self.head_size = nn.Sequential(
                nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Linear(128, 1)
            )
            self.head_underline = nn.Sequential(
                nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 2)
            )

        def forward(self, x):
            x = self.res1(self.stem(x))
            x = self.res2(self.down1(x))
            x = self.res3(self.down2(x))
            x = self.res5(self.res4(self.down3(x)))
            feat = self.dropout(self.global_pool(x).flatten(1))
            return (
                self.head_bold(feat),
                self.head_italic(feat),
                self.head_serif(feat),
                self.head_size(feat).squeeze(-1),
                self.head_underline(feat),
            )

    class _OrientResBlock(nn.Module):
        def __init__(self, channels: int):
            super().__init__()
            self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(channels)
            self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(channels)

        def forward(self, x):
            out = F.silu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            return F.silu(x + out)

    class DocumentOrientationResNet(nn.Module):
        """Mạng ResNet 4 lớp phân loại hướng trang tài liệu camera (0°, 90°, 180°, 270°) từ patch 128x128."""

        def __init__(self, num_classes: int = 4):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(1, 16, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(16),
                nn.SiLU(),
            )
            self.stage1 = nn.Sequential(
                nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.SiLU(),
            )
            self.stage2 = nn.Sequential(
                nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.SiLU(),
                _OrientResBlock(64),
            )
            self.stage3 = nn.Sequential(
                nn.Conv2d(64, 96, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(96),
                nn.SiLU(),
                _OrientResBlock(96),
            )
            self.pool = nn.AdaptiveAvgPool2d((2, 2))
            self.head = nn.Sequential(
                nn.Dropout(0.25),
                nn.Linear(96 * 4, 96),
                nn.SiLU(),
                nn.Dropout(0.15),
                nn.Linear(96, num_classes),
            )

        def forward(self, x):
            x = self.stem(x)
            x = self.stage1(x)
            x = self.stage2(x)
            x = self.stage3(x)
            return self.head(self.pool(x).flatten(1))


class OCREngine:
    """Wrapper quản lý PaddleOCR, VietOCR và bộ mô hình PyTorch thống nhất tự huấn luyện."""

    def __init__(self, lang: str = "vi", use_gpu: bool = False):
        self.lang = lang
        self.ocr_instance = None
        self.typo_model = None
        self.orient_model = None
        self.table_model = None
        self.typo_device = torch.device("cuda" if (use_gpu and torch is not None and torch.cuda.is_available()) else "cpu") if torch is not None else None
        root_log = logging.getLogger()
        saved_handlers = list(root_log.handlers)
        root_log.setLevel(logging.INFO)
        LOG.setLevel(logging.INFO)

        def _restore_handlers():
            root_log.setLevel(logging.INFO)
            LOG.setLevel(logging.INFO)
            if saved_handlers:
                for h in list(root_log.handlers):
                    if h not in saved_handlers:
                        root_log.removeHandler(h)
                for h in saved_handlers:
                    if h not in root_log.handlers:
                        root_log.addHandler(h)

        if PADDLE_AVAILABLE:
            try:
                LOG.info("Khởi tạo PaddleOCR (lang=%s, use_gpu=%s)...", lang, use_gpu)
                self.ocr_instance = PaddleOCR(
                    use_angle_cls=False,
                    lang=lang,
                    use_gpu=use_gpu,
                    show_log=False,
                    det_limit_side_len=960,
                    det_db_thresh=0.20,
                    det_db_box_thresh=0.18,
                    det_db_unclip_ratio=1.35,
                )
                _restore_handlers()
                LOG.info("PaddleOCR khởi tạo thành công.")
            except Exception as e:
                _restore_handlers()
                LOG.error("Lỗi khi khởi tạo PaddleOCR: %s. Chuyển sang Fallback Engine.", e)

        if torch is not None:
            try:
                # Windows gốc dùng 6-8 luồng (tận dụng đủ P-cores), Docker Linux giữ 4 luồng tránh xung đột OpenMP
                torch.set_num_threads(_resolve_torch_num_threads())
            except Exception:
                pass

        self.viet_recognizer = None
        self.viet_camera_recognizer = None
        if USE_VIETOCR and VIETOCR_AVAILABLE and self.ocr_instance is not None:
            try:
                LOG.info("Khởi tạo VietOCR (%s)...", VIETOCR_MODEL)
                _local_vcfg = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "vietocr_vgg_seq2seq_cfg.yml")
                if VIETOCR_MODEL == "vgg_seq2seq" and os.path.isfile(_local_vcfg):
                    cfg = VietOCRCfg.load_config_from_file(_local_vcfg)
                else:
                    cfg = VietOCRCfg.load_config_from_name(VIETOCR_MODEL)
                cfg["device"] = "cuda" if use_gpu else "cpu"
                cfg["cnn"]["pretrained"] = False
                cfg["predictor"]["beamsearch"] = False
                self.viet_recognizer = VietOCRPredictor(cfg)
                viet_ft_path = _resolve_vietocr_ft_path()
                if viet_ft_path and torch is not None:
                    try:
                        ft_state = torch.load(viet_ft_path, map_location="cpu")
                        ft_pred = VietOCRPredictor(cfg)
                        ft_pred.model.load_state_dict(ft_state, strict=False)
                        ft_pred.model.eval()
                        self.viet_camera_recognizer = ft_pred
                        LOG.info("VietOCR Dual-Head Ensemble sẵn sàng: Base + Camera Crease/Blur FT (%s).", viet_ft_path)
                    except Exception as ft_exc:
                        LOG.warning("Không nạp được camera weights VietOCR (%s): %s", viet_ft_path, ft_exc)
                LOG.info("VietOCR khởi tạo thành công — dùng làm bộ nhận dạng chữ chính.")
            except Exception as e:
                LOG.error("Lỗi khởi tạo VietOCR: %s. Dùng bộ nhận dạng của PaddleOCR.", e)

        self.unified_layout_model = None
        self.unified_table_model = None
        self.visual_asset_model = None
        self._using_unified_orient = False
        self.grouping_model = None
        self.logo_model = None
        self.indent_model = None
        self.cell_linebreak_model = None

        if torch is not None:
            # ── Model #4: UnifiedTypographyNet (~12.4M params) [fallback: DeepDocumentTypographyResNet] ──
            typo_path = _resolve_typography_model_path()
            if typo_path:
                try:
                    ckpt = torch.load(typo_path, map_location=self.typo_device, weights_only=False)
                    is_unified_typo = isinstance(ckpt, dict) and ckpt.get("arch") == "UnifiedTypographyNet"
                    if is_unified_typo:
                        from unified_models import UnifiedTypographyNet
                        model = UnifiedTypographyNet().to(self.typo_device)
                        state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
                        model.load_state_dict(state, strict=True)
                        model.eval()
                        self.typo_model = model
                        LOG.info("UnifiedTypographyNet (~12.4M) đã nạp thành công (%s).", typo_path)
                    else:
                        model = DeepDocumentTypographyResNet().to(self.typo_device)
                        state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
                        model.load_state_dict(state, strict=False)
                        model.eval()
                        self.typo_model = model
                        LOG.info("DeepDocumentTypographyResNet đã nạp thành công (%s).", typo_path)
                except Exception as exc:
                    LOG.warning("Không nạp được Typography model (%s): %s", typo_path, exc)

            # ── Model #3: UnifiedTableStructureNet (~5.2M params) gộp TableLineNet + TableCellLineBreakNet ──
            utbl_path = _resolve_unified_table_model_path()
            if utbl_path:
                try:
                    from unified_models import UnifiedTableStructureNet
                    ut_ckpt = torch.load(utbl_path, map_location=self.typo_device, weights_only=False)
                    ut_model = UnifiedTableStructureNet().to(self.typo_device)
                    ut_model.load_state_dict(ut_ckpt.get("state_dict", ut_ckpt), strict=True)
                    ut_model.eval()
                    self.unified_table_model = ut_model
                    self.table_model = ut_model
                    self.cell_linebreak_model = ut_model
                    LOG.info("UnifiedTableStructureNet (~5.2M, gộp Lưới bảng + Xuống dòng ô) đã nạp thành công (%s).", utbl_path)
                except Exception as exc:
                    LOG.warning("Không nạp được UnifiedTableStructureNet (%s): %s", utbl_path, exc)

            if self.table_model is None:
                table_path = _resolve_table_model_path()
                if table_path and TABLE_NET_AVAILABLE:
                    try:
                        t_ckpt = torch.load(table_path, map_location=self.typo_device)
                        t_model = TableLineNet().to(self.typo_device)
                        t_model.load_state_dict(t_ckpt.get("state_dict", t_ckpt) if isinstance(t_ckpt, dict) else t_ckpt)
                        t_model.eval()
                        self.table_model = t_model
                        LOG.info("TableLineNet đã nạp thành công (%s).", table_path)
                    except Exception as exc:
                        LOG.warning("Không nạp được TableLineNet (%s): %s", table_path, exc)

            if self.cell_linebreak_model is None:
                clb_path = _resolve_cell_linebreak_model_path()
                if clb_path:
                    try:
                        from training.train_table_cell_linebreak_ai import TableCellLineBreakNet
                        clb_ckpt = torch.load(clb_path, map_location=self.typo_device, weights_only=False)
                        clb_model = TableCellLineBreakNet().to(self.typo_device)
                        clb_model.load_state_dict(clb_ckpt.get("state_dict", clb_ckpt) if isinstance(clb_ckpt, dict) else clb_ckpt)
                        clb_model.eval()
                        self.cell_linebreak_model = clb_model
                        LOG.info("TableCellLineBreakNet đã nạp thành công (%s).", clb_path)
                    except Exception as exc:
                        LOG.warning("Không nạp được TableCellLineBreakNet (%s): %s", clb_path, exc)

            # ── Model #5: UnifiedDocumentLayoutNet (~9.2M params) gộp Orientation + Grouping + Indent/Align ──
            ulayout_path = _resolve_unified_layout_model_path()
            if ulayout_path:
                try:
                    from unified_models import UnifiedDocumentLayoutNet
                    ul_ckpt = torch.load(ulayout_path, map_location=self.typo_device, weights_only=False)
                    ul_model = UnifiedDocumentLayoutNet().to(self.typo_device)
                    ul_model.load_state_dict(ul_ckpt.get("state_dict", ul_ckpt), strict=True)
                    ul_model.eval()
                    self.unified_layout_model = ul_model
                    self.orient_model = ul_model.forward_orientation
                    self.grouping_model = ul_model.forward_grouping
                    self.indent_model = ul_model.forward_indent
                    self._using_unified_orient = True
                    LOG.info("UnifiedDocumentLayoutNet (~9.2M, gộp Xoay 4 hướng + Gộp đoạn + Thụt lề) đã nạp thành công (%s).", ulayout_path)
                except Exception as exc:
                    LOG.warning("Không nạp được UnifiedDocumentLayoutNet (%s): %s", ulayout_path, exc)

            if self.orient_model is None:
                orient_path = _resolve_orientation_model_path()
                if orient_path:
                    try:
                        o_ckpt = torch.load(orient_path, map_location=self.typo_device)
                        o_model = DocumentOrientationResNet(num_classes=4).to(self.typo_device)
                        o_state = o_ckpt.get("state_dict", o_ckpt) if isinstance(o_ckpt, dict) else o_ckpt
                        o_model.load_state_dict(o_state, strict=False)
                        o_model.eval()
                        self.orient_model = o_model
                        LOG.info("DocumentOrientationResNet đã nạp thành công (%s).", orient_path)
                    except Exception as exc:
                        LOG.warning("Không nạp được DocumentOrientationResNet (%s): %s", orient_path, exc)

            if self.grouping_model is None:
                grouping_path = _resolve_grouping_model_path()
                if grouping_path:
                    try:
                        from training.train_layout_grouping_ai import DocumentStructureGroupingNet
                        g_ckpt = torch.load(grouping_path, map_location=self.typo_device, weights_only=False)
                        g_model = DocumentStructureGroupingNet().to(self.typo_device)
                        g_model.load_state_dict(g_ckpt.get("state_dict", g_ckpt) if isinstance(g_ckpt, dict) else g_ckpt)
                        g_model.eval()
                        self.grouping_model = g_model
                        LOG.info("DocumentStructureGroupingNet đã nạp thành công (%s).", grouping_path)
                    except Exception as exc:
                        LOG.warning("Không nạp được DocumentStructureGroupingNet (%s): %s", grouping_path, exc)

            if self.indent_model is None:
                indent_path = _resolve_indent_model_path()
                if indent_path:
                    try:
                        from training.train_indent_alignment_ai import IndentAlignmentNet
                        ind_ckpt = torch.load(indent_path, map_location=self.typo_device, weights_only=False)
                        ind_model = IndentAlignmentNet().to(self.typo_device)
                        ind_model.load_state_dict(ind_ckpt.get("state_dict", ind_ckpt) if isinstance(ind_ckpt, dict) else ind_ckpt)
                        ind_model.eval()
                        self.indent_model = ind_model
                        LOG.info("IndentAlignmentNet đã nạp thành công (%s).", indent_path)
                    except Exception as exc:
                        LOG.warning("Không nạp được IndentAlignmentNet (%s): %s", indent_path, exc)

            # ── Model #2: UnifiedVisualAssetNet (~12.0M params) gộp Logo + Ảnh + Biểu đồ + Chữ ký ──
            uvis_path = _resolve_unified_visual_asset_model_path()
            if uvis_path:
                try:
                    from unified_models import UnifiedVisualAssetNet
                    uv_ckpt = torch.load(uvis_path, map_location=self.typo_device, weights_only=False)
                    uv_model = UnifiedVisualAssetNet().to(self.typo_device)
                    uv_model.load_state_dict(uv_ckpt.get("state_dict", uv_ckpt), strict=True)
                    uv_model.eval()
                    self.visual_asset_model = uv_model
                    LOG.info("UnifiedVisualAssetNet (~12.0M, gộp Logo + Ảnh minh họa + Biểu đồ + Chữ ký) đã nạp thành công (%s).", uvis_path)
                except Exception as exc:
                    LOG.warning("Không nạp được UnifiedVisualAssetNet (%s): %s", uvis_path, exc)

            if self.visual_asset_model is None:
                logo_path = _resolve_logo_model_path()
                if logo_path:
                    try:
                        from training.train_logo_detector_ai import LogoStampDetectorNet
                        l_ckpt = torch.load(logo_path, map_location=self.typo_device, weights_only=False)
                        l_model = LogoStampDetectorNet().to(self.typo_device)
                        l_model.load_state_dict(l_ckpt.get("state_dict", l_ckpt) if isinstance(l_ckpt, dict) else l_ckpt)
                        l_model.eval()
                        self.logo_model = l_model
                        LOG.info("LogoStampDetectorNet đã nạp thành công (%s).", logo_path)
                    except Exception as exc:
                        LOG.warning("Không nạp được LogoStampDetectorNet (%s): %s", logo_path, exc)

    def process_image(
        self,
        img: np.ndarray,
        page_number: int,
        table_ref_img: np.ndarray | None = None,
        restored_img: np.ndarray | None = None,
    ) -> dict:
        """
        Nhận vào ảnh OpenCV (BGR) và pageNumber.
        Trả về dictionary rawLayoutJson khớp với schema LayoutValidator của Backend.

        Pipeline:
          1. PaddleOCR phát hiện vùng dòng chữ + VietOCR Camera v4 nhận dạng tiếng Việt
          2. Bộ mô hình PyTorch thống nhất (UnifiedLayout, UnifiedTable, UnifiedTypography, UnifiedVisualAsset) dựng bố cục
          3. Fallback engine nếu PaddleOCR không sẵn sàng
        """
        h, w = img.shape[:2]

        if self.ocr_instance is not None:
            try:
                return self._run_paddle_ocr(
                    img,
                    page_number,
                    w,
                    h,
                    table_ref_img=table_ref_img,
                    restored_img=restored_img,
                )
            except Exception as e:
                import traceback
                LOG.error("Lỗi trong quá trình chạy PaddleOCR: %s. Dùng fallback engine.", e)
                traceback.print_exc()

        return self._run_fallback_ocr(img, page_number, w, h)

    @property
    def can_score_orientation(self) -> bool:
        return (self.ocr_instance is not None) or (self.orient_model is not None)

    @staticmethod
    def _vi_syllable_validity_score(texts: list[str]) -> float:
        """
        Đánh giá độ hợp lệ ngữ âm tiếng Việt thuần tuý (không dùng danh sách từ cố định):
          - Kiểm tra tỷ lệ âm tiết ghép đúng nguyên âm + vần cuối tiếng Việt
          - Phạt chuỗi ký tự vô nghĩa khi ảnh bị lộn ngược (quá nhiều chữ hoa rời rạc hoặc phụ âm không hợp lệ).
        """
        import unicodedata

        joined = unicodedata.normalize("NFC", " ".join((t or "").strip() for t in texts))
        if len(joined) < 4:
            return 0.0
        tokens = [tok.strip(".,;:!?\"'()[]{}-–—") for tok in joined.split()]
        alpha_tokens = [tok for tok in tokens if len(tok) >= 2 and any(ch.isalpha() for ch in tok)]
        if not alpha_tokens:
            return 0.0

        syllable_re = re.compile(
            r"^(?:[bcdfghklmnpqrstvwxzđ]{0,3})"
            r"[aàáảãạăằắẳẵặâầấẩẫậeèéẻẽẹêềếểễệiìíỉĩịoòóỏõọôồốổỗộơờớởỡợuùúủũụưừứửữựyỳýỷỹỵ]{1,3}"
            r"(?:ch|ng|nh|c|m|n|p|t|i|o|u|y)?$"
        )
        vn_diacritics = set("àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ")
        valid_cnt = 0
        dia_tokens = 0
        all_upper_cnt = 0
        for tok in alpha_tokens:
            low = tok.lower()
            if tok.isupper() and len(tok) >= 2:
                all_upper_cnt += 1
            if any(c in vn_diacritics for c in low):
                dia_tokens += 1
            # Tiếng Việt không dùng f, j, w, z trong âm tiết chuẩn và không quá dài một âm tiết
            if len(low) <= 7 and not any(c in "fjwz0123456789" for c in low) and syllable_re.match(low):
                valid_cnt += 1

        valid_ratio = valid_cnt / len(alpha_tokens)
        dia_ratio = min(1.0, dia_tokens / max(1, len(alpha_tokens)) * 1.6)
        upper_ratio = all_upper_cnt / len(alpha_tokens)
        # Văn bản lộn ngược thường cho ra tỷ lệ âm tiết hợp lệ thấp hoặc toàn chữ hoa rời rạc
        score = 0.65 * valid_ratio + 0.35 * (valid_ratio * dia_ratio)
        if upper_ratio > 0.72 and valid_ratio < 0.75:
            score *= 0.45
        return float(max(0.0, min(1.0, score)))

    def score_orientation(self, img: np.ndarray) -> float:
        """
        Chấm điểm "đọc được" của ảnh ở hướng hiện tại (0..1) bằng mạng `DocumentOrientationResNet`
        kết hợp kiểm chứng ngữ âm tiếng Việt tổng quát (tuyệt đối không dùng từ khóa mẫu).
        """
        h, w = img.shape[:2]
        gray_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

        # 1. Điểm AI từ DocumentOrientationResNet trên 6 vùng giàu nét chữ đa tỷ lệ (160x160)
        ai_score = None
        if self.orient_model is not None and torch is not None:
            try:
                scale_ai = min(1.0, 1400.0 / max(h, w))
                g_ai = (
                    cv2.resize(gray_full, None, fx=scale_ai, fy=scale_ai, interpolation=cv2.INTER_AREA)
                    if scale_ai < 1.0
                    else gray_full
                )
                gh, gw = g_ai.shape[:2]
                grad = np.abs(cv2.Sobel(g_ai, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(
                    cv2.Sobel(g_ai, cv2.CV_32F, 0, 1, ksize=3)
                )
                bright_ref = max(130.0, float(np.percentile(g_ai, 75)) - 28.0)
                text_cand_patches = []
                cand_patches = []
                for frac in (0.18, 0.26):
                    win = max(120, min(min(gh, gw) - 8, int(min(gh, gw) * frac)))
                    step = max(32, win // 2)
                    y_min, y_max = int(gh * 0.08), max(int(gh * 0.08) + 1, int(gh * 0.88) - win)
                    x_min, x_max = int(gw * 0.08), max(int(gw * 0.08) + 1, int(gw * 0.88) - win)
                    for yy in range(y_min, y_max + 1, step):
                        for xx in range(x_min, x_max + 1, step):
                            g_win = grad[yy : yy + win, xx : xx + win]
                            p_win = g_ai[yy : yy + win, xx : xx + win]
                            if p_win.size > 0 and float(np.std(p_win)) > 16.0:
                                g_m = float(np.mean(g_win))
                                bright_frac = float((p_win >= bright_ref).mean())
                                cand_patches.append((g_m, p_win))
                                # Ưu tiên vùng chữ có nền giấy sáng rõ (38%..95%), tránh để ảnh minh họa bán sắc đậm (như ảnh rừng job14) chiếm hết 6 patch!
                                if 0.38 <= bright_frac <= 0.95:
                                    text_cand_patches.append((g_m, p_win))
                pool_p = text_cand_patches if len(text_cand_patches) >= 3 else cand_patches
                pool_p.sort(key=lambda item: item[0], reverse=True)
                selected = [p[1] for p in pool_p[:6]]
                if not selected:
                    selected = [cv2.resize(g_ai, (128, 128), interpolation=cv2.INTER_AREA)]
                tensors = []
                for p in selected:
                    p128 = cv2.resize(p, (128, 128), interpolation=cv2.INTER_AREA)
                    if getattr(self, "_using_unified_orient", False):
                        f = p128.astype(np.float32) / 255.0
                        t = np.clip((f - float(f.mean())) / max(0.08, float(f.std())), -3.0, 3.0)
                    else:
                        t = (p128.astype(np.float32) / 255.0 - 0.5) / 0.5
                    tensors.append(t)
                batch_t = torch.from_numpy(np.stack(tensors, axis=0)).unsqueeze(1).to(self.typo_device)
                with torch.inference_mode():
                    logits = self.orient_model(batch_t)
                    probs = torch.softmax(logits, dim=1).cpu().numpy()
                p0 = float(probs[:, 0].mean())
                p2 = float(probs[:, 2].mean())
                p_side = float((probs[:, 1] + probs[:, 3]).mean())
                ai_score = p0 / max(1e-4, p0 + p2 + 0.6 * p_side)
                # Fast-path chất lượng cao: CHỈ cho phép chốt nhanh khi mạng tự tin TUYỆT ĐỐI hướng hiện tại là ĐỨNG THẲNG 0°!
                # Tuyệt đối KHÔNG short-circuit bác bỏ (p0 <= 0.08) mà chưa kiểm chứng ngữ âm tiếng Việt qua DBNet + VietOCR
                # (tránh lỗi trang thơ có ảnh minh họa lớn như job14 bị ảnh rừng lừa xoay ngang 90°!).
                if getattr(self, "_using_unified_orient", False):
                    n_p = len(probs)
                    agree_0 = int((probs[:, 0] >= 0.55).sum())
                    if p0 >= 0.88 and p2 <= 0.08 and p_side <= 0.08 and agree_0 >= max(1, n_p - 1):
                        return float(ai_score)
            except Exception as exc:
                LOG.debug("DocumentOrientationResNet fallback: %s", exc)
                ai_score = None

        # 2. Điểm kiểm chứng dòng ngang + ngữ âm tiếng Việt từ OCR (ưu tiên DB text_detector để đọc đúng chữ trong bảng kẻ)
        phon_score = None
        if self.ocr_instance is not None:
            scale = min(1.0, 1000.0 / max(h, w))
            small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else img
            sh, sw = small.shape[:2]
            horiz_crops = []
            try:
                dt_or, _ = self.ocr_instance.text_detector(small)
                _restore_torch_threads()
                for b_or in (dt_or if dt_or is not None else []):
                    pts_or = np.asarray(b_or, dtype=np.float32)
                    ox1, oy1 = int(max(0, pts_or[:, 0].min())), int(max(0, pts_or[:, 1].min()))
                    ox2, oy2 = int(min(sw, pts_or[:, 0].max())), int(min(sh, pts_or[:, 1].max()))
                    ow, oh = ox2 - ox1, oy2 - oy1
                    if ow > sw * 0.14 and 12 <= oh <= max(72, sh // 10) and ow > oh * 2.2:
                        c_or = small[oy1:oy2, ox1:ox2]
                        if c_or.size > 0:
                            horiz_crops.append((ow, c_or))
            except Exception:
                horiz_crops = []

            if not horiz_crops:
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
                grad_x = cv2.Sobel(gray, cv2.CV_8U, 1, 0, ksize=3)
                _, bw = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(26, sw // 18), 3))
                closed = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)
                contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in contours:
                    x, y, cw, ch = cv2.boundingRect(cnt)
                    if cw > sw * 0.20 and 10 <= ch <= max(64, sh // 12) and cw > ch * 3.0:
                        if int(sh * 0.06) <= y <= int(sh * 0.90):
                            pad_y = max(2, ch // 5)
                            y1, y2 = max(0, y - pad_y), min(sh, y + ch + pad_y)
                            x1, x2 = max(0, x), min(sw, x + cw)
                            crop = small[y1:y2, x1:x2]
                            if crop.size > 0:
                                horiz_crops.append((cw, crop))

            if horiz_crops:
                horiz_crops.sort(key=lambda item: item[0], reverse=True)
                top_crops = [c[1] for c in horiz_crops[:4]]
                if self.viet_recognizer is not None:
                    pil_samples = []
                    for c in top_crops:
                        ch_c, cw_c = c.shape[:2]
                        new_w = min(440, max(32, int(cw_c * (32.0 / max(1, ch_c)))))
                        rs = cv2.resize(c, (new_w, 32), interpolation=cv2.INTER_AREA)
                        pil_samples.append(Image.fromarray(cv2.cvtColor(rs, cv2.COLOR_BGR2RGB)))
                    if torch is not None:
                        with torch.inference_mode():
                            texts = self.viet_recognizer.predict_batch(pil_samples)
                    else:
                        texts = self.viet_recognizer.predict_batch(pil_samples)
                    phon_score = self._vi_syllable_validity_score(texts)
                else:
                    rec_res, _ = self.ocr_instance.text_recognizer(top_crops)
                    _restore_torch_threads()
                    confs = [float(conf) for text, conf in (rec_res or []) if len((text or "").strip()) >= 2]
                    phon_score = float(np.mean(confs)) if confs else 0.0

        if ai_score is not None and phon_score is not None:
            # Khi nhận diện trực tiếp ra các dòng tiếng Việt hợp lệ rõ rệt (phon_score >= 0.65),
            # ưu tiên cao hơn bằng chứng ngữ âm tiếng Việt để không bao giờ lật ngược trang bảng/chữ in hoa!
            if phon_score >= 0.65:
                return float(0.40 * ai_score + 0.60 * phon_score)
            return float(0.55 * ai_score + 0.45 * phon_score)
        if ai_score is not None:
            return float(ai_score)
        return float(phon_score or 0.0)


    def _detect_and_recognize_vietocr(self, img: np.ndarray, width: int) -> list:
        """
        PaddleOCR phát hiện tứ giác từng dòng -> lọc nhiễu lề / gáy sách -> cắt thẳng theo tứ giác
        -> tách đệ quy mọi box bị gộp nhiều dòng dọc -> tách dòng dài tại khoảng trắng giữa các từ
        -> VietOCR đọc trực tiếp từ ảnh thật kèm kiểm định xác suất loại bỏ chữ nháp viết tay.
        Trả về list [poly, (text, confidence)] cùng định dạng PaddleOCR.
        """
        ih, iw = img.shape[:2]
        det_scale = min(1.0, 1280.0 / max(ih, iw))
        det_img = cv2.resize(img, None, fx=det_scale, fy=det_scale, interpolation=cv2.INTER_AREA) if det_scale < 1.0 else img
        # Đệm viền trắng +16px quanh 4 cạnh trước khi đưa vào DBNet để KHÔNG BAO GIỜ bị cắt sót dòng chữ chạm sát mép trên/dưới (vd dòng 1 job15!)
        _det_pad = 16
        det_img_pad = cv2.copyMakeBorder(det_img, _det_pad, _det_pad, _det_pad, _det_pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        dt_boxes, _ = self.ocr_instance.text_detector(det_img_pad)
        _restore_torch_threads()
        if dt_boxes is None or len(dt_boxes) == 0:
            return []
        unpadded_boxes = []
        for b_raw in dt_boxes:
            arr_b = np.asarray(b_raw, dtype=np.float32) - float(_det_pad)
            if det_scale < 1.0:
                arr_b = arr_b / det_scale
            arr_b[:, 0] = np.clip(arr_b[:, 0], 0.0, float(iw - 1))
            arr_b[:, 1] = np.clip(arr_b[:, 1], 0.0, float(ih - 1))
            unpadded_boxes.append(arr_b)
        dt_boxes = unpadded_boxes

        # Ước lượng cột chữ chính [col_left_est, right(y)] từ các dòng rộng trên trang
        clean_wide = []
        wide_lefts = []
        for b in dt_boxes:
            xs = [p[0] for p in b]
            ys = [p[1] for p in b]
            bw = max(xs) - min(xs)
            if bw > width * 0.38 and max(xs) < width * 0.97:
                clean_wide.append((float(np.mean(ys)), float(max(xs))))
                if min(xs) > width * 0.05:
                    wide_lefts.append(float(min(xs)))

        col_left_est = float(np.percentile(wide_lefts, 15)) if len(wide_lefts) >= 3 else width * 0.10

        if len(clean_wide) >= 4:
            ys_w = np.array([p[0] for p in clean_wide])
            xs_w = np.array([p[1] for p in clean_wide])
            mid = len(clean_wide) // 2
            order_idx = np.argsort(ys_w)
            top_half = order_idx[:mid]
            bot_half = order_idx[mid:]
            y1_m, x1_m = float(np.median(ys_w[top_half])), float(np.percentile(xs_w[top_half], 96))
            y2_m, x2_m = float(np.median(ys_w[bot_half])), float(np.percentile(xs_w[bot_half], 96))
            slope = (x2_m - x1_m) / max(1.0, (y2_m - y1_m))
            intercept = x1_m - slope * y1_m
        else:
            slope, intercept = 0.0, width * 0.98

        def _right_margin_at(y_val: float) -> float:
            return slope * y_val + intercept

        is_book_page = len(clean_wide) >= 6
        raw_items = []
        single_line_heights = []
        for b in dt_boxes:
            pts = _order_poly(b)
            xs = pts[:, 0]
            ys = pts[:, 1]
            x1, x2 = float(min(xs)), float(max(xs))
            ym = float(np.mean(ys))
            bw = x2 - x1
            rm = _right_margin_at(ym)

            # Loại bỏ toàn bộ mảnh chữ thuộc trang sách kế bên ở gáy sách mép trái
            if x2 < 65 or (is_book_page and x2 < max(110.0, col_left_est - 25.0)):
                continue
            # Lọc chữ nháp viết tay nằm ngoài lề phải của cột chữ in
            if is_book_page and x1 > rm + 12 and bw < 220:
                continue

            h_box = float(0.5 * (np.linalg.norm(pts[0] - pts[3]) + np.linalg.norm(pts[1] - pts[2])))
            raw_items.append((ym, x1, pts, h_box))
            min_box_h = min(22.0, max(10.0, float(ih) * 0.015))
            if bw > width * 0.15 and min_box_h <= h_box <= ih * 0.036:
                single_line_heights.append(h_box)

        if not raw_items:
            return []

        min_single_h = max(10.0, float(ih) * 0.015)
        max_single_h = max(88.0, float(ih) * 0.036)
        if single_line_heights:
            single_h = float(np.clip(np.median(single_line_heights), min_single_h, max_single_h))
        else:
            all_h = [it[3] for it in raw_items]
            single_h = float(np.clip(np.median(all_h), min_single_h, max_single_h))

        # _rotate_crop cộng thêm 2 * pad_y (~0.32 * single_h), nên dòng đơn thực tế có ch ~ 1.32-1.48 * single_h
        # và box gộp 2 dòng thơ/văn có ch >= 1.42-1.60 * single_h. Dùng ngưỡng kiểm tra sớm split_check_h + kiểm chứng thung lũng mực
        # để tách sạch 100% mọi cặp 2-4 câu thơ/đoạn văn sát nhau mà tuyệt đối không cắt đôi dòng đơn có dấu tiếng Việt!
        split_floor = 42.0 if ih < 1000 else 46.0
        split_thresh = max(split_floor, single_h * 1.54)
        split_check_h = max(36.0 if ih < 1000 else 40.0, single_h * 1.38)

        # Ước lượng độ dốc nghiêng cục bộ (local tilt slope dy/dx) theo vùng Y của trang từ các dòng rộng
        # để chuẩn hóa toạ độ Y chính xác ngay cả khi trang sách hơi cong ở đầu/cuối trang.
        wide_slopes: list[tuple[float, float]] = []
        for ym_s, _, pts_s, _ in raw_items:
            bw_s = float(max(pts_s[:, 0]) - min(pts_s[:, 0]))
            if bw_s > width * 0.30:
                dx_top = float(pts_s[1, 0] - pts_s[0, 0])
                dy_top = float(pts_s[1, 1] - pts_s[0, 1])
                if dx_top > 40.0:
                    wide_slopes.append((float(ym_s), float(np.clip(dy_top / dx_top, -0.12, 0.12))))
        page_tilt_slope = float(np.median([s for _, s in wide_slopes])) if wide_slopes else 0.0

        def _local_tilt_slope(y_q: float) -> float:
            if not wide_slopes:
                return 0.0
            win_y = max(420.0, float(ih) * 0.16)
            near = [s for ym_s, s in wide_slopes if abs(ym_s - y_q) <= win_y]
            if near:
                return float(np.median(near))
            return page_tilt_slope

        def _split_multiline_crop(ym_val: float, pts_arr: np.ndarray, crop_img: np.ndarray) -> list[tuple[float, np.ndarray, np.ndarray]]:
            """Tách đệ quy một box bị DBNet gộp dọc (2..N dòng) thành từng dòng đơn độc lập mà tuyệt đối không cắt đôi dòng đơn."""
            ch, cw = crop_img.shape[:2]
            if ch <= split_check_h or cw <= 24:
                return [(ym_val, pts_arr, crop_img)]

            gray = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY) if crop_img.ndim == 3 else crop_img
            _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            # Dùng tổng mực toàn chiều ngang (full_row_ink) để đếm dòng hoạt động (không bao giờ đánh rơi câu thơ ngắn!),
            # đồng thời dùng phân vị 30% trên các cột dọc CÓ CHỮ Ở CẢ NỬA TRÊN & NỬA DƯỚI để chân chữ 'g, y, p' chạm dấu 'ắ, ồ, ể'
            # tại 1-2 vị trí không bao giờ lấp mất thung lũng trắng giữa 2 câu thơ in nghiêng!
            full_row_ink = ink.sum(axis=1).astype(np.float32)
            row_proj = full_row_ink
            if cw >= 72 and ch >= 36:
                n_slices = 8
                x_start, x_end = int(cw * 0.06), max(int(cw * 0.06) + n_slices, int(cw * 0.94))
                sl_w = max(6, (x_end - x_start) // n_slices)
                shared_cols = []
                mid_y = ch // 2
                for si in range(n_slices):
                    sx0 = x_start + si * sl_w
                    sx1 = min(cw, sx0 + sl_w)
                    if sx1 - sx0 < 5:
                        continue
                    col_mean = ink[:, sx0:sx1].mean(axis=1).astype(np.float32)
                    if float(col_mean[:mid_y].sum()) >= 1.5 and float(col_mean[mid_y:].sum()) >= 1.5:
                        shared_cols.append(col_mean)
                if len(shared_cols) >= 3:
                    col_mat = np.stack(shared_cols, axis=1)
                    row_proj = (np.percentile(col_mat, 30, axis=1) * float(cw * 0.35)).astype(np.float32)
                else:
                    core_ink = cv2.erode(ink, np.ones((1, 3), dtype=np.uint8))
                    row_proj = (0.65 * core_ink.sum(axis=1) + 0.35 * full_row_ink).astype(np.float32)
            if len(row_proj) >= 5:
                row_proj_smooth = np.convolve(row_proj, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
            else:
                row_proj_smooth = row_proj

            min_active = max(7, int(single_h * 0.22))
            active_row_thr = max(2.0, float(cw) * 0.014)
            bands: list[tuple[int, int]] = []
            queue = [(0, ch)]
            while queue:
                y0, y1 = queue.pop(0)
                span = y1 - y0
                if span <= split_check_h:
                    bands.append((y0, y1))
                    continue
                # Tìm thung lũng khoảng trắng giữa dòng đầu tiên và phần còn lại
                s_lo = y0 + int(max(15.0, min(single_h * 0.58, span * 0.30)))
                s_hi = min(y1 - int(max(15.0, min(single_h * 0.55, span * 0.30))), y0 + int(max(single_h * 1.45, span * 0.70)))
                if s_hi <= s_lo + 2:
                    s_lo = y0 + int(span * 0.32)
                    s_hi = y0 + int(span * 0.68)
                if s_hi <= s_lo + 1:
                    bands.append((y0, y1))
                    continue
                rel_min_idx = int(np.argmin(row_proj_smooth[s_lo:s_hi]))
                split_y = s_lo + rel_min_idx
                top_peak = float(np.max(row_proj_smooth[y0:split_y])) if split_y > y0 else 0.0
                bot_peak = float(np.max(row_proj_smooth[split_y:y1])) if y1 > split_y else 0.0
                min_val = float(row_proj_smooth[split_y])
                top_act = int((full_row_ink[y0:split_y] > active_row_thr).sum())
                bot_act = int((full_row_ink[split_y:y1] > active_row_thr).sum())
                # Khi chiều cao chỉ ở vùng giao thoa (split_check_h .. 1.85*single_h), bắt buộc cả 2 nửa đều có thân chữ thật
                # và thung lũng giữa 2 đỉnh sâu rõ rệt để tuyệt đối không cắt rời dấu mũ tiếng Việt khỏi thân chữ!
                if span <= split_thresh:
                    if (
                        top_act < min_active
                        or bot_act < min_active
                        or min(top_peak, bot_peak) < max(2.5, 0.36 * max(top_peak, bot_peak))
                        or min_val > 0.36 * max(1.0, min(top_peak, bot_peak))
                    ):
                        bands.append((y0, y1))
                        continue
                elif span < single_h * 1.88:
                    if (
                        top_act < max(6, min_active - 1)
                        or bot_act < max(6, min_active - 1)
                        or min_val > 0.52 * max(1.0, min(top_peak, bot_peak))
                    ):
                        bands.append((y0, y1))
                        continue
                queue.insert(0, (split_y, y1))
                queue.insert(0, (y0, split_y))

            tl, tr, br, bl = pts_arr[0], pts_arr[1], pts_arr[2], pts_arr[3]
            top_y_page = float(min(pts_arr[:, 1]))
            bot_y_page = float(max(pts_arr[:, 1]))
            out_parts = []
            min_part_h = max(18, int(single_h * 0.62)) if cw >= 180 else 15
            for y0, y1 in bands:
                part_h = y1 - y0
                if part_h < min_part_h:
                    continue
                active = int((full_row_ink[y0:y1] > active_row_thr).sum())
                if active < min_active:
                    continue
                # Chặn lát cắt nửa chữ bị lọt vào biên pad_y từ dòng kề trên/dưới (vd 26px đỉnh dòng 2 lọt vào đáy box dòng 1 trên job7 ->
                # gây ảo giác "CHU THU THA MAN 11.11" và đè mất dòng 2 đầy đủ!):
                # Bất kỳ băng tách nào chạm sát mép trên (y0<=3) hoặc mép dưới (y1>=ch-3) với mực bị cắt ngang thân chữ tại mép
                # VÀ chiều cao < max(32, 0.96 * single_h) đều là phần chữ lọt từ dòng kề (dòng kề đó đã có box DBNet đầy đủ riêng) -> BỎ!
                if len(bands) >= 2 and cw >= 180 and part_h < max(32.0, single_h * 0.96):
                    touches_top_clipped = (y0 <= 3 and float(full_row_ink[y0 : min(y1, y0 + 3)].max()) > active_row_thr * 1.15)
                    touches_bot_clipped = (y1 >= ch - 3 and float(full_row_ink[max(y0, y1 - 3) : y1].max()) > active_row_thr * 1.15)
                    if touches_top_clipped or touches_bot_clipped:
                        continue
                r0 = float(y0) / max(1.0, float(ch))
                r1 = float(y1) / max(1.0, float(ch))
                p_tl = tl + r0 * (bl - tl)
                p_tr = tr + r0 * (br - tr)
                p_br = tr + r1 * (br - tr)
                p_bl = tl + r1 * (bl - tl)
                sub_poly = np.array([p_tl, p_tr, p_br, p_bl], dtype=np.float32)
                sub_crop = crop_img[max(0, y0 - 2):min(ch, y1 + 2), :]
                sub_ym = top_y_page + 0.5 * (r0 + r1) * (bot_y_page - top_y_page)
                out_parts.append((sub_ym, sub_poly, sub_crop))

            return out_parts if out_parts else [(ym_val, pts_arr, crop_img)]

        # Bước 1: Cắt thẳng và tách mọi box gộp nhiều dòng thành danh sách dòng đơn
        single_items = []
        for ym, _, pts, _ in raw_items:
            crop = _rotate_crop(img, pts)
            ch, cw = crop.shape[:2]
            if ch < 8 or cw < 8 or ch > cw * 2.5:
                continue
            parts = _split_multiline_crop(ym, pts, crop)
            for sub_y, sub_poly, sub_crop in parts:
                sch, scw = sub_crop.shape[:2]
                if sch < 8 or scw < 8 or sch > scw * 2.8:
                    continue
                # Lọc bỏ box bóng chữ thấu mực rất mờ trên ảnh scan lớn (không có lõi nét chữ mặt trước)
                if max(ih, width) >= 900:
                    sc_gray = cv2.cvtColor(sub_crop, cv2.COLOR_BGR2GRAY) if sub_crop.ndim == 3 else sub_crop
                    p5_ink = float(np.percentile(sc_gray, 5))
                    p85_bg = float(np.percentile(sc_gray, 85))
                    if p5_ink > 152.0 and (p85_bg - p5_ink) < 62.0:
                        continue
                sxs = sub_poly[:, 0]
                sx1, sx2 = float(min(sxs)), float(max(sxs))
                # Chỉ lọc chữ trang kế bên nhô ra TRÁI hẳn cột lề trái thực tế (khi trang sách có lề trái rộng >= 120px);
                # KHÔNG dùng ngưỡng cứng 110px (từng xóa nhầm các dòng ngắn sát lề trái như "hiện./.", "Nơi nhận:", "- Như trên;" trên job10!).
                if is_book_page and col_left_est >= 120.0 and sx2 < (col_left_est - 25.0):
                    continue
                sxm = 0.5 * (sx1 + sx2)
                loc_slope = _local_tilt_slope(float(sub_y))
                sub_y_norm = float(sub_y) - loc_slope * (sxm - col_left_est)
                single_items.append((sub_y_norm, float(sub_y), sx1, sx2, sub_poly, sub_crop))

        if not single_items:
            return []

        # Bước 2: Sắp xếp theo toạ độ Y đã bù góc nghiêng trang (sub_y_norm),
        #         trước tiên HỢP NHẤT các lát dấu thanh siêu mỏng bị DBNet cắt rời phía trên thân chữ (vd "Giấu niềm đau" trên N3
        #         bị tách dấu thành lát 13px sinh rác "Sa - & 15.. 1. 1. 22 2..." và làm mất dấu dòng bên dưới!),
        #         rồi khử trùng lặp và gom các mảnh cùng 1 dòng ngang.
        single_items.sort(key=lambda it: it[0])
        if len(single_items) >= 2:
            merged_diacritics: list[tuple[float, float, float, float, np.ndarray, np.ndarray]] = []
            consumed_sl = set()
            max_sliver_h = max(15.5, single_h * 0.52)
            for idx_s, it_s in enumerate(single_items):
                if idx_s in consumed_sl:
                    continue
                syn_s, syr_s, sx1_s, sx2_s, poly_s, crop_s = it_s
                sy0_s, sy1_s = float(poly_s[:, 1].min()), float(poly_s[:, 1].max())
                sh_s = sy1_s - sy0_s
                sw_s = max(1.0, sx2_s - sx1_s)
                if sh_s <= max_sliver_h:
                    # Tìm dòng chính nằm ngay sát bên dưới cùng khoảng X (chồng lấn >= 45% bề rộng lát dấu)
                    best_target = -1
                    for idx_m in range(idx_s + 1, min(len(single_items), idx_s + 8)):
                        if idx_m in consumed_sl:
                            continue
                        syn_m, syr_m, sx1_m, sx2_m, poly_m, crop_m = single_items[idx_m]
                        sy0_m, sy1_m = float(poly_m[:, 1].min()), float(poly_m[:, 1].max())
                        sh_m = sy1_m - sy0_m
                        if sh_m < sh_s * 1.05:
                            continue
                        v_gap_sm = sy0_m - sy1_s
                        if -6.0 <= v_gap_sm <= 11.0:
                            x_ov_sm = min(sx2_s, sx2_m) - max(sx1_s, sx1_m)
                            if x_ov_sm >= 0.45 * min(sw_s, max(1.0, sx2_m - sx1_m)):
                                best_target = idx_m
                                break
                    if best_target >= 0:
                        syn_m, syr_m, sx1_m, sx2_m, poly_m, _ = single_items[best_target]
                        new_poly = poly_m.copy()
                        new_top = min(float(poly_m[0, 1]), float(poly_s[0, 1]))
                        new_top_r = min(float(poly_m[1, 1]), float(poly_s[1, 1]))
                        new_poly[0, 1] = new_top
                        new_poly[1, 1] = new_top_r
                        new_crop = _rotate_crop(img, new_poly)
                        new_yr = 0.5 * (float(new_poly[:, 1].min()) + float(new_poly[:, 1].max()))
                        new_yn = new_yr - _local_tilt_slope(new_yr) * (0.5 * (sx1_m + sx2_m) - col_left_est)
                        single_items[best_target] = (new_yn, new_yr, sx1_m, sx2_m, new_poly, new_crop)
                        consumed_sl.add(idx_s)
                        continue
                merged_diacritics.append(it_s)
            single_items = merged_diacritics
            single_items.sort(key=lambda it: it[0])
        line_clusters: list[list[tuple[float, float, float, float, np.ndarray, np.ndarray]]] = []
        for item in single_items:
            sub_y_norm, sub_y_raw, sx1, sx2, sub_poly, sub_crop = item
            sw = max(1.0, sx2 - sx1)
            placed = False
            for cluster in line_clusters:
                mean_y_norm = float(np.mean([c[0] for c in cluster]))
                # Khôi phục ngưỡng gom hàng chuẩn 0.42 * single_h để tránh dính 2 dòng sát nhau ở chân trang
                if abs(sub_y_norm - mean_y_norm) < single_h * 0.42:
                    # Kiểm tra có trùng lặp ngang với mảnh đã có trong dòng không
                    is_dup = False
                    for idx_c, (cyn, cyr, cx1, cx2, cpoly, ccrop) in enumerate(cluster):
                        ew = max(1.0, cx2 - cx1)
                        x_ov = min(sx2, cx2) - max(sx1, cx1)
                        if x_ov > 0.42 * min(sw, ew) and abs(sub_y_norm - cyn) < single_h * 0.40:
                            # Ưu tiên giữ mảnh đầy đủ chiều cao dòng (không bao giờ để lát cắt mỏng 24-26px đè mất dòng thật 36-50px!)
                            sh_new = float(sub_poly[:, 1].max() - sub_poly[:, 1].min())
                            eh_old = float(cpoly[:, 1].max() - cpoly[:, 1].min())
                            if (sh_new > eh_old * 1.12 and eh_old < single_h * 0.82) or (sw > ew * 1.08 and sh_new >= eh_old * 0.88):
                                cluster[idx_c] = item
                            is_dup = True
                            break
                    if not is_dup:
                        cluster.append(item)
                    placed = True
                    break
            if not placed:
                line_clusters.append([item])

        # Sắp xếp các dòng theo Y đã bù nghiêng và tách các cụm cột nằm cách xa nhau theo phương ngang
        line_clusters.sort(key=lambda cl: float(np.mean([c[0] for c in cl])))
        col_gap_thresh = max(1.8 * single_h, float(width) * 0.045)

        # Bước 3: Chuẩn bị danh sách ảnh từng cụm/dòng đưa vào VietOCR theo batch (không gộp ngang qua khe cột)
        line_polys: list[np.ndarray] = []
        line_y_norms: list[float] = []
        line_piece_ranges: list[tuple[int, int]] = []
        all_pil_pieces: list[Image.Image] = []
        all_bgr_pieces: list[np.ndarray] = []

        for cluster in line_clusters:
            cluster.sort(key=lambda c: c[2])
            col_sub_clusters: list[list[tuple[float, float, float, float, np.ndarray, np.ndarray]]] = []
            for item in cluster:
                _, _, sx1, _, _, _ = item
                if not col_sub_clusters:
                    col_sub_clusters.append([item])
                else:
                    prev_x2 = col_sub_clusters[-1][-1][3]
                    if (sx1 - prev_x2) > col_gap_thresh:
                        col_sub_clusters.append([item])
                    else:
                        col_sub_clusters[-1].append(item)

            for g_idx, sub_cl in enumerate(col_sub_clusters):
                if not sub_cl:
                    continue
                sub_x1 = sub_cl[0][2]
                sub_x2 = sub_cl[-1][3]
                sub_w = sub_x2 - sub_x1
                # Lọc bỏ mảnh chữ nháp quá hẹp nằm tuốt ở rìa phải ngoài cột văn bản
                if g_idx > 0 and sub_w < min(180.0, float(width) * 0.12) and sub_x1 > float(width) * 0.86:
                    continue

                if len(sub_cl) == 1:
                    merged_poly = sub_cl[0][4]
                else:
                    p_first = sub_cl[0][4]
                    p_last = sub_cl[-1][4]
                    merged_poly = np.array([p_first[0], p_last[1], p_last[2], p_first[3]], dtype=np.float32)

                def _normalize_ocr_line_contrast(seg_arr: np.ndarray) -> np.ndarray:
                    """
                    Wave 19: Khử bóng 2D cục bộ (cả gradient bóng ngang, dọc lẫn chéo) dọc theo từng dòng chữ
                    để mọi ký tự, dấu thanh và dấu gạch ngang (-/–/—) trong vùng bóng tối sâu rõ nét ngang vùng sáng.
                    """
                    sh_n, sw_n = seg_arr.shape[:2]
                    if sh_n < 10 or sw_n < 12:
                        return seg_arr
                    g_n = cv2.cvtColor(seg_arr, cv2.COLOR_BGR2GRAY) if seg_arr.ndim == 3 else seg_arr
                    col_p90 = np.percentile(g_n, 90, axis=0).astype(np.float32)
                    row_p90 = np.percentile(g_n, 90, axis=1).astype(np.float32)
                    need_2d = (
                        float(col_p90.min()) < 236.0
                        or (float(col_p90.max()) - float(col_p90.min())) >= 24.0
                        or (float(row_p90.max()) - float(row_p90.min())) >= 24.0
                        or float(np.percentile(g_n, 25)) < 170.0
                    )
                    if need_2d:
                        kx_2d = max(15, min(sw_n | 1, 31))
                        ky_2d = max(9, min(sh_n | 1, 19))
                        bg_2d = cv2.morphologyEx(
                            g_n,
                            cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kx_2d, ky_2d)),
                        ).astype(np.float32)
                        bg_2d = cv2.GaussianBlur(bg_2d, (0, 0), sigmaX=4.0, sigmaY=2.5)
                        bg_2d = np.maximum(bg_2d, 26.0)
                        norm_g = np.clip((g_n.astype(np.float32) / bg_2d) * 252.0, 0.0, 255.0)
                        # Đẩy độ rõ nét chữ & dấu mảnh nếu tương phản bị nén trong bóng tối sâu
                        p5_n = float(np.percentile(norm_g, 5))
                        if p5_n > 68.0:
                            gain = min(1.85, 190.0 / max(40.0, 255.0 - p5_n))
                            norm_g = np.clip(255.0 - (255.0 - norm_g) * gain, 0.0, 255.0)
                        # Làm sạch nhiễu nền nhẹ (> 234 -> đẩy mượt lên 255) mà giữ nguyên 100% nét chữ/dấu/gạch ngang
                        bg_push = np.clip((norm_g - 234.0) / 14.0, 0.0, 1.0)
                        norm_g = norm_g * (1.0 - bg_push) + 255.0 * bg_push
                        out_u8 = np.clip(norm_g, 0.0, 255.0).astype(np.uint8)
                        return cv2.cvtColor(out_u8, cv2.COLOR_GRAY2BGR) if seg_arr.ndim == 3 else out_u8
                    return seg_arr

                def _tight_frame_ocr_seg(seg_arr: np.ndarray) -> np.ndarray:
                    """
                    Co khung trên/dưới quanh đúng thân dòng chữ trung tâm:
                    - Nếu biên trên/dưới của mảnh cắt bị lọt chân chữ của dòng kề trên hoặc đỉnh chữ của dòng kề dưới
                      (cách thân dòng trung tâm bởi khe trắng rõ >= 2px, như dòng sát nhau trên job7), CẮT SẠCH phần lọt dòng kề
                      để không làm biến dạng dấu ngoặc kép / dấu thanh hay gây ảo giác ký tự!
                    - Giữ đệm +5px sát khe trắng để bảo toàn 100% dấu sắc/hỏi/mũ/nặng đơn lẻ!
                    """
                    seg_arr = _normalize_ocr_line_contrast(seg_arr)
                    sh_s, sw_s = seg_arr.shape[:2]
                    if sh_s < 14 or sw_s < 10:
                        return seg_arr
                    g_s = cv2.cvtColor(seg_arr, cv2.COLOR_BGR2GRAY) if seg_arr.ndim == 3 else seg_arr
                    p85_s = float(np.percentile(g_s, 85))
                    thr_s = max(45.0, p85_s - 22.0)
                    row_ink_s = (g_s < thr_s).sum(axis=1)
                    # Nếu mảnh cắt rộng & cao bất thường (>= 42px) do lọt rìa dòng trên/dưới vào pad_y,
                    # tìm băng mực chính nằm qua tâm dọc `sh_s // 2` và cắt tại thung lũng trắng sạch đầu tiên ở 2 đầu!
                    if sh_s >= 42 and sw_s >= 120:
                        mid_r = sh_s // 2
                        mid_lo = max(0, int(sh_s * 0.25))
                        mid_hi = min(sh_s, int(sh_s * 0.75))
                        core_peak = float(row_ink_s[mid_lo:mid_hi].max()) if mid_hi > mid_lo else float(row_ink_s.max())
                        valley_thr = max(2.0, min(core_peak * 0.06, sw_s * 0.008))
                        if core_peak >= max(8.0, sw_s * 0.04):
                            # Tìm đỉnh mực gần tâm nhất
                            peak_y = mid_lo + int(np.argmax(row_ink_s[mid_lo:mid_hi]))
                            # Quét lên trên tìm khe trắng liên tục (>= 2 hàng <= valley_thr) nằm ở nửa trên phía trên thân chữ
                            cut_top = 0
                            z_run = 0
                            for ry in range(peak_y - 1, -1, -1):
                                if row_ink_s[ry] <= valley_thr:
                                    z_run += 1
                                    if z_run >= 2 and (peak_y - ry) >= 10:
                                        # Kiểm tra có mực lọt dòng trên nằm ở phía trên khe trắng này không
                                        if ry > 0 and float(row_ink_s[:ry].max()) >= max(5.0, sw_s * 0.02):
                                            cut_top = ry + 1
                                            break
                                else:
                                    z_run = 0
                            # Quét xuống dưới tìm khe trắng liên tục (>= 2 hàng <= valley_thr) ngăn với dòng kề dưới
                            cut_bot = sh_s
                            z_run = 0
                            for ry in range(peak_y + 1, sh_s):
                                if row_ink_s[ry] <= valley_thr:
                                    z_run += 1
                                    if z_run >= 2 and (ry - peak_y) >= 10:
                                        if ry + 1 < sh_s and float(row_ink_s[ry + 1 :].max()) >= max(5.0, sw_s * 0.02):
                                            cut_bot = ry
                                            break
                                else:
                                    z_run = 0
                            if (cut_top > 0 or cut_bot < sh_s) and (cut_bot - cut_top) >= 18:
                                seg_arr = seg_arr[cut_top:cut_bot, :]
                                sh_s = seg_arr.shape[0]
                                g_s = cv2.cvtColor(seg_arr, cv2.COLOR_BGR2GRAY) if seg_arr.ndim == 3 else seg_arr
                                p85_s = float(np.percentile(g_s, 85))
                                thr_s = max(45.0, p85_s - 22.0)
                                row_ink_s = (g_s < thr_s).sum(axis=1)
                    nz_s = np.where(row_ink_s >= 2)[0]
                    if len(nz_s) >= 6:
                        y0_s = max(0, int(nz_s[0]) - 5)
                        y1_s = min(sh_s, int(nz_s[-1]) + 5)
                        if (y1_s - y0_s) >= 14:
                            return seg_arr[y0_s:y1_s, :]
                    return seg_arr

                def _split_wide_line_at_word_gaps(seg_arr: np.ndarray, max_scaled_w: float = 505.0) -> list[np.ndarray]:
                    """
                    Tách dòng siêu rộng (vd trang sách 1350x42px, nat_w > 505px) thành 2-3 mảnh tại ĐÚNG KHE TRẮNG RỘNG GIỮA TỪ
                    (ưu tiên khe >= 5px và cộng biên ±2px tránh cắt xén chữ in nghiêng hoặc dấu `!` nghiêng!).
                    """
                    framed = _tight_frame_ocr_seg(seg_arr)
                    fh, fw = framed.shape[:2]
                    nat_w = fw * (32.0 / float(max(1, fh)))
                    if nat_w <= max_scaled_w or fw < 440:
                        return [framed]

                    n_chunks = max(2, int(np.ceil(nat_w / 420.0)))
                    g_f = cv2.cvtColor(framed, cv2.COLOR_BGR2GRAY) if framed.ndim == 3 else framed
                    # Chỉ chiếu mực ở thân chữ [18%..76%] để đường gạch chân liền nét ở đáy không bít khe giữa từ
                    y_core0, y_core1 = int(fh * 0.18), max(int(fh * 0.18) + 4, int(fh * 0.76))
                    core = g_f[y_core0:y_core1, :]
                    p85_c = float(np.percentile(core, 85))
                    thr_c = max(40.0, p85_c - 24.0)
                    col_ink = (core < thr_c).sum(axis=0)

                    # Tìm toàn bộ khe trắng giữa các từ (ưu tiên khe rộng >= 5px, tránh khe hẹp 3px cạnh dấu câu `!` / `..!`)
                    gaps: list[tuple[int, int]] = []  # (center_x, gap_width)
                    for min_g in (5, 3):
                        in_gap = False
                        g_start = 0
                        for x_i, v_c in enumerate(col_ink):
                            if v_c <= 0:
                                if not in_gap:
                                    in_gap = True
                                    g_start = x_i
                            else:
                                if in_gap:
                                    g_len = x_i - g_start
                                    if g_len >= min_g:
                                        gaps.append(((g_start + x_i) // 2, g_len))
                                    in_gap = False
                        if gaps:
                            break
                    if not gaps:
                        # Fallback nhẹ cho ảnh hơi mờ: cho phép col_ink <= 1
                        in_gap = False
                        for x_i, v_c in enumerate(col_ink):
                            if v_c <= 1:
                                if not in_gap:
                                    in_gap = True
                                    g_start = x_i
                            else:
                                if in_gap:
                                    g_len = x_i - g_start
                                    if g_len >= 4:
                                        gaps.append(((g_start + x_i) // 2, g_len))
                                    in_gap = False

                    cuts = [0]
                    for k_c in range(1, n_chunks):
                        target_x = int(round(fw * k_c / float(n_chunks)))
                        prev_cut = cuts[-1]
                        lo_x = max(prev_cut + 140, target_x - 140)
                        hi_x = min(fw - 120, target_x + 140)
                        if hi_x <= lo_x:
                            continue
                        cand_gaps = [g for g in gaps if lo_x <= g[0] <= hi_x]
                        if cand_gaps:
                            # Ưu tiên khe trắng rộng (khoảng trắng giữa từ thật) gần vị trí mục tiêu
                            best_g = max(cand_gaps, key=lambda g: g[1] * 3.0 - abs(g[0] - target_x) * 0.08)
                            cuts.append(best_g[0])
                        else:
                            best_x = lo_x + int(np.argmin(col_ink[lo_x:hi_x]))
                            cuts.append(best_x)
                    cuts.append(fw)

                    out_segs = []
                    for a_x, b_x in zip(cuts[:-1], cuts[1:]):
                        if b_x - a_x < 16:
                            continue
                        # Nới nhẹ ±2px ở mép cắt để không chém đứt đỉnh chữ in nghiêng hoặc dấu `!` sát khoảng trắng
                        pa_x = max(0, a_x - 2) if a_x > 0 else 0
                        pb_x = min(fw, b_x + 2) if b_x < fw else fw
                        sub_s = _tight_frame_ocr_seg(framed[:, pa_x:pb_x])
                        out_segs.append(sub_s)
                    return out_segs if out_segs else [framed]

                cluster_y_norm = float(np.mean([c[0] for c in sub_cl]))
                start_idx = len(all_pil_pieces)
                for _, _, _, _, _, seg_crop in sub_cl:
                    for sub_seg in _split_wide_line_at_word_gaps(seg_crop):
                        wch, wcw = sub_seg.shape[:2]
                        nw = min(512, max(32, int(round(wcw * (32.0 / max(1, wch))))))
                        rs_crop = cv2.resize(sub_seg, (nw, 32), interpolation=cv2.INTER_AREA)
                        all_pil_pieces.append(Image.fromarray(cv2.cvtColor(rs_crop, cv2.COLOR_BGR2RGB)))
                        all_bgr_pieces.append(sub_seg)
                end_idx = len(all_pil_pieces)
                if end_idx > start_idx:
                    line_polys.append(merged_poly)
                    line_y_norms.append(cluster_y_norm)
                    line_piece_ranges.append((start_idx, end_idx))

        if not all_pil_pieces:
            return []

        try:
            from vietnamese_syllable_validator import invalid_syllables
        except ImportError:
            from worker.vietnamese_syllable_validator import invalid_syllables

        def _has_repetition_loop(txt_check: str) -> bool:
            ws = [w.lower().strip(".,;:!?\"'()") for w in (txt_check or "").split() if w.strip()]
            if len(ws) < 6:
                return False
            # Lặp liên tiếp 1 từ >= 3 lần hoặc 2 từ >= 3 lần (ảo giác Seq2Seq attention collapse)
            run = 1
            for i_w in range(1, len(ws)):
                if ws[i_w] == ws[i_w - 1] and len(ws[i_w]) >= 2:
                    run += 1
                    if run >= 3:
                        return True
                else:
                    run = 1
            for i_w in range(0, len(ws) - 5):
                if ws[i_w : i_w + 2] == ws[i_w + 2 : i_w + 4] == ws[i_w + 4 : i_w + 6]:
                    return True
            if len(ws) >= 12 and (len(set(ws)) / float(len(ws))) < 0.42:
                return True
            # Bắt ảo giác tiếng Anh toàn chữ hoa đặc trưng của Base VietOCR khi 2 dòng nghiêng dính nhau
            import re as _re_hl
            if _re_hl.search(r"\b(?:CONTERS\w*|CONTERTER\w*|LITURAT\w*)\b", txt_check or ""):
                return True
            return False

        def _is_nonsense_hallucination(txt_check: str, conf_val: float) -> bool:
            """
            Nhận diện các chuỗi ký tự vô nghĩa do Seq2Seq sinh ảo giác khi đọc lát cắt quá mỏng hoặc vùng mờ
            (vd "QUAU TUY THU THUY 1.......1" với conf=0.361, chuỗi dấu chấm/ký tự lặp bất thường).
            """
            s_chk = (txt_check or "").strip()
            if not s_chk:
                return True
            # 1. Chuỗi chấm dài vô nghĩa (>= 4 dấu chấm dính chữ số/ký tự) khi độ tin cậy thấp (< 0.68)
            if conf_val < 0.68 and re.search(r"\.{4,}", s_chk):
                # Giữ lại dòng mục lục thật kiểu "Chương 1: Giới thiệu .......... 12" (chỉ có 1 cụm chấm cuối trước số trang và >= 2 từ tiếng Việt hợp lệ)
                is_valid_toc = bool(re.match(r"^.{4,}\s*\.{4,}\s*\d{1,4}\s*$", s_chk)) and len(invalid_syllables(re.sub(r"\.{2,}", " ", s_chk), allow_loanwords=True)) == 0
                if not is_valid_toc:
                    return True
            # 2. Chuỗi toàn chữ HOA không dấu tiếng Việt vô nghĩa ở độ tin cậy thấp (< 0.62)
            if conf_val < 0.62:
                toks_n = [t.strip(".,;:!?()\"'“”‘’[]-_") for t in s_chk.split() if t.strip(".,;:!?()\"'“”‘’[]-_")]
                alpha_toks_n = [t for t in toks_n if any(ch.isalpha() for ch in t)]
                if len(alpha_toks_n) >= 3:
                    ascii_upper = sum(1 for t in alpha_toks_n if t.isascii() and t.isupper())
                    inv_n = len(invalid_syllables(s_chk, allow_loanwords=True))
                    if ascii_upper >= max(3, int(len(alpha_toks_n) * 0.75)) and (inv_n >= 1 or re.search(r"\.{3,}|[,;:!?]{3,}", s_chk)):
                        return True
                    # Tỷ lệ từ sai chính tả / vô nghĩa quá cao ở độ tin cậy thấp
                    if (inv_n / float(len(alpha_toks_n))) >= 0.50 and conf_val < 0.56:
                        return True
            # 3. Chuỗi chứa quá nhiều ký tự lặp/lẫn tạp ở độ tin cậy thấp (< 0.52)
            if conf_val < 0.52 and re.search(r"(.)\1{4,}", s_chk):
                return True
            # 4. Chuỗi rác toàn dấu câu + chữ số rời rạc không có chữ cái nào (vd "!..: 3.!" từ hạt bụi đáy trang)
            if not any(ch.isalpha() for ch in s_chk):
                punct_cnt_n = sum(1 for ch in s_chk if ch in "!?:;,.")
                digit_cnt_n = sum(1 for ch in s_chk if ch.isdigit())
                if punct_cnt_n >= 3 and (digit_cnt_n <= 2 or conf_val < 0.78) and not re.match(r"^\d{1,2}[./-]\d{1,2}[./-]\d{2,4}$", s_chk):
                    return True
            return False

        n_pieces = len(all_pil_pieces)
        indexed_pieces = list(enumerate(all_pil_pieces))
        indexed_pieces.sort(key=lambda item: item[1].size[0])
        piece_texts = [""] * n_pieces
        piece_probs = [0.92] * n_pieces

        # Nhóm các mảnh có chiều rộng sát nhau (chênh lệch <= 18% hoặc tối đa 6 ảnh/batch)
        # để VietOCR process_input không kéo giãn chiều ngang làm biến dạng chữ hoa / dấu tiếng Việt.
        _BUCKET_MAX = 8
        width_buckets: list[list[tuple[int, Image.Image]]] = []
        for idx_item in indexed_pieces:
            w_cur = idx_item[1].size[0]
            if (
                not width_buckets
                or len(width_buckets[-1]) >= _BUCKET_MAX
                or w_cur > width_buckets[-1][0][1].size[0] * 1.18
            ):
                width_buckets.append([idx_item])
            else:
                width_buckets[-1].append(idx_item)

        _SYM_SET = frozenset("!@#$%^&*()_+-=[]{}|<>~/\\")
        _FT_HIGH_RISK_SYM = frozenset("!@#$%^&*+=[]{}|<>~")
        _EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
        _PUNCT_SIG_SET = frozenset("!@-:;\"',.?()/*")
        _EMAIL_HINT_RE = re.compile(
            r"@|\b(?:email|mail|gmail|yahoo|outlook|hotmail)\b|\(\s*[aA]?\s*\)|\.[a-zA-Z]{2,4}(?:\s|$|[,;!?])",
            re.IGNORECASE,
        )
        _DUAL_CONF_THR = float(os.environ.get("VIETOCR_DUAL_CONF_THR", "0.82"))

        def _punct_sig(s_in: str) -> str:
            return "".join(ch for ch in (s_in or "") if ch in _PUNCT_SIG_SET)

        def _sanitize_spurious_punct(cand_t: str, peer_t: str = "") -> str:
            return sanitize_punctuation_and_symbols(cand_t, peer_t)

        def _verify_edge_punct_visually(txt_in: str, pil_im: Image.Image) -> str:
            """
            Kiểm định trực quan (thuần OpenCV, <0.2ms/dòng) các ký tự dấu đầu/cuối dòng hay bị Seq2Seq nhầm:
              1. Đầu dòng `! <Từ>` không có dấu `"` đóng: nếu nét mực đầu dòng nhỏ gọn ở nửa trên -> `* <Từ>`;
                 nếu là gạch ngang dẹt ở giữa dòng -> `- <Từ>` (vd `* Loại một:` bị đọc nhầm `! Loại một:`).
              2. Cuối dòng thừa ` "` (ngoặc kép lẻ) hoặc ` l` / ` 1` sau khoảng trắng: nếu nét mực cuối dòng
                 cao gầy chạm đáy dòng (`h/w >= 1.75`, `rel_bot >= 0.78`) -> dấu chấm than `!` (`mất thôi!`).
            """
            s_v = (txt_in or "").strip()
            if not s_v:
                return s_v
            check_lead_bang = (
                bool(re.match(r"^!{1,2}\s+[A-ZÀ-Ỹa-zà-ỹ]", s_v))
                and '"' not in s_v
            )
            check_trail_bang = (
                (s_v.count('"') % 2 == 1 and bool(re.search(r'[a-zà-ỹ]\s+"$', s_v)))
                or bool(re.search(r'[a-zà-ỹ]{2,}\s+[l1tI]$', s_v))
            )
            if not check_lead_bang and not check_trail_bang:
                return s_v
            try:
                g32 = np.array(pil_im.convert("L"), dtype=np.uint8)
                h_v, w_v = g32.shape[:2]
                if h_v < 16 or w_v < 24:
                    return s_v
                thr_v = max(55.0, float(np.percentile(g32, 88)) - 32.0)
                bw_v = (g32 < thr_v).astype(np.uint8)
                row_s = bw_v.sum(axis=1)
                ys_v = np.where(row_s >= 3)[0]
                if len(ys_v) < 6:
                    return s_v
                line_top, line_bot = int(ys_v[0]), int(ys_v[-1])
                line_h = float(max(6, line_bot - line_top + 1))
                n_cc, _, stats_cc, _ = cv2.connectedComponentsWithStats(bw_v, connectivity=8)
                comps = []
                for k_cc in range(1, n_cc):
                    cx, cy, cw, ch, ca = (
                        int(stats_cc[k_cc, cv2.CC_STAT_LEFT]),
                        int(stats_cc[k_cc, cv2.CC_STAT_TOP]),
                        int(stats_cc[k_cc, cv2.CC_STAT_WIDTH]),
                        int(stats_cc[k_cc, cv2.CC_STAT_HEIGHT]),
                        int(stats_cc[k_cc, cv2.CC_STAT_AREA]),
                    )
                    if ca >= 3:
                        comps.append((cx, cy, cw, ch, ca))
                if len(comps) < 2:
                    return s_v

                if check_lead_bang:
                    comps_l = sorted(comps, key=lambda t: t[0])
                    c0 = comps_l[0]
                    # Gom mọi mảnh thuộc cùng ký tự đầu (cách nhau <= 2px ngang, vd thân `!` + chấm dưới của `!`)
                    grp = [c0]
                    gx2 = c0[0] + c0[2]
                    for ck in comps_l[1:]:
                        if ck[0] <= gx2 + 2:
                            grp.append(ck)
                            gx2 = max(gx2, ck[0] + ck[2])
                        else:
                            break
                    next_x = next((ck[0] for ck in comps_l if ck[0] > gx2 + 2), w_v)
                    gap_l = next_x - gx2
                    gx1 = min(t[0] for t in grp)
                    gy1 = min(t[1] for t in grp)
                    gy2 = max(t[1] + t[3] for t in grp)
                    gw = max(1, gx2 - gx1)
                    gh = max(1, gy2 - gy1)
                    rel_top = (gy1 - line_top) / line_h
                    rel_bot = (gy2 - 1 - line_top) / line_h
                    aspect = gh / float(gw)
                    if gap_l >= 3 and gw <= 18:
                        if rel_bot <= 0.62 and aspect <= 1.65:
                            # Dấu hoa thị `*` nằm gọn ở nửa trên dòng, KHÔNG chạm đáy như `!`
                            s_v = re.sub(r"^!{1,2}\s+", "* ", s_v)
                        elif rel_top >= 0.34 and rel_bot <= 0.84 and aspect <= 0.85:
                            # Gạch ngang `-` nằm dẹt giữa dòng
                            s_v = re.sub(r"^!{1,2}\s+", "- ", s_v)

                if check_trail_bang:
                    comps_r = sorted(comps, key=lambda t: -(t[0] + t[2]))
                    c0 = comps_r[0]
                    grp = [c0]
                    gx1 = c0[0]
                    for ck in comps_r[1:]:
                        if ck[0] + ck[2] >= gx1 - 2:
                            grp.append(ck)
                            gx1 = min(gx1, ck[0])
                        else:
                            break
                    gx2 = max(t[0] + t[2] for t in grp)
                    gy1 = min(t[1] for t in grp)
                    gy2 = max(t[1] + t[3] for t in grp)
                    gw = max(1, gx2 - gx1)
                    gh = max(1, gy2 - gy1)
                    rel_bot = (gy2 - 1 - line_top) / line_h
                    aspect = gh / float(gw)
                    if gw <= 9 and aspect >= 1.75 and rel_bot >= 0.76:
                        s_v = re.sub(r'\s+(?:"|[l1tI])$', "!", s_v)
            except Exception:
                pass
            return s_v

        # Pass 1: Chạy VietOCR Base theo width-bucket và gom toàn bộ mảnh cần kiểm chứng sang Pass 2 (batch)
        base_results: list[tuple[int, Image.Image, str, float, bool]] = []
        ft_trigger_indices: list[int] = []
        has_cam_ft = getattr(self, "viet_camera_recognizer", None) is not None

        for chunk in width_buckets:
            chunk_imgs = [it[1] for it in chunk]
            try:
                if torch is not None:
                    with torch.inference_mode():
                        res_batch = self.viet_recognizer.predict_batch(chunk_imgs, return_prob=True)
                else:
                    res_batch = self.viet_recognizer.predict_batch(chunk_imgs, return_prob=True)
                chunk_txts, chunk_prbs = res_batch
            except Exception:
                if torch is not None:
                    with torch.inference_mode():
                        chunk_txts = self.viet_recognizer.predict_batch(chunk_imgs)
                else:
                    chunk_txts = self.viet_recognizer.predict_batch(chunk_imgs)
                chunk_prbs = [0.90] * len(chunk_txts)

            for (orig_idx, pil_im), txt, prb in zip(chunk, chunk_txts, chunk_prbs):
                base_txt = (txt or "").strip()
                try:
                    p_val = float(prb)
                    base_prb = p_val if not np.isnan(p_val) else 0.85
                except Exception:
                    base_prb = 0.85
                base_loop = _has_repetition_loop(base_txt)

                r_pos = len(base_results)
                base_results.append((orig_idx, pil_im, base_txt, base_prb, base_loop))

                if has_cam_ft and base_txt:
                    # Chỉ kích hoạt Pass 2 (VietOCR Camera FT) trên các dòng thực sự có rủi ro sai chữ/dấu hoặc độ tin cậy thấp (< 0.82),
                    # tránh chạy thừa trên các dòng Base đã đọc chuẩn (`inv == 0, anom == 0, conf >= 0.82`) nơi luật bầu chọn vẫn giữ Base!
                    _anom_b0 = punct_anomaly_score(base_txt)
                    has_base_sym_or_q = (
                        _anom_b0 > 0
                        or bool(_EMAIL_HINT_RE.search(base_txt))
                        or (" I " in base_txt)
                        or any(c in _FT_HIGH_RISK_SYM for c in base_txt)
                        or (base_prb < 0.87 and any(c in "?:;\"'/" for c in base_txt))
                    )
                    _toks_b = [t.strip(".,;:!?()\"'“”‘’[]") for t in base_txt.split() if t.strip(".,;:!?()\"'“”‘’[]")]
                    has_upper_or_mixed = any(
                        (len(t) >= 2 and sum(1 for ch in t if ch.isupper()) >= 2 and any(ch.islower() for ch in t))
                        or (base_prb < 0.87 and len(t) >= 2 and t.isupper())
                        for t in _toks_b
                    )
                    if (
                        base_loop
                        or base_prb < _DUAL_CONF_THR
                        or has_base_sym_or_q
                        or has_upper_or_mixed
                        or len(invalid_syllables(base_txt, allow_loanwords=True)) > 0
                    ):
                        ft_trigger_indices.append(r_pos)

        # Pass 2 (Batched): Gom các mảnh cần kiểm chứng vào width-buckets chạy batch thay vì chạy lẻ batch_size=1!
        ft_outputs: dict[int, tuple[str, float]] = {}
        if has_cam_ft and ft_trigger_indices:
            ft_items = sorted(
                [(r_pos, base_results[r_pos][1]) for r_pos in ft_trigger_indices],
                key=lambda it: it[1].size[0],
            )
            ft_buckets: list[list[tuple[int, Image.Image]]] = []
            for it_f in ft_items:
                w_f = it_f[1].size[0]
                if (
                    not ft_buckets
                    or len(ft_buckets[-1]) >= _BUCKET_MAX
                    or w_f > ft_buckets[-1][0][1].size[0] * 1.18
                ):
                    ft_buckets.append([it_f])
                else:
                    ft_buckets[-1].append(it_f)
            for f_chunk in ft_buckets:
                f_imgs = [x[1] for x in f_chunk]
                try:
                    with torch.inference_mode():
                        ft_txts, ft_prbs = self.viet_camera_recognizer.predict_batch(f_imgs, return_prob=True)
                    for (r_pos, _), ft_t, ft_p in zip(f_chunk, ft_txts, ft_prbs):
                        try:
                            fp_val = float(ft_p)
                            fp_val = fp_val if not np.isnan(fp_val) else 0.0
                        except Exception:
                            fp_val = 0.0
                        ft_outputs[r_pos] = ((ft_t or "").strip(), fp_val)
                except Exception:
                    pass

        # Pass 3 (Selective Batched Tri-Head Punctuation Oracle):
        # Dùng CHÍNH bộ nhận dạng PaddleOCR đã nạp sẵn (KHÔNG thêm thư viện/model mới!) chạy chỉ trên các dòng có
        # tín hiệu bất đồng dấu câu, ngoặc kép/đơn, email `@`, dấu `!`, gạch ngang `-`, mã `/` hoặc lỗi dấu câu (~5-12 dòng/trang, ~0.8-1.5s).
        pad_outputs: dict[int, tuple[str, float]] = {}
        _pad_rec = getattr(getattr(self, "ocr_instance", None), "text_recognizer", None)
        if _pad_rec is not None:
            pad_trigger_rpos: list[int] = []
            for r_pos, (orig_idx, _pil_im, base_txt, base_prb, base_loop) in enumerate(base_results):
                if not base_txt or base_loop:
                    continue
                ft_t0 = ft_outputs[r_pos][0] if r_pos in ft_outputs else ""
                ps_b = _punct_sig(base_txt)
                ps_f = _punct_sig(ft_t0) if ft_t0 else ps_b
                need_pad = (
                    (ft_t0 and ps_b != ps_f)
                    or punct_anomaly_score(base_txt) > 0
                    or (ft_t0 and punct_anomaly_score(ft_t0) > 0)
                    or bool(_EMAIL_HINT_RE.search(base_txt))
                    or bool(ft_t0 and _EMAIL_HINT_RE.search(ft_t0))
                    or any(ch in base_txt for ch in "!@\"'*?")
                    or (ft_t0 and any(ch in ft_t0 for ch in "!@\"'*?"))
                    or (base_prb < 0.90 and any(ch in base_txt for ch in ":;"))
                    or bool(re.search(r"\b(?:V/?v|VV|Vhv|C/?[O0Ó]|C\(O|P1)\b", base_txt + " " + ft_t0))
                    or (base_prb < 0.82 and len(base_txt) >= 6)
                )
                if need_pad:
                    pad_trigger_rpos.append(r_pos)
            # Giới hạn an toàn tối đa 22 dòng/trang (ưu tiên các dòng bất thường/email/dấu câu bất đồng mạnh nhất) để luôn giữ tốc độ nhanh
            if len(pad_trigger_rpos) > 22:
                pad_trigger_rpos.sort(
                    key=lambda rp: (
                        -(punct_anomaly_score(base_results[rp][2]) + (punct_anomaly_score(ft_outputs[rp][0]) if rp in ft_outputs else 0)),
                        -(2 if _EMAIL_HINT_RE.search(base_results[rp][2] + " " + (ft_outputs[rp][0] if rp in ft_outputs else "")) else 0),
                        -(1 if (rp in ft_outputs and _punct_sig(base_results[rp][2]) != _punct_sig(ft_outputs[rp][0])) else 0),
                        base_results[rp][3],
                    )
                )
                pad_trigger_rpos = pad_trigger_rpos[:22]
            if pad_trigger_rpos:
                try:
                    pad_crops = [all_bgr_pieces[base_results[rp][0]] for rp in pad_trigger_rpos]
                    pad_res_list, _ = _pad_rec(pad_crops)
                    _restore_torch_threads()
                    for rp, (pt_s, pp_s) in zip(pad_trigger_rpos, pad_res_list):
                        try:
                            pp_f = float(pp_s) if not np.isnan(float(pp_s)) else 0.0
                        except Exception:
                            pp_f = 0.0
                        pad_outputs[rp] = ((pt_s or "").strip(), pp_f)
                except Exception:
                    _restore_torch_threads()

        for r_pos, (orig_idx, pil_im, base_txt, base_prb, base_loop) in enumerate(base_results):
            _peer_for_clean = ""
            raw_chosen = base_txt
            raw_peer = ""
            if r_pos in ft_outputs:
                try:
                    ft_txt, ft_prb = ft_outputs[r_pos]
                    ft_loop = _has_repetition_loop(ft_txt)
                    if ft_txt and not ft_loop and not is_gibberish_or_handwriting_text(ft_txt):
                        _peer_for_clean = ft_txt
                        ft_txt_clean = _sanitize_spurious_punct(ft_txt, base_txt)
                        base_txt_clean = _sanitize_spurious_punct(base_txt, ft_txt)
                        inv_base = len(invalid_syllables(base_txt_clean, allow_loanwords=True))
                        inv_ft = len(invalid_syllables(ft_txt_clean, allow_loanwords=True))
                        anom_base_raw = punct_anomaly_score(base_txt)
                        anom_ft_raw = punct_anomaly_score(ft_txt)
                        anom_base_cln = punct_anomaly_score(base_txt_clean)
                        anom_ft_cln = punct_anomaly_score(ft_txt_clean)
                        _ft_bad_sym = (
                            any(ch in "@#$" for ch in ft_txt_clean)
                            and not any(ch in "@#$" for ch in base_txt_clean)
                            and not _EMAIL_RE.search(ft_txt_clean)
                        )
                        # Chặn FT thắng khi FT sinh ra lỗi dấu câu nặng hơn hẳn Base (`Mục đích. đầu.tiên`, `01/7/202?`, `nỗi buồn -`, `che-bợn những,`)
                        _ft_worse_punct = (
                            (anom_ft_raw >= anom_base_raw + 2 and anom_ft_cln >= anom_base_cln and inv_ft >= inv_base)
                            or (anom_ft_cln > anom_base_cln and inv_ft >= inv_base)
                        )
                        ft_has_rich_sym = sum(1 for c in ft_txt_clean if c in _SYM_SET) >= 2
                        _same_fold = (base_txt_clean.lower() == ft_txt_clean.lower())
                        _ft_cleaner_upper = (
                            _same_fold
                            and sum(1 for t in ft_txt_clean.split() if len(t.strip(".,;:!?()\"'")) >= 2 and t.strip(".,;:!?()\"'").isupper())
                            > sum(1 for t in base_txt_clean.split() if len(t.strip(".,;:!?()\"'")) >= 2 and t.strip(".,;:!?()\"'").isupper())
                        )
                        _ft_dropped_recovery = (
                            len(ft_txt_clean.split()) >= len(base_txt_clean.split()) + 2
                            and inv_ft <= inv_base
                            and anom_ft_raw <= anom_base_raw
                            and ft_prb >= base_prb + 0.03
                        )
                        _ft_better_punct = (
                            (anom_ft_cln < anom_base_cln and inv_ft <= inv_base and ft_prb >= base_prb)
                            or ("!" in ft_txt_clean and "!" not in base_txt_clean and any(k in base_txt_clean for k in ("/", ")", " I ", "-")))
                        )
                        # Hiệu chỉnh độ lệch overconfidence của Camera FT (+0.08..+0.10 so với Base):
                        # Khi Base đã rõ ràng (base_prb >= 0.80, 0 từ sai chính tả, đủ số từ) thì GIỮ tiếng Việt có dấu chuẩn của Base
                        # (tránh FT overconfident làm sai dấu kiểu `lạm dụng`->`lạm dựng`, `con`->`cơn`, `trái tim`->`trái tìm`, `tỉnh thức`->`tình thức`!),
                        # còn các dấu câu/email/ngoặc kép đã được Tri-Head PaddleOCR Oracle hợp nhất trực tiếp ở bước kế tiếp!
                        _ft_calib_win = (
                            base_prb < 0.80
                            and inv_ft == inv_base
                            and anom_ft_raw <= anom_base_raw
                            and ft_prb > base_prb + 0.11
                        )
                        if not _ft_bad_sym and not _ft_worse_punct and (
                            base_loop
                            or (inv_ft < inv_base and ft_prb >= base_prb - 0.12)
                            or _ft_dropped_recovery
                            or (_ft_better_punct and inv_ft <= inv_base and ft_prb >= base_prb)
                            or _ft_calib_win
                            or (_ft_cleaner_upper and inv_ft <= inv_base and ft_prb >= max(0.70, base_prb - 0.10))
                            or (
                                ft_has_rich_sym
                                and sum(1 for c in base_txt_clean if c in _SYM_SET) >= 1
                                and inv_ft <= inv_base
                                and ft_prb > base_prb + 0.06
                            )
                        ):
                            raw_chosen = ft_txt
                            raw_peer = base_txt
                            base_txt = ft_txt_clean
                            base_prb = ft_prb
                            base_loop = False
                        else:
                            raw_chosen = base_txt
                            raw_peer = ft_txt
                            base_txt = base_txt_clean
                    else:
                        base_txt = _sanitize_spurious_punct(base_txt, _peer_for_clean)
                except Exception:
                    base_txt = _sanitize_spurious_punct(base_txt, _peer_for_clean)
            else:
                base_txt = _sanitize_spurious_punct(base_txt, _peer_for_clean)

            # Hợp nhất dấu câu & ký hiệu (! @ - : ; " ' , . * /) từ nhánh PaddleOCR (Tri-Head Oracle)
            if r_pos in pad_outputs and base_txt and not base_loop:
                pad_t, pad_p = pad_outputs[r_pos]
                if pad_t and pad_p >= 0.76:
                    try:
                        # Ưu tiên căn khớp trên raw_chosen (giữ nguyên các dấu `!`, `?`, `4`, `C(O` gốc trước khi heuristic thay thế)
                        # rồi chuẩn hóa sạch lại một lượt; chỉ dùng kết quả sau fuse nếu không làm tăng từ sai chính tả!
                        fused_cand = fuse_paddle_punctuation(raw_chosen or base_txt, pad_t, pad_p, peer_viet_txt=raw_peer)
                        fused_clean = _sanitize_spurious_punct(fused_cand, raw_peer or _peer_for_clean)
                        if fused_clean and not is_gibberish_or_handwriting_text(fused_clean):
                            inv_old = len(invalid_syllables(base_txt, allow_loanwords=True))
                            inv_new = len(invalid_syllables(fused_clean, allow_loanwords=True))
                            has_email_upgrade = bool(_EMAIL_RE.search(fused_clean)) and not bool(_EMAIL_RE.search(base_txt))
                            is_sym_upgrade = (
                                sum(1 for ch in fused_clean if ch in _PUNCT_SIG_SET)
                                >= sum(1 for ch in base_txt if ch in _PUNCT_SIG_SET) + 3
                                and sum(1 for ch in pad_t if ch in _PUNCT_SIG_SET) >= 5
                            )
                            if has_email_upgrade or is_sym_upgrade or inv_new <= inv_old:
                                base_txt = fused_clean
                    except Exception:
                        pass

            # Kiểm định trực quan nét mực dấu đầu/cuối dòng (`*` vs `!`, `-` vs `!`, `!` vs `"`)
            if base_txt and not base_loop:
                base_txt = _verify_edge_punct_visually(base_txt, pil_im)

            # Kiểm định trực quan chữ HOA nội tuyến bằng chiều cao nét chữ thật (Cap-Height Visual Uppercase Verifier, thuần OpenCV):
            # Khôi phục chính xác các từ viết HOA bị Seq2Seq hạ nửa chữ thường như "NHớ" -> "NHỚ", "Ánh SÁNG" -> "ÁNH SÁNG", "Một CHÚT THÔI" -> "MỘT CHÚT THÔI"!
            if base_txt and not base_loop:
                try:
                    _ws_u = base_txt.split()
                    _need_cap_fix = False
                    for _wi_u, _w_u in enumerate(_ws_u):
                        _c_u = _w_u.strip(".,;:!?()\"'“”‘’[]")
                        if len(_c_u) >= 2 and any(ch.isupper() for ch in _c_u) and any(ch.islower() for ch in _c_u):
                            _n_up_c = sum(1 for ch in _c_u if ch.isupper())
                            _prev_all_up = (_wi_u > 0 and len(_ws_u[_wi_u - 1].strip(".,;:!?()\"'“”‘’[]")) >= 2 and _ws_u[_wi_u - 1].strip(".,;:!?()\"'“”‘’[]").isupper())
                            _next_all_up = (_wi_u + 1 < len(_ws_u) and len(_ws_u[_wi_u + 1].strip(".,;:!?()\"'“”‘’[]")) >= 2 and _ws_u[_wi_u + 1].strip(".,;:!?()\"'“”‘’[]").isupper())
                            if _n_up_c >= 2 or (_c_u[0].isupper() and (_prev_all_up or _next_all_up)):
                                _need_cap_fix = True
                                break
                    if _need_cap_fix:
                        _arr_u = np.array(pil_im.convert("L"))
                        _h_u, _w_u_img = _arr_u.shape[:2]
                        _thr_u = max(45.0, float(np.percentile(_arr_u, 85)) - 26.0)
                        _ink_u = (_arr_u < _thr_u).astype(np.uint8)
                        _tot_c_u = max(1, sum(len(w) + 1 for w in _ws_u))
                        _cur_c_u = 0
                        _fixed_ws_u = []
                        for _wi_u, _w_u in enumerate(_ws_u):
                            _c_u = _w_u.strip(".,;:!?()\"'“”‘’[]")
                            _x0_u = max(0, int((_cur_c_u / float(_tot_c_u)) * _w_u_img) - 2)
                            _x1_u = min(_w_u_img, int(((_cur_c_u + len(_w_u)) / float(_tot_c_u)) * _w_u_img) + 2)
                            _cur_c_u += len(_w_u) + 1
                            _out_w_u = _w_u
                            if len(_c_u) >= 2 and any(ch.isupper() for ch in _c_u) and any(ch.islower() for ch in _c_u):
                                _n_up_c = sum(1 for ch in _c_u if ch.isupper())
                                _p_tok = _ws_u[_wi_u - 1].strip(".,;:!?()\"'“”‘’[]") if _wi_u > 0 else ""
                                _n_tok = _ws_u[_wi_u + 1].strip(".,;:!?()\"'“”‘’[]") if (_wi_u + 1 < len(_ws_u)) else ""
                                _prev_all_up = (len(_p_tok) >= 2 and _p_tok.isupper() and _p_tok.isalpha())
                                _next_all_up = (len(_n_tok) >= 2 and _n_tok.isupper() and _n_tok.isalpha())
                                if _n_up_c >= 2 and _c_u.isalpha():
                                    # Từ thuần chữ có >= 2 chữ HOA dính chữ thường (vd: "NHớ", "MỘt", "ViệT") -> chắc chắn là từ viết HOA!
                                    _out_w_u = _w_u.upper()
                                elif _c_u[0].isupper() and _c_u.isalpha() and (_prev_all_up and _next_all_up) and (_x1_u - _x0_u) >= 12:
                                    # Chỉ kéo lên chữ HOA khi CẢ 2 từ kề trước & sau đều thuần chữ HOA (tránh biến "Khu A6, Trường" thành "KHU A6, TRƯỜNG"!)
                                    _mid_u = _x0_u + max(4, (_x1_u - _x0_u) // 3)
                                    _ys_lead = np.where(_ink_u[:, _x0_u:_mid_u].sum(axis=1) > 0)[0]
                                    _ys_tail = np.where(_ink_u[:, _mid_u:_x1_u].sum(axis=1) > 0)[0]
                                    if len(_ys_lead) >= 4 and len(_ys_tail) >= 4:
                                        _h_lead = float(_ys_lead.max() - _ys_lead.min() + 1)
                                        _h_tail = float(_ys_tail.max() - _ys_tail.min() + 1)
                                        if _h_tail >= _h_lead * 0.90:
                                            _out_w_u = _w_u.upper()
                            _fixed_ws_u.append(_out_w_u)
                        base_txt = " ".join(_fixed_ws_u)
                except Exception:
                    pass

            # Cứu hộ tự động: nếu một mảnh bị lặp ảo giác Seq2Seq hoặc chuỗi ký tự vô nghĩa ở độ tin cậy thấp,
            # tách đôi tại khe trắng giữa mảnh và đọc lại trước khi quyết định loại bỏ!
            if (base_loop or _is_nonsense_hallucination(base_txt, base_prb)) and pil_im.size[0] >= 180:
                try:
                    arr_p = np.array(pil_im.convert("L"))
                    pw_p = arr_p.shape[1]
                    core_p = arr_p[5:25, :]
                    col_p = (core_p < max(40.0, float(np.percentile(core_p, 85)) - 24.0)).sum(axis=0)
                    mid_lo, mid_hi = int(pw_p * 0.35), int(pw_p * 0.65)
                    split_m = mid_lo + int(np.argmin(col_p[mid_lo:mid_hi]))
                    left_im = pil_im.crop((0, 0, split_m, pil_im.size[1]))
                    right_im = pil_im.crop((split_m, 0, pw_p, pil_im.size[1]))
                    with torch.inference_mode():
                        h_txts, h_prbs = self.viet_recognizer.predict_batch([left_im, right_im], return_prob=True)
                    rescued = " ".join((t or "").strip() for t in h_txts if (t or "").strip()).strip()
                    rescued_p = float(np.mean([float(x) for x in h_prbs if not np.isnan(float(x))] or [0.0]))
                    if rescued and not _has_repetition_loop(rescued) and not _is_nonsense_hallucination(rescued, rescued_p) and rescued_p >= max(0.55, base_prb + 0.08):
                        base_txt = rescued
                        base_prb = rescued_p
                except Exception:
                    pass

            piece_texts[orig_idx] = base_txt
            piece_probs[orig_idx] = base_prb

        out = []
        for poly, y_norm_val, (s_i, e_i) in zip(line_polys, line_y_norms, line_piece_ranges):
            # Lọc bỏ các lát cắt siêu mỏng rác từ DBNet kẹp giữa 2 dòng (h <= 14.5px & w/h >= 26 -> hay sinh ảo giác "TELLE VI7*", "Presentionalist"!)
            _p_arr = np.asarray(poly, dtype=np.float32)
            _p_h = float(_p_arr[:, 1].max() - _p_arr[:, 1].min())
            _p_w = float(_p_arr[:, 0].max() - _p_arr[:, 0].min())
            if (_p_h <= 14.5 and (_p_w / max(1.0, _p_h)) >= 26.0) or (_p_h <= 18.0 and (_p_w / max(1.0, _p_h)) >= 28.0):
                continue
            valid_sub_txts = []
            valid_sub_probs = []
            n_sub = e_i - s_i
            for idx_p in range(s_i, e_i):
                t_sub = piece_texts[idx_p]
                p_sub = piece_probs[idx_p]
                if not t_sub:
                    continue
                if is_gibberish_or_handwriting_text(t_sub) or _is_nonsense_hallucination(t_sub, p_sub):
                    continue
                if p_sub < 0.16 and (n_sub > 1 and idx_p == e_i - 1) and not t_sub.isupper():
                    continue
                valid_sub_txts.append(t_sub)
                valid_sub_probs.append(p_sub)

            if not valid_sub_txts:
                continue
            full_line_text = " ".join(valid_sub_txts).strip()
            avg_prob = float(np.mean(valid_sub_probs)) if valid_sub_probs else 0.90
            if not full_line_text or is_gibberish_or_handwriting_text(full_line_text) or _is_nonsense_hallucination(full_line_text, avg_prob):
                continue
            # Loại bỏ lát cắt quá mỏng kèm độ tin cậy thấp (vd hộp 20px cắt nửa chữ ở biên dòng)
            if _p_h <= max(21.0, single_h * 0.68) and (_p_w / max(1.0, _p_h)) >= 24.0 and avg_prob < 0.58:
                continue
            _true_special_syms = frozenset("!@#$%^&*+=[]{}|<>~/\\")
            sym_cnt = sum(1 for ch in full_line_text if ch in _true_special_syms)
            sym_ratio = sym_cnt / float(max(1, len(full_line_text.replace(" ", ""))))
            # Chỉ nới kiểm định từ điển khi thực sự là chuỗi ký hiệu đặc biệt (sym_ratio >= 0.28 hoặc >= 3 ký hiệu liên tiếp),
            # KHÔNG cho phép dòng rác lọt qua chỉ vì dính 1 dấu '&' hoặc '*' ngẫu nhiên (vd "Sa - & 15.. 1. 1. 22 2...")!
            has_dense_special_sym = (sym_cnt >= 3 and sym_ratio >= 0.25)
            if not has_dense_special_sym:
                if avg_prob < 0.35 or (avg_prob < 0.45 and len(full_line_text) < 12 and not full_line_text.isdigit()):
                    continue
                # Lọc bỏ dòng bóng chữ / lát rác có độ tin cậy thấp (conf < 0.58) đi kèm tỷ lệ từ vô nghĩa / số rời rạc cao
                if avg_prob < 0.58 and not full_line_text.isdigit():
                    words_line = full_line_text.split()
                    alpha_words = [w for w in words_line if any(ch.isalpha() for ch in w)]
                    inv_cnt = len(invalid_syllables(full_line_text, allow_loanwords=True))
                    vi_score = 1.0 - (inv_cnt / float(max(1, len(alpha_words))))
                    num_toks = sum(1 for w in words_line if any(ch.isdigit() for ch in w))
                    if vi_score < 0.45 or (len(words_line) >= 4 and num_toks >= 3 and vi_score < 0.65):
                        continue
            elif avg_prob < 0.25:
                continue
            out.append([np.asarray(poly).tolist(), (full_line_text, round(avg_prob, 3), float(y_norm_val))])
        return out

    def _run_paddle_ocr(
        self,
        img: np.ndarray,
        page_number: int,
        width: int,
        height: int,
        table_ref_img: np.ndarray | None = None,
        restored_img: np.ndarray | None = None,
    ) -> dict:
        """Thực thi PaddleOCR và nhóm các dòng chữ thành khối layout trực tiếp từ ảnh quét."""
        # PaddleOCR hỗ trợ nhận ndarray trực tiếp
        if self.viet_recognizer is not None:
            results = [self._detect_and_recognize_vietocr(img, width)]
        else:
            results = self.ocr_instance.ocr(img, cls=False)

        raw_boxes = []
        if results and len(results) > 0 and results[0] is not None:
            for line in results[0]:
                poly, rec_info = line
                if len(rec_info) == 3:
                    text, confidence, y_norm_line = rec_info
                else:
                    text, confidence = rec_info
                    y_norm_line = None
                pts_poly = _order_poly(poly)
                xs = pts_poly[:, 0]
                ys = pts_poly[:, 1]
                # Dùng chiều cao vuông góc thực tế của dòng quanh tâm Y (tránh bị phình y2-y1 khi dòng hơi nghiêng)
                lh = 0.5 * (float(np.linalg.norm(pts_poly[0] - pts_poly[3])) + float(np.linalg.norm(pts_poly[1] - pts_poly[2])))
                lh = max(12.0, lh)
                ym = float(np.mean(ys))
                x1, x2 = int(round(float(min(xs)))), int(round(float(max(xs))))
                y1, y2 = int(round(ym - lh * 0.5)), int(round(ym + lh * 0.5))

                # Clamp coordinates
                x1 = max(0, min(x1, width - 1))
                y1 = max(0, min(y1, height - 1))
                x2 = max(x1 + 1, min(x2, width))
                y2 = max(y1 + 1, min(y2, height))

                raw_boxes.append({
                    "bbox": [x1, y1, x2, y2],
                    "text": text.strip(),
                    "confidence": float(confidence),
                    "height_px": y2 - y1,
                    "y_norm": float(y_norm_line) if y_norm_line is not None else float(ym),
                })

        # Sắp xếp các dòng theo vị trí Y đã bù góc nghiêng tăng dần
        raw_boxes.sort(key=lambda b: (b.get("y_norm", b["bbox"][1]), b["bbox"][0]))

        # Phân tích để gán loại block bằng bộ mô hình PyTorch thống nhất & quy tắc chiều cao dòng
        blocks = []
        avg_height = np.mean([b["height_px"] for b in raw_boxes]) if raw_boxes else 20.0

        # Tính toán lề trang chuẩn hóa từ các dòng rộng thực sự thuộc cột chữ chính
        substantial_boxes = [b for b in raw_boxes if (b["bbox"][2] - b["bbox"][0]) > width * 0.32 and b["bbox"][0] > width * 0.05]
        if not substantial_boxes:
            substantial_boxes = [b for b in raw_boxes if (b["bbox"][2] - b["bbox"][0]) > width * 0.25]
        if substantial_boxes:
            left_coords = sorted([b["bbox"][0] for b in substantial_boxes])
            dominant_left = left_coords[int(len(left_coords) * 0.15)]
            right_coords = sorted([b["bbox"][2] for b in substantial_boxes])
            dominant_right = right_coords[int(len(right_coords) * 0.88)]
        else:
            dominant_left = width * 0.15
            dominant_right = width * 0.85

        # Lọc sạch các mảnh chữ rác ở gáy sách mép trái (trang kế bên) và chữ nháp lề phải
        valid_boxes = []
        for b in raw_boxes:
            bx1, by1, bx2, by2 = b["bbox"]
            bw = bx2 - bx1
            if bx2 < max(120, dominant_left - 25):
                continue
            if bx1 > max(dominant_right + 18, width * 0.89) and bw < 180:
                continue
            # Filter rác chữ cái đơn rời rạc từ số lịch rỗng trang trí ở lề phải (vd "S I G.)", "S C" từ số "12" rỗng trên s5!)
            _toks_sp = [t.strip(".,;:!?()\"'") for t in (b.get("text") or "").split() if t.strip(".,;:!?()\"'")]
            if bx1 > width * 0.65 and 2 <= len(_toks_sp) <= 4 and all(len(t) == 1 and t.isupper() and t.isascii() for t in _toks_sp):
                continue
            if is_gibberish_or_handwriting_text(b["text"]):
                continue
            valid_boxes.append(b)
        raw_boxes = valid_boxes

        col_width = max(100, dominant_right - dominant_left)
        col_center = (dominant_left + dominant_right) / 2

        # Wave 18: Ước lượng đường cơ sở lề trái/phải tuyến tính theo chiều dọc `left_margin_at(y)` (Theil-Sen robust slope)
        # để bù độ nghiêng phối cảnh nhẹ (1..6°) của trang sách chụp camera — triệt tiêu hoàn toàn lỗi thụt lề bậc thang
        # giả kiểu 25pt -> 31pt -> 35pt -> 41pt trên các đoạn văn cùng lề (như s2, s3, s4)!
        _left_slope = 0.0
        _left_intercept = float(dominant_left)
        _right_slope = 0.0
        _right_intercept = float(dominant_right)
        _wide_anchors = [
            (0.5 * (b["bbox"][1] + b["bbox"][3]), float(b["bbox"][0]), float(b["bbox"][2]))
            for b in raw_boxes
            if (b["bbox"][2] - b["bbox"][0]) >= max(col_width * 0.62, width * 0.50)
        ]
        if len(_wide_anchors) >= 4:
            _l_slopes, _r_slopes = [], []
            for _ia in range(len(_wide_anchors)):
                _ya, _xa1, _xa2 = _wide_anchors[_ia]
                for _ib in range(_ia + 1, len(_wide_anchors)):
                    _yb, _xb1, _xb2 = _wide_anchors[_ib]
                    _dy = _yb - _ya
                    if abs(_dy) < height * 0.10:
                        continue
                    _sl_l = (_xb1 - _xa1) / _dy
                    _sl_r = (_xb2 - _xa2) / _dy
                    if abs(_sl_l) <= 0.14:
                        _l_slopes.append(_sl_l)
                    if abs(_sl_r) <= 0.14:
                        _r_slopes.append(_sl_r)
            if len(_l_slopes) >= 3:
                _med_ls = float(np.median(_l_slopes))
                # Chỉ bật hiệu chỉnh độ dốc khi trang thực sự nghiêng phối cảnh (>= 0.012 ~ 0.7°)
                if abs(_med_ls) >= 0.012:
                    _left_slope = float(np.clip(_med_ls, -0.13, 0.13))
                    _l_ints = sorted([_xa1 - _left_slope * _ya for _ya, _xa1, _ in _wide_anchors])
                    _left_intercept = float(_l_ints[int(len(_l_ints) * 0.15)])
            if len(_r_slopes) >= 3:
                _med_rs = float(np.median(_r_slopes))
                if abs(_med_rs) >= 0.012:
                    _right_slope = float(np.clip(_med_rs, -0.13, 0.13))
                    _r_ints = sorted([_xa2 - _right_slope * _ya for _ya, _, _xa2 in _wide_anchors])
                    _right_intercept = float(_r_ints[int(len(_r_ints) * 0.85)])

        def _left_margin_at(y_pos: float) -> float:
            return float(np.clip(_left_intercept + _left_slope * float(y_pos), 0.0, width * 0.45))

        def _right_margin_at(y_pos: float) -> float:
            return float(np.clip(_right_intercept + _right_slope * float(y_pos), width * 0.55, float(width)))

        left_m = min([b["bbox"][0] for b in raw_boxes]) if raw_boxes else 0
        top_m = min([b["bbox"][1] for b in raw_boxes]) if raw_boxes else 0
        right_m = max([b["bbox"][2] for b in raw_boxes]) if raw_boxes else width
        bottom_m = max([b["bbox"][3] for b in raw_boxes]) if raw_boxes else height

        page_margins = {
            "top": round((top_m / height) * 100, 2),
            "bottom": round(((height - bottom_m) / height) * 100, 2),
            "left": round((left_m / width) * 100, 2),
            "right": round(((width - right_m) / width) * 100, 2),
        }

        # Chạy batch inference DeepDocumentTypographyResNet + phát hiện nét gạch chân (underline)
        gray_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

        def _has_underline_stroke(bx1: int, by1: int, bx2: int, by2: int) -> bool:
            ch = by2 - by1
            cw = bx2 - bx1
            if ch < 10 or cw < 36:
                return False
            y_start = max(0, by1 + int(ch * 0.56))
            y_end = min(height, by2 + max(8, int(ch * 0.30)))
            strip = gray_full[y_start:y_end, max(0, bx1):min(width, bx2)]
            if strip.size == 0 or strip.shape[0] < 3 or strip.shape[1] < 28:
                return False
            # Khử nền cục bộ thích ứng theo độ sáng (bắt tốt gạch chân cả trên vùng bóng tối lẫn nền bút dạ quang)
            bg_s = cv2.morphologyEx(strip, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(5, min(11, strip.shape[0] | 1)))))
            diff_s = np.clip(bg_s.astype(np.int16) - strip.astype(np.int16), 0, 255).astype(np.uint8)
            adapt_thr = max(16, min(26, int(round(0.13 * float(np.percentile(bg_s, 85))))))
            bw_inv = (diff_s >= adapt_thr).astype(np.uint8) * 255
            # Giãn nhẹ 1x3 để dung sai độ lượn ±1px của nét gạch tay hoặc độ cong nhẹ
            bw_tol = cv2.dilate(bw_inv, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)), iterations=1)
            k_len = max(20, int(cw * 0.28))
            horiz_k = cv2.getStructuringElement(cv2.MORPH_RECT, (k_len, 1))
            horiz_lines = cv2.morphologyEx(bw_tol, cv2.MORPH_OPEN, horiz_k)
            row_max = int(horiz_lines.max(axis=0).astype(bool).sum()) if horiz_lines.size > 0 else 0
            return row_max >= int(cw * 0.34)

        def _measure_crop_stroke_and_slant(crop_g: np.ndarray) -> tuple[float, float, float]:
            """
            Trả về (stroke_width_ratio, slant_deg, serif_ratio) bằng hình học pixel trực tiếp:
            - stroke_width_ratio: tỉ lệ diện tích mực / biên chữ (đo độ đậm Bold)
            - slant_deg: góc nghiêng nét dọc tối ưu (đo độ nghiêng Italic, dương khi nghiêng phải)
            - serif_ratio: mật độ chân chữ ngang ở đáy/đỉnh thân chữ (phân biệt Serif vs Sans-serif)
            """
            if crop_g.size == 0 or crop_g.shape[0] < 8 or crop_g.shape[1] < 12:
                return 1.0, 0.0, 0.95
            _, bw_i = cv2.threshold(crop_g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            ink_mask = (bw_i > 0).astype(np.uint8)
            ink_sum = float(ink_mask.sum())
            if ink_sum < 15.0:
                return 1.0, 0.0, 0.95
            edges = cv2.Canny(bw_i, 50, 150)
            edge_sum = max(1.0, float((edges > 0).sum()))
            sw_ratio = ink_sum / edge_sum

            ch_c, cw_c = ink_mask.shape[:2]
            if cw_c > 220:
                ink_sub = ink_mask[:, int(cw_c * 0.05):int(cw_c * 0.05) + 200]
            else:
                ink_sub = ink_mask
            sh_h, sh_w = ink_sub.shape[:2]
            best_deg = 0.0
            best_var = -1.0
            ys_idx = np.arange(sh_h, dtype=np.float32)[:, None]
            xs_idx = np.arange(sh_w, dtype=np.float32)[None, :]
            for deg in (-2.0, 0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0):
                tan_a = float(np.tan(np.deg2rad(deg)))
                shifted_x = np.clip(np.round(xs_idx + (ys_idx - sh_h * 0.5) * tan_a).astype(np.int32), 0, sh_w - 1)
                col_proj = ink_sub[np.arange(sh_h)[:, None], shifted_x].sum(axis=0).astype(np.float32)
                v = float(np.var(col_proj))
                if v > best_var:
                    best_var = v
                    best_deg = deg

            dist_map = cv2.distanceTransform(ink_mask, cv2.DIST_L2, 3)
            dist_vals = dist_map[ink_mask > 0]
            if dist_vals.size >= 15:
                # Chữ có chân (Times New Roman) có độ biến thiên độ dày nét (nét thanh - nét đậm + chân chữ) cao hơn chữ không chân (Arial)
                cv_dist = float(np.std(dist_vals) / max(1e-4, float(np.mean(dist_vals))))
                serif_r = cv_dist * 2.5
            else:
                serif_r = 0.90
            return sw_ratio, best_deg, serif_r

        # Đo thông số nét chữ trực tiếp cho toàn bộ các dòng trên trang
        visual_metrics = []
        for b in raw_boxes:
            bx1, by1, bx2, by2 = b["bbox"]
            crop_g = gray_full[max(0, by1):min(height, by2), max(0, bx1):min(width, bx2)]
            visual_metrics.append(_measure_crop_stroke_and_slant(crop_g))

        body_metrics = [
            vm for vm, b in zip(visual_metrics, raw_boxes)
            if (b["bbox"][2] - b["bbox"][0]) > width * 0.40 and b["height_px"] < height * 0.045
        ]
        if body_metrics:
            median_page_sw = float(np.median([vm[0] for vm in body_metrics]))
            median_page_slant = float(np.median([vm[1] for vm in body_metrics]))
            median_page_serif = float(np.median([vm[2] for vm in body_metrics]))
        else:
            median_page_sw = float(np.median([vm[0] for vm in visual_metrics])) if visual_metrics else 1.4
            median_page_slant = float(np.median([vm[1] for vm in visual_metrics])) if visual_metrics else 0.0
            median_page_serif = float(np.median([vm[2] for vm in visual_metrics])) if visual_metrics else 0.95

        page_font_family = "Times New Roman" if median_page_serif >= 0.82 else "Arial"

        body_h_list = [
            b["height_px"] for b in raw_boxes
            if (b["bbox"][2] - b["bbox"][0]) > width * 0.40 and b["height_px"] < height * 0.045
        ]
        median_body_h = float(np.median(body_h_list)) if body_h_list else float(avg_height)

        typo_predictions = []
        if self.typo_model is not None and torch is not None and raw_boxes:
            try:
                from training.train_typography_real_fonts import extract_native_typo_windows

                batch_tensors = []
                line_win_ranges = []
                for b in raw_boxes:
                    bx1, by1, bx2, by2 = b["bbox"]
                    # Mở rộng biên dưới thêm 6px giữ trọn nét gạch chân; chuẩn hóa nền 2D nhẹ cho vùng bóng tối (từ c_p90 >= 35)
                    crop = gray_full[max(0, by1 - 3):min(height, by2 + 6), max(0, bx1):min(width, bx2)]
                    if crop.size >= 64:
                        c_p90 = float(np.percentile(crop, 90))
                        if 35.0 <= c_p90 < 238.0:
                            kx_t = max(13, min(crop.shape[1] | 1, 29))
                            ky_t = max(9, min(crop.shape[0] | 1, 17))
                            bg_t = cv2.morphologyEx(
                                crop,
                                cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kx_t, ky_t)),
                            ).astype(np.float32)
                            bg_t = np.maximum(cv2.GaussianBlur(bg_t, (0, 0), sigmaX=3.5, sigmaY=2.0), 30.0)
                            crop = np.clip((crop.astype(np.float32) / bg_t) * 248.0, 0.0, 255.0).astype(np.uint8)
                    _typo_max_w = max(3, int(os.environ.get("TYPO_MAX_WINDOWS", "3")))
                    wins = extract_native_typo_windows(crop, max_windows=_typo_max_w)
                    s_w = len(batch_tensors)
                    for w_cv in wins:
                        batch_tensors.append(w_cv.astype(np.float32) / 255.0)
                    line_win_ranges.append((s_w, len(batch_tensors)))

                t_in = torch.from_numpy(np.stack(batch_tensors, axis=0)).unsqueeze(1).to(self.typo_device)
                with torch.inference_mode():
                    out_tuple = self.typo_model(t_in)
                    p_bold, p_italic, p_serif, p_size = out_tuple[0], out_tuple[1], out_tuple[2], out_tuple[3]
                    all_b_probs = torch.softmax(p_bold, dim=1)[:, 1].cpu().tolist()
                    all_i_probs = torch.softmax(p_italic, dim=1)[:, 1].cpu().tolist()
                    all_s_probs = torch.softmax(p_serif, dim=1)[:, 1].cpu().tolist()
                    all_sizes = p_size.cpu().tolist()
                    if len(out_tuple) >= 5:
                        all_u_probs = torch.softmax(out_tuple[4], dim=1)[:, 1].cpu().tolist()
                    else:
                        all_u_probs = [0.0 for _ in all_b_probs]

                bold_probs = []
                italic_probs = []
                serif_probs = []
                sizes = []
                underline_probs = []
                win_details = []
                for s_w, e_w in line_win_ranges:
                    wb = all_b_probs[s_w:e_w]
                    wi = all_i_probs[s_w:e_w]
                    ws = all_s_probs[s_w:e_w]
                    wsz = all_sizes[s_w:e_w]
                    wu = all_u_probs[s_w:e_w]
                    bold_probs.append(float(np.median(wb)) if wb else 0.0)
                    italic_probs.append(float(np.median(wi)) if wi else 0.0)
                    serif_probs.append(float(np.median(ws)) if ws else 0.5)
                    sizes.append(float(np.median(wsz)) if wsz else 13.0)
                    underline_probs.append(float(np.median(wu)) if wu else 0.0)
                    win_details.append((wb, wi, wu))

                ai_body_serifs = [
                    sp for idx_t, sp in enumerate(serif_probs)
                    if idx_t < len(raw_boxes) and (raw_boxes[idx_t]["bbox"][2] - raw_boxes[idx_t]["bbox"][0]) > width * 0.40
                ]
                median_ai_serif = float(np.median(ai_body_serifs)) if ai_body_serifs else (float(np.median(serif_probs)) if serif_probs else 0.5)
                doc_serif_family = (
                    "Times New Roman"
                    if (median_ai_serif >= 0.46 or (median_ai_serif >= 0.34 and median_page_serif >= 0.80))
                    else "Arial"
                )
                # Đồng bộ ngay page_font_family theo dự đoán mạng UnifiedTypographyNet (~12.5M) để mọi dòng ngắn/tiêu đề/bảng đúng kiểu chữ!
                page_font_family = doc_serif_family
                # Hiệu chuẩn nền in đậm tương đối cho trang sách mực in đậm đồng đều (nếu >= 6 dòng thân dài đều có b_prob cao >= 0.56 thì thân sách là chữ thường!)
                ai_body_bolds = [
                    bp for idx_t, bp in enumerate(bold_probs)
                    if idx_t < len(raw_boxes) and (raw_boxes[idx_t]["bbox"][2] - raw_boxes[idx_t]["bbox"][0]) > width * 0.42
                ]
                med_body_b = float(np.median(ai_body_bolds)) if len(ai_body_bolds) >= 6 else 0.0
                heavy_ink_book = med_body_b >= 0.56
                eff_bold_thr = min(0.95, max(0.54, med_body_b + 0.14)) if heavy_ink_book else 0.54
                # Nếu toàn trang chủ yếu là thơ/văn in nghiêng (median_page_slant >= 5.0°), KHÔNG trừ triệt tiêu góc nghiêng của chính trang đó!
                slant_ref_base = min(2.5, median_page_slant) if median_page_slant >= 5.0 else median_page_slant
                for idx_t, (b_prob, i_prob, s_prob, sz, u_prob, (wb, wi, wu)) in enumerate(
                    zip(bold_probs, italic_probs, serif_probs, sizes, underline_probs, win_details)
                ):
                    sw_r, slant_deg, serif_r = visual_metrics[idx_t] if idx_t < len(visual_metrics) else (median_page_sw, median_page_slant, median_page_serif)
                    rel_slant = slant_deg - slant_ref_base
                    n_w = max(1, len(wb))
                    b_frac = sum(1 for v in wb if v >= eff_bold_thr) / float(n_w)
                    i_frac = sum(1 for v in wi if v >= 0.52) / float(n_w)
                    u_frac = sum(1 for v in wu if v >= 0.50) / float(n_w)
                    # Nếu dòng có pha trộn rõ rệt giữa từ in đậm nội tuyến (max >= 0.78) và từ thường (min <= 0.42, chênh lệch >= 0.40),
                    # giữ line-level bold = False để từ in đậm được bọc **inline** mà không tách nhầm dòng mở đầu thụt lề khỏi đoạn văn!
                    is_mixed_inline_bold = (n_w >= 3 and max(wb) >= 0.78 and min(wb) <= 0.42 and (max(wb) - min(wb)) >= 0.40 and b_frac < 0.75)
                    if heavy_ink_book:
                        is_bold_fused = (not is_mixed_inline_bold) and (
                            (b_prob >= eff_bold_thr and sw_r >= median_page_sw * 1.06)
                            or (sw_r >= median_page_sw * 1.15 and b_prob >= 0.60)
                        )
                    else:
                        is_bold_fused = (not is_mixed_inline_bold) and (
                            (b_prob >= 0.54 and b_frac >= 0.50)
                            or (b_prob >= 0.46 and sw_r >= median_page_sw * 1.06 and b_frac >= 0.45)
                            or (sw_r >= median_page_sw * 1.18 and b_frac >= 0.40)
                        )
                    is_italic_fused = (i_prob >= 0.54 and i_frac >= 0.42) or (i_prob >= 0.45 and (rel_slant >= 2.2 or slant_deg >= 6.0)) or (rel_slant >= 5.5) or (slant_deg >= 8.5)
                    line_font = (
                        "Times New Roman"
                        if (0.55 * s_prob + 0.45 * float(doc_serif_family == "Times New Roman")) >= 0.50
                        else "Arial"
                    )
                    typo_predictions.append({
                        "bold": bool(is_bold_fused),
                        "italic": bool(is_italic_fused),
                        "underline_prob": float(u_prob),
                        "underline_frac": float(u_frac),
                        "win_bold_probs": wb,
                        "win_italic_probs": wi,
                        "win_underline_probs": wu,
                        "fontFamily": line_font,
                        "fontSizePt": round(max(11.5, min(18.0, float(sz))), 1),
                        "sw_ratio": sw_r,
                        "slant_deg": slant_deg,
                        "rel_slant": rel_slant,
                    })
            except Exception as exc:
                LOG.debug("Typography batch inference fallback: %s", exc)
                typo_predictions = []

        # ── Phát hiện & tái tạo cấu trúc Bảng biểu 2D tự động (OpenCV Grid + Cell Clustering) ──
        detected_tables = []
        consumed_box_indices = set()
        _ai_h_prob = None
        _ai_v_prob = None
        _ai_extracted_grids = []

        # (a) Bảng bằng mạng nơ-ron TableLineNet tự huấn luyện:
        # Xóa đường viền bảng bằng vạch ngăn nền (white barrier) theo đúng lưới h_lines/v_lines
        # rồi cho DBNet + VietOCR đọc từng ô độc lập — không dính cột và không tạo chữ ảo ở khoảng trống.
        if getattr(self, "table_model", None) is not None and raw_boxes:
            try:
                if table_ref_img is not None and table_ref_img.shape[:2] == (height, width):
                    tbl_src_img = table_ref_img
                else:
                    tbl_src_img = img
                gray_tbl = cv2.cvtColor(tbl_src_img, cv2.COLOR_BGR2GRAY) if tbl_src_img.ndim == 3 else tbl_src_img
                h_prob, v_prob = predict_line_maps(self.table_model, gray_tbl, self.typo_device)
                extracted_grids = extract_tables(h_prob, v_prob, thr=0.30)
                _ai_h_prob, _ai_v_prob = h_prob, v_prob
                # Luôn kết hợp bản đồ đường kẻ từ ảnh đã tẩy trắng sạch (restored_img / img) để không bao giờ sót cột/hàng nằm trong bóng tối!
                alt_tbl_src = restored_img if (restored_img is not None and restored_img.shape[:2] == (height, width)) else img
                if alt_tbl_src is not tbl_src_img:
                    gray_tbl_alt = cv2.cvtColor(alt_tbl_src, cv2.COLOR_BGR2GRAY) if alt_tbl_src.ndim == 3 else alt_tbl_src
                    h_prob_a, v_prob_a = predict_line_maps(self.table_model, gray_tbl_alt, self.typo_device)
                    _ai_h_prob = np.maximum(_ai_h_prob, h_prob_a)
                    _ai_v_prob = np.maximum(_ai_v_prob, v_prob_a)
                    grids_alt = extract_tables(h_prob_a, v_prob_a, thr=0.30)
                    grids_fused = extract_tables(_ai_h_prob, _ai_v_prob, thr=0.30)

                    # Loại bỏ cột viền giả siêu hẹp (< 28px hoặc < 3.4% bề rộng trang) sát mép ngoài bảng (vd viền mép giấy bên phải job1 tạo cột rác 15px!)
                    sx_tmp = NET_W / float(width)
                    min_col_n = max(28.0, width * 0.034) * sx_tmp
                    def _prune_sliver_cols(gs):
                        for g in gs:
                            if not g.v_lines or len(g.v_lines) < 3:
                                continue
                            ym = 0.5 * (g.bbox[1] + g.bbox[3])
                            while len(g.v_lines) >= 3:
                                x_last = g.v_lines[-1][0] * ym + g.v_lines[-1][1]
                                x_prev = g.v_lines[-2][0] * ym + g.v_lines[-2][1]
                                if (x_last - x_prev) < min_col_n:
                                    g.v_lines = list(g.v_lines[:-1])
                                else:
                                    break
                            while len(g.v_lines) >= 3:
                                x0_v = g.v_lines[0][0] * ym + g.v_lines[0][1]
                                x1_v = g.v_lines[1][0] * ym + g.v_lines[1][1]
                                if (x1_v - x0_v) < min_col_n:
                                    g.v_lines = list(g.v_lines[1:])
                                else:
                                    break
                            g.n_cols = len(g.v_lines) - 1
                            nx0 = int(round(g.v_lines[0][0] * ym + g.v_lines[0][1]))
                            nx1 = int(round(g.v_lines[-1][0] * ym + g.v_lines[-1][1]))
                            g.bbox = (nx0, g.bbox[1], nx1, g.bbox[3])
                        return gs

                    _prune_sliver_cols(extracted_grids)
                    _prune_sliver_cols(grids_alt)
                    _prune_sliver_cols(grids_fused)

                    def _grid_score(gs):
                        if not gs:
                            return (0, 0)
                        valid_gs = [g for g in gs if g.n_rows >= 1 and 2 <= g.n_cols <= 12]
                        return (len(valid_gs), sum(g.n_rows * g.n_cols for g in valid_gs))
                    best_grids = extracted_grids
                    for cand_gs in (grids_alt, grids_fused):
                        if _grid_score(cand_gs) > _grid_score(best_grids):
                            best_grids = cand_gs
                    extracted_grids = best_grids
                _ai_extracted_grids = list(extracted_grids)
                sx_n, sy_n = NET_W / float(width), NET_H / float(height)
                for grid in extracted_grids:
                    if grid.n_rows < 1 or grid.n_cols < 2 or grid.n_cols > 12 or (grid.n_rows == 1 and grid.n_cols < 3):
                        continue
                    gx0, gy0, gx1, gy1 = grid.bbox
                    tx0, ty0, tx1, ty1 = int(gx0 / sx_n), int(gy0 / sy_n), int(gx1 / sx_n), int(gy1 / sy_n)

                    # Chặn 100% việc nhận nhầm HÌNH ẢNH MINH HỌA có vạch dọc (vd Hình 3.2: Bình ắc quy trên job3) thành Bảng biểu:
                    # Bảng văn bản thật luôn có nền giấy trắng chiếm đa số bên trong các ô; ảnh chụp bán sắc có nền xám/tối phủ kín!
                    _chk_tbl_src = restored_img if (restored_img is not None and restored_img.shape[:2] == (height, width)) else img
                    _chk_tbl_g = cv2.cvtColor(_chk_tbl_src, cv2.COLOR_BGR2GRAY) if _chk_tbl_src.ndim == 3 else _chk_tbl_src
                    _roi_chk_t = _chk_tbl_g[max(0, ty0 + 4) : min(height, ty1 - 4), max(0, tx0 + 4) : min(width, tx1 - 4)]
                    if _roi_chk_t.size >= 400:
                        _white_ratio_t = float((_roi_chk_t >= 215).mean())
                        _med_luma_t = float(np.median(_roi_chk_t))
                        if _white_ratio_t < 0.32 and _med_luma_t < 175.0:
                            LOG.info(
                                "  [TableGuard] Bỏ qua lưới giả trên ảnh minh họa tại (%d,%d..%d,%d) (white=%.2f, med=%.0f)",
                                tx0, ty0, tx1, ty1, _white_ratio_t, _med_luma_t,
                            )
                            continue

                    # Nếu viền trái cột 0 của bảng nằm chìm trong bóng gáy sách tối (vd scan2: cột Chúa nhật..Thứ bảy nằm ngay bên trái cột Sáng|Chiều),
                    # tự động mở rộng bổ sung cột 0 ở bên trái khi có >= 3 nhãn ngắn xếp dọc sát mép trái bảng!
                    if tx0 > width * 0.16 and grid.n_cols <= 10:
                        left_col_cands = [
                            b_item for idx_b, b_item in enumerate(raw_boxes)
                            if idx_b not in consumed_box_indices
                            and (ty0 - 10) <= 0.5 * (b_item["bbox"][1] + b_item["bbox"][3]) <= (ty1 + 10)
                            and b_item["bbox"][2] <= (tx0 + 26)
                            and (b_item["bbox"][2] - b_item["bbox"][0]) <= max(220.0, tx0 * 0.92)
                        ]
                        if len(left_col_cands) >= 3:
                            min_lx = max(6, int(min(b["bbox"][0] for b in left_col_cands)) - 12)
                            if tx0 - min_lx >= max(42, int(width * 0.08)):
                                a_v0 = grid.v_lines[0][0]
                                ymid_n = 0.5 * (gy0 + gy1)
                                new_x_n = max(2.0, min_lx * sx_n)
                                grid.v_lines = [(a_v0, new_x_n - a_v0 * ymid_n)] + list(grid.v_lines)
                                grid.n_cols = len(grid.v_lines) - 1
                                gx0 = int(round(new_x_n))
                                tx0 = int(gx0 / sx_n)
                                grid.bbox = (gx0, gy0, gx1, gy1)

                    # CHỈ mở rộng đáy hàng cuối khi bảng KHÔNG CÓ đường kẻ đáy rõ nét (bảng cụt đáy hở thật sự: bot_h_mean < 0.28)!
                    # Nếu bảng ĐÃ CÓ viền đáy đóng kín (như bảng Sáng|Chiều trên W4), TUYỆT ĐỐI KHÔNG kéo thêm dòng bên dưới (vd "3. Mỗi tối") vào bảng!
                    _has_solid_bottom = False
                    if _ai_h_prob is not None and grid.h_lines:
                        _yb0 = max(0, min(NET_H - 1, int(round(gy1)) - 2))
                        _yb1 = max(_yb0 + 1, min(NET_H, int(round(gy1)) + 3))
                        _xb0 = max(0, min(NET_W - 1, int(round(gx0)) + 2))
                        _xb1 = max(_xb0 + 1, min(NET_W, int(round(gx1)) - 2))
                        _bot_h_mean = float(_ai_h_prob[_yb0:_yb1, _xb0:_xb1].max(axis=0).mean())
                        _has_solid_bottom = _bot_h_mean >= 0.28

                    if not _has_solid_bottom:
                        col_x_bounds = []
                        y_bot_n = gy1
                        for c_k in range(grid.n_cols):
                            av0, bv0 = grid.v_lines[c_k]
                            av1, bv1 = grid.v_lines[c_k + 1]
                            cx0_img = (av0 * y_bot_n + bv0) / sx_n
                            cx1_img = (av1 * y_bot_n + bv1) / sx_n
                            col_x_bounds.append((min(cx0_img, cx1_img), max(cx0_img, cx1_img)))

                        below_cands = sorted(
                            (
                                (b_item["bbox"][1], idx_b, b_item)
                                for idx_b, b_item in enumerate(raw_boxes)
                                if idx_b not in consumed_box_indices and b_item["bbox"][3] > ty1
                            ),
                            key=lambda it: it[0],
                        )
                        extended_ty1 = ty1
                        for _by1, _idx_b, _b_item in below_cands:
                            bx1_c, by1_c, bx2_c, by2_c = _b_item["bbox"]
                            if by1_c > extended_ty1 + max(28, int(round(median_body_h * 1.65))):
                                break
                            fits_one_col = any(
                                bx1_c >= (c0 - 16) and bx2_c <= (c1 + 16) and (bx2_c - bx1_c) <= (c1 - c0) * 1.05
                                for c0, c1 in col_x_bounds
                            )
                            if fits_one_col:
                                extended_ty1 = max(extended_ty1, by2_c + 8)
                        if extended_ty1 > ty1:
                            ty1 = min(height, extended_ty1)
                            gy1 = int(round(ty1 * sy_n))
                            grid.h_lines[-1] = (0.0, float(ty1 * sy_n))
                            grid.bbox = (gx0, gy0, gx1, gy1)

                    # Xóa đường kẻ bảng bằng đường cong siêu mảnh 3px bám theo chuỗi (Chained Curved 3px Ridge Polyline):
                    # Kết hợp `_ai_h_prob` + độ tối phân vị 75% liên tục theo phương ngang (chỉ sáng lên trên đường kẻ liền nét, miễn nhiễm chữ!)
                    # giúp bám chính xác đường kẻ cong 20-30px ở mép sách mà KHÔNG nhảy vào chữ hay hàng kề!
                    clean_tbl = img.copy()
                    x_pad0, y_pad0 = max(0, tx0 - 12), max(0, ty0 - 14)
                    x_pad1, y_pad1 = min(width, tx1 + 14), min(height, ty1 + 26)
                    roi_tbl_bgr = clean_tbl[y_pad0:y_pad1, x_pad0:x_pad1]
                    roi_tbl_g = cv2.cvtColor(roi_tbl_bgr, cv2.COLOR_BGR2GRAY) if roi_tbl_bgr.ndim == 3 else roi_tbl_bgr
                    bg_vals = np.percentile(roi_tbl_bgr, 88, axis=(0, 1))
                    bg_color = tuple(int(v) for v in bg_vals) if clean_tbl.ndim == 3 else int(bg_vals)
                    rh_t, rw_t = roi_tbl_g.shape[:2]
                    _h_prob_roi_full = None
                    _v_prob_roi_full = None
                    curved_h_polylines: list[tuple[np.ndarray, np.ndarray]] = []
                    if rh_t >= 20 and rw_t >= 20:
                        if _ai_h_prob is not None and _ai_v_prob is not None:
                            _hp_full = cv2.resize(_ai_h_prob.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
                            _vp_full = cv2.resize(_ai_v_prob.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
                            _h_prob_roi_full = _hp_full[y_pad0:y_pad1, x_pad0:x_pad1]
                            _v_prob_roi_full = _vp_full[y_pad0:y_pad1, x_pad0:x_pad1]

                        p85_tbl_g = float(np.percentile(roi_tbl_g, 85))
                        min_row_gap_px = min(
                            [
                                max(14, int(round((grid.h_lines[idx_h + 1][1] - grid.h_lines[idx_h][1]) / sy_n)))
                                for idx_h in range(len(grid.h_lines) - 1)
                            ]
                        ) if len(grid.h_lines) >= 2 else 28

                        def _eval_h_ridge(xl_i: int, y_ctr: int, half_w: int) -> tuple[int, float]:
                            ya = max(0, y_ctr - half_w)
                            yb = min(rh_t, y_ctr + half_w + 1)
                            xa = max(0, xl_i - 8)
                            xb = min(rw_t, xl_i + 9)
                            if yb <= ya or xb <= xa:
                                return int(np.clip(y_ctr, 0, rh_t - 1)), 0.0
                            # Phân vị 75% theo trục ngang: đường kẻ bảng đen liên tục >=75% bề rộng 17px -> tối rõ rệt; chữ in có khe trắng -> sáng!
                            q75_row = np.percentile(roi_tbl_g[ya:yb, xa:xb], 75, axis=1)
                            ink_sc = np.clip((p85_tbl_g - q75_row) / 60.0, 0.0, 1.5)
                            if _h_prob_roi_full is not None:
                                pr_sc = _h_prob_roi_full[ya:yb, xa:xb].mean(axis=1)
                            else:
                                pr_sc = np.zeros_like(ink_sc)
                            ys_cand = np.arange(ya, yb, dtype=np.float32)
                            comb = 0.65 * pr_sc + 0.90 * ink_sc - 0.012 * np.abs(ys_cand - float(y_ctr))
                            bi = int(np.argmax(comb))
                            best_str = float(max(pr_sc[bi], ink_sc[bi]))
                            return ya + bi, best_str

                        # Dò chuỗi liên tục từng đường kẻ ngang từ điểm neo rõ nhất -> tỏa ra 2 phía (bước ±4px/12px ngang)
                        xs_s = list(range(0, rw_t, 12))
                        if xs_s[-1] != rw_t - 1:
                            xs_s.append(rw_t - 1)
                        xs_s_arr = np.asarray(xs_s, dtype=np.float32)
                        anc_half_w = min(9, max(4, min_row_gap_px // 3))
                        prev_ys_sm: list[int] | None = None
                        for a_l, b_l in grid.h_lines:
                            y_ests = [int(round((a_l * ((x_pad0 + xl) * sx_n) + b_l) / sy_n)) - y_pad0 for xl in xs_s]
                            # Chọn điểm neo trong 70% bên trái/giữa nơi tờ giấy ít cong nhất
                            anc_lim = max(1, int(len(xs_s) * 0.72))
                            best_anc_k, best_anc_y, best_anc_s = 0, int(np.clip(y_ests[0], 0, rh_t - 1)), -1.0
                            for k_i in range(anc_lim):
                                yk, sk = _eval_h_ridge(xs_s[k_i], y_ests[k_i], anc_half_w)
                                if sk > best_anc_s:
                                    best_anc_k, best_anc_y, best_anc_s = k_i, yk, sk
                            ys_raw = [0] * len(xs_s)
                            ys_raw[best_anc_k] = best_anc_y
                            # Dò về bên phải theo chuỗi liên tục (theo sát độ cong mép sách mà không nhảy hàng!)
                            for k_i in range(best_anc_k + 1, len(xs_s)):
                                slope_r = 0.0
                                if k_i - best_anc_k >= 2:
                                    slope_r = float(np.clip(ys_raw[k_i - 1] - ys_raw[k_i - 2], -3.5, 3.5))
                                y_pred = int(round(ys_raw[k_i - 1] + 0.65 * slope_r))
                                yk, sk = _eval_h_ridge(xs_s[k_i], y_pred, 4)
                                if sk >= 0.24:
                                    ys_raw[k_i] = yk
                                else:
                                    ys_raw[k_i] = int(np.clip(round(0.88 * y_pred + 0.12 * y_ests[k_i]), 0, rh_t - 1))
                            # Dò về bên trái theo chuỗi liên tục
                            for k_i in range(best_anc_k - 1, -1, -1):
                                slope_l = 0.0
                                if best_anc_k - k_i >= 2:
                                    slope_l = float(np.clip(ys_raw[k_i + 1] - ys_raw[k_i + 2], -3.5, 3.5))
                                y_pred = int(round(ys_raw[k_i + 1] + 0.65 * slope_l))
                                yk, sk = _eval_h_ridge(xs_s[k_i], y_pred, 4)
                                if sk >= 0.24:
                                    ys_raw[k_i] = yk
                                else:
                                    ys_raw[k_i] = int(np.clip(round(0.88 * y_pred + 0.12 * y_ests[k_i]), 0, rh_t - 1))
                            # Làm mượt trung vị cục bộ (window=5) và đảm bảo không cắt nhau giữa 2 đường liên tiếp
                            ys_sm = [int(round(float(np.median(ys_raw[max(0, i - 2) : min(len(ys_raw), i + 3)])))) for i in range(len(ys_raw))]
                            if prev_ys_sm is not None:
                                ys_sm = [max(prev_ys_sm[i] + 10, ys_sm[i]) for i in range(len(ys_sm))]
                                ys_sm = [int(np.clip(v, 0, rh_t - 1)) for v in ys_sm]
                            prev_ys_sm = ys_sm
                            curved_h_polylines.append((xs_s_arr, np.asarray(ys_sm, dtype=np.float32)))
                            poly_h = np.array([[x_pad0 + xl, y_pad0 + yl] for xl, yl in zip(xs_s, ys_sm)], dtype=np.int32)
                            cv2.polylines(clean_tbl, [poly_h], isClosed=False, color=bg_color, thickness=3)

                        # Dò sống đường kẻ dọc cong theo từng bước 12px (dùng phân vị 75% dọc) -> vẽ nét trắng mảnh thickness=4
                        for a_l, b_l in grid.v_lines:
                            ys_s = list(range(0, rh_t, 12))
                            if ys_s[-1] != rh_t - 1:
                                ys_s.append(rh_t - 1)
                            xs_raw = []
                            for yl in ys_s:
                                x_est = int(round((a_l * ((y_pad0 + yl) * sy_n) + b_l) / sx_n)) - x_pad0
                                x_pk = x_est
                                if _v_prob_roi_full is not None:
                                    xa, xb = max(0, x_est - 10), min(rw_t, x_est + 11)
                                    ya, yb = max(0, yl - 8), min(rh_t, yl + 9)
                                    if xb > xa and yb > ya:
                                        prof = _v_prob_roi_full[ya:yb, xa:xb].mean(axis=0)
                                        if float(prof.max()) >= 0.22:
                                            x_pk = xa + int(np.argmax(prof))
                                xd0, xd1 = max(0, x_pk - 3), min(rw_t, x_pk + 4)
                                ya, yb = max(0, yl - 8), min(rh_t, yl + 9)
                                if xd1 > xd0 and yb > ya:
                                    q75_col = np.percentile(roi_tbl_g[ya:yb, xd0:xd1], 75, axis=0)
                                    if float(q75_col.min()) < p85_tbl_g - 18.0:
                                        x_pk = xd0 + int(np.argmin(q75_col))
                                xs_raw.append(int(np.clip(x_pk, 0, rw_t - 1)))
                            xs_sm = [int(round(float(np.median(xs_raw[max(0, i - 2) : min(len(xs_raw), i + 3)])))) for i in range(len(xs_raw))]
                            poly_v = np.array([[x_pad0 + xl, y_pad0 + yl] for xl, yl in zip(xs_sm, ys_s)], dtype=np.int32)
                            cv2.polylines(clean_tbl, [poly_v], isClosed=False, color=bg_color, thickness=4)

                    def _curved_h_bounds_at(cx_p: float) -> list[float]:
                        if curved_h_polylines and len(curved_h_polylines) == len(grid.h_lines):
                            lx_q = float(np.clip(cx_p - x_pad0, 0.0, max(0.0, float(rw_t - 1))))
                            ys_at = [y_pad0 + float(np.interp(lx_q, xs_p, ys_p)) for xs_p, ys_p in curved_h_polylines]
                            ys_at.sort()
                            return ys_at
                        return sorted(float((a_h * (cx_p * sx_n) + b_h) / sy_n) for a_h, b_h in grid.h_lines)

                    def _is_inside_curved_table(cx_p: float, cy_p: float, by0_p: float, by1_p: float) -> bool:
                        x_l_c = float((grid.v_lines[0][0] * (cy_p * sy_n) + grid.v_lines[0][1]) / sx_n)
                        x_r_c = float((grid.v_lines[-1][0] * (cy_p * sy_n) + grid.v_lines[-1][1]) / sx_n)
                        if cx_p < x_l_c - 6.0 or cx_p > x_r_c + 6.0:
                            return False
                        y_hs = _curved_h_bounds_at(cx_p)
                        if len(y_hs) < 2:
                            return False
                        y_top_c, y_bot_c = y_hs[0], y_hs[-1]
                        if cy_p < y_top_c + 1.0 or cy_p > y_bot_c - 1.0:
                            return False
                        ov_h = max(0.0, min(by1_p, y_bot_c + 2.0) - max(by0_p, y_top_c - 2.0))
                        return ov_h >= 0.50 * max(1.0, by1_p - by0_p)

                    # Hàm xác định đúng hàng `r_i` theo đúng các đường kẻ ngang cong đã dò tại hoành độ `cx`
                    def _locate_curved_cell(cx_p: float, cy_p: float) -> tuple[int, int]:
                        r_loc, c_loc = grid.locate(cx_p * sx_n, cy_p * sy_n)
                        y_hs = _curved_h_bounds_at(cx_p)
                        if len(y_hs) >= 2:
                            r_found = 0
                            for rk in range(len(y_hs) - 1):
                                if cy_p >= y_hs[rk]:
                                    r_found = rk
                            r_loc = min(grid.n_rows - 1, max(0, r_found))
                        return r_loc, c_loc

                    # Thu thập matched_g SAU KHI có đường biên cong thực tế để tuyệt đối không nuốt tiêu đề ngay dưới đáy bảng!
                    matched_g = []
                    for idx_b, b_item in enumerate(raw_boxes):
                        if idx_b in consumed_box_indices:
                            continue
                        bx1, by1, bx2, by2 = b_item["bbox"]
                        bcx, bcy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
                        if _is_inside_curved_table(bcx, bcy, float(by1), float(by2)):
                            matched_g.append(idx_b)

                    crop_tbl = clean_tbl[y_pad0:y_pad1, x_pad0:x_pad1]
                    # Nếu bảng chạm sát đáy ảnh (như W5 cụt đáy), đệm thêm 10px trắng phía dưới để DBNet & VietOCR không bị mất chân chữ!
                    if y_pad1 >= height - 6:
                        crop_tbl = cv2.copyMakeBorder(crop_tbl, 0, 10, 0, 0, cv2.BORDER_CONSTANT, value=bg_color)
                    cell_dt_boxes, _ = self.ocr_instance.text_detector(crop_tbl)
                    _restore_torch_threads()
                    crops_for_rec = []
                    coords_for_rec = []
                    if cell_dt_boxes is not None:
                        for c_box in cell_dt_boxes:
                            pts = _order_poly(np.asarray(c_box, dtype=np.float32))
                            pts[:, 0] += x_pad0
                            pts[:, 1] += y_pad0
                            cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
                            by0_d, by1_d = float(pts[:, 1].min()), float(pts[:, 1].max())
                            if not _is_inside_curved_table(cx, cy, by0_d, by1_d):
                                continue
                            r_i, c_i = _locate_curved_cell(cx, cy)
                            # Kẹp biên NGANG theo 2 cạnh cột và biên DỌC theo đúng đường kẻ ngang cong thực tế của hàng r_i!
                            q_c = grid.cell_quad(r_i, c_i)
                            tl_q = (q_c[0][0] / sx_n, q_c[0][1] / sy_n)
                            tr_q = (q_c[1][0] / sx_n, q_c[1][1] / sy_n)
                            br_q = (q_c[2][0] / sx_n, q_c[2][1] / sy_n)
                            bl_q = (q_c[3][0] / sx_n, q_c[3][1] / sy_n)
                            ty_f = float(np.clip((cy - 0.5 * (tl_q[1] + tr_q[1])) / max(1.0, 0.5 * (bl_q[1] + br_q[1]) - 0.5 * (tl_q[1] + tr_q[1])), 0.0, 1.0))
                            qx0_c = (tl_q[0] + ty_f * (bl_q[0] - tl_q[0])) + 1.5
                            qx1_c = (tr_q[0] + ty_f * (br_q[0] - tr_q[0])) - 1.5
                            y_hs_c = _curved_h_bounds_at(cx)
                            if len(y_hs_c) > r_i + 1:
                                qy0_c = y_hs_c[r_i] - 1.5
                                qy1_c = y_hs_c[r_i + 1] + 1.5
                            else:
                                tx_f = float(np.clip((cx - 0.5 * (tl_q[0] + bl_q[0])) / max(1.0, 0.5 * (tr_q[0] + br_q[0]) - 0.5 * (tl_q[0] + bl_q[0])), 0.0, 1.0))
                                qy0_c = (tl_q[1] + tx_f * (tr_q[1] - tl_q[1])) - 4.0
                                qy1_c = (bl_q[1] + tx_f * (br_q[1] - bl_q[1])) + 4.0
                            if qx1_c > qx0_c + 8.0 and qy1_c > qy0_c + 8.0:
                                pts[:, 0] = np.clip(pts[:, 0], qx0_c, qx1_c)
                                pts[:, 1] = np.clip(pts[:, 1], max(0.0, qy0_c), min(float(height - 1), qy1_c))
                            c_img = _rotate_crop(clean_tbl, pts, pad_x=6, pad_y=None)
                            ch_c, cw_c = c_img.shape[:2]
                            if ch_c < 8 or cw_c < 8:
                                continue
                            # Co khung dọc sát mực (+6px, ngưỡng >= 2px) giúp giữ trọn dấu tiếng Việt trong ô bảng
                            if ch_c >= 14:
                                cg_s = cv2.cvtColor(c_img, cv2.COLOR_BGR2GRAY) if c_img.ndim == 3 else c_img
                                p85_cg = float(np.percentile(cg_s, 85))
                                nz_cg = np.where((cg_s < max(45.0, p85_cg - 22.0)).sum(axis=1) >= 2)[0]
                                if len(nz_cg) >= 6:
                                    y0_cg, y1_cg = max(0, int(nz_cg[0]) - 5), min(ch_c, int(nz_cg[-1]) + 6)
                                    if (y1_cg - y0_cg) >= 12:
                                        c_img = c_img[y0_cg:y1_cg, :]
                                        ch_c, cw_c = c_img.shape[:2]
                            nw_c = min(480, max(32, int(round(cw_c * (32.0 / max(1, ch_c))))))
                            rs_c = cv2.resize(c_img, (nw_c, 32), interpolation=cv2.INTER_AREA)
                            crops_for_rec.append(Image.fromarray(cv2.cvtColor(rs_c, cv2.COLOR_BGR2RGB)))
                            coords_for_rec.append((
                                r_i,
                                c_i,
                                float(pts[:, 0].min()),
                                float(pts[:, 1].min()),
                                float(pts[:, 0].max()),
                                float(pts[:, 1].max()),
                            ))

                    # Nhận dạng từng mảnh ô theo nhóm độ rộng sát nhau (width bucketing) + Dual-Head VietOCR Camera Ensemble
                    cell_buf = [[[] for _ in range(grid.n_cols)] for _ in range(grid.n_rows)]
                    if crops_for_rec and self.viet_recognizer is not None:
                        try:
                            from vietnamese_syllable_validator import invalid_syllables as _tbl_inv_syl
                        except ImportError:
                            from worker.vietnamese_syllable_validator import invalid_syllables as _tbl_inv_syl

                        idx_crops = sorted(enumerate(crops_for_rec), key=lambda it: it[1].size[0])
                        tbl_buckets: list[list[tuple[int, Image.Image]]] = []
                        for it_c in idx_crops:
                            w_c = it_c[1].size[0]
                            if not tbl_buckets or len(tbl_buckets[-1]) >= 8 or w_c > tbl_buckets[-1][0][1].size[0] * 1.18:
                                tbl_buckets.append([it_c])
                            else:
                                tbl_buckets[-1].append(it_c)

                        rec_texts = [""] * len(crops_for_rec)
                        tbl_base_probs = [0.85] * len(crops_for_rec)
                        tbl_ft_cands: list[tuple[int, Image.Image]] = []
                        _has_tbl_ft = getattr(self, "viet_camera_recognizer", None) is not None

                        for bkt in tbl_buckets:
                            b_imgs = [x[1] for x in bkt]
                            try:
                                with torch.inference_mode():
                                    b_txts, b_prbs = self.viet_recognizer.predict_batch(b_imgs, return_prob=True)
                            except Exception:
                                with torch.inference_mode():
                                    b_txts = self.viet_recognizer.predict_batch(b_imgs)
                                b_prbs = [0.90] * len(b_txts)
                            for (orig_i, pil_c), t_b, p_b in zip(bkt, b_txts, b_prbs):
                                txt_use = (t_b or "").strip()
                                try:
                                    prb_use = float(p_b) if not np.isnan(float(p_b)) else 0.85
                                except Exception:
                                    prb_use = 0.85
                                rec_texts[orig_i] = txt_use
                                tbl_base_probs[orig_i] = prb_use
                                _tbl_has_sym_or_up = (
                                    any(ch in "()/-:.,0123456789!?" for ch in txt_use)
                                    or any(len(tk) >= 2 and tk.isupper() for tk in txt_use.split())
                                )
                                if (
                                    _has_tbl_ft
                                    and txt_use
                                    and (prb_use < 0.94 or _tbl_has_sym_or_up or len(_tbl_inv_syl(txt_use, allow_loanwords=True)) > 0)
                                ):
                                    tbl_ft_cands.append((orig_i, pil_c))

                        # Batch Camera FT cho các ô bảng cần đối chiếu (thay vì chạy lẻ từng ô batch_size=1)
                        if tbl_ft_cands:
                            import unicodedata as _ud_tbl
                            def _strip_acc_tbl(s_in: str) -> str:
                                s_n = _ud_tbl.normalize("NFD", (s_in or "").lower().replace("đ", "d"))
                                return "".join(ch for ch in s_n if _ud_tbl.category(ch) != "Mn")
                            def _count_vn_acc_tbl(s_in: str) -> int:
                                s_n = _ud_tbl.normalize("NFD", (s_in or "").lower())
                                return sum(1 for ch in s_n if _ud_tbl.category(ch) == "Mn" or ch == "đ")

                            tbl_ft_cands.sort(key=lambda it: it[1].size[0])
                            tbl_ft_buckets: list[list[tuple[int, Image.Image]]] = []
                            for it_tf in tbl_ft_cands:
                                w_tf = it_tf[1].size[0]
                                if not tbl_ft_buckets or len(tbl_ft_buckets[-1]) >= 8 or w_tf > tbl_ft_buckets[-1][0][1].size[0] * 1.18:
                                    tbl_ft_buckets.append([it_tf])
                                else:
                                    tbl_ft_buckets[-1].append(it_tf)
                            for tf_bkt in tbl_ft_buckets:
                                tf_imgs = [x[1] for x in tf_bkt]
                                try:
                                    with torch.inference_mode():
                                        ft_ts, ft_ps = self.viet_camera_recognizer.predict_batch(tf_imgs, return_prob=True)
                                    for (orig_i, _), ft_t, ft_p in zip(tf_bkt, ft_ts, ft_ps):
                                        cand_t = (ft_t or "").strip()
                                        try:
                                            cand_p = float(ft_p) if not np.isnan(float(ft_p)) else 0.0
                                        except Exception:
                                            cand_p = 0.0
                                        txt_use = rec_texts[orig_i]
                                        prb_use = tbl_base_probs[orig_i]
                                        if cand_t and not is_gibberish_or_handwriting_text(cand_t):
                                            c_clean0 = sanitize_punctuation_and_symbols(txt_use, cand_t)
                                            c_clean1 = sanitize_punctuation_and_symbols(cand_t, txt_use)
                                            inv0 = len(_tbl_inv_syl(c_clean0, allow_loanwords=True))
                                            inv1 = len(_tbl_inv_syl(c_clean1, allow_loanwords=True))
                                            an0 = punct_anomaly_score(txt_use)
                                            an1 = punct_anomaly_score(cand_t)
                                            same_base_more_acc = (
                                                _strip_acc_tbl(c_clean1) == _strip_acc_tbl(c_clean0)
                                                and _count_vn_acc_tbl(c_clean1) > _count_vn_acc_tbl(c_clean0)
                                                and inv1 <= inv0
                                                and an1 <= an0
                                                and cand_p >= prb_use - 0.06
                                            )
                                            if (
                                                (inv1 < inv0 and cand_p >= prb_use - 0.14)
                                                or (an1 < an0 and inv1 <= inv0 and cand_p >= prb_use - 0.08)
                                                or (inv1 == inv0 and an1 <= an0 and cand_p > prb_use + 0.04)
                                                or same_base_more_acc
                                            ):
                                                rec_texts[orig_i] = c_clean1
                                            else:
                                                rec_texts[orig_i] = c_clean0
                                except Exception:
                                    pass

                        for (r_i, c_i, x0_v, y0_v, x1_v, y1_v), txt_r in zip(coords_for_rec, rec_texts):
                            t_clean = normalize_vietnamese_text(sanitize_punctuation_and_symbols(txt_r or "")).strip()
                            if t_clean and not is_gibberish_or_handwriting_text(t_clean):
                                cell_buf[r_i][c_i].append({
                                    "x0": x0_v, "y0": y0_v, "x1": x1_v, "y1": y1_v, "text": t_clean
                                })

                    # Bù an toàn từ raw_boxes nếu ô có box nằm gọn bên trong nhưng bị sót (dùng đúng tọa độ đường kẻ cong!)
                    for idx_b in matched_g:
                        bx1, by1, bx2, by2 = raw_boxes[idx_b]["bbox"]
                        r_i, c_i = _locate_curved_cell((bx1 + bx2) / 2.0, (by1 + by2) / 2.0)
                        q_rc = grid.cell_quad(r_i, c_i)
                        col_w_img = max(1.0, (q_rc[1][0] - q_rc[0][0]) / sx_n)
                        if not cell_buf[r_i][c_i] and (bx2 - bx1) <= col_w_img * 1.15:
                            fallback_t = normalize_vietnamese_text(raw_boxes[idx_b]["text"]).strip()
                            if fallback_t:
                                cell_buf[r_i][c_i].append({
                                    "x0": float(bx1), "y0": float(by1), "x1": float(bx2), "y1": float(by2), "text": fallback_t
                                })

                    # Bù trực tiếp từng ô còn trống NHƯNG thực tế có nét mực chữ bên trong (vd ô tiêu đề hẹp "Thứ\nhai", "Thứ\nba", "Thứ\ntư" bị DBNet bỏ qua!)
                    if self.viet_recognizer is not None:
                        direct_pil_list = []
                        direct_meta = []
                        clean_tbl_g = cv2.cvtColor(clean_tbl, cv2.COLOR_BGR2GRAY) if clean_tbl.ndim == 3 else clean_tbl
                        for r_i in range(grid.n_rows):
                            for c_i in range(grid.n_cols):
                                if cell_buf[r_i][c_i]:
                                    continue
                                q_rc = grid.cell_quad(r_i, c_i)
                                # Nắn thẳng đúng tứ giác ô cong thực tế bằng warpPerspective (dùng tọa độ đường kẻ cong tại 2 cạnh cột!)
                                xl_tl, xr_tr = q_rc[0][0] / sx_n, q_rc[1][0] / sx_n
                                xl_bl, xr_br = q_rc[3][0] / sx_n, q_rc[2][0] / sx_n
                                y_hs_l = _curved_h_bounds_at(0.5 * (xl_tl + xl_bl))
                                y_hs_r = _curved_h_bounds_at(0.5 * (xr_tr + xr_br))
                                if len(y_hs_l) > r_i + 1 and len(y_hs_r) > r_i + 1:
                                    tl_y, tr_y, br_y, bl_y = y_hs_l[r_i], y_hs_r[r_i], y_hs_r[r_i + 1], y_hs_l[r_i + 1]
                                else:
                                    tl_y, tr_y, br_y, bl_y = q_rc[0][1] / sy_n, q_rc[1][1] / sy_n, q_rc[2][1] / sy_n, q_rc[3][1] / sy_n
                                pts_q = np.array(
                                    [[xl_tl, tl_y], [xr_tr, tr_y], [xr_br, br_y], [xl_bl, bl_y]],
                                    dtype=np.float32,
                                )
                                cw_q = int(round(max(np.linalg.norm(pts_q[1] - pts_q[0]), np.linalg.norm(pts_q[2] - pts_q[3]))))
                                ch_q = int(round(max(np.linalg.norm(pts_q[3] - pts_q[0]), np.linalg.norm(pts_q[2] - pts_q[1]))))
                                if cw_q < 18 or ch_q < 16:
                                    continue
                                dst_q = np.array([[0, 0], [cw_q - 1, 0], [cw_q - 1, ch_q - 1], [0, ch_q - 1]], dtype=np.float32)
                                M_q = cv2.getPerspectiveTransform(pts_q, dst_q)
                                cell_rect_bgr = cv2.warpPerspective(clean_tbl, M_q, (cw_q, ch_q), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                                in_x, in_y = min(4, cw_q // 8), min(3, ch_q // 8)
                                cell_inner_bgr = cell_rect_bgr[in_y : ch_q - in_y, in_x : cw_q - in_x]
                                if cell_inner_bgr.shape[0] < 10 or cell_inner_bgr.shape[1] < 12:
                                    continue
                                roi_g = cv2.cvtColor(cell_inner_bgr, cv2.COLOR_BGR2GRAY) if cell_inner_bgr.ndim == 3 else cell_inner_bgr
                                cx0_i = max(0, int(round(pts_q[:, 0].min())) + in_x)
                                cy0_i = max(0, int(round(pts_q[:, 1].min())) + in_y)
                                p85_r = float(np.percentile(roi_g, 85))
                                ink_r = (roi_g < max(45.0, p85_r - 26.0)).astype(np.uint8)
                                if int(ink_r.sum()) < 22:
                                    continue
                                # Tách từng dòng mực ngang bên trong ô (chấp nhận khe trống >= 3px)
                                row_cnt = ink_r.sum(axis=1)
                                in_run = False
                                r_start = 0
                                sub_bands = []
                                for ry_k, rv in enumerate(row_cnt):
                                    if rv >= 2:
                                        if not in_run:
                                            in_run = True
                                            r_start = ry_k
                                    else:
                                        if in_run:
                                            sub_bands.append([r_start, ry_k])
                                            in_run = False
                                if in_run:
                                    sub_bands.append([r_start, len(row_cnt)])
                                merged_bands = []
                                for sb in sub_bands:
                                    if merged_bands and (sb[0] - merged_bands[-1][1]) <= 4:
                                        merged_bands[-1][1] = sb[1]
                                    else:
                                        merged_bands.append(sb)
                                ih_ci, iw_ci = cell_inner_bgr.shape[:2]
                                for by_a, by_b in merged_bands:
                                    if (by_b - by_a) < 8:
                                        continue
                                    col_cnt = ink_r[by_a:by_b, :].sum(axis=0)
                                    nz_x = np.where(col_cnt >= 1)[0]
                                    if len(nz_x) < 4 or (int(nz_x[-1]) - int(nz_x[0])) < 3:
                                        continue
                                    sx0_d = max(0, int(nz_x[0]) - 5)
                                    sx1_d = min(iw_ci, int(nz_x[-1]) + 6)
                                    sy0_d = max(0, by_a - 4)
                                    sy1_d = min(ih_ci, by_b + 5)
                                    sub_bgr = cell_inner_bgr[sy0_d:sy1_d, sx0_d:sx1_d]
                                    lx0_c, lx1_c = cx0_i + sx0_d, cx0_i + sx1_d
                                    ly0_c, ly1_c = cy0_i + sy0_d, cy0_i + sy1_d
                                    sh_d, sw_d = sub_bgr.shape[:2]
                                    if sh_d < 8 or sw_d < 5:
                                        continue
                                    # Khử bóng cục bộ trên mảnh ô bảng tối trước khi đọc bằng VietOCR
                                    sub_g_d = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2GRAY) if sub_bgr.ndim == 3 else sub_bgr
                                    if float(np.percentile(sub_g_d, 85)) < 232.0:
                                        bg_d = cv2.morphologyEx(
                                            sub_g_d,
                                            cv2.MORPH_CLOSE,
                                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (min(sw_d | 1, 25), min(sh_d | 1, 15))),
                                        ).astype(np.float32)
                                        sub_n_d = np.clip((sub_g_d.astype(np.float32) / np.maximum(bg_d, 28.0)) * 252.0, 0.0, 255.0).astype(np.uint8)
                                        sub_bgr = cv2.cvtColor(sub_n_d, cv2.COLOR_GRAY2BGR)
                                    # Đệm viền trắng quanh mảnh chữ ô bảng (đặc biệt giúp ô ngắn 1-4 ký tự không bị biến dạng khi resize h=32!)
                                    sub_bgr_p = cv2.copyMakeBorder(sub_bgr, 4, 4, 6, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                                    sh_p, sw_p = sub_bgr_p.shape[:2]
                                    nw_d = min(420, max(32, int(round(sw_p * (32.0 / max(1, sh_p))))))
                                    rs_d = cv2.resize(sub_bgr_p, (nw_d, 32), interpolation=cv2.INTER_AREA)
                                    direct_pil_list.append(Image.fromarray(cv2.cvtColor(rs_d, cv2.COLOR_BGR2RGB)))
                                    direct_meta.append((r_i, c_i, float(lx0_c), float(ly0_c), float(lx1_c), float(ly1_c), sub_bgr_p))
                        if direct_pil_list:
                            try:
                                with torch.inference_mode():
                                    d_txts, d_prbs = self.viet_recognizer.predict_batch(direct_pil_list, return_prob=True)
                                d_ft_txts, d_ft_prbs = None, None
                                if getattr(self, "viet_camera_recognizer", None) is not None:
                                    try:
                                        with torch.inference_mode():
                                            d_ft_txts, d_ft_prbs = self.viet_camera_recognizer.predict_batch(direct_pil_list, return_prob=True)
                                    except Exception:
                                        d_ft_txts, d_ft_prbs = None, None
                                d_pad_res = None
                                _pad_rec_c = getattr(getattr(self, "ocr_instance", None), "text_recognizer", None)
                                if _pad_rec_c is not None and len(direct_meta) <= 48:
                                    try:
                                        d_pad_res, _ = _pad_rec_c([m[6] for m in direct_meta])
                                        _restore_torch_threads()
                                    except Exception:
                                        _restore_torch_threads()
                                        d_pad_res = None
                                for d_idx, ((r_i, c_i, x0_d, y0_d, x1_d, y1_d, _crop_d), dt_s, dp_s) in enumerate(zip(direct_meta, d_txts, d_prbs)):
                                    raw_v_d = (dt_s or "").strip()
                                    raw_f_d = (d_ft_txts[d_idx] or "").strip() if (d_ft_txts is not None and d_idx < len(d_ft_txts)) else ""
                                    t_d = normalize_vietnamese_text(sanitize_punctuation_and_symbols(raw_v_d, raw_f_d)).strip()
                                    p_d = float(dp_s) if not np.isnan(float(dp_s)) else 0.0
                                    if raw_f_d:
                                        t_df = normalize_vietnamese_text(sanitize_punctuation_and_symbols(raw_f_d, raw_v_d)).strip()
                                        p_df = float(d_ft_prbs[d_idx]) if (d_ft_prbs is not None and not np.isnan(float(d_ft_prbs[d_idx]))) else 0.0
                                        if t_df and not is_gibberish_or_handwriting_text(t_df):
                                            if (not t_d) or (punct_anomaly_score(raw_f_d) <= punct_anomaly_score(raw_v_d) and p_df > p_d + 0.04):
                                                t_d, p_d = t_df, p_df
                                    if d_pad_res is not None and d_idx < len(d_pad_res):
                                        pt_d, pp_d = d_pad_res[d_idx]
                                        pt_d = (pt_d or "").strip()
                                        try:
                                            pp_df = float(pp_d) if not np.isnan(float(pp_d)) else 0.0
                                        except Exception:
                                            pp_df = 0.0
                                        if pt_d and pp_df >= 0.78:
                                            # Ô ngắn chứa số/ký hiệu toán học (`=`, `+`, `30.000`, `(x)`, `a.`, `1.000`) -> ưu tiên PaddleOCR nếu sạch hơn!
                                            is_sym_or_num_pad = bool(re.match(r"^(?:[=+\-*/×÷<>%]+|\([a-zA-Z0-9]\)|[a-zA-Z]\.|[\d.,]+%?)$", pt_d))
                                            if (is_sym_or_num_pad and pp_df >= 0.84) or (not t_d and pp_df >= 0.82):
                                                t_d, p_d = pt_d, max(p_d, pp_df)
                                            elif t_d:
                                                t_d = normalize_vietnamese_text(sanitize_punctuation_and_symbols(fuse_paddle_punctuation(t_d, pt_d, pp_df, raw_f_d), raw_f_d)).strip()
                                    if t_d and p_d >= 0.42 and not is_gibberish_or_handwriting_text(t_d):
                                        cell_buf[r_i][c_i].append({
                                            "x0": x0_d, "y0": y0_d, "x1": x1_d, "y1": y1_d, "text": t_d
                                        })
                            except Exception:
                                pass

                    # Lắp ghép nội dung từng ô & tách xuống dòng (\n) chính xác bằng mạng TableCellLineBreakNet
                    def _assemble_cell_multiline(items_cell: list[dict], r_idx_c: int, c_idx_c: int) -> str:
                        if not items_cell:
                            return ""
                        if len(items_cell) == 1:
                            return items_cell[0]["text"]
                        hs_c = [max(10.0, it["y1"] - it["y0"]) for it in items_cell]
                        med_h_c = float(np.median(hs_c)) if hs_c else max(16.0, float(median_body_h))
                        # 1. Gom các mảnh cùng hàng ngang trong ô thành từng dòng hiển thị (visual lines)
                        sorted_items = sorted(items_cell, key=lambda it: (0.5 * (it["y0"] + it["y1"]), it["x0"]))
                        v_lines_c: list[list[dict]] = []
                        for it in sorted_items:
                            ym_it = 0.5 * (it["y0"] + it["y1"])
                            placed_c = False
                            for vl in v_lines_c:
                                ym_vl = float(np.mean([0.5 * (x["y0"] + x["y1"]) for x in vl]))
                                if abs(ym_it - ym_vl) < med_h_c * 0.48:
                                    vl.append(it)
                                    placed_c = True
                                    break
                            if not placed_c:
                                v_lines_c.append([it])
                        vis_lines = []
                        for vl in v_lines_c:
                            vl.sort(key=lambda x: x["x0"])
                            vis_lines.append({
                                "x0": min(x["x0"] for x in vl),
                                "y0": min(x["y0"] for x in vl),
                                "x1": max(x["x1"] for x in vl),
                                "y1": max(x["y1"] for x in vl),
                                "text": " ".join(x["text"] for x in vl).strip(),
                            })
                        vis_lines.sort(key=lambda x: x["y0"])
                        if len(vis_lines) == 1:
                            return vis_lines[0]["text"]

                        q_rc = grid.cell_quad(r_idx_c, c_idx_c)
                        cell_x0_img = min(q_rc[0][0], q_rc[3][0]) / sx_n
                        cell_x1_img = max(q_rc[1][0], q_rc[2][0]) / sx_n
                        is_hdr_c = (r_idx_c == 0)

                        # 2. Wave 19: Dự đoán xuống dòng (\n) & BẢO TOÀN THỤT DÒNG TRONG TỪNG Ô BẢNG bằng UnifiedTableStructureNet:
                        #    Giữ nguyên xuống dòng (\n) + mức thụt dòng ("    " / "        ") cho các mục thụt lề trong ô,
                        #    đầu đoạn thụt dòng, danh sách gạch đầu dòng (-/–/—/+/•/1./a)), ô căn giữa xếp dọc.
                        cell_w_img = max(24.0, float(cell_x1_img - cell_x0_img))
                        cell_cx_img = 0.5 * (cell_x0_img + cell_x1_img)
                        # Tính khoảng cách từ mép trái THỰC (có bù độ cong/nghiêng v_lines) của ô đến đầu mỗi dòng
                        # -> triệt tiêu hoàn toàn độ trôi tọa độ X trên trang sách cong mà vẫn giữ chuẩn 100% thụt dòng thật!
                        a_vl_c, b_vl_c = grid.v_lines[c_idx_c]

                        def _rel_x0_in_cell(line_obj: dict) -> float:
                            ym_n = 0.5 * (float(line_obj["y0"]) + float(line_obj["y1"])) * sy_n
                            border_x_img = (a_vl_c * ym_n + b_vl_c) / sx_n
                            return float(line_obj["x0"]) - border_x_img

                        rel_x0s = sorted(_rel_x0_in_cell(vl) for vl in vis_lines)
                        base_rel_x0 = rel_x0s[1] if (len(rel_x0s) >= 4 and (rel_x0s[1] - rel_x0s[0]) >= 10.0) else rel_x0s[0]
                        indent_unit_c = max(22.0, med_h_c * 1.05, cell_w_img * 0.09)

                        def _cell_indent_prefix(line_obj: dict) -> str:
                            if is_hdr_c:
                                return ""
                            lx0_v = float(line_obj["x0"])
                            lx1_v = float(line_obj["x1"])
                            lcx_v = 0.5 * (lx0_v + lx1_v)
                            lw_frac_v = (lx1_v - lx0_v) / cell_w_img
                            # Không gắn thụt lề trái giả cho dòng thực sự căn giữa ô
                            if abs(lcx_v - cell_cx_img) <= 0.14 * cell_w_img and lw_frac_v < 0.78:
                                return ""
                            dx_ind = _rel_x0_in_cell(line_obj) - base_rel_x0
                            if dx_ind >= indent_unit_c * 2.1:
                                return "        "
                            if dx_ind >= indent_unit_c:
                                return "    "
                            return ""

                        first_prefix_c = _cell_indent_prefix(vis_lines[0])
                        parts_out = [first_prefix_c + vis_lines[0]["text"]]
                        for li_k in range(len(vis_lines) - 1):
                            cur_l = vis_lines[li_k]
                            nxt_l = vis_lines[li_k + 1]
                            ct_s = cur_l["text"].strip()
                            nt_s = nxt_l["text"].strip()
                            right_slack = (cell_x1_img - float(cur_l["x1"])) / cell_w_img
                            v_gap_c = float(nxt_l["y0"] - cur_l["y1"])
                            cur_cx_l = 0.5 * (float(cur_l["x0"]) + float(cur_l["x1"]))
                            nxt_cx_l = 0.5 * (float(nxt_l["x0"]) + float(nxt_l["x1"]))
                            cur_w_frac = (float(cur_l["x1"]) - float(cur_l["x0"])) / cell_w_img
                            nxt_w_frac = (float(nxt_l["x1"]) - float(nxt_l["x0"])) / cell_w_img
                            nxt_indent_px = _rel_x0_in_cell(nxt_l) - base_rel_x0
                            nxt_indented_rel = (_rel_x0_in_cell(nxt_l) - _rel_x0_in_cell(cur_l)) >= indent_unit_c
                            both_centered_cell = (
                                abs(cur_cx_l - cell_cx_img) <= 0.16 * cell_w_img
                                and abs(nxt_cx_l - cell_cx_img) <= 0.16 * cell_w_img
                                and (cur_w_frac < 0.82 or nxt_w_frac < 0.82)
                            )
                            is_bullet_or_indented_cell = (
                                (not is_hdr_c)
                                and (
                                    bool(re.match(r"^\s*(?:[-–—+*•]|\d+[.)]|[a-zA-Z]\))", nt_s))
                                    or (nxt_indented_rel and not both_centered_cell)
                                    or (nxt_indent_px >= indent_unit_c and right_slack >= 0.14 and not both_centered_cell)
                                )
                            )
                            is_stacked_item = (
                                (not is_hdr_c)
                                and right_slack >= 0.22
                                and (
                                    bool(nt_s and nt_s[0].isupper())
                                    or bool(re.match(r"^\s*(?:[-–—+*•]|\d+[.)])", nt_s))
                                    or ct_s.endswith((":", ".", ";", "!", "?"))
                                )
                            )
                            is_deliberate_break = (
                                (not is_hdr_c)
                                and (
                                    is_bullet_or_indented_cell
                                    or is_stacked_item
                                    or both_centered_cell
                                    or ct_s.endswith(":")
                                    or v_gap_c >= med_h_c * 0.42
                                )
                            )
                            use_nl = is_deliberate_break
                            if not use_nl and getattr(self, "cell_linebreak_model", None) is not None and torch is not None:
                                try:
                                    from training.train_table_cell_linebreak_ai import extract_cell_line_pair_features
                                    fv = extract_cell_line_pair_features(
                                        cur_l, nxt_l, cell_x0_img, cell_x1_img, med_h_c, is_header_row=is_hdr_c
                                    )
                                    with torch.inference_mode():
                                        lb_logits = self.cell_linebreak_model(
                                            torch.from_numpy(fv).unsqueeze(0).to(self.typo_device)
                                        )
                                        p_nl = float(torch.softmax(lb_logits, dim=1)[0, 1].cpu().item())
                                    use_nl = p_nl >= 0.44
                                except Exception:
                                    use_nl = False
                            if use_nl:
                                parts_out.append("\n" + _cell_indent_prefix(nxt_l) + nt_s)
                            else:
                                parts_out.append(" " + nt_s)
                        return "".join(parts_out).rstrip()

                    rows_g = [
                        [_assemble_cell_multiline(cell_buf[r_i][c_i], r_i, c_i) for c_i in range(grid.n_cols)]
                        for r_i in range(grid.n_rows)
                    ]

                    header_non_empty = sum(1 for val in rows_g[0] if val)
                    non_empty_cells = sum(1 for row in rows_g for val in row if val)
                    # Hỗ trợ cả bảng đầy dữ liệu, bảng biểu mẫu hành chính có hàng trống LẪN bảng cụt đáy 1 hàng >= 3 cột (như 05787919)!
                    if (
                        non_empty_cells < 3
                        and not (grid.n_rows >= 3 and grid.n_cols >= 3 and header_non_empty >= 2)
                        and not (grid.n_rows == 1 and grid.n_cols >= 3 and header_non_empty >= 2)
                    ):
                        continue
                    for idx_b in matched_g:
                        consumed_box_indices.add(idx_b)

                    # Tính tỉ lệ bề rộng thực tế của từng cột từ các đường kẻ dọc TableLineNet
                    ym_tbl_n = 0.5 * (gy0 + gy1)
                    v_xs_mid = [a_l * ym_tbl_n + b_l for a_l, b_l in grid.v_lines]
                    raw_col_ws = [max(4.0, v_xs_mid[c_k + 1] - v_xs_mid[c_k]) for c_k in range(grid.n_cols)]
                    tot_col_w = float(sum(raw_col_ws))
                    col_widths_norm = [round(w_c / tot_col_w, 4) for w_c in raw_col_ws]

                    # CHỈ cắt bỏ cột rìa/nội bộ siêu hẹp (< 3.8% bề rộng bảng và rỗng 100%, do vạch kẻ đôi hoặc rãnh gáy sách sát mép sinh ra)
                    # TUYỆT ĐỐI giữ nguyên các cột đánh dấu trống thực sự rộng 6..15% (như bảng lịch 8 cột Chúa nhật..Thứ bảy trên N2!)
                    while len(rows_g[0]) >= 3 and col_widths_norm[0] < 0.042 and all(not r[0].strip() for r in rows_g):
                        rows_g = [r[1:] for r in rows_g]
                        raw_col_ws = raw_col_ws[1:]
                        tot_col_w = float(sum(raw_col_ws))
                        col_widths_norm = [round(w_c / tot_col_w, 4) for w_c in raw_col_ws]
                    while len(rows_g[0]) >= 3 and col_widths_norm[-1] < 0.042 and all(not r[-1].strip() for r in rows_g):
                        rows_g = [r[:-1] for r in rows_g]
                        raw_col_ws = raw_col_ws[:-1]
                        tot_col_w = float(sum(raw_col_ws))
                        col_widths_norm = [round(w_c / tot_col_w, 4) for w_c in raw_col_ws]

                    if len(rows_g[0]) >= 3:
                        keep_cols = [
                            ci for ci in range(len(rows_g[0]))
                            if not (col_widths_norm[ci] < 0.038 and all(not r[ci].strip() for r in rows_g))
                        ]
                        if 2 <= len(keep_cols) < len(rows_g[0]):
                            rows_g = [[r[ci] for ci in keep_cols] for r in rows_g]
                            raw_col_ws = [raw_col_ws[ci] for ci in keep_cols]
                            tot_col_w = float(sum(raw_col_ws))
                            col_widths_norm = [round(w_c / tot_col_w, 4) for w_c in raw_col_ws]

                    # Loại bỏ hàng đầu rỗng 100% (tránh headers=["","",""] khi hàng kế tiếp mới có tiêu đề/dữ liệu thực)
                    while len(rows_g) >= 2 and all(not c.strip() for c in rows_g[0]):
                        rows_g = rows_g[1:]
                    # Gom gọn các hàng rỗng thừa nằm kẹp giữa các hàng dữ liệu dày đặc (chỉ giữ hàng rỗng có chủ đích ở biểu mẫu trống)
                    if len(rows_g) >= 3:
                        non_empty_rows_cnt = sum(1 for r in rows_g if any(c.strip() for c in r))
                        if non_empty_rows_cnt >= 2:
                            cleaned_rows_g = [rows_g[0]]
                            for r_chk in rows_g[1:]:
                                if any(c.strip() for c in r_chk):
                                    cleaned_rows_g.append(r_chk)
                            if len(cleaned_rows_g) >= 2:
                                rows_g = cleaned_rows_g

                    # Tách hàng logic cho bảng kiểu lịch/sổ theo dõi không kẻ ngang nội bộ (vd: hàng thân cao chứa danh sách Chúa nhật / Thứ hai..Thứ bảy ở cột 0, các cột sau trống!)
                    if len(rows_g) == 2 and len(rows_g[0]) >= 2:
                        c0_lines = [ln.strip() for ln in rows_g[1][0].split("\n") if ln.strip()]
                        other_empty = all(not c.strip() for c in rows_g[1][1:])
                        if len(c0_lines) >= 3 and other_empty and all(len(ln) <= 32 for ln in c0_lines):
                            expanded_rows = [rows_g[0]]
                            for ln_c0 in c0_lines:
                                expanded_rows.append([ln_c0] + [""] * (len(rows_g[0]) - 1))
                            rows_g = expanded_rows

                    flat_summary_lines = [
                        " | ".join(cell.replace("\n", " / ") for cell in r)
                        for r in rows_g
                    ]
                    detected_tables.append({
                        "type": "table",
                        "bbox": [tx0, ty0, tx1, ty1],
                        "text": "\n".join(flat_summary_lines),
                        "confidence": 0.98,
                        "style": {"fontFamily": page_font_family, "fontSizePt": 12.0, "textAlign": "left", "bold": False, "isIndented": False},
                        "tableData": {"headers": rows_g[0], "rows": rows_g[1:], "colWidths": col_widths_norm},
                        "is_indented": False,
                        "standalone_line": True,
                    })
                    LOG.info("  ✓ TableLineNet (Width-Bucket Dual-OCR + CellLineBreakNet): bảng %dx%d ô tại y=%d..%d.", grid.n_rows, grid.n_cols, ty0, ty1)
            except Exception as net_tbl_exc:
                LOG.warning("TableLineNet bỏ qua: %s", net_tbl_exc)

        def _detect_tables_opencv_fallback():
            _, bw_table = cv2.threshold(gray_full, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(75, width // 9), 1))
            v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(42, height // 22)))
            h_lines_img = cv2.morphologyEx(bw_table, cv2.MORPH_OPEN, h_kernel)
            v_lines_img = cv2.morphologyEx(bw_table, cv2.MORPH_OPEN, v_kernel)
            grid_img = cv2.bitwise_or(h_lines_img, v_lines_img)
            grid_dilated = cv2.dilate(grid_img, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)), iterations=2)
            tbl_cnts, _ = cv2.findContours(grid_dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            def _cluster_1d(coords: list[int], min_gap: int = 18) -> list[int]:
                if not coords:
                    return []
                coords = sorted(coords)
                clusters = [[coords[0]]]
                for c_val in coords[1:]:
                    if c_val - clusters[-1][-1] <= min_gap:
                        clusters[-1].append(c_val)
                    else:
                        clusters.append([c_val])
                return [int(np.mean(cl)) for cl in clusters]

            for cnt in tbl_cnts:
                tx, ty, tw, th = cv2.boundingRect(cnt)
                if tw < width * 0.38 or th < max(65, height * 0.05):
                    continue
                sub_h = h_lines_img[ty:ty + th, tx:tx + tw]
                sub_v = v_lines_img[ty:ty + th, tx:tx + tw]
                h_ys = np.where(sub_h.sum(axis=1) > tw * 0.25 * 255)[0].tolist()
                v_xs = np.where(sub_v.sum(axis=0) > th * 0.22 * 255)[0].tolist()
                row_lines = _cluster_1d([ty + y_rel for y_rel in h_ys], min_gap=max(16, int(median_body_h * 0.55)))
                col_lines = _cluster_1d([tx + x_rel for x_rel in v_xs], min_gap=max(32, width // 25))
                if len(row_lines) < 2 or len(col_lines) < 2:
                    continue
                if row_lines[0] > ty + 20:
                    row_lines.insert(0, ty)
                if row_lines[-1] < ty + th - 20:
                    row_lines.append(ty + th)
                if col_lines[0] > tx + 25:
                    col_lines.insert(0, tx)
                if col_lines[-1] < tx + tw - 25:
                    col_lines.append(tx + tw)

                n_rows = len(row_lines) - 1
                n_cols = len(col_lines) - 1
                if n_rows < 2 or n_cols < 2 or n_cols > 12:
                    continue

                cells_grid = [[[] for _ in range(n_cols)] for _ in range(n_rows)]
                matched_in_tbl = []
                for idx_b, b_item in enumerate(raw_boxes):
                    if idx_b in consumed_box_indices:
                        continue
                    bx1, by1, bx2, by2 = b_item["bbox"]
                    cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
                    if tx - 12 <= cx <= tx + tw + 12 and ty - 8 <= cy <= ty + th + 8:
                        r_idx = max(0, min(n_rows - 1, int(np.searchsorted(row_lines[1:], cy))))
                        c_idx = max(0, min(n_cols - 1, int(np.searchsorted(col_lines[1:], cx))))
                        clean_cell_txt = normalize_vietnamese_text(b_item["text"]).strip()
                        if clean_cell_txt:
                            cells_grid[r_idx][c_idx].append((by1, by2, bx1, bx2, clean_cell_txt))
                        matched_in_tbl.append(idx_b)

                if len(matched_in_tbl) < 3:
                    continue

                rendered_rows = []
                for r_i in range(n_rows):
                    row_vals = []
                    for c_i in range(n_cols):
                        items_rc = sorted(cells_grid[r_i][c_i], key=lambda it: (0.5 * (it[0] + it[1]), it[2]))
                        if not items_rc:
                            row_vals.append("")
                            continue
                        vlines_fb: list[list[tuple]] = []
                        for it_rc in items_rc:
                            ym_rc = 0.5 * (it_rc[0] + it_rc[1])
                            if vlines_fb and abs(ym_rc - float(np.mean([0.5 * (x[0] + x[1]) for x in vlines_fb[-1]]))) < max(12.0, median_body_h * 0.48):
                                vlines_fb[-1].append(it_rc)
                            else:
                                vlines_fb.append([it_rc])
                        line_strs = [" ".join(x[4] for x in sorted(vl, key=lambda z: z[2])).strip() for vl in vlines_fb]
                        row_vals.append(("\n" if r_i > 0 else " ").join(s for s in line_strs if s))
                    if any(row_vals):
                        rendered_rows.append(row_vals)

                if len(rendered_rows) >= 2:
                    for idx_b in matched_in_tbl:
                        consumed_box_indices.add(idx_b)
                    headers = rendered_rows[0]
                    data_rows = rendered_rows[1:]
                    flat_lines = [" | ".join(headers)] + [" | ".join(r) for r in data_rows]
                    detected_tables.append({
                        "type": "table",
                        "bbox": [tx, ty, tx + tw, ty + th],
                        "text": "\n".join(flat_lines),
                        "confidence": 0.96,
                        "style": {
                            "fontFamily": page_font_family,
                            "fontSizePt": 12.0,
                            "textAlign": "left",
                            "bold": False,
                            "isIndented": False,
                        },
                        "tableData": {
                            "headers": headers,
                            "rows": data_rows,
                        },
                        "is_indented": False,
                        "standalone_line": True,
                    })
                    LOG.info("  ✓ Tự động phát hiện & tái tạo Bảng biểu (%dx%d ô) tại y=%d..%d.", len(rendered_rows), n_cols, ty, ty + th)

        def _detect_borderless_aligned_tables():
            """Nhận diện bảng không đường viền (Borderless Multi-Column Table): >= 3 hàng liên tiếp có >= 2-3 cột căn thẳng hàng dọc."""
            avail = [
                (i_b, b_it) for i_b, b_it in enumerate(raw_boxes)
                if i_b not in consumed_box_indices and (b_it.get("text") or "").strip()
            ]
            if len(avail) < 6:
                return
            row_grps: list[list[tuple[int, dict]]] = []
            for i_b, b_it in avail:
                ym_b = float(b_it.get("y_norm", 0.5 * (b_it["bbox"][1] + b_it["bbox"][3])))
                if row_grps:
                    ym_last = float(np.mean([float(x[1].get("y_norm", 0.5 * (x[1]["bbox"][1] + x[1]["bbox"][3]))) for x in row_grps[-1]]))
                    if abs(ym_b - ym_last) <= median_body_h * 0.48:
                        row_grps[-1].append((i_b, b_it))
                        continue
                row_grps.append([(i_b, b_it)])
            for rg in row_grps:
                rg.sort(key=lambda x: x[1]["bbox"][0])

            run_start = 0
            while run_start < len(row_grps):
                if len(row_grps[run_start]) < 2:
                    run_start += 1
                    continue
                k_cols = len(row_grps[run_start])
                first_y = row_grps[run_start][0][1]["bbox"][1]
                # Tránh gom nhầm Quốc hiệu 2 cột đầu trang (y < 24% trang, chỉ 2 cột) thành bảng dữ liệu
                if k_cols == 2 and first_y < height * 0.24:
                    run_start += 1
                    continue
                col_anchors = [float(x[1]["bbox"][0]) for x in row_grps[run_start]]
                run_end = run_start + 1
                while run_end < len(row_grps):
                    cand_rg = row_grps[run_end]
                    prev_y2 = max(x[1]["bbox"][3] for x in row_grps[run_end - 1])
                    cur_y1 = min(x[1]["bbox"][1] for x in cand_rg)
                    if len(cand_rg) != k_cols or (cur_y1 - prev_y2) > median_body_h * 2.2:
                        break
                    if all(abs(float(cand_rg[c_i][1]["bbox"][0]) - col_anchors[c_i]) <= max(36.0, width * 0.045) for c_i in range(k_cols)):
                        run_end += 1
                    else:
                        break
                if (run_end - run_start) >= 3:
                    tbl_rgs = row_grps[run_start:run_end]
                    tx0_b = min(x[1]["bbox"][0] for rg in tbl_rgs for x in rg)
                    ty0_b = min(x[1]["bbox"][1] for rg in tbl_rgs for x in rg)
                    tx1_b = max(x[1]["bbox"][2] for rg in tbl_rgs for x in rg)
                    ty1_b = max(x[1]["bbox"][3] for rg in tbl_rgs for x in rg)
                    if (tx1_b - tx0_b) >= width * 0.36:
                        rendered = [[normalize_vietnamese_text(x[1]["text"]).strip() for x in rg] for rg in tbl_rgs]
                        for rg in tbl_rgs:
                            for idx_used, _ in rg:
                                consumed_box_indices.add(idx_used)
                        col_starts = [float(np.median([rg[c_i][1]["bbox"][0] for rg in tbl_rgs])) for c_i in range(k_cols)]
                        col_ws = [max(20.0, (col_starts[c_i + 1] if c_i + 1 < k_cols else float(tx1_b)) - col_starts[c_i]) for c_i in range(k_cols)]
                        s_w = sum(col_ws)
                        detected_tables.append({
                            "type": "table",
                            "bbox": [int(tx0_b), int(ty0_b), int(tx1_b), int(ty1_b)],
                            "text": "\n".join(" | ".join(r) for r in rendered),
                            "confidence": 0.94,
                            "style": {"fontFamily": page_font_family, "fontSizePt": 12.0, "textAlign": "left", "bold": False, "isIndented": False},
                            "tableData": {"headers": rendered[0], "rows": rendered[1:], "colWidths": [round(w_v / s_w, 4) for w_v in col_ws]},
                            "is_indented": False,
                            "standalone_line": True,
                        })
                        LOG.info("  ✓ Phát hiện Bảng không viền (%dx%d ô) tại y=%d..%d.", len(rendered), k_cols, ty0_b, ty1_b)
                        run_start = run_end
                        continue
                run_start += 1

        def _detect_horizontal_rule_tables():
            """
            Nhận diện Bảng 3-gạch / Bảng kẻ ngang chuẩn học thuật-kế toán (Booktabs / Horizontal-Rule Table, KHÔNG có kẻ dọc — vd job21!):
              - Tìm các đường kẻ ngang liên tục rộng >= 42% trang (trên ảnh tẩy trắng hoặc ảnh đầu vào).
              - Ghép các đường kẻ ngang đồng trục thành khung bảng (2-3 đường: viền trên, ngăn tiêu đề, viền đáy).
              - Tách chính xác hàng chữ & các khe cột dọc trực tiếp từ hình chiếu mực ngang/dọc (bền vững ngay cả khi DBNet gộp 2 cột hoặc bỏ sót ô số/ký hiệu!).
              - Nhận diện trực tiếp từng ô bằng Dual-Head VietOCR + PaddleOCR + kiểm định hình học dấu `=` / `+` cho ô toán tử hẹp!
            """
            src_bt = restored_img if (restored_img is not None and restored_img.shape[:2] == (height, width)) else img
            g_bt = cv2.cvtColor(src_bt, cv2.COLOR_BGR2GRAY) if src_bt.ndim == 3 else src_bt
            bw_bt = (g_bt < 185).astype(np.uint8) * 255
            # Bắt đường kẻ ngang bền vững với cả trang nghiêng nhẹ ±3° (như bảng 3-gạch nghiêng 1.2° trên job21!):
            # Mở đoạn ngắn (55, 1) bắt từng khúc nét ngang không bị đứt bởi độ dốc, rồi nối lại bằng close (35, 7)!
            h_seg = cv2.morphologyEx(
                cv2.morphologyEx(bw_bt, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3))),
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_RECT, (max(48, width // 18), 1)),
            )
            h_lines_bt = cv2.morphologyEx(h_seg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (35, 7)))
            n_hl, hl_lab, hl_stats, _ = cv2.connectedComponentsWithStats(h_lines_bt, connectivity=8)
            rules_h: list[tuple[int, int, int, int, float]] = []  # (y_mid, x1, x2, h_thick, slope_dy_dx)
            for hi in range(1, n_hl):
                hx, hy, hw_r, hh_r, harea = hl_stats[hi]
                if hw_r >= int(width * 0.42) and hh_r <= max(24, int(height * 0.022)) and (hw_r / float(max(1, hh_r))) >= 16.0 and int(height * 0.06) <= hy <= int(height * 0.99):
                    if harea / float(max(1, hw_r * hh_r)) < 0.08:
                        continue
                    # Ước lượng độ dốc dy/dx thực tế của đường kẻ để tự nắn thẳng ROI bảng khi hơi nghiêng
                    sub_hl = (hl_lab[hy : hy + hh_r, hx : hx + hw_r] == hi)
                    ys_hl, xs_hl = np.where(sub_hl)
                    slope_r = 0.0
                    if len(xs_hl) >= 20:
                        xm_h = float(xs_hl.mean())
                        ym_h = float(ys_hl.mean())
                        denom_h = float(((xs_hl - xm_h) ** 2).sum())
                        if denom_h > 100.0:
                            slope_r = float(np.clip(((xs_hl - xm_h) * (ys_hl - ym_h)).sum() / denom_h, -0.065, 0.065))
                    # Loại trừ dải nền xám dày có chữ to nằm bên trong (chiều cao nét đặc > 18px ở cả 2 đầu)
                    if abs(slope_r) < 0.005 and hh_r > 14:
                        continue
                    rules_h.append((int(hy + hh_r // 2), int(hx), int(hx + hw_r), int(hh_r), slope_r))
            if len(rules_h) < 2:
                return
            rules_h.sort(key=lambda r: r[0])
            merged_rules: list[tuple[int, int, int, int, float]] = []
            for r_it in rules_h:
                if merged_rules and abs(r_it[0] - merged_rules[-1][0]) <= 16:
                    py, px1, px2, pht, psl = merged_rules[-1]
                    merged_rules[-1] = ((py + r_it[0]) // 2, min(px1, r_it[1]), max(px2, r_it[2]), max(pht, r_it[3]), 0.5 * (psl + r_it[4]))
                else:
                    merged_rules.append(r_it)
            if len(merged_rules) < 2:
                return

            # Gom nhóm đường kẻ ngang đồng trục X thành từng ứng viên bảng
            rule_groups: list[list[tuple[int, int, int, int, float]]] = []
            for r_it in merged_rules:
                placed_rg = False
                for grp in rule_groups:
                    last_r = grp[-1]
                    ov_x = min(last_r[2], r_it[2]) - max(last_r[1], r_it[1])
                    min_w = max(1, min(last_r[2] - last_r[1], r_it[2] - r_it[1]))
                    dy = r_it[0] - last_r[0]
                    if ov_x >= 0.55 * min_w and max(24, int(median_body_h * 0.95)) <= dy <= int(height * 0.45):
                        grp.append(r_it)
                        placed_rg = True
                        break
                if not placed_rg:
                    rule_groups.append([r_it])

            def _classify_tiny_math_symbol(crop_g: np.ndarray) -> str | None:
                """Nhận diện hình học siêu chuẩn cho ô toán tử đơn `=` / `+` / `-` nhỏ gọn."""
                ch_m, cw_m = crop_g.shape[:2]
                if ch_m < 6 or cw_m < 6 or ch_m > 42 or cw_m > 42:
                    return None
                ink_m = (crop_g < 155).astype(np.uint8)
                ys_m, xs_m = np.where(ink_m > 0)
                if len(ys_m) < 8:
                    return None
                y0m, y1m = int(ys_m.min()), int(ys_m.max()) + 1
                x0m, x1m = int(xs_m.min()), int(xs_m.max()) + 1
                bh_m, bw_m = y1m - y0m, x1m - x0m
                if bh_m < 4 or bw_m < 6 or bh_m > 28 or bw_m > 28:
                    return None
                sub_m = ink_m[y0m:y1m, x0m:x1m]
                # `=` gồm 2 thanh ngang song song tách nhau rõ theo trục Y
                n_cm, _, st_cm, _ = cv2.connectedComponentsWithStats(sub_m, connectivity=8)
                if n_cm - 1 == 2:
                    bars = sorted([(st_cm[k, 0], st_cm[k, 1], st_cm[k, 2], st_cm[k, 3]) for k in range(1, 3)], key=lambda t: t[1])
                    b0, b1 = bars[0], bars[1]
                    if b0[2] >= 6 and b1[2] >= 6 and b0[3] <= 6 and b1[3] <= 6 and abs(b0[0] - b1[0]) <= 5 and abs(b0[2] - b1[2]) <= 6 and (b1[1] - (b0[1] + b0[3])) >= 1:
                        return "="
                # `+` gồm 1 thành phần chữ thập đối xứng gần vuông (trung tâm dày cả ngang lẫn dọc, 4 góc trống)
                if n_cm - 1 == 1 and 0.65 <= (bw_m / float(max(1, bh_m))) <= 1.45 and 8 <= bw_m <= 24 and 8 <= bh_m <= 24:
                    mid_r = float(sub_m[bh_m // 2 - 1 : bh_m // 2 + 2, :].mean())
                    mid_c = float(sub_m[:, bw_m // 2 - 1 : bw_m // 2 + 2].mean())
                    q_h, q_w = max(2, bh_m // 3), max(2, bw_m // 3)
                    corners_mean = 0.25 * (
                        float(sub_m[:q_h, :q_w].mean())
                        + float(sub_m[:q_h, bw_m - q_w :].mean())
                        + float(sub_m[bh_m - q_h :, :q_w].mean())
                        + float(sub_m[bh_m - q_h :, bw_m - q_w :].mean())
                    )
                    if mid_r >= 0.55 and mid_c >= 0.55 and corners_mean <= 0.14:
                        return "+"
                return None

            _pad_rec_bt = getattr(getattr(self, "ocr_instance", None), "text_recognizer", None)

            for grp_orig in rule_groups:
                if len(grp_orig) < 2:
                    continue
                # Thử nhóm đầy đủ trước; nếu có 1 đường kẻ tiêu đề (vd viền dải "BÀI TẬP" ngay trên "Bài 2.1 ...") dính phía trên
                # làm gộp đoạn văn giới thiệu vào khung bảng, tự động thử các nhóm con liên tiếp `[s:]` để tách đúng khung bảng thật!
                cand_subgroups = [grp_orig[s:] for s in range(len(grp_orig) - 1)]
                for grp in cand_subgroups:
                    tx0 = max(0, min(r[1] for r in grp))
                    tx1 = min(width, max(r[2] for r in grp))
                    ty0 = max(0, grp[0][0])
                    ty1 = min(height, grp[-1][0])
                    if (tx1 - tx0) < int(width * 0.42) or (ty1 - ty0) < max(58, int(median_body_h * 2.2)):
                        continue
                    # Kiểm tra không trùng với bảng đã phát hiện trước đó
                    if any(
                        max(0, min(tx1, tb["bbox"][2]) - max(tx0, tb["bbox"][0])) > 0.4 * (tx1 - tx0)
                        and max(0, min(ty1, tb["bbox"][3]) - max(ty0, tb["bbox"][1])) > 0.4 * (ty1 - ty0)
                        for tb in detected_tables
                    ):
                        continue

                    # Mặt nạ mực in đậm thật + Tự xoay thẳng ROI bảng theo độ dốc trung vị của đường kẻ ngang (giải quyết dứt điểm bảng nghiêng 1-3°!)
                    pad_bt_y = 14
                    ry_roi0 = max(0, ty0 - pad_bt_y)
                    ry_roi1 = min(height, ty1 + pad_bt_y)
                    tbl_gray_raw = g_bt[ry_roi0:ry_roi1, tx0:tx1].copy()
                    med_slope = float(np.median([r[4] for r in grp]))
                    angle_deg_bt = float(np.degrees(np.arctan(med_slope)))
                    if abs(angle_deg_bt) >= 0.35:
                        th_raw, tw_raw = tbl_gray_raw.shape[:2]
                        M_rot = cv2.getRotationMatrix2D((tw_raw * 0.5, th_raw * 0.5), angle_deg_bt, 1.0)
                        tbl_gray_raw = cv2.warpAffine(tbl_gray_raw, M_rot, (tw_raw, th_raw), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
                    y_off0 = ty0 - ry_roi0
                    tbl_gray = tbl_gray_raw[y_off0 : y_off0 + (ty1 - ty0), :].copy()
                    th_b, tw_b = tbl_gray.shape[:2]
                    for ry_r, _rx1, _rx2, rht, _rsl in grp:
                        y_loc = ry_r - ty0
                        band_pad = 5 if abs(angle_deg_bt) >= 0.35 else max(4, rht // 2 + 3)
                        tbl_gray[max(0, y_loc - band_pad) : min(th_b, y_loc + band_pad + 1), :] = 255
                    rem_h_rule = cv2.morphologyEx((tbl_gray < 175).astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(120, tw_b // 4), 1)))
                    if int(rem_h_rule.sum()) > 0:
                        tbl_gray[cv2.dilate(rem_h_rule, np.ones((3, 3), np.uint8)) > 0] = 255
                    ink_strong = (tbl_gray < 145).astype(np.uint8)
                    n_s, lab_s, st_s, _ = cv2.connectedComponentsWithStats(ink_strong, connectivity=8)
                    ink_clean = np.zeros_like(ink_strong)
                    for si in range(1, n_s):
                        sx_i, sy_i, sw_i, sh_i, sa_i = st_s[si]
                        if sa_i >= 6 and sh_i <= int(median_body_h * 2.4) and sw_i <= int(tw_b * 0.45):
                            ink_clean[sy_i : sy_i + sh_i, sx_i : sx_i + sw_i][lab_s[sy_i : sy_i + sh_i, sx_i : sx_i + sw_i] == si] = 1

                    # 1. Tách các băng hàng chữ (row_bands) bên trong từng khoảng giữa 2 đường kẻ ngang
                    row_bands: list[tuple[int, int]] = []
                    for gi in range(len(grp) - 1):
                        pad_g0 = 5 if abs(angle_deg_bt) >= 0.35 else max(4, grp[gi][3] // 2 + 3)
                        pad_g1 = 5 if abs(angle_deg_bt) >= 0.35 else max(4, grp[gi + 1][3] // 2 + 3)
                        ya_i = max(0, grp[gi][0] - ty0 + pad_g0)
                        yb_i = min(th_b, grp[gi + 1][0] - ty0 - pad_g1)
                        if yb_i - ya_i < 10:
                            continue
                        r_proj = ink_clean[ya_i:yb_i, :].sum(axis=1)
                        in_r = False
                        rs_y = 0
                        sub_rb: list[list[int]] = []
                        for r_k, rv in enumerate(r_proj):
                            if rv >= 4:
                                if not in_r:
                                    in_r = True
                                    rs_y = r_k
                            else:
                                if in_r:
                                    sub_rb.append([ya_i + rs_y, ya_i + r_k])
                                    in_r = False
                        if in_r:
                            sub_rb.append([ya_i + rs_y, yb_i])
                        m_rb: list[list[int]] = []
                        for sb in sub_rb:
                            if m_rb and (sb[0] - m_rb[-1][1]) <= 6:
                                m_rb[-1][1] = sb[1]
                            else:
                                m_rb.append(sb)
                        for rb_a, rb_b in m_rb:
                            if (rb_b - rb_a) >= max(10, int(median_body_h * 0.42)):
                                row_bands.append((rb_a, rb_b))
                    if len(row_bands) < 2 or len(row_bands) > 25:
                        continue

                    # 2. Tách khe cột dọc toàn cục qua tất cả các hàng chữ (min_gutter >= max(18, 0.85 * median_body_h))
                    col_proj = np.zeros(tw_b, dtype=np.int32)
                    for rb_a, rb_b in row_bands:
                        col_proj += (ink_clean[rb_a:rb_b, :].sum(axis=0) >= 2).astype(np.int32)
                    min_gutter = max(18, int(round(median_body_h * 0.85)))
                    is_col_ink = (col_proj >= 1)
                    filled = is_col_ink.copy()
                    i_c = 0
                    while i_c < tw_b:
                        if not filled[i_c]:
                            j_c = i_c
                            while j_c < tw_b and not filled[j_c]:
                                j_c += 1
                            if i_c > 0 and j_c < tw_b and (j_c - i_c) < min_gutter:
                                filled[i_c:j_c] = True
                            i_c = j_c
                        else:
                            i_c += 1
                    col_bands: list[tuple[int, int]] = []
                    in_c = False
                    cs_x = 0
                    for x_k, cv_k in enumerate(filled):
                        if cv_k:
                            if not in_c:
                                in_c = True
                                cs_x = x_k
                        else:
                            if in_c:
                                if (x_k - cs_x) >= 6:
                                    col_bands.append((cs_x, x_k))
                                in_c = False
                    if in_c and (tw_b - cs_x) >= 6:
                        col_bands.append((cs_x, tw_b))
                    if len(col_bands) < 2 or len(col_bands) > 10:
                        continue

                    active_rows_multi = 0
                    for rb_a, rb_b in row_bands:
                        pop_cols = sum(1 for ca, cb in col_bands if int(ink_clean[rb_a:rb_b, ca:cb].sum()) >= 8)
                        if pop_cols >= 2:
                            active_rows_multi += 1
                    if active_rows_multi < 2:
                        continue

                    # 3. Nhận diện trực tiếp từng ô (r, c) bằng hình học toán tử + Batched Dual-Head VietOCR + PaddleOCR
                    n_r_bt, n_c_bt = len(row_bands), len(col_bands)
                    bt_grid = [["" for _ in range(n_c_bt)] for _ in range(n_r_bt)]
                    ocr_crops_bgr: list[np.ndarray] = []
                    ocr_pils: list[Image.Image] = []
                    ocr_coords: list[tuple[int, int]] = []

                    for r_i, (rb_a, rb_b) in enumerate(row_bands):
                        for c_i, (ca, cb) in enumerate(col_bands):
                            sub_i = ink_clean[rb_a:rb_b, ca:cb]
                            if int(sub_i.sum()) < 8:
                                continue
                            ys_c, xs_c = np.where(sub_i > 0)
                            cy0 = max(0, rb_a + int(ys_c.min()) - 4)
                            cy1 = min(th_b, rb_a + int(ys_c.max()) + 5)
                            cx0 = max(0, ca + int(xs_c.min()) - 5)
                            cx1 = min(tw_b, ca + int(xs_c.max()) + 6)
                            cell_g = tbl_gray[cy0:cy1, cx0:cx1].copy()
                            # Khử vết bút chì viết tay nhẹ dính sát lề ô (nếu ô có chữ in đậm < 85 và có mảnh rời nhạt ở rìa)
                            if cell_g.size > 0 and int((cell_g < 85).sum()) >= 15:
                                n_cc_c, lab_cc_c, st_cc_c, _ = cv2.connectedComponentsWithStats((cell_g < 175).astype(np.uint8), connectivity=8)
                                for ck in range(1, n_cc_c):
                                    cm = (lab_cc_c == ck)
                                    if float(cell_g[cm].min()) >= 115.0 and float(cell_g[cm].mean()) >= 138.0:
                                        cell_g[cm] = 255
                            sym_hit = _classify_tiny_math_symbol(cell_g)
                            if sym_hit is not None:
                                bt_grid[r_i][c_i] = sym_hit
                                continue
                            cell_bgr = cv2.cvtColor(cell_g, cv2.COLOR_GRAY2BGR)
                            cell_pad = cv2.copyMakeBorder(cell_bgr, 5, 5, 8, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                            sh_c, sw_c = cell_pad.shape[:2]
                            nw_c = min(420, max(36, int(round(sw_c * (32.0 / max(1, sh_c))))))
                            rs_c = cv2.resize(cell_pad, (nw_c, 32), interpolation=cv2.INTER_AREA)
                            ocr_crops_bgr.append(cell_pad)
                            ocr_pils.append(Image.fromarray(cv2.cvtColor(rs_c, cv2.COLOR_BGR2RGB)))
                            ocr_coords.append((r_i, c_i))

                    if ocr_pils and self.viet_recognizer is not None:
                        try:
                            with torch.inference_mode():
                                v_txts, v_prbs = self.viet_recognizer.predict_batch(ocr_pils, return_prob=True)
                            f_txts, f_prbs = None, None
                            if getattr(self, "viet_camera_recognizer", None) is not None:
                                try:
                                    with torch.inference_mode():
                                        f_txts, f_prbs = self.viet_camera_recognizer.predict_batch(ocr_pils, return_prob=True)
                                except Exception:
                                    f_txts, f_prbs = None, None
                            p_res_bt = None
                            if _pad_rec_bt is not None:
                                try:
                                    p_res_bt, _ = _pad_rec_bt(ocr_crops_bgr)
                                    _restore_torch_threads()
                                except Exception:
                                    _restore_torch_threads()
                                    p_res_bt = None
                            for idx_c, ((r_i, c_i), vt_c, vp_c) in enumerate(zip(ocr_coords, v_txts, v_prbs)):
                                raw_v = (vt_c or "").strip()
                                raw_f = (f_txts[idx_c] or "").strip() if (f_txts is not None and idx_c < len(f_txts)) else ""
                                chosen = normalize_vietnamese_text(sanitize_punctuation_and_symbols(raw_v, raw_f)).strip()
                                vp_f = float(vp_c) if not np.isnan(float(vp_c)) else 0.0
                                if raw_f:
                                    cand_f = normalize_vietnamese_text(sanitize_punctuation_and_symbols(raw_f, raw_v)).strip()
                                    fp_f = float(f_prbs[idx_c]) if (f_prbs is not None and not np.isnan(float(f_prbs[idx_c]))) else 0.0
                                    if cand_f and not is_gibberish_or_handwriting_text(cand_f):
                                        if (not chosen) or (punct_anomaly_score(raw_f) <= punct_anomaly_score(raw_v) and fp_f > vp_f + 0.05):
                                            chosen, vp_f = cand_f, fp_f
                                if p_res_bt is not None and idx_c < len(p_res_bt):
                                    pt_c, pp_c = p_res_bt[idx_c]
                                    pt_c = (pt_c or "").strip()
                                    try:
                                        pp_cf = float(pp_c) if not np.isnan(float(pp_c)) else 0.0
                                    except Exception:
                                        pp_cf = 0.0
                                    if pt_c and pp_cf >= 0.78:
                                        is_num_var = bool(re.match(r"^(?:[=+\-*/×÷%]+|\([a-zA-Z0-9]\)|[a-zA-Z][.)]|[\d.,]+%?)$", pt_c))
                                        if (is_num_var and pp_cf >= 0.80) or (not chosen and pp_cf >= 0.80):
                                            chosen = pt_c
                                        elif chosen:
                                            chosen = normalize_vietnamese_text(sanitize_punctuation_and_symbols(fuse_paddle_punctuation(chosen, pt_c, pp_cf, raw_f), raw_f)).strip()
                                bt_grid[r_i][c_i] = chosen
                        except Exception as bt_ocr_exc:
                            LOG.debug("Booktabs table cell OCR lỗi: %s", bt_ocr_exc)

                    bt_grid = [r for r in bt_grid if any(c.strip() for c in r)]
                    if len(bt_grid) < 2:
                        continue
                    for idx_b, b_item in enumerate(raw_boxes):
                        if idx_b in consumed_box_indices:
                            continue
                        bx1, by1, bx2, by2 = b_item["bbox"]
                        cx_b, cy_b = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
                        if (tx0 - 16) <= cx_b <= (tx1 + 16) and (ty0 - 8) <= cy_b <= (ty1 + 8):
                            consumed_box_indices.add(idx_b)
                    col_bounds_x = [0] + [int(0.5 * (col_bands[k][1] + col_bands[k + 1][0])) for k in range(n_c_bt - 1)] + [tw_b]
                    col_ws_bt = [max(12.0, float(col_bounds_x[k + 1] - col_bounds_x[k])) for k in range(n_c_bt)]
                    tot_w_bt = float(sum(col_ws_bt))
                    headers_bt = bt_grid[0]
                    rows_bt = bt_grid[1:]
                    detected_tables.append({
                        "type": "table",
                        "bbox": [int(tx0), int(ty0), int(tx1), int(ty1)],
                        "text": "\n".join(" | ".join(r) for r in bt_grid),
                        "confidence": 0.96,
                        "style": {"fontFamily": page_font_family, "fontSizePt": 12.0, "textAlign": "left", "bold": False, "isIndented": False},
                        "tableData": {"headers": headers_bt, "rows": rows_bt, "colWidths": [round(w_v / tot_w_bt, 4) for w_v in col_ws_bt]},
                        "is_indented": False,
                        "standalone_line": True,
                    })
                    LOG.info("  ✓ Phát hiện Bảng kẻ ngang (Booktabs %dx%d ô) tại y=%d..%d.", len(bt_grid), n_c_bt, ty0, ty1)
                    break

        if not detected_tables:
            try:
                _detect_tables_opencv_fallback()
            except Exception as tbl_exc:
                LOG.debug("Phát hiện bảng tự động bỏ qua: %s", tbl_exc)
        try:
            _detect_horizontal_rule_tables()
        except Exception as htbl_exc:
            LOG.debug("Phát hiện bảng kẻ ngang (Booktabs) bỏ qua: %s", htbl_exc)
        if not detected_tables:
            try:
                _detect_borderless_aligned_tables()
            except Exception as btbl_exc:
                LOG.debug("Phát hiện bảng không viền bỏ qua: %s", btbl_exc)

        # ── Phát hiện & tách Logo / Hình ảnh / Biểu đồ / Chữ ký TRỰC TIẾP từ ảnh ĐÃ TẨY TRẮNG (UnifiedVisualAssetNet v6) ──
        detected_logos = []
        _has_unified_vis = getattr(self, "visual_asset_model", None) is not None and torch is not None
        _has_legacy_logo = getattr(self, "logo_model", None) is not None and torch is not None
        if _has_unified_vis or _has_legacy_logo:
            try:
                from training.train_logo_detector_ai import (
                    encode_logo_crop_to_data_url,
                    is_radial_or_symmetric_emblem,
                    preprocess_logo_patch,
                )
                # Ưu tiên tuyệt đối ảnh ĐÃ TẨY TRẮNG (`restored_img`) để logo/ảnh/biểu đồ sạch nền & nguyên vẹn sắc độ!
                if restored_img is not None and restored_img.shape[:2] == (height, width):
                    logo_src = restored_img
                    logo_gray_full = cv2.cvtColor(restored_img, cv2.COLOR_BGR2GRAY) if restored_img.ndim == 3 else restored_img
                    logo_src_label = "restored_clean"
                else:
                    logo_src = img
                    logo_gray_full = gray_full
                    logo_src_label = "ocr_input"

                cand_logo_boxes = []  # (x1, y1, x2, y2, source_tag)

                # (1) Quét Black-Hat morphology đa tỉ lệ ở vùng đầu trang (y < 28%) bắt Logo + Thương hiệu
                top_h = int(height * 0.28)
                if top_h >= 60:
                    top_gray = logo_gray_full[:top_h, :]
                    bh_k = max(21, min(41, (min(width, height) // 55) | 1))
                    top_bh = cv2.morphologyEx(
                        top_gray,
                        cv2.MORPH_BLACKHAT,
                        cv2.getStructuringElement(cv2.MORPH_RECT, (bh_k, bh_k)),
                    )
                    _, top_bw = cv2.threshold(top_bh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                    min_logo_h = max(38, int(min(width, height) * 0.035))
                    max_logo_h = int(min(width, height) * 0.24)
                    min_logo_w = min_logo_h
                    max_logo_w = int(width * 0.34)
                    for kw_c, kh_c in ((25, 15), (9, 9)):
                        top_closed = cv2.morphologyEx(
                            top_bw,
                            cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (kw_c, kh_c)),
                        )
                        n_cc, _, cc_stats, _ = cv2.connectedComponentsWithStats(top_closed, connectivity=8)
                        for cc_i in range(1, n_cc):
                            lx, ly, lw, lh, l_area = cc_stats[cc_i]
                            if not (min_logo_w <= lw <= max_logo_w and min_logo_h <= lh <= max_logo_h):
                                continue
                            aspect_l = lw / float(max(1, lh))
                            if not (0.60 <= aspect_l <= 4.55):
                                continue
                            if l_area < lw * lh * 0.20:
                                continue
                            cand_logo_boxes.append((int(lx), int(ly), int(lx + lw), int(ly + lh), "header_logo"))

                # (3) Khi bật UnifiedVisualAssetNet: quét TOÀN TRANG tìm:
                #     (a) Ảnh chụp minh họa (trên cả ảnh gốc pre-U-Net để giữ sắc độ thật lẫn ảnh tẩy trắng),
                #     (b) Biểu đồ / Sơ đồ nét mảnh, Logo / Con dấu đỏ-xanh, và Chữ ký ở bất kỳ vị trí nào (kể cả nửa dưới trang)!
                if _has_unified_vis:
                    try:
                        from preprocessor import ImagePreprocessor as _VisPrep

                        fig_sources = [logo_src]
                        if table_ref_img is not None and table_ref_img.shape[:2] == (height, width):
                            fig_sources.append(table_ref_img)
                        for fsrc in fig_sources:
                            fsrc_bgr = fsrc if fsrc.ndim == 3 else cv2.cvtColor(fsrc, cv2.COLOR_GRAY2BGR)
                            fig_mask_f = _VisPrep.compute_figure_protection_mask(fsrc_bgr)
                            fig_bin = (fig_mask_f >= 0.36).astype(np.uint8) * 255
                            n_fc, _, f_stats, _ = cv2.connectedComponentsWithStats(fig_bin, connectivity=8)
                            for fi in range(1, n_fc):
                                fx, fy, fw, fh, _ = f_stats[fi]
                                if fw >= width * 0.10 and fh >= height * 0.06 and fw <= width * 0.965 and fh <= height * 0.72:
                                    cand_logo_boxes.append((int(fx), int(fy), int(fx + fw), int(fy + fh), "body_figure"))

                        # (3b) Đề xuất vùng đồ họa phi văn bản toàn trang (Biểu đồ nét mảnh, Chữ ký cuối trang, Logo/Con dấu màu)
                        #      bằng cách che toàn bộ dòng chữ đã đọc & bảng biểu, sau đó gom cụm nét vẽ/màu còn lại!
                        non_text_mask = np.zeros((height, width), dtype=np.uint8)
                        bh_full = cv2.morphologyEx(
                            logo_gray_full,
                            cv2.MORPH_BLACKHAT,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)),
                        )
                        _, ink_full = cv2.threshold(bh_full, 22, 255, cv2.THRESH_BINARY)
                        # Bắt thêm con dấu đỏ / chữ ký bút xanh nổi bật từ ảnh màu
                        color_src = table_ref_img if (table_ref_img is not None and table_ref_img.shape[:2] == (height, width) and table_ref_img.ndim == 3) else logo_src
                        if color_src.ndim == 3:
                            c_max = color_src.max(axis=2).astype(np.int16)
                            c_min = color_src.min(axis=2).astype(np.int16)
                            vivid_color = ((c_max - c_min) >= 34) & (c_min < 190)
                            ink_full = cv2.bitwise_or(ink_full, vivid_color.astype(np.uint8) * 255)
                        non_text_mask[:] = ink_full
                        # Xóa viền ngoài cùng 2% để tránh nhiễu mép giấy
                        by_m, bx_m = max(4, int(height * 0.02)), max(4, int(width * 0.02))
                        non_text_mask[:by_m, :] = 0
                        non_text_mask[height - by_m:, :] = 0
                        non_text_mask[:, :bx_m] = 0
                        non_text_mask[:, width - bx_m:] = 0
                        # Che toàn bộ vùng bảng biểu và dòng văn bản rõ nét đã nhận dạng
                        for tb in detected_tables:
                            tx1, ty1, tx2, ty2 = [int(v) for v in tb["bbox"]]
                            non_text_mask[max(0, ty1 - 6):min(height, ty2 + 6), max(0, tx1 - 6):min(width, tx2 + 6)] = 0
                        for rb in raw_boxes:
                            rtxt = (rb.get("text") or "").strip()
                            rx1, ry1, rx2, ry2 = [int(v) for v in rb["bbox"]]
                            rw_b, rh_b = max(1, rx2 - rx1), max(1, ry2 - ry1)
                            # Che TẤT CẢ các dòng chữ nằm ngang (kể cả dòng thơ ngắn, tiêu đề cách điệu, chữ thư pháp hay chuỗi ký tự đặc biệt!)
                            # để dòng chữ đặc biệt KHÔNG BAO GIỜ bị đưa vào graphic_cand rồi nhận nhầm là [Hình ảnh minh họa]!
                            if len(rtxt) >= 1 and rw_b >= rh_b * 1.25 and rh_b <= max(68, int(median_body_h * 2.8)):
                                non_text_mask[max(0, ry1 - 4):min(height, ry2 + 4), max(0, rx1 - 5):min(width, rx2 + 5)] = 0
                        # Gom cụm nét vẽ đồ họa / hình minh họa / chữ ký / biểu đồ bằng phép đóng hình thái
                        k_close_x = max(17, min(39, int(width * 0.026)) | 1)
                        k_close_y = max(17, min(39, int(height * 0.024)) | 1)
                        nt_closed = cv2.morphologyEx(
                            non_text_mask,
                            cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (k_close_x, k_close_y)),
                        )
                        n_nt, _, nt_stats, _ = cv2.connectedComponentsWithStats(nt_closed, connectivity=8)
                        for ni in range(1, n_nt):
                            nx, ny, nw_c, nh_c, n_area = nt_stats[ni]
                            if nw_c < max(48, int(width * 0.055)) or nh_c < max(36, int(height * 0.032)):
                                continue
                            if nw_c > width * 0.965 or nh_c > height * 0.72:
                                continue
                            # Loại bỏ hoàn toàn viền bóng rìa ngoài / bóng góc trang / bóng ngón tay sát mép trái-phải;
                            # vẫn GIỮ ảnh thật nằm gần đáy trang nếu cao rõ ràng (>= 15% trang, như ảnh sông P3)!
                            if nx <= int(width * 0.035) or (nx + nw_c) >= int(width * 0.965):
                                continue
                            if (ny + nh_c) >= int(height * 0.975) or ((ny + nh_c) >= int(height * 0.91) and nh_c < int(height * 0.15)):
                                continue
                            if (nx + nw_c) <= int(width * 0.22):
                                continue
                            is_large_top_graphic = (nw_c >= int(width * 0.14) and nh_c >= int(height * 0.08))
                            if ny <= int(height * 0.028) and not is_large_top_graphic:
                                continue
                            aspect_n = nw_c / float(max(1, nh_c))
                            if aspect_n < 0.25 or aspect_n > 6.5:
                                continue
                            raw_ink_px = int((non_text_mask[ny:ny + nh_c, nx:nx + nw_c] > 0).sum())
                            ink_density = raw_ink_px / float(max(1, nw_c * nh_c))
                            if ink_density < 0.025 or ink_density > 0.92:
                                continue
                            tag_nt = "signature_cand" if (ny >= height * 0.42 and aspect_n >= 1.25 and nw_c <= width * 0.50 and nh_c <= height * 0.18) else "graphic_cand"
                            if (nx >= int(width * 0.78)) and tag_nt != "signature_cand":
                                continue
                            cand_logo_boxes.append((int(nx), int(ny), int(nx + nw_c), int(ny + nh_c), tag_nt))
                    except Exception:
                        pass

                # Wave 17: LOẠI BỎ TRƯỚC mọi ứng viên ảnh thực chất là khối chữ / khổ thơ (vd đoạn thơ 4 dòng bị fig_mask(rest)
                # bắt nhầm thành body_figure) TRƯỚC KHI chạy `fig_group` gộp cầu bầu trời để TUYỆT ĐỐI KHÔNG BAO GIỜ dính chữ vào ảnh!
                def _cand_text_stats(cx1: int, cy1: int, cx2: int, cy2: int) -> tuple[float, int, float]:
                    cw_s, ch_s = max(1, cx2 - cx1), max(1, cy2 - cy1)
                    in_t = []
                    y_cov = np.zeros(ch_s, dtype=np.uint8)
                    for rb in raw_boxes:
                        if len((rb.get("text") or "").strip()) < 2:
                            continue
                        rbx1, rby1, rbx2, rby2 = [int(v) for v in rb["bbox"]]
                        ox = max(0, min(cx2, rbx2) - max(cx1, rbx1))
                        oy = max(0, min(cy2, rby2) - max(cy1, rby1))
                        rb_a = max(1, (rbx2 - rbx1) * (rby2 - rby1))
                        if ox * oy > 0.30 * rb_a or (ox >= 0.45 * max(1, min(cw_s, rbx2 - rbx1)) and oy >= 0.55 * max(1, rby2 - rby1)):
                            in_t.append((ox * oy, rby1, rby2))
                            y_cov[max(0, rby1 - cy1):min(ch_s, rby2 - cy1)] = 1
                    area_cov = sum(it[0] for it in in_t) / float(cw_s * ch_s)
                    v_span_cov = float(y_cov.mean())
                    return area_cov, len(in_t), v_span_cov

                if cand_logo_boxes:
                    _filtered_cands = []
                    for _cb in cand_logo_boxes:
                        _cx1, _cy1, _cx2, _cy2, _ctag = _cb
                        if _ctag == "body_figure":
                            _acov, _ncnt, _vcov = _cand_text_stats(_cx1, _cy1, _cx2, _cy2)
                            if _acov >= 0.24 or (_ncnt >= 2 and _vcov >= 0.38):
                                continue
                        _filtered_cands.append(_cb)
                    cand_logo_boxes = _filtered_cands

                # Gộp các đề xuất ảnh minh họa (body_figure) CHỈ KHI thực sự thuộc cùng 1 bức ảnh (chồng lấp hoặc khe siêu hẹp <= 4.5%),
                # TUYỆT ĐỐI KHÔNG gộp 2 hình ảnh riêng biệt (ngăn cách bởi bất kỳ dòng chữ/chú thích nào HOẶC bởi khe giấy trắng sạch >= 18px)!
                def _has_white_sep_between(x0_w: int, y0_w: int, x1_w: int, y1_w: int, axis: str, min_run: int) -> bool:
                    xa, xb = max(0, x0_w), min(width, x1_w)
                    ya, yb = max(0, y0_w), min(height, y1_w)
                    if (xb - xa) < 12 or (yb - ya) < 12:
                        return False
                    sub_w = (logo_gray_full[ya:yb, xa:xb] < 215)
                    prof = sub_w.mean(axis=1) if axis == "v" else sub_w.mean(axis=0)
                    run = 0
                    for v_p in prof:
                        if v_p < 0.025:
                            run += 1
                            if run >= min_run:
                                return True
                        else:
                            run = 0
                    return False

                if len(cand_logo_boxes) > 1:
                    fig_group = [b for b in cand_logo_boxes if b[4] == "body_figure"]
                    other_group = [b for b in cand_logo_boxes if b[4] != "body_figure"]
                    merged_f = True
                    while merged_f and len(fig_group) > 1:
                        merged_f = False
                        for i_f in range(len(fig_group)):
                            ax1, ay1, ax2, ay2, atag = fig_group[i_f]
                            for j_f in range(i_f + 1, len(fig_group)):
                                bx1, by1, bx2, by2, btag = fig_group[j_f]
                                aw_f, ah_f = max(1, ax2 - ax1), max(1, ay2 - ay1)
                                bw_f, bh_f = max(1, bx2 - bx1), max(1, by2 - by1)
                                ov_x = min(ax2, bx2) - max(ax1, bx1)
                                ov_y = min(ay2, by2) - max(ay1, by1)
                                can_union = (
                                    (ov_x > 0 and ov_y > 0)
                                    or (ov_x >= 0.62 * min(aw_f, bw_f) and -int(height * 0.045) <= ov_y <= 12)
                                    or (ov_y >= 0.58 * min(ah_f, bh_f) and -int(width * 0.045) <= ov_x <= 12)
                                )
                                if can_union:
                                    if not (ov_x > 0 and ov_y > 0):
                                        _ac1, _nc1, _ = _cand_text_stats(ax1, ay1, ax2, ay2)
                                        _ac2, _nc2, _ = _cand_text_stats(bx1, by1, bx2, by2)
                                        if _ac1 >= 0.12 or _ac2 >= 0.12 or _nc1 >= 2 or _nc2 >= 2:
                                            continue
                                    ux1, uy1, ux2, uy2 = min(ax1, bx1), min(ay1, by1), max(ax2, bx2), max(ay2, by2)
                                    gap_y0, gap_y1 = min(ay2, by2), max(ay1, by1)
                                    gap_x0, gap_x1 = min(ax2, bx2), max(ax1, bx1)
                                    # Chặn gộp nếu có BẤT KỲ dòng chữ/chú thích nào nằm trong khe giữa 2 hình (kể cả tiêu đề ngắn "Hình 1", "Phòng ắc quy"!)
                                    text_in_gap_v = gap_y1 > gap_y0 and any(
                                        len((rb.get("text") or "").strip()) >= 2
                                        and gap_y0 - 6 <= 0.5 * (rb["bbox"][1] + rb["bbox"][3]) <= gap_y1 + 6
                                        and max(0, min(ux2, rb["bbox"][2]) - max(ux1, rb["bbox"][0])) >= 16
                                        for rb in raw_boxes
                                    )
                                    text_in_gap_h = gap_x1 > gap_x0 and any(
                                        len((rb.get("text") or "").strip()) >= 2
                                        and gap_x0 - 6 <= 0.5 * (rb["bbox"][0] + rb["bbox"][2]) <= gap_x1 + 6
                                        and max(0, min(uy2, rb["bbox"][3]) - max(uy1, rb["bbox"][1])) >= 12
                                        for rb in raw_boxes
                                    )
                                    # Chặn gộp nếu có khe giấy trắng sạch rõ rệt ngăn cách 2 hình riêng biệt
                                    white_gap_v = gap_y1 > gap_y0 + 16 and _has_white_sep_between(ux1, gap_y0, ux2, gap_y1, "v", min_run=16)
                                    white_gap_h = gap_x1 > gap_x0 + 18 and _has_white_sep_between(gap_x0, uy1, gap_x1, uy2, "h", min_run=18)
                                    if (
                                        not text_in_gap_v
                                        and not text_in_gap_h
                                        and not white_gap_v
                                        and not white_gap_h
                                        and (ux2 - ux1) <= width * 0.965
                                        and (uy2 - uy1) <= height * 0.72
                                    ):
                                        fig_group[i_f] = (ux1, uy1, ux2, uy2, "body_figure")
                                        fig_group.pop(j_f)
                                        merged_f = True
                                        break
                            if merged_f:
                                break
                    _tag_prio = {"body_figure": 1, "graphic_cand": 2, "signature_cand": 3, "header_logo": 4}
                    cand_logo_boxes = sorted(
                        fig_group + other_group,
                        key=lambda b: (_tag_prio.get(b[4], 5), -max(1, (b[2] - b[0]) * (b[3] - b[1]))),
                    )

                # Tự động TÁCH MẠNH một khung ảnh lớn nếu bên trong thực tế chứa 2+ hình ảnh độc lập
                # (ngăn cách bởi dòng chữ/chú thích ở giữa HOẶC bởi khe giấy trắng sạch rộng >= 26px theo chiều dọc hoặc ngang)!
                def _split_multi_figure_box(bx1_s: int, by1_s: int, bx2_s: int, by2_s: int, tag_s: str, depth: int = 0) -> list[tuple[int, int, int, int, str]]:
                    bw_s, bh_s = bx2_s - bx1_s, by2_s - by1_s
                    if depth >= 3 or tag_s not in ("body_figure", "graphic_cand") or bw_s < int(width * 0.18) or bh_s < int(height * 0.14):
                        return [(bx1_s, by1_s, bx2_s, by2_s, tag_s)]
                    min_sub_h = max(72, int(height * 0.08))
                    min_sub_w = max(84, int(width * 0.11))
                    # 1. Tách theo dòng chú thích / tiêu đề nằm cắt ngang giữa khung ảnh (vd "Hình 3.1: ..." giữa Hình 3.1 và Hình 3.2!)
                    mid_txt_boxes = [
                        rb for rb in raw_boxes
                        if len((rb.get("text") or "").strip()) >= 4
                        and float(rb.get("confidence", 0.0)) >= 0.45
                        and (by1_s + min_sub_h) <= 0.5 * (rb["bbox"][1] + rb["bbox"][3]) <= (by2_s - min_sub_h)
                        and max(0, min(bx2_s, rb["bbox"][2]) - max(bx1_s, rb["bbox"][0])) >= 0.20 * min(bw_s, max(1, rb["bbox"][2] - rb["bbox"][0]))
                        and (rb["bbox"][2] - rb["bbox"][0]) >= max(55, (rb["bbox"][3] - rb["bbox"][1]) * 1.8)
                    ]
                    if mid_txt_boxes:
                        mid_rb = sorted(mid_txt_boxes, key=lambda r: abs(0.5 * (r["bbox"][1] + r["bbox"][3]) - 0.5 * (by1_s + by2_s)))[0]
                        top_y2 = int(mid_rb["bbox"][1]) - 4
                        bot_y1 = int(mid_rb["bbox"][3]) + 4
                        if (top_y2 - by1_s) >= min_sub_h and (by2_s - bot_y1) >= min_sub_h:
                            return (
                                _split_multi_figure_box(bx1_s, by1_s, bx2_s, top_y2, tag_s, depth + 1)
                                + _split_multi_figure_box(bx1_s, bot_y1, bx2_s, by2_s, tag_s, depth + 1)
                            )
                    # 2. Tách theo khe giấy trắng sạch cắt ngang (>= 26px) hoặc cắt dọc (>= 28px) chia thành 2 hình ảnh rõ nét
                    sub_g_s = logo_gray_full[by1_s:by2_s, bx1_s:bx2_s]
                    if sub_g_s.size > 0:
                        dark_s = (sub_g_s < 218)
                        # Kiểm tra khe ngang (2 ảnh xếp trên - dưới)
                        r_prof = dark_s.mean(axis=1)
                        best_h_gap = None
                        run_s, start_s = 0, 0
                        for ri, rv in enumerate(r_prof):
                            if rv < 0.022:
                                if run_s == 0:
                                    start_s = ri
                                run_s += 1
                            else:
                                if run_s >= 26 and start_s >= min_sub_h and (bh_s - (start_s + run_s)) >= min_sub_h:
                                    if best_h_gap is None or run_s > best_h_gap[0]:
                                        best_h_gap = (run_s, start_s, start_s + run_s)
                                run_s = 0
                        if best_h_gap is not None:
                            _, g0, g1 = best_h_gap
                            if float(dark_s[:g0, :].mean()) >= 0.04 and float(dark_s[g1:, :].mean()) >= 0.04:
                                return (
                                    _split_multi_figure_box(bx1_s, by1_s, bx2_s, by1_s + g0, tag_s, depth + 1)
                                    + _split_multi_figure_box(bx1_s, by1_s + g1, bx2_s, by2_s, tag_s, depth + 1)
                                )
                        # Kiểm tra khe dọc (2 ảnh đặt cạnh nhau trái - phải)
                        c_prof = dark_s.mean(axis=0)
                        best_v_gap = None
                        run_s, start_s = 0, 0
                        for ci, cv_p in enumerate(c_prof):
                            if cv_p < 0.022:
                                if run_s == 0:
                                    start_s = ci
                                run_s += 1
                            else:
                                if run_s >= 28 and start_s >= min_sub_w and (bw_s - (start_s + run_s)) >= min_sub_w:
                                    if best_v_gap is None or run_s > best_v_gap[0]:
                                        best_v_gap = (run_s, start_s, start_s + run_s)
                                run_s = 0
                        if best_v_gap is not None:
                            _, g0, g1 = best_v_gap
                            if float(dark_s[:, :g0].mean()) >= 0.04 and float(dark_s[:, g1:].mean()) >= 0.04:
                                return (
                                    _split_multi_figure_box(bx1_s, by1_s, bx1_s + g0, by2_s, tag_s, depth + 1)
                                    + _split_multi_figure_box(bx1_s + g1, by1_s, bx2_s, by2_s, tag_s, depth + 1)
                                )
                    return [(bx1_s, by1_s, bx2_s, by2_s, tag_s)]

                if cand_logo_boxes:
                    _expanded_cands = []
                    for _cb in cand_logo_boxes:
                        _expanded_cands.extend(_split_multi_figure_box(*_cb))
                    cand_logo_boxes = _expanded_cands

                ref_gray_full = None
                if table_ref_img is not None and table_ref_img.shape[:2] == (height, width):
                    raw_ref_g = cv2.cvtColor(table_ref_img, cv2.COLOR_BGR2GRAY) if table_ref_img.ndim == 3 else table_ref_img
                    # Chuẩn hóa bóng đổ mềm trên ảnh gốc pre-U-Net để giữ nguyên chi tiết bán sắc (khuôn mặt, bầu trời, cây thông, biểu đồ)
                    ref_bg_est = cv2.GaussianBlur(cv2.dilate(raw_ref_g, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))), (41, 41), 0)
                    ref_gray_full = np.clip(raw_ref_g.astype(np.float32) * (248.0 / np.maximum(ref_bg_est.astype(np.float32), 68.0)), 0, 255).astype(np.uint8)

                _ASSET_LABEL_MAP = {
                    1: ("[Logo tài liệu]", "header_logo", 340),
                    2: ("[Hình ảnh minh họa]", "body_figure", 640),
                    3: ("[Biểu đồ / Sơ đồ]", "body_figure", 640),
                    4: ("[Chữ ký]", "signature", 320),
                }
                kept_logo_bboxes = []
                for lx1, ly1, lx2, ly2, src_tag in cand_logo_boxes:
                    lx1, ly1 = max(0, lx1), max(0, ly1)
                    lx2, ly2 = min(width, lx2), min(height, ly2)
                    lw, lh = lx2 - lx1, ly2 - ly1
                    if lw < 36 or lh < 36:
                        continue
                    # Chặn tuyệt đối bóng góc trang, viền mép giấy trên/dưới/trái/phải và bóng ngón tay lề trang khỏi nhận nhầm làm ảnh;
                    # nhưng GIỮ LẠI ảnh minh họa lớn nằm ở nửa dưới trang (như ảnh sông P3: lh >= 15% H, ly2 <= 97% H)!
                    if (lx1 <= int(width * 0.03) and lw < int(width * 0.25)) or (lx2 >= int(width * 0.97) and lw < int(width * 0.25)):
                        continue
                    if (ly1 <= int(height * 0.02) and lh < int(height * 0.09)) or (ly2 >= int(height * 0.90) and lh < int(height * 0.15)) or ly2 >= int(height * 0.975):
                        continue
                    if lx2 <= int(width * 0.22) or (lx1 >= int(width * 0.78) and src_tag != "signature_cand"):
                        continue
                    # Kiểm tra mức độ chồng lấp với các dòng chữ đã đọc: không cho tiêu đề đặc biệt / câu thơ biến thành ảnh!
                    inside_text_boxes = [
                        rb for rb in raw_boxes
                        if len((rb.get("text") or "").strip()) >= 2
                        and max(0, min(lx2, rb["bbox"][2]) - max(lx1, rb["bbox"][0]))
                        * max(0, min(ly2, rb["bbox"][3]) - max(ly1, rb["bbox"][1]))
                        > 0.35 * max(1, (rb["bbox"][2] - rb["bbox"][0]) * (rb["bbox"][3] - rb["bbox"][1]))
                    ]
                    text_area_cov = sum(
                        max(0, min(lx2, rb["bbox"][2]) - max(lx1, rb["bbox"][0]))
                        * max(0, min(ly2, rb["bbox"][3]) - max(ly1, rb["bbox"][1]))
                        for rb in inside_text_boxes
                    ) / float(max(1, lw * lh))
                    if text_area_cov >= 0.34 or (len(inside_text_boxes) >= 2 and lh < int(height * 0.14)):
                        continue
                    in_tbl = any(
                        max(0, min(lx2, tb["bbox"][2]) - max(lx1, tb["bbox"][0]))
                        * max(0, min(ly2, tb["bbox"][3]) - max(ly1, tb["bbox"][1]))
                        > 0.15 * lw * lh
                        for tb in detected_tables
                    )
                    if in_tbl:
                        continue
                    if src_tag not in ("body_figure", "graphic_cand", "signature_cand"):
                        text_ov_count = 0
                        for idx_b, rb in enumerate(raw_boxes):
                            rbx1, rby1, rbx2, rby2 = rb["bbox"]
                            rbw = rbx2 - rbx1
                            if rbw > max(lw * 1.25, width * 0.34):
                                ov_a = max(0, min(lx2, rbx2) - max(lx1, rbx1)) * max(0, min(ly2, rby2) - max(ly1, rby1))
                                if ov_a > 0.15 * lw * lh:
                                    text_ov_count += 1
                        if text_ov_count > 0:
                            continue
                        inside_boxes = [
                            rb for rb in raw_boxes
                            if lx1 - 12 <= 0.5 * (rb["bbox"][0] + rb["bbox"][2]) <= lx2 + 12
                            and ly1 - 10 <= 0.5 * (rb["bbox"][1] + rb["bbox"][3]) <= ly2 + 10
                        ]
                        if len(inside_boxes) >= 3:
                            continue
                    if any(
                        max(0, min(lx2, kx2) - max(lx1, kx1)) * max(0, min(ly2, ky2) - max(ly1, ky1))
                        > 0.35 * min(lw * lh, (kx2 - kx1) * (ky2 - ky1))
                        for kx1, ky1, kx2, ky2 in kept_logo_bboxes
                    ):
                        continue

                    patch_g = logo_gray_full[ly1:ly2, lx1:lx2]
                    asset_cls = 1
                    asset_prob = 0.0
                    if _has_unified_vis:
                        from training.train_unified_visual_asset_net import preprocess_visual_asset_patch
                        eval_patches = [preprocess_visual_asset_patch(patch_g)]
                        if ref_gray_full is not None and src_tag in ("body_figure", "graphic_cand"):
                            eval_patches.append(preprocess_visual_asset_patch(ref_gray_full[ly1:ly2, lx1:lx2]))
                        t_in = torch.from_numpy(np.stack(eval_patches, axis=0)).to(self.typo_device)
                        with torch.inference_mode():
                            probs_batch = torch.softmax(self.visual_asset_model(t_in), dim=1).cpu().numpy()
                        # Chọn đầu vào giữ được đặc trưng thị giác rõ nhất (tránh trường hợp bầu trời/sương mờ bị trắng hóa trên bản binary)
                        best_view_idx = int(np.argmin(probs_batch[:, 0]))
                        probs_5 = probs_batch[best_view_idx]
                        best_fg_cls = int(np.argmax(probs_5[1:]) + 1)
                        asset_prob = float(probs_5[best_fg_cls])
                        fg_total = float(1.0 - probs_5[0])
                        # Hình vẽ minh họa độc lập đứng riêng giữa khoảng trắng lớn (không trùng bất kỳ dòng văn bản rộng nào, cách chữ >= 12px)
                        isolated_graphic = (
                            src_tag == "graphic_cand"
                            and lh >= max(75, int(height * 0.07))
                            and lw >= max(55, int(width * 0.06))
                            and not any(
                                max(0, min(lx2, rb["bbox"][2]) - max(lx1, rb["bbox"][0])) > 0
                                and max(0, min(ly2 + 12, rb["bbox"][3]) - max(ly1 - 12, rb["bbox"][1])) > 0
                                and (rb["bbox"][2] - rb["bbox"][0]) >= width * 0.28
                                for rb in raw_boxes
                            )
                        )
                        if src_tag == "header_logo" and best_fg_cls == 1 and not is_radial_or_symmetric_emblem(patch_g) and asset_prob < 0.74:
                            continue
                        # UnifiedVisualAssetNet đã được huấn luyện trực tiếp trên ảnh sách đen trắng bầu trời sáng (Test=100%):
                        # Bỏ cơ chế ép cứng fg_total < 0.45 -> photo để bóng đổ/chữ đặc biệt KHÔNG BAO GIỜ lọt qua thành ảnh!
                        verified_large_photo = (
                            src_tag == "body_figure"
                            and lw >= int(width * 0.22)
                            and lh >= int(height * 0.12)
                            and sum(
                                1 for rb in raw_boxes
                                if (rb["bbox"][2] - rb["bbox"][0]) >= width * 0.45
                                and max(0, min(lx2, rb["bbox"][2]) - max(lx1, rb["bbox"][0])) > 0.3 * lw
                                and max(0, min(ly2, rb["bbox"][3]) - max(ly1, rb["bbox"][1])) > 8
                            ) <= 1
                        )
                        if verified_large_photo:
                            if fg_total < 0.48 or asset_prob < 0.38:
                                continue
                            if best_fg_cls == 1 and lh >= int(height * 0.15) and float(probs_5[2]) >= 0.20:
                                best_fg_cls = 2
                        elif src_tag == "body_figure":
                            if fg_total < 0.64 or asset_prob < 0.45 or float(probs_5[0]) > 0.36:
                                continue
                        elif isolated_graphic:
                            if fg_total < 0.52 or asset_prob < 0.38:
                                continue
                        elif src_tag == "signature_cand":
                            if fg_total < 0.56 or asset_prob < 0.36:
                                continue
                        elif src_tag == "graphic_cand":
                            if fg_total < 0.66 or asset_prob < 0.44 or float(probs_5[0]) > 0.34:
                                continue
                        else:
                            if asset_prob < 0.68 or float(probs_5[0]) > 0.32:
                                continue
                        asset_cls = best_fg_cls
                        # Ảnh chụp minh họa thật luôn cao hơn 2.4 dòng chữ (không bao giờ là 1 dòng chữ lẻ cao 40-65px!)
                        if asset_cls == 2 and lh < max(74, int(median_body_h * 2.4)):
                            continue
                        if asset_cls == 1 and ly1 >= int(height * 0.32) and lh >= max(95, int(height * 0.12)) and float(probs_5[2]) >= 0.25:
                            asset_cls = 2
                    else:
                        if not is_radial_or_symmetric_emblem(patch_g):
                            continue
                        patch_64 = preprocess_logo_patch(patch_g)
                        t_patches = [patch_64.astype(np.float32) / 255.0]
                        if lw > int(lh * 1.25):
                            sq_g = patch_g[:, : min(lw, int(round(lh * 1.20)))]
                            t_patches.append(preprocess_logo_patch(sq_g).astype(np.float32) / 255.0)
                        t_logo = torch.from_numpy(np.stack(t_patches, axis=0)).unsqueeze(1).to(self.typo_device)
                        with torch.inference_mode():
                            logo_probs = torch.softmax(self.logo_model(t_logo), dim=1)[:, 1].cpu().tolist()
                        asset_prob = float(max(logo_probs))
                        if asset_prob < 0.82:
                            continue
                        asset_cls = 1

                    label_txt, default_zone, max_crop_side = _ASSET_LABEL_MAP.get(asset_cls, ("[Hình ảnh]", "body_figure", 512))
                    # Wave 17: TÁCH RIÊNG 100% MỌI DÒNG CHỮ / TIÊU ĐỀ / CÂU THƠ / CHÚ THÍCH KHỎI KHUNG ẢNH!
                    # (Bóc lặp tối đa 12 dòng trên/dưới + Bộ cắt khe trắng thị giác thuần túy -> KHÔNG BAO GIỜ lẫn chữ vào ảnh!)
                    if asset_cls in (2, 3) and lh >= 85:
                        _CAP_KW_RE = re.compile(
                            r"^(?:Hình|Ảnh|Biểu\s*đồ|Sơ\s*đồ|Bảng|Figure|Fig\.|Nguồn|Minh\s*họa|\d+\.\d+\.?)\b",
                            re.IGNORECASE,
                        )
                        def _has_white_sep_strip(x_a: int, x_b: int, y_a: int, y_b: int, min_white_rows: int = 5) -> bool:
                            xa_c, xb_c = max(0, min(x_a, x_b)), min(width, max(x_a, x_b))
                            ya_c, yb_c = max(0, min(y_a, y_b)), min(height, max(y_a, y_b))
                            if (xb_c - xa_c) < 16 or (yb_c - ya_c) < min_white_rows:
                                return False
                            strip_g = logo_gray_full[ya_c:yb_c, xa_c:xb_c]
                            row_dark = (strip_g < 210).mean(axis=1)
                            run_w = 0
                            for rd in row_dark:
                                if rd < 0.035:
                                    run_w += 1
                                    if run_w >= min_white_rows:
                                        return True
                                else:
                                    run_w = 0
                            return False

                        # (a) Bóc lặp tối đa 12 dòng chữ / tiêu đề nằm ở 48% phía trên khung ảnh
                        for _ in range(12):
                            top_peeled = False
                            top_cands = sorted(
                                [
                                    rb for rb in raw_boxes
                                    if len((rb.get("text") or "").strip()) >= 3
                                    and float(rb.get("confidence", 0.0)) >= 0.42
                                    and (rb["bbox"][2] - rb["bbox"][0]) >= max(45, (rb["bbox"][3] - rb["bbox"][1]) * 1.6)
                                    and (ly1 - 8) <= 0.5 * (rb["bbox"][1] + rb["bbox"][3]) <= (ly1 + int(lh * 0.48))
                                    and max(0, min(lx2, rb["bbox"][2]) - max(lx1, rb["bbox"][0])) >= 0.35 * max(1, rb["bbox"][2] - rb["bbox"][0])
                                ],
                                key=lambda x: x["bbox"][1],
                            )
                            for rb in top_cands:
                                rtxt_t = (rb.get("text") or "").strip()
                                rbx1, rby1, rbx2, rby2 = [int(v) for v in rb["bbox"]]
                                if (ly2 - rby2) < max(72, int(height * 0.07)):
                                    continue
                                # KHÔNG bóc biển hiệu / dòng chữ chụp BÊN TRONG bức ảnh (vd biển "MORIN - BẠCH MÃ" trên đầu ảnh job22!):
                                # Chữ/tiêu đề thật nằm ngoài ảnh có giấy trắng 2 bên, còn biển hiệu trong ảnh có nền ảnh tối ở 2 bên cùng hàng ngang!
                                _is_top_kw = bool(_CAP_KW_RE.match(rtxt_t))
                                if not _is_top_kw:
                                    _t_band_h = max(1, min(height, rby2) - max(0, rby1))
                                    _t_left_s = logo_gray_full[max(0, rby1):min(height, rby2), lx1:max(lx1, rbx1 - 4)]
                                    _t_right_s = logo_gray_full[max(0, rby1):min(height, rby2), min(lx2, rbx2 + 4):lx2]
                                    _t_side_px = _t_left_s.size + _t_right_s.size
                                    if _t_side_px >= max(120, _t_band_h * 12):
                                        _t_side_dark = (int((_t_left_s < 205).sum()) + int((_t_right_s < 205).sum())) / float(_t_side_px)
                                        if _t_side_dark >= 0.16:
                                            continue
                                is_title_or_kw = _is_top_kw or (rtxt_t.isupper() and len(rtxt_t) >= 4) or (len(rtxt_t) >= 10 and (rbx2 - rbx1) >= lw * 0.28)
                                has_gap_below = _has_white_sep_strip(rbx1, rbx2, rby2 + 1, min(ly2, rby2 + 95), min_white_rows=5)
                                if is_title_or_kw or has_gap_below:
                                    new_ly1 = min(ly2 - 60, rby2 + 5)
                                    if new_ly1 > ly1:
                                        ly1 = new_ly1
                                        lh = ly2 - ly1
                                        top_peeled = True
                                        break
                            if not top_peeled:
                                break

                        # (b) Bóc lặp tối đa 12 dòng chữ / thơ / chú thích nằm ở 48% phía dưới khung ảnh
                        for _ in range(12):
                            bot_peeled = False
                            bot_cands = sorted(
                                [
                                    rb for rb in raw_boxes
                                    if len((rb.get("text") or "").strip()) >= 3
                                    and float(rb.get("confidence", 0.0)) >= 0.42
                                    and (rb["bbox"][2] - rb["bbox"][0]) >= max(45, (rb["bbox"][3] - rb["bbox"][1]) * 1.6)
                                    and (ly2 - int(lh * 0.48)) <= 0.5 * (rb["bbox"][1] + rb["bbox"][3]) <= (ly2 + 8)
                                    and max(0, min(lx2, rb["bbox"][2]) - max(lx1, rb["bbox"][0])) >= 0.35 * max(1, rb["bbox"][2] - rb["bbox"][0])
                                ],
                                key=lambda x: -x["bbox"][3],
                            )
                            for rb in bot_cands:
                                rtxt_c = (rb.get("text") or "").strip()
                                rbx1, rby1, rbx2, rby2 = [int(v) for v in rb["bbox"]]
                                if (rby1 - ly1) < max(72, int(height * 0.07)):
                                    continue
                                # Không bóc nhãn chữ in NGAY TRONG BỨC ẢNH (vd bảng tên "ĐIỀU KHIỂN BƠM DIESEL" trên tủ điện trong Hình 3.1):
                                # Chú thích thật luôn nằm trên dải giấy trắng bên ngoài ảnh, còn nhãn trong ảnh có nền ảnh tối nằm hai bên cùng hàng ngang!
                                _is_cap_match = bool(_CAP_KW_RE.match(rtxt_c))
                                if not _is_cap_match:
                                    _band_h = max(1, min(height, rby2) - max(0, rby1))
                                    _left_s = logo_gray_full[max(0, rby1):min(height, rby2), lx1:max(lx1, rbx1 - 4)]
                                    _right_s = logo_gray_full[max(0, rby1):min(height, rby2), min(lx2, rbx2 + 4):lx2]
                                    _side_px = _left_s.size + _right_s.size
                                    if _side_px >= max(120, _band_h * 12):
                                        _side_dark = (int((_left_s < 205).sum()) + int((_right_s < 205).sum())) / float(_side_px)
                                        if _side_dark >= 0.16:
                                            continue
                                try:
                                    from vietnamese_syllable_validator import invalid_syllables as _peel_inv
                                except ImportError:
                                    from worker.vietnamese_syllable_validator import invalid_syllables as _peel_inv
                                _peel_bad = len(_peel_inv(rtxt_c, allow_loanwords=True))
                                if not _is_cap_match and _peel_bad >= 2:
                                    continue
                                is_cap_kw = _is_cap_match or (_peel_bad == 0 and len(rtxt_c) >= 8 and (rbx2 - rbx1) >= max(80, lw * 0.25))
                                has_gap_above = _has_white_sep_strip(rbx1, rbx2, max(ly1, rby1 - 95), rby1 - 1, min_white_rows=5)
                                if is_cap_kw or (has_gap_above and _peel_bad == 0):
                                    new_ly2 = max(ly1 + 60, rby1 - 5)
                                    if new_ly2 < ly2:
                                        ly2 = new_ly2
                                        lh = ly2 - ly1
                                        bot_peeled = True
                                        break
                            if not bot_peeled:
                                break

                        # (c) Co sát gọn cả 4 cạnh (trên/dưới/trái/phải) bỏ hoàn toàn viền nền trắng/xám thừa + Bộ cắt khe trắng thị giác
                        for _ in range(4):
                            if lh < 64 or lw < 40:
                                break
                            fig_g_trim = logo_gray_full[ly1:ly2, lx1:lx2]
                            row_thr_f = 0.08 if asset_cls == 2 else 0.025
                            col_thr_f = 0.08 if asset_cls == 2 else 0.025
                            row_d_f = (fig_g_trim < 215).mean(axis=1)
                            col_d_f = (fig_g_trim < 215).mean(axis=0)
                            nz_f = np.where(row_d_f >= row_thr_f)[0]
                            nz_c_f = np.where(col_d_f >= col_thr_f)[0]
                            if len(nz_f) >= 48:
                                ly1_s = ly1 + int(nz_f[0])
                                ly2_s = ly1 + int(nz_f[-1]) + 1
                                if (ly2_s - ly1_s) >= 60:
                                    ly1, ly2 = ly1_s, ly2_s
                                    lh = ly2 - ly1
                            if len(nz_c_f) >= 40:
                                lx1_s = lx1 + int(nz_c_f[0])
                                lx2_s = lx1 + int(nz_c_f[-1]) + 1
                                if (lx2_s - lx1_s) >= 48:
                                    lx1, lx2 = lx1_s, lx2_s
                                    lw = lx2 - lx1
                            fig_g_trim = logo_gray_full[ly1:ly2, lx1:lx2]
                            row_d_f = (fig_g_trim < 215).mean(axis=1)
                            max_strip_h = max(62, int(median_body_h * 2.5))
                            split_done = False
                            w_run = 0
                            for r_i in range(lh - 1, int(lh * 0.50), -1):
                                if row_d_f[r_i] < 0.015:
                                    w_run += 1
                                else:
                                    if w_run >= 12:
                                        gap_top = r_i + 1
                                        gap_bot = r_i + w_run
                                        bot_strip_h = lh - gap_bot
                                        main_h_chk = gap_top
                                        if 8 <= bot_strip_h <= max_strip_h and main_h_chk >= max(75, int(bot_strip_h * 2.0)):
                                            strip_sub = (fig_g_trim[gap_bot:, :] < 200).astype(np.int8)
                                            s_trans = float(np.abs(np.diff(strip_sub, axis=1)).mean()) if strip_sub.shape[1] > 8 else 0.0
                                            s_overlaps_txt = any(
                                                (ly1 + gap_bot - 6) <= 0.5 * (rb["bbox"][1] + rb["bbox"][3]) <= (ly2 + 6)
                                                and max(0, min(lx2, rb["bbox"][2]) - max(lx1, rb["bbox"][0])) > 20
                                                for rb in raw_boxes
                                            )
                                            if s_overlaps_txt or (s_trans >= 0.045 and float(strip_sub.mean()) <= 0.35):
                                                ly2 = ly1 + gap_top
                                                lh = ly2 - ly1
                                                split_done = True
                                                break
                                    w_run = 0
                            if split_done:
                                continue
                            w_run = 0
                            for r_i in range(0, int(lh * 0.50)):
                                if row_d_f[r_i] < 0.015:
                                    w_run += 1
                                else:
                                    if w_run >= 12:
                                        gap_top = r_i - w_run
                                        gap_bot = r_i
                                        top_strip_h = gap_top
                                        main_h_chk = lh - gap_bot
                                        if 8 <= top_strip_h <= max_strip_h and main_h_chk >= max(75, int(top_strip_h * 2.0)):
                                            strip_sub = (fig_g_trim[:gap_top, :] < 200).astype(np.int8)
                                            s_trans = float(np.abs(np.diff(strip_sub, axis=1)).mean()) if strip_sub.shape[1] > 8 else 0.0
                                            s_overlaps_txt = any(
                                                (ly1 - 6) <= 0.5 * (rb["bbox"][1] + rb["bbox"][3]) <= (ly1 + gap_top + 6)
                                                and max(0, min(lx2, rb["bbox"][2]) - max(lx1, rb["bbox"][0])) > 20
                                                for rb in raw_boxes
                                            )
                                            if s_overlaps_txt or (s_trans >= 0.045 and float(strip_sub.mean()) <= 0.35):
                                                ly1 = ly1 + gap_bot
                                                lh = ly2 - ly1
                                                split_done = True
                                                break
                                    w_run = 0
                            if not split_done:
                                break
                    # Chốt biên CỨNG không bao giờ cắt dính vào bất kỳ dòng văn bản / câu thơ / chú thích nào kề trên/dưới ảnh!
                    pad_c = 2
                    cy0_c, cy1_c = max(0, ly1 - pad_c), min(height, ly2 + pad_c)
                    cx0_c, cx1_c = max(0, lx1 - pad_c), min(width, lx2 + pad_c)
                    if asset_cls in (2, 3):
                        for rb_g in raw_boxes:
                            rtxt_g = (rb_g.get("text") or "").strip()
                            if len(rtxt_g) < 3 or float(rb_g.get("confidence", 0.0)) < 0.45:
                                continue
                            rbx1_g, rby1_g, rbx2_g, rby2_g = [int(v) for v in rb_g["bbox"]]
                            if max(0, min(cx1_c, rbx2_g) - max(cx0_c, rbx1_g)) < 24:
                                continue
                            rb_ym = 0.5 * (rby1_g + rby2_g)
                            # Nếu dòng chữ nằm phía trên cạnh trên ảnh (hoặc lấn mép trên < 18px) -> đẩy cy0_c xuống dưới rby2_g + 6!
                            if rb_ym < ly1 + 14 and rby2_g >= cy0_c - 3 and rby2_g < ly2 - 56:
                                cy0_c = max(cy0_c, min(ly2 - 56, rby2_g + 6))
                            # Nếu dòng chữ nằm phía dưới cạnh dưới ảnh (hoặc lấn mép dưới < 18px) -> đẩy cy1_c lên trên rby1_g - 6!
                            elif rb_ym > ly2 - 14 and rby1_g <= cy1_c + 3 and rby1_g > cy0_c + 56:
                                cy1_c = min(cy1_c, max(cy0_c + 56, rby1_g - 6))
                        ly1, ly2 = cy0_c, cy1_c
                        lh = max(1, ly2 - ly1)
                    crop_color = logo_src[cy0_c:cy1_c, cx0_c:cx1_c]
                    if asset_cls == 2 and ref_gray_full is not None:
                        # Pha trộn sắc độ tự nhiên đã khử bóng với ảnh phục hồi để bức ảnh chân dung/phong cảnh giữ nguyên chi tiết bán sắc mượt mà
                        ref_crop_g = ref_gray_full[cy0_c:cy1_c, cx0_c:cx1_c]
                        ref_crop_c = cv2.cvtColor(ref_crop_g, cv2.COLOR_GRAY2BGR) if crop_color.ndim == 3 else ref_crop_g
                        if ref_crop_c.shape == crop_color.shape:
                            crop_color = cv2.addWeighted(crop_color, 0.50, ref_crop_c, 0.50, 0.0)
                    data_url = encode_logo_crop_to_data_url(crop_color, max_side=max_crop_side)
                    if not data_url:
                        continue
                    kept_logo_bboxes.append((lx1, ly1, lx2, ly2))
                    # Loại bỏ các mảnh OCR rác nằm BÊN TRONG ảnh chụp/biểu đồ/logo đã trích xuất
                    for idx_b, rb in enumerate(raw_boxes):
                        rbx1, rby1, rbx2, rby2 = rb["bbox"]
                        rcx, rcy = 0.5 * (rbx1 + rbx2), 0.5 * (rby1 + rby2)
                        if (lx1 - 8) <= rcx <= (lx2 + 8) and (ly1 - 6) <= rcy <= (ly2 + 6) and (rbx2 - rbx1) <= lw * 1.15:
                            consumed_box_indices.add(idx_b)
                    l_center = 0.5 * (lx1 + lx2)
                    if asset_cls in (2, 3) and lw >= width * 0.25:
                        l_align = "center"
                    elif l_center < dominant_left + col_width * 0.36:
                        l_align = "left"
                    elif l_center > dominant_left + col_width * 0.64:
                        l_align = "right"
                    else:
                        l_align = "center"
                    zone_val = "header_logo" if (asset_cls == 1 and ly1 < height * 0.28) else default_zone
                    detected_logos.append({
                        "type": "figure",
                        "bbox": [lx1, ly1, lx2, ly2],
                        "text": label_txt,
                        "confidence": round(asset_prob, 3),
                        "imageDataUrl": data_url,
                        "style": {
                            "fontFamily": page_font_family,
                            "fontSizePt": 11.0,
                            "textAlign": l_align,
                            "bold": False,
                            "isIndented": False,
                            "layoutZone": zone_val,
                        },
                        "is_indented": False,
                        "standalone_line": True,
                        "y_norm": float(0.5 * (ly1 + ly2)),
                    })
                    LOG.info(
                        "  ✓ UnifiedVisualAssetNet (%s): tách %s tại (%d,%d..%d,%d) conf=%.2f",
                        logo_src_label, label_txt, lx1, ly1, lx2, ly2, asset_prob,
                    )
            except Exception as logo_exc:
                LOG.debug("UnifiedVisualAssetNet bỏ qua: %s", logo_exc)

        # ── Phát hiện Đường kẻ ngang phân cách trên toàn trang (Header Rule / Section Divider / Footer Rule trên số trang) ──
        detected_dividers = []
        try:
            div_y0, div_y1 = int(height * 0.065), int(height * 0.955)
            if div_y1 > div_y0 + 40:
                ref_gray_div = (
                    cv2.cvtColor(table_ref_img, cv2.COLOR_BGR2GRAY)
                    if (table_ref_img is not None and table_ref_img.shape[:2] == (height, width) and table_ref_img.ndim == 3)
                    else (table_ref_img if (table_ref_img is not None and table_ref_img.shape[:2] == (height, width)) else gray_full)
                )
                div_sources = [ref_gray_div]
                if ref_gray_div is not gray_full and gray_full.shape == ref_gray_div.shape:
                    div_sources.append(gray_full)
                min_short_div_w = max(95, int(col_width * 0.18))
                min_wide_div_w = max(190, int(col_width * 0.30))
                for _div_src_img in div_sources:
                    div_strip = _div_src_img[div_y0:div_y1, :]
                    bh_div = cv2.morphologyEx(
                        div_strip,
                        cv2.MORPH_BLACKHAT,
                        cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15)),
                    )
                    # Bắt cả đường kẻ ngang nét liền lẫn đường kẻ nét đứt (- - - / ----)
                    _, bw_div = cv2.threshold(bh_div, 10, 255, cv2.THRESH_BINARY)
                    h_open_solid = cv2.morphologyEx(
                        bw_div,
                        cv2.MORPH_OPEN,
                        cv2.getStructuringElement(cv2.MORPH_RECT, (max(48, int(col_width * 0.11)), 1)),
                    )
                    # Đường kẻ nét đứt ngang: nối các vạch mảnh dài >= 8px cách nhau <= 15px rồi kiểm tra tổng độ dài liên tục
                    h_dash_piece = cv2.morphologyEx(bw_div, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (8, 1)))
                    h_dash_tall = cv2.morphologyEx(bw_div, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 10)))
                    h_dash_thin = cv2.subtract(h_dash_piece, cv2.dilate(h_dash_tall, np.ones((3, 5), np.uint8)))
                    h_dash_bridge = cv2.morphologyEx(h_dash_thin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (17, 1)))
                    h_open_dashed = cv2.morphologyEx(
                        h_dash_bridge,
                        cv2.MORPH_OPEN,
                        cv2.getStructuringElement(cv2.MORPH_RECT, (max(88, int(col_width * 0.22)), 1)),
                    )
                    h_open = cv2.bitwise_or(h_open_solid, h_open_dashed)
                    h_join = cv2.morphologyEx(
                        h_open,
                        cv2.MORPH_CLOSE,
                        cv2.getStructuringElement(cv2.MORPH_RECT, (35, 3)),
                    )
                    n_dc, _, dc_stats, _ = cv2.connectedComponentsWithStats(h_join, connectivity=8)
                    for dc_i in range(1, n_dc):
                        dx, dy_rel, dw, dh, _ = dc_stats[dc_i]
                        dy = div_y0 + int(dy_rel)
                        if dh > max(24, int(height * 0.022)) or dw < min_short_div_w:
                            continue
                        dcx = dx + 0.5 * dw
                        is_centered_short = (dw >= min_short_div_w and abs(dcx - col_center) <= col_width * 0.18)
                        if dw < min_wide_div_w and not is_centered_short:
                            continue
                        dx1, dy1, dx2, dy2 = int(dx), int(dy), int(dx + dw), int(dy + dh)
                        d_ym = 0.5 * (dy1 + dy2)
                        if any(abs(d["y_norm"] - d_ym) <= 22.0 for d in detected_dividers):
                            continue
                        # Loại bỏ vách bóng mép dưới xấp giấy (phía dưới đường kẻ bị tối đen < 135 so với phía trên sáng)
                        below_y0, below_y1 = min(height - 1, dy2 + 4), min(height, dy2 + 22)
                        above_y0, above_y1 = max(0, dy1 - 22), max(1, dy1 - 4)
                        if below_y1 > below_y0 and above_y1 > above_y0:
                            below_med = float(np.median(_div_src_img[below_y0:below_y1, dx1:dx2]))
                            above_med = float(np.median(_div_src_img[above_y0:above_y1, dx1:dx2]))
                            if below_med < 135.0 or (above_med - below_med) > 36.0:
                                continue
                        # Chặn vệt bóng đáy trang (y >= 90% H) khi KHÔNG có dòng chữ nào nằm phía dưới (vd mép sách đáy N3)
                        if d_ym >= height * 0.90 and not any(rb["bbox"][1] > d_ym + 4 for rb in raw_boxes):
                            continue
                        in_tbl_d = any(
                            (tb["bbox"][1] - 12) <= d_ym <= (tb["bbox"][3] + 12)
                            for tb in detected_tables
                        )
                        if in_tbl_d:
                            continue
                        in_fig_d = any(
                            (lg["bbox"][1] - 24) <= d_ym <= (lg["bbox"][3] + 24)
                            and max(0, min(dx2, lg["bbox"][2]) - max(dx1, lg["bbox"][0])) > 0.30 * dw
                            for lg in detected_logos
                        )
                        if in_fig_d:
                            continue
                        near_text_line = any(
                            idx_b not in consumed_box_indices
                            and (rb["bbox"][1] - 6) <= d_ym <= (rb["bbox"][3] + 16)
                            and max(0, min(dx2, rb["bbox"][2]) - max(dx1, rb["bbox"][0])) > 70
                            for idx_b, rb in enumerate(raw_boxes)
                        )
                        if near_text_line:
                            continue
                        n_dashes = max(14, min(56, int(round((dw / float(max(1, col_width))) * 56))))
                        detected_dividers.append({
                            "type": "paragraph",
                            "bbox": [dx1, dy1, dx2, dy2],
                            "text": "─" * n_dashes,
                            "confidence": 0.99,
                            "style": {
                                "fontFamily": page_font_family,
                                "fontSizePt": 11.0,
                                "textAlign": "center",
                                "bold": False,
                                "isIndented": False,
                                "layoutZone": "divider",
                            },
                            "is_indented": False,
                            "standalone_line": True,
                            "y_norm": float(d_ym),
                        })
                        LOG.info("  ✓ Phát hiện Đường kẻ ngang phân cách trang (Divider Line) tại y=%d (w=%dpx).", int(d_ym), dw)

                # Hợp nhất thêm các đường kẻ ngang độc lập do chính mạng nơ-ron UnifiedTableStructureNet dự đoán
                if _ai_h_prob is not None and _ai_v_prob is not None:
                    try:
                        try:
                            from table_structure import extract_horizontal_dividers
                        except ImportError:
                            from worker.table_structure import extract_horizontal_dividers
                        ai_divs = extract_horizontal_dividers(_ai_h_prob, _ai_v_prob, _ai_extracted_grids, thr=0.36)
                        sx_d, sy_d = NET_W / float(width), NET_H / float(height)
                        for ax0_n, aym_n, ax1_n in ai_divs:
                            dx1_a = int(round(ax0_n / sx_d))
                            dx2_a = int(round(ax1_n / sx_d))
                            dym_a = int(round(aym_n / sy_d))
                            dw_a = max(1, dx2_a - dx1_a)
                            if dw_a < max(110, int(col_width * 0.20)):
                                continue
                            dup_d = any(abs(d["y_norm"] - dym_a) <= 22.0 for d in detected_dividers)
                            in_tbl_a = any((tb["bbox"][1] - 14) <= dym_a <= (tb["bbox"][3] + 14) for tb in detected_tables)
                            in_fig_a = any((lg["bbox"][1] - 16) <= dym_a <= (lg["bbox"][3] + 16) for lg in detected_logos)
                            near_txt_a = any(
                                idx_b not in consumed_box_indices
                                and (rb["bbox"][1] - 5) <= dym_a <= (rb["bbox"][3] + 14)
                                and max(0, min(dx2_a, rb["bbox"][2]) - max(dx1_a, rb["bbox"][0])) > 70
                                for idx_b, rb in enumerate(raw_boxes)
                            )
                            if dup_d or in_tbl_a or in_fig_a or near_txt_a:
                                continue
                            if dym_a >= height * 0.90 and not any(rb["bbox"][1] > dym_a + 4 for rb in raw_boxes):
                                continue
                            n_dashes_a = max(14, min(56, int(round((dw_a / float(max(1, col_width))) * 56))))
                            detected_dividers.append({
                                "type": "paragraph",
                                "bbox": [dx1_a, max(0, dym_a - 2), dx2_a, min(height, dym_a + 2)],
                                "text": "─" * n_dashes_a,
                                "confidence": 0.99,
                                "style": {
                                    "fontFamily": page_font_family,
                                    "fontSizePt": 11.0,
                                    "textAlign": "center",
                                    "bold": False,
                                    "isIndented": False,
                                    "layoutZone": "divider",
                                },
                                "is_indented": False,
                                "standalone_line": True,
                                "y_norm": float(dym_a),
                            })
                            LOG.info("  ✓ Phát hiện Đường kẻ ngang AI (UnifiedTableStructureNet) tại y=%d (w=%dpx).", dym_a, dw_a)
                    except Exception:
                        pass
        except Exception as div_exc:
            LOG.debug("Phát hiện đường kẻ ngang phân cách bỏ qua: %s", div_exc)

        _BULLET_OR_NUM_RE = re.compile(
            r"^(?:\*{1,2}\s*)?(?:[-–—+*•]\s*\S|(?:\d{1,3}[\.\)]|[a-dA-D][\.\)])\s+\S)"
        )
        _FORM_FIELD_RE = re.compile(
            r"^(?:\*{1,2}\s*)?(?:[-–—+*•]\s*)?(?:"
            r"Ông\s*/?\s*bà[:.,\s]"
            r"|Họ\s+và\s+tên\s*:"
            r"|Số\s+CCC[D:]?"
            r"|CCC[D:]"
            r"|Sinh\s+ngày\s*:"
            r"|Ngày\s+sinh\s*:"
            r"|Giới\s+tính\s*:"
            r"|Lớp\s*:"
            r"|Thuộc\s+khoa\s*:"
            r"|Khoa\s*:"
            r"|Ngành\s*:"
            r"|Trình\s+độ(?:\s+đào\s+tạo)?\s*:"
            r"|Khóa\s+học\s*:"
            r"|Hình\s+thức(?:\s+đào\s+tạo)?\s*:"
            r"|Địa\s+chỉ(?:\s+thường\s+trú)?\s*:"
            r"|Ghi\s+chú\s*:"
            r"|Nơi\s+nhận\s*:"
            r")",
            re.IGNORECASE,
        )
        _TITLE_KEYWORDS = (
            "GIẤY XÁC NHẬN",
            "XÁC NHẬN",
            "TỜ KHAI",
            "QUYẾT ĐỊNH",
            "THÔNG BÁO",
            "TỜ TRÌNH",
            "HỢP ĐỒNG",
            "LỜI KÊU GỌI",
            "CÁC HOẠT ĐỘNG CHÍNH",
        )
        _STANDALONE_TITLE_WORDS = (
            "GIẤY XÁC NHẬN",
            "XÁC NHẬN",
            "QUYẾT ĐỊNH",
            "THÔNG BÁO",
            "TỜ TRÌNH",
            "TỜ KHAI",
            "HỢP ĐỒNG",
            "LỜI KÊU GỌI",
        )

        # Đánh dấu các box nằm cùng hàng ngang nhưng tách biệt theo cột X (Quốc hiệu, các trường biểu mẫu)
        n_raw = len(raw_boxes)
        has_left_peer = [False] * n_raw
        has_right_peer = [False] * n_raw
        row_peer_count = [1] * n_raw
        for i_r in range(n_raw):
            if i_r in consumed_box_indices:
                continue
            bx1_i, by1_i, bx2_i, by2_i = raw_boxes[i_r]["bbox"]
            h_i = max(1.0, float(by2_i - by1_i))
            yn_i = float(raw_boxes[i_r].get("y_norm", 0.5 * (by1_i + by2_i)))
            peers_i = 1
            for j_r in range(n_raw):
                if j_r == i_r or j_r in consumed_box_indices:
                    continue
                bx1_j, by1_j, bx2_j, by2_j = raw_boxes[j_r]["bbox"]
                h_j = max(1.0, float(by2_j - by1_j))
                yn_j = float(raw_boxes[j_r].get("y_norm", 0.5 * (by1_j + by2_j)))
                y_ov_rj = min(by2_i, by2_j) - max(by1_i, by1_j)
                min_h_rj = min(h_i, h_j)
                same_y_rj = (y_ov_rj >= 0.45 * min_h_rj) or (abs(yn_i - yn_j) < max(6.0, 0.42 * min_h_rj))
                if not same_y_rj:
                    continue
                if max(bx1_i, bx1_j) >= min(bx2_i, bx2_j) - 10:
                    # Không coi 1 dòng văn xuôi dài (>= 52% bề rộng trang) là hàng biểu mẫu 2 cột chỉ vì có 1 mảnh rác nhỏ (< 14% trang) cùng hàng!
                    w_i_p = float(bx2_i - bx1_i)
                    w_j_p = float(bx2_j - bx1_j)
                    if (w_i_p >= width * 0.52 and w_j_p < width * 0.14) or (w_j_p >= width * 0.52 and w_i_p < width * 0.14):
                        continue
                    peers_i += 1
                    if bx2_j <= bx1_i + 10:
                        has_left_peer[i_r] = True
                    elif bx1_j >= bx2_i - 10:
                        has_right_peer[i_r] = True
            row_peer_count[i_r] = peers_i

        min_indent = max(12.0, col_width * 0.032, median_body_h * 0.75)
        max_indent = max(240.0, col_width * 0.22)

        line_items = []
        for idx_b, b in enumerate(raw_boxes):
            if idx_b in consumed_box_indices:
                continue
            bx1, by1, bx2, by2 = b["bbox"]
            b_width = bx2 - bx1
            b_center = (bx1 + bx2) / 2
            is_peer_row = has_left_peer[idx_b] or has_right_peer[idx_b]

            normalized_text = normalize_vietnamese_text(b["text"]).strip()
            if not normalized_text or is_gibberish_or_handwriting_text(normalized_text):
                continue
            if len(normalized_text) >= 6 and (normalized_text.count("0") / len(normalized_text)) > 0.55:
                continue

            # Cứu các mảnh có ý nghĩa sát lề trái (vd "* Ghi chú:"), nhãn có ":", hoặc chú thích ở mép dưới trang
            is_page_num = len(normalized_text) <= 4 and normalized_text.isdigit() and by1 > height * 0.80
            is_chapter_prefix = bool(re.match(r"^(Chương|CHƯƠNG|Phần|PHẦN)\s+\d+", normalized_text))
            is_top_header_piece = normalized_text.isupper() and by1 < height * 0.25 and len(normalized_text) >= 2
            near_left_margin = abs(bx1 - dominant_left) <= col_width * 0.08
            is_colon_label = normalized_text.endswith(":") and b_width >= 20
            is_bottom_note = by1 > height * 0.85 and len(normalized_text) >= 4
            is_form_label = bool(_FORM_FIELD_RE.match(normalized_text))
            is_bullet_or_num = bool(_BULLET_OR_NUM_RE.match(normalized_text))

            has_sym_tok = any(ch in "!@#$%^&*()_+-=[]{}|<>~/\\" for ch in normalized_text)
            if (
                b_width < col_width * 0.16
                and not has_sym_tok
                and not is_page_num
                and not is_chapter_prefix
                and not is_top_header_piece
                and not near_left_margin
                and not is_colon_label
                and not is_bottom_note
                and not is_peer_row
                and not is_form_label
                and len(normalized_text) < 12
                and b["confidence"] < 0.82
            ):
                continue

            cur_y_norm = float(b.get("y_norm", 0.5 * (by1 + by2)))
            # Lọc bỏ dòng trùng lặp thực sự (cùng toạ độ Y đã bù nghiêng và chồng lấp ngang > 45%)
            if line_items:
                prev_bx1, prev_by1, prev_bx2, prev_by2 = line_items[-1]["bbox"]
                prev_y_norm = float(line_items[-1].get("y_norm", 0.5 * (prev_by1 + prev_by2)))
                x_ov_line = min(bx2, prev_bx2) - max(bx1, prev_bx1)
                min_w_line = max(1.0, float(min(bx2 - bx1, prev_bx2 - prev_bx1)))
                min_h_line = max(1.0, float(min(by2 - by1, prev_by2 - prev_by1)))
                if abs(cur_y_norm - prev_y_norm) < 0.42 * min_h_line and x_ov_line > 0.45 * min_w_line:
                    continue

            sw_r, slant_deg, serif_r = visual_metrics[idx_b] if idx_b < len(visual_metrics) else (median_page_sw, median_page_slant, median_page_serif)
            rel_slant = slant_deg - median_page_slant
            typo = typo_predictions[idx_b] if idx_b < len(typo_predictions) else {
                "bold": bool(sw_r >= median_page_sw * 1.18),
                "italic": bool(rel_slant >= 6.0),
                "fontFamily": page_font_family,
                "fontSizePt": 13.0,
                "sw_ratio": sw_r,
                "slant_deg": slant_deg,
                "rel_slant": rel_slant,
            }
            has_ul = (
                (_has_underline_stroke(bx1, by1, bx2, by2) and float(typo.get("underline_prob", 0.5)) >= 0.28)
                or (float(typo.get("underline_prob", 0.0)) >= 0.64 and float(typo.get("underline_frac", 0.0)) >= 0.45)
            )

            upper_txt = normalized_text.upper()
            lower_txt = normalized_text.lower()
            left_gap = bx1 - dominant_left
            right_gap = dominant_right - bx2
            is_uppercase = normalized_text.isupper() and len(normalized_text) > 3

            # Phân biệt chính xác 2 cột Quốc hiệu đầu trang vs hàng biểu mẫu nhiều cột vs khối chữ ký nửa phải
            is_top_admin_pair = (
                is_peer_row
                and row_peer_count[idx_b] == 2
                and by1 < height * 0.25
                and not is_form_label
                and not is_bullet_or_num
                and (
                    is_uppercase
                    or any(kw in lower_txt for kw in ("độc lập", "cộng hòa", "đại học", "trường ", "ủy ban", "bộ ", "sở "))
                )
            )
            _is_sig_or_date_line = bool(
                re.search(
                    r"(?:ngày\s+\d|tháng\s+\d|năm\s+\d{4}|mùa\s+(?:xuân|hạ|thu|đông)\s+\d{4}|ký\s+tên|giám\s+đốc|hiệu\s+trưởng|chủ\s+tịch|người\s+(?:viết|lập|ký))",
                    lower_txt,
                )
            )
            _is_caption_or_note = bool(
                re.match(r"^(?:\(\s*(?:ảnh|hình|cảm\s+tác|trích|nguồn)|hình\s+\d|bảng\s+\d|ngày\s+\d+\s*/\s*\d+)", lower_txt)
            )
            # Chỉ đánh dấu căn phải (is_right_half_block) khi thực sự bám sát lề phải (right_gap <= 18% col_width)
            # HOẶC là dòng chữ ký/ngày tháng cuối văn bản ở nửa phải — TUYỆT ĐỐI KHÔNG biến câu thơ thụt lề bậc thang (P5/P6) thành căn phải!
            is_right_half_block = (
                not is_peer_row
                and not is_page_num
                and by1 >= height * 0.25
                and bx1 > (dominant_left + 0.36 * col_width)
                and b_center > (col_center + 0.08 * col_width)
                and (
                    right_gap <= col_width * 0.18
                    or (_is_sig_or_date_line and by1 >= height * 0.55 and b_center >= col_center + 0.12 * col_width)
                )
            )
            is_top_right_letterhead = (
                not is_peer_row
                and by1 < height * 0.25
                and bx1 > (dominant_left + 0.30 * col_width)
                and bool(detected_logos)
            )
            is_geom_centered = (
                not is_peer_row
                and not is_right_half_block
                and b_width < col_width * 0.88
                and (
                    (left_gap >= col_width * 0.06 and right_gap >= col_width * 0.06 and abs(left_gap - right_gap) < col_width * 0.14)
                    or (left_gap >= col_width * 0.05 and right_gap >= col_width * 0.05 and abs(b_center - col_center) <= col_width * 0.06 and (is_uppercase or _is_caption_or_note or _is_sig_or_date_line))
                )
            )
            _just_below_fig = any(
                0 <= (by1 - lg["bbox"][3]) <= max(55, int(median_body_h * 2.2))
                for lg in detected_logos
            )
            # Không biến dòng mở đầu của khổ thơ nghiêng trùng lề trái với dòng thơ bên dưới (như P1 [3]) thành căn giữa!
            _next_same_left_verse = False
            for _kn in range(idx_b + 1, min(n_raw, idx_b + 3)):
                if _kn not in consumed_box_indices:
                    _nb = raw_boxes[_kn]["bbox"]
                    if abs(_nb[0] - bx1) <= 18 and 0 < (_nb[1] - by2) <= median_body_h * 1.4:
                        _next_same_left_verse = True
                    break
            is_centered = is_geom_centered and not _next_same_left_verse and (
                is_uppercase
                or is_chapter_prefix
                or is_page_num
                or _is_caption_or_note
                or _just_below_fig
                or (_is_sig_or_date_line and abs(b_center - col_center) <= col_width * 0.12)
                or ("độc lập" in lower_txt)
                or ("cộng hòa" in lower_txt)
                or (lower_txt.startswith("kính gửi") and abs(b_center - col_center) <= col_width * 0.08)
                or (by1 < height * 0.10)
                or (
                    b_width < col_width * 0.62
                    and len(normalized_text) <= 45
                    and (typo.get("bold", False) or sw_r >= median_page_sw * 1.08)
                )
            )

            _line_dom_left = _left_margin_at(0.5 * (by1 + by2))
            _line_dom_right = _right_margin_at(0.5 * (by1 + by2))
            diff_from_left = bx1 - _line_dom_left
            local_window_lefts = [
                raw_boxes[k]["bbox"][0] - _left_slope * (0.5 * (raw_boxes[k]["bbox"][1] + raw_boxes[k]["bbox"][3]) - 0.5 * (by1 + by2))
                for k in range(max(0, idx_b - 5), min(n_raw, idx_b + 6))
                if k not in consumed_box_indices and (raw_boxes[k]["bbox"][2] - raw_boxes[k]["bbox"][0]) > width * 0.25
            ]
            local_left_margin = float(min(local_window_lefts)) if local_window_lefts else float(_line_dom_left)
            local_diff_left = bx1 - local_left_margin

            # Dự đoán độ thụt dòng, căn giữa và vị trí cột ngang bằng mạng IndentAlignmentNet
            ai_indent_cls = -1
            ai_indent_prob = 0.0
            ai_indent_pt = 0.0
            if getattr(self, "indent_model", None) is not None and torch is not None:
                try:
                    from training.train_indent_alignment_ai import extract_line_indent_features
                    prev_rb_bb = None
                    for k_p in range(idx_b - 1, -1, -1):
                        if k_p not in consumed_box_indices:
                            prev_rb_bb = raw_boxes[k_p]["bbox"]
                            break
                    next_rb_bb = None
                    for k_n in range(idx_b + 1, n_raw):
                        if k_n not in consumed_box_indices:
                            next_rb_bb = raw_boxes[k_n]["bbox"]
                            break
                    has_left_logo_band = any(
                        (lg["bbox"][2] <= bx1 + 20)
                        and (lg["bbox"][1] - median_body_h * 4.0) <= by1 <= (lg["bbox"][3] + median_body_h * 3.0)
                        for lg in detected_logos
                    )
                    ind_feat = extract_line_indent_features(
                        [bx1, by1, bx2, by2],
                        text=normalized_text,
                        dominant_left=_line_dom_left,
                        dominant_right=_line_dom_right,
                        local_left_margin=local_left_margin,
                        page_height=height,
                        median_body_h=median_body_h,
                        prev_bbox=prev_rb_bb,
                        next_bbox=next_rb_bb,
                        has_logo_in_header=bool(detected_logos),
                        has_left_logo_same_band=has_left_logo_band,
                        is_peer_row=is_peer_row,
                        is_form_label=is_form_label,
                        is_bold=bool(typo.get("bold", False)),
                        is_italic=bool(typo.get("italic", False)),
                    )
                    with torch.inference_mode():
                        ind_logits, ind_pt_t = self.indent_model(
                            torch.from_numpy(ind_feat).unsqueeze(0).to(self.typo_device)
                        )
                        ind_probs = torch.softmax(ind_logits, dim=1)[0].cpu().numpy()
                        ai_indent_cls = int(np.argmax(ind_probs))
                        ai_indent_prob = float(ind_probs[ai_indent_cls])
                        ai_indent_pt = float(ind_pt_t[0].cpu().item())
                except Exception:
                    ai_indent_cls = -1

            # Hợp nhất dự đoán AI IndentAlignmentNet với kiểm tra hình học chuẩn
            # QUAN TRỌNG: Dòng căn giữa PHẢI thực sự nằm gần tâm ngang của cột chữ (không bao giờ biến 1 từ sát lề trái như "bảo trì." thành căn giữa!)
            is_paren_code_center = (
                not is_peer_row
                and not is_right_half_block
                and bool(re.match(r"^\(\s*(?:Số|Sô|No\.?|Ký hiệu|Kèm theo)\b.*\)$", normalized_text, re.IGNORECASE))
                and abs(b_center - col_center) <= col_width * 0.14
            )
            _plausible_center_geom = (
                left_gap >= col_width * 0.05
                and right_gap >= col_width * 0.05
                and abs(b_center - col_center) <= col_width * 0.14
            )
            if (
                ai_indent_cls == 2
                and ai_indent_prob >= 0.62
                and _plausible_center_geom
                and not is_peer_row
                and not is_form_label
                and not is_bullet_or_num
                and not _next_same_left_verse
            ):
                is_centered = True
            elif is_paren_code_center:
                is_centered = True

            if ai_indent_cls == 3 and ai_indent_prob >= 0.62 and bool(detected_logos) and by1 < height * 0.28:
                is_top_right_letterhead = True
                is_centered = False
                is_right_half_block = False

            if (
                ai_indent_cls == 4
                and ai_indent_prob >= 0.68
                and by1 >= height * 0.50
                and not is_peer_row
                and (right_gap <= col_width * 0.20 or _is_sig_or_date_line)
            ):
                is_right_half_block = True
                is_centered = False

            # Kiểm tra thụt đầu dòng vật lý trực tiếp so với dòng sát dưới (bù nghiêng _left_slope):
            # Nếu dòng này lùi vào phải >= 15px so với dòng ngay dưới nó (cùng đoạn văn) hoặc >= 20px so với lề trái cục bộ,
            # đó là thụt đầu dòng vật lý rõ ràng (như cả 4 đoạn trên job2 & đoạn 2 dưới Nhà bơm trên job3) — KHÔNG để AI xóa nhầm!
            _next_line_dx_indent = 0.0
            for _kn_i in range(idx_b + 1, min(n_raw, idx_b + 3)):
                if _kn_i not in consumed_box_indices:
                    _nb_i = raw_boxes[_kn_i]["bbox"]
                    _ngap_i = _nb_i[1] - by2
                    if -6 <= _ngap_i <= median_body_h * 1.15 and (_nb_i[2] - _nb_i[0]) >= col_width * 0.22:
                        _nb_x1_adj = _nb_i[0] - _left_slope * (0.5 * (_nb_i[1] + _nb_i[3]) - 0.5 * (by1 + by2))
                        _next_line_dx_indent = float(bx1 - _nb_x1_adj)
                    break

            min_real_indent_px = max(min_indent * 0.55, col_width * 0.020, 14.0)
            # Đoạn văn đánh số điều/khoản (vd "1. Cơ quan hải quan...", "2. Công chức hải quan..." trên công văn job10)
            # có dòng 1 thụt đầu dòng vật lý rõ rệt so với dòng 2 trả về lề trái -> PHẢI nhận isIndented = True!
            _num_para_phys_indented = (
                is_bullet_or_num
                and not is_peer_row
                and not is_right_half_block
                and not is_top_right_letterhead
                and not is_centered
                and (bx2 - bx1) >= width * 0.50
                and bx2 >= (_line_dom_right - col_width * 0.14)
                and not normalized_text.rstrip().endswith((".", "!", "?", ":"))
                and _next_line_dx_indent >= max(16.0, col_width * 0.022)
                and local_diff_left >= max(16.0, col_width * 0.022)
                and diff_from_left <= max_indent
            )
            geom_indented = (
                not is_peer_row
                and not is_right_half_block
                and not is_top_right_letterhead
                and not is_centered
                and not is_form_label
                and (not is_bullet_or_num or _num_para_phys_indented)
                and (local_diff_left >= min_real_indent_px)
                and (diff_from_left <= max_indent)
            )
            strong_geom_indent = (
                _num_para_phys_indented
                or (
                    geom_indented
                    and (
                        (_next_line_dx_indent >= max(14.0, col_width * 0.019) and bx2 >= _line_dom_right - col_width * 0.22)
                        or (local_diff_left >= max(20.0, col_width * 0.028) and _next_line_dx_indent >= 10.0)
                    )
                )
            )
            if (
                strong_geom_indent
                or (
                    ai_indent_cls == 1
                    and ai_indent_prob >= 0.60
                    and local_diff_left >= min_real_indent_px
                    and ai_indent_pt >= 10.0
                    and not is_peer_row
                    and not is_right_half_block
                    and not is_top_right_letterhead
                    and not is_centered
                    and not is_form_label
                    and not is_bullet_or_num
                )
            ):
                is_indented = True
            elif ai_indent_cls in (0, 2, 3, 4) and ai_indent_prob >= 0.78 and not geom_indented:
                is_indented = False
            else:
                is_indented = geom_indented

            # Tính giá trị độ thụt đầu dòng thực tế (pt) tỉ lệ chính xác trên khổ giấy A4
            computed_indent_pt = 0.0
            if is_indented:
                _eff_indent_px = max(local_diff_left, _next_line_dx_indent)
                if ai_indent_cls == 1 and 14.0 <= ai_indent_pt <= 52.0:
                    computed_indent_pt = round(ai_indent_pt, 1)
                else:
                    computed_indent_pt = round(float(np.clip((max(0.0, _eff_indent_px) / col_width) * 460.0, 16.0, 44.0)), 1)

            computed_left_indent_pt = 0.0
            if is_top_right_letterhead:
                if ai_indent_cls == 3 and 120.0 <= ai_indent_pt <= 290.0:
                    computed_left_indent_pt = round(ai_indent_pt, 1)
                else:
                    computed_left_indent_pt = round(float(np.clip(((bx1 - dominant_left) / col_width) * 460.0, 140.0, 280.0)), 1)

            # Phân loại chính xác cấp độ Tiêu đề (Heading Levels 0, 1, 2, 3) & Đề mục nghiêng
            is_level3_heading = bool(re.match(r"^\d+\.\d+\.\d+\.?\s*\S+", normalized_text))
            is_level2_heading = (not is_level3_heading) and bool(re.match(r"^\d+\.\d+\.?\s*\S+", normalized_text))
            is_level1_heading = (not is_level2_heading and not is_level3_heading) and bool(
                re.match(r"^(\d+|[IVX]+)\.\s*[A-ZĐÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ]{2,}", normalized_text)
            )
            is_sec_heading = is_level1_heading or is_level2_heading or is_level3_heading

            # Tuyệt đối không biến dòng sát lề trái / bullet / dòng có lề phải sát mép phải thành tiêu đề chính
            allows_title_kw = (
                not is_peer_row
                and not is_right_half_block
                and not is_bullet_or_num
                and not is_form_label
                and (is_centered or (not near_left_margin and (is_uppercase or by1 < height * 0.40)))
            )
            is_main_title = (
                is_chapter_prefix
                or (
                    allows_title_kw
                    and any(kw in upper_txt for kw in _TITLE_KEYWORDS)
                    and (is_centered or is_uppercase or b_width < col_width * 0.72)
                )
                or (
                    not is_peer_row
                    and not is_right_half_block
                    and not is_form_label
                    and not is_bullet_or_num
                    and is_uppercase
                    and not is_sec_heading
                    and by1 < height * 0.35
                    and (is_centered or abs(b_center - col_center) <= col_width * 0.08)
                )
            )

            is_admin_header = (
                is_top_admin_pair
                or any(kw in upper_txt for kw in ["CỘNG HÒA XÃ HỘI", "ĐỘC LẬP - TỰ DO"])
                or bool(re.search(r"độc\s+lập\s*[-–—]\s*tự\s+d[oọôơ]", lower_txt))
                or bool(re.match(r"^PHẦN\s+(?:THỨ\s+)?(?:\d+|[IVX]+)\b", upper_txt))
                or is_main_title
            )

            # Đề mục con in nghiêng đứng riêng một dòng
            is_sub_italic_header = (
                not is_peer_row
                and bool(
                    re.match(
                        r"^(?:[-+•]\s*)?(?:Về\s+[^:]{2,48}:?|Thứ\s+(?:nhất|hai|ba|tư)[,.]\s+[^.:]{2,65}:?)$",
                        normalized_text,
                        re.IGNORECASE,
                    )
                )
                and b_width < col_width * 0.82
            )

            is_mid_centered_heading = (
                is_centered
                and not is_right_half_block
                and not is_bullet_or_num
                and not is_form_label
                and not _is_caption_or_note
                and not _is_sig_or_date_line
                and not _just_below_fig
                and not _next_same_left_verse
                and by1 >= height * 0.10
                and (
                    is_uppercase
                    or "hỡi đồng bào" in lower_txt
                    or (typo.get("bold", False) and not typo.get("italic", False) and len(normalized_text) <= 45)
                )
            )

            if is_right_half_block or is_form_label or is_bullet_or_num or is_top_admin_pair:
                block_type = "paragraph"
            elif is_admin_header or is_mid_centered_heading or is_sec_heading:
                block_type = "heading"
            else:
                block_type = "paragraph"

            # Ước lượng cỡ chữ tỷ lệ thực
            line_h = float(by2 - by1)
            ratio_h = line_h / max(12.0, median_body_h)
            body_pt = 13.0
            pixel_pt = round(min(24.0, max(10.0, body_pt * (ratio_h ** 0.88))) * 2.0) / 2.0
            ai_pt = float(typo.get("fontSizePt", pixel_pt))

            if is_page_num:
                estimated_pt = 11.5
            elif is_top_admin_pair:
                estimated_pt = 13.0
            elif block_type == "heading" or (ratio_h >= 1.55 and not is_right_half_block and not is_form_label and not is_bullet_or_num):
                estimated_pt = round(min(24.0, max(13.5, 0.72 * pixel_pt + 0.28 * ai_pt)) * 2.0) / 2.0
            elif ratio_h <= 0.68 and b_width < col_width * 0.55:
                estimated_pt = round(max(10.0, min(12.0, pixel_pt)) * 2.0) / 2.0
            else:
                estimated_pt = body_pt

            # Giữ phân cấp tối thiểu cho tiêu đề mục rõ ràng
            if block_type == "heading":
                if is_main_title or is_mid_centered_heading:
                    estimated_pt = max(estimated_pt, 15.5 if (is_chapter_prefix or is_mid_centered_heading) else 16.0)
                elif is_level1_heading:
                    estimated_pt = max(estimated_pt, 14.5)
                elif is_level2_heading:
                    estimated_pt = max(estimated_pt, 14.0)
                elif is_level3_heading:
                    estimated_pt = max(estimated_pt, 13.5)

            line_font_family = typo.get("fontFamily", page_font_family)
            if b_width < col_width * 0.28:
                line_font_family = page_font_family

            style_meta = {
                "fontFamily": line_font_family,
                "fontSizePt": estimated_pt,
                "isIndented": False,
            }

            if is_page_num:
                style_meta["textAlign"] = "center"
                style_meta["bold"] = False
            elif is_top_admin_pair:
                style_meta["textAlign"] = "center"
                style_meta["bold"] = is_uppercase or ("cộng hòa" in lower_txt) or ("độc lập" in lower_txt) or typo.get("bold", False)
                if ("độc lập" in lower_txt and "hạnh phúc" in lower_txt) or has_ul:
                    style_meta["underline"] = True
            elif is_top_right_letterhead:
                style_meta["textAlign"] = "left"
                style_meta["isIndented"] = False
                style_meta["layoutZone"] = "header_right"
                if computed_left_indent_pt > 0.0:
                    style_meta["leftIndentPt"] = computed_left_indent_pt
                if is_uppercase or typo.get("bold", False):
                    style_meta["bold"] = True
            elif is_right_half_block:
                style_meta["textAlign"] = "right"
                style_meta["isIndented"] = False
                if is_uppercase or typo.get("bold", False):
                    style_meta["bold"] = True
                if any(k in lower_txt for k in ["ngày ", "tháng ", "năm "]) or typo.get("italic", False):
                    style_meta["italic"] = True
            elif is_form_label or is_bullet_or_num or is_peer_row:
                style_meta["textAlign"] = "left"
                if _num_para_phys_indented and is_indented:
                    style_meta["isIndented"] = True
                    if computed_indent_pt > 0.0:
                        style_meta["indentPt"] = computed_indent_pt
                else:
                    style_meta["isIndented"] = False
                if (is_uppercase and not is_form_label) or normalized_text.startswith("Điều ") or typo.get("bold", False):
                    style_meta["bold"] = True
                if typo.get("italic", False):
                    style_meta["italic"] = True
            elif block_type == "heading" or is_centered or is_admin_header:
                style_meta["textAlign"] = "center" if (is_centered or is_admin_header or is_chapter_prefix or is_main_title or is_mid_centered_heading) else "left"
                if (block_type == "heading" or is_admin_header or is_uppercase or typo.get("bold", False)) and not _is_caption_or_note and not _is_sig_or_date_line:
                    style_meta["bold"] = True
                if is_level3_heading or (typo.get("italic", False) and not is_main_title and not is_level1_heading):
                    style_meta["italic"] = True
                if is_indented and style_meta["textAlign"] != "center":
                    style_meta["isIndented"] = True
                    if computed_indent_pt > 0.0:
                        style_meta["indentPt"] = computed_indent_pt
                if ("độc lập" in lower_txt and "hạnh phúc" in lower_txt) or has_ul:
                    style_meta["underline"] = True
            elif is_sub_italic_header:
                style_meta["textAlign"] = "left"
                style_meta["italic"] = True
                style_meta["isIndented"] = True
                style_meta["indentPt"] = computed_indent_pt if computed_indent_pt > 0.0 else 28.0
            elif ("nhà xuất bản" in lower_txt and not near_left_margin and len(normalized_text) <= 45) or (
                _is_sig_or_date_line and bx1 > width * 0.42 and right_gap <= col_width * 0.24
            ):
                style_meta["textAlign"] = "right" if (bx2 > dominant_right - 75 or bx1 > width * 0.48) else "center"
                if "nhà xuất bản" in lower_txt and not near_left_margin:
                    style_meta["bold"] = True
                elif typo.get("italic", False) or _is_sig_or_date_line:
                    style_meta["italic"] = True
            else:
                # Tuyệt đối KHÔNG gán "justify" cho từng dòng đơn lẻ (chỉ nâng lên justify sau khi gộp >= 2 dòng văn xuôi)!
                style_meta["textAlign"] = "left"
                if is_indented:
                    style_meta["isIndented"] = True
                    if computed_indent_pt > 0.0:
                        style_meta["indentPt"] = computed_indent_pt
                # Wave 18: CHỈ gán leftIndentPt (thụt cả khối) khi KHÔNG phải là dòng đầu đoạn văn bình thường (`not is_indented`
                # và KHÔNG có dòng liền sau quay về lề trái!) — tránh đẩy cả đoạn văn thụt lệch không đều như s2/s3/s4!
                _next_returns_left = False
                for _kn_i in range(idx_b + 1, min(n_raw, idx_b + 3)):
                    if _kn_i in consumed_box_indices:
                        continue
                    _nbb = raw_boxes[_kn_i]["bbox"]
                    if (_nbb[1] - by2) <= median_body_h * 1.15 and (_nbb[0] < bx1 - 18.0):
                        _next_returns_left = True
                    break
                if (
                    diff_from_left >= max(28.0, col_width * 0.052)
                    and not is_peer_row
                    and not is_indented
                    and not _next_returns_left
                ):
                    style_meta["leftIndentPt"] = round(float(np.clip((diff_from_left / float(max(1.0, col_width))) * 430.0, 14.0, 260.0)), 1)
                if (is_uppercase or normalized_text.startswith("Điều ") or typo.get("bold", False)) and not (
                    typo.get("italic", False) and not is_uppercase and not normalized_text.startswith("Điều ") and sw_r < median_page_sw * 1.18
                ):
                    style_meta["bold"] = True
                if typo.get("italic", False):
                    style_meta["italic"] = True
                if has_ul:
                    style_meta["underline"] = True

            if has_ul and not is_page_num:
                style_meta["underline"] = True

            # Phân tích in đậm / in nghiêng / gạch chân nội tuyến (inline sub-line spans) từ các cửa sổ Native-Height
            def _wrap_inline_style(span_txt: str, ib: bool, ii: bool, iu: bool) -> str:
                s_clean = span_txt.strip()
                if not s_clean or ("**" in s_clean) or ("<u>" in s_clean):
                    return span_txt
                lead_ws = span_txt[: len(span_txt) - len(span_txt.lstrip())]
                trail_ws = span_txt[len(span_txt.rstrip()) :]
                core = s_clean
                if ib and ii:
                    core = f"***{core}***"
                elif ib:
                    core = f"**{core}**"
                elif ii:
                    core = f"*{core}*"
                if iu:
                    core = f"<u>{core}</u>"
                return f"{lead_ws}{core}{trail_ws}"

            if (
                block_type == "paragraph"
                and "*" not in normalized_text
                and "<u>" not in normalized_text
                and self.typo_model is not None
                and torch is not None
            ):
                wb_line = typo.get("win_bold_probs") or []
                wi_line = typo.get("win_italic_probs") or []
                wu_line = typo.get("win_underline_probs") or []
                n_wl = len(wb_line)
                words_line_toks = normalized_text.split()
                if n_wl >= 2 and len(words_line_toks) >= 4:
                    # Chỉ gắn định dạng nội tuyến khi trong cùng 1 dòng có sự phân hóa CỰC RÕ giữa cửa sổ thường vs nổi bật
                    # VÀ đối với **in đậm nội tuyến** PHẢI kiểm chứng thêm chênh lệch độ dày nét mực thật trên ảnh (tránh gắn **bold** giả trên đoạn chữ thường đều nhau như N1!)
                    win_sw_ratios = []
                    try:
                        line_g_il = gray_full[max(0, by1):min(height, by2), max(0, bx1):min(width, bx2)]
                        lh_il, lw_il = line_g_il.shape[:2]
                        if lh_il >= 10 and lw_il >= n_wl * 24:
                            seg_w_il = lw_il // n_wl
                            for wi_s in range(n_wl):
                                sub_il = line_g_il[:, wi_s * seg_w_il : (wi_s + 1) * seg_w_il]
                                p85_il = float(np.percentile(sub_il, 85))
                                bw_il = (sub_il < max(45.0, p85_il - 26.0)).astype(np.uint8)
                                ink_px_il = float(bw_il.sum())
                                edges_il = float(cv2.Canny(bw_il * 255, 50, 150).sum()) / 255.0
                                win_sw_ratios.append(ink_px_il / max(1.0, edges_il))
                    except Exception:
                        win_sw_ratios = []
                    min_sw_il = min(win_sw_ratios) if len(win_sw_ratios) == n_wl else 0.0
                    win_flags = []
                    for w_idx in range(n_wl):
                        sw_ok_b = (min_sw_il <= 0.0) or (win_sw_ratios[w_idx] >= min_sw_il * 1.16)
                        fb = (not style_meta.get("bold")) and (wb_line[w_idx] >= 0.90) and (min(wb_line) <= 0.22) and sw_ok_b
                        fi = (not style_meta.get("italic")) and (wi_line[w_idx] >= 0.90) and (min(wi_line) <= 0.20)
                        fu = (not style_meta.get("underline")) and (wu_line[w_idx] >= 0.82) and (min(wu_line) <= 0.28)
                        win_flags.append((fb, fi, fu))
                    if any(any(fl) for fl in win_flags) and not all(fl == win_flags[0] for fl in win_flags):
                        n_words_l = len(words_line_toks)
                        # Ánh xạ mỗi từ sang cửa sổ gần nhất theo tỉ lệ chiều dài ký tự tích lũy
                        tot_chars_l = max(1, sum(len(wt) + 1 for wt in words_line_toks))
                        word_flags = []
                        cum_c = 0
                        for wt in words_line_toks:
                            center_ratio = (cum_c + len(wt) * 0.5) / float(tot_chars_l)
                            w_i = min(n_wl - 1, max(0, int(round(center_ratio * (n_wl - 1)))))
                            word_flags.append(win_flags[w_i])
                            cum_c += len(wt) + 1
                        # Làm mượt ranh giới chuyển định dạng về đúng dấu câu kết câu (., :, ;) nếu cách <= 2 từ
                        for wi_k in range(1, n_words_l):
                            if word_flags[wi_k] != word_flags[wi_k - 1]:
                                for shift_k in (-1, 1, -2, 2):
                                    cand_k = wi_k + shift_k
                                    if 1 <= cand_k < n_words_l and words_line_toks[cand_k - 1].endswith((".", ":", ";")):
                                        fill_fl = word_flags[wi_k - 1] if cand_k > wi_k else word_flags[wi_k]
                                        lo_s, hi_s = min(wi_k, cand_k), max(wi_k, cand_k)
                                        for f_i in range(lo_s, hi_s):
                                            word_flags[f_i] = fill_fl
                                        break
                        # Gom các từ liên tiếp cùng định dạng thành các span sạch
                        rebuilt_spans = []
                        cur_fl = word_flags[0]
                        cur_ws = [words_line_toks[0]]
                        for wt, fl in zip(words_line_toks[1:], word_flags[1:]):
                            if fl == cur_fl:
                                cur_ws.append(wt)
                            else:
                                seg_str = " ".join(cur_ws)
                                rebuilt_spans.append(_wrap_inline_style(seg_str, cur_fl[0], cur_fl[1], cur_fl[2]) if any(cur_fl) else seg_str)
                                cur_fl = fl
                                cur_ws = [wt]
                        seg_str = " ".join(cur_ws)
                        rebuilt_spans.append(_wrap_inline_style(seg_str, cur_fl[0], cur_fl[1], cur_fl[2]) if any(cur_fl) else seg_str)
                        normalized_text = " ".join(rebuilt_spans)

            # Phân tích cụm mở đầu (vd "Một là,", "Địa chỉ:") khi dòng vẫn chưa có inline tag
            if (
                block_type == "paragraph"
                and not style_meta.get("bold")
                and not style_meta.get("italic")
                and "*" not in normalized_text
                and "<u>" not in normalized_text
                and self.typo_model is not None
                and torch is not None
            ):
                sep_match = re.match(r"^([^:,.\n]{3,68}[:,])(\s+\S+.*)$", normalized_text)
                if sep_match:
                    prefix_str = sep_match.group(1)
                    rest_str = sep_match.group(2)
                    frac = len(prefix_str) / float(max(1, len(normalized_text)))
                    if 0.08 <= frac <= 0.62 and (bx2 - bx1) >= 120:
                        split_x = bx1 + int(round((bx2 - bx1) * frac))
                        crop_l = gray_full[max(0, by1 - 2):min(height, by2 + 4), max(0, bx1):min(width, split_x)]
                        crop_r = gray_full[max(0, by1 - 2):min(height, by2 + 4), max(0, split_x):min(width, bx2)]
                        if crop_l.size > 0 and crop_r.size > 0 and crop_l.shape[1] >= 18 and crop_r.shape[1] >= 24:
                            try:
                                from training.train_typography_real_fonts import preprocess_crop_for_typo

                                t_l = preprocess_crop_for_typo(crop_l, window_pos=0.5).astype(np.float32) / 255.0
                                t_r = preprocess_crop_for_typo(crop_r, window_pos=0.5).astype(np.float32) / 255.0
                                sub_t = torch.from_numpy(np.stack([t_l, t_r], axis=0)).unsqueeze(1).to(self.typo_device)
                                with torch.inference_mode():
                                    out_sub = self.typo_model(sub_t)
                                    pb_s, pi_s = out_sub[0], out_sub[1]
                                    pb_l, pb_r = torch.softmax(pb_s, dim=1)[:, 1].cpu().tolist()
                                    pi_l, pi_r = torch.softmax(pi_s, dim=1)[:, 1].cpu().tolist()
                                sw_l, sl_l, _ = _measure_crop_stroke_and_slant(crop_l)
                                sw_r_sub, sl_r, _ = _measure_crop_stroke_and_slant(crop_r)
                                prefix_is_bold = (
                                    (pb_l >= 0.70 and (pb_l - pb_r) >= 0.22)
                                    or (pb_l >= 0.55 and sw_l >= sw_r_sub * 1.14)
                                )
                                prefix_is_italic = (
                                    (pi_l >= 0.70 and (pi_l - pi_r) >= 0.22)
                                    or (pi_l >= 0.55 and (sl_l - sl_r) >= 3.5)
                                )
                                if prefix_is_bold and prefix_is_italic:
                                    normalized_text = f"***{prefix_str}***{rest_str}"
                                elif prefix_is_bold:
                                    normalized_text = f"**{prefix_str}**{rest_str}"
                                elif prefix_is_italic:
                                    normalized_text = f"*{prefix_str}*{rest_str}"
                            except Exception:
                                pass

            _bullet_is_wrapped_start = (
                is_bullet_or_num
                and (bx2 - bx1) >= width * 0.56
                and bx2 >= (_line_dom_right - col_width * 0.08)
                and not normalized_text.rstrip().endswith((".", "!", "?", ":"))
            )
            standalone_flag = bool(
                is_sub_italic_header
                or is_page_num
                or is_chapter_prefix
                or is_peer_row
                or is_right_half_block
                or is_top_right_letterhead
                or (by1 < height * 0.10 and is_centered)
                or is_mid_centered_heading
                or is_form_label
                or (is_bullet_or_num and not _bullet_is_wrapped_start)
            )

            line_items.append({
                "type": block_type,
                "bbox": [bx1, by1, bx2, by2],
                "text": normalized_text,
                "confidence": float(b["confidence"]),
                "style": style_meta,
                "is_indented": is_indented,
                "standalone_line": standalone_flag,
                "y_norm": cur_y_norm,
                "is_peer_row": is_peer_row,
            })

        if detected_tables:
            line_items.extend(detected_tables)
        if detected_logos:
            line_items.extend(detected_logos)
        if detected_dividers:
            line_items.extend(detected_dividers)
        if detected_tables or detected_logos or detected_dividers:
            line_items.sort(key=lambda it: (it.get("y_norm", it["bbox"][1]), it["bbox"][0]))

        # Gộp các dòng liên tiếp thuộc cùng một đoạn văn hoặc tiêu đề dài bị tràn dòng
        blocks = []
        new_para_prefix = re.compile(
            r"^(?:(?:[-–—+•]\s*\S|\*[ \t]+\S)|(?:\d{1,3}[\.\)]|[a-dA-D][\.\)])\s+\S|"
            r"(?:Chương\s+\d+|Một là|Hai là|Ba là|Bốn là|Năm là|Thứ nhất|Thứ hai|"
            r"Về kinh tế|Về chính trị|Về văn hóa|Về xã hội|Như vậy,|Từ thực tiễn|"
            r"Ông\s*/?\s*bà[:.,\s]|Họ\s+và\s+tên\s*:|Số\s+CCC[D:]?|Sinh\s+ngày\s*:|Ngày\s+sinh\s*:|"
            r"Giới\s+tính\s*:|Lớp\s*:|Thuộc\s+khoa\s*:|Trình\s+độ|Khóa\s+học\s*:|Hình\s+thức|Địa\s+chỉ|Ghi\s+chú\s*:))",
            re.IGNORECASE,
        )
        same_row_max_gap = max(1.8 * median_body_h, float(width) * 0.045)

        # Ước lượng khoảng cách dòng nội đoạn tiêu chuẩn (page_med_line_gap) của chính trang này
        # để phân biệt chuẩn xác xuống dòng bình thường trong đoạn vs ngắt đoạn mới có khoảng trống dọc lớn hơn!
        _in_para_gaps = []
        for _gi in range(1, len(line_items)):
            _it_a, _it_b = line_items[_gi - 1], line_items[_gi]
            if _it_a.get("type") == "paragraph" and _it_b.get("type") == "paragraph" and "tableData" not in _it_a and "tableData" not in _it_b:
                _dg = min(
                    _it_b["bbox"][1] - _it_a["bbox"][3],
                    float(_it_b.get("y_norm", 0.5 * (_it_b["bbox"][1] + _it_b["bbox"][3])))
                    - float(_it_a.get("y_norm", 0.5 * (_it_a["bbox"][1] + _it_a["bbox"][3])))
                    - median_body_h,
                )
                if -median_body_h * 0.25 <= _dg <= median_body_h * 0.70:
                    _in_para_gaps.append(float(max(0.0, _dg)))
        page_med_line_gap = float(np.median(_in_para_gaps)) if len(_in_para_gaps) >= 3 else float(median_body_h * 0.35)
        max_same_para_gap = max(median_body_h * 0.85, min(median_body_h * 1.02, page_med_line_gap * 1.65 + 6.0))

        for item in line_items:
            if not blocks:
                blk = {
                    "id": f"b-1-{uuid.uuid4().hex[:6]}",
                    "type": item["type"],
                    "order": 1,
                    "bbox": list(item["bbox"]),
                    "text": item["text"],
                    "confidence": round(item["confidence"], 3),
                    "style": dict(item["style"]),
                    "_standalone": item.get("standalone_line", False),
                    "_is_peer_row": item.get("is_peer_row", False),
                    "_last_y_norm": float(item.get("y_norm", 0.5 * (item["bbox"][1] + item["bbox"][3]))),
                    "_last_bbox": list(item["bbox"]),
                    "_b_votes": [1 if item["style"].get("bold") else 0],
                    "_i_votes": [1 if item["style"].get("italic") else 0],
                    "_u_votes": [1 if item["style"].get("underline") else 0],
                    "_line_entries": [(
                        item["text"],
                        bool(item["style"].get("bold")),
                        bool(item["style"].get("italic")),
                        bool(item["style"].get("underline")),
                    )],
                    "_sizes": [float(item["style"].get("fontSizePt", 13.0))],
                }
                if "tableData" in item:
                    blk["tableData"] = item["tableData"]
                if "imageDataUrl" in item:
                    blk["imageDataUrl"] = item["imageDataUrl"]
                blocks.append(blk)
                continue

            prev = blocks[-1]
            px1, py1, px2, py2 = prev["bbox"]
            lpx1, lpy1, lpx2, lpy2 = prev.get("_last_bbox", prev["bbox"])
            cx1, cy1, cx2, cy2 = item["bbox"]
            cur_yn = float(item.get("y_norm", 0.5 * (cy1 + cy2)))
            prev_yn = float(prev.get("_last_y_norm", 0.5 * (lpy1 + lpy2)))
            v_gap = min(cy1 - lpy2, (cur_yn - prev_yn) - median_body_h)
            # Dùng lề phải thực của đoạn văn xuôi toàn trang (tối thiểu 80% bề rộng trang và độ rộng dòng >= 58% trang)
            # để các câu thơ dài / dòng ngắn / mục liệt kê KHÔNG BAO GIỜ bị nhầm là chạm lề phải rồi dính liền mất xuống dòng!
            prose_right_margin = max(float(_right_margin_at(0.5 * (lpy1 + lpy2))), float(width) * 0.80)
            prev_reached_right = (lpx2 >= (prose_right_margin - col_width * 0.075)) and ((lpx2 - lpx1) >= width * 0.56)

            # 1. Chỉ gộp mảnh cùng hàng ngang khi khoảng cách X hẹp hơn khe cột và không phải ô độc lập / biểu mẫu
            v_ov_row = min(lpy2, cy2) - max(lpy1, cy1)
            min_h_row = max(1.0, float(min(lpy2 - lpy1, cy2 - cy1)))
            same_row_cont = (
                not prev.get("_standalone", False)
                and not item.get("standalone_line", False)
                and not prev.get("_is_peer_row", False)
                and not item.get("is_peer_row", False)
                and (v_ov_row >= 0.50 * min_h_row or abs(cur_yn - prev_yn) < median_body_h * 0.42)
                and cx1 >= lpx2 - 25
                and (cx1 - lpx2) <= same_row_max_gap
                and "tableData" not in prev
                and "tableData" not in item
            )
            if same_row_cont:
                prev["text"] = f"{prev['text']} {item['text']}"
                prev["bbox"] = [min(px1, cx1), min(py1, cy1), max(px2, cx2), max(py2, cy2)]
                prev["confidence"] = round((prev["confidence"] + item["confidence"]) / 2.0, 3)
                prev["_last_y_norm"] = 0.5 * (prev_yn + cur_yn)
                prev["_last_bbox"] = [min(lpx1, cx1), min(lpy1, cy1), max(lpx2, cx2), max(lpy2, cy2)]
                continue

            # 2. Phân tích gộp tiêu đề nhiều dòng & gộp đoạn văn bằng mạng nơ-ron DocumentStructureGroupingNet
            prev_w_hd = max(1.0, float(lpx2 - lpx1))
            cur_w_hd = max(1.0, float(cx2 - cx1))
            prev_h_hd = max(1.0, float(lpy2 - lpy1))
            cur_h_hd = max(1.0, float(cy2 - cy1))
            cur_pt_hd = float(item["style"].get("fontSizePt", 14.0))
            prev_pt_hd = float(prev["style"].get("fontSizePt", 14.0))
            cur_is_standalone_doc_title = any(kw in item["text"].upper() for kw in _STANDALONE_TITLE_WORDS) and cur_w_hd < prev_w_hd * 0.65

            ai_pair_cls = -1
            ai_pair_prob = 0.0
            if (
                getattr(self, "grouping_model", None) is not None
                and torch is not None
                and "tableData" not in prev
                and "tableData" not in item
                and not prev.get("_is_peer_row", False)
                and not item.get("is_peer_row", False)
            ):
                try:
                    from training.train_layout_grouping_ai import extract_pair_features
                    feat_vec = extract_pair_features(
                        {
                            "last_bbox": prev.get("_last_bbox", prev["bbox"]),
                            "type": prev["type"],
                            "text": prev["text"],
                            "style": prev["style"],
                        },
                        item,
                        dominant_left=_left_margin_at(0.5 * (cy1 + cy2)),
                        dominant_right=_right_margin_at(0.5 * (cy1 + cy2)),
                        median_body_h=median_body_h,
                    )
                    with torch.inference_mode():
                        g_logits = self.grouping_model(torch.from_numpy(feat_vec).unsqueeze(0).to(self.typo_device))
                        g_probs = torch.softmax(g_logits, dim=1)[0].cpu().numpy()
                        ai_pair_cls = int(np.argmax(g_probs))
                        ai_pair_prob = float(g_probs[ai_pair_cls])
                except Exception:
                    ai_pair_cls = -1

            is_wrapped_heading_cont = False
            if (
                prev["type"] == "heading"
                and not prev.get("_standalone", False)
                and not item.get("standalone_line", False)
                and not prev.get("_is_peer_row", False)
                and not item.get("is_peer_row", False)
                and "tableData" not in item
                and v_gap <= median_body_h * 0.95
                and not bool(new_para_prefix.match(item["text"]))
                and not cur_is_standalone_doc_title
                and abs(prev_h_hd - cur_h_hd) <= 0.35 * max(prev_h_hd, cur_h_hd)
            ):
                if ai_pair_cls == 2 and ai_pair_prob >= 0.72:
                    is_wrapped_heading_cont = True
                elif (
                    item["type"] == "heading"
                    and abs(prev_pt_hd - cur_pt_hd) < 1.0
                    and prev["text"].isupper()
                    and item["text"].isupper()
                    and prev["style"].get("textAlign") == "center"
                    and min(prev_w_hd, cur_w_hd) >= 0.45 * max(prev_w_hd, cur_w_hd)
                ):
                    is_wrapped_heading_cont = True
                elif (
                    prev_reached_right
                    and not item["is_indented"]
                    and (cx2 - cx1) < col_width * 0.65
                    and not prev["text"].endswith((".", ":"))
                    and (item["type"] == "heading" or (prev["text"].isupper() and item["text"].isupper() and item["style"].get("bold")))
                ):
                    is_wrapped_heading_cont = True

            if is_wrapped_heading_cont:
                prev["text"] = f"{prev['text']} {item['text']}"
                prev["bbox"] = [min(px1, cx1), min(py1, cy1), max(px2, cx2), max(py2, cy2)]
                prev["confidence"] = round((prev["confidence"] + item["confidence"]) / 2.0, 3)
                prev["_last_y_norm"] = cur_yn
                prev["_last_bbox"] = list(item["bbox"])
                continue

            prev_clean_lead = prev["text"].lstrip(" \t\"'“‘(*-_")
            cur_clean_lead = item["text"].lstrip(" \t\"'“‘(*-_")
            both_start_upper = bool(prev_clean_lead and prev_clean_lead[0].isupper()) and bool(cur_clean_lead and cur_clean_lead[0].isupper())
            cur_starts_lower = bool(cur_clean_lead and cur_clean_lead[0].islower())
            _cur_is_real_new_prefix = bool(new_para_prefix.match(item["text"])) and not bool(re.match(r"^\d\.\s+[a-zà-ỹ]", item["text"]))
            # Dấu hai chấm `:` cuối dòng văn xuôi chạm sát lề phải mà dòng kế bắt đầu CHỮ THƯỜNG sát lề trái
            # (vd job8: "...niềm vui và nỗi buồn:" -> "khi hân hoan...") là câu văn liền mạch, KHÔNG tách đoạn!
            _colon_mid_prose = (
                prev["text"].rstrip().endswith(":")
                and prev_reached_right
                and cur_starts_lower
                and not item["is_indented"]
                and not _cur_is_real_new_prefix
            )
            prev_ends_hard_break = (
                prev["text"].rstrip().endswith(("?", "!", "…", "..."))
                or (prev["text"].rstrip().endswith(":") and not _colon_mid_prose)
            )
            prev_short_line = (lpx2 - lpx1) < max(col_width * 0.68, width * 0.56) and not prev_reached_right
            # Phát hiện cặp câu thơ tiếng Việt:
            #  (a) dòng trước không chạm lề phải văn xuôi + cả 2 dòng đều mở đầu bằng chữ in hoa, HOẶC
            #  (b) cả 2 dòng cùng căn lề thơ lùi sâu (lpx1 >= 19% trang, |cx1 - lpx1| <= 2.2% trang), dòng trước không kết thúc bằng dấu chấm câu, và cả 2 dòng mở đầu bằng chữ in hoa!
            prev_bold = bool(prev["style"].get("bold"))
            cur_bold = bool(item["style"].get("bold"))
            prev_italic = bool(prev["style"].get("italic"))
            cur_italic = bool(item["style"].get("italic"))
            # Wave 18: PHÂN BIỆT RẠCH RÒI Dòng 1 thụt đầu dòng của ĐOẠN VĂN XUÔI (`prev_reached_right` & dòng 2 quay về lề trái
            # HOẶC dòng 2 bắt đầu chữ thường tiếp nối câu như "Tôi | dám cam đoan...", "...phẩm giá và | sự đa năng...",
            # "1. ...học sinh | thanh lịch...") VỚI THƠ LỤC BÁT BẬC THANG (dòng ngắn `not prev_reached_right` & cả 2 dòng viết HOA)!
            _exp_shift_x = _left_slope * (0.5 * (cy1 + cy2) - 0.5 * (lpy1 + lpy2))
            _rel_dx_left = (cx1 - lpx1) - _exp_shift_x
            is_first_line_indent_wrap = (
                prev_reached_right
                and (_rel_dx_left <= -16.0)
                and not prev_ends_hard_break
                and not _cur_is_real_new_prefix
            )
            # Wave 19+: Cấm tách giữa câu đang mở dở (vd "...cách ly (circui" -> "breaker,..." trên job1 hay "...phần cứng cấu" -> "hình sẵn..." trên job2)
            # NHƯNG tuyệt đối KHÔNG gộp 2 câu thơ nghiêng cùng viết HOA đầu dòng (job5)!
            _prev_rstripped = prev["text"].rstrip()
            prev_ends_sentence = _prev_rstripped.endswith((".", "!", "?", ":", "…", "”", '"'))
            _looks_like_italic_verse = (
                both_start_upper
                and prev_italic
                and cur_italic
                and ((lpx1 - _left_margin_at(0.5 * (lpy1 + lpy2))) >= width * 0.10 or lpx1 >= width * 0.18)
            )
            prev_mid_sentence_open = (
                prev_reached_right
                and not prev_ends_sentence
                and not prev_ends_hard_break
                and not item["is_indented"]
                and not _cur_is_real_new_prefix
                and not _looks_like_italic_verse
                and v_gap <= max(max_same_para_gap, median_body_h * 1.05)
            )
            is_lowercase_sentence_cont = (
                cur_starts_lower
                and prev_reached_right
                and not prev_ends_hard_break
                and not item["is_indented"]
                and not _cur_is_real_new_prefix
                and v_gap <= max(max_same_para_gap, median_body_h * 1.05)
            )
            staggered_indent_jump = abs(_rel_dx_left) >= max(28.0, col_width * 0.045)
            shared_verse_indent = (
                ((lpx1 - _left_margin_at(0.5 * (lpy1 + lpy2))) >= width * 0.10 or lpx1 >= width * 0.18)
                and abs(_rel_dx_left) <= max(24.0, width * 0.032)
                and (prev_italic and cur_italic)
                and both_start_upper
            )
            is_poem_or_verse_pair = (
                not is_first_line_indent_wrap
                and not is_lowercase_sentence_cont
                and not prev_mid_sentence_open
                and (
                    (both_start_upper and ((not prev_reached_right) or shared_verse_indent))
                    or (staggered_indent_jump and (not prev_reached_right) and (prev_italic or cur_italic or both_start_upper))
                )
            )
            # Trong đoạn văn xuôi đang chảy liên tục chạm sát lề phải (`prev_reached_right`), một câu trích dẫn in nghiêng hoặc dòng cuối sát lề trái
            # (không thụt đầu dòng, khoảng cách dòng bình thường — vd câu trích Biêlinxki trong đoạn [4] hoặc dòng cuối đoạn [7] trên job8)
            # thuộc CÙNG đoạn văn, KHÔNG tách thành đoạn riêng chỉ vì `prev_italic != cur_italic`!
            _inline_italic_cont_in_prose = (
                prev_reached_right
                and len(prev.get("_line_entries", [])) >= 2
                and not prev_bold
                and not cur_bold
                and not item["is_indented"]
                and not _cur_is_real_new_prefix
                and abs(cx1 - _left_margin_at(0.5 * (cy1 + cy2))) <= max(26.0, col_width * 0.04)
                and v_gap <= max(page_med_line_gap * 1.35 + 5.0, median_body_h * 0.62)
            )
            style_weight_changed = (
                not is_first_line_indent_wrap
                and not is_lowercase_sentence_cont
                and not prev_mid_sentence_open
                and not _inline_italic_cont_in_prose
                and prev["type"] == "paragraph"
                and item["type"] == "paragraph"
                and (
                    (prev_bold and not cur_bold and (prev_short_line or prev_ends_sentence))
                    or (
                        (prev_bold != cur_bold or prev_italic != cur_italic)
                        and (prev_short_line or prev["text"].rstrip().endswith((".", ":", ";", "!", "?", ")")))
                    )
                )
            )
            ai_allows_para_merge = (
                ai_pair_cls == 1
                and ai_pair_prob >= 0.76
                and prev_reached_right
                and prev["type"] == "paragraph"
                and item["type"] == "paragraph"
                and not prev.get("_standalone", False)
                and not item.get("standalone_line", False)
                and not prev.get("_is_peer_row", False)
                and not item.get("is_peer_row", False)
                and not item["is_indented"]
                and not prev_ends_hard_break
                and not prev_short_line
                and not is_poem_or_verse_pair
                and not style_weight_changed
                and not _cur_is_real_new_prefix
                and v_gap <= max_same_para_gap
            )

            # Khoảng cách dòng lớn rõ rệt giữa 2 đoạn (v_gap > max_same_para_gap) thì luôn tách đoạn mới;
            # ngược lại khi dòng trước chưa hết câu và dòng sau viết thường sát lề trái -> tuyệt đối không tách!
            starts_new_para = (
                item["type"] != "paragraph"
                or prev["type"] != "paragraph"
                or prev.get("_standalone", False)
                or item.get("standalone_line", False)
                or prev.get("_is_peer_row", False)
                or item.get("is_peer_row", False)
                or item["is_indented"]
                or prev_ends_hard_break
                or is_poem_or_verse_pair
                or style_weight_changed
                or _cur_is_real_new_prefix
                or (bool(new_para_prefix.match(prev["text"])) and not prev_reached_right and not ai_allows_para_merge)
                or (prev["style"].get("textAlign") in ("center", "right") and not ai_allows_para_merge)
                or item["style"].get("textAlign") in ("center", "right")
                or (not prev_reached_right and not ai_allows_para_merge)
                or v_gap > max_same_para_gap
            )
            if not starts_new_para:
                prev["text"] = f"{prev['text']} {item['text']}"
                prev["bbox"] = [min(px1, cx1), min(py1, cy1), max(px2, cx2), max(py2, cy2)]
                prev["confidence"] = round((prev["confidence"] + item["confidence"]) / 2.0, 3)
                if prev_reached_right or cx2 >= (_right_margin_at(0.5 * (cy1 + cy2)) - col_width * 0.14):
                    prev["style"]["textAlign"] = "justify"
                # Khi dòng 2 quay về lề trái chuẩn của đoạn văn, xóa leftIndentPt để không đẩy lệch cả đoạn (giữ isIndented + indentPt cho dòng đầu!)
                if (cx1 - _left_margin_at(0.5 * (cy1 + cy2))) < max(24.0, col_width * 0.042):
                    prev["style"].pop("leftIndentPt", None)
                prev["_last_y_norm"] = cur_yn
                prev["_last_bbox"] = list(item["bbox"])
                if v_gap > -float(median_body_h) * 0.25:
                    prev.setdefault("_line_gaps", []).append(float(v_gap))
                prev.setdefault("_b_votes", []).append(1 if item["style"].get("bold") else 0)
                prev.setdefault("_i_votes", []).append(1 if item["style"].get("italic") else 0)
                prev.setdefault("_u_votes", []).append(1 if item["style"].get("underline") else 0)
                prev.setdefault("_line_entries", []).append((
                    item["text"],
                    bool(item["style"].get("bold")),
                    bool(item["style"].get("italic")),
                    bool(item["style"].get("underline")),
                ))
                prev.setdefault("_sizes", []).append(float(item["style"].get("fontSizePt", 13.0)))
            else:
                blk = {
                    "id": f"b-{len(blocks) + 1}-{uuid.uuid4().hex[:6]}",
                    "type": item["type"],
                    "order": len(blocks) + 1,
                    "bbox": list(item["bbox"]),
                    "text": item["text"],
                    "confidence": round(item["confidence"], 3),
                    "style": dict(item["style"]),
                    "_standalone": item.get("standalone_line", False),
                    "_is_peer_row": item.get("is_peer_row", False),
                    "_last_y_norm": cur_yn,
                    "_last_bbox": list(item["bbox"]),
                    "_b_votes": [1 if item["style"].get("bold") else 0],
                    "_i_votes": [1 if item["style"].get("italic") else 0],
                    "_u_votes": [1 if item["style"].get("underline") else 0],
                    "_line_entries": [(
                        item["text"],
                        bool(item["style"].get("bold")),
                        bool(item["style"].get("italic")),
                        bool(item["style"].get("underline")),
                    )],
                    "_sizes": [float(item["style"].get("fontSizePt", 13.0))],
                }
                if "tableData" in item:
                    blk["tableData"] = item["tableData"]
                if "imageDataUrl" in item:
                    blk["imageDataUrl"] = item["imageDataUrl"]
                blocks.append(blk)

        for blk in blocks:
            b_votes = blk.pop("_b_votes", [])
            i_votes = blk.pop("_i_votes", [])
            u_votes = blk.pop("_u_votes", [])
            line_entries = blk.pop("_line_entries", [])
            sizes_blk = blk.pop("_sizes", [])
            line_gaps_blk = blk.pop("_line_gaps", [])
            blk.pop("_last_y_norm", None)
            blk.pop("_last_bbox", None)
            blk.pop("_is_peer_row", None)
            if line_gaps_blk and blk.get("type") == "paragraph":
                med_gap_l = float(np.median(line_gaps_blk))
                ls_ratio = round(float(np.clip(1.0 + med_gap_l / float(max(12.0, median_body_h)), 1.05, 2.15)), 2)
                blk["style"]["lineSpacingRatio"] = ls_ratio
            if len(b_votes) >= 2 and blk.get("type") == "paragraph":
                n_lv = float(len(b_votes))
                blk_b = (sum(b_votes) / n_lv) >= 0.72
                blk_i = (sum(i_votes) / n_lv) >= 0.72
                blk_u = (sum(u_votes) / n_lv) >= 0.72 if u_votes else False
                if blk_b:
                    blk["style"]["bold"] = True
                else:
                    blk["style"].pop("bold", None)
                if blk_i:
                    blk["style"]["italic"] = True
                else:
                    blk["style"].pop("italic", None)
                if blk_u:
                    blk["style"]["underline"] = True
                else:
                    blk["style"].pop("underline", None)

                # Wave 18: CHỈ bọc inline **bold** / *italic* cấp dòng khi dòng đó thực sự là một câu/trích dẫn hoàn chỉnh
                # (tránh tuyệt đối nhiễu jitter biến 1 dòng giữa câu thành `*dám cam đoan... đừng bỏ* dở` hay `**động, ... đi** học` như s2/s3!).
                # Định dạng nội tuyến đầu câu kiểu `**Cầu cho vai trò của người phụ nữ:**` đã được giữ nguyên từ bộ tách prefix từng từ!
                has_mixed = (
                    (not blk_b and any(b_votes))
                    or (not blk_i and any(i_votes))
                    or (not blk_u and any(u_votes))
                )
                if has_mixed and line_entries:
                    merged_runs = []
                    for l_idx_e, (l_txt, lb, li, lu) in enumerate(line_entries):
                        s_strip = l_txt.strip()
                        lead_ch = s_strip.lstrip("\"'“‘([")[:1]
                        is_complete_clause = (
                            bool(lead_ch and (lead_ch.isupper() or s_strip.startswith(("\"", "“", "'"))))
                            and s_strip.endswith((".", ":", "!", "?", "\"", "”", ")"))
                        )
                        eff_b = lb and not blk_b and is_complete_clause
                        eff_i = li and not blk_i and is_complete_clause
                        eff_u = lu and not blk_u
                        already_tagged = ("**" in l_txt) or ("<u>" in l_txt) or (l_txt.startswith("*") and l_txt.endswith("*"))
                        sig = (False, False, False) if already_tagged else (eff_b, eff_i, eff_u)
                        if merged_runs and merged_runs[-1][0] == sig and not already_tagged:
                            merged_runs[-1][1].append(l_txt)
                        else:
                            merged_runs.append((sig, [l_txt]))
                    rebuilt_parts = []
                    for (rb, ri, ru), txts_r in merged_runs:
                        chunk_s = " ".join(txts_r).strip()
                        if not chunk_s:
                            continue
                        if rb or ri or ru:
                            core_s = chunk_s
                            if rb and ri:
                                core_s = f"***{core_s}***"
                            elif rb:
                                core_s = f"**{core_s}**"
                            elif ri:
                                core_s = f"*{core_s}*"
                            if ru:
                                core_s = f"<u>{core_s}</u>"
                            rebuilt_parts.append(core_s)
                        else:
                            rebuilt_parts.append(chunk_s)
                    if rebuilt_parts:
                        blk["text"] = " ".join(rebuilt_parts)
            # Chuẩn hóa lại toàn bộ dấu câu & dấu ngoặc kép trên toàn đoạn văn sau khi đã dựng xong blk["text"]
            # (khôi phục mở ngoặc `“` bị đọc thành `!`/`4` khi dấu đóng nằm ở dòng sau, sửa `. <chữ thường>`/`? <chữ thường>` xuyên ranh giới dòng!)
            if blk.get("type") in ("paragraph", "heading") and "tableData" not in blk and isinstance(blk.get("text"), str):
                blk["text"] = finalize_paragraph_punctuation(blk["text"])
            if len(sizes_blk) >= 2 and blk.get("type") == "paragraph":
                med_pt = round(float(np.median(sizes_blk)) * 2.0) / 2.0
                blk["style"]["fontSizePt"] = med_pt
            blk.pop("_standalone", None)

        # Đồng nhất fontFamily chủ đạo trên toàn trang cho các khối văn bản (paragraph)
        page_fonts = [
            b.get("style", {}).get("fontFamily")
            for b in blocks
            if b.get("style", {}).get("fontFamily")
        ]
        if page_fonts:
            from collections import Counter
            dom_font, dom_cnt = Counter(page_fonts).most_common(1)[0]
            if dom_cnt / float(len(page_fonts)) >= 0.55:
                for b in blocks:
                    if b.get("type") == "paragraph" and "style" in b:
                        b["style"]["fontFamily"] = dom_font

        # Chuẩn hóa thứ tự đọc trái→phải trong cùng 1 hàng ngang nhiều cột trước khi đánh số order
        try:
            from export_layout import group_blocks_into_rows
        except ImportError:
            try:
                from worker.export_layout import group_blocks_into_rows
            except ImportError:
                group_blocks_into_rows = None
        if group_blocks_into_rows is not None and len(blocks) > 1:
            _, ordered_rows = group_blocks_into_rows(blocks, width, height)
            flattened_rows = [blk for row in ordered_rows for blk in row]
            if len(flattened_rows) == len(blocks):
                blocks = flattened_rows

        # Bảo toàn chính xác khoảng cách xuống dòng nhiều lần (1, 2, 3..6 dòng trống giữa các khổ thơ / đoạn văn / mục)
        line_pitch_px = max(18.0, median_body_h * 1.38)
        for i_sp in range(1, len(blocks)):
            cur_b = blocks[i_sp]
            prv_b = blocks[i_sp - 1]
            if cur_b.get("type") in ("figure", "image") or prv_b.get("type") in ("figure", "image"):
                continue
            raw_gap_y = float(cur_b["bbox"][1]) - float(prv_b["bbox"][3])
            # Chỉ gắn khoảng cách dòng trống cho các khối không nằm trên cùng 1 hàng ngang
            if raw_gap_y >= median_body_h * 0.82:
                blank_cnt = min(6, max(1, int(round(raw_gap_y / line_pitch_px))))
                cur_b.setdefault("style", {})["blankLinesBefore"] = blank_cnt
                cur_b["style"]["spaceBeforePt"] = round(min(78.0, blank_cnt * 13.0), 1)

        # Bảo đảm bbox & order hợp lệ 100% với LayoutValidator.java của Backend
        for order_idx, blk in enumerate(blocks, start=1):
            blk["order"] = order_idx
            bx1, by1, bx2, by2 = blk["bbox"]
            bx1 = max(0, min(int(round(bx1)), width - 1))
            by1 = max(0, min(int(round(by1)), height - 1))
            bx2 = max(bx1, min(int(round(bx2)), width))
            by2 = max(by1, min(int(round(by2)), height))
            blk["bbox"] = [bx1, by1, bx2, by2]
            blk["confidence"] = round(max(0.0, min(1.0, float(blk.get("confidence", 0.9)))), 3)

        if not blocks:
            # Nếu không tìm thấy chữ nào
            blocks.append({
                "id": f"b-1-{uuid.uuid4().hex[:6]}",
                "type": "paragraph",
                "order": 1,
                "bbox": [10, 10, width - 10, 50],
                "text": "[Trang không có nội dung chữ nhận dạng được]",
                "confidence": 1.0,
            })

        return {
            "schemaVersion": 1,
            "pageNumber": page_number,
            "width": width,
            "height": height,
            "pageMargins": page_margins,
            "blocks": blocks,
        }

    def _run_fallback_ocr(self, img: np.ndarray, page_number: int, width: int, height: int) -> dict:
        """
        Engine dự phòng thực tế (Tesseract OCR tiếng Việt) khi PaddleOCR gặp sự cố.
        Tuyệt đối không sinh văn bản mẫu giả lập.
        """
        blocks = []
        try:
            import pytesseract
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img
            data = pytesseract.image_to_data(rgb, lang="vie", output_type=pytesseract.Output.DICT)
            lines: dict[tuple[int, int, int], list[tuple[int, int, int, int, str, float]]] = {}
            n_boxes = len(data.get("text", []))
            for i in range(n_boxes):
                txt = (data["text"][i] or "").strip()
                conf = float(data["conf"][i]) if str(data["conf"][i]).replace(".", "", 1).lstrip("-").isdigit() else -1.0
                if not txt or conf < 20:
                    continue
                key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
                x, y, bw, bh = int(data["left"][i]), int(data["top"][i]), int(data["width"][i]), int(data["height"][i])
                lines.setdefault(key, []).append((x, y, x + bw, y + bh, txt, conf / 100.0))

            for order, items in enumerate(lines.values(), start=1):
                x1 = max(0, min(it[0] for it in items))
                y1 = max(0, min(it[1] for it in items))
                x2 = min(width, max(it[2] for it in items))
                y2 = min(height, max(it[3] for it in items))
                line_text = normalize_vietnamese_text(" ".join(it[4] for it in items)).strip()
                if not line_text:
                    continue
                avg_conf = float(np.mean([it[5] for it in items]))
                blocks.append({
                    "id": f"b-{order}-{uuid.uuid4().hex[:6]}",
                    "type": "paragraph",
                    "order": len(blocks) + 1,
                    "bbox": [x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)],
                    "text": line_text,
                    "confidence": round(avg_conf, 3),
                })
        except Exception as exc:
            LOG.warning("Local Tesseract không khả dụng (%s), thử chạy qua Docker Tesseract engine...", exc)
            try:
                import subprocess
                _, enc = cv2.imencode(".png", img)
                tsv_out = None
                for cname in ["docforge-tesseract-engine", "pbl4-doc_forge-backend-ai-worker-1"]:
                    res = subprocess.run(
                        ["docker", "exec", "-i", cname, "tesseract", "stdin", "stdout", "-l", "vie", "tsv"],
                        input=enc.tobytes(),
                        capture_output=True,
                        timeout=30,
                    )
                    if res.returncode == 0 and res.stdout:
                        tsv_out = res.stdout.decode("utf-8", errors="ignore")
                        break
                if tsv_out:
                    tsv_lines: dict[tuple[int, int, int], list[tuple[int, int, int, int, str, float]]] = {}
                    rows = tsv_out.strip().splitlines()
                    if len(rows) > 1:
                        header = rows[0].split("\t")
                        for r in rows[1:]:
                            cols = r.split("\t")
                            if len(cols) >= 12:
                                txt = cols[11].strip()
                                try:
                                    conf = float(cols[10])
                                except ValueError:
                                    conf = -1.0
                                if not txt or conf < 20:
                                    continue
                                b_num, p_num, l_num = int(cols[2]), int(cols[3]), int(cols[4])
                                x, y, bw, bh = int(cols[6]), int(cols[7]), int(cols[8]), int(cols[9])
                                tsv_lines.setdefault((b_num, p_num, l_num), []).append((x, y, x + bw, y + bh, txt, conf / 100.0))

                    for order, items in enumerate(tsv_lines.values(), start=1):
                        x1 = max(0, min(it[0] for it in items))
                        y1 = max(0, min(it[1] for it in items))
                        x2 = min(width, max(it[2] for it in items))
                        y2 = min(height, max(it[3] for it in items))
                        line_text = normalize_vietnamese_text(" ".join(it[4] for it in items)).strip()
                        if not line_text:
                            continue
                        avg_conf = float(np.mean([it[5] for it in items]))
                        blocks.append({
                            "id": f"b-{order}-{uuid.uuid4().hex[:6]}",
                            "type": "paragraph",
                            "order": len(blocks) + 1,
                            "bbox": [x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)],
                            "text": line_text,
                            "confidence": round(avg_conf, 3),
                        })
            except Exception as dock_exc:
                LOG.error("Fallback Docker Tesseract cũng gặp lỗi: %s", dock_exc)

        if not blocks:
            blocks.append({
                "id": f"b-1-{uuid.uuid4().hex[:6]}",
                "type": "paragraph",
                "order": 1,
                "bbox": [10, 10, max(11, width - 10), min(height, 50)],
                "text": "[Trang không có nội dung chữ nhận dạng được]",
                "confidence": 0.0,
            })

        return {
            "schemaVersion": 1,
            "pageNumber": page_number,
            "width": width,
            "height": height,
            "blocks": blocks,
        }
