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
    from vietnamese_normalizer import normalize_vietnamese_text, is_gibberish_or_handwriting_text
except ImportError:
    def normalize_vietnamese_text(t: str) -> str:
        return t

    def is_gibberish_or_handwriting_text(t: str) -> bool:
        return not bool(t and t.strip())

# Đặt KMP_DUPLICATE_LIB_OK và import torch trước paddle để tránh xung đột OpenMP DLL trên Windows
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
try:
    import torch
    torch.set_num_threads(max(4, os.cpu_count() or 4))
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

YOLO_AVAILABLE = False
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except Exception as e:
    LOG.warning("Không thể nạp YOLO: %s. Bỏ qua YOLO layout detection.", e)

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
    """Cắt dòng chữ theo đúng tứ giác (kể cả dòng nghiêng/cong nhẹ) với đệm đủ cho dấu thanh tiếng Việt."""
    pts = _order_poly(pts)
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


def _resolve_layout_model_path() -> str:
    """
    Model phân tích bố cục (heading/paragraph/table/...).
    Ưu tiên biến môi trường LAYOUT_MODEL_PATH, sau đó layout_best_backup.pt,
    cuối cùng best.pt (tên cũ) để tương thích ngược.
    """
    env_path = os.environ.get("LAYOUT_MODEL_PATH")
    if env_path and os.path.exists(env_path):
        return env_path
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(base_dir)
    for root in (base_dir, project_root, "/app"):
        for folder in ("models", "Model"):
            models_dir = os.path.join(root, folder)
            for name in ("layout_best_backup.pt", "best.pt"):
                candidate = os.path.join(models_dir, name)
                if os.path.exists(candidate):
                    return candidate
    return os.path.join(base_dir, "models", "layout_best_backup.pt")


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
    """Wrapper quản lý PaddleOCR, VietOCR, YOLO Layout và DeepDocumentTypographyResNet."""

    def __init__(self, lang: str = "vi", use_gpu: bool = False):
        self.lang = lang
        self.ocr_instance = None
        self.yolo_model = None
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

        if YOLO_AVAILABLE:
            try:
                model_path = _resolve_layout_model_path()
                if not os.path.exists(model_path):
                    model_path = "models/best.pt"
                if os.path.exists(model_path):
                    LOG.info("Khởi tạo YOLO layout detection (%s)...", model_path)
                    self.yolo_model = YOLO(model_path)
                    _restore_handlers()
                    LOG.info("YOLO model khởi tạo thành công.")
                else:
                    LOG.warning("Không tìm thấy model YOLO tại %s. Bỏ qua layout detection.", model_path)
            except Exception as e:
                _restore_handlers()
                LOG.error("Lỗi khi khởi tạo YOLO model: %s. Bỏ qua layout detection.", e)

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
                # Giới hạn 4 luồng thực thi vật lý giúp tránh xung đột khóa OpenMP trong Docker trên CPU
                torch.set_num_threads(4)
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
          1. YOLO layout detection (nếu có) → crop từng vùng
          2. PaddleOCR nhận dạng chữ trên từng vùng (hoặc toàn ảnh nếu không có YOLO)
          3. Fallback engine nếu PaddleOCR không sẵn sàng
        """
        h, w = img.shape[:2]

        # Bước 1: YOLO layout detection (chỉ bật khi có GPU để tránh nghẽn 10s trên CPU khi đã có bộ phân tích Bảng & Bố cục trực tiếp)
        use_yolo_layout = bool(self.typo_device is not None and self.typo_device.type == "cuda")
        yolo_regions = self._detect_yolo_regions(img, w, h) if use_yolo_layout else []

        if self.ocr_instance is not None:
            try:
                return self._run_paddle_ocr(
                    img,
                    page_number,
                    w,
                    h,
                    yolo_regions=yolo_regions,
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
                                cand_patches.append((float(np.mean(g_win)), p_win))
                cand_patches.sort(key=lambda item: item[0], reverse=True)
                selected = [p[1] for p in cand_patches[:6]]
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
            except Exception as exc:
                LOG.debug("DocumentOrientationResNet fallback: %s", exc)
                ai_score = None

        # 2. Điểm kiểm chứng dòng ngang + ngữ âm tiếng Việt từ OCR
        phon_score = None
        if self.ocr_instance is not None:
            scale = min(1.0, 1100.0 / max(h, w))
            small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else img
            sh, sw = small.shape[:2]
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small

            grad_x = cv2.Sobel(gray, cv2.CV_8U, 1, 0, ksize=3)
            _, bw = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(26, sw // 18), 3))
            closed = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            horiz_crops = []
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
                top_crops = [c[1] for c in horiz_crops[:3]]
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
                    confs = [float(conf) for text, conf in (rec_res or []) if len((text or "").strip()) >= 2]
                    phon_score = float(np.mean(confs)) if confs else 0.0

        if ai_score is not None and phon_score is not None:
            return float(0.72 * ai_score + 0.28 * phon_score)
        if ai_score is not None:
            return float(ai_score)
        return float(phon_score or 0.0)

    def _detect_yolo_regions(self, img: np.ndarray, width: int, height: int) -> list[dict]:
        """
        Chạy YOLO để phát hiện các vùng layout (text block, table, figure, ...).
        Trả về danh sách dict gồm bbox [x1, y1, x2, y2] và class_name.
        Trả về list rỗng nếu YOLO không khả dụng hoặc không detect được gì.
        """
        if self.yolo_model is None:
            return []
        try:
            # imgsz=640 tăng tốc độ phát hiện bố cục trên CPU
            results = self.yolo_model(img, imgsz=640, verbose=False)
            regions = []
            for result in results:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    x1 = max(0, min(x1, width - 1))
                    y1 = max(0, min(y1, height - 1))
                    x2 = max(x1 + 1, min(x2, width))
                    y2 = max(y1 + 1, min(y2, height))
                    cls_id = int(box.cls[0])
                    cls_name = result.names.get(cls_id, "text")
                    conf = float(box.conf[0])
                    regions.append({
                        "bbox": [x1, y1, x2, y2],
                        "class_name": cls_name,
                        "confidence": conf,
                    })
            if regions:
                LOG.info("YOLO phát hiện %d vùng layout.", len(regions))
            return regions
        except Exception as e:
            LOG.warning("YOLO detection thất bại: %s. Bỏ qua layout detection.", e)
            return []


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
        dt_boxes, _ = self.ocr_instance.text_detector(det_img)
        if dt_boxes is None or len(dt_boxes) == 0:
            return []
        if det_scale < 1.0:
            dt_boxes = [np.asarray(b, dtype=np.float32) / det_scale for b in dt_boxes]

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
        # và box gộp 2 dòng có ch >= 1.95 * single_h. Dùng ngưỡng thích ứng theo kích thước ảnh để không cắt đôi dòng đơn.
        split_floor = 44.0 if ih < 1000 else 68.0
        split_thresh = max(split_floor, single_h * 1.68)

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
            if ch <= split_thresh or cw <= 24:
                return [(ym_val, pts_arr, crop_img)]

            gray = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY) if crop_img.ndim == 3 else crop_img
            _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            # Dải hẹp [22%..52%] tránh chữ nghiêng nhẹ làm lấp khe trắng giữa 2 dòng sát nhau
            x_lo, x_hi = max(0, int(cw * 0.22)), max(int(cw * 0.22) + 1, int(cw * 0.52))
            if (x_hi - x_lo) < 24:
                x_lo, x_hi = 0, cw
            row_proj = ink[:, x_lo:x_hi].sum(axis=1).astype(np.float32)
            if len(row_proj) >= 5:
                row_proj_smooth = np.convolve(row_proj, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
            else:
                row_proj_smooth = row_proj

            bands: list[tuple[int, int]] = []
            queue = [(0, ch)]
            while queue:
                y0, y1 = queue.pop(0)
                span = y1 - y0
                if span <= split_thresh:
                    bands.append((y0, y1))
                    continue
                # Tìm thung lũng khoảng trắng giữa dòng đầu tiên và phần còn lại
                s_lo = y0 + int(max(18.0, single_h * 0.62))
                s_hi = min(y1 - int(max(18.0, single_h * 0.58)), y0 + int(single_h * 1.45))
                if s_hi <= s_lo + 2:
                    s_lo = y0 + int(span * 0.34)
                    s_hi = y0 + int(span * 0.66)
                if s_hi <= s_lo + 1:
                    bands.append((y0, y1))
                    continue
                rel_min_idx = int(np.argmin(row_proj_smooth[s_lo:s_hi]))
                split_y = s_lo + rel_min_idx
                # Chỉ tách nếu thực sự có khe thưa mực rõ rệt giữa 2 đỉnh chữ (khi chiều cao mới vượt ngưỡng nhẹ)
                if span < single_h * 1.85:
                    top_peak = float(np.max(row_proj_smooth[y0:split_y])) if split_y > y0 else 0.0
                    bot_peak = float(np.max(row_proj_smooth[split_y:y1])) if y1 > split_y else 0.0
                    min_val = float(row_proj_smooth[split_y])
                    if min_val > 0.35 * max(1.0, min(top_peak, bot_peak)):
                        bands.append((y0, y1))
                        continue
                queue.insert(0, (split_y, y1))
                queue.insert(0, (y0, split_y))

            tl, tr, br, bl = pts_arr[0], pts_arr[1], pts_arr[2], pts_arr[3]
            top_y_page = float(min(pts_arr[:, 1]))
            bot_y_page = float(max(pts_arr[:, 1]))
            min_active = max(8, int(single_h * 0.22))
            out_parts = []
            for y0, y1 in bands:
                if (y1 - y0) < 16:
                    continue
                active = int((row_proj[y0:y1] > max(1.0, (x_hi - x_lo) * 0.012)).sum())
                if active < min_active:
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
                if is_book_page and sx2 < max(110.0, col_left_est - 25.0):
                    continue
                sxm = 0.5 * (sx1 + sx2)
                loc_slope = _local_tilt_slope(float(sub_y))
                sub_y_norm = float(sub_y) - loc_slope * (sxm - col_left_est)
                single_items.append((sub_y_norm, float(sub_y), sx1, sx2, sub_poly, sub_crop))

        if not single_items:
            return []

        # Bước 2: Sắp xếp theo toạ độ Y đã bù góc nghiêng trang (sub_y_norm), khử trùng lặp và gom các mảnh cùng 1 dòng ngang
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
                            # Giữ mảnh rộng hơn
                            if sw > ew * 1.08:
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

                def _tight_frame_ocr_seg(seg_arr: np.ndarray) -> np.ndarray:
                    """Co nhẹ biên trên/dưới quanh vùng mực (pad 4px) để nét chữ & dấu thanh tiếng Việt to rõ ở h=32."""
                    sh_s, sw_s = seg_arr.shape[:2]
                    if sh_s < 14 or sw_s < 10:
                        return seg_arr
                    g_s = cv2.cvtColor(seg_arr, cv2.COLOR_BGR2GRAY) if seg_arr.ndim == 3 else seg_arr
                    p85_s = float(np.percentile(g_s, 85))
                    thr_s = max(40.0, p85_s - 24.0)
                    row_ink_s = (g_s < thr_s).sum(axis=1)
                    nz_s = np.where(row_ink_s >= max(2, int(sw_s * 0.012)))[0]
                    if len(nz_s) >= 6:
                        y0_s = max(0, int(nz_s[0]) - 4)
                        y1_s = min(sh_s, int(nz_s[-1]) + 5)
                        if (y1_s - y0_s) >= 12:
                            return seg_arr[y0_s:y1_s, :]
                    return seg_arr

                def _split_wide_line_at_word_gaps(seg_arr: np.ndarray, max_scaled_w: float = 430.0) -> list[np.ndarray]:
                    """
                    Tách dòng rộng (vd trang sách 1350x42px) thành 2-3 mảnh tại ĐÚNG KHE TRẮNG GIỮA TỪ
                    (bỏ qua dải gạch chân y > 76%) để chiều rộng ở h=32 luôn <= 460px (< 512px của VietOCR),
                    triệt tiêu hoàn toàn nén ngang mất dấu tiếng Việt và vòng lặp ảo giác Seq2Seq.
                    """
                    framed = _tight_frame_ocr_seg(seg_arr)
                    fh, fw = framed.shape[:2]
                    nat_w = fw * (32.0 / float(max(1, fh)))
                    if nat_w <= max_scaled_w or fw < 360:
                        return [framed]

                    n_chunks = max(2, int(np.ceil(nat_w / 380.0)))
                    g_f = cv2.cvtColor(framed, cv2.COLOR_BGR2GRAY) if framed.ndim == 3 else framed
                    # Chỉ chiếu mực ở thân chữ [18%..76%] để đường gạch chân liền nét ở đáy không bít khe giữa từ
                    y_core0, y_core1 = int(fh * 0.18), max(int(fh * 0.18) + 4, int(fh * 0.76))
                    core = g_f[y_core0:y_core1, :]
                    p85_c = float(np.percentile(core, 85))
                    thr_c = max(40.0, p85_c - 24.0)
                    col_ink = (core < thr_c).sum(axis=0)

                    # Tìm toàn bộ khe trắng giữa các từ (col_ink == 0 hoặc <= 1 liên tiếp >= 3px)
                    gaps: list[tuple[int, int]] = []  # (center_x, gap_width)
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
                                if g_len >= 3:
                                    gaps.append(((g_start + x_i) // 2, g_len))
                                in_gap = False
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
                                    if g_len >= 3:
                                        gaps.append(((g_start + x_i) // 2, g_len))
                                    in_gap = False

                    cuts = [0]
                    for k_c in range(1, n_chunks):
                        target_x = int(round(fw * k_c / float(n_chunks)))
                        prev_cut = cuts[-1]
                        lo_x = max(prev_cut + 120, target_x - 140)
                        hi_x = min(fw - 110, target_x + 140)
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
                        sub_s = _tight_frame_ocr_seg(framed[:, a_x:b_x])
                        out_segs.append(sub_s)
                    return out_segs if out_segs else [framed]

                cluster_y_norm = float(np.mean([c[0] for c in sub_cl]))
                start_idx = len(all_pil_pieces)
                for _, _, _, _, _, seg_crop in sub_cl:
                    for sub_seg in _split_wide_line_at_word_gaps(seg_crop):
                        wch, wcw = sub_seg.shape[:2]
                        nw = min(480, max(32, int(round(wcw * (32.0 / max(1, wch))))))
                        rs_crop = cv2.resize(sub_seg, (nw, 32), interpolation=cv2.INTER_AREA)
                        all_pil_pieces.append(Image.fromarray(cv2.cvtColor(rs_crop, cv2.COLOR_BGR2RGB)))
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
            return False

        n_pieces = len(all_pil_pieces)
        indexed_pieces = list(enumerate(all_pil_pieces))
        indexed_pieces.sort(key=lambda item: item[1].size[0])
        piece_texts = [""] * n_pieces
        piece_probs = [0.92] * n_pieces

        # Nhóm các mảnh có chiều rộng sát nhau (chênh lệch <= 18% hoặc tối đa 6 ảnh/batch)
        # để VietOCR process_input không kéo giãn chiều ngang làm biến dạng chữ hoa / dấu tiếng Việt.
        width_buckets: list[list[tuple[int, Image.Image]]] = []
        for idx_item in indexed_pieces:
            w_cur = idx_item[1].size[0]
            if (
                not width_buckets
                or len(width_buckets[-1]) >= 6
                or w_cur > width_buckets[-1][0][1].size[0] * 1.18
            ):
                width_buckets.append([idx_item])
            else:
                width_buckets[-1].append(idx_item)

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

                # Dual-Head Camera Diacritic Ensemble: khi Base VietOCR lặp ảo giác, có từ lỗi âm tiết hoặc conf < 0.88,
                # chạy thêm Camera Diacritic Specialist FT Head và chọn bản có ít lỗi âm tiết hơn & không lặp.
                if (
                    getattr(self, "viet_camera_recognizer", None) is not None
                    and base_txt
                    and (base_loop or base_prb < 0.88 or len(invalid_syllables(base_txt, allow_loanwords=True)) > 0)
                ):
                    try:
                        with torch.inference_mode():
                            ft_txts, ft_prbs = self.viet_camera_recognizer.predict_batch([pil_im], return_prob=True)
                        ft_txt = (ft_txts[0] or "").strip() if ft_txts else ""
                        ft_prb = float(ft_prbs[0]) if ft_prbs else 0.0
                        ft_loop = _has_repetition_loop(ft_txt)
                        if ft_txt and not ft_loop and not is_gibberish_or_handwriting_text(ft_txt):
                            inv_base = len(invalid_syllables(base_txt, allow_loanwords=True))
                            inv_ft = len(invalid_syllables(ft_txt, allow_loanwords=True))
                            if base_loop or (inv_ft < inv_base and ft_prb >= base_prb - 0.12) or (
                                inv_ft == inv_base and ft_prb > base_prb + 0.06
                            ):
                                base_txt = ft_txt
                                base_prb = ft_prb
                                base_loop = False
                    except Exception:
                        pass

                # Cứu hộ tự động: nếu một mảnh vẫn bị lặp ảo giác Seq2Seq, tách đôi tại khe trắng giữa mảnh và đọc lại
                if base_loop and pil_im.size[0] >= 180:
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
                        if rescued and not _has_repetition_loop(rescued):
                            base_txt = rescued
                            base_prb = float(np.mean([float(x) for x in h_prbs if not np.isnan(float(x))] or [0.80]))
                    except Exception:
                        pass

                piece_texts[orig_idx] = base_txt
                piece_probs[orig_idx] = base_prb

        out = []
        for poly, y_norm_val, (s_i, e_i) in zip(line_polys, line_y_norms, line_piece_ranges):
            valid_sub_txts = []
            valid_sub_probs = []
            n_sub = e_i - s_i
            for idx_p in range(s_i, e_i):
                t_sub = piece_texts[idx_p]
                p_sub = piece_probs[idx_p]
                if not t_sub:
                    continue
                if is_gibberish_or_handwriting_text(t_sub):
                    continue
                if p_sub < 0.16 and (n_sub > 1 and idx_p == e_i - 1) and not t_sub.isupper():
                    continue
                valid_sub_txts.append(t_sub)
                valid_sub_probs.append(p_sub)

            if not valid_sub_txts:
                continue
            full_line_text = " ".join(valid_sub_txts).strip()
            if not full_line_text or is_gibberish_or_handwriting_text(full_line_text):
                continue
            avg_prob = float(np.mean(valid_sub_probs)) if valid_sub_probs else 0.90
            if avg_prob < 0.35 or (avg_prob < 0.45 and len(full_line_text) < 12 and not full_line_text.isdigit()):
                continue
            # Lọc bỏ dòng bóng chữ thấu mực có độ tin cậy thấp (conf < 0.58) đi kèm tỷ lệ từ vô nghĩa / số rời rạc cao
            if avg_prob < 0.58 and not full_line_text.isdigit():
                words_line = full_line_text.split()
                alpha_words = [w for w in words_line if any(ch.isalpha() for ch in w)]
                inv_cnt = len(invalid_syllables(full_line_text, allow_loanwords=True))
                vi_score = 1.0 - (inv_cnt / float(max(1, len(alpha_words))))
                num_toks = sum(1 for w in words_line if any(ch.isdigit() for ch in w))
                if vi_score < 0.45 or (len(words_line) >= 4 and num_toks >= 3 and vi_score < 0.65):
                    continue
            out.append([np.asarray(poly).tolist(), (full_line_text, round(avg_prob, 3), float(y_norm_val))])
        return out

    def _run_paddle_ocr(
        self,
        img: np.ndarray,
        page_number: int,
        width: int,
        height: int,
        yolo_regions: list[dict] | None = None,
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

        # Ánh xạ class_name của YOLO → block_type của Doc Forge
        _YOLO_CLASS_MAP = {
            "title": "heading",
            "heading": "heading",
            "table": "table",
            "figure": "paragraph",
            "list": "list",
            "text": "paragraph",
            "paragraph": "paragraph",
        }

        def _block_type_from_yolo(bbox: list[int]) -> str | None:
            """Trả về block_type từ YOLO region có overlap lớn nhất với bbox."""
            if not yolo_regions:
                return None
            bx1, by1, bx2, by2 = bbox
            best_type, best_overlap = None, 0.0
            for region in yolo_regions:
                rx1, ry1, rx2, ry2 = region["bbox"]
                ix1, iy1 = max(bx1, rx1), max(by1, ry1)
                ix2, iy2 = min(bx2, rx2), min(by2, ry2)
                if ix2 > ix1 and iy2 > iy1:
                    overlap = (ix2 - ix1) * (iy2 - iy1)
                    if overlap > best_overlap:
                        best_overlap = overlap
                        raw_cls = region["class_name"].lower()
                        best_type = _YOLO_CLASS_MAP.get(raw_cls, "paragraph")
            return best_type

        # Phân tích để gán loại block (dùng YOLO nếu có, fallback heuristics chiều cao)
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
            if bx1 > dominant_right - 15 and bw < 220:
                continue
            if is_gibberish_or_handwriting_text(b["text"]):
                continue
            valid_boxes.append(b)
        raw_boxes = valid_boxes

        col_width = max(100, dominant_right - dominant_left)
        col_center = (dominant_left + dominant_right) / 2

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
            if ch < 12 or cw < 70:
                return False
            y_start = max(0, by1 + int(ch * 0.56))
            y_end = min(height, by2 + max(8, int(ch * 0.28)))
            strip = gray_full[y_start:y_end, max(0, bx1):min(width, bx2)]
            if strip.size == 0 or strip.shape[0] < 3 or strip.shape[1] < 48:
                return False
            # Khử nền cục bộ (xử lý tốt cả gạch chân nằm trên nền bút dạ quang xám lẫn nền trắng)
            bg_s = cv2.morphologyEx(strip, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(5, min(11, strip.shape[0] | 1)))))
            diff_s = np.clip(bg_s.astype(np.int16) - strip.astype(np.int16), 0, 255).astype(np.uint8)
            bw_inv = (diff_s >= 26).astype(np.uint8) * 255
            # Giãn nhẹ 1x3 để dung sai độ lượn ±1px của nét gạch tay hoặc độ cong nhẹ
            bw_tol = cv2.dilate(bw_inv, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)), iterations=1)
            k_len = max(32, int(cw * 0.28))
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
                    # Mở rộng biên dưới thêm 5px để không cắt mất nét gạch chân sát chân chữ
                    crop = gray_full[max(0, by1 - 2):min(height, by2 + 5), max(0, bx1):min(width, bx2)]
                    wins = extract_native_typo_windows(crop, max_windows=5)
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
                    if (median_ai_serif >= 0.48 or (median_ai_serif >= 0.35 and median_page_serif >= 0.85))
                    else "Arial"
                )
                for idx_t, (b_prob, i_prob, s_prob, sz, u_prob, (wb, wi, wu)) in enumerate(
                    zip(bold_probs, italic_probs, serif_probs, sizes, underline_probs, win_details)
                ):
                    sw_r, slant_deg, serif_r = visual_metrics[idx_t] if idx_t < len(visual_metrics) else (median_page_sw, median_page_slant, median_page_serif)
                    rel_slant = slant_deg - median_page_slant
                    n_w = max(1, len(wb))
                    b_frac = sum(1 for v in wb if v >= 0.62) / float(n_w)
                    i_frac = sum(1 for v in wi if v >= 0.62) / float(n_w)
                    u_frac = sum(1 for v in wu if v >= 0.60) / float(n_w)
                    is_bold_fused = (b_prob >= 0.72 and b_frac >= 0.60) or (b_prob >= 0.58 and sw_r >= median_page_sw * 1.04) or (sw_r >= median_page_sw * 1.18)
                    is_italic_fused = (i_prob >= 0.72 and i_frac >= 0.60) or (i_prob >= 0.58 and rel_slant >= 2.5) or (rel_slant >= 6.0)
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
                sx_n, sy_n = NET_W / float(width), NET_H / float(height)
                for grid in extract_tables(h_prob, v_prob):
                    if grid.n_rows < 2 or grid.n_cols < 2 or grid.n_cols > 12:
                        continue
                    gx0, gy0, gx1, gy1 = grid.bbox
                    tx0, ty0, tx1, ty1 = int(gx0 / sx_n), int(gy0 / sy_n), int(gx1 / sx_n), int(gy1 / sy_n)

                    # Mở rộng đáy hàng cuối nếu đường viền đáy bảng bị mờ/sát mép dưới nhưng vẫn còn
                    # các dòng chữ liên tiếp nằm GỌN bên trong đúng 1 cột của bảng (không tràn qua vách cột)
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
                        # Phải nằm gọn trong đúng 1 cột (không phải đoạn văn toàn trang bên dưới bảng)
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

                    matched_g = []
                    for idx_b, b_item in enumerate(raw_boxes):
                        if idx_b in consumed_box_indices:
                            continue
                        bx1, by1, bx2, by2 = b_item["bbox"]
                        bcx, bcy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
                        if (tx0 - 16) <= bcx <= (tx1 + 16) and (ty0 - 10) <= bcy <= (ty1 + 10):
                            matched_g.append(idx_b)

                    # Tạo ảnh vùng bảng đã tách ranh giới cột/hàng tinh gọn (8-10px thay vì 16px) để không làm mất ký tự sát viền ô
                    clean_tbl = img.copy()
                    bg_vals = np.percentile(clean_tbl[max(0, ty0):min(height, ty1), max(0, tx0):min(width, tx1)], 88, axis=(0, 1))
                    bg_color = tuple(int(v) for v in bg_vals) if clean_tbl.ndim == 3 else int(bg_vals)
                    x_pad0, y_pad0 = max(0, tx0 - 10), max(0, ty0 - 10)
                    x_pad1, y_pad1 = min(width, tx1 + 10), min(height, ty1 + 10)
                    for a_l, b_l in grid.h_lines:
                        p1 = (x_pad0, int(round((a_l * (x_pad0 * sx_n) + b_l) / sy_n)))
                        p2 = (x_pad1, int(round((a_l * (x_pad1 * sx_n) + b_l) / sy_n)))
                        cv2.line(clean_tbl, p1, p2, bg_color, thickness=8)
                    for a_l, b_l in grid.v_lines:
                        p1 = (int(round((a_l * (y_pad0 * sy_n) + b_l) / sx_n)), y_pad0)
                        p2 = (int(round((a_l * (y_pad1 * sy_n) + b_l) / sx_n)), y_pad1)
                        cv2.line(clean_tbl, p1, p2, bg_color, thickness=10)

                    crop_tbl = clean_tbl[y_pad0:y_pad1, x_pad0:x_pad1]
                    cell_dt_boxes, _ = self.ocr_instance.text_detector(crop_tbl)
                    crops_for_rec = []
                    coords_for_rec = []
                    if cell_dt_boxes is not None:
                        for c_box in cell_dt_boxes:
                            pts = _order_poly(np.asarray(c_box, dtype=np.float32))
                            pts[:, 0] += x_pad0
                            pts[:, 1] += y_pad0
                            cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
                            if not grid.contains(cx * sx_n, cy * sy_n, margin=6.0):
                                continue
                            r_i, c_i = grid.locate(cx * sx_n, cy * sy_n)
                            c_img = _rotate_crop(clean_tbl, pts, pad_x=5, pad_y=None)
                            ch_c, cw_c = c_img.shape[:2]
                            if ch_c < 8 or cw_c < 8:
                                continue
                            # Co khung dọc sát mực (+3px) giúp dấu tiếng Việt trong ô bảng sắc nét hơn ~1.6x
                            if ch_c >= 14:
                                cg_s = cv2.cvtColor(c_img, cv2.COLOR_BGR2GRAY) if c_img.ndim == 3 else c_img
                                p85_cg = float(np.percentile(cg_s, 85))
                                nz_cg = np.where((cg_s < max(40.0, p85_cg - 24.0)).sum(axis=1) >= max(1, int(cw_c * 0.015)))[0]
                                if len(nz_cg) >= 6:
                                    y0_cg, y1_cg = max(0, int(nz_cg[0]) - 3), min(ch_c, int(nz_cg[-1]) + 4)
                                    if (y1_cg - y0_cg) >= 10:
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
                            if not tbl_buckets or len(tbl_buckets[-1]) >= 6 or w_c > tbl_buckets[-1][0][1].size[0] * 1.18:
                                tbl_buckets.append([it_c])
                            else:
                                tbl_buckets[-1].append(it_c)

                        rec_texts = [""] * len(crops_for_rec)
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
                                if (
                                    getattr(self, "viet_camera_recognizer", None) is not None
                                    and txt_use
                                    and (prb_use < 0.88 or len(_tbl_inv_syl(txt_use, allow_loanwords=True)) > 0)
                                ):
                                    try:
                                        with torch.inference_mode():
                                            ft_t, ft_p = self.viet_camera_recognizer.predict_batch([pil_c], return_prob=True)
                                        cand_t = (ft_t[0] or "").strip() if ft_t else ""
                                        cand_p = float(ft_p[0]) if ft_p else 0.0
                                        if cand_t and not is_gibberish_or_handwriting_text(cand_t):
                                            inv0 = len(_tbl_inv_syl(txt_use, allow_loanwords=True))
                                            inv1 = len(_tbl_inv_syl(cand_t, allow_loanwords=True))
                                            if (inv1 < inv0 and cand_p >= prb_use - 0.12) or (inv1 == inv0 and cand_p > prb_use + 0.06):
                                                txt_use = cand_t
                                    except Exception:
                                        pass
                                rec_texts[orig_i] = txt_use

                        for (r_i, c_i, x0_v, y0_v, x1_v, y1_v), txt_r in zip(coords_for_rec, rec_texts):
                            t_clean = normalize_vietnamese_text(txt_r or "").strip()
                            if t_clean and not is_gibberish_or_handwriting_text(t_clean):
                                cell_buf[r_i][c_i].append({
                                    "x0": x0_v, "y0": y0_v, "x1": x1_v, "y1": y1_v, "text": t_clean
                                })

                    # Bù an toàn từ raw_boxes nếu ô có box nằm gọn bên trong nhưng bị sót
                    for idx_b in matched_g:
                        bx1, by1, bx2, by2 = raw_boxes[idx_b]["bbox"]
                        r_i, c_i = grid.locate((bx1 + bx2) / 2.0 * sx_n, (by1 + by2) / 2.0 * sy_n)
                        q_rc = grid.cell_quad(r_i, c_i)
                        col_w_img = max(1.0, (q_rc[1][0] - q_rc[0][0]) / sx_n)
                        if not cell_buf[r_i][c_i] and (bx2 - bx1) <= col_w_img * 1.15:
                            fallback_t = normalize_vietnamese_text(raw_boxes[idx_b]["text"]).strip()
                            if fallback_t:
                                cell_buf[r_i][c_i].append({
                                    "x0": float(bx1), "y0": float(by1), "x1": float(bx2), "y1": float(by2), "text": fallback_t
                                })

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

                        # 2. Dự đoán xuống dòng (\n) vs nối tiếp (" ") bằng TableCellLineBreakNet
                        parts_out = [vis_lines[0]["text"]]
                        for li_k in range(len(vis_lines) - 1):
                            cur_l = vis_lines[li_k]
                            nxt_l = vis_lines[li_k + 1]
                            use_nl = False
                            if getattr(self, "cell_linebreak_model", None) is not None and torch is not None:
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
                                    use_nl = p_nl >= 0.50
                                except Exception:
                                    use_nl = False
                            else:
                                nt_s = nxt_l["text"]
                                ct_s = cur_l["text"]
                                use_nl = (not is_hdr_c) and (
                                    bool(re.match(r"^\s*[-–—+*•]", nt_s))
                                    or ct_s.endswith(":")
                                    or (nxt_l["y0"] - cur_l["y1"]) > med_h_c * 1.1
                                )
                            parts_out.append(("\n" if use_nl else " ") + nxt_l["text"])
                        return "".join(parts_out).strip()

                    rows_g = [
                        [_assemble_cell_multiline(cell_buf[r_i][c_i], r_i, c_i) for c_i in range(grid.n_cols)]
                        for r_i in range(grid.n_rows)
                    ]

                    header_non_empty = sum(1 for val in rows_g[0] if val)
                    non_empty_cells = sum(1 for row in rows_g for val in row if val)
                    # Hỗ trợ cả bảng đầy dữ liệu lẫn bảng biểu mẫu hành chính có hàng dữ liệu để trống (vd Mẫu CT01)
                    if non_empty_cells < 3 and not (grid.n_rows >= 3 and grid.n_cols >= 3 and header_non_empty >= 2):
                        continue
                    for idx_b in matched_g:
                        consumed_box_indices.add(idx_b)

                    # Tính tỉ lệ bề rộng thực tế của từng cột từ các đường kẻ dọc TableLineNet
                    ym_tbl_n = 0.5 * (gy0 + gy1)
                    v_xs_mid = [a_l * ym_tbl_n + b_l for a_l, b_l in grid.v_lines]
                    raw_col_ws = [max(4.0, v_xs_mid[c_k + 1] - v_xs_mid[c_k]) for c_k in range(grid.n_cols)]
                    tot_col_w = float(sum(raw_col_ws))
                    col_widths_norm = [round(w_c / tot_col_w, 4) for w_c in raw_col_ws]

                    # Cắt bỏ cột rìa ngoài cùng bị dính rãnh gáy sách (hẹp < 12% và rỗng 100% kể cả dòng tiêu đề)
                    while len(rows_g[0]) >= 3 and col_widths_norm[0] < 0.12 and all(not r[0].strip() for r in rows_g):
                        rows_g = [r[1:] for r in rows_g]
                        raw_col_ws = raw_col_ws[1:]
                        tot_col_w = float(sum(raw_col_ws))
                        col_widths_norm = [round(w_c / tot_col_w, 4) for w_c in raw_col_ws]
                    while len(rows_g[0]) >= 3 and col_widths_norm[-1] < 0.12 and all(not r[-1].strip() for r in rows_g):
                        rows_g = [r[:-1] for r in rows_g]
                        raw_col_ws = raw_col_ws[:-1]
                        tot_col_w = float(sum(raw_col_ws))
                        col_widths_norm = [round(w_c / tot_col_w, 4) for w_c in raw_col_ws]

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
                            cells_grid[r_idx][c_idx].append((by1, bx1, clean_cell_txt))
                        matched_in_tbl.append(idx_b)

                if len(matched_in_tbl) < 3:
                    continue

                rendered_rows = []
                for r_i in range(n_rows):
                    row_vals = []
                    for c_i in range(n_cols):
                        items_rc = sorted(cells_grid[r_i][c_i], key=lambda it: (it[0], it[1]))
                        row_vals.append(" ".join(it[2] for it in items_rc).strip())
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

        if not detected_tables:
            try:
                _detect_tables_opencv_fallback()
            except Exception as tbl_exc:
                LOG.debug("Phát hiện bảng tự động bỏ qua: %s", tbl_exc)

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
                # (1) Từ YOLO regions có nhãn figure / logo / picture / chart / signature
                for reg in (yolo_regions or []):
                    r_cls = str(reg.get("class_name", "")).lower()
                    if any(k in r_cls for k in ("figure", "logo", "picture", "stamp", "seal", "chart", "signature")):
                        rx1, ry1, rx2, ry2 = [int(v) for v in reg["bbox"]]
                        cand_logo_boxes.append((rx1, ry1, rx2, ry2, "yolo"))

                # (2) Quét Black-Hat morphology đa tỉ lệ ở vùng đầu trang (y < 28%) bắt Logo + Thương hiệu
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

                # (3) Khi bật UnifiedVisualAssetNet: quét TOÀN TRANG tìm Ảnh chụp minh họa & Biểu đồ / Sơ đồ trên ảnh tẩy trắng
                if _has_unified_vis:
                    try:
                        from preprocessor import ImagePreprocessor as _VisPrep
                        fig_mask_f = _VisPrep.compute_figure_protection_mask(
                            logo_src if logo_src.ndim == 3 else cv2.cvtColor(logo_src, cv2.COLOR_GRAY2BGR)
                        )
                        fig_bin = (fig_mask_f >= 0.40).astype(np.uint8) * 255
                        n_fc, _, f_stats, _ = cv2.connectedComponentsWithStats(fig_bin, connectivity=8)
                        for fi in range(1, n_fc):
                            fx, fy, fw, fh, _ = f_stats[fi]
                            if fw >= width * 0.14 and fh >= height * 0.08 and fw <= width * 0.88 and fh <= height * 0.72:
                                cand_logo_boxes.append((int(fx), int(fy), int(fx + fw), int(fy + fh), "body_figure"))
                    except Exception:
                        pass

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
                    in_tbl = any(
                        max(0, min(lx2, tb["bbox"][2]) - max(lx1, tb["bbox"][0]))
                        * max(0, min(ly2, tb["bbox"][3]) - max(ly1, tb["bbox"][1]))
                        > 0.15 * lw * lh
                        for tb in detected_tables
                    )
                    if in_tbl:
                        continue
                    if src_tag != "body_figure":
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
                        > 0.25 * min(lw * lh, (kx2 - kx1) * (ky2 - ky1))
                        for kx1, ky1, kx2, ky2 in kept_logo_bboxes
                    ):
                        continue

                    patch_g = logo_gray_full[ly1:ly2, lx1:lx2]
                    asset_cls = 1
                    asset_prob = 0.0
                    if _has_unified_vis:
                        from training.train_unified_visual_asset_net import preprocess_visual_asset_patch
                        p_in = preprocess_visual_asset_patch(patch_g)
                        t_in = torch.from_numpy(p_in).unsqueeze(0).to(self.typo_device)
                        with torch.inference_mode():
                            probs_5 = torch.softmax(self.visual_asset_model(t_in), dim=1)[0].cpu().numpy()
                        best_fg_cls = int(np.argmax(probs_5[1:]) + 1)
                        asset_prob = float(probs_5[best_fg_cls])
                        # Bảo vệ header_logo chỉ giữ khi thực sự là logo/hình/biểu đồ rõ ràng
                        if src_tag == "header_logo" and best_fg_cls == 1 and not is_radial_or_symmetric_emblem(patch_g) and asset_prob < 0.90:
                            continue
                        min_prob = 0.72 if src_tag in ("yolo", "body_figure") else 0.80
                        if asset_prob < min_prob or float(probs_5[0]) > 0.35:
                            continue
                        asset_cls = best_fg_cls
                    else:
                        if src_tag != "yolo" and not is_radial_or_symmetric_emblem(patch_g):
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
                        min_prob = 0.76 if src_tag == "yolo" else 0.82
                        if asset_prob < min_prob:
                            continue
                        asset_cls = 1

                    label_txt, default_zone, max_crop_side = _ASSET_LABEL_MAP.get(asset_cls, ("[Hình ảnh]", "body_figure", 512))
                    pad_c = 6
                    crop_color = logo_src[max(0, ly1 - pad_c):min(height, ly2 + pad_c), max(0, lx1 - pad_c):min(width, lx2 + pad_c)]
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
                            "imageDataUrl": data_url,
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

        # ── Phát hiện Đường kẻ ngang phân cách giữa trang (Horizontal Divider Line / Rule) ──
        detected_dividers = []
        try:
            div_y0, div_y1 = int(height * 0.12), int(height * 0.45)
            if div_y1 > div_y0 + 40:
                ref_gray_div = (
                    cv2.cvtColor(table_ref_img, cv2.COLOR_BGR2GRAY)
                    if (table_ref_img is not None and table_ref_img.shape[:2] == (height, width) and table_ref_img.ndim == 3)
                    else (table_ref_img if (table_ref_img is not None and table_ref_img.shape[:2] == (height, width)) else gray_full)
                )
                div_strip = ref_gray_div[div_y0:div_y1, :]
                bh_div = cv2.morphologyEx(
                    div_strip,
                    cv2.MORPH_BLACKHAT,
                    cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15)),
                )
                _, bw_div = cv2.threshold(bh_div, 8, 255, cv2.THRESH_BINARY)
                min_div_w = max(240, int(col_width * 0.42))
                h_open = cv2.morphologyEx(
                    bw_div,
                    cv2.MORPH_OPEN,
                    cv2.getStructuringElement(cv2.MORPH_RECT, (max(70, int(col_width * 0.15)), 1)),
                )
                h_join = cv2.morphologyEx(
                    h_open,
                    cv2.MORPH_CLOSE,
                    cv2.getStructuringElement(cv2.MORPH_RECT, (35, 3)),
                )
                n_dc, _, dc_stats, _ = cv2.connectedComponentsWithStats(h_join, connectivity=8)
                for dc_i in range(1, n_dc):
                    dx, dy_rel, dw, dh, _ = dc_stats[dc_i]
                    dy = div_y0 + int(dy_rel)
                    if dw < min_div_w or dh > 28:
                        continue
                    dx1, dy1, dx2, dy2 = int(dx), int(dy), int(dx + dw), int(dy + dh)
                    d_ym = 0.5 * (dy1 + dy2)
                    # Không lấy đường kẻ bảng hoặc đường gạch chân nằm sát ngay trong/dưới dòng tiêu đề
                    in_tbl_d = any(
                        (tb["bbox"][1] - 12) <= d_ym <= (tb["bbox"][3] + 12)
                        for tb in detected_tables
                    )
                    if in_tbl_d:
                        continue
                    near_text_line = any(
                        idx_b not in consumed_box_indices
                        and (rb["bbox"][1] - 6) <= d_ym <= (rb["bbox"][3] + 18)
                        and max(0, min(dx2, rb["bbox"][2]) - max(dx1, rb["bbox"][0])) > 80
                        for idx_b, rb in enumerate(raw_boxes)
                    )
                    if near_text_line:
                        continue
                    detected_dividers.append({
                        "type": "paragraph",
                        "bbox": [dx1, dy1, dx2, dy2],
                        "text": "────────────────────────────────────────────────────────",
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
        except Exception as div_exc:
            LOG.debug("Phát hiện đường kẻ ngang phân cách bỏ qua: %s", div_exc)

        import re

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

            if (
                b_width < col_width * 0.16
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
                (_has_underline_stroke(bx1, by1, bx2, by2) and float(typo.get("underline_prob", 0.5)) >= 0.32)
                or (float(typo.get("underline_prob", 0.0)) >= 0.78 and float(typo.get("underline_frac", 0.0)) >= 0.60)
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
            is_right_half_block = (
                not is_peer_row
                and not is_page_num
                and by1 >= height * 0.25
                and bx1 > (dominant_left + 0.35 * col_width)
                and b_center > (col_center + 0.08 * col_width)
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
                and b_width < col_width * 0.80
                and (
                    (left_gap >= col_width * 0.08 and right_gap >= col_width * 0.08 and abs(left_gap - right_gap) < col_width * 0.14)
                    or (left_gap >= col_width * 0.05 and right_gap >= col_width * 0.05 and abs(b_center - col_center) <= col_width * 0.06 and is_uppercase)
                )
            )
            is_centered = is_geom_centered and (
                is_uppercase
                or is_chapter_prefix
                or is_page_num
                or ("độc lập" in lower_txt)
                or ("cộng hòa" in lower_txt)
                or (by1 < height * 0.10)
                or (
                    b_width < col_width * 0.62
                    and len(normalized_text) <= 45
                    and (typo.get("bold", False) or sw_r >= median_page_sw * 1.08)
                )
            )

            diff_from_left = bx1 - dominant_left
            local_window_lefts = [
                raw_boxes[k]["bbox"][0]
                for k in range(max(0, idx_b - 5), min(n_raw, idx_b + 6))
                if k not in consumed_box_indices and (raw_boxes[k]["bbox"][2] - raw_boxes[k]["bbox"][0]) > width * 0.25
            ]
            local_left_margin = float(min(local_window_lefts)) if local_window_lefts else float(dominant_left)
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
                        dominant_left=dominant_left,
                        dominant_right=dominant_right,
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
            is_paren_code_center = (
                not is_peer_row
                and not is_right_half_block
                and bool(re.match(r"^\(\s*(?:Số|Sô|No\.?|Ký hiệu|Kèm theo)\b.*\)$", normalized_text, re.IGNORECASE))
                and abs(b_center - col_center) <= col_width * 0.14
            )
            if ai_indent_cls == 2 and ai_indent_prob >= 0.72 and not is_peer_row and not is_form_label and not is_bullet_or_num:
                is_centered = True
            elif is_paren_code_center:
                is_centered = True

            if ai_indent_cls == 3 and ai_indent_prob >= 0.72 and bool(detected_logos) and by1 < height * 0.28:
                is_top_right_letterhead = True
                is_centered = False
                is_right_half_block = False

            if ai_indent_cls == 4 and ai_indent_prob >= 0.78 and by1 >= height * 0.50 and not is_peer_row:
                is_right_half_block = True
                is_centered = False

            geom_indented = (
                not is_peer_row
                and not is_right_half_block
                and not is_top_right_letterhead
                and not is_centered
                and not is_form_label
                and not is_bullet_or_num
                and (local_diff_left >= min_indent * 0.85)
                and (diff_from_left <= max_indent)
            )
            min_real_indent_px = max(min_indent * 0.65, col_width * 0.024)
            if (
                ai_indent_cls == 1
                and ai_indent_prob >= 0.70
                and local_diff_left >= min_real_indent_px
                and ai_indent_pt >= 12.0
                and not is_peer_row
                and not is_right_half_block
                and not is_top_right_letterhead
                and not is_centered
                and not is_form_label
                and not is_bullet_or_num
            ):
                is_indented = True
            elif ai_indent_cls in (0, 2, 3, 4) and ai_indent_prob >= 0.78:
                is_indented = False
            else:
                is_indented = geom_indented and (local_diff_left >= min_real_indent_px)

            # Tính giá trị độ thụt đầu dòng thực tế (pt) tỉ lệ chính xác trên khổ giấy A4
            computed_indent_pt = 0.0
            if is_indented:
                if ai_indent_cls == 1 and 14.0 <= ai_indent_pt <= 52.0:
                    computed_indent_pt = round(ai_indent_pt, 1)
                else:
                    computed_indent_pt = round(float(np.clip((max(0.0, local_diff_left) / col_width) * 460.0, 18.0, 44.0)), 1)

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
                and by1 >= height * 0.10
                and (
                    is_uppercase
                    or "hỡi đồng bào" in lower_txt
                    or (typo.get("bold", False) and len(normalized_text) <= 45)
                )
            )

            if is_right_half_block or is_form_label or is_bullet_or_num or is_top_admin_pair:
                block_type = "paragraph"
            elif is_admin_header or is_mid_centered_heading or is_sec_heading:
                block_type = "heading"
            else:
                block_type = _block_type_from_yolo(b["bbox"])
                if block_type not in ("heading", "table", "list"):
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
                style_meta["isIndented"] = False
                if (is_uppercase and not is_form_label) or normalized_text.startswith("Điều ") or typo.get("bold", False):
                    style_meta["bold"] = True
                if typo.get("italic", False):
                    style_meta["italic"] = True
            elif block_type == "heading" or is_centered or is_admin_header:
                style_meta["textAlign"] = "center" if (is_centered or is_admin_header or is_chapter_prefix or is_main_title or is_mid_centered_heading) else "left"
                if block_type == "heading" or is_admin_header or is_uppercase or typo.get("bold", False):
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
            elif "nhà xuất bản" in lower_txt or (any(k in lower_txt for k in ["ngày ", "tháng ", "năm "]) and bx1 > width * 0.36):
                style_meta["textAlign"] = "right" if bx2 > dominant_right - 60 or bx1 > width * 0.36 else "center"
                if "nhà xuất bản" in lower_txt:
                    style_meta["bold"] = True
                else:
                    style_meta["italic"] = True
            else:
                if b_width > col_width * 0.65 and (not near_left_margin or right_gap <= col_width * 0.14):
                    style_meta["textAlign"] = "justify"
                else:
                    style_meta["textAlign"] = "left"
                if is_indented:
                    style_meta["isIndented"] = True
                    if computed_indent_pt > 0.0:
                        style_meta["indentPt"] = computed_indent_pt
                if is_uppercase or normalized_text.startswith("Điều ") or typo.get("bold", False):
                    style_meta["bold"] = True
                if typo.get("italic", False):
                    style_meta["italic"] = True
                if has_ul:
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
                    # Chỉ gắn định dạng nội tuyến khi trong cùng 1 dòng có sự phân hóa rõ rệt giữa cửa sổ thường vs nổi bật
                    win_flags = []
                    for w_idx in range(n_wl):
                        fb = (not style_meta.get("bold")) and (wb_line[w_idx] >= 0.72) and (min(wb_line) <= 0.38)
                        fi = (not style_meta.get("italic")) and (wi_line[w_idx] >= 0.72) and (min(wi_line) <= 0.38)
                        fu = (not style_meta.get("underline")) and (wu_line[w_idx] >= 0.72) and (min(wu_line) <= 0.38)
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
                or is_bullet_or_num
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
            r"^(?:[-–—+*•]\s*\S|(?:\d{1,3}[\.\)]|[a-dA-D][\.\)])\s+\S|"
            r"(?:Chương\s+\d+|Một là|Hai là|Ba là|Bốn là|Năm là|Thứ nhất|Thứ hai|"
            r"Về kinh tế|Về chính trị|Về văn hóa|Về xã hội|Như vậy,|Từ thực tiễn|"
            r"Ông\s*/?\s*bà[:.,\s]|Họ\s+và\s+tên\s*:|Số\s+CCC[D:]?|Sinh\s+ngày\s*:|Ngày\s+sinh\s*:|"
            r"Giới\s+tính\s*:|Lớp\s*:|Thuộc\s+khoa\s*:|Trình\s+độ|Khóa\s+học\s*:|Hình\s+thức|Địa\s+chỉ|Ghi\s+chú\s*:))",
            re.IGNORECASE,
        )
        same_row_max_gap = max(1.8 * median_body_h, float(width) * 0.045)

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
            # Dùng toạ độ phải của dòng cuối cùng (lpx2) thay vì union px2 của cả block
            prev_reached_right = lpx2 >= (dominant_right - col_width * 0.14)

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
                        dominant_left=dominant_left,
                        dominant_right=dominant_right,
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

            ai_allows_para_merge = (
                ai_pair_cls == 1
                and ai_pair_prob >= 0.75
                and prev["type"] == "paragraph"
                and item["type"] == "paragraph"
                and not prev.get("_standalone", False)
                and not item.get("standalone_line", False)
                and not prev.get("_is_peer_row", False)
                and not item.get("is_peer_row", False)
                and not item["is_indented"]
                and not bool(new_para_prefix.match(item["text"]))
                and v_gap <= median_body_h * 0.95
            )

            starts_new_para = (
                item["type"] != "paragraph"
                or prev["type"] != "paragraph"
                or prev.get("_standalone", False)
                or item.get("standalone_line", False)
                or prev.get("_is_peer_row", False)
                or item.get("is_peer_row", False)
                or item["is_indented"]
                or bool(new_para_prefix.match(item["text"]))
                or (bool(new_para_prefix.match(prev["text"])) and not prev_reached_right and not ai_allows_para_merge)
                or (prev["style"].get("textAlign") in ("center", "right") and not ai_allows_para_merge)
                or item["style"].get("textAlign") in ("center", "right")
                or (not prev_reached_right and not ai_allows_para_merge)
                or v_gap > median_body_h * 0.95
            )
            if not starts_new_para:
                prev["text"] = f"{prev['text']} {item['text']}"
                prev["bbox"] = [min(px1, cx1), min(py1, cy1), max(px2, cx2), max(py2, cy2)]
                prev["confidence"] = round((prev["confidence"] + item["confidence"]) / 2.0, 3)
                prev["style"]["textAlign"] = "justify"
                prev["_last_y_norm"] = cur_yn
                prev["_last_bbox"] = list(item["bbox"])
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
            blk.pop("_last_y_norm", None)
            blk.pop("_last_bbox", None)
            blk.pop("_is_peer_row", None)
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

                # Bảo toàn 100% định dạng in đậm / nghiêng / gạch chân nội tuyến trên các đoạn văn pha trộn
                has_mixed = (
                    (not blk_b and any(b_votes))
                    or (not blk_i and any(i_votes))
                    or (not blk_u and any(u_votes))
                )
                if has_mixed and line_entries:
                    merged_runs = []
                    for l_txt, lb, li, lu in line_entries:
                        eff_b = lb and not blk_b
                        eff_i = li and not blk_i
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
