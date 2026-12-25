"""
Document Scanner cho Doc Forge AI Worker (100% thuần PyTorch + OpenCV).

Chuỗi xử lý hình học trước OCR:
  1. Phát hiện tờ giấy bằng DocumentCornerSegNet tự huấn luyện (`models/document_detector_net.pth`,
     CoordConv SE-ResUNet + đầu hồi quy 4 góc trực tiếp).
     Không có model / không phát hiện được -> fallback tìm contour bằng OpenCV.
  2. Trích xuất 4 góc tối ưu theo Mask-IoU (approxPolyDP / minAreaRect / extreme-point / corner head),
     sau đó nắn phẳng phối cảnh (perspective warp).
  3. Xoay trang về đúng chiều đọc (0/90/180/270 độ).

Mọi phép biến đổi được gộp vào một ma trận homography 3x3 (ảnh gốc -> ảnh đã xử lý)
để có thể ánh xạ bbox OCR ngược về toạ độ ảnh gốc khi cần.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

LOG = logging.getLogger("document_scanner")

TORCH_DETECTOR_AVAILABLE = False
try:
    import torch
    try:
        from unified_models import DOC_DETECTOR_INPUT_SIZE, DocumentCornerSegNet
    except ImportError:
        from worker.unified_models import DOC_DETECTOR_INPUT_SIZE, DocumentCornerSegNet
    TORCH_DETECTOR_AVAILABLE = True
except Exception as _exc:
    torch = None  # type: ignore[assignment]
    DOC_DETECTOR_INPUT_SIZE = 192
    DocumentCornerSegNet = None  # type: ignore[assignment,misc]
    LOG.warning("Không thể nạp DocumentCornerSegNet PyTorch (%s). Document detection dùng fallback OpenCV.", _exc)

A4_RATIO = math.sqrt(2)  # 297 / 210
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "document_detector_net.pth")


@dataclass
class ScanGeometry:
    """Kết quả bước hình học: ảnh đã nắn phẳng + thông tin để truy vết."""

    image: np.ndarray
    transform: np.ndarray  # 3x3, điểm ảnh gốc -> điểm ảnh đã xử lý
    original_size: tuple[int, int]  # (width, height) ảnh gốc
    method: str = "none"  # segnet+quad | opencv | original | none
    detection_confidence: float = 0.0
    corners: list[list[float]] | None = None  # TL, TR, BR, BL trong ảnh gốc
    rotation: int = 0  # góc đã xoay theo chiều kim đồng hồ (0/90/180/270)
    notes: list[str] = field(default_factory=list)

    def to_metadata(self) -> dict:
        return {
            "method": self.method,
            "detectionConfidence": round(float(self.detection_confidence), 3),
            "corners": [[round(float(x), 1), round(float(y), 1)] for x, y in self.corners] if self.corners else None,
            "rotation": self.rotation,
            "originalWidth": self.original_size[0],
            "originalHeight": self.original_size[1],
        }


# ─── Tiện ích hình học ────────────────────────────────────────────────────────

def order_corners(pts: np.ndarray) -> np.ndarray:
    """Sắp xếp 4 điểm theo thứ tự TL, TR, BR, BL (toạ độ ảnh, trục y hướng xuống)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]  # TL -> TR -> BR -> BL (theo chiều kim đồng hồ)
    start = int(np.argmin(pts.sum(axis=1)))
    return np.roll(pts, -start, axis=0)


def is_plausible_quad(quad: np.ndarray, min_area: float, min_angle: float = 45.0, max_angle: float = 135.0) -> bool:
    """Tứ giác hợp lệ: lồi, đủ lớn, các góc nằm trong khoảng cho phép."""
    quad = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    if not cv2.isContourConvex(quad.reshape(-1, 1, 2)):
        return False
    if cv2.contourArea(quad) < min_area:
        return False
    for i in range(4):
        p_prev, p, p_next = quad[i - 1], quad[i], quad[(i + 1) % 4]
        v1, v2 = p_prev - p, p_next - p
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if denom < 1e-6:
            return False
        angle = math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))))
        if angle < min_angle or angle > max_angle:
            return False
    return True


def extract_quad_from_seg_prediction(
    mask_prob: np.ndarray,
    pred_corners_norm: np.ndarray | None,
    orig_w: int,
    orig_h: int,
    prob_thresh: float = 0.50,
) -> tuple[np.ndarray | None, float]:
    """
    Trích xuất 4 góc (TL, TR, BR, BL) tối ưu theo Mask-IoU từ đầu ra của DocumentCornerSegNet
    và quy đổi trực tiếp về hệ tọa độ ảnh gốc `(orig_w, orig_h)`.
    """
    mh, mw = mask_prob.shape[:2]
    fg = mask_prob >= prob_thresh
    if float(fg.mean()) < 0.08:
        return None, 0.0
    conf = float(mask_prob[fg].mean())

    mask_u8 = fg.astype(np.uint8) * 255
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0.0
    largest = max(contours, key=cv2.contourArea)
    min_area = 0.08 * mw * mh
    if cv2.contourArea(largest) < min_area:
        return None, 0.0

    clean_bin = np.zeros((mh, mw), dtype=np.uint8)
    cv2.drawContours(clean_bin, [largest], -1, 1, thickness=-1)
    clean_bool = clean_bin > 0

    def _mask_iou(q_px: np.ndarray) -> float:
        q_mask = np.zeros((mh, mw), dtype=np.uint8)
        cv2.fillConvexPoly(q_mask, np.round(q_px).astype(np.int32), 1)
        qb = q_mask > 0
        inter = float(np.sum(qb & clean_bool))
        union = float(np.sum(qb | clean_bool))
        return inter / max(1.0, union)

    candidates: list[tuple[float, np.ndarray]] = []
    hull = cv2.convexHull(largest)
    peri = cv2.arcLength(hull, True)

    for eps in (0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.065, 0.08, 0.10):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            q = order_corners(approx.reshape(4, 2))
            q[:, 0] = np.clip(q[:, 0], 0, mw - 1)
            q[:, 1] = np.clip(q[:, 1], 0, mh - 1)
            if is_plausible_quad(q, min_area):
                candidates.append((_mask_iou(q) + 0.004, q))

    rect = cv2.minAreaRect(hull)
    box_pts = cv2.boxPoints(rect)
    box_pts[:, 0] = np.clip(box_pts[:, 0], 0, mw - 1)
    box_pts[:, 1] = np.clip(box_pts[:, 1], 0, mh - 1)
    q_rect = order_corners(box_pts)
    if is_plausible_quad(q_rect, min_area):
        candidates.append((_mask_iou(q_rect), q_rect))

    hull_pts = hull.reshape(-1, 2).astype(np.float32)
    if len(hull_pts) >= 4:
        s = hull_pts[:, 0] + hull_pts[:, 1]
        d = hull_pts[:, 0] - hull_pts[:, 1]
        q_ext = order_corners(np.array([
            hull_pts[int(np.argmin(s))],
            hull_pts[int(np.argmax(d))],
            hull_pts[int(np.argmax(s))],
            hull_pts[int(np.argmin(d))],
        ], dtype=np.float32))
        if is_plausible_quad(q_ext, min_area):
            candidates.append((_mask_iou(q_ext) + 0.002, q_ext))

    if pred_corners_norm is not None:
        q_nn = np.asarray(pred_corners_norm, dtype=np.float32).reshape(4, 2).copy()
        q_nn[:, 0] = np.clip(q_nn[:, 0], 0.0, 1.0) * (mw - 1)
        q_nn[:, 1] = np.clip(q_nn[:, 1], 0.0, 1.0) * (mh - 1)
        q_nn = order_corners(q_nn)
        if is_plausible_quad(q_nn, min_area):
            candidates.append((_mask_iou(q_nn) + 0.003, q_nn))

    if not candidates:
        return None, 0.0

    best_score, best_q = max(candidates, key=lambda x: x[0])
    scaled = best_q.copy()
    scaled[:, 0] = np.clip((scaled[:, 0] / float(max(1, mw - 1))) * float(orig_w - 1), 0.0, float(orig_w - 1))
    scaled[:, 1] = np.clip((scaled[:, 1] / float(max(1, mh - 1))) * float(orig_h - 1), 0.0, float(orig_h - 1))
    return order_corners(scaled), min(0.999, conf * min(1.0, best_score + 0.05))


def find_document_quad(gray: np.ndarray, min_area_ratio: float) -> np.ndarray | None:
    """
    Fallback OpenCV tìm tứ giác lớn nhất giống tờ giấy trong ảnh xám.
    Thử 3 bản đồ biên: Canny (biên giấy), Otsu (giấy sáng hơn nền bàn tối),
    và Threshold thích ứng thấp cho trường hợp tờ giấy bị đổ bóng mạnh một phần.
    """
    h, w = gray.shape[:2]
    min_area = min_area_ratio * h * w
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    median = float(np.median(blurred))
    edges = cv2.Canny(blurred, int(max(0, 0.55 * median)), int(min(255, 1.33 * median)))
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)

    _, bright = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (21, 21)))
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))

    border_vals = np.concatenate([blurred[0, :], blurred[-1, :], blurred[:, 0], blurred[:, -1]])
    border_p30 = float(np.percentile(border_vals, 30))
    paper_p75 = float(np.percentile(blurred, 75))
    masks = [edges, bright]
    if paper_p75 - border_p30 >= 22.0:
        thr_shadow = int(np.clip(border_p30 + 0.35 * (paper_p75 - border_p30), 40, 200))
        shadow_paper = (blurred >= thr_shadow).astype(np.uint8) * 255
        shadow_paper = cv2.morphologyEx(shadow_paper, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
        shadow_paper = cv2.morphologyEx(shadow_paper, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
        masks.append(shadow_paper)

    best, best_area = None, 0.0
    for mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            if hull_area < min_area:
                break
            perimeter = cv2.arcLength(hull, True)
            matched_poly = False
            for eps in (0.02, 0.03, 0.04, 0.05, 0.06, 0.08):
                approx = cv2.approxPolyDP(hull, eps * perimeter, True)
                if len(approx) == 4:
                    quad = order_corners(approx.reshape(4, 2))
                    area = cv2.contourArea(quad)
                    if area > best_area and is_plausible_quad(quad, min_area, min_angle=50.0, max_angle=130.0):
                        best, best_area = quad, area
                        matched_poly = True
                    break
            if not matched_poly and hull_area >= min_area and hull_area <= 0.92 * h * w:
                rect = cv2.minAreaRect(hull)
                box_pts = cv2.boxPoints(rect)
                box_pts[:, 0] = np.clip(box_pts[:, 0], 0, w - 1)
                box_pts[:, 1] = np.clip(box_pts[:, 1], 0, h - 1)
                quad = order_corners(box_pts)
                area = cv2.contourArea(quad)
                if area > best_area and is_plausible_quad(quad, min_area, min_angle=50.0, max_angle=130.0) and (hull_area / max(1.0, area)) >= 0.72:
                    best, best_area = quad, area
    return best


def rotation_matrix(rotation: int, width: int, height: int) -> np.ndarray:
    """Ma trận 3x3 tương ứng cv2.rotate cho ảnh kích thước (width, height)."""
    if rotation == 90:  # ROTATE_90_CLOCKWISE
        return np.array([[0, -1, height - 1], [1, 0, 0], [0, 0, 1]], dtype=np.float64)
    if rotation == 180:
        return np.array([[-1, 0, width - 1], [0, -1, height - 1], [0, 0, 1]], dtype=np.float64)
    if rotation == 270:  # ROTATE_90_COUNTERCLOCKWISE
        return np.array([[0, 1, 0], [-1, 0, width - 1], [0, 0, 1]], dtype=np.float64)
    return np.eye(3, dtype=np.float64)


def rotate_image(img: np.ndarray, rotation: int) -> np.ndarray:
    codes = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    return cv2.rotate(img, codes[rotation]) if rotation in codes else img


def text_axis_is_vertical(img: np.ndarray) -> bool:
    """
    Ước lượng dòng chữ đang nằm ngang hay dọc bằng projection profile:
    dòng chữ ngang -> profile theo hàng dao động mạnh (dòng chữ / khoảng trắng xen kẽ).
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape[:2]
    scale = 1000.0 / max(h, w)
    if scale < 1.0:
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        h, w = gray.shape[:2]
    gray = gray[int(h * 0.1):int(h * 0.9), int(w * 0.1):int(w * 0.9)]
    binary = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    binary = cv2.medianBlur(binary.astype(np.uint8), 3)
    if binary.sum() < 50:
        return False

    def _profile_score(profile: np.ndarray) -> float:
        mean = float(profile.mean())
        return float(profile.var()) / (mean * mean + 1e-9)

    row_score = _profile_score(binary.mean(axis=1))
    col_score = _profile_score(binary.mean(axis=0))
    return col_score > row_score * 1.15


# ─── Scanner chính ────────────────────────────────────────────────────────────

class DocumentScanner:
    """Phát hiện, nắn phẳng và xoay đúng chiều trang tài liệu (100% thuần PyTorch + OpenCV)."""

    def __init__(
        self,
        model_path: str | None = None,
        conf_threshold: float = 0.50,
        snap_a4: bool = True,
        max_output_side: int = 3000,
        orientation_scorer: Callable[[np.ndarray], float] | None = None,
    ):
        self.conf_threshold = conf_threshold
        self.snap_a4 = snap_a4
        self.max_output_side = max_output_side
        self.orientation_scorer = orientation_scorer
        self.model = None
        self.input_size = DOC_DETECTOR_INPUT_SIZE
        self.device = None

        base_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(base_dir)
        path = model_path or os.environ.get("DOCUMENT_MODEL_PATH")
        if not path or not os.path.exists(path):
            for root in (project_root, base_dir, "/app"):
                cand = os.path.join(root, "models", "document_detector_net.pth")
                if os.path.exists(cand):
                    path = cand
                    break
            else:
                path = DEFAULT_MODEL_PATH

        if TORCH_DETECTOR_AVAILABLE and os.path.exists(path):
            try:
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                ckpt = torch.load(path, map_location=self.device, weights_only=False)
                self.input_size = int(ckpt.get("input_size", DOC_DETECTOR_INPUT_SIZE)) if isinstance(ckpt, dict) else DOC_DETECTOR_INPUT_SIZE
                state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
                net = DocumentCornerSegNet(in_channels=3).to(self.device)
                net.load_state_dict(state_dict, strict=True)
                net.eval()
                self.model = net
                n_params = sum(p.numel() for p in net.parameters())
                LOG.info(
                    "DocumentCornerSegNet (thuần PyTorch tự train) đã nạp: %s (%.2fM params, %dx%d)",
                    path, n_params / 1e6, self.input_size, self.input_size,
                )
            except Exception as exc:
                LOG.error("Không nạp được DocumentCornerSegNet %s: %s — dùng fallback OpenCV.", path, exc)
        elif not os.path.exists(path):
            LOG.warning("Không tìm thấy DocumentCornerSegNet tại %s — dùng fallback OpenCV.", path)

    # ── Bước 1: phát hiện 4 góc tờ giấy ─────────────────────────────────────
    def _detect_with_segnet(self, img: np.ndarray) -> tuple[np.ndarray, float] | None:
        if self.model is None or torch is None:
            return None
        h, w = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(resized.transpose(2, 0, 1)).float().unsqueeze(0).to(self.device) / 255.0
        with torch.inference_mode():
            logits, pred_corners = self.model(x)
            mask_prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
            corners_norm = pred_corners[0].cpu().numpy()
        quad, conf = extract_quad_from_seg_prediction(mask_prob, corners_norm, w, h, prob_thresh=0.50)
        if quad is None or conf < self.conf_threshold:
            return None
        return quad, conf

    def detect_corners(self, img: np.ndarray) -> tuple[np.ndarray | None, str, float]:
        """Trả về (4 góc TL,TR,BR,BL trong ảnh gốc | None, method, confidence)."""
        h, w = img.shape[:2]

        seg_res = self._detect_with_segnet(img)
        if seg_res is not None:
            quad, conf = seg_res
            return order_corners(quad), "segnet+quad", conf

        # Fallback OpenCV: tìm tứ giác trên toàn ảnh khi không có checkpoint hoặc ảnh không rõ tờ giấy
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        scale = min(1.0, 1000.0 / max(h, w))
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
        quad = find_document_quad(small, min_area_ratio=0.2)
        if quad is not None:
            return order_corners(quad / scale), "opencv", 0.0
        return None, "none", 0.0

    # ── Bước 2: nắn phẳng ────────────────────────────────────────────────────
    def warp(self, img: np.ndarray, corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tl, tr, br, bl = corners
        out_w = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
        out_h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))

        if self.snap_a4 and out_w > 0 and out_h > 0:
            ratio = out_h / out_w
            if abs(ratio - A4_RATIO) / A4_RATIO < 0.06:
                out_h = out_w * A4_RATIO
            elif abs(ratio - 1 / A4_RATIO) / (1 / A4_RATIO) < 0.06:
                out_w = out_h * A4_RATIO

        scale = min(1.0, self.max_output_side / max(out_w, out_h, 1.0))
        out_w, out_h = max(int(round(out_w * scale)), 1), max(int(round(out_h * scale)), 1)

        dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
        warped = cv2.warpPerspective(img, matrix, (out_w, out_h), flags=cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_REPLICATE)
        return warped, matrix.astype(np.float64)

    # ── Bước 3: xoay đúng chiều ──────────────────────────────────────────────
    def orient(self, img: np.ndarray) -> int:
        """Trả về góc cần xoay theo chiều kim đồng hồ (0/90/180/270)."""
        h, w = img.shape[:2]
        if text_axis_is_vertical(img):
            candidates = [0, 90, 270]
        elif w > h * 1.1:
            candidates = [90, 270, 0]
        else:
            candidates = [0, 180]

        if self.orientation_scorer is None:
            return candidates[0]

        try:
            scores = {}
            best_rot = candidates[0]
            best_score = -1.0
            for cand in candidates:
                sc = self.orientation_scorer(rotate_image(img, cand))
                scores[cand] = sc
                if sc > best_score:
                    best_score = sc
                    best_rot = cand
                # Khi hướng đầu tiên (vd 0°) đã đạt độ tin cậy rất cao (>= 0.92), chốt ngay không cần xoay kiểm tra thêm
                if cand == candidates[0] and sc >= 0.92:
                    break
            if best_score < 0.25:
                for cand in (0, 90, 180, 270):
                    if cand in scores:
                        continue
                    sc = self.orientation_scorer(rotate_image(img, cand))
                    scores[cand] = sc
                    if sc > best_score:
                        best_score = sc
                        best_rot = cand
            LOG.info("Orientation score: %s -> chọn %d°", {k: round(v, 3) for k, v in scores.items()}, best_rot)
            return best_rot
        except Exception as exc:
            LOG.warning("Orientation scorer lỗi: %s — giữ hướng %d°", exc, candidates[0])
            return candidates[0]

    # ── Toàn bộ pipeline ─────────────────────────────────────────────────────
    def scan(self, img: np.ndarray, auto_rotate: bool = True) -> ScanGeometry:
        h, w = img.shape[:2]
        geometry = ScanGeometry(image=img, transform=np.eye(3), original_size=(w, h))

        try:
            corners, method, conf = self.detect_corners(img)
        except Exception as exc:
            LOG.warning("Document detection lỗi: %s — dùng nguyên ảnh.", exc)
            corners, method, conf = None, "none", 0.0

        if corners is not None:
            geometry.image, geometry.transform = self.warp(img, corners)
            geometry.corners = corners.tolist()
        geometry.method = method
        geometry.detection_confidence = conf

        if auto_rotate:
            rotation = self.orient(geometry.image)
            if rotation:
                rh, rw = geometry.image.shape[:2]
                geometry.transform = rotation_matrix(rotation, rw, rh) @ geometry.transform
                geometry.image = rotate_image(geometry.image, rotation)
            geometry.rotation = rotation

        LOG.info("Scan: method=%s conf=%.2f rotation=%d° -> %dx%d", geometry.method, conf,
                 geometry.rotation, geometry.image.shape[1], geometry.image.shape[0])
        return geometry


# ─── Ánh xạ bbox về ảnh gốc ───────────────────────────────────────────────────

def map_layout_to_original(layout: dict, transform: np.ndarray, original_size: tuple[int, int]) -> dict:
    """
    Chuyển bbox trong layout (toạ độ ảnh đã xử lý) về toạ độ ảnh gốc
    bằng nghịch đảo homography. Dùng khi không lưu được ảnh phục hồi.
    """
    ow, oh = original_size
    inverse = np.linalg.inv(transform)
    for block in layout.get("blocks", []):
        x1, y1, x2, y2 = block["bbox"]
        pts = np.array([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]], dtype=np.float64)
        mapped = cv2.perspectiveTransform(pts, inverse)[0]
        nx1 = int(np.clip(np.floor(mapped[:, 0].min()), 0, ow - 1))
        ny1 = int(np.clip(np.floor(mapped[:, 1].min()), 0, oh - 1))
        nx2 = int(np.clip(np.ceil(mapped[:, 0].max()), nx1 + 1, ow))
        ny2 = int(np.clip(np.ceil(mapped[:, 1].max()), ny1 + 1, oh))
        block["bbox"] = [nx1, ny1, nx2, ny2]
    layout["width"], layout["height"] = ow, oh
    return layout
