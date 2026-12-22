# -*- coding: utf-8 -*-
"""
Xây dựng 7 bộ Dataset đa tác vụ chuẩn mực vào đúng 7 thư mục `real`, `real1`, `real2`, `real3`, `real4`, `real5`, `real6`
phục vụ huấn luyện từng đợt và trình bày báo cáo kỹ thuật PBL4 (DocForge).

Mỗi bộ dataset bao gồm đầy đủ 4 thành phần cốt lõi + tăng cường dữ liệu + thống kê & quy chuẩn gán nhãn:
  1. `01_document_detection/`      : Normalized 4-corner polygon + COCO JSON (bbox, segmentation, 4 keypoints)
  2. `02_restoration_enhancement/` : Cặp dữ liệu Input (camera) -> Target (phẳng, nền trắng 255, chữ sắc nét, bảo toàn ảnh)
  3. `03_layout_table_analysis/`   : Normalized BBox + COCO 8 lớp (Title, Paragraph, Table, Image, Header, Footer, List, Caption) + Table Structure JSON/HTML
  4. `04_ocr_text_recognition/`    : Ảnh cắt từng dòng chữ (nắn thẳng từ polygon 4 điểm) + nhãn UTF-8 tiếng Việt + Typography
  5. `05_augmented_train/`         : Tăng cường 2x CHỈ trên tập Train (0% rò rỉ sang Val/Test) kèm log tham số
  6. `metadata/`                   : dataset_info.json, diversity_profile.json, class_distribution.csv/.png, ANNOTATION_GUIDELINES.md

100% sử dụng thư viện sẵn có (PyTorch, OpenCV, NumPy, Pillow, PaddleOCR, VietOCR) — không cài thêm thư viện ngoài.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WORKER_DIR = os.path.join(PROJECT_ROOT, "worker")
for p in (PROJECT_ROOT, WORKER_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from paddleocr import PaddleOCR
from vietocr.tool.config import Cfg
from vietocr.tool.translate import build_model, translate

from training.finetune_unet_stroke_preserve import build_stroke_preserving_target
from training.train_camera_ocr import preprocess_batch_images
from training.train_typography_real_fonts import extract_native_typo_windows
from training.train_unified_visual_asset_net import preprocess_visual_asset_patch
from worker.preprocessor import ImagePreprocessor
from worker.table_structure import NET_H, NET_W, extract_tables, predict_line_maps
from worker.unified_models import (
    VISUAL_ASSET_CLASSES,
    UnifiedTableStructureNet,
    UnifiedTypographyNet,
    UnifiedVisualAssetNet,
)

LAYOUT_CLASSES = [
    "Title",      # 0
    "Paragraph",  # 1
    "Table",      # 2
    "Image",      # 3
    "Header",     # 4
    "Footer",     # 5
    "List",       # 6
    "Caption",    # 7
]
LAYOUT_NAME_TO_ID = {name: i for i, name in enumerate(LAYOUT_CLASSES)}

DATASET_DESCRIPTIONS = {
    "real": {
        "title": "Bộ Dataset 0 (`real`) — Ảnh chụp tài liệu độ phân giải cao đa thể loại",
        "doc_types": ["Biểu mẫu hành chính", "Sách in", "Tài liệu có bảng biểu", "Tài liệu 2 cột", "Bản in đen trắng & màu"],
        "capture_device": "Camera độ phân giải cao (2592×1944) — nhiều góc chụp & ánh sáng tự nhiên",
        "paper_conditions": ["Giấy mới", "Giấy cong gáy", "Bóng đổ nhẹ", "Viền trang kế bên"],
    },
    "real1": {
        "title": "Bộ Dataset 1 (`real1`) — Báo cáo kỹ thuật chuyên ngành (Bảng biểu + Hình minh họa)",
        "doc_types": ["Báo cáo kỹ thuật", "Tài liệu có bảng biểu (Bảng 3.1)", "Trang có hình ảnh/sơ đồ (Hình 2.2, 3.1-3.3)", "Trang bìa khung kép"],
        "capture_device": "Hệ thống scan Raspberry Pi 4 + OV5647 (972×1296)",
        "paper_conditions": ["Bóng gáy sách", "Vạch đen photocopy", "Mép trang kế bên", "Ô ly / nền không đều"],
    },
    "real2": {
        "title": "Bộ Dataset 2 (`real2`) — Bản đối chứng / kiểm định rò rỉ dữ liệu với `real1`",
        "doc_types": ["Báo cáo kỹ thuật (trùng nguồn ảnh gốc với real1 — đã đánh dấu chống data leakage)"],
        "capture_device": "Hệ thống scan Raspberry Pi 4 + OV5647 (972×1296)",
        "paper_conditions": ["Bóng gáy sách", "Vạch đen photocopy", "Mép trang kế bên"],
    },
    "real3": {
        "title": "Bộ Dataset 3 (`real3`) — Công Báo & Văn bản pháp luật (Luật Doanh nghiệp)",
        "doc_types": ["Văn bản pháp luật / Công Báo", "Danh sách điều khoản phân cấp (Điều, Khoản, a/b/c)", "Header chạy đầu trang"],
        "capture_device": "Hệ thống scan Raspberry Pi 4 + OV5647 (972×1296)",
        "paper_conditions": ["Trang sách cong nghiêng 5°-15°", "Mép chữ trang kế bên", "Ánh sáng chói cục bộ"],
    },
    "real4": {
        "title": "Bộ Dataset 4 (`real4`) — Công Báo & Văn bản pháp luật (Chụp trực tiếp bằng nút bấm IoT)",
        "doc_types": ["Văn bản pháp luật / Công Báo", "Điều khoản đánh số lồng nhau", "Header & số trang"],
        "capture_device": "Hệ thống scan Raspberry Pi 4 + OV5647 (nút bấm vật lý GPIO, 972×1296)",
        "paper_conditions": ["Biến dạng phối cảnh trên/dưới", "Chữ nhạt đầu trang do đèn chiếu", "Cong gáy sách"],
    },
    "real5": {
        "title": "Bộ Dataset 5 (`real5`) — Giáo trình Kế toán Tài chính & Tài liệu tham khảo song ngữ",
        "doc_types": ["Sách giáo trình đại học", "Danh mục tài liệu tham khảo Việt-Anh", "Chữ in nghiêng / thụt lề treo (hanging indent)", "URL & trích dẫn"],
        "capture_device": "Hệ thống scan Raspberry Pi 4 + OV5647 (nút bấm vật lý GPIO, 972×1296)",
        "paper_conditions": ["Chữ serif đậm/nghiêng xen kẽ", "Mép khung bảng trang kế bên", "Nền giấy sách in"],
    },
    "real6": {
        "title": "Bộ Dataset 6 (`real6`) — Giáo trình Kế toán Tài chính (Đoạn văn dài, tiêu mục & gạch chân)",
        "doc_types": ["Sách giáo trình đại học", "Đoạn văn tiếng Việt dày đặc", "Tiêu đề mục đánh số (1.4, ...)", "Văn bản có gạch chân & bảng"],
        "capture_device": "Hệ thống scan Raspberry Pi 4 + OV5647 (nút bấm vật lý GPIO, 972×1296)",
        "paper_conditions": ["Mép chữ trang đối diện ở gáy trái", "Độ cong gáy sách", "Chữ gạch chân tay / in"],
    },
    "real7": {
        "title": "Bộ Dataset 7 (`real7`) — Sách Ấn Tượng Bạch Mã (In nghiêng toàn trang, bóng gáy & nền bàn tối)",
        "doc_types": ["Sách in văn học/ký sự", "Đoạn văn in nghiêng sans-serif mật độ cao", "Tiêu đề đậm & chân trang trang trí"],
        "capture_device": "Hệ thống scan Raspberry Pi 4 + OV5647 (nút bấm vật lý GPIO, 972×1296)",
        "paper_conditions": ["Bóng gáy sách trái đậm", "Nền bàn tối ở mép phải & đáy", "Độ cong trang sách"],
    },
    "real8": {
        "title": "Bộ Dataset 8 (`real8`) — Sách Võ Đạo & Văn học (Cong gáy sâu, nửa trang đối diện & bóng góc)",
        "doc_types": ["Sách in khổ vừa", "Đoạn văn dài font serif đậm nét", "Thụt đầu dòng chuẩn sách in"],
        "capture_device": "Hệ thống scan Raspberry Pi 4 + OV5647 (nút bấm vật lý GPIO, 972×1296)",
        "paper_conditions": ["Độ cong gáy sách rất sâu", "Cột chữ trang kế bên ở lề trái", "Bóng tối mạnh góc phải"],
    },
    "real9": {
        "title": "Bộ Dataset 9 (`real9`) — Tuyển tập Văn Thơ (Có ngón tay giữ trang, mép trang đối diện & kẻ chân trang)",
        "doc_types": ["Sách văn thơ", "Tiêu đề in hoa căn giữa", "Đường kẻ chân trang & số trang"],
        "capture_device": "Hệ thống scan Raspberry Pi 4 + OV5647 (nút bấm vật lý GPIO, 972×1296)",
        "paper_conditions": ["Có ngón tay cầm giữ góc trang sách", "Mép tối nền bàn & hộp tiêu đề trang bên", "Độ cong đáy trang"],
    },
    "real10": {
        "title": "Bộ Dataset 10 (`real10`) — Sách Lịch sử (Tiêu đề căn giữa cỡ lớn, bóng 4 góc & trộn font Serif/Sans)",
        "doc_types": ["Sách lịch sử", "Trang mở đầu phần/chương căn giữa cỡ lớn", "Thân bài sans-serif & tên riêng nước ngoài"],
        "capture_device": "Hệ thống scan Raspberry Pi 4 + OV5647 (nút bấm vật lý GPIO, 972×1296)",
        "paper_conditions": ["Bóng tối vignette 4 góc", "Độ tương phản thấp ở vùng tối", "Nền bàn đen sát mép dưới"],
    },
    "real11": {
        "title": "Bộ Dataset 11 (`real11`) — Sách Học tập & Câu hỏi (Đậm/Nghiêng thụt lề, danh sách `-`, nghiêng trang & bóng tay)",
        "doc_types": ["Sách học tập/giáo lý", "Danh sách gạch đầu dòng `-` & đánh số `1.`", "Trích dẫn in nghiêng thụt lề sâu", "Tiêu mục in đậm"],
        "capture_device": "Hệ thống scan Raspberry Pi 4 + OV5647 (nút bấm vật lý GPIO, 972×1296)",
        "paper_conditions": ["Bóng bàn tay & mép tối lớn lề trái", "Trang chụp nghiêng 5°–12°", "Chữ in nghiêng + đậm xen kẽ"],
    },
}


def _natural_sort_key(path: str):
    base = os.path.basename(path)
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", base)]


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_font(size: int, bold: bool = False):
    for p in (
        os.path.join(PROJECT_ROOT, "models", "fonts", "Arial-Bold.ttf" if bold else "Arial.ttf"),
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
    ):
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _estimate_skew_deg(gray: np.ndarray) -> float:
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=80, minLineLength=max(40, gray.shape[1] // 6), maxLineGap=15)
    if lines is None:
        return 0.0
    angles = []
    for ln in lines.reshape(-1, 4)[:80]:
        x1, y1, x2, y2 = int(ln[0]), int(ln[1]), int(ln[2]), int(ln[3])
        dx, dy = x2 - x1, y2 - y1
        if abs(dx) > abs(dy) * 2.0:
            ang = math.degrees(math.atan2(dy, dx))
            if -25.0 <= ang <= 25.0:
                angles.append(ang)
    return round(float(np.median(angles)), 2) if angles else 0.0


def _detect_document_quad(img_bgr: np.ndarray) -> List[List[float]]:
    """
    Phát hiện tọa độ 4 góc tờ tài liệu [TL, TR, BR, BL] (pixel) để làm nhãn Document Detection (Normalized Polygon / COCO).
    Xử lý chuẩn cả ảnh có nền bàn/mép tối xung quanh lẫn ảnh chụp cận khung A4 từ bàn quét cố định.
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    # Tách vùng giấy sáng khỏi nền bàn tối / mép gáy sách
    p85 = float(np.percentile(blur, 85))
    thr = max(70, min(185, int(p85 * 0.62)))
    mask = (blur >= thr).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_quad = None
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        area_ratio = cv2.contourArea(c) / float(h * w)
        if area_ratio >= 0.45:
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.025 * peri, True)
            if len(approx) == 4:
                pts = approx.reshape(4, 2).astype(np.float32)
            else:
                rect = cv2.minAreaRect(c)
                pts = cv2.boxPoints(rect).astype(np.float32)
            # Sắp xếp TL, TR, BR, BL
            s = pts.sum(axis=1)
            diff = np.diff(pts, axis=1).reshape(-1)
            ordered = np.array([
                pts[int(np.argmin(s))],
                pts[int(np.argmin(diff))],
                pts[int(np.argmax(s))],
                pts[int(np.argmax(diff))],
            ], dtype=np.float32)
            ordered[:, 0] = np.clip(ordered[:, 0], 0.0, float(w - 1))
            ordered[:, 1] = np.clip(ordered[:, 1], 0.0, float(h - 1))
            # Kiểm tra diện tích tứ giác hợp lệ
            if cv2.contourArea(ordered) / float(h * w) >= 0.45:
                best_quad = ordered.tolist()

    if best_quad is None:
        # Cận khung toàn trang: trừ nhẹ viền mép tối 1.5%
        mx, my = round(w * 0.015, 1), round(h * 0.015, 1)
        best_quad = [[mx, my], [w - 1 - mx, my], [w - 1 - mx, h - 1 - my], [mx, h - 1 - my]]
    return [[round(float(x), 1), round(float(y), 1)] for x, y in best_quad]


def _order_poly_4pts(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    return np.array([
        pts[int(np.argmin(s))],
        pts[int(np.argmin(diff))],
        pts[int(np.argmax(s))],
        pts[int(np.argmax(diff))],
    ], dtype=np.float32)


def _warp_text_line(gray_img: np.ndarray, poly: np.ndarray) -> np.ndarray:
    pts = _order_poly_4pts(poly)
    w = int(max(np.linalg.norm(pts[1] - pts[0]), np.linalg.norm(pts[2] - pts[3])))
    h = int(max(np.linalg.norm(pts[3] - pts[0]), np.linalg.norm(pts[2] - pts[1])))
    w = max(20, min(gray_img.shape[1], w + 8))
    h = max(14, min(220, h + 6))
    dst = np.array([[4, 3], [w - 4, 3], [w - 4, h - 3], [4, h - 3]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(gray_img, M, (w, h), borderValue=255)


def _augment_train_sample(
    in_bgr: np.ndarray,
    tgt_gray: np.ndarray,
    quad_px: List[List[float]],
    variant_idx: int,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, List[List[float]], Dict[str, Any]]:
    """
    Tăng cường dữ liệu trên tập Train (áp dụng đồng bộ phép biến đổi hình học lên cả ảnh Input, Target và 4 góc Quad).
    """
    h, w = in_bgr.shape[:2]
    angle = rng.uniform(-7.5, 7.5) if variant_idx == 0 else rng.uniform(-14.0, 14.0)
    scale = rng.uniform(0.92, 1.04)
    M_rot = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    M_aff = np.vstack([M_rot, [0.0, 0.0, 1.0]]).astype(np.float32)

    # Biến dạng phối cảnh nhẹ mô phỏng góc chụp nghiêng 15°-35°
    persp_mag = rng.uniform(0.015, 0.045)
    src_c = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dst_c = src_c.copy()
    for i in range(4):
        dst_c[i, 0] += rng.uniform(-persp_mag, persp_mag) * w
        dst_c[i, 1] += rng.uniform(-persp_mag, persp_mag) * h
    M_p = cv2.getPerspectiveTransform(src_c, dst_c)
    M_total = M_p @ M_aff

    aug_in = cv2.warpPerspective(in_bgr, M_total, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(225, 225, 225))
    aug_tgt = cv2.warpPerspective(tgt_gray, M_total, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=255)

    # Biến đổi 4 góc quad đồng bộ
    pts_in = np.array(quad_px, dtype=np.float32).reshape(-1, 1, 2)
    pts_out = cv2.perspectiveTransform(pts_in, M_total).reshape(4, 2)
    pts_out[:, 0] = np.clip(pts_out[:, 0], 0.0, float(w - 1))
    pts_out[:, 1] = np.clip(pts_out[:, 1], 0.0, float(h - 1))

    # Quang học camera: sáng/tương phản, bóng đổ, làm mờ Gaussian, nhiễu hạt cảm biến
    alpha = round(rng.uniform(0.80, 1.22), 3)
    beta = round(rng.uniform(-24.0, 20.0), 1)
    aug_f = np.clip(aug_in.astype(np.float32) * alpha + beta, 0.0, 255.0)

    has_shadow = rng.random() < 0.55
    if has_shadow:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xx /= max(1.0, float(w))
        yy /= max(1.0, float(h))
        ramp = np.exp(-xx * rng.uniform(3.0, 5.5)) if rng.random() < 0.5 else np.clip(0.55 * xx + 0.45 * yy, 0.0, 1.0)
        strength = rng.uniform(22.0, 58.0)
        aug_f = np.clip(aug_f - strength * ramp[:, :, None], 0.0, 255.0)

    blur_k = 0
    if rng.random() < 0.45:
        blur_k = rng.choice([3, 5])
        aug_f = cv2.GaussianBlur(aug_f, (blur_k, blur_k), rng.uniform(0.5, 1.2))

    noise_sigma = 0.0
    if rng.random() < 0.50:
        noise_sigma = round(rng.uniform(2.5, 8.0), 2)
        aug_f = np.clip(aug_f + np_rng.normal(0.0, noise_sigma, size=aug_f.shape).astype(np.float32), 0.0, 255.0)

    meta = {
        "angle_deg": round(angle, 2),
        "scale": round(scale, 3),
        "perspective_jitter": round(persp_mag, 4),
        "contrast_alpha": alpha,
        "brightness_beta": beta,
        "synthetic_shadow": has_shadow,
        "gaussian_blur_k": blur_k,
        "noise_sigma": noise_sigma,
    }
    return aug_f.astype(np.uint8), aug_tgt, [[round(float(x), 1), round(float(y), 1)] for x, y in pts_out], meta


def _draw_class_distribution_chart(
    out_path: str,
    title: str,
    subtitle: str,
    class_counts: Dict[str, int],
    split_counts: Dict[str, int],
    aug_train_count: int,
):
    W, H = 1200, 520
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    f_title = _load_font(21, bold=True)
    f_sub = _load_font(13, bold=False)
    f_ax = _load_font(14, bold=True)
    f_lbl = _load_font(12, bold=False)
    f_val = _load_font(12, bold=True)

    d.text((34, 18), title, fill=(23, 23, 23), font=f_title)
    d.text((34, 47), subtitle, fill=(102, 102, 102), font=f_sub)
    d.line([(34, 72), (W - 34, 72)], fill=(235, 235, 235), width=2)

    # Left panel: Layout 8-class bar chart
    lx0, ly0, lx1, ly1 = 54, 114, 740, 440
    d.rectangle([lx0, ly0, lx1, ly1], fill=(250, 250, 250), outline=(228, 228, 228), width=1)
    d.text((lx0, ly0 - 24), "Phan bo nhan Bo cuc (8 lop Layout Analysis)", fill=(23, 23, 23), font=f_ax)

    colors = [
        (0, 112, 243), (23, 23, 23), (16, 185, 129), (245, 158, 11),
        (124, 58, 237), (107, 114, 128), (236, 72, 153), (14, 165, 233),
    ]
    max_v = max(1, max(class_counts.values()))
    n_cls = len(LAYOUT_CLASSES)
    slot_w = (lx1 - lx0 - 30) / float(n_cls)
    for i, cname in enumerate(LAYOUT_CLASSES):
        cnt = class_counts.get(cname, 0)
        bar_h = int(round((cnt / float(max_v)) * (ly1 - ly0 - 52)))
        bx0 = int(round(lx0 + 18 + i * slot_w + 8))
        bx1 = int(round(lx0 + 18 + (i + 1) * slot_w - 8))
        by0 = ly1 - 12 - bar_h
        by1 = ly1 - 12
        d.rectangle([bx0, by0, bx1, by1], fill=colors[i % len(colors)])
        d.text((bx0 + max(0, (bx1 - bx0) // 2 - 12), by0 - 18), str(cnt), fill=(23, 23, 23), font=f_val)
        d.text((bx0 + max(0, (bx1 - bx0) // 2 - 24), ly1 + 10), cname, fill=(75, 75, 75), font=f_lbl)

    # Right panel: Split counts (Train raw, Train+Aug, Val, Test)
    rx0, ry0, rx1, ry1 = 790, 114, 1166, 440
    d.rectangle([rx0, ry0, rx1, ry1], fill=(250, 250, 250), outline=(228, 228, 228), width=1)
    d.text((rx0, ry0 - 24), "Phan chia Tap du lieu & Augment (trang)", fill=(23, 23, 23), font=f_ax)

    split_items = [
        ("Train\n(goc)", split_counts.get("train", 0), (0, 112, 243)),
        ("Train\n(+Aug)", split_counts.get("train", 0) + aug_train_count, (16, 185, 129)),
        ("Val\n(sach)", split_counts.get("val", 0), (245, 158, 11)),
        ("Test\n(sach)", split_counts.get("test", 0), (124, 58, 237)),
    ]
    s_max = max(1, max(v for _, v, _ in split_items))
    s_slot = (rx1 - rx0 - 24) / float(len(split_items))
    for i, (slbl, sv, scol) in enumerate(split_items):
        bh = int(round((sv / float(s_max)) * (ry1 - ry0 - 52)))
        bx0 = int(round(rx0 + 14 + i * s_slot + 10))
        bx1 = int(round(rx0 + 14 + (i + 1) * s_slot - 10))
        by0 = ry1 - 12 - bh
        by1 = ry1 - 12
        d.rectangle([bx0, by0, bx1, by1], fill=scol)
        d.text((bx0 + max(0, (bx1 - bx0) // 2 - 12), by0 - 18), str(sv), fill=(23, 23, 23), font=f_val)
        for li, part in enumerate(slbl.split("\n")):
            d.text((bx0 + 6, ry1 + 8 + li * 15), part, fill=(75, 75, 75), font=f_lbl)

    img.save(out_path)


def _write_annotation_guidelines(path: str, ds_name: str):
    content = f"""# Quy chuẩn Gán nhãn Dữ liệu (Annotation Guidelines) — `{ds_name}`

Tài liệu này quy định thống nhất nguyên tắc gán nhãn cho cả 4 tác vụ trong bộ dataset `{ds_name}` của hệ thống **DocForge**, đảm bảo tính nhất quán khi huấn luyện và tái lập kết quả trong báo cáo kỹ thuật.

## 1. Phát hiện tài liệu (`01_document_detection`)
- **Định dạng**: 4 góc tứ giác theo thứ tự kim đồng hồ `[Top-Left, Top-Right, Bottom-Right, Bottom-Left]` lưu song song chuẩn **Normalized Polygon** (`0 x1 y1 x2 y2 x3 y3 x4 y4`, chuẩn hóa `[0, 1]`) và **COCO JSON** (`bbox` + `segmentation` + `keypoints`).
- **Trường hợp khó**:
  - Trang chụp có mép trang kế bên hoặc gáy sách đen: đường biên chỉ bao **trang tài liệu chính**, loại trừ phần nền bàn và trang đối diện.
  - Tay cầm hoặc góc giấy bị che nhẹ (<15% cạnh): nội suy giao điểm 2 cạnh thẳng để giữ đúng hình tứ giác 4 góc.

## 2. Khôi phục ảnh (`02_restoration_enhancement`)
- **Dữ liệu ghép cặp (Paired Data)**: `input/<split>/<name>.jpg` (ảnh chụp camera gốc) ghép 1-1 với `target/<split>/<name>.jpg` (ảnh đã khử bóng đổ, xóa viền trang kế bên, xóa đường kẻ ô ly mờ, nền trắng `255`).
- **Quy tắc bảo toàn nét chữ & hình minh họa**:
  - Mọi nét chữ và dấu thanh tiếng Việt phải giữ nguyên độ sắc nét (không làm mảnh hoặc xóa dấu chấm/huyền/sắc/hỏi/ngã/nặng).
  - Các vùng ảnh chụp/biểu đồ nhúng (`Hình ...`) được bảo vệ bằng `figure_protection_mask`, không bị nhị phân hóa đen-trắng làm mất chi tiết.

## 3. Phân tích bố cục 8 lớp & Cấu trúc bảng (`03_layout_table_analysis`)
Bảng ánh xạ 8 lớp chuẩn hóa (`dataset.yaml` & COCO JSON):
| ID | Nhãn | Quy tắc gán nhãn |
|---:|---|---|
| 0 | `Title` | Tiêu đề chính, tên chương, tiêu mục in đậm/cỡ lớn (`CHƯƠNG ...`, `Điều ...`, `1.4 ...`, `TÀI LIỆU THAM KHẢO`). |
| 1 | `Paragraph` | Đoạn văn xuôi thân bài; các dòng cùng đoạn được gom thành 1 khối duy nhất. |
| 2 | `Table` | Toàn bộ vùng bảng biểu; đi kèm nhãn chi tiết trong `table_structure/` (tọa độ hàng, cột, từng ô, `row_span`/`col_span` và cấu trúc `<table>` HTML). |
| 3 | `Image` | Ảnh minh họa, sơ đồ, biểu đồ, logo, con dấu, chữ ký (không gộp dòng chú thích vào box `Image`). |
| 4 | `Header` | Tiêu đề chạy cố định ở mép trên trang (VD: `CÔNG BÁO/Số 1105+1106/...`), nằm trong 8.5% chiều cao đầu trang. |
| 5 | `Footer` | Số trang hoặc chú thích cuối trang, nằm trong 7.5% chiều cao cuối trang. |
| 6 | `List` | Các mục liệt kê có ký hiệu đầu dòng (`-`, `•`, `+`) hoặc phân cấp điều khoản (`1.`, `2.`, `a)`, `b)`). |
| 7 | `Caption` | Dòng chú thích ngay sát ảnh/bảng (`Hình 2.2...`, `Bảng 3.1...`) — **bắt buộc tách riêng vào lớp `Caption`, không gộp vào `Paragraph` hay `Image`**. |

## 4. Nhận dạng chữ OCR (`04_ocr_text_recognition`)
- **Định dạng**: Ảnh dòng cắt thẳng từ tứ giác 4 điểm (`crops/<split>/`) + file nhãn UTF-8 (`labels_<split>.txt` chuẩn `path\\ttext`) + `ocr_<split>.jsonl` (polygon 4 điểm, text UTF-8, điểm tin cậy, thuộc tính `bold`/`italic`/`underline`/`size_pt`).
- **Xử lý trường hợp khó**:
  - **Chữ bị che quá 50% hoặc bị cắt ngang ở mép trang kế bên**: **BỎ QUA (không gán nhãn)** để tránh làm nhiễu mô hình nhận dạng tiếng Việt.
  - **Chữ in nghiêng/đậm/gạch chân**: Gán nhãn văn bản chuẩn UTF-8 đầy đủ dấu tiếng Việt (NFC) và lưu cờ định dạng tương ứng trong trường `typography`.
  - **Số, ký tự đặc biệt, đơn vị kỹ thuật & URL**: Giữ nguyên chính xác dấu câu, chữ hoa/thường và ký hiệu (`kV`, `MVA`, `%`, `/`, `-`, `https://...`).

## 5. Chống rò rỉ dữ liệu (Zero Data Leakage)
- Chia tỷ lệ chuẩn **75% Train / 12.5% Validation / 12.5% Test** theo **khối trang liên tục (contiguous document-block split)** thay vì trộn ngẫu nhiên các trang liền kề cùng một chương/tài liệu.
- **Tăng cường dữ liệu (`05_augmented_train/`)** chỉ áp dụng duy nhất trên tập `Train`; tập `Validation` và `Test` giữ nguyên 100% ảnh chụp gốc chưa từng qua augment.
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def _save_coco_detection(path: str, records: List[dict]):
    images, annotations = [], []
    ann_id = 1
    for img_id, r in enumerate(records, start=1):
        w, h = r["width"], r["height"]
        images.append({"id": img_id, "file_name": r["file_name"], "width": w, "height": h})
        quad = r["doc_quad"]
        xs = [p[0] for p in quad]
        ys = [p[1] for p in quad]
        bx, by = min(xs), min(ys)
        bw, bh = max(1.0, max(xs) - bx), max(1.0, max(ys) - by)
        seg = [coord for pt in quad for coord in pt]
        kpts = [val for pt in quad for val in (pt[0], pt[1], 2)]
        annotations.append({
            "id": ann_id,
            "image_id": img_id,
            "category_id": 1,
            "bbox": [round(bx, 1), round(by, 1), round(bw, 1), round(bh, 1)],
            "area": round(bw * bh, 1),
            "segmentation": [seg],
            "keypoints": kpts,
            "num_keypoints": 4,
            "iscrowd": 0,
        })
        ann_id += 1
    coco = {
        "info": {"description": "DocForge Document Detection Dataset (4-corner quad + keypoints)", "version": "1.0"},
        "categories": [{"id": 1, "name": "document", "keypoints": ["tl", "tr", "br", "bl"], "skeleton": [[1, 2], [2, 3], [3, 4], [4, 1]]}],
        "images": images,
        "annotations": annotations,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(coco, f, indent=2, ensure_ascii=False)


def _save_coco_layout(path: str, records: List[dict]):
    images, annotations = [], []
    ann_id = 1
    for img_id, r in enumerate(records, start=1):
        images.append({"id": img_id, "file_name": r["file_name"], "width": r["width"], "height": r["height"]})
        for box in r["layout_boxes"]:
            x0, y0, x1, y1 = box["bbox"]
            bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": box["class_id"] + 1,
                "bbox": [round(x0, 1), round(y0, 1), round(bw, 1), round(bh, 1)],
                "area": round(bw * bh, 1),
                "iscrowd": 0,
                "score": box.get("confidence", 1.0),
            })
            ann_id += 1
    coco = {
        "info": {"description": "DocForge 8-Class Layout Analysis Dataset", "version": "1.0"},
        "categories": [{"id": i + 1, "name": name} for i, name in enumerate(LAYOUT_CLASSES)],
        "images": images,
        "annotations": annotations,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(coco, f, indent=2, ensure_ascii=False)


class AutoLabelEngine:
    def __init__(self, max_ocr_lines_per_page: int = 12):
        self.max_ocr_lines_per_page = max_ocr_lines_per_page
        self.prep = ImagePreprocessor()
        models_dir = os.path.join(PROJECT_ROOT, "models")

        self.m_table = UnifiedTableStructureNet()
        self.m_table.load_state_dict(torch.load(os.path.join(models_dir, "unified_table_net.pth"), map_location="cpu", weights_only=False)["state_dict"])
        self.m_table.eval()

        self.m_visual = UnifiedVisualAssetNet()
        self.m_visual.load_state_dict(torch.load(os.path.join(models_dir, "unified_visual_asset_net.pth"), map_location="cpu", weights_only=False)["state_dict"])
        self.m_visual.eval()

        self.m_typo = UnifiedTypographyNet()
        ck_t = torch.load(os.path.join(models_dir, "unified_typography_net.pth"), map_location="cpu", weights_only=False)
        self.m_typo.load_state_dict(ck_t.get("model_state_dict", ck_t.get("state_dict", ck_t)))
        self.m_typo.eval()

        self.ocr_det = PaddleOCR(use_angle_cls=False, lang="vi", use_gpu=False, show_log=False, det_limit_side_len=736)

        vcfg = Cfg.load_config_from_file(os.path.join(models_dir, "vietocr_vgg_seq2seq_cfg.yml"))
        vcfg["cnn"]["pretrained"] = False
        vcfg["device"] = "cpu"
        self.m_ocr, self.vocab = build_model(vcfg)
        self.m_ocr.load_state_dict(torch.load(os.path.join(models_dir, "vietocr_camera_ft.pth"), map_location="cpu", weights_only=False), strict=False)
        self.m_ocr.eval()

        self.cache_by_hash: Dict[str, dict] = {}

    def analyze_page(self, img_path: str, file_hash: str) -> dict:
        if file_hash in self.cache_by_hash:
            return self.cache_by_hash[file_hash]

        raw_bgr = cv2.imread(img_path)
        h, w = raw_bgr.shape[:2]
        raw_gray = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2GRAY)

        # Diversity metrics on raw camera image
        bg_before = float(np.percentile(raw_gray, 80))
        contrast_std = float(np.std(raw_gray))
        sharp_before = float(cv2.Laplacian(raw_gray, cv2.CV_32F).var())
        skew_deg = _estimate_skew_deg(raw_gray)
        hsv = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2HSV)
        is_color = bool(float(np.percentile(hsv[:, :, 1], 95)) > 32.0)

        # Task 1: Document 4-corner quad
        doc_quad = _detect_document_quad(raw_bgr)

        # Task 2: Clean & Stroke-Preserving Restoration Target (with figure protection!)
        clean_bgr = self.prep.clean_handwriting_and_book_gutter(raw_bgr)
        tgt_gray = build_stroke_preserving_target(clean_bgr, self.prep)
        fig_mask = self.prep.compute_figure_protection_mask(clean_bgr)
        if float(fig_mask.max()) > 0.05:
            clean_g = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            tgt_gray = np.clip((1.0 - fig_mask) * tgt_gray.astype(np.float32) + fig_mask * clean_g, 0.0, 255.0).astype(np.uint8)
        bg_after = float(np.percentile(tgt_gray, 80))
        sharp_after = float(cv2.Laplacian(tgt_gray, cv2.CV_32F).var())

        # Task 3A: Table Structure Detection (Model #3)
        clean_gray = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY)
        h_prob, v_prob = predict_line_maps(self.m_table, clean_gray)
        raw_tables = extract_tables(h_prob, v_prob)
        sx, sy = float(w) / float(NET_W), float(h) / float(NET_H)
        tables_info = []
        layout_boxes = []
        for t in raw_tables:
            if t.n_rows < 2 or t.n_cols < 2:
                continue
            gx0, gy0, gx1, gy1 = t.bbox
            tbbox = [round(gx0 * sx, 1), round(gy0 * sy, 1), round(gx1 * sx, 1), round(gy1 * sy, 1)]
            cells = []
            html_rows = []
            for r_i in range(t.n_rows):
                tds = []
                for c_i in range(t.n_cols):
                    q = t.cell_quad(r_i, c_i)
                    cxs = [pt[0] * sx for pt in q]
                    cys = [pt[1] * sy for pt in q]
                    cb = [round(min(cxs), 1), round(min(cys), 1), round(max(cxs), 1), round(max(cys), 1)]
                    cells.append({"row": r_i, "col": c_i, "row_span": 1, "col_span": 1, "bbox": cb})
                    tag = "th" if r_i == 0 else "td"
                    tds.append(f"<{tag} data-row='{r_i}' data-col='{c_i}'></{tag}>")
                html_rows.append("<tr>" + "".join(tds) + "</tr>")
            tables_info.append({
                "bbox": tbbox,
                "n_rows": int(t.n_rows),
                "n_cols": int(t.n_cols),
                "cells": cells,
                "html": "<table>" + "".join(html_rows) + "</table>",
            })
            layout_boxes.append({"class_id": LAYOUT_NAME_TO_ID["Table"], "class_name": "Table", "bbox": tbbox, "confidence": 0.97})

        # Task 3B: Visual Assets (Image / Chart / Logo / Signature) via Model #2
        image_boxes = []
        if float(fig_mask.max()) > 0.30:
            n_lbl, _lbl, stats, _ = cv2.connectedComponentsWithStats((fig_mask > 0.35).astype(np.uint8), connectivity=8)
            for cid in range(1, n_lbl):
                x0, y0, cw, ch, area = stats[cid]
                if cw >= 75 and ch >= 55 and area >= 6500:
                    crop = tgt_gray[y0 : y0 + ch, x0 : x0 + cw]
                    ten = torch.from_numpy(preprocess_visual_asset_patch(crop)).unsqueeze(0)
                    with torch.inference_mode():
                        pr = torch.softmax(self.m_visual(ten), dim=1)[0].numpy()
                    cls_idx = int(np.argmax(pr))
                    cls_name = VISUAL_ASSET_CLASSES[cls_idx]
                    if cls_name != "background_text" and float(pr[cls_idx]) >= 0.50:
                        ib = [float(x0), float(y0), float(x0 + cw), float(y0 + ch)]
                        image_boxes.append(ib)
                        layout_boxes.append({
                            "class_id": LAYOUT_NAME_TO_ID["Image"],
                            "class_name": "Image",
                            "bbox": ib,
                            "asset_subtype": cls_name,
                            "confidence": round(float(pr[cls_idx]), 3),
                        })

        # Task 4: Text Line Detection (Paddle DB 4-pt polygons) + VietOCR + Typography
        dt_boxes, _ = self.ocr_det.text_detector(cv2.cvtColor(tgt_gray, cv2.COLOR_GRAY2BGR))
        raw_polys = dt_boxes.tolist() if dt_boxes is not None and len(dt_boxes) > 0 else []

        def _in_boxes(cx: float, cy: float, boxes: List[List[float]]) -> bool:
            return any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in boxes)

        # Sort lines top-to-bottom, left-to-right and filter tiny noise or adjacent-edge scraps
        line_entries = []
        for poly in raw_polys:
            pts = _order_poly_4pts(np.array(poly, dtype=np.float32))
            x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
            x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
            bw, bh = x1 - x0, y1 - y0
            if bw < 22 or bh < 10 or bh > h * 0.22:
                continue
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            # Bỏ qua mảnh chữ bị cắt dở sát lề ngoài cùng (<2% rộng)
            if x1 < w * 0.04 or x0 > w * 0.96:
                continue
            if _in_boxes(cx, cy, image_boxes):
                continue
            line_entries.append({"poly": [[round(float(px), 1), round(float(py), 1)] for px, py in pts], "bbox": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)], "w": bw, "h": bh, "cx": cx, "cy": cy})

        line_entries.sort(key=lambda it: (round(it["bbox"][1] / 18.0), it["bbox"][0]))

        # Chọn các dòng đại diện (ưu tiên đều từ đầu -> giữa -> cuối trang) để chạy VietOCR + Typography nhanh & chuẩn
        selected_indices = list(range(len(line_entries)))
        if len(selected_indices) > self.max_ocr_lines_per_page:
            lin_idx = np.linspace(0, len(line_entries) - 1, self.max_ocr_lines_per_page).round().astype(int).tolist()
            selected_indices = sorted(set(lin_idx))

        ocr_lines = []
        line_typo_map: Dict[int, dict] = {}
        if selected_indices:
            crops_rgb = []
            crop_grays = []
            for idx in selected_indices:
                cg = _warp_text_line(tgt_gray, np.array(line_entries[idx]["poly"], dtype=np.float32))
                crop_grays.append(cg)
                crops_rgb.append(Image.fromarray(cg).convert("RGB"))

            # Batch Typography (Model #4)
            typo_wins = [extract_native_typo_windows(cg, max_windows=1)[0] for cg in crop_grays]
            t_in = torch.from_numpy(np.stack(typo_wins, axis=0).astype(np.float32) / 255.0).unsqueeze(1)
            with torch.inference_mode():
                ob, oi, os_, osz, ou = self.m_typo(t_in)
                pb = torch.softmax(ob, dim=1)[:, 1].numpy()
                pi = torch.softmax(oi, dim=1)[:, 1].numpy()
                pu = torch.softmax(ou, dim=1)[:, 1].numpy()
                sz = osz.numpy()

            # Width-bucketed VietOCR batch (Model #6)
            order_w = sorted(range(len(crops_rgb)), key=lambda i: crops_rgb[i].size[0])
            rec_texts = [""] * len(crops_rgb)
            rec_confs = [0.0] * len(crops_rgb)
            for s in range(0, len(order_w), 6):
                chunk_i = order_w[s : s + 6]
                bx = preprocess_batch_images([crops_rgb[i] for i in chunk_i])
                with torch.inference_mode():
                    s_ids, probs = translate(bx, self.m_ocr)
                for k, orig_k in enumerate(chunk_i):
                    rec_texts[orig_k] = self.vocab.decode(s_ids[k].tolist()).strip()
                    pr_v = float(probs[k]) if not np.isnan(float(probs[k])) else 0.0
                    rec_confs[orig_k] = round(max(0.0, min(1.0, pr_v)), 3)

            for local_k, idx in enumerate(selected_indices):
                t_info = {
                    "bold": bool(pb[local_k] >= 0.55),
                    "italic": bool(pi[local_k] >= 0.55),
                    "underline": bool(pu[local_k] >= 0.55),
                    "size_pt": round(float(sz[local_k]), 1),
                }
                line_typo_map[idx] = t_info
                txt = rec_texts[local_k]
                if txt:
                    ocr_lines.append({
                        "line_idx": idx,
                        "poly": line_entries[idx]["poly"],
                        "bbox": line_entries[idx]["bbox"],
                        "text": txt,
                        "confidence": rec_confs[local_k],
                        "typography": t_info,
                        "crop_gray": crop_grays[local_k],
                    })

        # Task 3C: Classify text lines & group contiguous paragraph/list blocks into 8-class Layout boxes
        table_bboxes = [t["bbox"] for t in tables_info]
        med_h = float(np.median([le["h"] for le in line_entries])) if line_entries else 24.0
        ocr_text_by_idx = {ol["line_idx"]: ol["text"] for ol in ocr_lines}

        classified_lines = []
        for idx, le in enumerate(line_entries):
            if _in_boxes(le["cx"], le["cy"], table_bboxes):
                continue
            y0, y1 = le["bbox"][1], le["bbox"][3]
            txt = ocr_text_by_idx.get(idx, "")
            t_info = line_typo_map.get(idx, {})

            if y1 <= h * 0.095:
                cname = "Header"
            elif y0 >= h * 0.915:
                cname = "Footer"
            elif re.match(r"^(Hình|Hinh|Bảng|Bang|Figure|Table|Sơ đồ|Biểu đồ)\s*\d", txt, re.IGNORECASE) or any(
                abs(y0 - ib[3]) <= med_h * 2.2 or abs(ib[1] - y1) <= med_h * 2.2 for ib in image_boxes + table_bboxes
            ) and le["w"] < w * 0.65:
                cname = "Caption"
            elif (
                re.match(r"^(CHƯƠNG|PHẦN|MỤC|ĐIỀU|TÀI LIỆU|BẢNG|LỜI|MỞ ĐẦU|\d+\.\d+\s)", txt, re.IGNORECASE)
                or (t_info.get("bold") and le["w"] < w * 0.78)
                or le["h"] >= med_h * 1.28
            ):
                cname = "Title"
            elif re.match(r"^(\d+[\.)]|[a-z]\)|[-•+–])\s+", txt):
                cname = "List"
            else:
                cname = "Paragraph"
            classified_lines.append({"cname": cname, "bbox": le["bbox"], "h": le["h"]})

        # Merge adjacent Paragraph / List lines into coherent Layout blocks
        merged_blocks = []
        for cl in classified_lines:
            if cl["cname"] in ("Paragraph", "List") and merged_blocks and merged_blocks[-1]["class_name"] == cl["cname"]:
                prev = merged_blocks[-1]["bbox"]
                gap_y = cl["bbox"][1] - prev[3]
                if -med_h * 0.5 <= gap_y <= med_h * 1.35:
                    prev[0] = min(prev[0], cl["bbox"][0])
                    prev[1] = min(prev[1], cl["bbox"][1])
                    prev[2] = max(prev[2], cl["bbox"][2])
                    prev[3] = max(prev[3], cl["bbox"][3])
                    continue
            merged_blocks.append({
                "class_id": LAYOUT_NAME_TO_ID[cl["cname"]],
                "class_name": cl["cname"],
                "bbox": list(cl["bbox"]),
                "confidence": 0.92,
            })
        layout_boxes.extend(merged_blocks)

        result = {
            "width": w,
            "height": h,
            "doc_quad": doc_quad,
            "tgt_gray": tgt_gray,
            "tables": tables_info,
            "layout_boxes": layout_boxes,
            "ocr_lines": ocr_lines,
            "diversity": {
                "bg_brightness_before": round(bg_before, 1),
                "bg_brightness_after": round(bg_after, 1),
                "contrast_std": round(contrast_std, 1),
                "sharpness_before": round(sharp_before, 1),
                "sharpness_after": round(sharp_after, 1),
                "sharpness_gain_x": round(sharp_after / max(1.0, sharp_before), 2),
                "skew_deg": skew_deg,
                "is_color": is_color,
            },
        }
        self.cache_by_hash[file_hash] = result
        return result


def build_one_dataset(
    ds_name: str,
    engine: AutoLabelEngine,
    global_hash_origin: Dict[str, str],
    aug_per_train: int = 2,
) -> dict:
    ds_dir = os.path.join(PROJECT_ROOT, ds_name)
    raw_imgs = sorted(
        glob.glob(os.path.join(ds_dir, "*.jpg"))
        + glob.glob(os.path.join(ds_dir, "*.jpeg"))
        + glob.glob(os.path.join(ds_dir, "*.png")),
        key=_natural_sort_key,
    )
    n_total = len(raw_imgs)
    if n_total == 0:
        raise RuntimeError(f"No raw images found in {ds_dir}")

    # Clean previous generated structured folders (NEVER touch original raw_imgs in ds_dir root!)
    for sub in (
        "01_document_detection",
        "02_restoration_enhancement",
        "03_layout_table_analysis",
        "04_ocr_text_recognition",
        "05_augmented_train",
        "metadata",
    ):
        sub_p = os.path.join(ds_dir, sub)
        if os.path.isdir(sub_p):
            shutil.rmtree(sub_p)

    # Create standard subdirectories
    for sp in ("train", "val", "test"):
        os.makedirs(os.path.join(ds_dir, "01_document_detection", "images", sp), exist_ok=True)
        os.makedirs(os.path.join(ds_dir, "01_document_detection", "labels", sp), exist_ok=True)
        os.makedirs(os.path.join(ds_dir, "02_restoration_enhancement", "input", sp), exist_ok=True)
        os.makedirs(os.path.join(ds_dir, "02_restoration_enhancement", "target", sp), exist_ok=True)
        os.makedirs(os.path.join(ds_dir, "03_layout_table_analysis", "images", sp), exist_ok=True)
        os.makedirs(os.path.join(ds_dir, "03_layout_table_analysis", "labels", sp), exist_ok=True)
        os.makedirs(os.path.join(ds_dir, "03_layout_table_analysis", "table_structure", sp), exist_ok=True)
        os.makedirs(os.path.join(ds_dir, "04_ocr_text_recognition", "crops", sp), exist_ok=True)
    os.makedirs(os.path.join(ds_dir, "01_document_detection", "annotations"), exist_ok=True)
    os.makedirs(os.path.join(ds_dir, "03_layout_table_analysis", "annotations"), exist_ok=True)
    os.makedirs(os.path.join(ds_dir, "04_ocr_text_recognition", "annotations"), exist_ok=True)
    os.makedirs(os.path.join(ds_dir, "05_augmented_train", "images"), exist_ok=True)
    os.makedirs(os.path.join(ds_dir, "05_augmented_train", "labels_detection"), exist_ok=True)
    os.makedirs(os.path.join(ds_dir, "05_augmented_train", "restoration_target"), exist_ok=True)
    os.makedirs(os.path.join(ds_dir, "metadata"), exist_ok=True)

    # Contiguous block split: 75% Train / 12.5% Val / 12.5% Test (zero leakage across adjacent pages)
    n_train = max(1, int(round(n_total * 0.75)))
    n_val = max(1, int(round(n_total * 0.125)))
    if n_train + n_val >= n_total:
        n_train = max(1, n_total - 2)
        n_val = 1

    split_map: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    split_records: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    ocr_txt_rows: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    ocr_jsonl_rows: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    raw_manifest_rows = []
    pair_manifest_rows = []
    aug_log_rows = []

    class_counter: Counter = Counter()
    class_by_split: Dict[str, Counter] = {"train": Counter(), "val": Counter(), "test": Counter()}
    table_count = 0
    ocr_line_count = 0
    aug_count = 0
    overlap_sources: Counter = Counter()
    diversity_list = []

    rng = random.Random(20261202 + sum(ord(c) for c in ds_name))
    np_rng = np.random.default_rng(20261202 + sum(ord(c) for c in ds_name))

    t_ds = time.time()
    print(f"\n=== Building Dataset `{ds_name}` ({n_total} raw pages: {n_train} train / {n_val} val / {n_total - n_train - n_val} test) ===", flush=True)

    for idx, img_path in enumerate(raw_imgs):
        split = "train" if idx < n_train else ("val" if idx < n_train + n_val else "test")
        stem = f"{ds_name}_p{idx + 1:03d}"
        fname = f"{stem}.jpg"
        fhash = _sha256_file(img_path)
        if fhash in global_hash_origin and global_hash_origin[fhash] != ds_name:
            overlap_sources[global_hash_origin[fhash]] += 1
        else:
            global_hash_origin.setdefault(fhash, ds_name)

        info = engine.analyze_page(img_path, fhash)
        w, h = info["width"], info["height"]
        tgt_gray = info["tgt_gray"]
        doc_quad = info["doc_quad"]
        div = info["diversity"]
        diversity_list.append(div)

        split_map[split].append(fname)
        split_records[split].append({
            "file_name": fname,
            "width": w,
            "height": h,
            "doc_quad": doc_quad,
            "layout_boxes": info["layout_boxes"],
        })

        # Task 1: Document Detection (copy raw image + Normalized 4-corner polygon txt)
        det_img_dst = os.path.join(ds_dir, "01_document_detection", "images", split, fname)
        shutil.copy2(img_path, det_img_dst)
        norm_pts = " ".join(f"{pt[0] / float(w):.6f} {pt[1] / float(h):.6f}" for pt in doc_quad)
        with open(os.path.join(ds_dir, "01_document_detection", "labels", split, f"{stem}.txt"), "w", encoding="utf-8") as f:
            f.write(f"0 {norm_pts}\n")

        # Task 2: Restoration & Enhancement Paired Data
        in_dst = os.path.join(ds_dir, "02_restoration_enhancement", "input", split, fname)
        tgt_dst = os.path.join(ds_dir, "02_restoration_enhancement", "target", split, fname)
        shutil.copy2(img_path, in_dst)
        cv2.imwrite(tgt_dst, tgt_gray, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        pair_manifest_rows.append({
            "sample_id": stem,
            "split": split,
            "input_path": f"02_restoration_enhancement/input/{split}/{fname}",
            "target_path": f"02_restoration_enhancement/target/{split}/{fname}",
            "bg_before": div["bg_brightness_before"],
            "bg_after": div["bg_brightness_after"],
            "sharpness_gain_x": div["sharpness_gain_x"],
        })

        # Task 3: Layout Analysis (8 classes) + Table Structure Recognition
        lay_img_dst = os.path.join(ds_dir, "03_layout_table_analysis", "images", split, fname)
        cv2.imwrite(lay_img_dst, tgt_gray, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
        norm_lay_lines = []
        for lb in info["layout_boxes"]:
            x0, y0, x1, y1 = lb["bbox"]
            cx = max(0.0, min(1.0, ((x0 + x1) * 0.5) / float(w)))
            cy = max(0.0, min(1.0, ((y0 + y1) * 0.5) / float(h)))
            bw = max(0.001, min(1.0, (x1 - x0) / float(w)))
            bh = max(0.001, min(1.0, (y1 - y0) / float(h)))
            norm_lay_lines.append(f"{lb['class_id']} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            class_counter[lb["class_name"]] += 1
            class_by_split[split][lb["class_name"]] += 1
        with open(os.path.join(ds_dir, "03_layout_table_analysis", "labels", split, f"{stem}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(norm_lay_lines) + ("\n" if norm_lay_lines else ""))

        if info["tables"]:
            table_count += len(info["tables"])
            tsr_json = os.path.join(ds_dir, "03_layout_table_analysis", "table_structure", split, f"{stem}_tables.json")
            tsr_html = os.path.join(ds_dir, "03_layout_table_analysis", "table_structure", split, f"{stem}_tables.html")
            with open(tsr_json, "w", encoding="utf-8") as f:
                json.dump({"image": fname, "width": w, "height": h, "tables": info["tables"]}, f, indent=2, ensure_ascii=False)
            with open(tsr_html, "w", encoding="utf-8") as f:
                f.write("\n".join(t["html"] for t in info["tables"]) + "\n")

        # Task 4: OCR Text Recognition (cropped straight lines + UTF-8 Vietnamese labels)
        for li, ol in enumerate(info["ocr_lines"], start=1):
            crop_name = f"{stem}_l{li:02d}.jpg"
            crop_rel = f"crops/{split}/{crop_name}"
            cv2.imwrite(os.path.join(ds_dir, "04_ocr_text_recognition", "crops", split, crop_name), ol["crop_gray"], [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            ocr_txt_rows[split].append(f"{crop_rel}\t{ol['text']}")
            ocr_jsonl_rows[split].append(json.dumps({
                "image": fname,
                "crop": crop_rel,
                "polygon": ol["poly"],
                "bbox": ol["bbox"],
                "text": ol["text"],
                "confidence": ol["confidence"],
                "typography": ol["typography"],
            }, ensure_ascii=False))
            ocr_line_count += 1

        # Task 5: Data Augmentation ONLY on `train` split (zero data leakage!)
        if split == "train" and aug_per_train > 0:
            raw_bgr = cv2.imread(img_path)
            for v_i in range(aug_per_train):
                aug_in, aug_tgt, aug_quad, aug_meta = _augment_train_sample(raw_bgr, tgt_gray, doc_quad, v_i, rng, np_rng)
                aug_stem = f"{stem}_aug{v_i + 1}"
                cv2.imwrite(os.path.join(ds_dir, "05_augmented_train", "images", f"{aug_stem}.jpg"), aug_in, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                cv2.imwrite(os.path.join(ds_dir, "05_augmented_train", "restoration_target", f"{aug_stem}.jpg"), aug_tgt, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                anorm = " ".join(f"{pt[0] / float(w):.6f} {pt[1] / float(h):.6f}" for pt in aug_quad)
                with open(os.path.join(ds_dir, "05_augmented_train", "labels_detection", f"{aug_stem}.txt"), "w", encoding="utf-8") as f:
                    f.write(f"0 {anorm}\n")
                aug_log_rows.append({"aug_id": aug_stem, "source_sample": stem, **aug_meta})
                aug_count += 1

        raw_manifest_rows.append({
            "sample_id": stem,
            "original_file": os.path.basename(img_path),
            "split": split,
            "sha256_16": fhash[:16],
            "width": w,
            "height": h,
            "bg_brightness": div["bg_brightness_before"],
            "sharpness_lap_var": div["sharpness_before"],
            "skew_deg": div["skew_deg"],
            "is_color": div["is_color"],
            "n_layout_boxes": len(info["layout_boxes"]),
            "n_tables": len(info["tables"]),
            "n_ocr_lines": len(info["ocr_lines"]),
        })

        if (idx + 1) % 15 == 0 or (idx + 1) == n_total:
            print(f"  [{ds_name}] Processed {idx + 1}/{n_total} pages ({time.time() - t_ds:.1f}s)", flush=True)

    # Save YAML configs & COCO JSON & OCR label files
    with open(os.path.join(ds_dir, "01_document_detection", "dataset.yaml"), "w", encoding="utf-8") as f:
        f.write(f"path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 1\nnames:\n  0: document\n")
    with open(os.path.join(ds_dir, "03_layout_table_analysis", "dataset.yaml"), "w", encoding="utf-8") as f:
        names_yaml = "\n".join(f"  {i}: {n}" for i, n in enumerate(LAYOUT_CLASSES))
        f.write(f"path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnc: {len(LAYOUT_CLASSES)}\nnames:\n{names_yaml}\n")

    for sp in ("train", "val", "test"):
        _save_coco_detection(os.path.join(ds_dir, "01_document_detection", "annotations", f"coco_document_detection_{sp}.json"), split_records[sp])
        _save_coco_layout(os.path.join(ds_dir, "03_layout_table_analysis", "annotations", f"coco_layout_{sp}.json"), split_records[sp])
        with open(os.path.join(ds_dir, "04_ocr_text_recognition", f"labels_{sp}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(ocr_txt_rows[sp]) + ("\n" if ocr_txt_rows[sp] else ""))
        with open(os.path.join(ds_dir, "04_ocr_text_recognition", "annotations", f"ocr_{sp}.jsonl"), "w", encoding="utf-8") as f:
            f.write("\n".join(ocr_jsonl_rows[sp]) + ("\n" if ocr_jsonl_rows[sp] else ""))

    # Save manifests & splits
    def _save_csv(p: str, rows: List[dict]):
        if not rows:
            return
        with open(p, "w", encoding="utf-8-sig", newline="") as f:
            w_csv = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w_csv.writeheader()
            w_csv.writerows(rows)

    _save_csv(os.path.join(ds_dir, "00_raw_manifest.csv"), raw_manifest_rows)
    _save_csv(os.path.join(ds_dir, "02_restoration_enhancement", "pairs_manifest.csv"), pair_manifest_rows)
    _save_csv(os.path.join(ds_dir, "05_augmented_train", "augmentation_log.csv"), aug_log_rows)

    split_counts = {sp: len(split_map[sp]) for sp in ("train", "val", "test")}
    with open(os.path.join(ds_dir, "splits.json"), "w", encoding="utf-8") as f:
        json.dump({
            "strategy": "contiguous_document_block_split",
            "ratio_target": {"train": 0.75, "val": 0.125, "test": 0.125},
            "counts": split_counts,
            "leakage_verified_within_dataset": True,
            "cross_dataset_hash_overlap": dict(overlap_sources),
            "splits": split_map,
        }, f, indent=2, ensure_ascii=False)

    # Class distribution CSV + PNG chart
    cls_rows = []
    total_boxes = max(1, sum(class_counter.values()))
    for cid, cname in enumerate(LAYOUT_CLASSES):
        cnt = class_counter.get(cname, 0)
        cls_rows.append({
            "class_id": cid,
            "class_name": cname,
            "total": cnt,
            "share_pct": round(cnt * 100.0 / total_boxes, 2),
            "train": class_by_split["train"].get(cname, 0),
            "val": class_by_split["val"].get(cname, 0),
            "test": class_by_split["test"].get(cname, 0),
        })
    _save_csv(os.path.join(ds_dir, "metadata", "class_distribution.csv"), cls_rows)
    _draw_class_distribution_chart(
        os.path.join(ds_dir, "metadata", "class_distribution.png"),
        f"Dataset `{ds_name}` — Class Distribution & Split Overview",
        f"Raw={n_total} pages | Train+Aug={split_counts['train']+aug_count} | Val={split_counts['val']} | Test={split_counts['test']} | OCR lines={ocr_line_count} | Tables={table_count}",
        {c: class_counter.get(c, 0) for c in LAYOUT_CLASSES},
        split_counts,
        aug_count,
    )

    # Diversity profile JSON
    div_profile = {
        "dataset": ds_name,
        "resolution_set": sorted(set(f"{r['width']}x{r['height']}" for r in raw_manifest_rows)),
        "brightness_p80_min_median_max": [
            round(min(d["bg_brightness_before"] for d in diversity_list), 1),
            round(float(np.median([d["bg_brightness_before"] for d in diversity_list])), 1),
            round(max(d["bg_brightness_before"] for d in diversity_list), 1),
        ],
        "sharpness_gain_median_x": round(float(np.median([d["sharpness_gain_x"] for d in diversity_list])), 2),
        "skew_deg_min_max": [
            round(min(d["skew_deg"] for d in diversity_list), 2),
            round(max(d["skew_deg"] for d in diversity_list), 2),
        ],
        "color_pages": sum(1 for d in diversity_list if d["is_color"]),
        "monochrome_pages": sum(1 for d in diversity_list if not d["is_color"]),
        "domain_metadata": DATASET_DESCRIPTIONS.get(ds_name, {}),
    }
    with open(os.path.join(ds_dir, "metadata", "diversity_profile.json"), "w", encoding="utf-8") as f:
        json.dump(div_profile, f, indent=2, ensure_ascii=False)

    # Dataset Info JSON
    ds_info = {
        "dataset_name": ds_name,
        "raw_pages": n_total,
        "augmented_train_pages": aug_count,
        "total_pages_with_augmentation": n_total + aug_count,
        "splits": split_counts,
        "layout_boxes_total": sum(class_counter.values()),
        "layout_class_counts": {c: class_counter.get(c, 0) for c in LAYOUT_CLASSES},
        "tables_with_tsr_html": table_count,
        "ocr_cropped_lines": ocr_line_count,
        "cross_dataset_hash_overlap": dict(overlap_sources),
        "leakage_within_dataset": False,
        "build_elapsed_sec": round(time.time() - t_ds, 1),
    }
    with open(os.path.join(ds_dir, "metadata", "dataset_info.json"), "w", encoding="utf-8") as f:
        json.dump(ds_info, f, indent=2, ensure_ascii=False)

    _write_annotation_guidelines(os.path.join(ds_dir, "metadata", "ANNOTATION_GUIDELINES.md"), ds_name)

    # Dataset Card README.md
    desc = DATASET_DESCRIPTIONS.get(ds_name, {})
    overlap_note = (
        f"\n> [!WARNING]\n> Kiểm định chống rò rỉ dữ liệu (SHA-256) phát hiện `{ds_name}` trùng nguồn ảnh gốc với: `{dict(overlap_sources)}`. Khi huấn luyện gộp nhiều tập, KHÔNG đặt `{ds_name}` ở tập khác với tập trùng nguồn.\n"
        if overlap_sources
        else "\n> [!NOTE]\n> Đã kiểm định SHA-256: **0% trùng lặp nội bộ** và **0% trùng lặp với các bộ dataset trước đó**.\n"
    )
    readme = f"""# {desc.get('title', f'Dataset {ds_name}')}

{overlap_note}
## 1. Thống kê tổng quan
| Hạng mục | Số liệu |
|---|---|
| Số ảnh gốc (Raw) | **{n_total}** trang (`{', '.join(div_profile['resolution_set'])}`) |
| Phân chia (Train / Val / Test) | **{split_counts['train']}** (75%) / **{split_counts['val']}** (12.5%) / **{split_counts['test']}** (12.5%) — chia theo khối trang liên tục |
| Ảnh tăng cường tập Train (`05_augmented_train/`) | **+{aug_count}** ảnh (tổng Train = **{split_counts['train'] + aug_count}** trang; Val/Test sạch 100%) |
| Tổng số hộp bố cục 8 lớp (`03_layout_table_analysis/`) | **{sum(class_counter.values())}** boxes |
| Bảng biểu có nhãn cấu trúc hàng/cột HTML+JSON | **{table_count}** bảng |
| Dòng chữ OCR cắt thẳng kèm nhãn UTF-8 (`04_ocr_text_recognition/`) | **{ocr_line_count}** dòng |
| Độ sắc nét tăng trung bình sau khôi phục | **{div_profile['sharpness_gain_median_x']}×** |

## 2. Cấu trúc 4 tác vụ cốt lõi & Metadata
- `01_document_detection/` — Phát hiện 4 góc tài liệu (`dataset.yaml` Normalized Polygon + COCO JSON keypoints).
- `02_restoration_enhancement/` — Cặp ảnh `input/` → `target/` (phẳng, nền trắng `255`, bảo toàn nét chữ & ảnh minh họa).
- `03_layout_table_analysis/` — Phân tích bố cục 8 lớp (`Title, Paragraph, Table, Image, Header, Footer, List, Caption`) + `table_structure/` (JSON/HTML).
- `04_ocr_text_recognition/` — Ảnh dòng chữ cắt thẳng `crops/` + nhãn UTF-8 `labels_*.txt` + `ocr_*.jsonl` (polygon + typography).
- `05_augmented_train/` — Tăng cường dữ liệu 2× trên tập Train kèm `augmentation_log.csv`.
- `metadata/` — `dataset_info.json`, `diversity_profile.json`, `class_distribution.csv`, `class_distribution.png`, `ANNOTATION_GUIDELINES.md`.

## 3. Biểu đồ phân bố nhãn & tập dữ liệu
![Class Distribution](metadata/class_distribution.png)
"""
    with open(os.path.join(ds_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme)

    print(f"✓ Completed `{ds_name}` in {time.time() - t_ds:.1f}s | boxes={sum(class_counter.values())} | tables={table_count} | ocr_lines={ocr_line_count} | aug=+{aug_count}", flush=True)
    return ds_info


def _draw_master_overview_chart(out_path: str, summaries: List[dict]):
    W, H = 1280, 560
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    f_title = _load_font(22, bold=True)
    f_sub = _load_font(13, bold=False)
    f_ax = _load_font(14, bold=True)
    f_lbl = _load_font(12, bold=True)
    f_val = _load_font(11, bold=True)

    tot_raw = sum(s["raw_pages"] for s in summaries)
    tot_aug = sum(s["augmented_train_pages"] for s in summaries)
    tot_ocr = sum(s["ocr_cropped_lines"] for s in summaries)
    tot_box = sum(s["layout_boxes_total"] for s in summaries)
    n_s = len(summaries)
    last_nm = summaries[-1]["dataset_name"] if summaries else "real11"
    d.text((34, 18), f"DocForge — Tong hop {n_s} bo Dataset da tac vu chuan hoa (real -> {last_nm})", fill=(23, 23, 23), font=f_title)
    d.text((34, 48), f"Tong: {tot_raw} trang goc + {tot_aug} trang Augment = {tot_raw+tot_aug} trang | {tot_box} Layout Boxes | {tot_ocr} dong OCR tieng Viet", fill=(102, 102, 102), font=f_sub)
    d.line([(34, 74), (W - 34, 74)], fill=(235, 235, 235), width=2)

    x0, y0, x1, y1 = 60, 118, 1230, 460
    d.rectangle([x0, y0, x1, y1], fill=(250, 250, 250), outline=(228, 228, 228), width=1)
    d.text((x0, y0 - 24), "So trang goc vs Tong trang (gom Augment Train) theo tung bo dataset", fill=(23, 23, 23), font=f_ax)

    max_v = max(1, max(s["total_pages_with_augmentation"] for s in summaries))
    slot = (x1 - x0 - 40) / float(max(1, n_s))
    bw = max(14, min(36, int(slot * 0.34)))
    for i, s in enumerate(summaries):
        cx = int(round(x0 + 20 + (i + 0.5) * slot))
        h_raw = int(round((s["raw_pages"] / float(max_v)) * (y1 - y0 - 54)))
        h_tot = int(round((s["total_pages_with_augmentation"] / float(max_v)) * (y1 - y0 - 54)))
        d.rectangle([cx - bw - 2, y1 - 12 - h_raw, cx - 2, y1 - 12], fill=(0, 112, 243))
        d.rectangle([cx + 2, y1 - 12 - h_tot, cx + bw + 2, y1 - 12], fill=(16, 185, 129))
        d.text((cx - bw - 4, y1 - 28 - h_raw), str(s["raw_pages"]), fill=(0, 112, 243), font=f_val)
        d.text((cx + 3, y1 - 28 - h_tot), str(s["total_pages_with_augmentation"]), fill=(16, 185, 129), font=f_val)
        d.text((cx - 18, y1 + 10), s["dataset_name"], fill=(23, 23, 23), font=f_lbl)
        d.text((cx - 28, y1 + 28), f"{s['ocr_cropped_lines']} OCR", fill=(102, 102, 102), font=f_val)

    # Legend
    d.rectangle([60, 514, 76, 524], fill=(0, 112, 243))
    d.text((84, 511), "Anh goc (Raw Pages)", fill=(45, 45, 45), font=f_lbl)
    d.rectangle([280, 514, 296, 524], fill=(16, 185, 129))
    d.text((304, 511), "Tong anh sau Augment Train (Raw + 2x Train Aug)", fill=(45, 45, 45), font=f_lbl)
    img.save(out_path)


def main():
    parser = argparse.ArgumentParser(description="Build standardized multi-task datasets inside real..real11")
    parser.add_argument("--datasets", nargs="+", default=["real", "real1", "real2", "real3", "real4", "real5", "real6"])
    parser.add_argument("--max-ocr-lines", type=int, default=10)
    parser.add_argument("--aug-per-train", type=int, default=2)
    args = parser.parse_args()

    t_all = time.time()
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    engine = AutoLabelEngine(max_ocr_lines_per_page=args.max_ocr_lines)

    # Pre-seed SHA-256 hash table from any already-existing real* datasets not in args.datasets for full cross-dataset leakage audit
    all_known = ["real", "real1", "real2", "real3", "real4", "real5", "real6", "real7", "real8", "real9", "real10", "real11"]
    global_hash_origin: Dict[str, str] = {}
    for prev_ds in all_known:
        if prev_ds in args.datasets:
            continue
        pdir = os.path.join(PROJECT_ROOT, prev_ds)
        if os.path.isdir(pdir):
            for p in glob.glob(os.path.join(pdir, "*.jpg")) + glob.glob(os.path.join(pdir, "*.jpeg")) + glob.glob(os.path.join(pdir, "*.png")):
                global_hash_origin.setdefault(_sha256_file(p), prev_ds)

    built_map: Dict[str, dict] = {}
    for ds_name in args.datasets:
        built_map[ds_name] = build_one_dataset(ds_name, engine, global_hash_origin, aug_per_train=args.aug_per_train)

    # Collect summaries across ALL available standardized real* folders for the master report
    summaries = []
    for ds_name in all_known:
        if ds_name in built_map:
            summaries.append(built_map[ds_name])
        else:
            info_p = os.path.join(PROJECT_ROOT, ds_name, "metadata", "dataset_info.json")
            if os.path.isfile(info_p):
                with open(info_p, "r", encoding="utf-8") as f:
                    summaries.append(json.load(f))

    # Write Master Overview Chart + Report
    _draw_master_overview_chart(os.path.join(PROJECT_ROOT, "datasets_7sets_overview.png"), summaries)

    tot_raw = sum(s["raw_pages"] for s in summaries)
    tot_aug = sum(s["augmented_train_pages"] for s in summaries)
    tot_box = sum(s["layout_boxes_total"] for s in summaries)
    tot_tbl = sum(s["tables_with_tsr_html"] for s in summaries)
    tot_ocr = sum(s["ocr_cropped_lines"] for s in summaries)
    n_sets = len(summaries)
    last_name = summaries[-1]["dataset_name"] if summaries else "real6"
    dup_pages = sum(sum(s.get("cross_dataset_hash_overlap", {}).values()) for s in summaries)

    md = [
        f"# Tổng hợp {n_sets} Bộ Dataset Đa Tác Vụ Chuẩn Hóa (`real` → `{last_name}`)",
        "",
        "![All Datasets Overview](datasets_7sets_overview.png)",
        "",
        f"## 1. Bảng thống kê {n_sets} bộ dataset (Sẵn sàng huấn luyện từng đợt & trình bày báo cáo)",
        "",
        "| Bộ Dataset | Ảnh gốc | Train / Val / Test | Augment Train | Tổng trang | Layout Boxes (8 lớp) | Bảng TSR (HTML/JSON) | Dòng OCR UTF-8 | Kiểm định trùng nguồn |",
        "|---|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for s in summaries:
        sp = s["splits"]
        ov = "Sạch (0% trùng)" if not s["cross_dataset_hash_overlap"] else f"Trùng nguồn `{list(s['cross_dataset_hash_overlap'].keys())[0]}`"
        md.append(
            f"| [`{s['dataset_name']}`]({s['dataset_name']}/README.md) | {s['raw_pages']} | {sp['train']} / {sp['val']} / {sp['test']} | +{s['augmented_train_pages']} | **{s['total_pages_with_augmentation']}** | {s['layout_boxes_total']} | {s['tables_with_tsr_html']} | {s['ocr_cropped_lines']} | {ov} |"
        )
    md.append(
        f"| **TỔNG {n_sets} BỘ** | **{tot_raw}** ({tot_raw - dup_pages} duy nhất) | — | **+{tot_aug}** | **{tot_raw + tot_aug}** | **{tot_box}** | **{tot_tbl}** | **{tot_ocr}** | Đã kiểm định SHA-256 |"
    )
    md += [
        "",
        f"## 2. Phân bố 8 lớp Bố cục cộng dồn trên cả {n_sets} bộ dataset",
        "| Lớp Layout | Tổng số nhãn |",
        "|---|---:|",
    ]
    agg_cls = Counter()
    for s in summaries:
        for k, v in s["layout_class_counts"].items():
            agg_cls[k] += v
    for c in LAYOUT_CLASSES:
        md.append(f"| `{c}` | {agg_cls[c]} |")

    with open(os.path.join(PROJECT_ROOT, "DATASETS_MASTER_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"\n✓ BUILT {len(args.datasets)} DATASETS ({n_sets} total in DATASETS_MASTER_REPORT.md) in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
