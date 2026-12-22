# -*- coding: utf-8 -*-
"""
Huấn luyện Model #2: UnifiedVisualAssetNet (~11.94M tham số)
Gộp toàn bộ các đối tượng đồ họa & hình ảnh vào 1 mô hình Wide SE-ResNet 5 lớp duy nhất (`models/unified_visual_asset_net.pth`):
  - Lớp 0 (`background_text`): Văn bản in, góc bảng, đường kẻ, viền trang, bóng mờ, nhiễu (lấy thật từ `real1/` + tổng hợp)
  - Lớp 1 (`logo_stamp`): Logo thương hiệu, quốc huy, biểu trưng + chữ thương hiệu, con dấu tròn/oval (trên nền đã tẩy trắng)
  - Lớp 2 (`photo_image`): Hình ảnh minh họa / ảnh chụp thiết bị nhúng trong tài liệu (lấy trực tiếp từ `real1/` Hình 2.2/3.1/3.2/3.3 + ảnh thật + tổng hợp ảnh sắc độ liên tục trên nền tẩy trắng)
  - Lớp 3 (`chart_diagram`): Biểu đồ cột/đường/tròn, sơ đồ khối kỹ thuật, sơ đồ SCADA/mạch điện trên nền tẩy trắng
  - Lớp 4 (`signature`): Chữ ký tay / ký nháy bút bi/bút mực trên nền tẩy trắng

Đầu vào: Tensor 3 kênh `(gray_norm, edge_mag, dark_density)` kích thước `96x96`.
100% thuần PyTorch + OpenCV + Pillow + NumPy, không dùng thêm thư viện ngoài.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
import time
from typing import List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WORKER_DIR = os.path.join(PROJECT_ROOT, "worker")
for p in (PROJECT_ROOT, WORKER_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from worker.preprocessor import ImagePreprocessor
from worker.unified_models import (
    VISUAL_ASSET_CLASSES,
    VISUAL_ASSET_PATCH_SIZE,
    UnifiedVisualAssetNet,
    count_parameters,
)
from training.camera_text_generator import apply_camera_optics, discover_font_catalog, random_vietnamese_line
from training.epoch_logger import TrainingArtifactExporter
from training.train_logo_detector_ai import _draw_star

_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def _get_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, size)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(path, size)
    return _FONT_CACHE[key]


def preprocess_visual_asset_patch(patch_bgr_or_gray: np.ndarray) -> np.ndarray:
    """
    Chuẩn hóa vùng ảnh bất kỳ về tensor 3 kênh `(3, 96, 96)` float32 trong [0, 1]:
      - Ch 0: Ảnh xám chuẩn hóa theo nền trắng (giữ tỉ lệ cạnh, pad trắng 255)
      - Ch 1: Độ lớn biên Sobel chuẩn hóa (phân biệt đường nét biểu đồ/logo/chữ ký vs sắc độ mịn ảnh chụp)
      - Ch 2: Mật độ vùng tối cục bộ (phân biệt ảnh chụp đặc sắc độ vs chữ thưa/chữ ký nét mảnh)
    Dùng chung đồng nhất cho cả huấn luyện và inference trong `ocr_engine.py`.
    """
    sz = VISUAL_ASSET_PATCH_SIZE
    if patch_bgr_or_gray is None or patch_bgr_or_gray.size == 0:
        out = np.zeros((3, sz, sz), dtype=np.float32)
        out[0] = 1.0
        return out
    gray = cv2.cvtColor(patch_bgr_or_gray, cv2.COLOR_BGR2GRAY) if patch_bgr_or_gray.ndim == 3 else patch_bgr_or_gray
    h, w = gray.shape[:2]
    if h < 4 or w < 4:
        out = np.zeros((3, sz, sz), dtype=np.float32)
        out[0] = 1.0
        return out

    p94 = max(165.0, float(np.percentile(gray, 94)))
    norm = np.clip((gray.astype(np.float32) / p94) * 255.0, 0.0, 255.0).astype(np.uint8)

    scale = min((sz - 8) / float(max(1, h)), (sz - 8) / float(max(1, w)))
    nw = max(4, int(round(w * scale)))
    nh = max(4, int(round(h * scale)))
    rs = cv2.resize(norm, (nw, nh), interpolation=cv2.INTER_AREA)

    canvas = np.full((sz, sz), 255, dtype=np.uint8)
    oy = (sz - nh) // 2
    ox = (sz - nw) // 2
    canvas[oy : oy + nh, ox : ox + nw] = rs

    ch0 = canvas.astype(np.float32) / 255.0
    gx = cv2.Sobel(ch0, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(ch0, cv2.CV_32F, 0, 1, ksize=3)
    ch1 = np.clip(np.hypot(gx, gy) * 1.4, 0.0, 1.0)
    dark = np.clip(1.0 - ch0, 0.0, 1.0)
    ch2 = cv2.GaussianBlur(dark, (7, 7), 1.8)
    return np.stack([ch0, ch1, ch2], axis=0).astype(np.float32)


def _extract_real_crops_from_real1() -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Trích xuất trực tiếp từ `real1/` (và `real/`):
      - `real_photos`: các ảnh chụp minh họa thực tế nhúng trong báo cáo (Hình 2.2, 3.1, 3.2, 3.3, ...)
      - `real_text_negs`: các vùng chữ, tiêu đề, lề, khung bìa, góc bảng thật (lớp 0 `background_text`).
    """
    prep = ImagePreprocessor()
    real_photos: List[np.ndarray] = []
    real_text_negs: List[np.ndarray] = []
    rng = random.Random(42)

    all_files = sorted(glob.glob(os.path.join(PROJECT_ROOT, "real1", "*.jpg")))
    for fpath in all_files:
        img = cv2.imread(fpath)
        if img is None:
            continue
        clean = prep.clean_handwriting_and_book_gutter(img)
        gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]

        # Tìm các ảnh minh họa nhúng bằng mặt nạ figure protection
        fmask = (prep.compute_figure_protection_mask(clean) >= 0.45).astype(np.uint8) * 255
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(fmask, connectivity=8)
        fig_boxes = []
        for i in range(1, n_cc):
            x, y, cw, ch, _ = stats[i]
            if cw >= w * 0.14 and ch >= h * 0.09:
                fig_boxes.append((x, y, x + cw, y + ch))
                crop = gray[max(0, y - 4) : min(h, y + ch + 4), max(0, x - 4) : min(w, x + cw + 4)]
                if crop.size > 0:
                    real_photos.append(crop)

        # Cắt mẫu âm văn bản/lề/tiêu đề thật không giao với vùng ảnh minh họa
        for _ in range(4):
            cw = rng.randint(120, 340)
            ch = rng.randint(80, 240)
            x0 = rng.randint(int(w * 0.06), max(int(w * 0.06) + 1, int(w * 0.85) - cw))
            y0 = rng.randint(int(h * 0.06), max(int(h * 0.06) + 1, int(h * 0.88) - ch))
            x1, y1 = x0 + cw, y0 + ch
            ov = any(
                max(0, min(x1, fx2) - max(x0, fx1)) * max(0, min(y1, fy2) - max(y0, fy1)) > 0.05 * cw * ch
                for fx1, fy1, fx2, fy2 in fig_boxes
            )
            if not ov:
                real_text_negs.append(gray[y0:y1, x0:x1])

    return real_photos, real_text_negs


def _synth_logo_stamp(rng: random.Random, np_rng: np.random.Generator, catalog: dict) -> np.ndarray:
    """Lớp 1: Logo thương hiệu / Quốc huy / Biểu trưng + tên thương hiệu / Con dấu trên nền trắng."""
    w = rng.choice([140, 180, 220, 260]) if rng.random() < 0.45 else rng.randint(110, 180)
    h = rng.randint(90, 160)
    bg = rng.randint(232, 255)
    img = Image.new("L", (w, h), bg)
    d = ImageDraw.Draw(img)
    ink = rng.randint(15, 95)
    style = rng.choice(["round_emblem", "brand_wordmark", "shield_hex", "round_stamp", "monogram_box"])

    if style == "round_emblem":
        cx, cy = w // 2, h // 2
        r = min(w, h) * rng.uniform(0.34, 0.44)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=ink, width=rng.randint(2, 5))
        d.ellipse([cx - r * 0.80, cy - r * 0.80, cx + r * 0.80, cy + r * 0.80], outline=ink, width=rng.randint(1, 3))
        if rng.random() < 0.55:
            _draw_star(d, cx, cy, r * 0.45, r * 0.18, ink)
        else:
            for k in range(12):
                a = k * math.pi / 6
                d.line([(cx + r * 0.50 * math.cos(a), cy + r * 0.50 * math.sin(a)),
                        (cx + r * 0.78 * math.cos(a), cy + r * 0.78 * math.sin(a))], fill=ink, width=2)
            d.ellipse([cx - r * 0.36, cy - r * 0.36, cx + r * 0.36, cy + r * 0.36], fill=ink)
            d.ellipse([cx - r * 0.18, cy - r * 0.18, cx + r * 0.18, cy + r * 0.18], fill=bg)
    elif style == "brand_wordmark":
        # Biểu tượng vuông/tròn bên trái + chữ thương hiệu in đậm bên phải (giống ANH KHOA CAMERA RENTAL)
        icon_s = int(min(h * 0.65, w * 0.34))
        ix0, iy0 = rng.randint(8, 18), (h - icon_s) // 2
        d.rectangle([ix0, iy0, ix0 + icon_s, iy0 + icon_s], outline=ink, width=rng.randint(2, 4))
        d.line([(ix0 + 4, iy0 + icon_s - 4), (ix0 + icon_s // 2, iy0 + 6), (ix0 + icon_s - 4, iy0 + icon_s - 4)], fill=ink, width=3)
        fonts = catalog[(0, 1, 0)] or catalog[(1, 1, 0)] or catalog[(1, 0, 0)]
        f1 = _get_font(rng.choice(fonts), max(14, icon_s // 2))
        f2 = _get_font(rng.choice(fonts), max(10, icon_s // 4))
        d.text((ix0 + icon_s + 8, iy0 + 2), rng.choice(["ANH KHOA", "DOCFORGE", "EVN NPT", "TECHLAB", "BACH KHOA"]), fill=ink, font=f1)
        d.text((ix0 + icon_s + 8, iy0 + icon_s // 2 + 6), rng.choice(["CAMERA RENTAL", "SOLUTIONS JSC", "ENGINEERING"]), fill=min(130, ink + 25), font=f2)
    elif style == "shield_hex":
        cx, cy = w // 2, h // 2
        r = min(w, h) * 0.40
        n_sides = rng.choice([5, 6, 8])
        pts = [(cx + r * math.cos(2 * math.pi * k / n_sides - math.pi / 2),
                cy + r * math.sin(2 * math.pi * k / n_sides - math.pi / 2)) for k in range(n_sides)]
        d.polygon(pts, outline=ink, width=rng.randint(2, 4))
        pts_in = [(cx + r * 0.68 * math.cos(2 * math.pi * k / n_sides - math.pi / 2),
                   cy + r * 0.68 * math.sin(2 * math.pi * k / n_sides - math.pi / 2)) for k in range(n_sides)]
        d.polygon(pts_in, fill=ink if rng.random() < 0.4 else None, outline=ink, width=2)
    elif style == "round_stamp":
        cx, cy = w // 2, h // 2
        r = min(w, h) * 0.42
        stamp_ink = rng.randint(55, 135)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=stamp_ink, width=3)
        d.ellipse([cx - r * 0.72, cy - r * 0.72, cx + r * 0.72, cy + r * 0.72], outline=stamp_ink, width=2)
        d.line([(cx - r * 0.65, cy - 6), (cx + r * 0.65, cy - 6)], fill=stamp_ink, width=1)
        d.line([(cx - r * 0.65, cy + 6), (cx + r * 0.65, cy + 6)], fill=stamp_ink, width=1)
        _draw_star(d, cx, cy, r * 0.16, r * 0.07, stamp_ink)
    else:
        cx, cy = w // 2, h // 2
        s = min(w, h) * 0.38
        d.rounded_rectangle([cx - s, cy - s, cx + s, cy + s], radius=12, fill=ink)
        fonts = catalog[(0, 1, 0)] or catalog[(1, 1, 0)] or catalog[(1, 0, 0)]
        f = _get_font(rng.choice(fonts), max(22, int(s * 1.1)))
        d.text((cx - s * 0.55, cy - s * 0.62), rng.choice(["AK", "BK", "DF", "VN", "SC"]), fill=bg, font=f)

    arr = np.array(img, dtype=np.uint8)
    return apply_camera_optics(arr, rng, np_rng, max_skew_deg=2.5)


def _synth_photo_image(rng: random.Random, np_rng: np.random.Generator, real_photos: List[np.ndarray]) -> np.ndarray:
    """Lớp 2: Hình ảnh chụp minh họa (như Hình 2.2, 3.1, 3.2, 3.3 trong báo cáo) trên nền trắng."""
    if real_photos and rng.random() < 0.60:
        src = rng.choice(real_photos).copy()
        h, w = src.shape[:2]
        # Random sub-crop or whole photo with white margin & contrast jitter
        if rng.random() < 0.35 and min(h, w) > 90:
            x0 = rng.randint(0, w // 6)
            y0 = rng.randint(0, h // 6)
            x1 = rng.randint(int(w * 0.82), w)
            y1 = rng.randint(int(h * 0.82), h)
            src = src[y0:y1, x0:x1]
        if rng.random() < 0.45:
            src = cv2.flip(src, 1)
        src = np.clip(src.astype(np.float32) * rng.uniform(0.82, 1.18) + rng.uniform(-18, 18), 0, 255).astype(np.uint8)
        return src

    # Tổng hợp ảnh chụp thiết bị/cảnh quan/chân dung sách in (gồm cả ảnh bán sắc mượt LẪN ảnh in sách đen trắng tương phản cao có bầu trời sáng + tán cây/cầu/chân dung!)
    w, h = rng.randint(150, 280), rng.randint(110, 220)
    canvas = np.full((h, w), rng.randint(235, 255), dtype=np.uint8)
    pad = rng.randint(4, 16)
    pw, ph = w - 2 * pad, h - 2 * pad
    if rng.random() < 0.42:
        # Ảnh in sách đen trắng tương phản cao: bầu trời sáng phía trên + tán cây/cầu/nhân vật có kết cấu halftone phía dưới
        sky_val = rng.uniform(225, 252)
        photo = np.full((ph, pw), sky_val, dtype=np.float32)
        # Vòm lá cây phía trên & chân dung/cây cầu ở giữa-dưới
        for _ in range(rng.randint(6, 15)):
            cx_f = rng.randint(0, pw)
            cy_f = rng.randint(0, int(ph * 0.45))
            rx_f, ry_f = rng.randint(14, max(16, pw // 4)), rng.randint(10, max(12, ph // 5))
            mask_e = (((np.mgrid[0:ph, 0:pw][1] - cx_f) / float(rx_f)) ** 2 + ((np.mgrid[0:ph, 0:pw][0] - cy_f) / float(ry_f)) ** 2) <= 1.0
            photo[mask_e] = np_rng.uniform(20, 125, size=int(mask_e.sum()))
        horizon_y = rng.randint(int(ph * 0.42), int(ph * 0.65))
        photo[horizon_y:, :] = np_rng.uniform(35, 195, size=(ph - horizon_y, pw))
        # Khối nhân vật đứng dọc (áo dài / người đứng trước cảnh)
        px0 = rng.randint(int(pw * 0.15), int(pw * 0.55))
        px1 = min(pw - 4, px0 + rng.randint(int(pw * 0.16), int(pw * 0.30)))
        py0 = rng.randint(int(ph * 0.08), int(ph * 0.25))
        photo[py0:, px0:px1] = np_rng.uniform(18, 150, size=(ph - py0, px1 - px0))
        photo = cv2.GaussianBlur(photo.astype(np.float32), (3, 3), 0.7)
        canvas[pad : pad + ph, pad : pad + pw] = np.clip(photo, 0, 255).astype(np.uint8)
        return apply_camera_optics(canvas, rng, np_rng, max_skew_deg=2.0)
    # Gradient nền tự nhiên + khối 3D ánh sáng mềm (giống ảnh chụp màn hình/tủ điện/máy biến áp)
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    photo = (
        rng.uniform(55, 130)
        + rng.uniform(-35, 35) * (xx / max(1, pw))
        + rng.uniform(-35, 35) * (yy / max(1, ph))
    )
    # Thêm nhiều khối hình học bóng đổ mịn bên trong ảnh chụp (màn hình, bàn, tủ, đồng hồ)
    for _ in range(rng.randint(5, 14)):
        rx0 = rng.randint(0, max(1, pw - 20))
        ry0 = rng.randint(0, max(1, ph - 20))
        rx1 = min(pw, rx0 + rng.randint(18, max(20, pw // 2)))
        ry1 = min(ph, ry0 + rng.randint(18, max(20, ph // 2)))
        val = rng.uniform(25, 205)
        photo[ry0:ry1, rx0:rx1] = 0.35 * photo[ry0:ry1, rx0:rx1] + 0.65 * val
    photo = cv2.GaussianBlur(photo.astype(np.float32), (5, 5), rng.uniform(0.8, 2.2))
    # Hạt cảm biến tự nhiên
    photo = np.clip(photo + np_rng.normal(0.0, rng.uniform(4.0, 12.0), size=photo.shape), 15, 235).astype(np.uint8)
    # 35% ghép lưới 2x2 ảnh (như Hình 3.1 trong real1)
    if rng.random() < 0.35:
        mx, my = pw // 2, ph // 2
        photo[:, max(0, mx - 3) : min(pw, mx + 3)] = rng.randint(225, 250)
        photo[max(0, my - 3) : min(ph, my + 3), :] = rng.randint(225, 250)
    canvas[pad : pad + ph, pad : pad + pw] = photo
    cv2.rectangle(canvas, (pad, pad), (pad + pw - 1, pad + ph - 1), rng.randint(80, 175), rng.randint(1, 2))
    return apply_camera_optics(canvas, rng, np_rng, max_skew_deg=2.2)


def _synth_chart_diagram(rng: random.Random, np_rng: np.random.Generator, catalog: dict) -> np.ndarray:
    """Lớp 3: Biểu đồ (cột, đường, tròn) & Sơ đồ khối kỹ thuật / lưu đồ trên nền trắng."""
    w, h = rng.randint(180, 280), rng.randint(130, 210)
    bg = rng.randint(236, 255)
    img = Image.new("L", (w, h), bg)
    d = ImageDraw.Draw(img)
    ink = rng.randint(20, 85)
    kind = rng.choice(["bar", "line", "pie", "block_diagram", "flowchart", "timeline_diagram"])

    if kind == "timeline_diagram":
        # Sơ đồ mũi tên ngang nhiều tầng có hộp thuyết minh nối mũi tên (như Sơ đồ 4.1 kế toán/quy trình!)
        n_tiers = rng.choice([2, 3])
        th_t = (h - 20) // n_tiers
        for ti in range(n_tiers):
            yt0 = 10 + ti * th_t
            # Thanh mũi tên xám đầu tầng
            d.rectangle([14, yt0 + 2, w - 28, yt0 + 14], fill=rng.randint(175, 215), outline=ink, width=1)
            d.polygon([(w - 28, yt0), (w - 14, yt0 + 8), (w - 28, yt0 + 16)], fill=rng.randint(140, 190), outline=ink)
            # 2 hộp chữ nối mũi tên nhỏ bên dưới
            bw_t = (w - 52) // 2
            bh_t = max(20, th_t - 24)
            bx_a = 18 if ti % 2 == 0 else 28
            bx_b = bx_a + bw_t + 16
            d.rectangle([bx_a, yt0 + 18, bx_a + bw_t, yt0 + 18 + bh_t], outline=ink, width=2, fill=rng.randint(232, 252))
            d.rectangle([bx_b, yt0 + 18, min(w - 10, bx_b + bw_t), yt0 + 18 + bh_t], outline=ink, width=2, fill=rng.randint(232, 252))
            ym_a = yt0 + 18 + bh_t // 2
            d.polygon([(bx_a + bw_t + 2, ym_a - 4), (bx_b - 2, ym_a), (bx_a + bw_t + 2, ym_a + 4)], fill=ink)
    elif kind == "bar":
        ax0, ay0, ax1, ay1 = 28, 20, w - 18, h - 24
        d.line([(ax0, ay0), (ax0, ay1), (ax1, ay1)], fill=ink, width=2)
        for gy in np.linspace(ay0 + 10, ay1 - 12, 4):
            d.line([(ax0, int(gy)), (ax1, int(gy))], fill=min(210, ink + 110), width=1)
        n_bars = rng.randint(4, 8)
        bw = max(8, (ax1 - ax0 - 16) // (n_bars * 2))
        for i in range(n_bars):
            bx = ax0 + 10 + i * (bw * 2)
            bh = rng.randint(20, ay1 - ay0 - 14)
            fill_v = rng.randint(45, 165)
            d.rectangle([bx, ay1 - bh, bx + bw, ay1], fill=fill_v, outline=ink, width=1)
    elif kind == "line":
        ax0, ay0, ax1, ay1 = 28, 20, w - 18, h - 24
        d.line([(ax0, ay0), (ax0, ay1), (ax1, ay1)], fill=ink, width=2)
        for _ in range(rng.randint(1, 3)):
            n_pts = rng.randint(5, 9)
            xs = np.linspace(ax0 + 8, ax1 - 8, n_pts)
            ys = [rng.randint(ay0 + 10, ay1 - 10) for _ in range(n_pts)]
            pts = list(zip(xs, ys))
            c = rng.randint(25, 120)
            d.line(pts, fill=c, width=rng.randint(2, 3))
            for px, py in pts:
                d.ellipse([px - 3, py - 3, px + 3, py + 3], fill=c)
    elif kind == "pie":
        cx, cy = w // 2 - 15, h // 2
        r = min(w, h) * 0.36
        angles = sorted([0, 360] + [rng.randint(25, 335) for _ in range(rng.randint(3, 5))])
        for a0, a1 in zip(angles[:-1], angles[1:]):
            d.pieslice([cx - r, cy - r, cx + r, cy + r], start=a0, end=a1, fill=rng.randint(55, 215), outline=ink, width=2)
        # Legend bên phải
        for li in range(3):
            ly = 24 + li * 20
            d.rectangle([w - 52, ly, w - 42, ly + 10], fill=rng.randint(50, 180), outline=ink)
            d.line([(w - 36, ly + 5), (w - 10, ly + 5)], fill=ink, width=2)
    elif kind == "block_diagram":
        # Sơ đồ khối kỹ thuật có mũi tên kết nối (SCADA / hệ thống điều khiển)
        boxes = []
        cols, rows = rng.choice([(3, 2), (2, 2), (3, 1)])
        bw, bh = (w - 40) // cols - 16, (h - 36) // rows - 16
        for r in range(rows):
            for c in range(cols):
                bx0 = 20 + c * (bw + 22)
                by0 = 18 + r * (bh + 20)
                boxes.append((bx0, by0, bx0 + bw, by0 + bh))
                d.rectangle([bx0, by0, bx0 + bw, by0 + bh], outline=ink, width=2, fill=rng.randint(220, 250))
                d.line([(bx0 + 6, by0 + bh // 2), (bx0 + bw - 6, by0 + bh // 2)], fill=ink, width=2)
        for i in range(len(boxes) - 1):
            b0, b1 = boxes[i], boxes[i + 1]
            if b0[1] == b1[1]:
                ym = (b0[1] + b0[3]) // 2
                d.line([(b0[2], ym), (b1[0], ym)], fill=ink, width=2)
                d.polygon([(b1[0], ym), (b1[0] - 6, ym - 4), (b1[0] - 6, ym + 4)], fill=ink)
            else:
                xm = (b0[0] + b0[2]) // 2
                d.line([(xm, b0[3]), (xm, b1[1])], fill=ink, width=2)
    else:
        # Flowchart dọc/ngang có hình thoi quyết định (tỉ lệ theo chiều cao h để luôn hợp lệ)
        cx = w // 2
        y0, y1 = int(h * 0.06), int(h * 0.24)
        y2, y3, y4 = int(h * 0.34), int(h * 0.52), int(h * 0.70)
        y5, y6 = int(h * 0.80), min(h - 6, max(int(h * 0.80) + 12, int(h * 0.95)))
        d.rounded_rectangle([cx - 48, y0, cx + 48, y1], radius=8, outline=ink, width=2)
        d.line([(cx, y1), (cx, y2)], fill=ink, width=2)
        d.polygon([(cx, y2), (cx + 42, y3), (cx, y4), (cx - 42, y3)], outline=ink, width=2)
        d.line([(cx, y4), (cx, y5)], fill=ink, width=2)
        d.rectangle([cx - 52, y5, cx + 52, y6], outline=ink, width=2)

    arr = np.array(img, dtype=np.uint8)
    return apply_camera_optics(arr, rng, np_rng, max_skew_deg=2.2)


def _synth_signature(rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    """Lớp 4: Chữ ký tay / ký nháy với các nét cong uốn lượn tự do trên nền trắng."""
    w, h = rng.randint(140, 240), rng.randint(70, 130)
    bg = rng.randint(234, 255)
    canvas = np.full((h, w), bg, dtype=np.uint8)
    ink = rng.randint(20, 105)

    # Tạo quỹ đạo chữ ký mượt bằng tổng sóng sin + vòng lặp tự do + nét gạch dưới
    n_pts = rng.randint(60, 110)
    t = np.linspace(0.0, 1.0, n_pts)
    x = w * (0.08 + 0.80 * t) + rng.uniform(10, 26) * np.sin(t * rng.uniform(14.0, 28.0)) * np.exp(-1.5 * t)
    y = h * rng.uniform(0.38, 0.62) + rng.uniform(14, h * 0.34) * np.sin(t * rng.uniform(10.0, 26.0) + rng.uniform(0, 6.28)) * (1.0 - 0.55 * t)
    pts = np.stack([np.clip(x, 4, w - 5), np.clip(y, 4, h - 5)], axis=1).astype(np.int32)
    for i in range(len(pts) - 1):
        thick = rng.choice([1, 2, 2, 3])
        cv2.line(canvas, tuple(pts[i]), tuple(pts[i + 1]), ink, thick, lineType=cv2.LINE_AA)
    # 60% có thêm nét gạch chân chữ ký bay ngang
    if rng.random() < 0.60:
        y_u = int(h * rng.uniform(0.70, 0.86))
        cv2.line(canvas, (int(w * 0.14), y_u), (int(w * 0.86), y_u - rng.randint(-6, 8)), ink, rng.choice([1, 2]), lineType=cv2.LINE_AA)
    return apply_camera_optics(canvas, rng, np_rng, max_skew_deg=3.0)


def _synth_text_background(rng: random.Random, np_rng: np.random.Generator, catalog: dict, real_negs: List[np.ndarray]) -> np.ndarray:
    """Lớp 0: Vùng chữ văn bản, góc bảng, nền trống hoặc nhiễu (không phải hình ảnh/logo/biểu đồ/chữ ký)."""
    if real_negs and rng.random() < 0.55:
        src = rng.choice(real_negs).copy()
        return np.clip(src.astype(np.float32) * rng.uniform(0.86, 1.14) + rng.uniform(-14, 14), 0, 255).astype(np.uint8)

    w, h = rng.randint(140, 260), rng.randint(80, 180)
    bg = rng.randint(220, 255)
    img = Image.new("L", (w, h), bg)
    d = ImageDraw.Draw(img)
    ink = rng.randint(18, 95)
    mode = rng.choice([
        "text_lines",
        "table_corner",
        "blank_border",
        "shadow_finger_crescent",
        "special_display_text",
        "adjacent_gutter_text",
    ])
    if mode == "text_lines":
        fonts = catalog[(1, 0, 0)] or catalog[(0, 0, 0)]
        f = _get_font(rng.choice(fonts), rng.randint(15, 24))
        y = rng.randint(6, 18)
        while y < h - 18:
            d.text((rng.randint(6, 18), y), random_vietnamese_line(rng, min_words=3, max_words=7), fill=ink, font=f)
            y += rng.randint(22, 34)
    elif mode == "special_display_text":
        # Hard-negative: Tiêu đề cỡ lớn cách điệu, câu thơ in nghiêng đậm, chữ số viền lớn hoặc ký tự đặc biệt !@#$%^&&**( (KHÔNG PHẢI ẢNH!)
        f_pool = (catalog[(1, 1, 1)] or []) + (catalog[(0, 1, 0)] or []) + (catalog[(1, 0, 1)] or [])
        f_big = _get_font(rng.choice(f_pool or catalog[(1, 0, 0)]), rng.randint(24, 44))
        spec_txt = rng.choice([
            random_vietnamese_line(rng, 2, 4).upper(),
            f"!@#$%^&&**( {rng.randint(10, 99)}",
            str(rng.randint(1, 99)),
            f"« {random_vietnamese_line(rng, 2, 4)} »",
        ])
        d.text((rng.randint(8, 22), max(6, h // 2 - 20)), spec_txt, fill=ink, font=f_big)
    elif mode == "shadow_finger_crescent":
        # Hard-negative: Vệt bóng đổ đen, vành bóng ngón tay hoặc góc giấy tối đen sát rìa trang (KHÔNG PHẢI ẢNH!)
        arr_sh = np.full((h, w), bg, dtype=np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx_s = rng.choice([0.0, float(w)])
        cy_s = rng.uniform(0.15 * h, 0.85 * h)
        rx_s, ry_s = rng.uniform(0.25 * w, 0.55 * w), rng.uniform(0.25 * h, 0.55 * h)
        dist = np.sqrt(((xx - cx_s) / rx_s) ** 2 + ((yy - cy_s) / ry_s) ** 2)
        ring = np.exp(-((dist - 1.0) ** 2) / 0.04) * rng.uniform(95, 185)
        core = (dist < 1.0).astype(np.float32) * rng.uniform(40, 140)
        arr_sh = np.clip(arr_sh - np.maximum(ring, core), 12, 255).astype(np.uint8)
        return apply_camera_optics(arr_sh, rng, np_rng, max_skew_deg=2.5)
    elif mode == "adjacent_gutter_text":
        # Hard-negative: Vệt đen gáy sách + chữ bị cắt của trang bên cạnh
        gx_bar = rng.choice([rng.randint(8, 28), w - rng.randint(12, 30)])
        d.rectangle([gx_bar - 4, 0, gx_bar + 4, h], fill=rng.randint(15, 65))
        fonts = catalog[(1, 0, 0)] or catalog[(0, 0, 0)]
        f = _get_font(rng.choice(fonts), rng.randint(14, 20))
        for yy_g in range(10, h - 16, rng.randint(22, 30)):
            tx_g = 2 if gx_bar < w // 2 else gx_bar + 8
            d.text((tx_g, yy_g), random_vietnamese_line(rng, 1, 2)[:5], fill=ink, font=f)
    elif mode == "table_corner":
        d.rectangle([10, 10, w - 10, h - 10], outline=ink, width=2)
        d.line([(w // 2, 10), (w // 2, h - 10)], fill=ink, width=1)
        d.line([(10, h // 2), (w - 10, h // 2)], fill=ink, width=1)
        fonts = catalog[(1, 0, 0)] or catalog[(0, 0, 0)]
        f = _get_font(rng.choice(fonts), 16)
        d.text((16, 16), random_vietnamese_line(rng, 2, 3), fill=ink, font=f)
    else:
        if rng.random() < 0.5:
            d.line([(0, h // 2), (w, h // 2)], fill=ink, width=rng.randint(1, 3))
    arr = np.array(img, dtype=np.uint8)
    return apply_camera_optics(arr, rng, np_rng, max_skew_deg=2.0)


def build_dataset(n_per_class_train: int, n_per_class_val: int, seed: int = 42):
    real_photos, real_negs = _extract_real_crops_from_real1()
    print(f"Extracted {len(real_photos)} real embedded photos & {len(real_negs)} real text/bg crops from real1/.", flush=True)
    catalog = discover_font_catalog()

    rng = random.Random(seed)
    rng.shuffle(real_photos)
    rng.shuffle(real_negs)
    val_photos = real_photos[: max(2, len(real_photos) // 4)]
    tr_photos = real_photos[max(2, len(real_photos) // 4) :] or real_photos
    val_negs = real_negs[: max(10, len(real_negs) // 5)]
    tr_negs = real_negs[max(10, len(real_negs) // 5) :] or real_negs

    def _make_split(n_each: int, photos_pool, negs_pool, s: int):
        srng = random.Random(s)
        snp = np.random.default_rng(s)
        xs, ys = [], []
        for _ in range(n_each):
            xs.append(preprocess_visual_asset_patch(_synth_text_background(srng, snp, catalog, negs_pool)))
            ys.append(0)
            xs.append(preprocess_visual_asset_patch(_synth_logo_stamp(srng, snp, catalog)))
            ys.append(1)
            xs.append(preprocess_visual_asset_patch(_synth_photo_image(srng, snp, photos_pool)))
            ys.append(2)
            xs.append(preprocess_visual_asset_patch(_synth_chart_diagram(srng, snp, catalog)))
            ys.append(3)
            xs.append(preprocess_visual_asset_patch(_synth_signature(srng, snp)))
            ys.append(4)
        idx = list(range(len(ys)))
        srng.shuffle(idx)
        X = torch.from_numpy(np.stack([xs[i] for i in idx], axis=0))
        y = torch.tensor([ys[i] for i in idx], dtype=torch.long)
        return X, y

    X_tr, y_tr = _make_split(n_per_class_train, tr_photos, tr_negs, seed)
    X_va, y_va = _make_split(n_per_class_val, val_photos, val_negs, seed + 777)
    return X_tr, y_tr, X_va, y_va


def main():
    parser = argparse.ArgumentParser(description="Train UnifiedVisualAssetNet (Model #2)")
    parser.add_argument("--train-per-class", type=int, default=320)
    parser.add_argument("--val-per-class", type=int, default=80)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--run-name", type=str, default="02_Visual_Asset_Net")
    parser.add_argument("--save-every-epoch", action="store_true")
    parser.add_argument("--out", type=str, default=os.path.join(PROJECT_ROOT, "models", "unified_visual_asset_net.pth"))
    args = parser.parse_args()

    torch.set_num_threads(min(8, os.cpu_count() or 4))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    model = UnifiedVisualAssetNet().to(device)
    n_params = count_parameters(model)
    print(f"=== Training Model #2: UnifiedVisualAssetNet ({n_params:,} params = {n_params/1e6:.2f}M) on {device} ===", flush=True)

    X_tr, y_tr, X_va, y_va = build_dataset(args.train_per_class, args.val_per_class)
    print(f"Dataset ready: train={len(X_tr)}, val={len(X_va)} (5 classes: {VISUAL_ASSET_CLASSES})", flush=True)

    exporter = TrainingArtifactExporter(
        PROJECT_ROOT,
        args.run_name,
        args_dict={"arch": "UnifiedVisualAssetNet", "params": n_params, "epochs": args.epochs, "batch_size": args.batch_size, "lr": 1e-3, "train_samples": len(X_tr), "val_samples": len(X_va), "device": str(device)},
        class_names=list(VISUAL_ASSET_CLASSES),
        save_every_epoch=args.save_every_epoch,
    )

    tr_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=args.batch_size, shuffle=True)
    va_loader = DataLoader(TensorDataset(X_va, y_va), batch_size=args.batch_size, shuffle=False)

    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=3e-5)
    crit = nn.CrossEntropyLoss(label_smoothing=0.03)

    best_acc = 0.0
    best_per_cls = {}
    best_state = None
    best_probs_np = None
    best_tgts_np = None
    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss, n_seen = 0.0, 0
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.item()) * bx.size(0)
            n_seen += bx.size(0)
        sched.step()

        model.eval()
        all_probs, all_tgts = [], []
        val_loss_sum, val_seen = 0.0, 0
        with torch.inference_mode():
            for bx, by in va_loader:
                bx, by_d = bx.to(device), by.to(device)
                logits = model(bx)
                val_loss_sum += float(crit(logits, by_d).item()) * bx.size(0)
                val_seen += bx.size(0)
                all_probs.append(torch.softmax(logits, dim=1).cpu())
                all_tgts.append(by)
        probs_t = torch.cat(all_probs, dim=0)
        preds = probs_t.argmax(dim=1)
        tgts = torch.cat(all_tgts)
        acc = float((preds == tgts).float().mean().item())
        per_cls = {}
        for ci, cname in enumerate(VISUAL_ASSET_CLASSES):
            m = tgts == ci
            per_cls[cname] = round(float((preds[m] == ci).float().mean().item()) * 100.0, 2) if m.any() else 100.0
        tr_loss = round(tot_loss / max(1, n_seen), 4)
        va_loss = round(val_loss_sum / max(1, val_seen), 4)
        print(
            f"  [VisualAsset] Ep {ep:02d}/{args.epochs} | loss={tr_loss:.4f} | val_loss={va_loss:.4f} | "
            f"val_acc={acc * 100:.2f}% | {per_cls}",
            flush=True,
        )
        exporter.log_epoch(
            ep,
            {"train_loss": tr_loss, "val_loss": va_loss, "val_acc_pct": round(acc * 100.0, 2), **{f"{k}_pct": v for k, v in per_cls.items()}},
            model=model,
        )
        if acc >= best_acc:
            best_acc = acc
            best_per_cls = per_cls
            best_probs_np = probs_t.numpy()
            best_tgts_np = tgts.numpy()
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    metrics = {"val_acc": round(best_acc * 100.0, 2), "per_class_acc": best_per_cls}
    ckpt = {
        "arch": "UnifiedVisualAssetNet",
        "version": "v6.0-real1",
        "classes": list(VISUAL_ASSET_CLASSES),
        "patch_size": VISUAL_ASSET_PATCH_SIZE,
        "params": n_params,
        "metrics": metrics,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(ckpt, args.out)
    if best_probs_np is not None and best_tgts_np is not None:
        sample_imgs = [(X_va[i, 0].numpy() * 255.0).clip(0, 255).astype(np.uint8) for i in range(min(16, len(X_va)))]
        exporter.finalize_classification(best_tgts_np, best_probs_np, list(VISUAL_ASSET_CLASSES), sample_images=sample_imgs)
    exporter.record_best_weight(args.out)
    log_path = os.path.join(PROJECT_ROOT, "models", "unified_visual_asset_net_log.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(metrics | {"params": n_params, "elapsed_sec": round(time.time() - t0, 1), "epoch_history": exporter.history}, f, indent=2)
    print(f"✓ Saved {args.out} ({n_params/1e6:.2f}M params) in {time.time() - t0:.1f}s | ValAcc={best_acc*100:.2f}% | Artifacts -> {exporter.run_dir}", flush=True)


if __name__ == "__main__":
    main()
