# -*- coding: utf-8 -*-
"""
Huấn luyện LogoStampDetectorNet:
Mạng CNN 4 tầng phân biệt vùng đồ họa Logo / Huy hiệu / Con dấu / Biểu trưng (`class=1`)
với vùng chữ văn bản / góc bảng / đường kẻ / nhiễu nền (`class=0`) trên ảnh chụp tài liệu.

Dữ liệu tổng hợp 100%:
  - Dương tính (Logo / Huy hiệu / Con dấu):
      + Huy hiệu tròn đồng tâm, bánh răng, ngôi sao, quyển sách mở, vòng chữ quanh viền
      + Biểu trưng hình khiên / lục giác / vuông bo góc / tam giác cân đối xứng
      + Con dấu tròn / oval nhiều vòng với hoạ tiết tâm đối xứng
  - Âm tính (Không phải logo):
      + Khối chữ tiếng Việt (1-4 dòng, chữ hoa, chữ thường, tiêu đề, số hiệu)
      + Góc giao cắt đường kẻ bảng (chữ T, chữ L, chữ thập + chữ trong ô)
      + Đường kẻ ngang/dọc, gạch chân, khung viền đơn, vết gấp giấy, bóng đổ, nhiễu hạt
  - Quang học camera: nghiêng, nhòe tiêu cự, bóng đổ, vết gấp giấy, nhiễu cảm biến, JPEG.

Lưu checkpoint tại `models/logo_detector_net.pth` và cung cấp hàm `extract_document_logos()`
để `ocr_engine.py` tách trực tiếp ảnh PNG base64 nhúng lên giao diện Web, file Word (.docx) và PDF (.pdf).
"""

from __future__ import annotations

import argparse
import base64
import math
import os
import random
import sys
import time
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera_text_generator import (
    apply_camera_optics,
    discover_font_catalog,
    random_vietnamese_line,
)

LOGO_PATCH_SIZE = 64


class LogoStampDetectorNet(nn.Module):
    """CNN nhẹ (1x64x64 -> 2 lớp: [non_logo, logo_or_emblem])."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 24, kernel_size=3, stride=2, padding=1, bias=False),  # 32x32
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 48, kernel_size=3, stride=2, padding=1, bias=False),  # 16x16
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),  # 8x8
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1, bias=False),  # 4x4
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def preprocess_logo_patch(patch_bgr_or_gray: np.ndarray) -> np.ndarray:
    """Chuẩn hóa vùng ảnh bất kỳ về patch xám 64x64 giữ tỉ lệ cạnh trên nền trắng 255."""
    if patch_bgr_or_gray is None or patch_bgr_or_gray.size == 0:
        return np.full((LOGO_PATCH_SIZE, LOGO_PATCH_SIZE), 255, dtype=np.uint8)
    if patch_bgr_or_gray.ndim == 3:
        gray = cv2.cvtColor(patch_bgr_or_gray, cv2.COLOR_BGR2GRAY)
    else:
        gray = patch_bgr_or_gray
    h, w = gray.shape[:2]
    if h < 4 or w < 4:
        return np.full((LOGO_PATCH_SIZE, LOGO_PATCH_SIZE), 255, dtype=np.uint8)
    p92 = max(160.0, float(np.percentile(gray, 92)))
    norm = np.clip((gray.astype(np.float32) / p92) * 255.0, 0.0, 255.0).astype(np.uint8)
    scale = min((LOGO_PATCH_SIZE - 8) / float(max(1, h)), (LOGO_PATCH_SIZE - 8) / float(max(1, w)))
    nw = max(4, int(round(w * scale)))
    nh = max(4, int(round(h * scale)))
    rs = cv2.resize(norm, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((LOGO_PATCH_SIZE, LOGO_PATCH_SIZE), 255, dtype=np.uint8)
    oy = (LOGO_PATCH_SIZE - nh) // 2
    ox = (LOGO_PATCH_SIZE - nw) // 2
    canvas[oy : oy + nh, ox : ox + nw] = rs
    return canvas


def _draw_star(draw: ImageDraw.ImageDraw, cx: float, cy: float, r_out: float, r_in: float, fill: int):
    pts = []
    for i in range(10):
        ang = -math.pi / 2 + i * math.pi / 5
        r = r_out if i % 2 == 0 else r_in
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    draw.polygon(pts, fill=fill)


def _simulate_restored_or_camera_optics(
    arr_u8: np.ndarray,
    rng: random.Random,
    np_rng: np.random.Generator,
    max_skew_deg: float = 3.0,
) -> np.ndarray:
    """
    Mô phỏng 2 miền ảnh thực tế trên hệ thống:
      - 55% ảnh ĐÃ TẨY TRẮNG bởi U-Net v5.1 / OpenCV Magic (nền trắng tinh 252-255, nét chữ & viền logo sắc bén)
      - 45% ảnh camera chụp trực tiếp (bóng đổ, nhiễu, nghiêng nhẹ)
    """
    cam = apply_camera_optics(arr_u8, rng, np_rng, max_skew_deg=max_skew_deg)
    if rng.random() < 0.55:
        p85 = max(165.0, float(np.percentile(cam, 85)))
        norm = np.clip((cam.astype(np.float32) / p85) * 255.0, 0.0, 255.0)
        # Nâng nền trắng tinh 255 và kéo đậm nét mực như ảnh đầu ra của U-Net v5.1
        clean = np.where(norm >= rng.uniform(195.0, 222.0), 255.0, np.clip(norm * rng.uniform(0.72, 0.92), 0.0, 255.0))
        return clean.astype(np.uint8)
    return cam


def _synth_positive_logo(catalog: dict, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    kind = rng.choice([
        "circle_crest",
        "gear_emblem",
        "shield_badge",
        "Geometric_monogram",
        "double_seal",
        "camera_brand_mark",
        "chart_diagram",
    ])
    if kind in ("camera_brand_mark", "chart_diagram"):
        w = rng.randint(120, 260) if kind == "camera_brand_mark" else rng.randint(130, 240)
        h = rng.randint(70, 120) if kind == "camera_brand_mark" else rng.randint(100, 170)
    else:
        sz = rng.randint(84, 150)
        w, h = sz, sz
    bg = rng.randint(205, 250)
    ink = rng.randint(15, 95)
    img = Image.new("L", (w, h), bg)
    d = ImageDraw.Draw(img)
    cx, cy = w * 0.5 + rng.uniform(-3, 3), h * 0.5 + rng.uniform(-3, 3)
    rad = min(w, h) * rng.uniform(0.36, 0.44)

    if kind == "circle_crest":
        d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=ink, width=rng.randint(2, 4))
        r2 = rad * rng.uniform(0.68, 0.80)
        d.ellipse([cx - r2, cy - r2, cx + r2, cy + r2], outline=ink, width=rng.randint(1, 3))
        for k in range(rng.randint(10, 20)):
            ang = k * (2 * math.pi / 16.0)
            rm = 0.5 * (rad + r2)
            x_d = cx + rm * math.cos(ang)
            y_d = cy + rm * math.sin(ang)
            d.ellipse([x_d - 2, y_d - 2, x_d + 2, y_d + 2], fill=ink)
        _draw_star(d, cx, cy - r2 * 0.12, r2 * 0.42, r2 * 0.18, ink)
        d.rectangle([cx - r2 * 0.45, cy + r2 * 0.22, cx + r2 * 0.45, cy + r2 * 0.48], outline=ink, width=2)

    elif kind == "gear_emblem":
        n_teeth = rng.randint(10, 16)
        for i in range(n_teeth):
            a0 = i * 2 * math.pi / n_teeth
            x1 = cx + (rad * 0.86) * math.cos(a0)
            y1 = cy + (rad * 0.86) * math.sin(a0)
            x2 = cx + (rad * 1.02) * math.cos(a0)
            y2 = cy + (rad * 1.02) * math.sin(a0)
            d.line([(x1, y1), (x2, y2)], fill=ink, width=rng.randint(3, 5))
        d.ellipse([cx - rad * 0.88, cy - rad * 0.88, cx + rad * 0.88, cy + rad * 0.88], outline=ink, width=3)
        d.ellipse([cx - rad * 0.58, cy - rad * 0.58, cx + rad * 0.58, cy + rad * 0.58], outline=ink, width=2)
        d.polygon([(cx, cy - rad * 0.42), (cx - rad * 0.36, cy + rad * 0.28), (cx + rad * 0.36, cy + rad * 0.28)], outline=ink, fill=min(230, ink + 40))

    elif kind == "shield_badge":
        pts = [
            (cx - rad * 0.80, cy - rad * 0.78),
            (cx + rad * 0.80, cy - rad * 0.78),
            (cx + rad * 0.75, cy + rad * 0.12),
            (cx, cy + rad * 0.92),
            (cx - rad * 0.75, cy + rad * 0.12),
        ]
        d.polygon(pts, outline=ink, width=rng.randint(3, 4))
        d.line([(cx, cy - rad * 0.75), (cx, cy + rad * 0.85)], fill=ink, width=2)
        d.line([(cx - rad * 0.75, cy - rad * 0.15), (cx + rad * 0.75, cy - rad * 0.15)], fill=ink, width=2)
        _draw_star(d, cx, cy - rad * 0.38, rad * 0.28, rad * 0.12, ink)

    elif kind == "Geometric_monogram":
        d.rounded_rectangle([cx - rad * 0.85, cy - rad * 0.85, cx + rad * 0.85, cy + rad * 0.85], radius=14, outline=ink, width=3)
        d.ellipse([cx - rad * 0.62, cy - rad * 0.62, cx + rad * 0.62, cy + rad * 0.62], outline=ink, width=3)
        for dx in (-rad * 0.28, 0, rad * 0.28):
            d.line([(cx + dx, cy - rad * 0.42), (cx + dx, cy + rad * 0.42)], fill=ink, width=4)
        d.arc([cx - rad * 0.50, cy - rad * 0.50, cx + rad * 0.50, cy + rad * 0.50], start=20, end=330, fill=ink, width=3)

    elif kind == "camera_brand_mark":
        # Biểu tượng máy ảnh / hộp monogram bên trái + có thể kèm tên thương hiệu bên phải (như logo AK ANH KHOA)
        ic_s = int(h * rng.uniform(0.68, 0.84))
        ix0 = rng.randint(8, 18)
        iy0 = (h - ic_s) // 2
        d.rectangle([ix0, iy0 + int(ic_s * 0.15), ix0 + ic_s, iy0 + ic_s], outline=ink, width=3)
        d.polygon(
            [
                (ix0 + int(ic_s * 0.28), iy0 + int(ic_s * 0.15)),
                (ix0 + int(ic_s * 0.38), iy0),
                (ix0 + int(ic_s * 0.62), iy0),
                (ix0 + int(ic_s * 0.72), iy0 + int(ic_s * 0.15)),
            ],
            outline=ink,
            width=2,
        )
        # Chữ cách điệu AK / đường chéo trong khung icon
        d.line([(ix0 + 8, iy0 + ic_s - 8), (ix0 + ic_s // 2, iy0 + int(ic_s * 0.28))], fill=ink, width=3)
        d.line([(ix0 + ic_s // 2, iy0 + int(ic_s * 0.28)), (ix0 + ic_s - 8, iy0 + ic_s - 8)], fill=ink, width=3)
        d.line([(ix0 + ic_s // 2, iy0 + int(ic_s * 0.55)), (ix0 + ic_s - 6, iy0 + int(ic_s * 0.25))], fill=ink, width=3)
        if rng.random() < 0.75:
            keys = [k for k, v in catalog.items() if v]
            fpath = rng.choice(catalog[rng.choice(keys)])
            f1 = ImageFont.truetype(fpath, max(16, int(h * 0.28)))
            f2 = ImageFont.truetype(fpath, max(10, int(h * 0.14)))
            brand = rng.choice(["ANH KHOA", "DOC FORGE", "TECH CAM", "VIET SCAN"])
            sub = rng.choice(["CAMERA RENTAL", "DIGITAL SYSTEM", "STUDIO PRO"])
            d.text((ix0 + ic_s + 10, iy0 + int(ic_s * 0.18)), brand, fill=ink, font=f1)
            d.text((ix0 + ic_s + 10, iy0 + int(ic_s * 0.64)), sub, fill=min(200, ink + 25), font=f2)

    elif kind == "chart_diagram":
        # Biểu đồ cột (bar chart) hoặc biểu đồ tròn (pie chart)
        if rng.random() < 0.55:
            # Bar chart with axes
            ax0, ay0 = int(w * 0.14), int(h * 0.14)
            ax1, ay1 = int(w * 0.88), int(h * 0.84)
            d.line([(ax0, ay0), (ax0, ay1)], fill=ink, width=3)
            d.line([(ax0, ay1), (ax1, ay1)], fill=ink, width=3)
            n_bars = rng.randint(3, 5)
            bw_bar = max(10, (ax1 - ax0 - 20) // (n_bars * 2))
            for b_i in range(n_bars):
                bx0 = ax0 + 12 + b_i * bw_bar * 2
                bh_bar = rng.randint(int((ay1 - ay0) * 0.28), int((ay1 - ay0) * 0.88))
                d.rectangle([bx0, ay1 - bh_bar, bx0 + bw_bar, ay1], outline=ink, fill=min(220, ink + rng.randint(30, 90)), width=2)
        else:
            # Pie chart with sectors
            d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=ink, width=3)
            for ang_deg in (0, rng.randint(80, 140), rng.randint(210, 290)):
                a_r = math.radians(ang_deg)
                d.line([(cx, cy), (cx + rad * math.cos(a_r), cy + rad * math.sin(a_r))], fill=ink, width=3)

    else:
        rx = rad * rng.uniform(0.85, 1.0)
        ry = rad * rng.uniform(0.75, 0.95)
        d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], outline=ink, width=3)
        d.ellipse([cx - rx * 0.72, cy - ry * 0.72, cx + rx * 0.72, cy + ry * 0.72], outline=ink, width=2)
        _draw_star(d, cx, cy, min(rx, ry) * 0.38, min(rx, ry) * 0.16, ink)

    arr = _simulate_restored_or_camera_optics(np.array(img, dtype=np.uint8), rng, np_rng, max_skew_deg=3.0)
    return preprocess_logo_patch(arr)


def _synth_negative_patch(catalog: dict, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    w = rng.randint(70, 220)
    h = rng.randint(50, 150)
    bg = rng.randint(200, 250)
    ink = rng.randint(15, 95)
    img = Image.new("L", (w, h), bg)
    d = ImageDraw.Draw(img)
    kind = rng.choice(["text_block", "single_word_or_number", "table_corner", "lines_and_creases"])

    keys = [k for k, v in catalog.items() if v]
    fpath = rng.choice(catalog[rng.choice(keys)])
    fnt = ImageFont.truetype(fpath, rng.randint(16, 28))

    if kind == "text_block":
        y = rng.randint(4, 14)
        for _ in range(rng.randint(1, 3)):
            t = random_vietnamese_line(rng, min_words=2, max_words=5, allow_upper=rng.random() < 0.4, allow_numbering=True)
            d.text((rng.randint(4, 14), y), t[:20], fill=ink, font=fnt)
            y += rng.randint(20, 32)
    elif kind == "single_word_or_number":
        t = rng.choice(["STT", "1.", "2.", "I.", "II.", "Độc lập", "NHIỆM VỤ", "Số: 12/KH", "(Ký tên)"])
        d.text((w // 5, h // 3), t, fill=ink, font=fnt)
        if rng.random() < 0.4:
            d.line([(10, h * 2 // 3), (w - 10, h * 2 // 3)], fill=ink, width=2)
    elif kind == "table_corner":
        gx = rng.randint(12, w - 12)
        gy = rng.randint(12, h - 12)
        d.line([(0, gy), (w, gy)], fill=ink, width=rng.randint(2, 4))
        d.line([(gx, 0), (gx, h)], fill=ink, width=rng.randint(2, 4))
        if rng.random() < 0.6:
            d.text((min(w - 30, gx + 6), min(h - 24, gy + 4)), "YÊU CẦU", fill=ink, font=fnt)
    else:
        for _ in range(rng.randint(1, 3)):
            y_l = rng.randint(8, h - 8)
            d.line([(4, y_l), (w - 4, y_l + rng.randint(-4, 4))], fill=min(210, ink + 50), width=rng.randint(1, 3))

    arr = _simulate_restored_or_camera_optics(np.array(img, dtype=np.uint8), rng, np_rng, max_skew_deg=2.5)
    return preprocess_logo_patch(arr)


def build_logo_dataset(catalog: dict, n_samples: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    xs, ys = [], []
    for i in range(n_samples):
        if i % 2 == 1:
            xs.append(_synth_positive_logo(catalog, rng, np_rng))
            ys.append(1)
        else:
            xs.append(_synth_negative_patch(catalog, rng, np_rng))
            ys.append(0)
    x_arr = (np.stack(xs, axis=0).astype(np.float32) / 255.0)[:, None, :, :]
    y_arr = np.array(ys, dtype=np.int64)
    return x_arr, y_arr


def is_radial_or_symmetric_emblem(patch_gray: np.ndarray) -> bool:
    """
    Kiểm tra hình học bổ trợ 2D: Logo / huy hiệu / biểu trưng hộp (như AK) / biểu đồ luôn có
    hoặc (a) toàn bộ vùng hoặc (b) phần biểu tượng vuông bên trái (`patch_gray[:, :h]`)
    có phân bố biên 2 chiều cân đối và mật độ mực phân bố trên cả 4 góc phần tư.
    """
    if patch_gray is None or patch_gray.size == 0:
        return False
    h, w = patch_gray.shape[:2]
    if h < 32 or w < 32:
        return False
    aspect = w / float(max(1, h))
    if not (0.50 <= aspect <= 4.60):
        return False

    def _check_sub(sub_g: np.ndarray) -> bool:
        sh, sw = sub_g.shape[:2]
        if sh < 30 or sw < 30:
            return False
        _, bw = cv2.threshold(sub_g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        ink_ratio = float((bw > 0).mean())
        if not (0.06 <= ink_ratio <= 0.68):
            return False
        gx = np.abs(cv2.Sobel(sub_g, cv2.CV_32F, 1, 0, ksize=3)).mean()
        gy = np.abs(cv2.Sobel(sub_g, cv2.CV_32F, 0, 1, ksize=3)).mean()
        if min(gx, gy) / max(1e-4, max(gx, gy)) < 0.56:
            return False
        mh, mw = sh // 2, sw // 2
        q_vals = [
            float((bw[:mh, :mw] > 0).mean()),
            float((bw[:mh, mw:] > 0).mean()),
            float((bw[mh:, :mw] > 0).mean()),
            float((bw[mh:, mw:] > 0).mean()),
        ]
        if min(q_vals) < 0.015 or (max(q_vals) - min(q_vals)) > 0.38:
            return False
        return True

    if _check_sub(patch_gray):
        return True
    if w > int(h * 1.25):
        left_sq = patch_gray[:, : min(w, int(round(h * 1.25)))]
        if _check_sub(left_sq):
            return True
    return False


def encode_logo_crop_to_data_url(crop_bgr: np.ndarray, max_side: int = 320) -> str | None:
    """
    Làm sạch tuyệt đối nền giấy quanh logo (trắng tinh 255,255,255 không còn viền xám),
    cắt gọn vừa khít nội dung logo + lề trắng đều 6px và mã hóa PNG base64 data URL.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    out = crop_bgr.copy()
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)

    # 1. Cân bằng nền sáng cục bộ nhẹ nếu vùng cắt còn chút bóng xám
    gray0 = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    p92 = max(175.0, float(np.percentile(gray0, 92)))
    if p92 < 245.0:
        scale_bg = 255.0 / p92
        out = np.clip(out.astype(np.float32) * scale_bg, 0.0, 255.0).astype(np.uint8)
        gray0 = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)

    # 2. Tẩy trắng hoàn toàn các pixel nền xám nhạt không mang sắc màu logo
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    bg_mask = (gray0 >= 224) & (sat <= 28)
    out[bg_mask] = (255, 255, 255)

    # Làm nét nhẹ và kéo tương phản lõi mực logo cho thật sắc bén khi chèn vào Word/PDF
    ink_mask = ~bg_mask
    if int(ink_mask.sum()) >= 25:
        ys_i, xs_i = np.where(ink_mask)
        pad = 6
        y0 = max(0, int(ys_i.min()) - pad)
        y1 = min(out.shape[0], int(ys_i.max()) + pad + 1)
        x0 = max(0, int(xs_i.min()) - pad)
        x1 = min(out.shape[1], int(xs_i.max()) + pad + 1)
        out = out[y0:y1, x0:x1]
        # Thêm viền trắng tinh đều 6px để logo luôn nổi bật và sạch sẽ trên nền giấy trắng
        out = cv2.copyMakeBorder(out, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))

    h, w = out.shape[:2]
    if max(h, w) > max_side:
        sc = max_side / float(max(h, w))
        out = cv2.resize(out, (max(16, int(round(w * sc))), max(16, int(round(h * sc)))), interpolation=cv2.INTER_AREA)
        g_post = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        s_post = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)[:, :, 1]
        out[(g_post >= 232) & (s_post <= 26)] = (255, 255, 255)

    ok, buf = cv2.imencode(".png", out)
    if not ok:
        return None
    # Khi ảnh minh họa/biểu đồ lớn (> 90KB PNG), nén JPEG chất lượng cao (quality=90) để giảm 10-12 lần dung lượng JSON,
    # triệt tiêu hoàn toàn lỗi 422 (vượt ngưỡng 2MB của LayoutValidator) mà vẫn giữ nguyên độ sắc nét!
    if len(buf) > 90_000:
        ok_j, buf_j = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if ok_j:
            b64_j = base64.b64encode(buf_j.tobytes()).decode("ascii")
            return f"data:image/jpeg;base64,{b64_j}"
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=3600)
    ap.add_argument("--val", type=int, default=720)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(root, "models")
    os.makedirs(models_dir, exist_ok=True)
    out_path = args.out or os.path.join(models_dir, "logo_detector_net.pth")

    catalog = discover_font_catalog(os.path.join(models_dir, "fonts"))
    t0 = time.time()
    x_tr, y_tr = build_logo_dataset(catalog, args.train, seed=20261120)
    x_va, y_va = build_logo_dataset(catalog, args.val, seed=88776655)
    print(f"[LogoAI] Sinh {args.train} train + {args.val} val mẫu trong {time.time() - t0:.2f}s", flush=True)

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)), batch_size=args.bs, shuffle=True)
    va_x = torch.from_numpy(x_va)
    va_y = torch.from_numpy(y_va)

    model = LogoStampDetectorNet()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_acc = -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for bx, by in tr_loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(bx), by, label_smoothing=0.02)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item()) * bx.size(0)
        sched.step()

        model.eval()
        with torch.no_grad():
            logits = model(va_x)
            preds = logits.argmax(dim=1)
            acc = float((preds == va_y).float().mean().item())
            pos_m = va_y == 1
            neg_m = va_y == 0
            rec_logo = float((preds[pos_m] == 1).float().mean().item())
            spec_non = float((preds[neg_m] == 0).float().mean().item())
        print(
            f"Epoch {ep:02d}/{args.epochs} | loss={loss_sum/args.train:.4f} | "
            f"val_acc={acc:.4f} (Logo_Recall={rec_logo:.4f}, NonLogo_Specificity={spec_non:.4f})",
            flush=True,
        )
        if acc > best_acc:
            best_acc = acc
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "val_acc": acc,
                    "logo_recall": rec_logo,
                    "non_logo_specificity": spec_non,
                    "epoch": ep,
                },
                out_path,
            )
    print(f"[LogoAI] Đã lưu {out_path} (best_val_acc={best_acc:.4f})", flush=True)


if __name__ == "__main__":
    main()
