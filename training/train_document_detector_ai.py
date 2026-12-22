# -*- coding: utf-8 -*-
"""
Huấn luyện từ đầu (from scratch, 100% thuần PyTorch, KHÔNG dùng bất kỳ model có sẵn nào)
mô hình `DocumentCornerSegNet` (~5.25M params) trên toàn bộ bộ dataset thực tế `real` .. `real11`.

Đầu ra:
  - Trọng số tốt nhất: `models/document_detector_net.pth`
  - Bộ minh chứng báo cáo 4 nhóm đầy đủ: `Training_Artifacts_Submit/01_Document_Detection_SelfTrained/`
      1. `args.yaml`, `results.csv`, `train_log.txt`
      2. `results.png`, `PR_curve.png`, `F1_curve.png`, `P_curve.png`, `R_curve.png`
      3. `confusion_matrix.png`, `confusion_matrix_normalized.png`
      4. `val_batch0_labels.jpg`, `val_batch0_pred.jpg`, `test_evaluation/`, `weights/best.pth`, `REPORT.md`
"""

from __future__ import annotations

import argparse
import datetime
import glob
import hashlib
import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER_DIR = os.path.join(PROJECT_ROOT, "worker")
TRAINING_DIR = os.path.join(PROJECT_ROOT, "training")
for _p in (PROJECT_ROOT, WORKER_DIR, TRAINING_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from epoch_logger import TrainingArtifactExporter
from unified_models import DOC_DETECTOR_INPUT_SIZE, DocumentCornerSegNet, count_parameters

DATASET_CANDIDATES = [
    "real", "real1", "real2", "real3", "real4", "real5",
    "real6", "real7", "real8", "real9", "real10", "real11",
]


# ─── Hình học 4 góc & trích xuất tứ giác từ mask ──────────────────────────────

def order_corners(pts: np.ndarray) -> np.ndarray:
    """Sắp xếp 4 điểm theo thứ tự TL, TR, BR, BL (tọa độ ảnh, y hướng xuống)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]
    start = int(np.argmin(pts.sum(axis=1)))
    return np.roll(pts, -start, axis=0)


def is_plausible_quad(quad: np.ndarray, min_area: float, min_angle: float = 42.0, max_angle: float = 138.0) -> bool:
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


def rasterize_quad(corners_norm: np.ndarray, size: int) -> np.ndarray:
    """Vẽ mask nhị phân [0, 1] float32 (size x size) từ 4 góc chuẩn hóa [0, 1]."""
    mask = np.zeros((size, size), dtype=np.uint8)
    pts = np.round(np.clip(corners_norm, 0.0, 1.0) * (size - 1)).astype(np.int32)
    cv2.fillConvexPoly(mask, pts, 1)
    return mask.astype(np.float32)


def quad_iou_norm(pred_quad: np.ndarray, gt_quad: np.ndarray, size: int = 128) -> float:
    m1 = rasterize_quad(pred_quad, size) > 0.5
    m2 = rasterize_quad(gt_quad, size) > 0.5
    inter = float(np.sum(m1 & m2))
    union = float(np.sum(m1 | m2))
    return inter / max(1.0, union)


def extract_quad_from_prediction(
    mask_prob: np.ndarray,
    pred_corners_norm: np.ndarray | None = None,
    prob_thresh: float = 0.50,
) -> Tuple[np.ndarray | None, float]:
    """
    Trích xuất 4 góc (TL, TR, BR, BL) chuẩn hóa [0, 1] tối ưu nhất từ đầu ra của DocumentCornerSegNet:
    So sánh Mask-IoU giữa tứ giác approxPolyDP, hình chữ nhật nghiêng minAreaRect,
    tứ giác cực trị (extreme-point quad) và đầu hồi quy góc trực tiếp -> chọn tứ giác khớp mask nhất.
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

    candidates: List[Tuple[float, np.ndarray]] = []
    hull = cv2.convexHull(largest)
    peri = cv2.arcLength(hull, True)

    # 1. approxPolyDP trên convex hull (ưu tiên nhẹ +0.004 vì khớp chính xác hình thang phối cảnh)
    for eps in (0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.065, 0.08, 0.10):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            q = order_corners(approx.reshape(4, 2))
            q[:, 0] = np.clip(q[:, 0], 0, mw - 1)
            q[:, 1] = np.clip(q[:, 1], 0, mh - 1)
            if is_plausible_quad(q, min_area):
                candidates.append((_mask_iou(q) + 0.004, q))

    # 2. minAreaRect fallback (chống khuyết góc / cong mép)
    rect = cv2.minAreaRect(hull)
    box_pts = cv2.boxPoints(rect)
    box_pts[:, 0] = np.clip(box_pts[:, 0], 0, mw - 1)
    box_pts[:, 1] = np.clip(box_pts[:, 1], 0, mh - 1)
    q_rect = order_corners(box_pts)
    if is_plausible_quad(q_rect, min_area):
        candidates.append((_mask_iou(q_rect), q_rect))

    # 3. 4 điểm cực trị trên hull (x+y min/max, x-y max/min)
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

    # 4. Đầu hồi quy 4 góc trực tiếp từ DocumentCornerSegNet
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
    q_norm = best_q.copy()
    q_norm[:, 0] /= float(max(1, mw - 1))
    q_norm[:, 1] /= float(max(1, mh - 1))
    return order_corners(np.clip(q_norm, 0.0, 1.0)), min(0.999, conf * min(1.0, best_score + 0.05))


# ─── Nạp dữ liệu không rò rỉ (Zero Data Leakage) ──────────────────────────────

def _parse_quad_label(label_path: str) -> np.ndarray | None:
    try:
        lines = [ln.strip() for ln in open(label_path, "r", encoding="utf-8").read().splitlines() if ln.strip()]
        if not lines:
            return None
        toks = lines[0].split()
        if len(toks) >= 9:
            coords = [float(v) for v in toks[1:9]]
            pts = np.array(coords, dtype=np.float32).reshape(4, 2)
            return order_corners(np.clip(pts, 0.0, 1.0))
        if len(toks) == 5:
            cx, cy, bw, bh = [float(v) for v in toks[1:5]]
            pts = np.array([
                [cx - bw / 2, cy - bh / 2],
                [cx + bw / 2, cy - bh / 2],
                [cx + bw / 2, cy + bh / 2],
                [cx - bw / 2, cy + bh / 2],
            ], dtype=np.float32)
            return order_corners(np.clip(pts, 0.0, 1.0))
    except Exception:
        return None
    return None


def load_unique_real_splits(
    project_root: str,
    cache_size: int = DOC_DETECTOR_INPUT_SIZE,
) -> Dict[str, List[Dict]]:
    """
    Nạp toàn bộ ảnh & nhãn 4 góc từ `real`..`real11/01_Document_Detection/`,
    tự động khử trùng lặp bằng MD5 của ảnh gốc để đảm bảo 0% data leakage giữa train/val/test.
    """
    splits: Dict[str, List[Dict]] = {"train": [], "val": [], "test": []}
    seen_hashes: set[str] = set()
    skipped_dups = 0

    for ds_name in DATASET_CANDIDATES:
        ds_dir = os.path.join(project_root, ds_name, "01_Document_Detection")
        if not os.path.isdir(ds_dir):
            continue
        for split in ("test", "val", "train"):  # ưu tiên giữ test/val trước để tuyệt đối không lọt vào train
            img_dir = os.path.join(ds_dir, "images", split)
            lbl_dir = os.path.join(ds_dir, "labels", split)
            if not os.path.isdir(img_dir):
                continue
            for img_path in sorted(glob.glob(os.path.join(img_dir, "*"))):
                if not img_path.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                    continue
                stem = os.path.splitext(os.path.basename(img_path))[0]
                lbl_path = os.path.join(lbl_dir, stem + ".txt")
                if not os.path.isfile(lbl_path):
                    continue
                corners = _parse_quad_label(lbl_path)
                if corners is None:
                    continue
                raw_bytes = open(img_path, "rb").read()
                md5 = hashlib.md5(raw_bytes).hexdigest()
                if md5 in seen_hashes:
                    skipped_dups += 1
                    continue
                seen_hashes.add(md5)

                img_bgr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                if img_bgr is None:
                    continue
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                img_small = cv2.resize(img_rgb, (cache_size, cache_size), interpolation=cv2.INTER_AREA)

                # Trích riêng mặt giấy phẳng sạch (để phục vụ ghép phối cảnh bàn học / nghiêng góc)
                src_px = corners * np.array([cache_size - 1, cache_size - 1], dtype=np.float32)
                dst_px = np.array([
                    [0, 0], [cache_size - 1, 0], [cache_size - 1, cache_size - 1], [0, cache_size - 1]
                ], dtype=np.float32)
                mat = cv2.getPerspectiveTransform(src_px, dst_px)
                rectified_page = cv2.warpPerspective(
                    img_small, mat, (cache_size, cache_size),
                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
                )

                splits[split].append({
                    "id": f"{ds_name}/{stem}",
                    "dataset": ds_name,
                    "rgb": img_small,
                    "page": rectified_page,
                    "corners": corners.astype(np.float32),
                })

    print(
        f"[Dataset] Unique real images loaded (0% leakage, skipped {skipped_dups} dups): "
        f"train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}"
    )
    return splits


# ─── Bộ tạo cảnh bàn làm việc / phối cảnh nghiêng tự tổng hợp từ dataset thật ─

def _synthesize_desk_background(size: int, rng: np.random.Generator) -> np.ndarray:
    """Sinh nền bàn đa dạng (bàn tối, vân gỗ, thảm/vải, bàn lộn xộn, bàn xám sáng) thuần NumPy/OpenCV."""
    mode = int(rng.integers(0, 5))
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)

    if mode == 0:
        # Bàn mờ tối / đen / xanh đậm / nâu sẫm (phổ biến nhất trên bàn quét IoT)
        base = rng.uniform(14, 78, size=(1, 1, 3)).astype(np.float32)
        grad = (rng.uniform(-22, 22) * (xx - 0.5) + rng.uniform(-22, 22) * (yy - 0.5))[..., None]
        bg = base + grad + rng.normal(0, rng.uniform(2.5, 7.0), size=(size, size, 3)).astype(np.float32)
    elif mode == 1:
        # Bàn vân gỗ tự nhiên
        wood_tone = np.array([rng.uniform(85, 165), rng.uniform(55, 120), rng.uniform(32, 82)], dtype=np.float32)
        freq = rng.uniform(10.0, 32.0)
        angle = rng.uniform(0.0, math.pi)
        coord = xx * math.cos(angle) + yy * math.sin(angle)
        warp = 0.04 * np.sin(yy * rng.uniform(4, 12) + xx * rng.uniform(3, 9))
        grain = np.sin((coord + warp) * freq * math.pi) * rng.uniform(8, 22)
        bg = wood_tone[None, None, :] + grain[..., None] + rng.normal(0, 4.0, size=(size, size, 3)).astype(np.float32)
    elif mode == 2:
        # Mặt bàn vải / thảm / bê tông / tấm lót chuột có nhiễu hạt đa tần
        base = rng.uniform(30, 125, size=(1, 1, 3)).astype(np.float32)
        coarse = cv2.resize(
            rng.normal(0, 18.0, size=(size // 8, size // 8, 3)).astype(np.float32),
            (size, size), interpolation=cv2.INTER_LINEAR,
        )
        fine = rng.normal(0, 6.0, size=(size, size, 3)).astype(np.float32)
        bg = base + coarse + fine
    elif mode == 3:
        # Mặt bàn phức tạp có mép sổ / bàn phím / cạnh bàn / nền tương phản
        base = rng.uniform(25, 110, size=(1, 1, 3)).astype(np.float32)
        bg = np.broadcast_to(base, (size, size, 3)).copy()
        for _ in range(int(rng.integers(2, 6))):
            x1 = int(rng.integers(0, size - 20))
            y1 = int(rng.integers(0, size - 20))
            x2 = int(rng.integers(x1 + 15, min(size, x1 + size // 2)))
            y2 = int(rng.integers(y1 + 15, min(size, y1 + size // 2)))
            col = rng.uniform(15, 150, size=(3,)).tolist()
            cv2.rectangle(bg, (x1, y1), (x2, y2), col, -1)
        bg = cv2.GaussianBlur(bg, (5, 5), 0) + rng.normal(0, 4.0, size=(size, size, 3)).astype(np.float32)
    else:
        # Case khó: mặt bàn xám/be sáng (115..175) với đổ bóng & đường lưới nhẹ
        base = rng.uniform(115, 172, size=(1, 1, 3)).astype(np.float32)
        grad = (rng.uniform(-25, 25) * (xx - 0.5) + rng.uniform(-25, 25) * (yy - 0.5))[..., None]
        bg = base + grad + rng.normal(0, 5.0, size=(size, size, 3)).astype(np.float32)

    return np.clip(bg, 0, 255).astype(np.uint8)


def _apply_shadow_and_photometric(img_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Mô phỏng ánh sáng camera thực tế: đổi sáng/tương phản, ám vàng, bóng điện thoại/tay, mờ nhẹ."""
    out = img_rgb.astype(np.float32)
    h, w = out.shape[:2]

    # Brightness / contrast / color temperature jitter
    alpha = float(rng.uniform(0.76, 1.22))
    beta = float(rng.uniform(-22.0, 18.0))
    tint = rng.uniform(0.92, 1.08, size=(1, 1, 3)).astype(np.float32)
    out = out * alpha * tint + beta

    # Random cast shadow band (45% prob) — giống bóng bàn tay / bóng đèn bàn trên tờ giấy thật
    if rng.random() < 0.45:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) / float(h)
        ang = float(rng.uniform(0, 2.0 * math.pi))
        pos = float(rng.uniform(0.20, 0.80))
        sharp = float(rng.uniform(8.0, 24.0))
        strength = float(rng.uniform(0.45, 0.78))
        proj = (xx - 0.5) * math.cos(ang) + (yy - 0.5) * math.sin(ang) + 0.5
        shadow = 1.0 / (1.0 + np.exp(-sharp * (proj - pos)))
        factor = strength + (1.0 - strength) * shadow
        out = out * factor[..., None]

    # Sensor noise
    if rng.random() < 0.50:
        out += rng.normal(0, float(rng.uniform(1.5, 6.0)), size=out.shape).astype(np.float32)

    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < 0.25:
        out_u8 = cv2.GaussianBlur(out_u8, (3, 3), float(rng.uniform(0.4, 1.1)))
    return out_u8


def synthesize_tilted_desk_sample(
    page_rgb: np.ndarray,
    size: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Ghép một trang tài liệu thật lên nền bàn với xoay góc (-34°..+34°), méo phối cảnh (keystone),
    bóng đổ dưới mép giấy và bóng/ngón tay che nhẹ sát rìa. Trả về (rgb_u8, corners_norm).
    """
    bg = _synthesize_desk_background(size, rng).astype(np.float32)

    # Tạo hình chữ nhật trang giấy cơ bản (dọc hoặc ngang) rồi xoay & méo phối cảnh
    for _ in range(25):
        portrait = rng.random() < 0.80
        scale = float(rng.uniform(0.48, 0.86))
        if portrait:
            bh = scale * size
            bw = bh * float(rng.uniform(0.62, 0.84))
        else:
            bw = scale * size
            bh = bw * float(rng.uniform(0.62, 0.84))

        cx = float(rng.uniform(0.5 * bw + 0.04 * size, size - 0.5 * bw - 0.04 * size)) if bw < 0.90 * size else 0.5 * size
        cy = float(rng.uniform(0.5 * bh + 0.04 * size, size - 0.5 * bh - 0.04 * size)) if bh < 0.90 * size else 0.5 * size

        base_pts = np.array([
            [-bw * 0.5, -bh * 0.5],
            [ bw * 0.5, -bh * 0.5],
            [ bw * 0.5,  bh * 0.5],
            [-bw * 0.5,  bh * 0.5],
        ], dtype=np.float32)

        theta = math.radians(float(rng.uniform(-34.0, 34.0)))
        c, s = math.cos(theta), math.sin(theta)
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        pts = base_pts @ rot.T + np.array([cx, cy], dtype=np.float32)

        # Méo phối cảnh keystone (một cạnh hẹp hơn giống chụp nghiêng từ trên xuống 15°-45°)
        jitter = rng.uniform(-0.075, 0.075, size=(4, 2)).astype(np.float32) * size
        pts = pts + jitter
        if np.all(pts >= 3.0) and np.all(pts <= size - 4.0):
            pts = order_corners(pts)
            area_ratio = float(cv2.contourArea(pts)) / float(size * size)
            if 0.18 <= area_ratio <= 0.84 and is_plausible_quad(pts, 0.18 * size * size, min_angle=55.0, max_angle=125.0):
                break
    else:
        margin = int(size * 0.14)
        pts = np.array([
            [margin, margin], [size - margin, margin],
            [size - margin, size - margin], [margin, size - margin],
        ], dtype=np.float32)

    # Nhẹ nhàng chỉnh độ sáng mặt giấy cho tự nhiên trước khi dán lên bàn
    page_aug = page_rgb.astype(np.float32)
    if rng.random() < 0.5:
        page_aug = np.clip(page_aug * float(rng.uniform(0.86, 1.12)) + float(rng.uniform(-10, 12)), 0, 255)
    if rng.random() < 0.5:
        page_aug = np.ascontiguousarray(page_aug[:, ::-1, :])

    src_pts = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(src_pts, pts)
    warped_page = cv2.warpPerspective(
        page_aug.astype(np.uint8), mat, (size, size),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float32)

    # Soft drop shadow dưới mép tờ giấy
    paper_mask = np.zeros((size, size), dtype=np.uint8)
    cv2.fillConvexPoly(paper_mask, np.round(pts).astype(np.int32), 255)
    dx, dy = int(rng.integers(-6, 7)), int(rng.integers(2, 9))
    sh_mat = np.float32([[1, 0, dx], [0, 1, dy]])
    shadow_mask = cv2.warpAffine(paper_mask, sh_mat, (size, size))
    shadow_blur = cv2.GaussianBlur(shadow_mask, (15, 15), 0).astype(np.float32) / 255.0
    bg = bg * (1.0 - 0.45 * shadow_blur[..., None])

    # Anti-aliased alpha edge blending
    alpha = cv2.GaussianBlur(paper_mask, (3, 3), 0).astype(np.float32) / 255.0
    comp = bg * (1.0 - alpha[..., None]) + warped_page * alpha[..., None]

    # Đôi khi thêm bóng ngón tay / cạnh vật thể đè nhẹ lên 1 góc rìa (12% prob)
    if rng.random() < 0.12:
        edge_idx = int(rng.integers(0, 4))
        p_a, p_b = pts[edge_idx], pts[(edge_idx + 1) % 4]
        t_pos = float(rng.uniform(0.2, 0.8))
        fx, fy = int(p_a[0] * t_pos + p_b[0] * (1 - t_pos)), int(p_a[1] * t_pos + p_b[1] * (1 - t_pos))
        f_col = [float(rng.uniform(120, 195)), float(rng.uniform(90, 155)), float(rng.uniform(75, 135))]
        cv2.ellipse(
            comp, (fx, fy),
            (int(rng.integers(8, 18)), int(rng.integers(5, 12))),
            float(rng.uniform(0, 180)), 0, 360, f_col, -1,
        )

    comp_u8 = _apply_shadow_and_photometric(np.clip(comp, 0, 255).astype(np.uint8), rng)
    corners_norm = order_corners(pts / float(size - 1))
    return comp_u8, corners_norm


def augment_real_sample(
    rgb: np.ndarray,
    corners_norm: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Tăng cường ảnh thật giữ nguyên khung camera: lật ngang/dọc, xoay 180°, chỉnh sáng & bóng."""
    img = rgb.copy()
    pts = corners_norm.copy()
    if rng.random() < 0.5:
        img = np.ascontiguousarray(img[:, ::-1, :])
        pts[:, 0] = 1.0 - pts[:, 0]
    if rng.random() < 0.25:
        img = np.ascontiguousarray(img[::-1, :, :])
        pts[:, 1] = 1.0 - pts[:, 1]
    img = _apply_shadow_and_photometric(img, rng)
    return img, order_corners(np.clip(pts, 0.0, 1.0))


# ─── PyTorch Datasets ─────────────────────────────────────────────────────────

class DocDetectorTrainDataset(Dataset):
    def __init__(
        self,
        items: List[Dict],
        samples_per_epoch: int,
        size: int = DOC_DETECTOR_INPUT_SIZE,
        tilted_prob: float = 0.65,
        seed: int = 42,
    ):
        self.items = items
        self.samples_per_epoch = samples_per_epoch
        self.size = size
        self.tilted_prob = tilted_prob
        self.epoch = 0
        self.base_seed = seed

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.base_seed + self.epoch * 10007 + idx * 31)
        item = self.items[int(rng.integers(0, len(self.items)))]
        if rng.random() < self.tilted_prob:
            rgb, corners = synthesize_tilted_desk_sample(item["page"], self.size, rng)
        else:
            rgb, corners = augment_real_sample(item["rgb"], item["corners"], rng)
        mask = rasterize_quad(corners, self.size)
        x = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0
        y_mask = torch.from_numpy(mask).unsqueeze(0)
        y_corners = torch.from_numpy(corners.astype(np.float32))
        return x, y_mask, y_corners


class DocDetectorEvalDataset(Dataset):
    """Tập Val/Test cố định (deterministic, 0% leakage): gồm cả 100% ảnh thật + 100% bản nghiêng bàn học."""

    def __init__(self, items: List[Dict], size: int = DOC_DETECTOR_INPUT_SIZE, seed: int = 2026):
        self.samples: List[Dict] = []
        self.size = size
        for i, item in enumerate(items):
            # 1. Ảnh chụp thật gốc từ máy quét
            self.samples.append({
                "id": item["id"] + "_real",
                "kind": "real",
                "rgb": item["rgb"],
                "corners": item["corners"].astype(np.float32),
            })
            # 2. Bản phối cảnh bàn làm việc nghiêng 15°–34° (cùng split Val/Test -> 0% leakage)
            rng = np.random.default_rng(seed + i * 997)
            tilted_rgb, tilted_corners = synthesize_tilted_desk_sample(item["page"], size, rng)
            self.samples.append({
                "id": item["id"] + "_desk",
                "kind": "tilted",
                "rgb": tilted_rgb,
                "corners": tilted_corners.astype(np.float32),
            })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        mask = rasterize_quad(s["corners"], self.size)
        x = torch.from_numpy(s["rgb"].transpose(2, 0, 1)).float() / 255.0
        y_mask = torch.from_numpy(mask).unsqueeze(0)
        y_corners = torch.from_numpy(s["corners"])
        return x, y_mask, y_corners, idx


# ─── Hàm Loss đa tác vụ (BCE + Dice + Boundary Sobel + 4-Corner SmoothL1) ─────

class DocumentDetectorLoss(nn.Module):
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)

    def _edge_mag(self, m: torch.Tensor) -> torch.Tensor:
        gx = F.conv2d(m, self.kx, padding=1)
        gy = F.conv2d(m, self.ky, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def forward(
        self,
        mask_logits: torch.Tensor,
        pred_corners: torch.Tensor,
        gt_mask: torch.Tensor,
        gt_corners: torch.Tensor,
    ) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(mask_logits, gt_mask)
        prob = torch.sigmoid(mask_logits)
        inter = (prob * gt_mask).sum(dim=(1, 2, 3))
        dice = 1.0 - ((2.0 * inter + 1.0) / (prob.sum(dim=(1, 2, 3)) + gt_mask.sum(dim=(1, 2, 3)) + 1.0)).mean()
        edge_loss = F.l1_loss(self._edge_mag(prob), self._edge_mag(gt_mask))
        corner_loss = F.smooth_l1_loss(pred_corners, gt_corners, beta=0.02)
        return 1.0 * bce + 1.0 * dice + 1.2 * edge_loss + 4.5 * corner_loss


# ─── Đánh giá chi tiết & Vẽ lưới đối chiếu 4 góc ─────────────────────────────

@torch.no_grad()
def evaluate_split(
    model: DocumentCornerSegNet,
    dataset: DocDetectorEvalDataset,
    criterion: DocumentDetectorLoss,
    device: torch.device,
    batch_size: int = 16,
    collect_artifacts: bool = False,
) -> Dict:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    total_loss = 0.0
    n_samples = 0
    mask_ious, quad_ious, pixel_f1s, corner_errs = [], [], [], []
    real_ious, tilted_ious = [], []
    det_75 = 0
    det_90 = 0

    pixel_y_true = []
    pixel_y_probs = []
    visual_records = []

    for x, y_mask, y_corners, idxs in loader:
        x = x.to(device)
        y_mask = y_mask.to(device)
        y_corners = y_corners.to(device)
        logits, pred_corners = model(x)
        loss = criterion(logits, pred_corners, y_mask, y_corners)
        bs = x.size(0)
        total_loss += float(loss.item()) * bs
        n_samples += bs

        probs = torch.sigmoid(logits).cpu().numpy()[:, 0]
        gt_masks = y_mask.cpu().numpy()[:, 0]
        p_corners_np = pred_corners.cpu().numpy()
        g_corners_np = y_corners.cpu().numpy()

        for i in range(bs):
            sample_idx = int(idxs[i])
            sample = dataset.samples[sample_idx]
            mp = probs[i]
            gm = gt_masks[i] > 0.5
            pm = mp >= 0.5

            inter = float(np.sum(pm & gm))
            union = float(np.sum(pm | gm))
            m_iou = inter / max(1.0, union)
            f1 = (2.0 * inter) / max(1.0, float(np.sum(pm)) + float(np.sum(gm)))

            q_pred, conf = extract_quad_from_prediction(mp, p_corners_np[i])
            if q_pred is None:
                q_pred = order_corners(np.clip(p_corners_np[i], 0.0, 1.0))
                conf = float(mp.mean())
            q_iou = quad_iou_norm(q_pred, g_corners_np[i])
            c_err = float(np.mean(np.linalg.norm(q_pred - g_corners_np[i], axis=1))) * 100.0

            mask_ious.append(m_iou)
            quad_ious.append(q_iou)
            pixel_f1s.append(f1)
            corner_errs.append(c_err)
            if sample["kind"] == "real":
                real_ious.append(q_iou)
            else:
                tilted_ious.append(q_iou)
            det_75 += int(q_iou >= 0.75)
            det_90 += int(q_iou >= 0.90)

            if collect_artifacts:
                # Lấy mẫu đều 16x16 điểm/ảnh cho đường cong PR/F1/P/R và ma trận nhầm lẫn chuẩn báo cáo
                sub_p = mp[::16, ::16].reshape(-1)
                sub_g = gm[::16, ::16].astype(np.int64).reshape(-1)
                pixel_y_true.append(sub_g)
                pixel_y_probs.append(np.stack([1.0 - sub_p, sub_p], axis=1))
                visual_records.append({
                    "kind": sample["kind"],
                    "id": sample["id"],
                    "rgb": sample["rgb"],
                    "gt_corners": g_corners_np[i],
                    "pred_corners": q_pred,
                    "q_iou": q_iou,
                    "conf": conf,
                })

    res = {
        "loss": round(total_loss / max(1, n_samples), 4),
        "mask_iou_pct": round(float(np.mean(mask_ious)) * 100.0, 2),
        "quad_iou_pct": round(float(np.mean(quad_ious)) * 100.0, 2),
        "pixel_f1_pct": round(float(np.mean(pixel_f1s)) * 100.0, 2),
        "corner_err_pct": round(float(np.mean(corner_errs)), 2),
        "real_iou_pct": round(float(np.mean(real_ious)) * 100.0, 2) if real_ious else 0.0,
        "tilted_iou_pct": round(float(np.mean(tilted_ious)) * 100.0, 2) if tilted_ious else 0.0,
        "det_at_75_pct": round((det_75 / max(1, n_samples)) * 100.0, 2),
        "det_at_90_pct": round((det_90 / max(1, n_samples)) * 100.0, 2),
        "num_samples": n_samples,
    }
    if collect_artifacts:
        res["y_true"] = np.concatenate(pixel_y_true, axis=0)
        res["y_probs"] = np.concatenate(pixel_y_probs, axis=0)
        res["visual_records"] = visual_records
    return res


def save_quad_comparison_grids(
    exporter: TrainingArtifactExporter,
    visual_records: List[Dict],
    target_dir: str,
) -> None:
    """Vẽ `val_batch0_labels.jpg` (khung 4 góc GT) và `val_batch0_pred.jpg` (khung 4 góc AI dự đoán) cho 16 ảnh tiêu biểu."""
    reals = [r for r in visual_records if r["kind"] == "real"]
    tilts = [r for r in visual_records if r["kind"] == "tilted"]
    chosen = []
    for i in range(8):
        if i < len(tilts):
            chosen.append(tilts[i])
        if i < len(reals):
            chosen.append(reals[i])
    chosen = chosen[:16]

    gt_imgs, pred_imgs, gt_lbls, pred_lbls = [], [], [], []
    for rec in chosen:
        rgb = rec["rgb"]
        h, w = rgb.shape[:2]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        # Bản nhãn gốc (GT xanh lá)
        im_gt = bgr.copy()
        gt_pts = np.round(rec["gt_corners"] * np.array([w - 1, h - 1])).astype(np.int32)
        cv2.polylines(im_gt, [gt_pts], True, (34, 197, 94), 3, cv2.LINE_AA)
        for px, py in gt_pts:
            cv2.circle(im_gt, (int(px), int(py)), 5, (22, 163, 74), -1)

        # Bản AI dự đoán (xanh dương đậm + chấm cam ở 4 góc)
        im_pr = bgr.copy()
        pr_pts = np.round(rec["pred_corners"] * np.array([w - 1, h - 1])).astype(np.int32)
        cv2.polylines(im_pr, [pr_pts], True, (243, 112, 0), 3, cv2.LINE_AA)
        for px, py in pr_pts:
            cv2.circle(im_pr, (int(px), int(py)), 5, (0, 140, 255), -1)

        tag = "Desk" if rec["kind"] == "tilted" else "Scan"
        gt_imgs.append(im_gt)
        pred_imgs.append(im_pr)
        gt_lbls.append(f"GT [{tag}] {rec['id'][:14]}")
        pred_lbls.append(f"Pred [{tag}] IoU={rec['q_iou']*100:.1f}%")

    # Xuất trực tiếp 2 ảnh lưới rõ nét
    exporter.save_visual_batch_comparison(gt_imgs, gt_lbls, gt_lbls, target_dir=target_dir)
    # Ghi đè val_batch0_pred.jpg bằng ảnh vẽ khung AI dự đoán
    from PIL import Image, ImageDraw
    from epoch_logger import _load_font

    n = len(pred_imgs)
    cols = 4
    rows = (n + cols - 1) // cols
    cell_w, cell_h, banner_h = 220, 170, 30
    canvas = Image.new("RGB", (cols * cell_w + 20, rows * (cell_h + banner_h) + 20), (245, 245, 245))
    d = ImageDraw.Draw(canvas)
    f = _load_font(exporter.project_root, 12, bold=True)
    for i in range(n):
        r, c = divmod(i, cols)
        x0, y0 = 10 + c * cell_w + 4, 10 + r * (cell_h + banner_h) + 4
        arr = cv2.cvtColor(pred_imgs[i], cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(arr).resize((cell_w - 8, cell_h - 4), Image.BILINEAR)
        canvas.paste(pil, (x0, y0 + banner_h))
        ok = chosen[i]["q_iou"] >= 0.85
        bg = (22, 163, 74) if ok else (217, 119, 6)
        d.rectangle([x0, y0, x0 + cell_w - 8, y0 + banner_h], fill=bg)
        d.text((x0 + 6, y0 + 7), pred_lbls[i][:28], fill=(255, 255, 255), font=f)
    canvas.save(os.path.join(target_dir, "val_batch0_pred.jpg"), quality=92)


# ─── Vòng lặp huấn luyện chính ────────────────────────────────────────────────

def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        torch.set_num_threads(min(8, os.cpu_count() or 8))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 78)
    print(f"DocForge Pure-PyTorch Document Detection Training (100% From Scratch)")
    print(f"Device: {device} | Input: {args.img_size}x{args.img_size} | Epochs: {args.epochs} | Batch: {args.batch_size}")
    print("=" * 78)

    splits = load_unique_real_splits(PROJECT_ROOT, cache_size=args.img_size)
    if not splits["train"] or not splits["val"]:
        raise RuntimeError("Không tìm thấy dữ liệu trong real..real11/01_Document_Detection/")

    train_ds = DocDetectorTrainDataset(
        splits["train"],
        samples_per_epoch=args.samples_per_epoch,
        size=args.img_size,
        tilted_prob=0.65,
        seed=args.seed,
    )
    val_ds = DocDetectorEvalDataset(splits["val"], size=args.img_size, seed=2026)
    test_ds = DocDetectorEvalDataset(splits["test"], size=args.img_size, seed=4096)

    model = DocumentCornerSegNet(in_channels=3).to(device)
    n_params = count_parameters(model)
    print(f"[Model] DocumentCornerSegNet: {n_params:,} params ({n_params / 1e6:.2f}M) — trained 100% from scratch")

    criterion = DocumentDetectorLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.03)

    out_ckpt = os.path.join(PROJECT_ROOT, "models", "document_detector_net.pth")
    os.makedirs(os.path.dirname(out_ckpt), exist_ok=True)

    exporter = TrainingArtifactExporter(
        project_root=PROJECT_ROOT,
        run_name=args.run_name,
        args_dict={
            "model": "DocumentCornerSegNet (CoordConv SE-ResUNet + 4-Corner Head)",
            "params": n_params,
            "pretrained": False,
            "external_models": "None (100% pure PyTorch from scratch)",
            "input_size": args.img_size,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "samples_per_epoch": args.samples_per_epoch,
            "lr": args.lr,
            "optimizer": "AdamW",
            "scheduler": "CosineAnnealingLR",
            "train_unique_images": len(splits["train"]),
            "val_eval_samples": len(val_ds),
            "test_eval_samples": len(test_ds),
            "seed": args.seed,
        },
        class_names=["background", "document_page"],
    )

    best_score = -1.0
    best_epoch = 0
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)

    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        train_ds.set_epoch(epoch)
        model.train()

        # Linear LR warmup cho 2 epoch đầu
        if epoch <= 2:
            warm_lr = args.lr * (0.4 + 0.6 * (epoch / 2.0))
            for pg in optimizer.param_groups:
                pg["lr"] = warm_lr

        tr_loss_sum = 0.0
        tr_count = 0
        for x, y_mask, y_corners in train_loader:
            x = x.to(device)
            y_mask = y_mask.to(device)
            y_corners = y_corners.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, pred_corners = model(x)
            loss = criterion(logits, pred_corners, y_mask, y_corners)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * x.size(0)
            tr_count += x.size(0)

        if epoch > 2:
            scheduler.step()

        cur_lr = optimizer.param_groups[0]["lr"]
        train_loss = round(tr_loss_sum / max(1, tr_count), 4)
        val_m = evaluate_split(model, val_ds, criterion, device, batch_size=32, collect_artifacts=False)
        ep_sec = round(time.time() - ep_t0, 1)

        metrics_row = {
            "lr": round(cur_lr, 6),
            "train_loss": train_loss,
            "val_loss": val_m["loss"],
            "val_mask_iou_pct": val_m["mask_iou_pct"],
            "val_quad_iou_pct": val_m["quad_iou_pct"],
            "val_pixel_f1_pct": val_m["pixel_f1_pct"],
            "val_real_iou_pct": val_m["real_iou_pct"],
            "val_tilted_iou_pct": val_m["tilted_iou_pct"],
            "val_det_at_75_pct": val_m["det_at_75_pct"],
            "val_corner_err_pct": val_m["corner_err_pct"],
            "epoch_sec": ep_sec,
        }
        exporter.log_epoch(epoch, metrics_row)

        composite = 0.6 * val_m["quad_iou_pct"] + 0.4 * val_m["mask_iou_pct"]
        marker = ""
        if composite > best_score:
            best_score = composite
            best_epoch = epoch
            torch.save({
                "model_name": "DocumentCornerSegNet",
                "input_size": args.img_size,
                "params": n_params,
                "epoch": epoch,
                "val_metrics": val_m,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            }, out_ckpt)
            marker = "  [BEST SAVED]"

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({ep_sec:5.1f}s) | "
            f"tr_loss={train_loss:.4f} val_loss={val_m['loss']:.4f} | "
            f"MaskIoU={val_m['mask_iou_pct']:5.2f}% QuadIoU={val_m['quad_iou_pct']:5.2f}% "
            f"(Real={val_m['real_iou_pct']:5.2f}%, Desk={val_m['tilted_iou_pct']:5.2f}%) | "
            f"F1={val_m['pixel_f1_pct']:5.2f}% Err={val_m['corner_err_pct']:4.2f}%{marker}",
            flush=True,
        )

    # ── Nạp trọng số tốt nhất để xuất trọn bộ 4 nhóm minh chứng báo cáo ──────
    print(f"\n[Finalize] Loading best checkpoint (epoch {best_epoch}) -> exporting full Val & Test artifacts...")
    ckpt = torch.load(out_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    val_full = evaluate_split(model, val_ds, criterion, device, batch_size=32, collect_artifacts=True)
    test_full = evaluate_split(model, test_ds, criterion, device, batch_size=32, collect_artifacts=True)

    # Benchmark CPU latency thực tế (1 ảnh)
    dummy = torch.randn(1, 3, args.img_size, args.img_size, device=device)
    with torch.no_grad():
        _ = model(dummy)
        t0 = time.perf_counter()
        for _ in range(10):
            _ = model(dummy)
        infer_ms = round(((time.perf_counter() - t0) / 10.0) * 1000.0, 1)

    exporter.record_best_weight(out_ckpt, copy_into_weights=True)
    exporter.finalize_classification(
        y_true=val_full["y_true"],
        y_probs=val_full["y_probs"],
        class_names=["background", "document_page"],
        test_true=test_full["y_true"],
        test_probs=test_full["y_probs"],
    )
    exporter.plot_results_png(
        loss_keys=["train_loss", "val_loss"],
        metric_keys=["val_mask_iou_pct", "val_quad_iou_pct", "val_pixel_f1_pct", "val_det_at_75_pct"],
        title="DocumentCornerSegNet (Pure PyTorch, From Scratch) — Training Curves",
    )
    save_quad_comparison_grids(exporter, val_full["visual_records"], exporter.run_dir)
    save_quad_comparison_grids(exporter, test_full["visual_records"], exporter.test_dir)

    test_summary = {
        k: v for k, v in test_full.items() if k not in ("y_true", "y_probs", "visual_records")
    }
    test_summary["best_epoch"] = best_epoch
    test_summary["params"] = n_params
    test_summary["cpu_latency_ms"] = infer_ms
    test_summary["total_train_minutes"] = round((time.time() - t_start) / 60.0, 2)
    with open(os.path.join(exporter.test_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(test_summary, f, indent=2, ensure_ascii=False)

    report_md = f"""# Báo cáo Huấn luyện Mô hình Phát hiện & Cắt Tờ Giấy (`DocumentCornerSegNet`)

- **Kiến trúc**: `DocumentCornerSegNet` (CoordConv SE-ResUNet + Direct 4-Corner Regression Head), **100% thuần PyTorch tự huấn luyện từ đầu (from scratch)** — KHÔNG sử dụng mô hình có sẵn.
- **Số tham số**: `{n_params:,}` ({n_params / 1e6:.2f}M params) | **Tốc độ suy luận CPU**: `{infer_ms} ms/ảnh`
- **Dữ liệu huấn luyện**: Toàn bộ 11 bộ dataset thực tế `real` .. `real11` (`0%` rò rỉ dữ liệu giữa Train / Val / Test):
  - Train unique: `{len(splits['train'])}` ảnh gốc (tăng cường phối cảnh bàn làm việc 15°–34°, đổ bóng, vân gỗ, nền tối/sáng -> `{args.samples_per_epoch * args.epochs:,}` lượt mẫu huấn luyện)
  - Validation: `{len(val_ds)}` mẫu (`{len(splits['val'])}` ảnh máy quét thật + `{len(splits['val'])}` ảnh nghiêng nền bàn)
  - Test độc lập: `{len(test_ds)}` mẫu (`{len(splits['test'])}` ảnh máy quét thật + `{len(splits['test'])}` ảnh nghiêng nền bàn)
- **Epoch tốt nhất**: Epoch `{best_epoch}/{args.epochs}` | Thời gian huấn luyện: `{test_summary['total_train_minutes']} phút`

## Kết quả Đánh giá Chính thức

| Chỉ số đánh giá | Tập Validation | Tập Test (Độc lập) |
|---|---:|---:|
| **Mask IoU (%)** | **{val_full['mask_iou_pct']:.2f}%** | **{test_full['mask_iou_pct']:.2f}%** |
| **4-Corner Quad IoU tổng thể (%)** | **{val_full['quad_iou_pct']:.2f}%** | **{test_full['quad_iou_pct']:.2f}%** |
| — Quad IoU trên ảnh máy quét thật (%) | {val_full['real_iou_pct']:.2f}% | {test_full['real_iou_pct']:.2f}% |
| — Quad IoU trên ảnh nghiêng nền bàn (%) | {val_full['tilted_iou_pct']:.2f}% | {test_full['tilted_iou_pct']:.2f}% |
| **Pixel F1-Score (%)** | **{val_full['pixel_f1_pct']:.2f}%** | **{test_full['pixel_f1_pct']:.2f}%** |
| **Tỷ lệ phát hiện đạt IoU ≥ 75% (%)** | **{val_full['det_at_75_pct']:.2f}%** | **{test_full['det_at_75_pct']:.2f}%** |
| **Tỷ lệ phát hiện đạt IoU ≥ 90% (%)** | **{val_full['det_at_90_pct']:.2f}%** | **{test_full['det_at_90_pct']:.2f}%** |
| **Sai số trung bình 4 góc (% kích thước ảnh)** | {val_full['corner_err_pct']:.2f}% | {test_full['corner_err_pct']:.2f}% |

## Danh mục Minh chứng Báo cáo (4 Nhóm)
1. **Số liệu từng epoch & cấu hình**: `args.yaml`, `results.csv`, `train_log.txt`
2. **Biểu đồ Loss & Phần trăm (%)**: `results.png`, `PR_curve.png`, `F1_curve.png`, `P_curve.png`, `R_curve.png`
3. **Ma trận nhầm lẫn**: `confusion_matrix.png`, `confusion_matrix_normalized.png`
4. **Ảnh đối chiếu & Kiểm thử Test**: `val_batch0_labels.jpg`, `val_batch0_pred.jpg`, `test_evaluation/`, `weights/best.pth`
"""
    with open(os.path.join(exporter.run_dir, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write(report_md)

    print("=" * 78)
    print(
        f"HOÀN TẤT DocumentCornerSegNet! Best Epoch={best_epoch} | "
        f"TEST MaskIoU={test_full['mask_iou_pct']:.2f}% | TEST QuadIoU={test_full['quad_iou_pct']:.2f}% "
        f"(Real={test_full['real_iou_pct']:.2f}%, Desk={test_full['tilted_iou_pct']:.2f}%) | "
        f"F1={test_full['pixel_f1_pct']:.2f}% | Det@75={test_full['det_at_75_pct']:.2f}% | "
        f"CPU={infer_ms}ms | Artifacts -> {exporter.run_dir}"
    )
    print("=" * 78)


def main():
    parser = argparse.ArgumentParser(description="Train Pure-PyTorch DocumentCornerSegNet from scratch")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--samples-per-epoch", type=int, default=512)
    parser.add_argument("--img-size", type=int, default=DOC_DETECTOR_INPUT_SIZE)
    parser.add_argument("--lr", type=float, default=1.8e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default="01_Document_Detection_SelfTrained")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
