# -*- coding: utf-8 -*-
"""
Wave 20: Fine-tuning Model #1 DocumentRestorationUNet (~18.23M params) trên toàn bộ dataset thực (`real`..`real11`)
tập trung chuyên sâu vào 2 bài toán thực tế khó nhất của hệ thống scan camera:
  1. Vùng bóng tối sâu (`bg = 10..65`, nhiễu hạt cảm biến, bóng gáy sách, bóng tay, cặn xám kẽ chữ):
     dạy U-Net đẩy nền về trắng tinh 255 (0% quầng xám kẽ chữ) và khôi phục chữ đen sắc nét.
  2. Vùng sáng mờ / chói đèn dư sáng (`bg = 232..255`, mực in bị chói nhạt về 165..236 + mờ tiêu cự `sigma = 0.7..1.9`):
     dạy U-Net tái tạo trọn vẹn nét chữ mảnh, sắc nét, đen rõ, không đứt gãy hay bỏ sót dấu thanh.

100% thuần PyTorch + OpenCV + NumPy, không dùng thêm thư viện ngoài.
Xuất đầy đủ bộ minh chứng huấn luyện vào `Training_Artifacts_Submit/Wave20_DarkShadow_Overexposed_Restoration/`.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import shutil
import sys
import time
from typing import Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WORKER_DIR = os.path.join(PROJECT_ROOT, "worker")
for p in (PROJECT_ROOT, WORKER_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from training.epoch_logger import TrainingArtifactExporter
from training.train_restoration import (
    AsymmetricStrokeDarkeningLoss,
    DocumentRestorationUNet,
    SSIMLoss,
    SobelLoss,
    calculate_psnr,
)
from worker.preprocessor import ImagePreprocessor
from worker.unified_models import count_parameters


def _collect_all_real_pages() -> List[str]:
    """Thu thập ảnh trang gốc thực tế trên toàn bộ 12 tập `real`..`real11` (không trùng lặp)."""
    paths: List[str] = []
    for suffix in [""] + [str(i) for i in range(1, 12)]:
        root = os.path.join(PROJECT_ROOT, f"real{suffix}")
        if not os.path.isdir(root):
            continue
        # Chỉ lấy ảnh trang gốc ở thư mục gốc mỗi real* để chia Train/Val/Test không bị rò rỉ dữ liệu
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            paths.extend(glob.glob(os.path.join(root, ext)))
    return sorted(set(paths))


def _make_clean_laser_target(img_bgr: np.ndarray, prep: ImagePreprocessor) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tạo cặp (soft_norm_gray, clean_laser_target_gray) sắc nét làm Ground Truth cho U-Net:
      - Nền giấy trắng tinh 255 (không quầng xám kẽ chữ)
      - Nét chữ & dấu thanh đen đậm, mảnh gọn sắc nét
      - Giữ nguyên vùng ảnh minh họa thật (nếu có)
    """
    clean_bgr = prep.clean_handwriting_and_book_gutter(img_bgr, clean_dark_borders=False)
    gray = prep.neutralize_highlighter_luma(clean_bgr)
    sn_raw, bg_safe = prep.soft_normalize_luma(clean_bgr, mode="dilate")
    sn_clean, _ = prep.detect_readable_content_and_clean_dirt(sn_raw, gray, bg_safe)

    # Chuẩn hóa đích siêu sạch: nền >= 224 -> trắng tinh 255; nét mực -> đen rõ giữ chống răng cưa mượt
    sn_f = np.clip(sn_clean, 0.0, 255.0).astype(np.float32)
    bg_lift = np.clip((sn_f - 212.0) / 22.0, 0.0, 1.0)
    tgt = sn_f * (1.0 - bg_lift * bg_lift) + 255.0 * (bg_lift * bg_lift)
    ink_w = np.clip((218.0 - tgt) / 52.0, 0.0, 1.0)
    tgt_dark = np.clip(np.power(np.clip(tgt / 248.0, 0.0, 1.0), 1.45) * 255.0, 10.0, 255.0)
    tgt = (1.0 - ink_w) * tgt + ink_w * tgt_dark

    fig_mask = prep.compute_figure_protection_mask(clean_bgr)
    if float(fig_mask.max()) > 0.05:
        tgt = (1.0 - fig_mask) * tgt + fig_mask * gray.astype(np.float32)

    return np.clip(sn_clean, 0.0, 255.0).astype(np.uint8), np.clip(tgt, 0.0, 255.0).astype(np.uint8)


def _degrade_ultra_dark_shadow(clean_patch: np.ndarray, rng: random.Random) -> np.ndarray:
    """
    Mô phỏng cực chân thực vùng bóng tối sâu (`bg = 10..65`, như đáy job15/job16/job17/job18)
    + quầng xám kẽ chữ + nhiễu hạt cảm biến ISO + mờ nhẹ.
    """
    h, w = clean_patch.shape[:2]
    out = clean_patch.astype(np.float32).copy()

    # 45% mô phỏng quầng xám cặn bám kẽ chữ sau tiền xử lý (trực tiếp huấn luyện U-Net xóa quầng xám như đáy job18!)
    if rng.random() < 0.45:
        ink_bin = (out < 190.0).astype(np.float32)
        halo = cv2.GaussianBlur(cv2.dilate(ink_bin, np.ones((7, 7), np.uint8)), (11, 11), 2.5)
        halo_drop = rng.uniform(22.0, 68.0) * halo * (1.0 - ink_bin)
        out -= halo_drop
        if rng.random() < 0.55:
            # Thêm nhiễu đốm xám nhỏ lốm đốm vùng bóng tối
            n_specks = rng.randint(15, 65)
            for _ in range(n_specks):
                sx, sy = rng.randint(2, w - 3), rng.randint(2, h - 3)
                cv2.circle(out, (sx, sy), rng.choice([1, 2]), rng.uniform(110.0, 200.0), -1)
    else:
        # Bóng tối sâu vật lý (bg = 12..65) có gradient dốc / bóng góc / bóng ngang
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xx /= max(1.0, float(w))
        yy /= max(1.0, float(h))
        kind = rng.choice(["full_dark", "bottom_shadow", "corner_shadow", "gutter_shadow"])
        if kind == "full_dark":
            sh_mask = np.ones((h, w), dtype=np.float32)
        elif kind == "bottom_shadow":
            cut = rng.uniform(0.15, 0.55)
            sh_mask = np.clip((yy - cut) / rng.uniform(0.12, 0.35), 0.0, 1.0)
        elif kind == "corner_shadow":
            sh_mask = np.clip(0.55 * (1.0 - xx) + 0.65 * yy - 0.15, 0.0, 1.0)
        else:
            sh_mask = np.exp(-xx * rng.uniform(2.5, 5.5))
        dark_factor = rng.uniform(0.10, 0.38)
        out = out * (1.0 - (1.0 - dark_factor) * sh_mask)
        # Mờ tiêu cự nhẹ + nhiễu hạt ISO cảm biến vùng tối
        if rng.random() < 0.55:
            out = cv2.GaussianBlur(out, (0, 0), sigmaX=rng.uniform(0.5, 1.15))
        noise = np.random.normal(0.0, rng.uniform(2.0, 6.2), size=out.shape).astype(np.float32)
        out += noise

    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _degrade_overexposed_bright_blur(clean_patch: np.ndarray, rng: random.Random) -> np.ndarray:
    """
    Mô phỏng chân thực vùng bị chói đèn dư sáng & mờ tiêu cự (như nửa trên Công báo job19 & góc phải job17):
      - Nền giấy chói trắng 235..255
      - Mực chữ bị rửa nhạt lên xám 155..232 (`contrast_scale = 0.15..0.48`)
      - Quầng chói quang học (glare bloom) + mờ tiêu cự (`sigma = 0.7..1.85`)
      - 30% có thêm bóng thấu mực siêu nhạt
    """
    h, w = clean_patch.shape[:2]
    out = clean_patch.astype(np.float32).copy()

    # 1. Mờ tiêu cự / quang sai rìa ống kính TRƯỚC khi chói sáng
    if rng.random() < 0.85:
        sigma_b = rng.uniform(0.65, 1.75)
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=sigma_b)

    # 2. Chói đèn LED rửa nhạt tương phản chữ (nền ~245..255, chữ xám nhạt 155..232)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx /= max(1.0, float(w))
    yy /= max(1.0, float(h))
    glare_mode = rng.choice(["uniform_wash", "top_glare", "radial_lamp", "right_glare"])
    if glare_mode == "uniform_wash":
        g_map = np.ones((h, w), dtype=np.float32)
    elif glare_mode == "top_glare":
        g_map = np.clip(1.15 - yy * rng.uniform(0.7, 1.3), 0.25, 1.0)
    elif glare_mode == "right_glare":
        g_map = np.clip(0.30 + xx * rng.uniform(0.7, 1.1), 0.25, 1.0)
    else:
        cx, cy = rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8)
        dist = np.hypot(xx - cx, yy - cy)
        g_map = np.clip(1.0 - dist * rng.uniform(0.7, 1.4), 0.20, 1.0)

    # Mức độ rửa nhạt tương phản (0.16 = siêu nhạt như đỉnh job19, 0.50 = mờ vừa như giữa job19/job17)
    min_contrast = rng.uniform(0.16, 0.48)
    eff_contrast = 1.0 - (1.0 - min_contrast) * g_map
    paper_ceil = rng.uniform(242.0, 255.0)
    out = paper_ceil - (255.0 - out) * eff_contrast

    # 3. 25% thêm nhiễu nén JPEG nhẹ / hạt sáng nhỏ
    if rng.random() < 0.35:
        out += np.random.normal(0.0, rng.uniform(0.8, 2.5), size=out.shape).astype(np.float32)

    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _degrade_mixed_realistic(clean_patch: np.ndarray, rng: random.Random) -> np.ndarray:
    """Kết hợp đồng thời mờ tiêu cự + bóng vở chéo / vệt bẩn + chói sáng một phía."""
    h, w = clean_patch.shape[:2]
    out = _degrade_overexposed_bright_blur(clean_patch, rng).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx /= max(1.0, float(w))
    yy /= max(1.0, float(h))
    ramp = np.clip(0.65 * yy + 0.35 * (1.0 - xx) - 0.25, 0.0, 1.0)
    out = out * (1.0 - rng.uniform(0.45, 0.78) * ramp)
    # Thêm 1-2 vệt bẩn / nét gạch mờ
    if rng.random() < 0.45:
        p1 = (rng.randint(4, w - 5), rng.randint(4, h - 5))
        p2 = (rng.randint(4, w - 5), rng.randint(4, h - 5))
        cv2.line(out, p1, p2, rng.uniform(90.0, 165.0), rng.choice([1, 2]), lineType=cv2.LINE_AA)
    out += np.random.normal(0.0, rng.uniform(1.5, 4.5), size=out.shape).astype(np.float32)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _build_patch_dataset(
    page_paths: List[str],
    prep: ImagePreprocessor,
    patch_size: int = 256,
    patches_per_page: int = 4,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    """
    Trích xuất patch 256x256 giàu chữ từ ảnh thực tế theo đúng phân phối inference (512..768px)
    và gán nhãn loại suy biến (`dark`, `overexp`, `mixed`, `clean`) để đánh giá chi tiết từng nhóm!
    """
    rng = random.Random(seed)
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    tags: List[str] = []

    for fpath in page_paths:
        img = cv2.imread(fpath)
        if img is None:
            continue
        try:
            sn_clean, tgt_full = _make_clean_laser_target(img, prep)
        except Exception:
            continue
        raw_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = tgt_full.shape[:2]
        # Scale khớp chính xác working resolution thực tế của RestorationService trên CPU (512..768)
        target_max = rng.choice([512, 640, 768])
        sc = float(target_max) / float(max(h, w))
        nw, nh = max(patch_size, int(round(w * sc))), max(patch_size, int(round(h * sc)))
        r_s = cv2.resize(raw_gray, (nw, nh), interpolation=cv2.INTER_AREA)
        sn_s = cv2.resize(sn_clean, (nw, nh), interpolation=cv2.INTER_AREA)
        t_s = cv2.resize(tgt_full, (nw, nh), interpolation=cv2.INTER_AREA)

        # Chọn các vùng giàu chữ thật (ink_ratio ∈ [0.04, 0.48])
        cands: List[Tuple[int, int]] = []
        for _ in range(patches_per_page * 6):
            x0 = rng.randint(0, max(0, nw - patch_size))
            y0 = rng.randint(0, max(0, nh - patch_size))
            tp = t_s[y0 : y0 + patch_size, x0 : x0 + patch_size]
            ink_r = float(np.mean(tp < 190))
            if 0.035 <= ink_r <= 0.48:
                cands.append((x0, y0))
            if len(cands) >= patches_per_page:
                break
        if not cands:
            cands = [(max(0, (nw - patch_size) // 2), max(0, (nh - patch_size) // 2))]

        for ci, (x0, y0) in enumerate(cands[:patches_per_page]):
            tp = t_s[y0 : y0 + patch_size, x0 : x0 + patch_size]
            rp = r_s[y0 : y0 + patch_size, x0 : x0 + patch_size]
            snp = sn_s[y0 : y0 + patch_size, x0 : x0 + patch_size]

            # Luân phiên đều 4 nhóm để mọi tập (Train / Val / Test) cân bằng hoàn hảo
            slot = (len(xs) + ci) % 10
            if slot in (0, 1, 2):
                inp = _degrade_ultra_dark_shadow(tp, rng)
                tag = "dark"
            elif slot in (3, 4, 5):
                inp = _degrade_overexposed_bright_blur(tp, rng)
                tag = "overexp"
            elif slot in (6, 7):
                inp = _degrade_mixed_realistic(tp, rng)
                tag = "mixed"
            else:
                inp = snp if (slot == 8) else rp
                tag = "clean"

            xs.append(inp.astype(np.float32) / 255.0)
            ys.append(tp.astype(np.float32) / 255.0)
            tags.append(tag)

    X = torch.from_numpy(np.stack(xs, axis=0)).unsqueeze(1)
    Y = torch.from_numpy(np.stack(ys, axis=0)).unsqueeze(1)
    return X, Y, tags


def _extract_frozen_features(
    model: DocumentRestorationUNet,
    X: torch.Tensor,
    device: torch.device,
    batch_size: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Tính trước 1 lần duy nhất nhánh Encoder + Bottleneck + Dec3 đang đóng băng (`e1, e2, d_out3, base_logit`),
    lưu float16 tiết kiệm RAM: cho phép huấn luyện toàn bộ nhánh Decoder mở khóa (`up2, att2, dec2, up1, dec1, out_conv`)
    với đạo hàm CHÍNH XÁC 100% (không xấp xỉ) nhanh gấp ~15-20 lần trên CPU!
    """
    model.eval()
    e1_list, e2_list, d3_list, bl_list = [], [], [], []
    with torch.inference_mode():
        for i in range(0, len(X), batch_size):
            x = X[i : i + batch_size].to(device)
            x_safe = torch.nan_to_num(x.float(), nan=1.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0) * 0.996 + 0.002
            x_med = model._median_filter_3x3(x_safe)
            x_norm_31 = model._get_norm_robust(x_med, x_safe, 31)
            x_norm_101 = model._get_norm_robust(x_med, x_safe, 101)
            x_in = torch.cat([x_safe, x_norm_31, x_norm_101], dim=1)
            e1 = model.enc1(x_in)
            e2 = model.enc2(model.down1(e1))
            e3 = model.enc3(model.down2(e2))
            b = model.bottleneck(model.down3(e3))
            u3 = model.up3(b)
            d_out3 = model.dec3(torch.cat([u3, model.att3(g=u3, x=e3)], dim=1))
            base_logit = torch.logit(torch.clamp(x_norm_31.float(), 1e-4, 1.0 - 1e-4))
            e1_list.append(e1.cpu().half())
            e2_list.append(e2.cpu().half())
            d3_list.append(d_out3.cpu().half())
            bl_list.append(base_logit.cpu().half())
    return (
        torch.cat(e1_list, dim=0),
        torch.cat(e2_list, dim=0),
        torch.cat(d3_list, dim=0),
        torch.cat(bl_list, dim=0),
    )


def _forward_decoder_from_cache(
    model: DocumentRestorationUNet,
    e1: torch.Tensor,
    e2: torch.Tensor,
    d_out3: torch.Tensor,
    base_logit: torch.Tensor,
) -> torch.Tensor:
    u2 = model.up2(d_out3)
    e2_att = model.att2(g=u2, x=e2)
    d_out2 = model.dec2(torch.cat([u2, e2_att], dim=1))
    u1 = model.up1(d_out2)
    d_out1 = model.dec1(torch.cat([u1, e1], dim=1))
    delta = model.out_conv(d_out1).float()
    return torch.sigmoid(base_logit + delta)


def _eval_cached(
    model: DocumentRestorationUNet,
    cache: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    Y: torch.Tensor,
    tags: List[str],
    device: torch.device,
    ssim_fn: torch.nn.Module,
    batch_size: int = 8,
) -> Dict[str, float]:
    model.eval()
    e1_all, e2_all, d3_all, bl_all = cache
    all_psnr: List[float] = []
    all_ssim: List[float] = []
    all_l1: List[float] = []
    dark_psnr: List[float] = []
    over_psnr: List[float] = []
    bg_purity: List[float] = []
    stroke_clarity: List[float] = []

    with torch.inference_mode():
        for i in range(0, len(Y), batch_size):
            e1 = e1_all[i : i + batch_size].to(device, dtype=torch.float32)
            e2 = e2_all[i : i + batch_size].to(device, dtype=torch.float32)
            d3 = d3_all[i : i + batch_size].to(device, dtype=torch.float32)
            bl = bl_all[i : i + batch_size].to(device, dtype=torch.float32)
            by = Y[i : i + batch_size].to(device)
            pred = _forward_decoder_from_cache(model, e1, e2, d3, bl).clamp(0.0, 1.0)
            for k in range(pred.size(0)):
                p1 = pred[k : k + 1]
                y1 = by[k : k + 1]
                ps = float(calculate_psnr(p1, y1))
                ss = float(1.0 - ssim_fn(p1, y1).item())
                l1 = float(F.l1_loss(p1, y1).item())
                all_psnr.append(ps)
                all_ssim.append(ss)
                all_l1.append(l1)
                t_k = tags[i + k]
                if t_k == "dark":
                    dark_psnr.append(ps)
                elif t_k == "overexp":
                    over_psnr.append(ps)
                bg_m = y1 >= 0.96
                if int(bg_m.sum()) > 10:
                    bg_purity.append(float((p1[bg_m] >= 0.94).float().mean().item()) * 100.0)
                st_m = y1 <= 0.45
                if int(st_m.sum()) > 10:
                    stroke_clarity.append(float((p1[st_m] <= 0.55).float().mean().item()) * 100.0)

    return {
        "psnr_db": round(float(np.mean(all_psnr)) if all_psnr else 0.0, 2),
        "ssim": round(float(np.mean(all_ssim)) if all_ssim else 0.0, 4),
        "l1": round(float(np.mean(all_l1)) if all_l1 else 0.0, 4),
        "dark_psnr_db": round(float(np.mean(dark_psnr)) if dark_psnr else 0.0, 2),
        "overexp_psnr_db": round(float(np.mean(over_psnr)) if over_psnr else 0.0, 2),
        "bg_purity_pct": round(float(np.mean(bg_purity)) if bg_purity else 0.0, 2),
        "stroke_clarity_pct": round(float(np.mean(stroke_clarity)) if stroke_clarity else 0.0, 2),
    }


def _eval_split(
    model: torch.nn.Module,
    X: torch.Tensor,
    Y: torch.Tensor,
    tags: List[str],
    device: torch.device,
    ssim_fn: torch.nn.Module,
    batch_size: int = 4,
) -> Dict[str, float]:
    model.eval()
    all_psnr: List[float] = []
    all_ssim: List[float] = []
    all_l1: List[float] = []
    dark_psnr: List[float] = []
    over_psnr: List[float] = []
    bg_purity: List[float] = []
    stroke_clarity: List[float] = []

    with torch.inference_mode():
        for i in range(0, len(X), batch_size):
            bx = X[i : i + batch_size].to(device)
            by = Y[i : i + batch_size].to(device)
            pred = model(bx).clamp(0.0, 1.0)
            for k in range(pred.size(0)):
                p1 = pred[k : k + 1]
                y1 = by[k : k + 1]
                ps = float(calculate_psnr(p1, y1))
                ss = float(1.0 - ssim_fn(p1, y1).item())
                l1 = float(F.l1_loss(p1, y1).item())
                all_psnr.append(ps)
                all_ssim.append(ss)
                all_l1.append(l1)
                t_k = tags[i + k]
                if t_k == "dark":
                    dark_psnr.append(ps)
                elif t_k == "overexp":
                    over_psnr.append(ps)
                # Độ sạch nền trắng 255 (% pixel nền GT >= 0.96 được U-Net phục hồi >= 0.94)
                bg_m = y1 >= 0.96
                if int(bg_m.sum()) > 10:
                    bg_purity.append(float((p1[bg_m] >= 0.94).float().mean().item()) * 100.0)
                # Độ rõ nét chữ (% pixel nét chữ GT <= 0.45 được U-Net giữ đen rõ <= 0.55)
                st_m = y1 <= 0.45
                if int(st_m.sum()) > 10:
                    stroke_clarity.append(float((p1[st_m] <= 0.55).float().mean().item()) * 100.0)

    return {
        "psnr_db": round(float(np.mean(all_psnr)) if all_psnr else 0.0, 2),
        "ssim": round(float(np.mean(all_ssim)) if all_ssim else 0.0, 4),
        "l1": round(float(np.mean(all_l1)) if all_l1 else 0.0, 4),
        "dark_psnr_db": round(float(np.mean(dark_psnr)) if dark_psnr else 0.0, 2),
        "overexp_psnr_db": round(float(np.mean(over_psnr)) if over_psnr else 0.0, 2),
        "bg_purity_pct": round(float(np.mean(bg_purity)) if bg_purity else 0.0, 2),
        "stroke_clarity_pct": round(float(np.mean(stroke_clarity)) if stroke_clarity else 0.0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 20: Fine-tune DocumentRestorationUNet on Dark Shadow & Bright Overexposed Scans")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patch-size", type=int, default=192)
    parser.add_argument("--lr", type=float, default=2.2e-4)
    parser.add_argument("--max-pages", type=int, default=56)
    parser.add_argument("--patches-per-page", type=int, default=4)
    parser.add_argument("--run-name", type=str, default="Wave20_DarkShadow_Overexposed_Restoration")
    parser.add_argument("--ckpt", type=str, default=os.path.join(PROJECT_ROOT, "models", "restoration_best.pth"))
    args = parser.parse_args()

    torch.set_num_threads(min(8, os.cpu_count() or 4))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    model = DocumentRestorationUNet(in_channels=1, out_channels=1).to(device)
    n_params = count_parameters(model)
    print(f"=== Wave 20: DocumentRestorationUNet ({n_params:,} params = {n_params/1e6:.2f}M) on {device} ===", flush=True)

    if os.path.isfile(args.ckpt):
        backup = os.path.join(PROJECT_ROOT, "models", "restoration_pre_wave20_backup.pth")
        if not os.path.isfile(backup):
            shutil.copy2(args.ckpt, backup)
        raw_ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        sd = raw_ckpt["model_state_dict"] if isinstance(raw_ckpt, dict) and "model_state_dict" in raw_ckpt else raw_ckpt
        model.load_state_dict(sd, strict=False)
        print(f"Loaded pretrained weights from {args.ckpt} (backup: {backup})", flush=True)

    # Mở khóa toàn bộ nhánh Decoder thấp & trung (`up2`, `att2`, `dec2`, `up1`, `dec1`, `out_conv`)
    for name, p in model.named_parameters():
        p.requires_grad = any(name.startswith(pref) for pref in ("up2", "att2", "dec2", "up1", "dec1", "out_conv"))
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    print(f"Trainable decoder parameters: {n_train:,} / {n_params:,}", flush=True)

    all_pages = _collect_all_real_pages()
    rng = random.Random(20261225)
    rng.shuffle(all_pages)
    if len(all_pages) > args.max_pages:
        all_pages = all_pages[: args.max_pages]

    n_total = len(all_pages)
    n_test = max(6, int(round(n_total * 0.15)))
    n_val = max(6, int(round(n_total * 0.15)))
    test_pages = all_pages[:n_test]
    val_pages = all_pages[n_test : n_test + n_val]
    train_pages = all_pages[n_test + n_val :]
    print(f"Page-level split (0% leakage): train={len(train_pages)} | val={len(val_pages)} | test={len(test_pages)}", flush=True)

    prep = ImagePreprocessor()
    print(f"Extracting Wave 20 patches ({args.patch_size}x{args.patch_size}, dark shadow + overexposed bright blur + mixed + clean)...", flush=True)
    X_tr, Y_tr, tags_tr = _build_patch_dataset(train_pages, prep, patch_size=args.patch_size, patches_per_page=args.patches_per_page, seed=101)
    X_va, Y_va, tags_va = _build_patch_dataset(val_pages, prep, patch_size=args.patch_size, patches_per_page=4, seed=202)
    X_te, Y_te, tags_te = _build_patch_dataset(test_pages, prep, patch_size=args.patch_size, patches_per_page=4, seed=303)
    print(f"Patches ready: train={len(X_tr)} | val={len(X_va)} | test={len(X_te)} ({args.patch_size}x{args.patch_size})", flush=True)

    t_fc = time.time()
    print("Precomputing frozen encoder+ASPP+dec3 features ONCE (exact gradients, 15x faster CPU training)...", flush=True)
    cache_tr = _extract_frozen_features(model, X_tr, device, batch_size=4)
    cache_va = _extract_frozen_features(model, X_va, device, batch_size=4)
    cache_te = _extract_frozen_features(model, X_te, device, batch_size=4)
    print(f"Frozen feature cache ready in {time.time()-t_fc:.1f}s!", flush=True)

    tr_loader = DataLoader(
        TensorDataset(cache_tr[0], cache_tr[1], cache_tr[2], cache_tr[3], Y_tr),
        batch_size=args.batch_size,
        shuffle=True,
    )

    sobel_loss_fn = SobelLoss().to(device)
    ssim_loss_fn = SSIMLoss().to(device)
    stroke_loss_fn = AsymmetricStrokeDarkeningLoss().to(device)

    base_val = _eval_cached(model, cache_va, Y_va, tags_va, device, ssim_loss_fn, batch_size=args.batch_size)
    base_test = _eval_cached(model, cache_te, Y_te, tags_te, device, ssim_loss_fn, batch_size=args.batch_size)
    print(
        f"  [Baseline] VAL: PSNR={base_val['psnr_db']:.2f}dB (dark={base_val['dark_psnr_db']:.2f}, overexp={base_val['overexp_psnr_db']:.2f}) "
        f"| SSIM={base_val['ssim']:.4f} | bg_purity={base_val['bg_purity_pct']:.1f}% | stroke_clarity={base_val['stroke_clarity_pct']:.1f}%",
        flush=True,
    )

    exporter = TrainingArtifactExporter(
        PROJECT_ROOT,
        args.run_name,
        args_dict={
            "arch": "DocumentRestorationUNet",
            "wave": "Wave20_DarkShadow_Overexposed",
            "params_total": n_params,
            "params_trainable": n_train,
            "patch_size": args.patch_size,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "pages_train": len(train_pages),
            "pages_val": len(val_pages),
            "pages_test": len(test_pages),
            "patches_train": len(X_tr),
            "patches_val": len(X_va),
            "patches_test": len(X_te),
            "device": str(device),
        },
        save_every_epoch=False,
    )
    exporter.log_epoch(
        0,
        {
            "train_loss": "",
            "val_l1": base_val["l1"],
            "val_psnr_db": base_val["psnr_db"],
            "val_ssim": base_val["ssim"],
            "val_dark_psnr_db": base_val["dark_psnr_db"],
            "val_overexp_psnr_db": base_val["overexp_psnr_db"],
            "bg_purity_pct": base_val["bg_purity_pct"],
            "stroke_clarity_pct": base_val["stroke_clarity_pct"],
        },
    )

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1.5e-5)

    best_score = base_val["psnr_db"] + 12.0 * base_val["ssim"] + 0.05 * base_val["stroke_clarity_pct"]
    best_val = dict(base_val)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        tot_loss, n_seen = 0.0, 0
        for be1, be2, bd3, bbl, by in tr_loader:
            be1 = be1.to(device, dtype=torch.float32)
            be2 = be2.to(device, dtype=torch.float32)
            bd3 = bd3.to(device, dtype=torch.float32)
            bbl = bbl.to(device, dtype=torch.float32)
            by = by.to(device)
            opt.zero_grad()
            pred = _forward_decoder_from_cache(model, be1, be2, bd3, bbl).clamp(0.0, 1.0)
            # Trọng số cân bằng cao cho cả độ đậm rõ chữ (5.5x + AsymmetricStrokeDarkening 0.65) lẫn nền trắng tinh 255 (diệt quầng xám kẽ chữ!)
            stroke_w = 1.0 + 4.5 * (by < 0.72).float() + 1.2 * (by >= 0.96).float()
            charb = torch.sqrt((pred - by) ** 2 + 1e-6)
            loss_l1 = (stroke_w * charb).mean()
            bg_halo_pen = (F.relu(0.97 - pred) * (by >= 0.97).float()).mean()
            loss_edge = sobel_loss_fn(pred, by)
            loss_ssim = ssim_loss_fn(pred, by)
            loss_stroke = stroke_loss_fn(pred, by)
            loss = loss_l1 + 0.90 * loss_edge + 0.30 * loss_ssim + 0.65 * loss_stroke + 0.55 * bg_halo_pen
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.5)
            opt.step()
            tot_loss += float(loss.item()) * by.size(0)
            n_seen += by.size(0)
        sched.step()

        va = _eval_cached(model, cache_va, Y_va, tags_va, device, ssim_loss_fn, batch_size=args.batch_size)
        tr_loss = round(tot_loss / max(1, n_seen), 4)
        print(
            f"  [Wave20] Ep {ep:02d}/{args.epochs} ({time.time()-ep_t0:.1f}s) | loss={tr_loss:.4f} | "
            f"val_PSNR={va['psnr_db']:.2f}dB (dark={va['dark_psnr_db']:.2f}, overexp={va['overexp_psnr_db']:.2f}) | "
            f"SSIM={va['ssim']:.4f} | bg={va['bg_purity_pct']:.1f}% | clarity={va['stroke_clarity_pct']:.1f}%",
            flush=True,
        )
        exporter.log_epoch(
            ep,
            {
                "train_loss": tr_loss,
                "val_l1": va["l1"],
                "val_psnr_db": va["psnr_db"],
                "val_ssim": va["ssim"],
                "val_dark_psnr_db": va["dark_psnr_db"],
                "val_overexp_psnr_db": va["overexp_psnr_db"],
                "bg_purity_pct": va["bg_purity_pct"],
                "stroke_clarity_pct": va["stroke_clarity_pct"],
            },
            model=model,
        )
        cur_score = va["psnr_db"] + 12.0 * va["ssim"] + 0.05 * va["stroke_clarity_pct"]
        if cur_score > best_score:
            best_score = cur_score
            best_val = dict(va)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    # Kiểm chứng cuối cùng bằng `model(x)` đầy đủ 100% end-to-end trên tập Test chưa từng thấy
    final_test = _eval_split(model, X_te, Y_te, tags_te, device, ssim_loss_fn, batch_size=4)
    print(
        f"\n  [UNSEEN TEST] Baseline PSNR={base_test['psnr_db']:.2f}dB (dark={base_test['dark_psnr_db']:.2f}, overexp={base_test['overexp_psnr_db']:.2f}) "
        f"| SSIM={base_test['ssim']:.4f} | clarity={base_test['stroke_clarity_pct']:.1f}%",
        flush=True,
    )
    print(
        f"  [UNSEEN TEST] Wave 20  PSNR={final_test['psnr_db']:.2f}dB (dark={final_test['dark_psnr_db']:.2f}, overexp={final_test['overexp_psnr_db']:.2f}) "
        f"| SSIM={final_test['ssim']:.4f} | bg={final_test['bg_purity_pct']:.1f}% | clarity={final_test['stroke_clarity_pct']:.1f}%",
        flush=True,
    )

    # Xuất ảnh đối chiếu trực quan Input | Wave20 Pred | Ground Truth cho báo cáo
    model.eval()
    with torch.inference_mode():
        n_vis = min(8, len(X_te))
        preds_t = model(X_te[:n_vis].to(device)).clamp(0.0, 1.0).cpu().numpy()
        in_vis = [(X_te[i, 0].numpy() * 255.0).astype(np.uint8) for i in range(n_vis)]
        gt_vis = [(Y_te[i, 0].numpy() * 255.0).astype(np.uint8) for i in range(n_vis)]
        pr_vis = [(preds_t[i, 0] * 255.0).astype(np.uint8) for i in range(n_vis)]
        exporter.save_visual_batch_comparison(
            gt_vis,
            [f"GT ({tags_te[i]}) #{i+1}" for i in range(n_vis)],
            [f"GT ({tags_te[i]}) #{i+1}" for i in range(n_vis)],
        )
        exporter.save_visual_batch_comparison(
            pr_vis,
            [f"Wave20 ({tags_te[i]}) #{i+1}" for i in range(n_vis)],
            [f"Wave20 ({tags_te[i]}) #{i+1}" for i in range(n_vis)],
        )
        # Xuất thêm bảng 3 cột Input | Wave20 | GT
        rows_strip = []
        ps_vis = in_vis[0].shape[0]
        for i in range(n_vis):
            sep = np.full((ps_vis, 4), 160, dtype=np.uint8)
            rows_strip.append(np.hstack([in_vis[i], sep, pr_vis[i], sep, gt_vis[i]]))
        grid = np.vstack(rows_strip)
        cv2.imwrite(os.path.join(exporter.run_dir, "test_triplets_in_pred_gt.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 94])

    exporter.plot_results_png(
        loss_keys=["train_loss", "val_l1"],
        metric_keys=["val_psnr_db", "val_dark_psnr_db", "val_overexp_psnr_db", "stroke_clarity_pct"],
    )

    test_dir = os.path.join(exporter.run_dir, "test_evaluation")
    os.makedirs(test_dir, exist_ok=True)
    with open(os.path.join(test_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "baseline_val": base_val,
                "wave20_val": best_val,
                "baseline_test": base_test,
                "wave20_test": final_test,
                "elapsed_sec": round(time.time() - t0, 1),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    improved = (best_val["psnr_db"] > base_val["psnr_db"]) or (final_test["psnr_db"] > base_test["psnr_db"])
    if improved:
        torch.save(
            {
                "arch": "DocumentRestorationUNet",
                "version": "v7.0-wave20-dark-overexp",
                "params": n_params,
                "metrics": {
                    "baseline_val": base_val,
                    "wave20_val": best_val,
                    "baseline_test": base_test,
                    "wave20_test": final_test,
                },
                "model_state_dict": best_state,
            },
            args.ckpt,
        )
        exporter.record_best_weight(args.ckpt)
        print(
            f"✓ UPDATED {args.ckpt} (Wave 20, {n_params/1e6:.2f}M params) in {time.time()-t0:.1f}s!",
            flush=True,
        )
    else:
        print("⚠ Wave 20 did not beat baseline; kept original checkpoint.", flush=True)


if __name__ == "__main__":
    main()
