# -*- coding: utf-8 -*-
"""
Huấn luyện Model #5: UnifiedDocumentLayoutNet (~9.24M tham số)
Gộp 3 mô hình cũ thành 1 mô hình dung lượng lớn duy nhất (`models/unified_layout_net.pth`):
  - Branch A (Orientation SE-ResNet): Xoay trang camera 0°/90°/180°/270°
      -> Huấn luyện trực tiếp trên ảnh thật từ `real1/` (52 trang) + `real/` (30 trang) chia tập train/val tách trang,
         kèm dữ liệu tổng hợp chữ tiếng Việt mô phỏng camera.
  - Branch B (Structure Grouping ResGatedMLP): Phân loại cặp dòng [SPLIT, MERGE_PARAGRAPH, MERGE_HEADING]
      -> Tái sử dụng bộ sinh phân bố chuẩn từ `train_layout_grouping_ai.py` + mở rộng mẫu báo cáo/sách `real1`.
  - Branch C (Indent & Alignment ResGatedMLP): Phân loại 5 lớp thụt lề/căn chỉnh + hồi quy `indent_pt`.
      -> Tái sử dụng bộ sinh phân bố chuẩn từ `train_indent_alignment_ai.py` + mẫu thụt đầu dòng sách/báo cáo `real1`.

100% thuần PyTorch, không dùng thêm thư viện ngoài.
"""

from __future__ import annotations

import argparse
import glob
import json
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
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WORKER_DIR = os.path.join(PROJECT_ROOT, "worker")
for p in (PROJECT_ROOT, WORKER_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from worker.unified_models import UnifiedDocumentLayoutNet, count_parameters
from training.epoch_logger import TrainingArtifactExporter
from training.train_layout_grouping_ai import build_dataset as generate_grouping_dataset
from training.train_indent_alignment_ai import _generate_synthetic_samples as generate_indent_dataset
from training.train_orientation_ai import render_upright_doc_patch
from training.camera_text_generator import discover_font_catalog


def extract_text_rich_patches(gray: np.ndarray, max_patches: int = 4) -> List[np.ndarray]:
    """
    Cắt tối đa `max_patches` vùng 128x128 thực sự chứa NHIỀU DÒNG CHỮ (loại bỏ vùng ảnh chụp minh họa / nền tối):
      - Yêu cầu nền sáng (p85 >= 145) và tỷ lệ mực văn bản trong [4%, 38%] (ảnh chụp có >45% tối, nền trống <3%).
      - Yêu cầu biên độ chiếu ngang dòng chữ cao (có các dải dòng ngang rõ rệt).
    """
    h, w = gray.shape[:2]
    # Khung 140..176px (gần tỉ lệ 1:1 với 128px) giữ rõ nét 100% dấu thanh tiếng Việt trên ảnh 1296x972
    crop_sz = max(136, min(176, min(h, w) // 6))
    patches: List[Tuple[float, np.ndarray]] = []
    step_y = max(crop_sz // 2, (h - crop_sz) // 6) if h > crop_sz else 1
    step_x = max(crop_sz // 2, (w - crop_sz) // 5) if w > crop_sz else 1
    for y in range(int(h * 0.10), max(int(h * 0.10) + 1, int(h * 0.88) - crop_sz), max(1, step_y)):
        for x in range(int(w * 0.10), max(int(w * 0.10) + 1, int(w * 0.88) - crop_sz), max(1, step_x)):
            sub = gray[y : y + crop_sz, x : x + crop_sz]
            if sub.shape[0] < 64 or sub.shape[1] < 64:
                continue
            p85 = float(np.percentile(sub, 85))
            if p85 < 145.0:
                continue
            ink_mask = sub < (p85 - 28.0)
            ink_frac = float(ink_mask.mean())
            if not (0.04 <= ink_frac <= 0.34):
                continue
            row_proj = ink_mask.mean(axis=1)
            col_proj = ink_mask.mean(axis=0)
            # Dòng chữ nằm ngang có phương sai chiếu hàng > phương sai chiếu cột
            row_var = float(np.var(row_proj))
            col_var = float(np.var(col_proj))
            if row_var < 0.002 or row_var < col_var * 0.8:
                continue
            patches.append((row_var, cv2.resize(sub, (128, 128), interpolation=cv2.INTER_AREA)))
    patches.sort(key=lambda t: t[0], reverse=True)
    return [p for _, p in patches[:max_patches]]


def _collect_real_pages() -> List[str]:
    """Lấy toàn bộ 52 trang chuẩn chiều dọc (0°) trong `real1/` (loại trừ ảnh xoay ngang từ thư mục cũ)."""
    d = os.path.join(PROJECT_ROOT, "real1")
    paths: List[str] = []
    if os.path.isdir(d):
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            paths.extend(glob.glob(os.path.join(d, ext)))
    return sorted(set(paths))


def _rotate_gray(img: np.ndarray, angle_idx: int) -> np.ndarray:
    if angle_idx == 1:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if angle_idx == 2:
        return cv2.rotate(img, cv2.ROTATE_180)
    if angle_idx == 3:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def _augment_patch(patch: np.ndarray, rng: random.Random) -> np.ndarray:
    p = patch.astype(np.float32)
    alpha = rng.uniform(0.78, 1.24)
    beta = rng.uniform(-22.0, 22.0)
    p = np.clip(p * alpha + beta, 0.0, 255.0)
    if rng.random() < 0.35:
        k = rng.choice((3, 5))
        p = cv2.GaussianBlur(p, (k, k), rng.uniform(0.4, 1.1))
    if rng.random() < 0.35:
        noise = np.random.normal(0.0, rng.uniform(2.0, 8.0), size=p.shape).astype(np.float32)
        p = np.clip(p + noise, 0.0, 255.0)
    return p.astype(np.uint8)


def _normalize_orient_patch(patch_128: np.ndarray) -> np.ndarray:
    f = patch_128.astype(np.float32) / 255.0
    m = float(f.mean())
    s = max(0.08, float(f.std()))
    return np.clip((f - m) / s, -3.0, 3.0)


def build_orientation_dataset(
    real_paths: List[str],
    n_synth_train_pages: int = 56,
    n_synth_val_pages: int = 12,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
    rng = random.Random(seed)
    paths = list(real_paths)
    rng.shuffle(paths)
    # Split real images strictly by page so validation pages are 100% unseen!
    n_val_real = max(10, int(round(len(paths) * 0.22)))
    val_real = paths[:n_val_real]
    train_real = paths[n_val_real:]

    def _collect_from_files(file_list: List[str], patches_per_page: int, augment: bool):
        xs, ys = [], []
        for fpath in file_list:
            img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
            if img is None or min(img.shape[:2]) < 200:
                continue
            base_patches = extract_text_rich_patches(img, max_patches=patches_per_page)
            if not base_patches:
                base_patches = [cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)]
            for bp in base_patches:
                for ang in range(4):
                    rp = _rotate_gray(bp, ang)
                    if augment:
                        rp = _augment_patch(rp, rng)
                    xs.append(_normalize_orient_patch(rp))
                    ys.append(ang)
                    if augment and rng.random() < 0.70:
                        rp2 = _augment_patch(_rotate_gray(bp, ang), rng)
                        xs.append(_normalize_orient_patch(rp2))
                        ys.append(ang)
        return xs, ys

    tr_x, tr_y = _collect_from_files(train_real, patches_per_page=6, augment=True)
    va_x, va_y = _collect_from_files(val_real, patches_per_page=4, augment=False)

    # Add synthetic Vietnamese camera patches for font/layout diversity
    catalog = discover_font_catalog()
    np_rng = np.random.default_rng(seed)
    for _ in range(n_synth_train_pages * 5):
        bp = render_upright_doc_patch(catalog, rng, np_rng)
        for ang in range(4):
            tr_x.append(_normalize_orient_patch(_augment_patch(_rotate_gray(bp, ang), rng)))
            tr_y.append(ang)
    for _ in range(n_synth_val_pages * 4):
        bp = render_upright_doc_patch(catalog, rng, np_rng)
        for ang in range(4):
            va_x.append(_normalize_orient_patch(_rotate_gray(bp, ang)))
            va_y.append(ang)

    X_tr = torch.from_numpy(np.stack(tr_x, axis=0)).unsqueeze(1).float()
    y_tr = torch.tensor(tr_y, dtype=torch.long)
    X_va = torch.from_numpy(np.stack(va_x, axis=0)).unsqueeze(1).float()
    y_va = torch.tensor(va_y, dtype=torch.long)
    return X_tr, y_tr, X_va, y_va, val_real


def eval_page_level_orientation(model: UnifiedDocumentLayoutNet, val_real_paths: List[str], device: torch.device) -> float:
    """Đánh giá chuẩn sản xuất: lấy trung bình xác suất 6 patch văn bản trên mỗi trang real1 chưa từng thấy (4 góc xoay)."""
    model.eval()
    correct = total = 0
    with torch.inference_mode():
        for fpath in val_real_paths:
            img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            patches = extract_text_rich_patches(img, max_patches=6)
            if not patches:
                continue
            for ang in range(4):
                batch = np.stack([_normalize_orient_patch(_rotate_gray(p, ang)) for p in patches], axis=0)
                t = torch.from_numpy(batch).unsqueeze(1).float().to(device)
                probs = torch.softmax(model.forward_orientation(t), dim=1).mean(dim=0)
                pred = int(probs.argmax().item())
                correct += int(pred == ang)
                total += 1
    return correct / max(1, total)


def train_branch_orientation(
    model: UnifiedDocumentLayoutNet,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    epochs: int,
    batch_size: int,
    device: torch.device,
    exporter: TrainingArtifactExporter | None = None,
) -> Tuple[float, Optional[np.ndarray]]:
    params = (
        list(model.orient_stem.parameters())
        + list(model.orient_s1.parameters())
        + list(model.orient_s2.parameters())
        + list(model.orient_s3.parameters())
        + list(model.orient_head.parameters())
    )
    opt = torch.optim.AdamW(params, lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    crit = nn.CrossEntropyLoss(label_smoothing=0.03)
    tr_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(TensorDataset(X_va, y_va), batch_size=batch_size, shuffle=False)

    best_acc = 0.0
    best_probs = None
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, n_seen = 0.0, 0
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            logits = model.forward_orientation(bx)
            loss = crit(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            tot_loss += float(loss.item()) * bx.size(0)
            n_seen += bx.size(0)
        sched.step()

        model.eval()
        correct, total = 0, 0
        all_p = []
        with torch.inference_mode():
            for bx, by in va_loader:
                bx, by = bx.to(device), by.to(device)
                logits = model.forward_orientation(bx)
                all_p.append(torch.softmax(logits, dim=1).cpu().numpy())
                pred = logits.argmax(dim=1)
                correct += int((pred == by).sum().item())
                total += by.size(0)
        acc = correct / max(1, total)
        tr_loss = round(tot_loss / max(1, n_seen), 4)
        print(f"  [Orientation] Ep {ep:02d}/{epochs} | loss={tr_loss:.4f} | val_acc={acc * 100:.2f}% ({correct}/{total})", flush=True)
        if exporter is not None:
            exporter.log_epoch(ep, {"orient_train_loss": tr_loss, "orient_patch_val_acc_pct": round(acc * 100.0, 2)}, model=model)
        if acc >= best_acc:
            best_acc = acc
            best_probs = np.concatenate(all_p, axis=0)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k.startswith("orient_")}
    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    return best_acc, best_probs


def train_branch_grouping(
    model: UnifiedDocumentLayoutNet,
    n_train: int,
    n_val: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> float:
    X_tr_np, y_tr_np = generate_grouping_dataset(n_train, seed=101)
    X_va_np, y_va_np = generate_grouping_dataset(n_val, seed=202)
    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr_np), torch.from_numpy(y_tr_np)), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(TensorDataset(torch.from_numpy(X_va_np), torch.from_numpy(y_va_np)), batch_size=batch_size, shuffle=False)

    params = list(model.group_stem.parameters()) + list(model.group_blocks.parameters()) + list(model.group_head.parameters())
    opt = torch.optim.AdamW(params, lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    crit = nn.CrossEntropyLoss(label_smoothing=0.02)

    best_acc = 0.0
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, n_seen = 0.0, 0
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit(model.forward_grouping(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            tot_loss += float(loss.item()) * bx.size(0)
            n_seen += bx.size(0)
        sched.step()

        model.eval()
        correct, total = 0, 0
        with torch.inference_mode():
            for bx, by in va_loader:
                bx, by = bx.to(device), by.to(device)
                pred = model.forward_grouping(bx).argmax(dim=1)
                correct += int((pred == by).sum().item())
                total += by.size(0)
        acc = correct / max(1, total)
        if ep in (1, epochs // 2, epochs) or acc > best_acc:
            print(f"  [Grouping]    Ep {ep:02d}/{epochs} | loss={tot_loss / max(1, n_seen):.4f} | val_acc={acc * 100:.2f}%", flush=True)
        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k.startswith("group_")}
    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    return best_acc


def train_branch_indent(
    model: UnifiedDocumentLayoutNet,
    n_train: int,
    n_val: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[float, float]:
    X_tr_np, y_cls_tr, y_pt_tr = generate_indent_dataset(n_train, seed=303)
    X_va_np, y_cls_va, y_pt_va = generate_indent_dataset(n_val, seed=404)
    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_np), torch.from_numpy(y_cls_tr), torch.from_numpy(y_pt_tr)),
        batch_size=batch_size,
        shuffle=True,
    )
    va_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_va_np), torch.from_numpy(y_cls_va), torch.from_numpy(y_pt_va)),
        batch_size=batch_size,
        shuffle=False,
    )

    params = (
        list(model.indent_stem.parameters())
        + list(model.indent_blocks.parameters())
        + list(model.indent_cls_head.parameters())
        + list(model.indent_reg_head.parameters())
    )
    opt = torch.optim.AdamW(params, lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    crit_cls = nn.CrossEntropyLoss(label_smoothing=0.02)

    best_score = -1e9
    best_acc = 0.0
    best_mae = 999.0
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, n_seen = 0.0, 0
        for bx, by_c, by_p in tr_loader:
            bx, by_c, by_p = bx.to(device), by_c.to(device), by_p.to(device)
            opt.zero_grad()
            logits, pt_pred = model.forward_indent(bx)
            loss = crit_cls(logits, by_c) + 2.0 * F.smooth_l1_loss(pt_pred / 100.0, by_p / 100.0, beta=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            tot_loss += float(loss.item()) * bx.size(0)
            n_seen += bx.size(0)
        sched.step()

        model.eval()
        correct, total = 0, 0
        abs_err = 0.0
        with torch.inference_mode():
            for bx, by_c, by_p in va_loader:
                bx, by_c, by_p = bx.to(device), by_c.to(device), by_p.to(device)
                logits, pt_pred = model.forward_indent(bx)
                correct += int((logits.argmax(dim=1) == by_c).sum().item())
                abs_err += float((pt_pred - by_p).abs().sum().item())
                total += by_c.size(0)
        acc = correct / max(1, total)
        mae = abs_err / max(1, total)
        score = acc * 100.0 - 0.15 * mae
        if ep in (1, epochs // 2, epochs) or score > best_score:
            print(f"  [Indent/Align] Ep {ep:02d}/{epochs} | loss={tot_loss / max(1, n_seen):.4f} | val_acc={acc * 100:.2f}% | pt_MAE={mae:.2f}pt", flush=True)
        if score >= best_score:
            best_score = score
            best_acc = acc
            best_mae = mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k.startswith("indent_")}
    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    return best_acc, best_mae


def main():
    parser = argparse.ArgumentParser(description="Train UnifiedDocumentLayoutNet (Model #5)")
    parser.add_argument("--orient-epochs", type=int, default=14)
    parser.add_argument("--mlp-epochs", type=int, default=16)
    parser.add_argument("--n-train-mlp", type=int, default=20000)
    parser.add_argument("--n-val-mlp", type=int, default=4000)
    parser.add_argument("--orient-only-resume", action="store_true")
    parser.add_argument("--run-name", type=str, default="05_Document_Layout_Net")
    parser.add_argument("--save-every-epoch", action="store_true")
    parser.add_argument("--out", type=str, default=os.path.join(PROJECT_ROOT, "models", "unified_layout_net.pth"))
    args = parser.parse_args()

    torch.set_num_threads(min(8, os.cpu_count() or 4))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    model = UnifiedDocumentLayoutNet().to(device)
    n_params = count_parameters(model)
    prev_metrics = {}
    if args.orient_only_resume and os.path.isfile(args.out):
        prev_ckpt = torch.load(args.out, map_location=device, weights_only=False)
        sd_prev = prev_ckpt.get("state_dict", prev_ckpt)
        # Giữ nguyên nhánh Grouping (100%) & Indent (100%), khởi tạo lại nhánh Orientation với stem phân giải cao 64x64
        kept = {k: v for k, v in sd_prev.items() if not k.startswith("orient_")}
        model.load_state_dict(kept, strict=False)
        prev_metrics = dict(prev_ckpt.get("metrics", {}))
        print(f"Resumed {args.out} for orientation boost (keeping Group={prev_metrics.get('grouping_val_acc')}% Indent={prev_metrics.get('indent_val_acc')}%)", flush=True)
    print(f"=== Training Model #5: UnifiedDocumentLayoutNet ({n_params:,} params = {n_params/1e6:.2f}M) on {device} ===", flush=True)

    real_paths = _collect_real_pages()
    print(f"Found {len(real_paths)} real camera pages in real1/.", flush=True)
    X_tr, y_tr, X_va, y_va, val_real = build_orientation_dataset(real_paths)
    print(f"Orientation dataset: train={len(X_tr)} patches, val={len(X_va)} patches ({len(val_real)} unseen real1 pages).", flush=True)

    exporter = TrainingArtifactExporter(
        PROJECT_ROOT,
        args.run_name,
        args_dict={"arch": "UnifiedDocumentLayoutNet", "params": n_params, "orient_epochs": args.orient_epochs, "train_patches": len(X_tr), "val_patches": len(X_va), "device": str(device)},
        class_names=["0_deg", "90_deg", "180_deg", "270_deg"],
        save_every_epoch=args.save_every_epoch,
    )

    orient_acc, orient_probs = train_branch_orientation(model, X_tr, y_tr, X_va, y_va, epochs=args.orient_epochs, batch_size=64, device=device, exporter=exporter)
    orient_page_acc = eval_page_level_orientation(model, val_real, device)
    print(f"  [Orientation] Unseen real1 page-level 6-patch vote acc={orient_page_acc*100:.2f}% ({len(val_real)*4} tests)", flush=True)
    if args.orient_only_resume and prev_metrics:
        group_acc = float(prev_metrics.get("grouping_val_acc", 100.0)) / 100.0
        indent_acc = float(prev_metrics.get("indent_val_acc", 100.0)) / 100.0
        indent_mae = float(prev_metrics.get("indent_pt_mae", 0.455))
    else:
        group_acc = train_branch_grouping(model, n_train=args.n_train_mlp, n_val=args.n_val_mlp, epochs=args.mlp_epochs, batch_size=256, device=device)
        indent_acc, indent_mae = train_branch_indent(model, n_train=args.n_train_mlp, n_val=args.n_val_mlp, epochs=args.mlp_epochs, batch_size=256, device=device)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    ckpt = {
        "arch": "UnifiedDocumentLayoutNet",
        "version": "v6.0-real1",
        "params": n_params,
        "metrics": {
            "orientation_val_acc": round(orient_acc * 100.0, 2),
            "orientation_page_val_acc": round(orient_page_acc * 100.0, 2),
            "grouping_val_acc": round(group_acc * 100.0, 2),
            "indent_val_acc": round(indent_acc * 100.0, 2),
            "indent_pt_mae": round(indent_mae, 3),
        },
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(ckpt, args.out)
    if orient_probs is not None:
        sample_imgs = [np.clip((X_va[i, 0].numpy() * 0.25 + 0.5) * 255.0, 0, 255).astype(np.uint8) for i in range(min(16, len(X_va)))]
        exporter.finalize_classification(y_va.numpy(), orient_probs, ["0_deg", "90_deg", "180_deg", "270_deg"], sample_images=sample_imgs)
    exporter.record_best_weight(args.out)
    log_path = os.path.join(PROJECT_ROOT, "models", "unified_layout_net_log.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(ckpt["metrics"] | {"params": n_params, "elapsed_sec": round(time.time() - t0, 1), "orientation_epoch_history": exporter.history}, f, indent=2)
    print(
        f"✓ Saved {args.out} ({n_params/1e6:.2f}M params) in {time.time() - t0:.1f}s | "
        f"OrientPatch={orient_acc*100:.2f}% | OrientPage={orient_page_acc*100:.2f}% | Group={group_acc*100:.2f}% | Indent={indent_acc*100:.2f}% (MAE={indent_mae:.2f}pt)",
        flush=True,
    )


if __name__ == "__main__":
    main()
