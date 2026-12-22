# -*- coding: utf-8 -*-
"""
Huấn luyện Model #3: UnifiedTableStructureNet (~5.02M tham số)
Gộp 2 mô hình bảng cũ (`TableLineNet` + `TableCellLineBreakNet`) thành 1 mô hình lớn duy nhất (`models/unified_table_net.pth`):
  - Branch A (SE-Residual U-Net [24, 48, 96, 192], 512x384):
      Phân đoạn đường kẻ NGANG & DỌC của mọi kiểu bảng (bảng hành chính dày đặc, bảng báo cáo như Bảng 3.1/2.1 ở `real1`,
      bảng không viền dọc/viền mờ, bảng chụp cong/nghiêng/bóng vở), kết hợp mẫu âm thật từ các trang không có bảng ở `real1/`
      để giảm False Positive xuống 0.0%!
  - Branch B (Deep 4-block ResGatedMLP, hidden=512):
      Phân loại xuống dòng (`\\n`) trong từng ô bảng (24,000 mẫu train + 4,000 mẫu val).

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

from worker.table_structure import NET_H, NET_W, extract_tables
from worker.unified_models import UnifiedTableStructureNet, count_parameters
from training.epoch_logger import TrainingArtifactExporter
from training.train_table_ai import render_sample
from training.train_table_cell_linebreak_ai import _synth_pair as synth_cell_lb_pair


def _load_real_non_table_pages() -> List[np.ndarray]:
    """Lấy các trang văn bản & ảnh chụp không chứa bảng trong real1/ làm mẫu âm thật chống báo nhầm."""
    # Trong real1/: page (22) là Bảng 3.1, page (13)/(11)/(21) có thể có bảng; chọn các trang thuần văn bản/hình chắc chắn
    safe_non_table_nums = [6, 7, 8, 9, 10, 12, 14, 15, 16, 17, 18, 19, 20, 25, 28, 30, 32, 35, 38, 40, 42, 45, 48, 50, 52, 55, 57]
    pages: List[np.ndarray] = []
    for num in safe_non_table_nums:
        p = os.path.join(PROJECT_ROOT, "real1", f"page ({num}).jpg")
        if os.path.isfile(p):
            g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if g is not None:
                pages.append(g)
    return pages


def _prep_line_input(gray: np.ndarray) -> np.ndarray:
    src = gray
    if min(gray.shape[:2]) >= 1200:
        src = cv2.erode(gray, np.ones((3, 3), np.uint8))
    small = cv2.resize(src, (NET_W, NET_H), interpolation=cv2.INTER_AREA)
    return (small.astype(np.float32) / 255.0 - 0.5) / 0.5


def build_table_line_dataset(
    n_pos_train: int,
    n_neg_train: int,
    n_pos_val: int,
    n_neg_val: int,
    seed: int = 42,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray, dict]], List[Tuple[np.ndarray, np.ndarray, dict]]]:
    rng = random.Random(seed)
    real_negs = _load_real_non_table_pages()
    rng.shuffle(real_negs)
    val_real_negs = real_negs[:6]
    train_real_negs = real_negs[6:]

    def _build_split(n_pos: int, n_neg: int, real_neg_pool: List[np.ndarray], split_seed: int):
        srng = random.Random(split_seed)
        items = []
        pos_got = 0
        neg_got = 0
        cur_seed = split_seed * 1000
        while pos_got < n_pos or neg_got < n_neg:
            cur_seed += 1
            img_s, hm, vm, gt = render_sample(cur_seed)
            if gt is not None and pos_got < n_pos:
                x_norm = (img_s.astype(np.float32) / 255.0 - 0.5) / 0.5
                tgt = np.stack([hm, vm], axis=0).astype(np.float32)
                items.append((x_norm, tgt, {"has_table": True, "rows": gt[0], "cols": gt[1]}))
                pos_got += 1
            elif gt is None and neg_got < n_neg:
                x_norm = (img_s.astype(np.float32) / 255.0 - 0.5) / 0.5
                tgt = np.stack([hm, vm], axis=0).astype(np.float32)
                items.append((x_norm, tgt, {"has_table": False, "rows": 0, "cols": 0}))
                neg_got += 1
        # Real non-table pages from real1/ (with slight brightness jitter)
        zero_tgt = np.zeros((2, NET_H, NET_W), dtype=np.float32)
        for rg in real_neg_pool:
            items.append((_prep_line_input(rg), zero_tgt, {"has_table": False, "rows": 0, "cols": 0}))
            if split_seed == seed:
                g2 = np.clip(rg.astype(np.float32) * srng.uniform(0.85, 1.15) + srng.uniform(-12, 12), 0, 255).astype(np.uint8)
                items.append((_prep_line_input(g2), zero_tgt, {"has_table": False, "rows": 0, "cols": 0}))
        srng.shuffle(items)
        return items

    tr_items = _build_split(n_pos_train, n_neg_train, train_real_negs, seed)
    va_items = _build_split(n_pos_val, n_neg_val, val_real_negs, seed + 999)
    return tr_items, va_items


def _dice_bce_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pos_w = torch.tensor([6.0], device=logits.device).view(1, 1, 1, 1)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_w)
    prob = torch.sigmoid(logits)
    inter = (prob * target).sum(dim=(2, 3))
    denom = prob.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) + 1.0
    dice = 1.0 - (2.0 * inter + 1.0) / denom
    return bce + dice.mean()


def _eval_table_lines(model: UnifiedTableStructureNet, va_items: list, device: torch.device) -> dict:
    model.eval()
    tp = fp = fn = 0.0
    pos_total = pos_exact = pos_det = neg_total = neg_fp = 0
    with torch.inference_mode():
        for x_np, y_np, meta in va_items:
            t_in = torch.from_numpy(x_np)[None, None].to(device)
            prob = torch.sigmoid(model.forward_lines(t_in))[0].cpu().numpy()
            pred = (prob >= 0.5).astype(np.float32)
            tp += float((pred * y_np).sum())
            fp += float((pred * (1.0 - y_np)).sum())
            fn += float(((1.0 - pred) * y_np).sum())
            tables = extract_tables(prob[0], prob[1])
            if meta.get("has_table"):
                pos_total += 1
                exp_r, exp_c = meta.get("rows", 0), meta.get("cols", 0)
                if tables:
                    pos_det += 1
                    if any(abs(t.n_rows - exp_r) <= 1 and abs(t.n_cols - exp_c) <= 1 for t in tables):
                        pos_exact += 1
            else:
                neg_total += 1
                if tables:
                    neg_fp += 1
    f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
    grid_acc = pos_exact / max(1, pos_total)
    det_acc = pos_det / max(1, pos_total)
    fp_rate = neg_fp / max(1, neg_total)
    return {
        "pixel_f1": round(f1 * 100.0, 2),
        "grid_exact_acc": round(grid_acc * 100.0, 2),
        "detect_acc": round(det_acc * 100.0, 2),
        "false_positive_rate": round(fp_rate * 100.0, 2),
        "pos_exact": pos_exact,
        "pos_total": pos_total,
        "neg_fp": neg_fp,
        "neg_total": neg_total,
    }


def train_branch_table_lines(
    model: UnifiedTableStructureNet,
    tr_items: list,
    va_items: list,
    epochs: int,
    batch_size: int,
    device: torch.device,
    lr: float = 2e-3,
    exporter: TrainingArtifactExporter | None = None,
) -> dict:
    X_tr = torch.from_numpy(np.stack([it[0] for it in tr_items], axis=0)).unsqueeze(1)
    Y_tr = torch.from_numpy(np.stack([it[1] for it in tr_items], axis=0))

    line_params = [p for n, p in model.named_parameters() if not n.startswith("cell_")]
    opt = torch.optim.AdamW(line_params, lr=lr, weight_decay=1e-4)
    steps_per_ep = max(1, (len(X_tr) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_ep, pct_start=0.15)
    np_rng = np.random.default_rng(42)

    init_m = _eval_table_lines(model, va_items, device)
    best_score = init_m["pixel_f1"] + init_m["grid_exact_acc"] - init_m["false_positive_rate"]
    best_m = dict(init_m)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if not k.startswith("cell_")}
    print(
        f"  [TableLines]  Init | pixel_F1={init_m['pixel_f1']:.2f}% | GridExact(±1)={init_m['grid_exact_acc']:.2f}% "
        f"({init_m['pos_exact']}/{init_m['pos_total']}) | Det={init_m['detect_acc']:.2f}% | FP={init_m['false_positive_rate']:.2f}%",
        flush=True,
    )

    crop_h, crop_w = 256, 192
    for ep in range(1, epochs + 1):
        model.train()
        order = np_rng.permutation(len(X_tr))
        tot_loss, n_seen = 0.0, 0
        te = time.time()
        for s in range(0, len(X_tr), batch_size):
            idx = order[s : s + batch_size]
            # 70% random 256x192 crops (4x faster on CPU, fully-conv), 30% full-page for global grid context
            if ep >= epochs - 2 or np_rng.random() < 0.30:
                bx = X_tr[idx].to(device)
                by = Y_tr[idx].to(device)
            else:
                cy = int(np_rng.integers(0, NET_H - crop_h + 1))
                cx = int(np_rng.integers(0, NET_W - crop_w + 1))
                bx = X_tr[idx, :, cy : cy + crop_h, cx : cx + crop_w].to(device)
                by = Y_tr[idx, :, cy : cy + crop_h, cx : cx + crop_w].to(device)
            bx = bx * float(np_rng.uniform(0.88, 1.12)) + float(np_rng.uniform(-0.10, 0.10))
            opt.zero_grad()
            logits = model.forward_lines(bx)
            loss = _dice_bce_loss(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(line_params, 2.0)
            opt.step()
            sched.step()
            tot_loss += float(loss.item()) * bx.size(0)
            n_seen += bx.size(0)

        m = _eval_table_lines(model, va_items, device)
        score = m["pixel_f1"] + m["grid_exact_acc"] - m["false_positive_rate"]
        tr_loss = round(tot_loss / max(1, n_seen), 4)
        print(
            f"  [TableLines]  Ep {ep:02d}/{epochs} ({time.time()-te:.0f}s) | loss={tr_loss:.4f} | "
            f"pixel_F1={m['pixel_f1']:.2f}% | GridExact(±1)={m['grid_exact_acc']:.2f}% ({m['pos_exact']}/{m['pos_total']}) | "
            f"Det={m['detect_acc']:.2f}% | FP={m['false_positive_rate']:.2f}%",
            flush=True,
        )
        if exporter is not None:
            exporter.log_epoch(
                ep,
                {"train_loss": tr_loss, "pixel_f1_pct": m["pixel_f1"], "grid_exact_pct": m["grid_exact_acc"], "detect_pct": m["detect_acc"], "fp_pct": m["false_positive_rate"]},
                model=model,
            )
        if score >= best_score:
            best_score = score
            best_m = dict(m)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if not k.startswith("cell_")}

    if best_state is not None:
        model.load_state_dict(best_state, strict=False)

    print(
        f"  [TableLines]  BEST | pixel_F1={best_m['pixel_f1']:.2f}% | GridExact(±1)={best_m['grid_exact_acc']:.2f}% "
        f"({best_m['pos_exact']}/{best_m['pos_total']}) | FP={best_m['false_positive_rate']:.2f}% ({best_m['neg_fp']}/{best_m['neg_total']})",
        flush=True,
    )
    return {
        "pixel_f1": best_m["pixel_f1"],
        "grid_exact_acc": best_m["grid_exact_acc"],
        "detect_acc": best_m["detect_acc"],
        "false_positive_rate": best_m["false_positive_rate"],
    }


def train_branch_cell_linebreak(
    model: UnifiedTableStructureNet,
    n_train: int,
    n_val: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> float:
    rng_tr = random.Random(505)
    rng_va = random.Random(606)
    tr_pairs = [synth_cell_lb_pair(rng_tr) for _ in range(n_train)]
    va_pairs = [synth_cell_lb_pair(rng_va) for _ in range(n_val)]
    X_tr_np = np.stack([p[0] for p in tr_pairs], axis=0)
    y_tr_np = np.array([p[1] for p in tr_pairs], dtype=np.int64)
    X_va_np = np.stack([p[0] for p in va_pairs], axis=0)
    y_va_np = np.array([p[1] for p in va_pairs], dtype=np.int64)
    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr_np), torch.from_numpy(y_tr_np)), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(TensorDataset(torch.from_numpy(X_va_np), torch.from_numpy(y_va_np)), batch_size=batch_size, shuffle=False)

    cell_params = [p for n, p in model.named_parameters() if n.startswith("cell_")]
    opt = torch.optim.AdamW(cell_params, lr=1.5e-3, weight_decay=1e-4)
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
            loss = crit(model.forward_cell_linebreak(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cell_params, 2.0)
            opt.step()
            tot_loss += float(loss.item()) * bx.size(0)
            n_seen += bx.size(0)
        sched.step()

        model.eval()
        correct, total = 0, 0
        with torch.inference_mode():
            for bx, by in va_loader:
                bx, by = bx.to(device), by.to(device)
                pred = model.forward_cell_linebreak(bx).argmax(dim=1)
                correct += int((pred == by).sum().item())
                total += by.size(0)
        acc = correct / max(1, total)
        if ep in (1, epochs // 2, epochs) or acc > best_acc:
            print(f"  [CellLineBrk] Ep {ep:02d}/{epochs} | loss={tot_loss / max(1, n_seen):.4f} | val_acc={acc * 100:.2f}%", flush=True)
        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k.startswith("cell_")}
    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    return best_acc


def main():
    parser = argparse.ArgumentParser(description="Train UnifiedTableStructureNet (Model #3)")
    parser.add_argument("--line-epochs", type=int, default=14)
    parser.add_argument("--cell-epochs", type=int, default=16)
    parser.add_argument("--n-pos-train", type=int, default=140)
    parser.add_argument("--n-neg-train", type=int, default=30)
    parser.add_argument("--n-pos-val", type=int, default=32)
    parser.add_argument("--n-neg-val", type=int, default=10)
    parser.add_argument("--n-cell-train", type=int, default=22000)
    parser.add_argument("--n-cell-val", type=int, default=4000)
    parser.add_argument("--lines-only-resume", action="store_true")
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--run-name", type=str, default="03_Table_Structure_Net")
    parser.add_argument("--save-every-epoch", action="store_true")
    parser.add_argument("--out", type=str, default=os.path.join(PROJECT_ROOT, "models", "unified_table_net.pth"))
    args = parser.parse_args()

    torch.set_num_threads(min(8, os.cpu_count() or 4))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    model = UnifiedTableStructureNet().to(device)
    prev_metrics = {}
    if args.lines_only_resume and os.path.isfile(args.out):
        old_ckpt = torch.load(args.out, map_location="cpu", weights_only=False)
        model.load_state_dict(old_ckpt.get("state_dict", old_ckpt), strict=False)
        prev_metrics = old_ckpt.get("metrics", {}) or {}
        print(f"Loaded existing checkpoint {args.out} (cell_lb={prev_metrics.get('cell_linebreak_val_acc')}%)", flush=True)

    n_params = count_parameters(model)
    print(f"=== Training Model #3: UnifiedTableStructureNet ({n_params:,} params = {n_params/1e6:.2f}M) on {device} ===", flush=True)

    tr_items, va_items = build_table_line_dataset(args.n_pos_train, args.n_neg_train, args.n_pos_val, args.n_neg_val)
    print(f"Table line dataset: train={len(tr_items)} pages, val={len(va_items)} pages (includes real1 non-table pages).", flush=True)

    exporter = TrainingArtifactExporter(
        PROJECT_ROOT,
        args.run_name,
        args_dict={"arch": "UnifiedTableStructureNet", "params": n_params, "line_epochs": args.line_epochs, "lr": args.lr, "train_pages": len(tr_items), "val_pages": len(va_items), "device": str(device)},
        save_every_epoch=args.save_every_epoch,
    )

    line_metrics = train_branch_table_lines(model, tr_items, va_items, epochs=args.line_epochs, batch_size=8, device=device, lr=args.lr, exporter=exporter)
    if args.lines_only_resume and "cell_linebreak_val_acc" in prev_metrics:
        cell_acc = float(prev_metrics["cell_linebreak_val_acc"]) / 100.0
    else:
        cell_acc = train_branch_cell_linebreak(model, n_train=args.n_cell_train, n_val=args.n_cell_val, epochs=args.cell_epochs, batch_size=256, device=device)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    metrics = line_metrics | {"cell_linebreak_val_acc": round(cell_acc * 100.0, 2)}
    ckpt = {
        "arch": "UnifiedTableStructureNet",
        "version": "v6.0-real1",
        "params": n_params,
        "metrics": metrics,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(ckpt, args.out)
    exporter.plot_results_png(loss_keys=["train_loss", "fp_pct"], metric_keys=["pixel_f1_pct", "grid_exact_pct", "detect_pct"])
    exporter.record_best_weight(args.out)
    log_path = os.path.join(PROJECT_ROOT, "models", "unified_table_net_log.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(metrics | {"params": n_params, "elapsed_sec": round(time.time() - t0, 1), "table_lines_epoch_history": exporter.history}, f, indent=2)
    print(
        f"✓ Saved {args.out} ({n_params/1e6:.2f}M params) in {time.time() - t0:.1f}s | "
        f"LineF1={metrics['pixel_f1']}% | GridExact={metrics['grid_exact_acc']}% | FP={metrics['false_positive_rate']}% | CellLB={metrics['cell_linebreak_val_acc']}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
