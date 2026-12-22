# -*- coding: utf-8 -*-
"""
Huấn luyện Model #4: UnifiedTypographyNet (~12.66M tham số)
Wide SE-ResNet đa nhiệm dự đoán 5 thuộc tính kiểu chữ từ cửa sổ chữ Native-Height 26px (128x32):
  - In đậm (Bold)
  - In nghiêng (Italic)
  - Gạch chân (Underline)
  - Kiểu chữ (Serif vs Sans-serif)
  - Cỡ chữ (Font Size pt)

Huấn luyện trên 22 font TrueType thật + mô phỏng đặc trưng quang học camera `real1/`
(gáy sách, ánh sáng lệch, gạch chân tiêu đề nghiêng, tiểu mục đậm+nghiêng như `1.1.2.`, chú thích `Hình 3.1`, ảnh tẩy trắng).
Lưu checkpoint tại `models/unified_typography_net.pth`.
100% thuần PyTorch, không dùng thêm thư viện ngoài.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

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

from worker.unified_models import UnifiedTypographyNet, count_parameters
from training.camera_text_generator import discover_font_catalog
from training.epoch_logger import TrainingArtifactExporter
from training.train_typography_real_fonts import synthesize_typo_sample


def build_typo_tensors(n_samples: int, seed: int):
    catalog = discover_font_catalog()
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    xs = np.empty((n_samples, 1, 32, 128), dtype=np.float32)
    y_bold = np.empty(n_samples, dtype=np.int64)
    y_italic = np.empty(n_samples, dtype=np.int64)
    y_serif = np.empty(n_samples, dtype=np.int64)
    y_size = np.empty(n_samples, dtype=np.float32)
    y_ul = np.empty(n_samples, dtype=np.int64)

    for i in range(n_samples):
        img32, b, it, sf, sz, ul = synthesize_typo_sample(catalog, rng, np_rng)
        xs[i, 0] = img32.astype(np.float32) / 255.0
        y_bold[i] = b
        y_italic[i] = it
        y_serif[i] = sf
        y_size[i] = sz
        y_ul[i] = ul

    return (
        torch.from_numpy(xs),
        torch.from_numpy(y_bold),
        torch.from_numpy(y_italic),
        torch.from_numpy(y_serif),
        torch.from_numpy(y_size),
        torch.from_numpy(y_ul),
    )


def main():
    parser = argparse.ArgumentParser(description="Train UnifiedTypographyNet (Model #4)")
    parser.add_argument("--train", type=int, default=4200)
    parser.add_argument("--val", type=int, default=900)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--run-name", type=str, default="04_Typography_Net")
    parser.add_argument("--save-every-epoch", action="store_true")
    parser.add_argument("--out", type=str, default=os.path.join(PROJECT_ROOT, "models", "unified_typography_net.pth"))
    args = parser.parse_args()

    torch.set_num_threads(min(8, os.cpu_count() or 4))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    model = UnifiedTypographyNet().to(device)
    n_params = count_parameters(model)
    print(f"=== Training Model #4: UnifiedTypographyNet ({n_params:,} params = {n_params/1e6:.2f}M) on {device} ===", flush=True)

    tr_tensors = build_typo_tensors(args.train, seed=20261123)
    va_tensors = build_typo_tensors(args.val, seed=99881122)
    print(f"Typography dataset ready: train={args.train}, val={args.val} (128x32 native-height camera crops).", flush=True)

    exporter = TrainingArtifactExporter(
        PROJECT_ROOT,
        args.run_name,
        args_dict={"arch": "UnifiedTypographyNet", "params": n_params, "epochs": args.epochs, "batch_size": args.batch_size, "lr": 1.2e-3, "train": args.train, "val": args.val, "device": str(device)},
        class_names=["Regular", "Bold"],
        save_every_epoch=args.save_every_epoch,
    )

    tr_loader = DataLoader(TensorDataset(*tr_tensors), batch_size=args.batch_size, shuffle=True)
    va_loader = DataLoader(TensorDataset(*va_tensors), batch_size=args.batch_size, shuffle=False)

    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=3e-5)
    ce = nn.CrossEntropyLoss(label_smoothing=0.02)

    best_score = -1e9
    best_metrics = {}
    best_state = None
    best_bold_probs = None
    best_bold_tgts = None
    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss, n_seen = 0.0, 0
        for bx, bb, bi, bs, bsz, bu in tr_loader:
            bx, bb, bi, bs, bsz, bu = bx.to(device), bb.to(device), bi.to(device), bs.to(device), bsz.to(device), bu.to(device)
            opt.zero_grad()
            ob, oi, os_, osz, ou = model(bx)
            loss = (
                1.2 * ce(ob, bb)
                + 1.3 * ce(oi, bi)
                + 1.0 * ce(os_, bs)
                + 1.3 * ce(ou, bu)
                + 0.25 * F.smooth_l1_loss(osz, bsz, beta=1.0)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.item()) * bx.size(0)
            n_seen += bx.size(0)
        sched.step()

        model.eval()
        cb = ci = cs = cu = total = 0
        sz_err = 0.0
        b_probs_l, b_tgts_l = [], []
        with torch.inference_mode():
            for bx, bb, bi, bs, bsz, bu in va_loader:
                bx, bb, bi, bs, bsz, bu = bx.to(device), bb.to(device), bi.to(device), bs.to(device), bsz.to(device), bu.to(device)
                ob, oi, os_, osz, ou = model(bx)
                cb += int((ob.argmax(1) == bb).sum().item())
                ci += int((oi.argmax(1) == bi).sum().item())
                cs += int((os_.argmax(1) == bs).sum().item())
                cu += int((ou.argmax(1) == bu).sum().item())
                sz_err += float((osz - bsz).abs().sum().item())
                b_probs_l.append(torch.softmax(ob, dim=1).cpu().numpy())
                b_tgts_l.append(bb.cpu().numpy())
                total += bx.size(0)
        ab, ai, as_, au = cb / total, ci / total, cs / total, cu / total
        mae = sz_err / total
        score = (ab + ai + as_ + au) * 25.0 - 0.5 * mae
        tr_loss = round(tot_loss / max(1, n_seen), 4)
        print(
            f"  [Typography]  Ep {ep:02d}/{args.epochs} | loss={tr_loss:.4f} | "
            f"Bold={ab*100:.2f}% | Italic={ai*100:.2f}% | Underline={au*100:.2f}% | Serif={as_*100:.2f}% | SizeMAE={mae:.2f}pt",
            flush=True,
        )
        exporter.log_epoch(
            ep,
            {"train_loss": tr_loss, "bold_acc_pct": round(ab * 100.0, 2), "italic_acc_pct": round(ai * 100.0, 2), "underline_acc_pct": round(au * 100.0, 2), "serif_acc_pct": round(as_ * 100.0, 2), "size_mae_pt": round(mae, 3)},
            model=model,
        )
        if score >= best_score:
            best_score = score
            best_metrics = {
                "bold_acc": round(ab * 100.0, 2),
                "italic_acc": round(ai * 100.0, 2),
                "underline_acc": round(au * 100.0, 2),
                "serif_acc": round(as_ * 100.0, 2),
                "size_mae_pt": round(mae, 3),
            }
            best_bold_probs = np.concatenate(b_probs_l, axis=0)
            best_bold_tgts = np.concatenate(b_tgts_l, axis=0)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    ckpt = {
        "arch": "UnifiedTypographyNet",
        "version": "v6.0-real1",
        "params": n_params,
        "metrics": best_metrics,
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(ckpt, args.out)
    if best_bold_probs is not None and best_bold_tgts is not None:
        sample_imgs = [(va_tensors[0][i, 0].numpy() * 255.0).clip(0, 255).astype(np.uint8) for i in range(min(16, len(va_tensors[0])))]
        exporter.finalize_classification(best_bold_tgts, best_bold_probs, ["Regular", "Bold"], sample_images=sample_imgs)
    exporter.record_best_weight(args.out)
    log_path = os.path.join(PROJECT_ROOT, "models", "unified_typography_net_log.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(best_metrics | {"params": n_params, "elapsed_sec": round(time.time() - t0, 1), "epoch_history": exporter.history}, f, indent=2)
    print(f"✓ Saved {args.out} ({n_params/1e6:.2f}M params) in {time.time() - t0:.1f}s | {best_metrics} | Artifacts -> {exporter.run_dir}", flush=True)


if __name__ == "__main__":
    main()
