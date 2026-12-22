# -*- coding: utf-8 -*-
"""
Huấn luyện Model #1: DocumentRestorationUNet v6 (~18.23M tham số) trực tiếp trên `real1/` + `real/`.

Mục tiêu cải tiến trực tiếp theo yêu cầu hệ thống scan thực tế:
  1. Tẩy trắng sạch bóng vở, ánh sáng lệch, vết thấu mực mặt sau, đường kẻ ô ly / kẻ vở mờ,
     viền đen photocopy và mép trang bên cạnh về nền trắng tinh 255.
  2. Bảo toàn 100% độ sắc nét của nét chữ (tuyệt đối không làm mờ chữ, giữ trọn dấu thanh tiếng Việt)
     bằng tổn thất kết hợp: Weighted Charbonnier + Multi-Scale Sobel Edge + SSIM + Stroke Preservation.
  3. Bảo toàn nguyên vẹn sắc độ của các hình ảnh / biểu đồ / logo nhúng trong trang (như Hình 2.2, 3.1, 3.2, 3.3 ở `real1`).

Lưu checkpoint cập nhật trực tiếp tại `models/restoration_best.pth` (có bản sao lưu an toàn `models/restoration_v5_1_backup.pth`).
100% thuần PyTorch + OpenCV + NumPy, không dùng thêm thư viện ngoài.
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
from typing import List, Tuple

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
from training.finetune_unet_stroke_preserve import build_stroke_preserving_target
from training.train_restoration import (
    AsymmetricStrokeDarkeningLoss,
    DocumentRestorationUNet,
    SSIMLoss,
    SobelLoss,
    calculate_psnr,
)
from worker.preprocessor import ImagePreprocessor
from worker.unified_models import count_parameters


def _inject_real_scan_degradations(clean_gray: np.ndarray, rng: random.Random) -> np.ndarray:
    """
    Mô phỏng chân thực mọi khuyết tật camera từ hệ thống scan & vở ghi:
      - Đường kẻ ô ly / dòng kẻ ngang vở (xám/mờ 1-2px cách đều)
      - Bóng vở / bóng gáy sách mượt (low-frequency shadow ramp)
      - Viền trang bên cạnh / vạch đen rìa ảnh
      - Nhiễu hạt cảm biến & nén JPEG nhẹ
    """
    h, w = clean_gray.shape[:2]
    out = clean_gray.astype(np.float32).copy()

    # 1. 45% thêm đường kẻ ô ly / kẻ ngang vở mờ
    if rng.random() < 0.45:
        step = rng.randint(18, 34)
        grid_drop = rng.uniform(14.0, 38.0)
        off_y = rng.randint(0, step - 1)
        for yy in range(off_y, h, step):
            out[yy : min(h, yy + rng.choice([1, 2])), :] -= grid_drop
        if rng.random() < 0.65:
            off_x = rng.randint(0, step - 1)
            for xx in range(off_x, w, step):
                out[:, xx : min(w, xx + 1)] -= grid_drop * 0.85

    # 2. 60% thêm bóng vở / chiếu sáng không đều (vignette / book gutter shadow)
    if rng.random() < 0.60:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xx /= max(1.0, float(w))
        yy /= max(1.0, float(h))
        mode = rng.choice(["left_gutter", "right_gutter", "diag_shadow", "vignette"])
        strength = rng.uniform(22.0, 68.0)
        if mode == "left_gutter":
            ramp = np.exp(-xx * rng.uniform(3.5, 6.5))
        elif mode == "right_gutter":
            ramp = np.exp(-(1.0 - xx) * rng.uniform(3.5, 6.5))
        elif mode == "diag_shadow":
            ramp = np.clip(0.6 * xx + 0.4 * yy, 0.0, 1.0)
        else:
            ramp = np.hypot(xx - 0.5, yy - 0.5) * 1.4
        out -= strength * ramp

    # 3. 28% thêm viền trang bên cạnh / vạch tối ở rìa patch
    if rng.random() < 0.28:
        side = rng.choice(["left", "right", "top"])
        bw = rng.randint(6, 22)
        dark_v = rng.uniform(40.0, 110.0)
        if side == "left":
            out[:, :bw] = np.minimum(out[:, :bw], dark_v + rng.uniform(0, 30))
        elif side == "right":
            out[:, w - bw :] = np.minimum(out[:, w - bw :], dark_v + rng.uniform(0, 30))
        else:
            out[:bw, :] = np.minimum(out[:bw, :], dark_v + rng.uniform(0, 30))

    # 4. 40% thêm vết bẩn bút bi vẽ bậy / nét gạch tay / vệt mực loang (ballpoint scribbles & doodles)
    if rng.random() < 0.40:
        n_scribbles = rng.randint(1, 3)
        pen_v = rng.uniform(55.0, 145.0)
        for _ in range(n_scribbles):
            kind = rng.choice(["wavy", "loop", "slash", "smudge"])
            if kind == "wavy":
                t = np.linspace(0.0, 1.0, rng.randint(18, 36))
                x0_s, x1_s = rng.uniform(0.05, 0.45) * w, rng.uniform(0.50, 0.95) * w
                y_base = rng.uniform(0.10, 0.90) * h
                amp = rng.uniform(4.0, 22.0)
                freq = rng.uniform(6.0, 18.0)
                pts = np.stack([x0_s + (x1_s - x0_s) * t, y_base + amp * np.sin(t * freq)], axis=1).astype(np.int32)
                pts[:, 0] = np.clip(pts[:, 0], 1, w - 2)
                pts[:, 1] = np.clip(pts[:, 1], 1, h - 2)
                cv2.polylines(out, [pts], False, pen_v, rng.choice([1, 2]), lineType=cv2.LINE_AA)
            elif kind == "loop":
                cx, cy = rng.randint(20, max(21, w - 20)), rng.randint(20, max(21, h - 20))
                ax1, ax2 = rng.randint(10, 38), rng.randint(6, 26)
                cv2.ellipse(out, (cx, cy), (ax1, ax2), rng.uniform(0, 180), 0, rng.randint(180, 360), pen_v, rng.choice([1, 2]), lineType=cv2.LINE_AA)
            elif kind == "slash":
                p1 = (rng.randint(4, w - 5), rng.randint(4, h - 5))
                p2 = (rng.randint(4, w - 5), rng.randint(4, h - 5))
                cv2.line(out, p1, p2, pen_v, rng.choice([1, 2]), lineType=cv2.LINE_AA)
            else:
                cx, cy = rng.randint(12, max(13, w - 12)), rng.randint(12, max(13, h - 12))
                rad = rng.randint(5, 16)
                mask_sm = np.zeros((h, w), dtype=np.float32)
                cv2.circle(mask_sm, (cx, cy), rad, rng.uniform(25.0, 65.0), -1)
                mask_sm = cv2.GaussianBlur(mask_sm, (11, 11), 3.0)
                out -= mask_sm

    # 5. 45% thêm vùng bóng tối sâu có biên rõ phủ đè lên chữ (bóng bàn tay, bóng gáy sách sâu, bóng góc)
    if rng.random() < 0.45:
        sh_mask = np.zeros((h, w), dtype=np.float32)
        sh_type = rng.choice(["half_band", "corner_tri", "hand_blob"])
        if sh_type == "half_band":
            if rng.random() < 0.5:
                cut = rng.randint(int(w * 0.25), int(w * 0.75))
                if rng.random() < 0.5:
                    sh_mask[:, :cut] = 1.0
                else:
                    sh_mask[:, cut:] = 1.0
            else:
                cut = rng.randint(int(h * 0.25), int(h * 0.75))
                if rng.random() < 0.5:
                    sh_mask[:cut, :] = 1.0
                else:
                    sh_mask[cut:, :] = 1.0
        elif sh_type == "corner_tri":
            tri = np.array(
                rng.choice([
                    [[0, 0], [rng.randint(w // 2, w), 0], [0, rng.randint(h // 2, h)]],
                    [[w, 0], [rng.randint(0, w // 2), 0], [w, rng.randint(h // 2, h)]],
                    [[0, h], [rng.randint(w // 2, w), h], [0, rng.randint(0, h // 2)]],
                    [[w, h], [rng.randint(0, w // 2), h], [w, rng.randint(0, h // 2)]],
                ]),
                dtype=np.int32,
            )
            cv2.fillConvexPoly(sh_mask, tri, 1.0)
        else:
            cx, cy = rng.randint(w // 4, 3 * w // 4), rng.randint(h // 4, 3 * h // 4)
            cv2.ellipse(
                sh_mask,
                (cx, cy),
                (rng.randint(w // 4, w // 2), rng.randint(h // 4, h // 2)),
                rng.uniform(0, 180),
                0,
                360,
                1.0,
                -1,
            )
        k_blur = rng.choice([11, 17, 25, 35])
        sh_mask = cv2.GaussianBlur(sh_mask, (k_blur, k_blur), 0)
        dark_factor = rng.uniform(0.32, 0.62)
        out = out * (1.0 - (1.0 - dark_factor) * sh_mask)

    # 6. 35% nhiễu cảm biến nhẹ
    if rng.random() < 0.35:
        noise = np.random.normal(0.0, rng.uniform(2.0, 6.5), size=out.shape).astype(np.float32)
        out += noise

    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _extract_real1_pairs(
    image_paths: List[str],
    prep: ImagePreprocessor,
    patch_size: int = 256,
    patches_per_image: int = 3,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    rng = random.Random(seed)
    xs, ys = [], []
    for fpath in image_paths:
        img = cv2.imread(fpath)
        if img is None:
            continue
        raw_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clean_bgr = prep.clean_handwriting_and_book_gutter(img)
        tgt_full = build_stroke_preserving_target(clean_bgr, prep)
        # Bảo toàn sắc độ các vùng hình ảnh minh họa thật (Hình 2.2, 3.1, 3.2, 3.3...)
        fig_mask = prep.compute_figure_protection_mask(clean_bgr)
        if float(fig_mask.max()) > 0.05:
            clean_gray = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            tgt_full = np.clip((1.0 - fig_mask) * tgt_full.astype(np.float32) + fig_mask * clean_gray, 0.0, 255.0).astype(np.uint8)

        h, w = raw_gray.shape[:2]
        # Scale về working size 768..960 khớp với inference của RestorationService
        target_max = rng.choice([768, 960])
        sc = float(target_max) / float(max(h, w))
        nw, nh = max(patch_size, int(round(w * sc))), max(patch_size, int(round(h * sc)))
        r_g = cv2.resize(raw_gray, (nw, nh), interpolation=cv2.INTER_AREA)
        t_g = cv2.resize(tgt_full, (nw, nh), interpolation=cv2.INTER_AREA)

        for pi in range(patches_per_image):
            if pi == 0:
                # Ưu tiên vùng biên / mép trang để học tẩy viền trang & bóng vở
                x0 = rng.choice([0, max(0, nw - patch_size)])
                y0 = rng.randint(0, max(0, nh - patch_size))
            else:
                x0 = rng.randint(0, max(0, nw - patch_size))
                y0 = rng.randint(0, max(0, nh - patch_size))
            in_p = r_g[y0 : y0 + patch_size, x0 : x0 + patch_size]
            tg_p = t_g[y0 : y0 + patch_size, x0 : x0 + patch_size]
            # 50% giữ ảnh camera gốc thật 100%, 50% bơm thêm ô ly/bóng vở/viền trang trên nền thật
            if rng.random() < 0.50:
                in_p = _inject_real_scan_degradations(in_p, rng)
            xs.append(in_p.astype(np.float32) / 255.0)
            ys.append(tg_p.astype(np.float32) / 255.0)

    X = torch.from_numpy(np.stack(xs, axis=0)).unsqueeze(1)
    Y = torch.from_numpy(np.stack(ys, axis=0)).unsqueeze(1)
    return X, Y


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Model #1 DocumentRestorationUNet v6 on real1 + real")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--patches-per-img", type=int, default=3)
    parser.add_argument("--run-name", type=str, default="01_Restoration_UNet_v6")
    parser.add_argument("--save-every-epoch", action="store_true")
    parser.add_argument("--ckpt", type=str, default=os.path.join(PROJECT_ROOT, "models", "restoration_best.pth"))
    args = parser.parse_args()

    torch.set_num_threads(min(8, os.cpu_count() or 4))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    model = DocumentRestorationUNet(in_channels=1, out_channels=1).to(device)
    n_params = count_parameters(model)
    print(f"=== Training Model #1: DocumentRestorationUNet v6 ({n_params:,} params = {n_params/1e6:.2f}M) on {device} ===", flush=True)

    if os.path.isfile(args.ckpt):
        backup = os.path.join(PROJECT_ROOT, "models", "restoration_v5_1_backup.pth")
        if not os.path.isfile(backup):
            shutil.copy2(args.ckpt, backup)
        raw_ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        sd = raw_ckpt["model_state_dict"] if isinstance(raw_ckpt, dict) and "model_state_dict" in raw_ckpt else raw_ckpt
        model.load_state_dict(sd, strict=False)
        print(f"Loaded pretrained weights from {args.ckpt}", flush=True)

    # Mở khóa phần Decoder cuối (`up1`, `dec1`, `out_conv`) để tinh chỉnh nhanh trên CPU mà vẫn giữ trọn kiến thức nền 18.23M
    for name, p in model.named_parameters():
        p.requires_grad = any(name.startswith(pref) for pref in ("up1", "dec1", "out_conv"))
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable decoder parameters: {sum(p.numel() for p in trainable):,} / {n_params:,}", flush=True)

    all_paths = sorted(glob.glob(os.path.join(PROJECT_ROOT, "real1", "*.jpg")) + glob.glob(os.path.join(PROJECT_ROOT, "real", "*.jpg")))
    rng = random.Random(20261123)
    rng.shuffle(all_paths)
    n_val = max(10, int(round(len(all_paths) * 0.20)))
    val_paths = all_paths[:n_val]
    tr_paths = all_paths[n_val:]
    print(f"Real camera dataset split: {len(tr_paths)} train pages / {len(val_paths)} unseen val pages.", flush=True)

    prep = ImagePreprocessor()
    X_tr, Y_tr = _extract_real1_pairs(tr_paths, prep, patch_size=256, patches_per_image=args.patches_per_img, seed=11)
    X_va, Y_va = _extract_real1_pairs(val_paths, prep, patch_size=256, patches_per_image=2, seed=22)
    print(f"Extracted patches: train={len(X_tr)}, val={len(X_va)} (256x256)", flush=True)

    tr_loader = DataLoader(TensorDataset(X_tr, Y_tr), batch_size=args.batch_size, shuffle=True)
    va_loader = DataLoader(TensorDataset(X_va, Y_va), batch_size=args.batch_size, shuffle=False)

    sobel_loss_fn = SobelLoss().to(device)
    ssim_loss_fn = SSIMLoss().to(device)
    stroke_loss_fn = AsymmetricStrokeDarkeningLoss().to(device)

    def _eval():
        model.eval()
        psnr_sum = ssim_sum = l1_sum = 0.0
        n_b = 0
        with torch.inference_mode():
            for bx, by in va_loader:
                bx, by = bx.to(device), by.to(device)
                pred = model(bx).clamp(0.0, 1.0)
                psnr_sum += float(calculate_psnr(pred, by))
                ssim_sum += float(1.0 - ssim_loss_fn(pred, by).item())
                l1_sum += float(F.l1_loss(pred, by).item())
                n_b += 1
        return psnr_sum / max(1, n_b), ssim_sum / max(1, n_b), l1_sum / max(1, n_b)

    base_psnr, base_ssim, base_l1 = _eval()
    print(f"  [Baseline v5.1] val_PSNR={base_psnr:.2f} dB | val_SSIM={base_ssim:.4f} | val_L1={base_l1:.4f}", flush=True)

    exporter = TrainingArtifactExporter(
        PROJECT_ROOT,
        args.run_name,
        args_dict={"arch": "DocumentRestorationUNet", "params": n_params, "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr, "train_patches": len(X_tr), "val_patches": len(X_va), "device": str(device)},
        save_every_epoch=args.save_every_epoch,
    )
    exporter.log_epoch(0, {"train_loss": "", "val_psnr_db": round(base_psnr, 2), "val_ssim": round(base_ssim, 4), "val_l1": round(base_l1, 4)})

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    best_psnr = base_psnr
    best_ssim = base_ssim
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss, n_seen = 0.0, 0
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            pred = model(bx)
            # Stroke-weighted Charbonnier L1 + Multi-Scale Sobel + SSIM + Stroke Preservation
            stroke_w = 1.0 + 3.0 * (by < 0.72).float()
            charb = torch.sqrt((pred - by) ** 2 + 1e-6)
            loss_l1 = (stroke_w * charb).mean()
            loss_edge = sobel_loss_fn(pred, by)
            loss_ssim = ssim_loss_fn(pred, by)
            loss_stroke = stroke_loss_fn(pred, by)
            loss = loss_l1 + 0.75 * loss_edge + 0.25 * loss_ssim + 0.25 * loss_stroke
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.5)
            opt.step()
            tot_loss += float(loss.item()) * bx.size(0)
            n_seen += bx.size(0)
        sched.step()

        va_psnr, va_ssim, va_l1 = _eval()
        tr_loss = round(tot_loss / max(1, n_seen), 4)
        print(
            f"  [UNet v6]     Ep {ep:02d}/{args.epochs} | loss={tr_loss:.4f} | "
            f"val_PSNR={va_psnr:.2f} dB | val_SSIM={va_ssim:.4f} | val_L1={va_l1:.4f}",
            flush=True,
        )
        exporter.log_epoch(
            ep,
            {"train_loss": tr_loss, "val_psnr_db": round(va_psnr, 2), "val_ssim": round(va_ssim, 4), "val_l1": round(va_l1, 4)},
            model=model,
        )
        if va_psnr > best_psnr or (va_psnr >= best_psnr - 0.05 and va_ssim > best_ssim):
            best_psnr = va_psnr
            best_ssim = va_ssim
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        n_vis = min(8, len(X_va))
        preds_v = model(X_va[:n_vis].to(device)).clamp(0.0, 1.0).cpu().numpy()
        gt_vis = [(Y_va[i, 0].numpy() * 255.0).astype(np.uint8) for i in range(n_vis)]
        pr_vis = [(preds_v[i, 0] * 255.0).astype(np.uint8) for i in range(n_vis)]
        exporter.save_visual_batch_comparison(gt_vis, [f"GT Clean #{i+1}" for i in range(n_vis)], [f"GT Clean #{i+1}" for i in range(n_vis)])
        # Overwrite val_batch0_pred.jpg with AI restored outputs
        exporter.save_visual_batch_comparison(pr_vis, [f"Restored #{i+1}" for i in range(n_vis)], [f"Restored #{i+1}" for i in range(n_vis)])
    exporter.plot_results_png(loss_keys=["train_loss", "val_l1"], metric_keys=["val_psnr_db", "val_ssim"])
    exporter.record_best_weight(args.ckpt)

    torch.save(
        {
            "arch": "DocumentRestorationUNet",
            "version": "v6.0-real1",
            "params": n_params,
            "metrics": {
                "baseline_psnr": round(base_psnr, 2),
                "baseline_ssim": round(base_ssim, 4),
                "val_psnr": round(best_psnr, 2),
                "val_ssim": round(best_ssim, 4),
            },
            "model_state_dict": best_state,
        },
        args.ckpt,
    )
    log_path = os.path.join(PROJECT_ROOT, "models", "unet_v6_real1_log.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "params": n_params,
                "baseline_psnr": round(base_psnr, 2),
                "baseline_ssim": round(base_ssim, 4),
                "val_psnr": round(best_psnr, 2),
                "val_ssim": round(best_ssim, 4),
                "elapsed_sec": round(time.time() - t0, 1),
            },
            f,
            indent=2,
        )
    print(
        f"✓ Saved {args.ckpt} ({n_params/1e6:.2f}M params) in {time.time() - t0:.1f}s | "
        f"PSNR {base_psnr:.2f} -> {best_psnr:.2f} dB | SSIM {base_ssim:.4f} -> {best_ssim:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
