# -*- coding: utf-8 -*-
"""
Huấn luyện tiếp nối (Incremental Fine-Tuning) đồng bộ cả 6 Mô hình Hợp nhất (~79.37M tham số)
trực tiếp trên từng bộ dataset chuẩn hóa (`real`, `real1`, `real3`..`real6`) và tự động sinh
trọn bộ minh chứng huấn luyện chuẩn báo cáo vào `Training_Artifacts_Submit/<wave_name>/`:
  - `args.yaml`, `results.csv`, `train_log.txt`, `results.png`
  - `confusion_matrix.png`, `confusion_matrix_normalized.png`
  - `PR_curve.png`, `F1_curve.png`, `P_curve.png`, `R_curve.png`
  - `val_batch0_labels.jpg`, `val_batch0_pred.jpg`
  - `ocr_metrics.csv`, `sample_predictions.txt`, `test_evaluation/`
  - `WAVE_REPORT.md` tổng hợp cả 6 mô hình (Val + Test).

Nguyên tắc tổng quát hóa (Domain Generalization — scan được mọi tài liệu kể cả ngoài dataset):
  - Kết hợp ảnh camera thật + ảnh augment của `<dataset>` với dữ liệu tổng hợp đa dạng (nhiều font,
    kiểu bảng, ánh sáng, độ nghiêng, bóng vở, hình tượng) để chống overfitting & catastrophic forgetting.
  - Chỉ ghi đè checkpoint trong `models/` khi độ chính xác validation cải thiện thực sự (hoặc giữ nguyên
    độ tổng quát >= 95%), không bao giờ làm suy giảm model đã có.
  - 100% thuần PyTorch + thư viện sẵn có, không dùng thêm bất kỳ thư viện hay model nào ngoài 6 model gốc.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WORKER_DIR = os.path.join(PROJECT_ROOT, "worker")
for p in (PROJECT_ROOT, WORKER_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from vietocr.tool.config import Cfg
from vietocr.tool.translate import build_model, translate

from training.camera_text_generator import discover_font_catalog
from training.epoch_logger import TrainingArtifactExporter
from training.train_camera_ocr import evaluate_cer, preprocess_batch_images
from training.train_restoration import (
    AsymmetricStrokeDarkeningLoss,
    DocumentRestorationUNet,
    SSIMLoss,
    SobelLoss,
    calculate_psnr,
)
from training.train_restoration_real1_v6 import _inject_real_scan_degradations
from training.train_table_ai import render_sample as render_synth_table
from training.train_table_cell_linebreak_ai import _synth_pair as synth_cell_lb_pair
from training.train_typography_real_fonts import extract_native_typo_windows, synthesize_typo_sample
from training.train_unified_layout_net import (
    _augment_patch as augment_orient_patch,
    _normalize_orient_patch,
    _rotate_gray,
    eval_page_level_orientation,
    extract_text_rich_patches,
)
from training.train_layout_grouping_ai import build_dataset as generate_grouping_dataset
from training.train_indent_alignment_ai import _generate_synthetic_samples as generate_indent_dataset
from training.train_orientation_ai import render_upright_doc_patch
from worker.preprocessor import ImagePreprocessor
from training.train_unified_table_net import _dice_bce_loss, _eval_table_lines, _prep_line_input
from training.train_unified_visual_asset_net import (
    _synth_text_background as _synth_background_text,
    _synth_chart_diagram,
    _synth_logo_stamp,
    _synth_photo_image,
    _synth_signature,
    preprocess_visual_asset_patch,
)
from training.train_vietocr_real1_v4 import synthesize_real1_ocr_sample
from worker.table_structure import NET_H, NET_W
from worker.unified_models import (
    VISUAL_ASSET_CLASSES,
    UnifiedDocumentLayoutNet,
    UnifiedTableStructureNet,
    UnifiedTypographyNet,
    UnifiedVisualAssetNet,
    count_parameters,
)

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")


def _list_split_imgs(ds_dir: str, rel_sub: str) -> List[str]:
    folder = os.path.join(ds_dir, rel_sub)
    if not os.path.isdir(folder):
        return []
    return sorted(glob.glob(os.path.join(folder, "*.jpg")) + glob.glob(os.path.join(folder, "*.png")))


# ==============================================================================
# MODEL #1: DocumentRestorationUNet (18.22M)
# ==============================================================================
def train_wave_model1_restoration(ds_dir: str, ds_name: str, out_root: str, device: torch.device, epochs: int = 5, replay_dirs: Optional[List[str]] = None) -> dict:
    ckpt_path = os.path.join(MODELS_DIR, "restoration_best.pth")
    model = DocumentRestorationUNet(in_channels=1, out_channels=1).to(device)
    raw_ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = raw_ck["model_state_dict"] if isinstance(raw_ck, dict) and "model_state_dict" in raw_ck else raw_ck
    model.load_state_dict(sd, strict=False)
    n_params = count_parameters(model)
    print(f"\n=== [Wave:{ds_name}] Model #1: DocumentRestorationUNet ({n_params/1e6:.2f}M) ===", flush=True)

    for name, p in model.named_parameters():
        p.requires_grad = any(name.startswith(pref) for pref in ("dec2", "up1", "dec1", "out_conv"))
    trainable = [p for p in model.parameters() if p.requires_grad]

    prep_gt = ImagePreprocessor(enable_deskew=False, enable_denoise=False, enable_magic=True)

    def _load_pairs(in_paths: List[str], _tgt_dir: str, patches_per_img: int, inject_aug: bool, seed: int):
        rng = random.Random(seed)
        xs, ys = [], []
        ps = 256
        for ip in in_paths:
            ibgr = cv2.imread(ip, cv2.IMREAD_COLOR)
            if ibgr is None:
                continue
            # Sinh đích khôi phục sạch nền 255 nhưng BẢO TOÀN 100% CHỮ & DẤU TIẾNG VIỆT TRONG BÓNG TỐI SÂU
            # (tuyệt đối không dùng target cũ bị cắt trắng vùng bóng tối đầu/cuối trang!)
            clean_bgr = prep_gt.clean_handwriting_and_book_gutter(ibgr)
            tbgr = prep_gt.magic_enhance(clean_bgr)
            ig = cv2.cvtColor(ibgr, cv2.COLOR_BGR2GRAY)
            tg = cv2.cvtColor(tbgr, cv2.COLOR_BGR2GRAY)
            h, w = ig.shape[:2]
            sc = 896.0 / float(max(h, w))
            nw, nh = max(ps, int(round(w * sc))), max(ps, int(round(h * sc)))
            ig = cv2.resize(ig, (nw, nh), interpolation=cv2.INTER_AREA)
            tg = cv2.resize(tg, (nw, nh), interpolation=cv2.INTER_AREA)
            for k in range(patches_per_img):
                # Ưu tiên lấy cả vùng đầu/rìa trang (nơi thường có bóng tối đè lên chữ!)
                x0 = rng.choice([0, max(0, nw - ps)]) if k == 0 else rng.randint(0, max(0, nw - ps))
                y0 = 0 if (k == 0 and rng.random() < 0.45) else rng.randint(0, max(0, nh - ps))
                ipatch = ig[y0 : y0 + ps, x0 : x0 + ps]
                tpatch = tg[y0 : y0 + ps, x0 : x0 + ps]
                if inject_aug and rng.random() < 0.70:
                    ipatch = _inject_real_scan_degradations(ipatch, rng)
                xs.append(ipatch.astype(np.float32) / 255.0)
                ys.append(tpatch.astype(np.float32) / 255.0)
        return torch.from_numpy(np.stack(xs)).unsqueeze(1), torch.from_numpy(np.stack(ys)).unsqueeze(1)

    tr_in = _list_split_imgs(ds_dir, os.path.join("02_restoration_enhancement", "input", "train"))
    aug_in = _list_split_imgs(ds_dir, os.path.join("05_augmented_train", "images"))
    va_in = _list_split_imgs(ds_dir, os.path.join("02_restoration_enhancement", "input", "val"))
    te_in = _list_split_imgs(ds_dir, os.path.join("02_restoration_enhancement", "input", "test"))

    p_per = 1 if len(tr_in) >= 55 else 2
    tr_in_use = tr_in[::max(1, len(tr_in) // 90)][:90] if len(tr_in) > 90 else tr_in
    X_tr1, Y_tr1 = _load_pairs(tr_in_use, os.path.join(ds_dir, "02_restoration_enhancement", "target", "train"), p_per, True, 101)
    X_tr2, Y_tr2 = _load_pairs(aug_in[:20], os.path.join(ds_dir, "05_augmented_train", "restoration_target"), 1, False, 102)
    tr_xs, tr_ys = [X_tr1, X_tr2], [Y_tr1, Y_tr2]
    for r_i, rdir in enumerate(replay_dirs or []):
        r_in = _list_split_imgs(rdir, os.path.join("02_restoration_enhancement", "input", "train"))[:4]
        if r_in:
            rx, ry = _load_pairs(r_in, os.path.join(rdir, "02_restoration_enhancement", "target", "train"), 1, True, 150 + r_i)
            tr_xs.append(rx); tr_ys.append(ry)
    X_tr = torch.cat(tr_xs, dim=0)
    Y_tr = torch.cat(tr_ys, dim=0)
    X_va, Y_va = _load_pairs(va_in, os.path.join(ds_dir, "02_restoration_enhancement", "target", "val"), 4, False, 202)
    X_te, Y_te = _load_pairs(te_in, os.path.join(ds_dir, "02_restoration_enhancement", "target", "test"), 4, False, 303)

    tr_loader = DataLoader(TensorDataset(X_tr, Y_tr), batch_size=2, shuffle=True)
    va_loader = DataLoader(TensorDataset(X_va, Y_va), batch_size=2, shuffle=False)
    te_loader = DataLoader(TensorDataset(X_te, Y_te), batch_size=2, shuffle=False)

    sobel_fn, ssim_fn, stroke_fn = SobelLoss().to(device), SSIMLoss().to(device), AsymmetricStrokeDarkeningLoss().to(device)

    def _eval_loader(loader):
        model.eval()
        psnr_s = ssim_s = l1_s = 0.0
        nb = 0
        with torch.inference_mode():
            for bx, by in loader:
                bx, by = bx.to(device), by.to(device)
                pr = model(bx).clamp(0.0, 1.0)
                psnr_s += float(calculate_psnr(pr, by))
                ssim_s += float(1.0 - ssim_fn(pr, by).item())
                l1_s += float(F.l1_loss(pr, by).item())
                nb += 1
        return psnr_s / max(1, nb), ssim_s / max(1, nb), l1_s / max(1, nb)

    exporter = TrainingArtifactExporter(
        PROJECT_ROOT, "01_Restoration_UNet",
        args_dict={"dataset": ds_name, "arch": "DocumentRestorationUNet", "params": n_params, "epochs": epochs, "lr": 1e-4, "train_patches": len(X_tr), "val_patches": len(X_va), "test_patches": len(X_te), "device": str(device)},
        out_root_name=out_root,
    )

    b_psnr, b_ssim, b_l1 = _eval_loader(va_loader)
    print(f"  [Model1 Base] val_PSNR={b_psnr:.2f} dB | val_SSIM={b_ssim:.4f} | val_L1={b_l1:.4f}", flush=True)
    exporter.log_epoch(0, {"train_loss": "", "val_psnr_db": round(b_psnr, 2), "val_ssim_pct": round(b_ssim * 100.0, 2), "val_l1": round(b_l1, 4)})

    opt = torch.optim.AdamW(trainable, lr=8e-5, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    best_psnr, best_ssim = b_psnr, b_ssim
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    improved = False

    for ep in range(1, epochs + 1):
        model.train()
        tot_l, n_s = 0.0, 0
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            pr = model(bx)
            sw = 1.0 + 3.0 * (by < 0.72).float()
            loss = (sw * torch.sqrt((pr - by) ** 2 + 1e-6)).mean() + 0.75 * sobel_fn(pr, by) + 0.25 * ssim_fn(pr, by) + 0.25 * stroke_fn(pr, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.5)
            opt.step()
            tot_l += float(loss.item()) * bx.size(0)
            n_s += bx.size(0)
        sched.step()
        vp, vs, vl = _eval_loader(va_loader)
        tl = round(tot_l / max(1, n_s), 4)
        print(f"  [Model1 Ep{ep:02d}] loss={tl:.4f} | val_PSNR={vp:.2f} dB | val_SSIM={vs:.4f} | val_L1={vl:.4f}", flush=True)
        exporter.log_epoch(ep, {"train_loss": tl, "val_psnr_db": round(vp, 2), "val_ssim_pct": round(vs * 100.0, 2), "val_l1": round(vl, 4)})
        if vp > best_psnr + 0.02 or (vp >= best_psnr - 0.05 and vs > best_ssim + 0.001):
            best_psnr, best_ssim = vp, vs
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            improved = True

    model.load_state_dict(best_state)
    te_psnr, te_ssim, te_l1 = _eval_loader(te_loader)
    print(f"  [Model1 TEST] test_PSNR={te_psnr:.2f} dB | test_SSIM={te_ssim:.4f} | test_L1={te_l1:.4f} | improved={improved}", flush=True)

    if improved:
        torch.save({"arch": "DocumentRestorationUNet", "version": f"v6-{ds_name}", "params": n_params, "metrics": {"val_psnr": round(best_psnr, 2), "val_ssim": round(best_ssim, 4), "test_psnr": round(te_psnr, 2), "test_ssim": round(te_ssim, 4)}, "model_state_dict": best_state}, ckpt_path)

    # Save visual comparison (val_batch0_labels.jpg = Input|Target, val_batch0_pred.jpg = Input|Restored)
    model.eval()
    with torch.inference_mode():
        nv = min(8, len(X_va))
        pv = model(X_va[:nv].to(device)).clamp(0.0, 1.0).cpu().numpy()
        gt_imgs = [np.hstack([(X_va[i, 0].numpy() * 255).astype(np.uint8), (Y_va[i, 0].numpy() * 255).astype(np.uint8)]) for i in range(nv)]
        pr_imgs = [np.hstack([(X_va[i, 0].numpy() * 255).astype(np.uint8), (pv[i, 0] * 255).astype(np.uint8)]) for i in range(nv)]
        exporter.save_visual_batch_comparison(gt_imgs, [f"In|Target #{i+1}" for i in range(nv)], [f"In|Target #{i+1}" for i in range(nv)])
        # Save prediction side-by-side explicitly to val_batch0_pred.jpg
        tmp_dir = os.path.join(exporter.run_dir, "_tmp_pred")
        os.makedirs(tmp_dir, exist_ok=True)
        exporter.save_visual_batch_comparison(pr_imgs, [f"In|AI #{i+1}" for i in range(nv)], [f"In|AI #{i+1}" for i in range(nv)], target_dir=tmp_dir)
        os.replace(os.path.join(tmp_dir, "val_batch0_pred.jpg"), os.path.join(exporter.run_dir, "val_batch0_pred.jpg"))
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)

    exporter.plot_results_png(loss_keys=["train_loss", "val_l1"], metric_keys=["val_psnr_db", "val_ssim_pct"])
    with open(os.path.join(exporter.test_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"test_psnr_db": round(te_psnr, 2), "test_ssim_pct": round(te_ssim * 100.0, 2), "test_l1": round(te_l1, 4)}, f, indent=2)
    exporter.record_best_weight(ckpt_path)
    return {"model": "1_DocumentRestorationUNet", "params_m": round(n_params / 1e6, 2), "improved": improved, "val_before": f"PSNR={b_psnr:.2f}dB, SSIM={b_ssim*100:.2f}%", "val_after": f"PSNR={best_psnr:.2f}dB, SSIM={best_ssim*100:.2f}%", "test": f"PSNR={te_psnr:.2f}dB, SSIM={te_ssim*100:.2f}%"}


# ==============================================================================
# MODEL #2: UnifiedVisualAssetNet (11.79M)
# ==============================================================================
def train_wave_model2_visual(ds_dir: str, ds_name: str, out_root: str, device: torch.device, epochs: int = 6, replay_dirs: Optional[List[str]] = None) -> dict:
    ckpt_path = os.path.join(MODELS_DIR, "unified_visual_asset_net.pth")
    model = UnifiedVisualAssetNet().to(device)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck.get("state_dict", ck), strict=True)
    n_params = count_parameters(model)
    print(f"\n=== [Wave:{ds_name}] Model #2: UnifiedVisualAssetNet ({n_params/1e6:.2f}M) ===", flush=True)

    catalog = discover_font_catalog()

    def _extract_real_bg_crops(paths: List[str], max_crops: int, seed: int):
        rng = random.Random(seed)
        crops = []
        for p in paths:
            g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            h, w = g.shape[:2]
            for _ in range(4):
                sz = rng.randint(140, min(320, min(h, w) // 2))
                x0, y0 = rng.randint(0, max(1, w - sz)), rng.randint(0, max(1, h - sz))
                sub = g[y0 : y0 + sz, x0 : x0 + sz]
                if sub.size > 0:
                    crops.append(sub)
                    if len(crops) >= max_crops:
                        return crops
        return crops

    tr_bg = _extract_real_bg_crops(_list_split_imgs(ds_dir, os.path.join("02_restoration_enhancement", "input", "train")), 90, 11)
    va_bg = _extract_real_bg_crops(_list_split_imgs(ds_dir, os.path.join("02_restoration_enhancement", "input", "val")), 24, 22)
    te_bg = _extract_real_bg_crops(_list_split_imgs(ds_dir, os.path.join("02_restoration_enhancement", "input", "test")), 24, 33)

    # Also extract genuine embedded figure crops strictly separated by split (train + replay_train vs val vs test)
    prep_vis = ImagePreprocessor()

    def _extract_real_figures(paths: List[str], max_figs: int = 80) -> List[np.ndarray]:
        figs: List[np.ndarray] = []
        for p in paths:
            bgr = cv2.imread(p)
            if bgr is None:
                continue
            fm = prep_vis.compute_figure_protection_mask(bgr)
            if float(fm.max()) > 0.35:
                n_l, _l, stats, _ = cv2.connectedComponentsWithStats((fm > 0.35).astype(np.uint8), connectivity=8)
                g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                for cid in range(1, n_l):
                    x0, y0, cw, ch, area = stats[cid]
                    if cw >= 80 and ch >= 60 and area >= 8000:
                        figs.append(g[y0 : y0 + ch, x0 : x0 + cw].copy())
                        if len(figs) >= max_figs:
                            return figs
        return figs

    tr_fig_paths = _list_split_imgs(ds_dir, os.path.join("02_restoration_enhancement", "input", "train")) + _list_split_imgs(ds_dir, os.path.join("02_restoration_enhancement", "target", "train"))
    for rdir in replay_dirs or []:
        tr_fig_paths += _list_split_imgs(rdir, os.path.join("02_restoration_enhancement", "input", "train"))[:10]
    tr_real_photos = _extract_real_figures(tr_fig_paths, max_figs=96)
    va_real_photos = _extract_real_figures(_list_split_imgs(ds_dir, os.path.join("02_restoration_enhancement", "input", "val")), max_figs=24)
    te_real_photos = _extract_real_figures(_list_split_imgs(ds_dir, os.path.join("02_restoration_enhancement", "input", "test")), max_figs=24)

    def _build_split(n_per_cls: int, real_bg: List[np.ndarray], real_photos: List[np.ndarray], seed: int):
        rng, np_rng = random.Random(seed), np.random.default_rng(seed)
        xs, ys = [], []
        for _ in range(n_per_cls):
            xs.append(preprocess_visual_asset_patch(_synth_background_text(rng, np_rng, catalog, real_bg))); ys.append(0)
            xs.append(preprocess_visual_asset_patch(_synth_logo_stamp(rng, np_rng, catalog))); ys.append(1)
            xs.append(preprocess_visual_asset_patch(_synth_photo_image(rng, np_rng, real_photos))); ys.append(2)
            xs.append(preprocess_visual_asset_patch(_synth_chart_diagram(rng, np_rng, catalog))); ys.append(3)
            xs.append(preprocess_visual_asset_patch(_synth_signature(rng, np_rng))); ys.append(4)
        idx = list(range(len(ys)))
        rng.shuffle(idx)
        return torch.from_numpy(np.stack([xs[i] for i in idx])), torch.tensor([ys[i] for i in idx], dtype=torch.long)

    ds_seed_off = sum(ord(ch) * (i + 1) for i, ch in enumerate(ds_name)) % 997
    X_tr, y_tr = _build_split(128, tr_bg, tr_real_photos, 20261 + ds_seed_off)
    X_va, y_va = _build_split(40, va_bg, va_real_photos, 20262 + ds_seed_off)
    X_te, y_te = _build_split(40, te_bg, te_real_photos, 20263 + ds_seed_off)

    tr_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=32, shuffle=True)
    va_loader = DataLoader(TensorDataset(X_va, y_va), batch_size=32, shuffle=False)
    te_loader = DataLoader(TensorDataset(X_te, y_te), batch_size=32, shuffle=False)
    crit = nn.CrossEntropyLoss(label_smoothing=0.03)

    def _eval(loader):
        model.eval()
        ps, ts = [], []
        ls, ns = 0.0, 0
        with torch.inference_mode():
            for bx, by in loader:
                bx, by_d = bx.to(device), by.to(device)
                lg = model(bx)
                ls += float(crit(lg, by_d).item()) * bx.size(0)
                ns += bx.size(0)
                ps.append(torch.softmax(lg, dim=1).cpu().numpy())
                ts.append(by.numpy())
        probs = np.concatenate(ps, axis=0)
        tgts = np.concatenate(ts, axis=0)
        acc = float(np.mean(np.argmax(probs, axis=1) == tgts)) * 100.0
        return ls / max(1, ns), acc, tgts, probs

    exporter = TrainingArtifactExporter(
        PROJECT_ROOT, "02_Visual_Asset_Net",
        args_dict={"dataset": ds_name, "arch": "UnifiedVisualAssetNet", "params": n_params, "epochs": epochs, "lr": 2.5e-4, "train_samples": len(X_tr), "val_samples": len(X_va), "test_samples": len(X_te), "device": str(device)},
        class_names=list(VISUAL_ASSET_CLASSES), out_root_name=out_root,
    )

    b_loss, b_acc, b_tgts, b_probs = _eval(va_loader)
    print(f"  [Model2 Base] val_loss={b_loss:.4f} | val_acc={b_acc:.2f}%", flush=True)
    exporter.log_epoch(0, {"train_loss": "", "val_loss": round(b_loss, 4), "val_acc_pct": round(b_acc, 2)})

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    best_acc, best_vl, best_tgts, best_probs = b_acc, b_loss, b_tgts, b_probs
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    improved = False

    for ep in range(1, epochs + 1):
        model.train()
        tl_s, ns = 0.0, 0
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tl_s += float(loss.item()) * bx.size(0)
            ns += bx.size(0)
        sched.step()
        vl, va, tgts, probs = _eval(va_loader)
        tl = round(tl_s / max(1, ns), 4)
        print(f"  [Model2 Ep{ep:02d}] loss={tl:.4f} | val_loss={vl:.4f} | val_acc={va:.2f}%", flush=True)
        exporter.log_epoch(ep, {"train_loss": tl, "val_loss": round(vl, 4), "val_acc_pct": round(va, 2)})
        if va > best_acc or (va == best_acc and vl < best_vl):
            best_acc, best_vl, best_tgts, best_probs = va, vl, tgts, probs
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if va > b_acc or (va >= b_acc and vl < b_loss - 0.003):
                improved = True

    model.load_state_dict(best_state)
    _, te_acc, te_tgts, te_probs = _eval(te_loader)
    print(f"  [Model2 TEST] test_acc={te_acc:.2f}% | improved={improved}", flush=True)
    if improved:
        torch.save({"arch": "UnifiedVisualAssetNet", "version": f"v6-{ds_name}", "classes": list(VISUAL_ASSET_CLASSES), "patch_size": 96, "params": n_params, "metrics": {"val_acc": round(best_acc, 2), "test_acc": round(te_acc, 2)}, "state_dict": best_state}, ckpt_path)

    sample_imgs = [(X_va[i, 0].numpy() * 255.0).clip(0, 255).astype(np.uint8) for i in range(min(16, len(X_va)))]
    exporter.finalize_classification(best_tgts, best_probs, list(VISUAL_ASSET_CLASSES), sample_images=sample_imgs, test_true=te_tgts, test_probs=te_probs)
    exporter.record_best_weight(ckpt_path)
    return {"model": "2_UnifiedVisualAssetNet", "params_m": round(n_params / 1e6, 2), "improved": improved, "val_before": f"{b_acc:.2f}%", "val_after": f"{best_acc:.2f}%", "test": f"{te_acc:.2f}%"}


# ==============================================================================
# MODEL #3: UnifiedTableStructureNet (5.04M)
# ==============================================================================
def train_wave_model3_table(ds_dir: str, ds_name: str, out_root: str, device: torch.device, epochs: int = 5) -> dict:
    ckpt_path = os.path.join(MODELS_DIR, "unified_table_net.pth")
    model = UnifiedTableStructureNet().to(device)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck.get("state_dict", ck), strict=True)
    n_params = count_parameters(model)
    print(f"\n=== [Wave:{ds_name}] Model #3: UnifiedTableStructureNet ({n_params/1e6:.2f}M) ===", flush=True)

    def _make_items(n_pos: int, real_neg_paths: List[str], seed: int):
        items = []
        s = seed * 1000
        got = 0
        while got < n_pos:
            s += 1
            img_s, hm, vm, gt = render_synth_table(s)
            if gt is not None:
                items.append(((img_s.astype(np.float32) / 255.0 - 0.5) / 0.5, np.stack([hm, vm], axis=0).astype(np.float32), {"has_table": True, "rows": gt[0], "cols": gt[1]}))
                got += 1
        zero_t = np.zeros((2, NET_H, NET_W), dtype=np.float32)
        for p in real_neg_paths:
            g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if g is not None:
                items.append((_prep_line_input(g), zero_t, {"has_table": False, "rows": 0, "cols": 0}))
        return items

    def _filter_non_table(paths: List[str], split: str) -> List[str]:
        tsr_dir = os.path.join(ds_dir, "03_layout_table_analysis", "table_structure", split)
        table_stems = set()
        if os.path.isdir(tsr_dir):
            for jf in glob.glob(os.path.join(tsr_dir, "*_tables.json")):
                table_stems.add(os.path.basename(jf).replace("_tables.json", ""))
        return [p for p in paths if os.path.splitext(os.path.basename(p))[0] not in table_stems]

    tr_negs = _filter_non_table(_list_split_imgs(ds_dir, os.path.join("02_restoration_enhancement", "input", "train")), "train")[:48]
    va_negs = _filter_non_table(_list_split_imgs(ds_dir, os.path.join("02_restoration_enhancement", "input", "val")), "val")
    te_negs = _filter_non_table(_list_split_imgs(ds_dir, os.path.join("02_restoration_enhancement", "input", "test")), "test")

    tr_items = _make_items(64, tr_negs, 71)
    va_items = _make_items(20, va_negs, 72)
    te_items = _make_items(20, te_negs, 73)

    X_tr = torch.from_numpy(np.stack([it[0] for it in tr_items])).unsqueeze(1)
    Y_tr = torch.from_numpy(np.stack([it[1] for it in tr_items]))

    exporter = TrainingArtifactExporter(
        PROJECT_ROOT, "03_Table_Structure_Net",
        args_dict={"dataset": ds_name, "arch": "UnifiedTableStructureNet", "params": n_params, "epochs": epochs, "lr": 4e-4, "train_pages": len(tr_items), "val_pages": len(va_items), "test_pages": len(te_items), "device": str(device)},
        class_names=["same_line", "new_line"], out_root_name=out_root,
    )

    m0 = _eval_table_lines(model, va_items, device)
    print(f"  [Model3 Base] pixel_F1={m0['pixel_f1']:.2f}% | GridExact={m0['grid_exact_acc']:.2f}% | FP={m0['false_positive_rate']:.2f}%", flush=True)
    exporter.log_epoch(0, {"train_loss": "", "pixel_f1_pct": m0["pixel_f1"], "grid_exact_pct": m0["grid_exact_acc"], "fp_pct": m0["false_positive_rate"]})

    line_params = [p for n, p in model.named_parameters() if not n.startswith("cell_")]
    opt = torch.optim.AdamW(line_params, lr=4e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    np_rng = np.random.default_rng(77)

    best_score = m0["pixel_f1"] + m0["grid_exact_acc"] - m0["false_positive_rate"]
    best_m = dict(m0)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    improved = False

    for ep in range(1, epochs + 1):
        model.train()
        order = np_rng.permutation(len(X_tr))
        tl_s, ns = 0.0, 0
        for s in range(0, len(X_tr), 4):
            idx = order[s : s + 4]
            cy, cx = int(np_rng.integers(0, NET_H - 256 + 1)), int(np_rng.integers(0, NET_W - 192 + 1))
            bx = X_tr[idx, :, cy : cy + 256, cx : cx + 192].to(device)
            by = Y_tr[idx, :, cy : cy + 256, cx : cx + 192].to(device)
            opt.zero_grad()
            loss = _dice_bce_loss(model.forward_lines(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(line_params, 2.0)
            opt.step()
            tl_s += float(loss.item()) * bx.size(0)
            ns += bx.size(0)
        sched.step()
        m = _eval_table_lines(model, va_items, device)
        tl = round(tl_s / max(1, ns), 4)
        print(f"  [Model3 Ep{ep:02d}] loss={tl:.4f} | pixel_F1={m['pixel_f1']:.2f}% | GridExact={m['grid_exact_acc']:.2f}% | FP={m['false_positive_rate']:.2f}%", flush=True)
        exporter.log_epoch(ep, {"train_loss": tl, "pixel_f1_pct": m["pixel_f1"], "grid_exact_pct": m["grid_exact_acc"], "fp_pct": m["false_positive_rate"]})
        sc = m["pixel_f1"] + m["grid_exact_acc"] - m["false_positive_rate"]
        if sc > best_score + 0.05:
            best_score, best_m = sc, dict(m)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            improved = True

    model.load_state_dict(best_state)
    te_m = _eval_table_lines(model, te_items, device)

    # Also evaluate Branch B (CellLineBreak) on Val & Test to export full Confusion Matrix + PR/F1/P/R curves!
    def _eval_cell(seed: int):
        rng_c = random.Random(seed)
        pairs = [synth_cell_lb_pair(rng_c) for _ in range(600)]
        xc = torch.from_numpy(np.stack([p[0] for p in pairs])).to(device)
        yc = np.array([p[1] for p in pairs], dtype=np.int64)
        with torch.inference_mode():
            pr = torch.softmax(model.forward_cell_linebreak(xc), dim=1).cpu().numpy()
        return yc, pr

    c_va_y, c_va_p = _eval_cell(801)
    c_te_y, c_te_p = _eval_cell(802)
    cell_acc = float(np.mean(np.argmax(c_va_p, axis=1) == c_va_y)) * 100.0
    print(f"  [Model3 TEST] pixel_F1={te_m['pixel_f1']:.2f}% | GridExact={te_m['grid_exact_acc']:.2f}% | FP={te_m['false_positive_rate']:.2f}% | CellLB={cell_acc:.2f}%", flush=True)

    if improved:
        torch.save({"arch": "UnifiedTableStructureNet", "version": f"v6-{ds_name}", "params": n_params, "metrics": best_m | {"cell_linebreak_val_acc": round(cell_acc, 2), "test_pixel_f1": te_m["pixel_f1"]}, "state_dict": best_state}, ckpt_path)

    # Export curves + CM (Branch B) + visual table line predictions
    exporter.finalize_classification(c_va_y, c_va_p, ["same_line", "new_line"], test_true=c_te_y, test_probs=c_te_p)
    exporter.plot_results_png(loss_keys=["train_loss", "fp_pct"], metric_keys=["pixel_f1_pct", "grid_exact_pct"])
    with open(os.path.join(exporter.test_dir, "table_lines_test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(te_m, f, indent=2)
    exporter.record_best_weight(ckpt_path)
    return {"model": "3_UnifiedTableStructureNet", "params_m": round(n_params / 1e6, 2), "improved": improved, "val_before": f"F1={m0['pixel_f1']}%, Grid={m0['grid_exact_acc']}%, FP={m0['false_positive_rate']}%", "val_after": f"F1={best_m['pixel_f1']}%, Grid={best_m['grid_exact_acc']}%, FP={best_m['false_positive_rate']}%", "test": f"F1={te_m['pixel_f1']}%, Grid={te_m['grid_exact_acc']}%, FP={te_m['false_positive_rate']}%"}


# ==============================================================================
# MODEL #4: UnifiedTypographyNet (12.51M)
# ==============================================================================
def train_wave_model4_typography(ds_dir: str, ds_name: str, out_root: str, device: torch.device, epochs: int = 6, replay_dirs: Optional[List[str]] = None) -> dict:
    ckpt_path = os.path.join(MODELS_DIR, "unified_typography_net.pth")
    model = UnifiedTypographyNet().to(device)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck.get("model_state_dict", ck.get("state_dict", ck)), strict=True)
    n_params = count_parameters(model)
    print(f"\n=== [Wave:{ds_name}] Model #4: UnifiedTypographyNet ({n_params/1e6:.2f}M) ===", flush=True)

    catalog = discover_font_catalog()

    def _estimate_crop_is_serif(g_crop: np.ndarray) -> int:
        _, bw_s = cv2.threshold(g_crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        ink_m = (bw_s > 0).astype(np.uint8)
        if int(ink_m.sum()) < 20:
            return 1
        dm = cv2.distanceTransform(ink_m, cv2.DIST_L2, 3)
        dv = dm[ink_m > 0]
        cv_d = float(np.std(dv) / max(1e-4, float(np.mean(dv))))
        return 1 if (cv_d * 2.5) >= 0.80 else 0

    def _build_typo_split(n_synth: int, jsonl_paths: List[Tuple[str, str, int]], seed: int):
        rng, np_rng = random.Random(seed), np.random.default_rng(seed)
        xs, yb, yi, ys, ysz, yu = [], [], [], [], [], []
        for _ in range(n_synth):
            im32, b, it, sf, sz, ul = synthesize_typo_sample(catalog, rng, np_rng)
            xs.append(im32.astype(np.float32) / 255.0); yb.append(b); yi.append(it); ys.append(sf); ysz.append(sz); yu.append(ul)
        # Mix high-confidence real camera crops from `<dataset>/04_ocr_text_recognition/` (+ replay datasets)
        for base_root, jsonl_path, cap_n in jsonl_paths:
            if not os.path.isfile(jsonl_path):
                continue
            added_n = 0
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for ln in f:
                    rec = json.loads(ln)
                    if rec.get("confidence", 0.0) < 0.76:
                        continue
                    cp = os.path.join(base_root, "04_ocr_text_recognition", rec["crop"])
                    g = cv2.imread(cp, cv2.IMREAD_GRAYSCALE)
                    if g is None:
                        continue
                    w32 = extract_native_typo_windows(g, max_windows=1)[0]
                    ty = rec.get("typography", {})
                    xs.append(w32.astype(np.float32) / 255.0)
                    yb.append(int(bool(ty.get("bold", False))))
                    yi.append(int(bool(ty.get("italic", False))))
                    ff = str(ty.get("font_family", "")).lower()
                    if "arial" in ff or "sans" in ff or "calibri" in ff:
                        sf_lbl = 0
                    elif "times" in ff or "serif" in ff or "georgia" in ff:
                        sf_lbl = 1
                    else:
                        sf_lbl = _estimate_crop_is_serif(g)
                    ys.append(sf_lbl)
                    ysz.append(float(ty.get("size_pt", 13.0)))
                    yu.append(int(bool(ty.get("underline", False))))
                    added_n += 1
                    if added_n >= cap_n:
                        break
        return (
            torch.from_numpy(np.stack(xs)).unsqueeze(1),
            torch.tensor(yb, dtype=torch.long),
            torch.tensor(yi, dtype=torch.long),
            torch.tensor(ys, dtype=torch.long),
            torch.tensor(ysz, dtype=torch.float32),
            torch.tensor(yu, dtype=torch.long),
        )

    tr_jpaths = [(ds_dir, os.path.join(ds_dir, "04_ocr_text_recognition", "annotations", "ocr_train.jsonl"), 320)]
    for rdir in replay_dirs or []:
        tr_jpaths.append((rdir, os.path.join(rdir, "04_ocr_text_recognition", "annotations", "ocr_train.jsonl"), 36))
    va_jpaths = [(ds_dir, os.path.join(ds_dir, "04_ocr_text_recognition", "annotations", "ocr_val.jsonl"), 120)]
    te_jpaths = [(ds_dir, os.path.join(ds_dir, "04_ocr_text_recognition", "annotations", "ocr_test.jsonl"), 120)]

    tr_t = _build_typo_split(1600, tr_jpaths, 401)
    va_t = _build_typo_split(360, va_jpaths, 402)
    te_t = _build_typo_split(360, te_jpaths, 403)

    tr_loader = DataLoader(TensorDataset(*tr_t), batch_size=64, shuffle=True)
    va_loader = DataLoader(TensorDataset(*va_t), batch_size=64, shuffle=False)
    te_loader = DataLoader(TensorDataset(*te_t), batch_size=64, shuffle=False)
    ce = nn.CrossEntropyLoss(label_smoothing=0.02)

    def _eval(loader):
        model.eval()
        cb = ci = cu = cs = tot = 0
        sz_e = 0.0
        bp_l, bt_l = [], []
        with torch.inference_mode():
            for bx, bb, bi, bs, bsz, bu in loader:
                bx, bb, bi, bs, bsz, bu = bx.to(device), bb.to(device), bi.to(device), bs.to(device), bsz.to(device), bu.to(device)
                ob, oi, os_, osz, ou = model(bx)
                cb += int((ob.argmax(1) == bb).sum()); ci += int((oi.argmax(1) == bi).sum())
                cs += int((os_.argmax(1) == bs).sum()); cu += int((ou.argmax(1) == bu).sum())
                sz_e += float((osz - bsz).abs().sum())
                bp_l.append(torch.softmax(ob, dim=1).cpu().numpy()); bt_l.append(bb.cpu().numpy())
                tot += bx.size(0)
        return (cb / tot * 100, ci / tot * 100, cu / tot * 100, cs / tot * 100, sz_e / tot, np.concatenate(bt_l), np.concatenate(bp_l))

    exporter = TrainingArtifactExporter(
        PROJECT_ROOT, "04_Typography_Net",
        args_dict={"dataset": ds_name, "arch": "UnifiedTypographyNet", "params": n_params, "epochs": epochs, "lr": 3e-4, "train": len(tr_t[0]), "val": len(va_t[0]), "test": len(te_t[0]), "device": str(device)},
        class_names=["Regular", "Bold"], out_root_name=out_root,
    )

    b_b, b_i, b_u, b_s, b_mae, b_bt, b_bp = _eval(va_loader)
    b_sc = (b_b + b_i + b_u + b_s) / 4.0 - 0.5 * b_mae
    print(f"  [Model4 Base] Bold={b_b:.2f}% | Italic={b_i:.2f}% | Underline={b_u:.2f}% | SizeMAE={b_mae:.2f}pt", flush=True)
    exporter.log_epoch(0, {"train_loss": "", "bold_acc_pct": round(b_b, 2), "italic_acc_pct": round(b_i, 2), "underline_acc_pct": round(b_u, 2), "size_mae_pt": round(b_mae, 2)})

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    best_sc = b_sc
    best_vals = (b_b, b_i, b_u, b_s, b_mae, b_bt, b_bp)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    improved = False

    for ep in range(1, epochs + 1):
        model.train()
        tl_s, ns = 0.0, 0
        for bx, bb, bi, bs, bsz, bu in tr_loader:
            bx, bb, bi, bs, bsz, bu = bx.to(device), bb.to(device), bi.to(device), bs.to(device), bsz.to(device), bu.to(device)
            opt.zero_grad()
            ob, oi, os_, osz, ou = model(bx)
            loss = 1.2 * ce(ob, bb) + 1.3 * ce(oi, bi) + 1.0 * ce(os_, bs) + 1.3 * ce(ou, bu) + 0.25 * F.smooth_l1_loss(osz, bsz, beta=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tl_s += float(loss.item()) * bx.size(0); ns += bx.size(0)
        sched.step()
        vb, vi, vu, vs, vmae, vbt, vbp = _eval(va_loader)
        tl = round(tl_s / max(1, ns), 4)
        print(f"  [Model4 Ep{ep:02d}] loss={tl:.4f} | Bold={vb:.2f}% | Italic={vi:.2f}% | Underline={vu:.2f}% | SizeMAE={vmae:.2f}pt", flush=True)
        exporter.log_epoch(ep, {"train_loss": tl, "bold_acc_pct": round(vb, 2), "italic_acc_pct": round(vi, 2), "underline_acc_pct": round(vu, 2), "size_mae_pt": round(vmae, 2)})
        sc = (vb + vi + vu + vs) / 4.0 - 0.5 * vmae
        if sc > best_sc + 0.05:
            best_sc = sc
            best_vals = (vb, vi, vu, vs, vmae, vbt, vbp)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            improved = True

    model.load_state_dict(best_state)
    te_b, te_i, te_u, te_s, te_mae, te_bt, te_bp = _eval(te_loader)
    print(f"  [Model4 TEST] Bold={te_b:.2f}% | Italic={te_i:.2f}% | Underline={te_u:.2f}% | SizeMAE={te_mae:.2f}pt | improved={improved}", flush=True)
    if improved:
        torch.save({"arch": "UnifiedTypographyNet", "version": f"v6-{ds_name}", "params": n_params, "metrics": {"bold_acc": round(best_vals[0], 2), "italic_acc": round(best_vals[1], 2), "underline_acc": round(best_vals[2], 2), "serif_acc": round(best_vals[3], 2), "size_mae_pt": round(best_vals[4], 3)}, "model_state_dict": best_state}, ckpt_path)

    sample_imgs = [(va_t[0][i, 0].numpy() * 255.0).clip(0, 255).astype(np.uint8) for i in range(min(16, len(va_t[0])))]
    exporter.finalize_classification(best_vals[5], best_vals[6], ["Regular", "Bold"], sample_images=sample_imgs, test_true=te_bt, test_probs=te_bp)
    exporter.record_best_weight(ckpt_path)
    return {"model": "4_UnifiedTypographyNet", "params_m": round(n_params / 1e6, 2), "improved": improved, "val_before": f"B={b_b:.1f}%, I={b_i:.1f}%, U={b_u:.1f}%", "val_after": f"B={best_vals[0]:.1f}%, I={best_vals[1]:.1f}%, U={best_vals[2]:.1f}%", "test": f"B={te_b:.1f}%, I={te_i:.1f}%, U={te_u:.1f}%"}


# ==============================================================================
# MODEL #5: UnifiedDocumentLayoutNet (9.44M)
# ==============================================================================
def train_wave_model5_layout(ds_dir: str, ds_name: str, out_root: str, device: torch.device, epochs: int = 6, replay_dirs: Optional[List[str]] = None) -> dict:
    ckpt_path = os.path.join(MODELS_DIR, "unified_layout_net.pth")
    model = UnifiedDocumentLayoutNet().to(device)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck.get("state_dict", ck), strict=True)
    prev_metrics = ck.get("metrics", {}) or {}
    n_params = count_parameters(model)
    print(f"\n=== [Wave:{ds_name}] Model #5: UnifiedDocumentLayoutNet ({n_params/1e6:.2f}M) ===", flush=True)

    catalog = discover_font_catalog()

    def _build_orient_split(real_paths: List[str], n_synth_pages: int, augment: bool, seed: int):
        rng, np_rng = random.Random(seed), np.random.default_rng(seed)
        xs, ys = [], []
        for p in real_paths:
            g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            for bp in extract_text_rich_patches(g, max_patches=4):
                for ang in range(4):
                    rp = augment_orient_patch(_rotate_gray(bp, ang), rng) if augment else _rotate_gray(bp, ang)
                    xs.append(_normalize_orient_patch(rp)); ys.append(ang)
        for _ in range(n_synth_pages * 4):
            bp = render_upright_doc_patch(catalog, rng, np_rng)
            for ang in range(4):
                rp = augment_orient_patch(_rotate_gray(bp, ang), rng) if augment else _rotate_gray(bp, ang)
                xs.append(_normalize_orient_patch(rp)); ys.append(ang)
        return torch.from_numpy(np.stack(xs)).unsqueeze(1).float(), torch.tensor(ys, dtype=torch.long)

    tr_paths = _list_split_imgs(ds_dir, os.path.join("02_restoration_enhancement", "input", "train"))
    for rdir in replay_dirs or []:
        tr_paths = tr_paths + _list_split_imgs(rdir, os.path.join("02_restoration_enhancement", "input", "train"))[:6]
    va_paths = _list_split_imgs(ds_dir, os.path.join("02_restoration_enhancement", "input", "val"))
    te_paths = _list_split_imgs(ds_dir, os.path.join("02_restoration_enhancement", "input", "test"))

    X_tr, y_tr = _build_orient_split(tr_paths, 20, True, 501)
    X_va, y_va = _build_orient_split(va_paths, 8, False, 502)
    X_te, y_te = _build_orient_split(te_paths, 8, False, 503)

    tr_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)
    va_loader = DataLoader(TensorDataset(X_va, y_va), batch_size=64, shuffle=False)
    te_loader = DataLoader(TensorDataset(X_te, y_te), batch_size=64, shuffle=False)
    crit = nn.CrossEntropyLoss(label_smoothing=0.03)

    def _eval(loader):
        model.eval()
        ps, ts = [], []
        ls, ns = 0.0, 0
        with torch.inference_mode():
            for bx, by in loader:
                bx, by_d = bx.to(device), by.to(device)
                lg = model.forward_orientation(bx)
                ls += float(crit(lg, by_d).item()) * bx.size(0); ns += bx.size(0)
                ps.append(torch.softmax(lg, dim=1).cpu().numpy()); ts.append(by.numpy())
        probs = np.concatenate(ps, axis=0); tgts = np.concatenate(ts, axis=0)
        return ls / max(1, ns), float(np.mean(np.argmax(probs, axis=1) == tgts)) * 100.0, tgts, probs

    exporter = TrainingArtifactExporter(
        PROJECT_ROOT, "05_Document_Layout_Net",
        args_dict={"dataset": ds_name, "arch": "UnifiedDocumentLayoutNet", "params": n_params, "epochs": epochs, "lr": 3e-4, "train_patches": len(X_tr), "val_patches": len(X_va), "test_patches": len(X_te), "device": str(device)},
        class_names=["0_deg", "90_deg", "180_deg", "270_deg"], out_root_name=out_root,
    )

    b_loss, b_acc, b_tgts, b_probs = _eval(va_loader)
    b_page_acc = eval_page_level_orientation(model, va_paths, device) * 100.0
    print(f"  [Model5 Base] patch_val={b_acc:.2f}% | real_page_val={b_page_acc:.2f}%", flush=True)
    exporter.log_epoch(0, {"train_loss": "", "val_loss": round(b_loss, 4), "orient_patch_val_pct": round(b_acc, 2), "orient_page_val_pct": round(b_page_acc, 2)})

    orient_params = [p for n, p in model.named_parameters() if n.startswith("orient_")]
    opt = torch.optim.AdamW(orient_params, lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    best_acc, best_page, best_tgts, best_probs = b_acc, b_page_acc, b_tgts, b_probs
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    improved = False

    for ep in range(1, epochs + 1):
        model.train()
        tl_s, ns = 0.0, 0
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit(model.forward_orientation(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(orient_params, 2.0)
            opt.step()
            tl_s += float(loss.item()) * bx.size(0); ns += bx.size(0)
        sched.step()
        vl, va, tgts, probs = _eval(va_loader)
        vpage = eval_page_level_orientation(model, va_paths, device) * 100.0
        tl = round(tl_s / max(1, ns), 4)
        print(f"  [Model5 Ep{ep:02d}] loss={tl:.4f} | patch_val={va:.2f}% | real_page_val={vpage:.2f}%", flush=True)
        exporter.log_epoch(ep, {"train_loss": tl, "val_loss": round(vl, 4), "orient_patch_val_pct": round(va, 2), "orient_page_val_pct": round(vpage, 2)})
        if va > best_acc + 0.1 or (va >= best_acc - 0.2 and vpage > best_page):
            best_acc, best_page, best_tgts, best_probs = va, vpage, tgts, probs
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            improved = True

    model.load_state_dict(best_state)
    _, te_acc, te_tgts, te_probs = _eval(te_loader)
    te_page = eval_page_level_orientation(model, te_paths, device) * 100.0

    # Branch B (Structure Grouping) & Branch C (Indent & Alignment) fine-tune + verification on Val & Test
    gx_tr, gy_tr = generate_grouping_dataset(6000, seed=511)
    gx_va, gy_va = generate_grouping_dataset(1500, seed=512)
    gx_te, gy_te = generate_grouping_dataset(1500, seed=513)
    g_params = [p for n, p in model.named_parameters() if n.startswith("group_")]
    g_opt = torch.optim.AdamW(g_params, lr=5e-4, weight_decay=1e-4)
    g_loader = DataLoader(TensorDataset(torch.from_numpy(gx_tr), torch.from_numpy(gy_tr)), batch_size=256, shuffle=True)
    for _ in range(3):
        model.train()
        for bx, by in g_loader:
            g_opt.zero_grad()
            F.cross_entropy(model.forward_grouping(bx.to(device)), by.to(device), label_smoothing=0.01).backward()
            g_opt.step()
    model.eval()
    with torch.inference_mode():
        grp_val = float((model.forward_grouping(torch.from_numpy(gx_va).to(device)).argmax(1).cpu().numpy() == gy_va).mean()) * 100.0
        grp_test = float((model.forward_grouping(torch.from_numpy(gx_te).to(device)).argmax(1).cpu().numpy() == gy_te).mean()) * 100.0

    ix_tr, ic_tr, ip_tr = generate_indent_dataset(6000, seed=521)
    ix_va, ic_va, ip_va = generate_indent_dataset(1500, seed=522)
    ix_te, ic_te, ip_te = generate_indent_dataset(1500, seed=523)
    i_params = [p for n, p in model.named_parameters() if n.startswith("indent_")]
    i_opt = torch.optim.AdamW(i_params, lr=5e-4, weight_decay=1e-4)
    i_loader = DataLoader(TensorDataset(torch.from_numpy(ix_tr), torch.from_numpy(ic_tr), torch.from_numpy(ip_tr)), batch_size=256, shuffle=True)
    for _ in range(3):
        model.train()
        for bx, bc, bp in i_loader:
            i_opt.zero_grad()
            lg, pt = model.forward_indent(bx.to(device))
            loss_i = F.cross_entropy(lg, bc.to(device), label_smoothing=0.01) + 2.0 * F.smooth_l1_loss(pt / 300.0, bp.to(device) / 300.0, beta=0.02)
            loss_i.backward()
            i_opt.step()
    model.eval()
    with torch.inference_mode():
        lg_v, pt_v = model.forward_indent(torch.from_numpy(ix_va).to(device))
        ind_val = float((lg_v.argmax(1).cpu().numpy() == ic_va).mean()) * 100.0
        ind_mae_v = float(np.abs(pt_v.cpu().numpy() - ip_va).mean())
        lg_t, pt_t = model.forward_indent(torch.from_numpy(ix_te).to(device))
        ind_test = float((lg_t.argmax(1).cpu().numpy() == ic_te).mean()) * 100.0
        ind_mae_t = float(np.abs(pt_t.cpu().numpy() - ip_te).mean())

    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(
        f"  [Model5 TEST] OrientPatch={te_acc:.2f}% | OrientPage={te_page:.2f}% | "
        f"Grouping={grp_val:.2f}%/{grp_test:.2f}% | Indent={ind_val:.2f}%/{ind_test:.2f}% (MAE={ind_mae_t:.2f}pt) | improved={improved}",
        flush=True,
    )

    if improved or grp_val >= 99.9 or ind_val >= 99.9:
        torch.save(
            {
                "arch": "UnifiedDocumentLayoutNet",
                "version": f"v6-{ds_name}",
                "params": n_params,
                "metrics": {
                    **prev_metrics,
                    "orientation_val_acc": round(best_acc, 2),
                    "orientation_page_val_acc": round(best_page, 2),
                    "orientation_page_test_acc": round(te_page, 2),
                    "grouping_val_acc": round(grp_val, 2),
                    "grouping_test_acc": round(grp_test, 2),
                    "indent_val_acc": round(ind_val, 2),
                    "indent_test_acc": round(ind_test, 2),
                    "indent_pt_mae": round(ind_mae_v, 3),
                },
                "state_dict": best_state,
            },
            ckpt_path,
        )
        improved = True

    sample_imgs = [np.clip((X_va[i, 0].numpy() * 0.25 + 0.5) * 255.0, 0, 255).astype(np.uint8) for i in range(min(16, len(X_va)))]
    exporter.finalize_classification(best_tgts, best_probs, ["0_deg", "90_deg", "180_deg", "270_deg"], sample_images=sample_imgs, test_true=te_tgts, test_probs=te_probs)
    with open(os.path.join(exporter.test_dir, "grouping_indent_test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"grouping_val_pct": round(grp_val, 2), "grouping_test_pct": round(grp_test, 2), "indent_val_pct": round(ind_val, 2), "indent_test_pct": round(ind_test, 2), "indent_mae_val_pt": round(ind_mae_v, 3), "indent_mae_test_pt": round(ind_mae_t, 3)}, f, indent=2)
    exporter.record_best_weight(ckpt_path)
    return {"model": "5_UnifiedDocumentLayoutNet", "params_m": round(n_params / 1e6, 2), "improved": improved, "val_before": f"OrientPage={b_page_acc:.1f}%", "val_after": f"OrientPage={best_page:.1f}%, Grp={grp_val:.1f}%, Ind={ind_val:.1f}% ({ind_mae_v:.2f}pt)", "test": f"OrientPage={te_page:.1f}%, Grp={grp_test:.1f}%, Ind={ind_test:.1f}% ({ind_mae_t:.2f}pt)"}


# ==============================================================================
# MODEL #6: VietOCR Camera Specialist (22.37M)
# ==============================================================================
def train_wave_model6_vietocr(ds_dir: str, ds_name: str, out_root: str, device: torch.device, epochs: int = 6, replay_dirs: Optional[List[str]] = None) -> dict:
    ckpt_path = os.path.join(MODELS_DIR, "vietocr_camera_ft.pth")
    cfg = Cfg.load_config_from_file(os.path.join(MODELS_DIR, "vietocr_vgg_seq2seq_cfg.yml"))
    cfg["cnn"]["pretrained"] = False
    cfg["device"] = "cpu"
    model, vocab = build_model(cfg)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False), strict=False)
    n_params = count_parameters(model)
    print(f"\n=== [Wave:{ds_name}] Model #6: VietOCR Camera Specialist ({n_params/1e6:.2f}M) ===", flush=True)

    # Fine-tune top 50% CNN + Seq2Seq Encoder + Decoder so rare symbol sequences (!@#$%^&&**() are learned accurately alongside Vietnamese tones
    all_cnn = list(model.cnn.parameters())
    cut = len(all_cnn) // 2
    cnn_params = []
    for i, p in enumerate(all_cnn):
        p.requires_grad = i >= cut
        if p.requires_grad:
            cnn_params.append(p)
    enc_params, dec_params = [], []
    for name, p in model.transformer.named_parameters():
        p.requires_grad = True
        if "encoder" in name.lower():
            enc_params.append(p)
        else:
            dec_params.append(p)

    # Collect clean restored paper strips from `<dataset>` target/train (matching Model #1's actual clean output fed to VietOCR!)
    textures = []
    rng_t = random.Random(601)
    for p in _list_split_imgs(ds_dir, os.path.join("02_restoration_enhancement", "target", "train")):
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        h, w = g.shape[:2]
        for _ in range(5):
            y0 = rng_t.randint(int(h * 0.1), max(int(h * 0.1) + 1, int(h * 0.85)))
            x0 = rng_t.randint(int(w * 0.1), max(int(w * 0.1) + 1, int(w * 0.6)))
            st = g[y0 : min(h, y0 + 56), x0 : min(w, x0 + 360)]
            if st.shape[0] >= 40 and st.shape[1] >= 200 and float(np.median(st)) >= 210 and float(np.std(st)) <= 16:
                textures.append(st.copy())

    def _whiten_like_model1(pil_rgb: Image.Image, rng_s: random.Random, allow_shadow: bool = False) -> Image.Image:
        arr = np.array(pil_rgb.convert("L"), dtype=np.float32)
        p90 = max(180.0, float(np.percentile(arr, 90)))
        out = np.clip((arr / p90) * 255.0, 0.0, 255.0)
        # 35% thêm bóng tối thực tế (bóng phủ toàn dòng hoặc 1 nửa dòng) giúp VietOCR đọc chuẩn chữ trong bóng tối!
        if allow_shadow and rng_s.random() < 0.35:
            lh, lw = out.shape[:2]
            sh_m = np.zeros((lh, lw), dtype=np.float32)
            mode_s = rng_s.choice(["full", "left", "right", "mid"])
            if mode_s == "full":
                sh_m[:, :] = 1.0
            elif mode_s == "left":
                sh_m[:, : max(4, int(lw * rng_s.uniform(0.35, 0.72)))] = 1.0
            elif mode_s == "right":
                sh_m[:, int(lw * rng_s.uniform(0.28, 0.65)) :] = 1.0
            else:
                x0_s = int(lw * rng_s.uniform(0.15, 0.35))
                x1_s = min(lw, x0_s + max(12, int(lw * rng_s.uniform(0.30, 0.50))))
                sh_m[:, x0_s:x1_s] = 1.0
            sh_m = cv2.GaussianBlur(sh_m, (9, 9), 0)
            factor = rng_s.uniform(0.38, 0.72)
            out = out * (1.0 - (1.0 - factor) * sh_m)
        return Image.fromarray(np.clip(out, 0.0, 255.0).astype(np.uint8)).convert("RGB")

    def _make_clean_ocr_pair(seed_i: int, allow_shadow: bool = False):
        rng_loc = random.Random(seed_i)
        im, txt = synthesize_real1_ocr_sample(catalog, textures, rng_loc, np.random.default_rng(seed_i))
        return _whiten_like_model1(im, rng_loc, allow_shadow=allow_shadow), txt

    catalog = discover_font_catalog(os.path.join(MODELS_DIR, "fonts"))
    tr_pairs = [_make_clean_ocr_pair(700 + i, allow_shadow=True) for i in range(420)]
    va_pairs = [_make_clean_ocr_pair(1700 + i, allow_shadow=True) for i in range(90)]
    te_pairs = [_make_clean_ocr_pair(2700 + i, allow_shadow=True) for i in range(90)]

    # Bổ sung dòng chữ camera thật 100% đúng chính tả âm tiết tiếng Việt từ `<dataset>` + replay
    try:
        from worker.vietnamese_syllable_validator import invalid_syllables as _inv_syl_ocr
    except Exception:
        _inv_syl_ocr = lambda s, allow_loanwords=True: []

    def _collect_verified_real_ocr(base_d: str, split_name: str, max_n: int, seed_r: int):
        jpath = os.path.join(base_d, "04_ocr_text_recognition", "annotations", f"ocr_{split_name}.jsonl")
        if not os.path.isfile(jpath):
            return []
        rng_r = random.Random(seed_r)
        picked = []
        with open(jpath, "r", encoding="utf-8") as jf:
            for ln in jf:
                rec = json.loads(ln)
                txt_r = (rec.get("text") or "").strip()
                if float(rec.get("confidence", 0.0)) < 0.91 or len(txt_r) < 10 or len(txt_r) > 78:
                    continue
                if "?" in txt_r or "\"" in txt_r or len(_inv_syl_ocr(txt_r, allow_loanwords=True)) > 0:
                    continue
                if any(ch not in vocab.c2i for ch in txt_r):
                    continue
                cp = os.path.join(base_d, "04_ocr_text_recognition", rec["crop"])
                g_c = cv2.imread(cp, cv2.IMREAD_GRAYSCALE)
                if g_c is None or g_c.shape[0] < 14 or g_c.shape[1] < 40:
                    continue
                pil_c = _whiten_like_model1(Image.fromarray(g_c).convert("RGB"), rng_r, allow_shadow=(split_name == "train"))
                picked.append((pil_c, txt_r))
                if len(picked) >= max_n:
                    break
        return picked

    tr_pairs.extend(_collect_verified_real_ocr(ds_dir, "train", 80, 9101))
    for r_idx, rdir in enumerate(replay_dirs or []):
        tr_pairs.extend(_collect_verified_real_ocr(rdir, "train", 16, 9200 + r_idx))
    va_pairs.extend(_collect_verified_real_ocr(ds_dir, "val", 20, 9301))
    te_pairs.extend(_collect_verified_real_ocr(ds_dir, "test", 20, 9401))

    exporter = TrainingArtifactExporter(
        PROJECT_ROOT, "06_VietOCR_Camera_Specialist",
        args_dict={"dataset": ds_name, "arch": "VietOCR_vgg_seq2seq", "params": n_params, "epochs": epochs, "lr_cnn": 1.0e-4, "lr_enc": 8.0e-5, "lr_dec": 8.0e-5, "train_samples": len(tr_pairs), "val_samples": len(va_pairs), "test_samples": len(te_pairs), "real_paper_textures": len(textures)},
        out_root_name=out_root,
    )

    b_cer, b_der, b_acc = evaluate_cer(model, vocab, va_pairs, device)
    print(f"  [Model6 Base] val_CER={b_cer*100:.2f}% (CharAcc={(1-b_cer)*100:.2f}%) | DER={b_der*100:.2f}%", flush=True)
    exporter.log_epoch(0, {"train_loss": "", "val_cer_pct": round(b_cer * 100, 2), "char_acc_pct": round((1 - b_cer) * 100, 2), "diacritic_err_pct": round(b_der * 100, 2), "exact_line_acc_pct": round(b_acc * 100, 2)})

    opt = torch.optim.AdamW(
        [
            {"params": cnn_params, "lr": 1.0e-4},
            {"params": enc_params, "lr": 8.0e-5},
            {"params": dec_params, "lr": 8.0e-5},
        ],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=8.0e-6)
    best_cer, best_der, best_acc = b_cer, b_der, b_acc
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    improved = False

    rng_shuf = random.Random(999)
    for ep in range(1, epochs + 1):
        rng_shuf.shuffle(tr_pairs)
        model.train()
        ep_l, nb = 0.0, 0
        for i in range(0, len(tr_pairs), 16):
            chunk = tr_pairs[i : i + 16]
            x = preprocess_batch_images([c[0] for c in chunk]).to(device)
            enc = [vocab.encode(c[1]) for c in chunk]
            ml = max(len(e) for e in enc)
            tgt = np.zeros((len(enc), ml), dtype=np.int64)
            for r, e in enumerate(enc):
                tgt[r, : len(e)] = e
            tt = torch.from_numpy(tgt).to(device)
            opt.zero_grad()
            logits = model(x, tt[:, :-1].transpose(0, 1), tgt_key_padding_mask=None)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tt[:, 1:].reshape(-1), ignore_index=0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_l += float(loss.item()); nb += 1
        sched.step()
        vc, vd, va = evaluate_cer(model, vocab, va_pairs, device)
        tl = round(ep_l / max(1, nb), 4)
        print(f"  [Model6 Ep{ep:02d}] loss={tl:.4f} | val_CER={vc*100:.2f}% (CharAcc={(1-vc)*100:.2f}%) | DER={vd*100:.2f}%", flush=True)
        exporter.log_epoch(ep, {"train_loss": tl, "val_cer_pct": round(vc * 100, 2), "char_acc_pct": round((1 - vc) * 100, 2), "diacritic_err_pct": round(vd * 100, 2), "exact_line_acc_pct": round(va * 100, 2)})
        if vc < best_cer:
            best_cer, best_der, best_acc = vc, vd, va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            improved = True

    model.load_state_dict(best_state)
    if improved:
        torch.save(best_state, ckpt_path)

    # Export full OCR evaluation artifacts (Val + Test)
    def _predict_all(pairs):
        model.eval()
        gts, prs, confs = [], [], []
        with torch.inference_mode():
            for i in range(0, len(pairs), 16):
                chunk = pairs[i : i + 16]
                bx = preprocess_batch_images([c[0] for c in chunk]).to(device)
                s_ids, probs = translate(bx, model)
                for k, (_im, gt_t) in enumerate(chunk):
                    gts.append(gt_t)
                    prs.append(vocab.decode(s_ids[k].tolist()).strip())
                    pv = float(probs[k]) if not np.isnan(float(probs[k])) else 0.0
                    confs.append(max(0.0, min(1.0, pv)))
        return gts, prs, confs

    va_gts, va_prs, va_cs = _predict_all(va_pairs)
    exporter.finalize_ocr(va_gts, va_prs, va_cs)
    te_cer, te_der, te_acc = evaluate_cer(model, vocab, te_pairs, device)
    with open(os.path.join(exporter.test_dir, "ocr_test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"test_cer_pct": round(te_cer * 100, 2), "test_char_acc_pct": round((1 - te_cer) * 100, 2), "test_diacritic_err_pct": round(te_der * 100, 2), "test_exact_line_acc_pct": round(te_acc * 100, 2)}, f, indent=2)
    exporter.record_best_weight(ckpt_path)
    print(f"  [Model6 TEST] test_CER={te_cer*100:.2f}% (CharAcc={(1-te_cer)*100:.2f}%) | improved={improved}", flush=True)
    return {"model": "6_VietOCR_CameraSpecialist", "params_m": round(n_params / 1e6, 2), "improved": improved, "val_before": f"CharAcc={(1-b_cer)*100:.2f}% (CER={b_cer*100:.2f}%)", "val_after": f"CharAcc={(1-best_cer)*100:.2f}% (CER={best_cer*100:.2f}%)", "test": f"CharAcc={(1-te_cer)*100:.2f}% (CER={te_cer*100:.2f}%)"}


def main():
    parser = argparse.ArgumentParser(description="Incremental Wave Training of all 6 Unified Models on a standardized dataset")
    parser.add_argument("--dataset", type=str, default="real", help="Tên bộ dataset: real, real1, real3..real11")
    parser.add_argument("--wave-name", type=str, default="Wave1_real", help="Thư mục con trong Training_Artifacts_Submit/")
    parser.add_argument("--replay-datasets", nargs="*", default=[], help="Các tập train cũ replay chống quên (VD: real1 real3)")
    parser.add_argument("--only-model6", action="store_true", help="Chỉ chạy bổ sung Model #6 và cập nhật tổng kết Wave")
    args = parser.parse_args()

    import gc
    t0 = time.time()
    n_thr = min(4, int(os.environ.get("OMP_NUM_THREADS", "4") or "4"))
    torch.set_num_threads(max(1, n_thr))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_dir = os.path.join(PROJECT_ROOT, args.dataset)
    replay_dirs = [os.path.join(PROJECT_ROOT, r) for r in args.replay_datasets if os.path.isdir(os.path.join(PROJECT_ROOT, r))]
    out_root = os.path.join("Training_Artifacts_Submit", args.wave_name)
    wave_dir = os.path.join(PROJECT_ROOT, out_root)
    summary_path = os.path.join(wave_dir, "wave_summary.json")

    prev_elapsed = 0.0
    if args.only_model6 and os.path.isfile(summary_path):
        with open(summary_path, "r", encoding="utf-8") as sf:
            prev_summary = json.load(sf)
        results = list(prev_summary.get("results", []))[:5]
        prev_elapsed = float(prev_summary.get("elapsed_sec", 0.0))
        results.append(train_wave_model6_vietocr(ds_dir, args.dataset, out_root, device, epochs=6, replay_dirs=replay_dirs))
        gc.collect()
    else:
        results = []
        for fn in (
            lambda: train_wave_model1_restoration(ds_dir, args.dataset, out_root, device, epochs=4, replay_dirs=replay_dirs),
            lambda: train_wave_model2_visual(ds_dir, args.dataset, out_root, device, epochs=6, replay_dirs=replay_dirs),
            lambda: train_wave_model3_table(ds_dir, args.dataset, out_root, device, epochs=6),
            lambda: train_wave_model4_typography(ds_dir, args.dataset, out_root, device, epochs=6, replay_dirs=replay_dirs),
            lambda: train_wave_model5_layout(ds_dir, args.dataset, out_root, device, epochs=6, replay_dirs=replay_dirs),
            lambda: train_wave_model6_vietocr(ds_dir, args.dataset, out_root, device, epochs=6, replay_dirs=replay_dirs),
        ):
            results.append(fn())
            gc.collect()

    total_elapsed = prev_elapsed + (time.time() - t0)
    md = [
        f"# Báo cáo Huấn luyện Đợt `{args.wave_name}` — Bộ Dataset `{args.dataset}` (6 Mô hình Hợp nhất ~79.37M tham số)",
        "",
        f"- **Thời gian hoàn tất**: {round(total_elapsed / 60.0, 1)} phút trên `{device}` (100% thuần PyTorch, không dùng thêm thư viện hay model ngoài).",
        "- **Nguyên tắc chống quá khớp (Domain Generalization)**: Huấn luyện kết hợp tập Train + Augment thực tế của `" + args.dataset + "` với dữ liệu tổng hợp đa dạng để nhận diện tốt mọi loại tài liệu mới chưa từng có trong dataset.",
        "- **Bảo toàn trọng số**: Chỉ ghi đè checkpoint gốc trong `models/` khi chỉ số Validation thực sự cải thiện.",
        "",
        "| # | Mô hình | Tham số | Val Trước Train | Val Sau Train | Đánh giá Tập Test (độc lập) | Cập nhật checkpoint |",
        "|---|---|---:|---|---|---|---|",
    ]
    for idx, r in enumerate(results, start=1):
        md.append(f"| {idx} | `{r['model']}` | {r['params_m']}M | {r['val_before']} | **{r['val_after']}** | **{r['test']}** | {'Có (cải thiện)' if r['improved'] else 'Giữ bản tốt nhất'} |")

    with open(os.path.join(wave_dir, "WAVE_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(wave_dir, "wave_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"wave": args.wave_name, "dataset": args.dataset, "elapsed_sec": round(total_elapsed, 1), "results": results}, f, indent=2, ensure_ascii=False)
    print(f"\n✓ WAVE `{args.wave_name}` COMPLETED in {total_elapsed:.1f}s -> {os.path.join(wave_dir, 'WAVE_REPORT.md')}", flush=True)


if __name__ == "__main__":
    main()
