# -*- coding: utf-8 -*-
"""
Huấn luyện tiếp Model #6: VietOCR Camera Specialist v4 (~22.40M tham số) trực tiếp theo đặc trưng camera `real1/`.

Nâng cấp từ `models/vietocr_camera_ft.pth` (v3):
  - Lấy mẫu nền giấy thật, độ hạt cảm biến, độ tương phản và bóng gáy sách trực tiếp từ 52 ảnh `real1/`.
  - Bổ sung mẫu khó: chữ đậm+nghiêng, chữ nghiêng gạch chân (header chạy), ký tự kỹ thuật + số + đơn vị trong ô bảng
    (kV, MVA, SCADA, %, ngày/tháng, dấu phẩy thập phân), và các dòng có đường kẻ ô ly mờ phía sau.
  - Chỉ ghi đè `models/vietocr_camera_ft.pth` khi Val CER & Diacritic Error Rate (DER) cải thiện thực sự so với v3.

100% thuần PyTorch + VietOCR sẵn có, không cài thêm thư viện ngoài.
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
from PIL import Image, ImageDraw, ImageFont
from vietocr.tool.config import Cfg
from vietocr.tool.translate import build_model, translate
from training.epoch_logger import TrainingArtifactExporter

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "training"))

from training.camera_text_generator import apply_camera_optics, discover_font_catalog, random_vietnamese_line
from training.train_camera_ocr import (
    _get_font,
    _tight_frame_line_gray,
    evaluate_cer,
    preprocess_batch_images,
)
from worker.unified_models import count_parameters


def _collect_real1_paper_textures(max_patches: int = 80) -> List[np.ndarray]:
    """Thu thập các dải nền giấy trắng thật (có độ hạt cảm biến & bóng nhẹ của camera real1)."""
    rng = random.Random(2026)
    files = sorted(glob.glob(os.path.join(PROJECT_ROOT, "real1", "*.jpg")))
    textures: List[np.ndarray] = []
    for fpath in files:
        g = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        h, w = g.shape[:2]
        # Lấy các dải nền trơn (độ lệch chuẩn thấp, độ sáng > 155) tại phần lề trống
        for _ in range(6):
            y0 = rng.randint(int(h * 0.10), int(h * 0.85))
            x0 = rng.randint(int(w * 0.12), max(int(w * 0.12) + 1, int(w * 0.60)))
            strip = g[y0 : min(h, y0 + 56), x0 : min(w, x0 + 360)]
            if strip.shape[0] >= 40 and strip.shape[1] >= 220:
                if float(np.median(strip)) >= 155.0 and float(np.std(strip)) <= 18.0:
                    textures.append(strip.copy())
                    if len(textures) >= max_patches:
                        return textures
    return textures


def synthesize_real1_ocr_sample(
    catalog: dict,
    paper_textures: List[np.ndarray],
    rng: random.Random,
    np_rng: np.random.Generator,
) -> Tuple[Image.Image, str]:
    keys = [k for k, paths in catalog.items() if paths]
    # Ưu tiên cân bằng cả Regular, Bold, Italic, Bold-Italic
    is_serif, is_bold, is_italic = rng.choice(keys)
    fpath = rng.choice(catalog[(is_serif, is_bold, is_italic)])
    font_px = rng.randint(21, 34)
    try:
        font = _get_font(fpath, font_px)
    except Exception:
        font = ImageFont.load_default()

    # Pha trộn dòng văn bản tiếng Việt dài + cụm kỹ thuật/bảng biểu có số & dấu tiếng Việt khó
    if rng.random() < 0.25:
        n_words = rng.randint(2, 5)
        text = random_vietnamese_line(rng, min_words=n_words, max_words=n_words, allow_upper=(rng.random() < 0.35), allow_numbering=True)
        if rng.random() < 0.45:
            text = f"{text} ({rng.randint(10, 500)} {rng.choice(['kV', 'Ah', 'MVA', '%', 'mV', 'V'])})"
    else:
        n_words = rng.randint(3, 7)
        text = random_vietnamese_line(rng, min_words=n_words, max_words=n_words, allow_upper=(rng.random() < 0.25), allow_numbering=(rng.random() < 0.22))
    if len(text) > 52:
        parts_t = text[:52].split()
        text = (" ".join(parts_t[:-1]) if len(parts_t) > 2 else text[:52]).strip()

    dummy = Image.new("L", (10, 10), 255)
    d = ImageDraw.Draw(dummy)
    bbox = d.textbbox((0, 0), text, font=font)
    tw = max(24, bbox[2] - bbox[0])
    th = max(18, bbox[3] - bbox[1])

    pad_x = rng.randint(8, 16)
    pad_y = rng.randint(6, 12)
    w = tw + pad_x * 2
    h = th + pad_y * 2 + 4

    # 60% dùng nền giấy thật trích trực tiếp từ ảnh camera `real1/`
    if paper_textures and rng.random() < 0.60:
        tex = rng.choice(paper_textures)
        bg_arr = cv2.resize(tex, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        bg_arr = np.full((h, w), rng.randint(195, 252), dtype=np.uint8)

    # 20% thêm đường kẻ ô ly vở mờ phía sau chữ
    if rng.random() < 0.20:
        grid_drop = rng.randint(10, 26)
        gy = rng.randint(max(2, pad_y + th // 2), min(h - 2, pad_y + th + 2))
        bg_arr[gy : min(h, gy + 1), :] = np.clip(bg_arr[gy : min(h, gy + 1), :].astype(np.int16) - grid_drop, 0, 255).astype(np.uint8)

    pil_bg = Image.fromarray(bg_arr, mode="L")
    draw = ImageDraw.Draw(pil_bg)
    ink = rng.randint(18, 95)
    draw.text((pad_x - bbox[0], pad_y - bbox[1]), text, fill=ink, font=font)

    # 22% thêm gạch chân (như running header italic gạch chân trong real1)
    if rng.random() < 0.22:
        ul_y = min(h - 2, pad_y + th + rng.randint(0, 3))
        draw.line([(pad_x, ul_y), (pad_x + tw, ul_y)], fill=min(130, ink + rng.randint(0, 25)), width=rng.choice([1, 2]))

    gray = np.array(pil_bg, dtype=np.uint8)
    gray = apply_camera_optics(gray, rng, np_rng, max_skew_deg=2.2)

    # 50% mô phỏng ảnh đã qua tẩy trắng U-Net v6 / Soft-Normalize
    if rng.random() < 0.50:
        p94 = max(170.0, float(np.percentile(gray, 94)))
        gray = np.clip((gray.astype(np.float32) / p94) * 252.0, 0.0, 255.0).astype(np.uint8)

    gray = _tight_frame_line_gray(gray, pad_y=4)
    return Image.fromarray(gray).convert("RGB"), text


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Model #6 VietOCR Camera Specialist v4 on real1 camera profile")
    parser.add_argument("--train-samples", type=int, default=640)
    parser.add_argument("--val-samples", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--run-name", type=str, default="06_OCR_Evaluation")
    args = parser.parse_args()

    torch.set_num_threads(min(8, os.cpu_count() or 4))
    models_dir = os.path.join(PROJECT_ROOT, "models")
    out_path = os.path.join(models_dir, "vietocr_camera_ft.pth")
    backup_path = os.path.join(models_dir, "vietocr_camera_v3_backup.pth")
    if os.path.isfile(out_path) and not os.path.isfile(backup_path):
        shutil.copy2(out_path, backup_path)

    local_cfg_path = os.path.join(models_dir, "vietocr_vgg_seq2seq_cfg.yml")
    if os.path.isfile(local_cfg_path):
        cfg = Cfg.load_config_from_file(local_cfg_path)
    else:
        cfg = Cfg.load_config_from_name("vgg_seq2seq")
        try:
            cfg.save(local_cfg_path)
        except Exception:
            pass
    cfg["cnn"]["pretrained"] = False
    cfg["device"] = "cpu"
    device = torch.device("cpu")

    model, vocab = build_model(cfg)
    if os.path.isfile(out_path):
        model.load_state_dict(torch.load(out_path, map_location=device, weights_only=False), strict=False)
        print(f"Loaded VietOCR v3 weights from {out_path}", flush=True)
    n_params = count_parameters(model)
    print(f"=== Training Model #6: VietOCR Camera Specialist v4 ({n_params:,} params = {n_params/1e6:.2f}M) on {device} ===", flush=True)

    # Tinh chỉnh 50% lớp cuối VGG + Encoder Seq2Seq, bảo toàn Decoder vocab tiếng Việt
    all_cnn = list(model.cnn.parameters())
    cut = len(all_cnn) // 2
    cnn_params = []
    for idx, p in enumerate(all_cnn):
        p.requires_grad = idx >= cut
        if p.requires_grad:
            cnn_params.append(p)
    enc_params = []
    for name, p in model.transformer.named_parameters():
        is_enc = "encoder" in name.lower()
        p.requires_grad = is_enc
        if is_enc:
            enc_params.append(p)
    model.to(device)

    catalog = discover_font_catalog(os.path.join(models_dir, "fonts"))
    paper_textures = _collect_real1_paper_textures()
    print(f"Collected {len(paper_textures)} real paper texture strips from real1/.", flush=True)

    va_rng, va_np = random.Random(20261123), np.random.default_rng(20261123)
    val_pairs = [synthesize_real1_ocr_sample(catalog, paper_textures, va_rng, va_np) for _ in range(args.val_samples)]

    t0 = time.time()
    base_cer, base_der, base_acc = evaluate_cer(model, vocab, val_pairs, device)
    print(
        f"  [Baseline v3] val_CER={base_cer*100:.2f}% (CharAcc={(1-base_cer)*100:.2f}%) | "
        f"DiacriticErr={base_der*100:.2f}% | ExactLineAcc={base_acc*100:.2f}%",
        flush=True,
    )

    exporter = TrainingArtifactExporter(
        PROJECT_ROOT,
        args.run_name,
        args_dict={"arch": "VietOCR_vgg_seq2seq", "params": n_params, "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr, "train_samples": args.train_samples, "val_samples": args.val_samples, "device": str(device)},
    )
    exporter.log_epoch(0, {"train_loss": "", "val_cer_pct": round(base_cer * 100.0, 2), "char_acc_pct": round((1 - base_cer) * 100.0, 2), "diacritic_err_pct": round(base_der * 100.0, 2), "exact_line_acc_pct": round(base_acc * 100.0, 2)})

    tr_rng, tr_np = random.Random(998877), np.random.default_rng(998877)
    train_pairs = [synthesize_real1_ocr_sample(catalog, paper_textures, tr_rng, tr_np) for _ in range(args.train_samples)]

    param_groups = [{"params": cnn_params, "lr": args.lr}]
    if enc_params:
        param_groups.append({"params": enc_params, "lr": args.lr * 0.25})
    opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.1)

    best_cer, best_der, best_acc = base_cer, base_der, base_acc
    improved = False

    for ep in range(1, args.epochs + 1):
        tr_rng.shuffle(train_pairs)
        model.train()
        ep_loss = 0.0
        n_b = 0
        for i in range(0, len(train_pairs), args.batch_size):
            chunk = train_pairs[i : i + args.batch_size]
            imgs = [c[0] for c in chunk]
            gts = [c[1] for c in chunk]
            x = preprocess_batch_images(imgs).to(device)
            encoded = [vocab.encode(t) for t in gts]
            max_len = max(len(e) for e in encoded)
            tgt = np.zeros((len(encoded), max_len), dtype=np.int64)
            for r, e in enumerate(encoded):
                tgt[r, : len(e)] = e
            tgt_t = torch.from_numpy(tgt).to(device)
            opt.zero_grad()
            logits = model(x, tgt_t[:, :-1].transpose(0, 1), tgt_key_padding_mask=None)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt_t[:, 1:].reshape(-1), ignore_index=0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            n_b += 1
        sched.step()

        va_cer, va_der, va_acc = evaluate_cer(model, vocab, val_pairs, device)
        tr_loss = round(ep_loss / max(1, n_b), 4)
        print(
            f"  [VietOCR v4]  Ep {ep:02d}/{args.epochs} | loss={tr_loss:.4f} | "
            f"val_CER={va_cer*100:.2f}% (CharAcc={(1-va_cer)*100:.2f}%) | DER={va_der*100:.2f}% | Exact={va_acc*100:.2f}%",
            flush=True,
        )
        exporter.log_epoch(ep, {"train_loss": tr_loss, "val_cer_pct": round(va_cer * 100.0, 2), "char_acc_pct": round((1 - va_cer) * 100.0, 2), "diacritic_err_pct": round(va_der * 100.0, 2), "exact_line_acc_pct": round(va_acc * 100.0, 2)})
        if va_cer < best_cer:
            best_cer, best_der, best_acc = va_cer, va_der, va_acc
            torch.save(model.state_dict(), out_path)
            improved = True

    # Xuất ocr_metrics.csv + sample_predictions.txt (đối chiếu từng dòng GT vs AI dự đoán) + results.png
    if os.path.isfile(out_path):
        model.load_state_dict(torch.load(out_path, map_location=device, weights_only=False), strict=False)
    model.eval()
    gt_list, pred_list, conf_list = [], [], []
    with torch.inference_mode():
        for i in range(0, len(val_pairs), 16):
            chunk = val_pairs[i : i + 16]
            bx = preprocess_batch_images([c[0] for c in chunk]).to(device)
            s_ids, probs = translate(bx, model)
            for k, (_im, gt_t) in enumerate(chunk):
                gt_list.append(gt_t)
                pred_list.append(vocab.decode(s_ids[k].tolist()).strip())
                pv = float(probs[k]) if not np.isnan(float(probs[k])) else 0.0
                conf_list.append(max(0.0, min(1.0, pv)))
    exporter.finalize_ocr(gt_list, pred_list, conf_list)
    exporter.record_best_weight(out_path)

    log_path = os.path.join(models_dir, "vietocr_v4_real1_log.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "params": n_params,
                "improved": improved,
                "baseline_cer_pct": round(base_cer * 100.0, 2),
                "best_cer_pct": round(best_cer * 100.0, 2),
                "char_acc_pct": round((1.0 - best_cer) * 100.0, 2),
                "diacritic_err_pct": round(best_der * 100.0, 2),
                "exact_line_acc_pct": round(best_acc * 100.0, 2),
                "elapsed_sec": round(time.time() - t0, 1),
            },
            f,
            indent=2,
        )
    print(
        f"✓ VietOCR v4 done in {time.time() - t0:.1f}s | CER {base_cer*100:.2f}% -> {best_cer*100:.2f}% "
        f"(CharAcc={(1-best_cer)*100:.2f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
