# -*- coding: utf-8 -*-
"""
Tinh chỉnh (Fine-tune) VietOCR (`vgg_seq2seq`) v3 chuyên trị dấu tiếng Việt & quang học camera scan:
  - Dùng 100% ngữ âm tiếng Việt tổng hợp giàu thanh điệu & vần phức hợp (KHÔNG dùng văn bản cố định của user)
  - Kết xuất bằng 22 font TrueType thật (Regular/Bold/Italic/Bold-Italic) khớp kích thước mảnh 3-7 từ (<= 460px)
  - Mô phỏng đầy đủ điều kiện chụp camera sách/văn bản thực tế:
      * Dải bút dạ quang (highlighter band) & gạch chân chạm chân chữ descenders (g, p, q, y, ụ, ệ, ặ)
      * Bóng gáy sách không đều, nếp gấp giấy, mờ tiêu cự, nén JPEG, rìa dòng hàng xóm
      * Khung cắt dọc sát mực (tight vertical framing) khớp 100% với pipeline nhận dạng thực tế
      * Phân bố ảnh sau Soft-Normalize / U-Net v5.1 (50%) + ảnh camera gốc (50%)
  - Đo Baseline Val CER, Diacritic Error Rate (DER) và Exact Line Accuracy TRƯỚC khi train trên tập
    held-out độc lập và chỉ lưu `models/vietocr_camera_ft.pth` khi cải thiện thực sự.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
import unicodedata
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from vietocr.tool.config import Cfg
from vietocr.tool.translate import build_model, process_image, translate

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera_text_generator import (
    apply_camera_optics,
    discover_font_catalog,
    random_vietnamese_line,
)

_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def _get_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, size)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(path, size)
    return _FONT_CACHE[key]


def levenshtein_chars(a: str, b: str) -> int:
    if len(a) < len(b):
        return levenshtein_chars(b, a)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            ins = prev[j + 1] + 1
            dele = curr[j] + 1
            sub = prev[j] + (ca != cb)
            curr.append(min(ins, dele, sub))
        prev = curr
    return prev[-1]


def _strip_accents(s: str) -> str:
    nfd = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").replace("đ", "d").replace("Đ", "D")


def _tight_frame_line_gray(gray: np.ndarray, pad_y: int = 4) -> np.ndarray:
    """Khung cắt dọc sát nét chữ giống pipeline inference (giúp dấu thanh tiếng Việt to rõ gấp ~1.7x ở h=32)."""
    if gray.size == 0 or gray.shape[0] < 12:
        return gray
    p85 = float(np.percentile(gray, 85))
    thr = max(40.0, p85 - 26.0)
    row_ink = (gray < thr).sum(axis=1)
    nz = np.where(row_ink >= max(2, int(gray.shape[1] * 0.012)))[0]
    if len(nz) >= 6:
        y0 = max(0, int(nz[0]) - pad_y)
        y1 = min(gray.shape[0], int(nz[-1]) + pad_y + 1)
        if (y1 - y0) >= 12:
            return gray[y0:y1, :]
    return gray


def synthesize_line_sample(
    catalog: dict,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> Tuple[Image.Image, str]:
    keys = [k for k, paths in catalog.items() if paths]
    is_serif, is_bold, is_italic = rng.choice(keys)
    fpath = rng.choice(catalog[(is_serif, is_bold, is_italic)])
    font_px = rng.randint(22, 36)
    try:
        font = _get_font(fpath, font_px)
    except Exception:
        font = ImageFont.load_default()

    # Mảnh 3-7 từ (~15-38 ký tự) khớp hoàn toàn với mảnh tách theo biên khoảng trắng của OCREngine
    n_words = rng.randint(3, 7)
    text = random_vietnamese_line(
        rng,
        min_words=n_words,
        max_words=n_words,
        allow_upper=(rng.random() < 0.22),
        allow_numbering=(rng.random() < 0.16),
    )
    if len(text) > 38:
        words = text.split()
        text = " ".join(words[: max(2, min(len(words), 6))])

    dummy = Image.new("L", (10, 10), 255)
    d = ImageDraw.Draw(dummy)
    bbox = d.textbbox((0, 0), text, font=font)
    tw = max(36, bbox[2] - bbox[0])
    th = max(20, bbox[3] - bbox[1])

    pad_x = rng.randint(6, 14)
    pad_y = rng.randint(4, 10)
    w = tw + pad_x * 2
    h = th + pad_y * 2 + 3
    bg = rng.randint(192, 250)
    ink = rng.randint(16, 84)

    img = Image.new("L", (w, h), bg)
    draw = ImageDraw.Draw(img)

    # 28% mô phỏng nền bút dạ quang (highlighter) trên chữ sách in
    has_hl = rng.random() < 0.28
    if has_hl:
        hl_val = rng.randint(120, 178)
        draw.rectangle([max(0, pad_x - 4), max(0, pad_y - 3), min(w - 1, pad_x + tw + 4), min(h - 1, pad_y + th + 3)], fill=hl_val)

    draw.text((pad_x - bbox[0], pad_y - bbox[1]), text, fill=ink, font=font)

    # 25% mô phỏng gạch chân sát chân chữ (g, p, q, y, ụ, ệ, ặ) để VietOCR không đọc sai dấu nặng/mũ khi có gạch chân
    if rng.random() < 0.25:
        ul_y = min(h - 2, pad_y + th + rng.randint(-1, 2))
        ul_ink = min(145, ink + rng.randint(0, 28))
        draw.line([(pad_x, ul_y), (pad_x + tw, ul_y)], fill=ul_ink, width=rng.choice([1, 2]))

    # 10% mô phỏng mép chữ dòng trên/dưới dính nhẹ vào rìa crop
    if rng.random() < 0.10:
        bleed_txt = random_vietnamese_line(rng, min_words=2, max_words=4, allow_upper=False, allow_numbering=False)
        if rng.random() < 0.5:
            draw.text((pad_x, -int(th * 0.82)), bleed_txt, fill=min(200, ink + 25), font=font)
        else:
            draw.text((pad_x, h - int(th * 0.14)), bleed_txt, fill=min(200, ink + 25), font=font)

    raw_arr = np.array(img, dtype=np.uint8)

    # 38% mô phỏng bóng nếp gấp giấy / bóng gáy sách tối dần về mép phải + mờ tiêu cự nhẹ
    if rng.random() < 0.38:
        if rng.random() < 0.5:
            crease_x = rng.randint(int(w * 0.15), int(w * 0.85))
            crease_w = rng.randint(6, 18)
            xs_grid = np.arange(w, dtype=np.float32)[None, :]
            crease_profile = np.exp(-((xs_grid - crease_x) ** 2) / (2.0 * (crease_w * 0.45) ** 2))
            drop_amt = rng.uniform(22.0, 58.0)
            raw_arr = np.clip(raw_arr.astype(np.float32) - drop_amt * crease_profile, 0.0, 255.0).astype(np.uint8)
        else:
            # Bóng gáy sách tối dần về 1 mép (giống mép phải trang sách c33d6eb5)
            spine_grad = np.linspace(0.0, rng.uniform(35.0, 72.0), w, dtype=np.float32)[None, :]
            if rng.random() < 0.35:
                spine_grad = spine_grad[:, ::-1]
            raw_arr = np.clip(raw_arr.astype(np.float32) - spine_grad, 0.0, 255.0).astype(np.uint8)
        if rng.random() < 0.55:
            raw_arr = cv2.GaussianBlur(raw_arr, (3, 3), sigmaX=rng.uniform(0.60, 1.25))

    gray = apply_camera_optics(raw_arr, rng, np_rng, max_skew_deg=1.6)

    # 50% mô phỏng ảnh sau Soft-Normalize / U-Net v5.1
    if rng.random() < 0.50:
        p92 = max(155.0, float(np.percentile(gray, 92)))
        gray = np.clip((gray.astype(np.float32) / p92) * 248.0, 0.0, 255.0).astype(np.uint8)
        gamma = rng.uniform(0.85, 1.30)
        gray = np.clip(255.0 * np.power(gray.astype(np.float32) / 255.0, gamma), 0.0, 255.0).astype(np.uint8)

    gray = _tight_frame_line_gray(gray, pad_y=4)
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(rgb), text


def preprocess_batch_images(imgs: List[Image.Image], max_w: int = 448) -> torch.Tensor:
    arrays = [process_image(im, 32, 32, max_w) for im in imgs]
    max_cur_w = max(a.shape[2] for a in arrays)
    batch = np.ones((len(arrays), 3, 32, max_cur_w), dtype=np.float32)
    for i, a in enumerate(arrays):
        cw = a.shape[2]
        batch[i, :, :, :cw] = a
    return torch.from_numpy(batch)


def evaluate_cer(
    model, vocab, val_pairs: List[Tuple[Image.Image, str]], device: torch.device
) -> Tuple[float, float, float]:
    """Trả về (CER, Diacritic_Mismatch_Rate, Exact_Line_Accuracy)."""
    model.eval()
    tot_chars = 0
    tot_edits = 0
    base_edits = 0
    exact_ok = 0
    bs = 16
    with torch.no_grad():
        for i in range(0, len(val_pairs), bs):
            chunk = val_pairs[i : i + bs]
            imgs = [p[0] for p in chunk]
            gts = [p[1] for p in chunk]
            x = preprocess_batch_images(imgs).to(device)
            s_toks, _ = translate(x, model, max_seq_length=56)
            preds = vocab.batch_decode(s_toks.tolist())
            for pred, gt in zip(preds, gts):
                pred_s = (pred or "").strip()
                gt_s = gt.strip()
                ed_full = levenshtein_chars(pred_s, gt_s)
                ed_base = levenshtein_chars(_strip_accents(pred_s), _strip_accents(gt_s))
                tot_edits += ed_full
                base_edits += ed_base
                tot_chars += max(1, len(gt_s))
                if pred_s == gt_s:
                    exact_ok += 1
    cer = tot_edits / max(1, tot_chars)
    diacritic_only_err = max(0, tot_edits - base_edits) / max(1, tot_chars)
    exact_acc = exact_ok / max(1, len(val_pairs))
    return cer, diacritic_only_err, exact_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-samples", type=int, default=1600)
    parser.add_argument("--val-samples", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--base-weights", type=str, default="/tmp/vgg_seq2seq.pth")
    args = parser.parse_args()

    torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS", "4")))
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(root_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    out_path = os.path.join(models_dir, "vietocr_camera_ft.pth")

    catalog = discover_font_catalog(os.path.join(models_dir, "fonts"))
    cfg = Cfg.load_config_from_name("vgg_seq2seq")
    cfg["cnn"]["pretrained"] = False
    cfg["device"] = "cpu"
    device = torch.device("cpu")

    model, vocab = build_model(cfg)
    if os.path.exists(args.base_weights):
        model.load_state_dict(torch.load(args.base_weights, map_location=device))
        print(f"[CameraOCR v3] Đã nạp base weights từ {args.base_weights}")

    # Đóng băng 50% lớp đầu của VGG (đặc trưng cạnh cơ bản đã tối ưu, chiếm 75% chi phí backward trên CPU),
    # tinh chỉnh sâu các tầng CNN cấp cao (nhận dạng dấu thanh, khử nền dạ quang, bỏ qua nét gạch chân) + Encoder Seq2Seq,
    # đóng băng Decoder để bảo toàn 100% từ vựng & mô hình ngôn ngữ tiếng Việt gốc.
    all_cnn_params = list(model.cnn.parameters())
    freeze_cut = len(all_cnn_params) // 2
    cnn_params = []
    for idx_p, p in enumerate(all_cnn_params):
        if idx_p < freeze_cut:
            p.requires_grad = False
        else:
            p.requires_grad = True
            cnn_params.append(p)
    enc_params = []
    for name, p in model.transformer.named_parameters():
        if "encoder" in name.lower():
            p.requires_grad = True
            enc_params.append(p)
        else:
            p.requires_grad = False
    model.to(device)

    val_rng = random.Random(31415926)
    val_np = np.random.default_rng(31415926)
    val_pairs = [synthesize_line_sample(catalog, val_rng, val_np) for _ in range(args.val_samples)]

    base_cer, base_der, base_acc = evaluate_cer(model, vocab, val_pairs, device)
    print(
        f"[CameraOCR v3] Baseline TRƯỚC fine-tune trên {len(val_pairs)} dòng camera/highlight/gạch chân: "
        f"CER={base_cer:.4f}, DiacriticErr={base_der:.4f}, ExactAcc={base_acc:.4f}"
    )

    tr_rng = random.Random(20261121)
    tr_np = np.random.default_rng(20261121)
    train_pairs = [synthesize_line_sample(catalog, tr_rng, tr_np) for _ in range(args.train_samples)]

    param_groups = [{"params": cnn_params, "lr": args.lr}]
    if enc_params:
        param_groups.append({"params": enc_params, "lr": args.lr * 0.25})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.1)

    best_cer = base_cer
    saved = False

    for ep in range(1, args.epochs + 1):
        tr_rng.shuffle(train_pairs)
        model.train()
        ep_loss = 0.0
        n_batches = 0
        t0 = time.time()
        for i in range(0, len(train_pairs), args.batch_size):
            chunk = train_pairs[i : i + args.batch_size]
            imgs = [p[0] for p in chunk]
            gts = [p[1] for p in chunk]
            x = preprocess_batch_images(imgs).to(device)

            encoded = [vocab.encode(t) for t in gts]
            max_len = max(len(e) for e in encoded)
            tgt = np.zeros((len(encoded), max_len), dtype=np.int64)
            for r, e in enumerate(encoded):
                tgt[r, : len(e)] = e
            tgt_t = torch.from_numpy(tgt).to(device)
            tgt_inp = tgt_t[:, :-1].transpose(0, 1)  # (T, B)
            tgt_out = tgt_t[:, 1:]  # (B, T)

            optimizer.zero_grad()
            logits = model(x, tgt_inp, tgt_key_padding_mask=None)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1), ignore_index=0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_loss += float(loss.item())
            n_batches += 1
            if n_batches % 10 == 0:
                print(f"  Epoch {ep}/{args.epochs} batch {n_batches} | avg_loss={ep_loss/n_batches:.4f} | elapsed={time.time()-t0:.1f}s")

        scheduler.step()
        val_cer, val_der, val_acc = evaluate_cer(model, vocab, val_pairs, device)
        print(
            f"[CameraOCR v3] Sau Epoch {ep}/{args.epochs}: val_CER={val_cer:.4f} (base={base_cer:.4f}), "
            f"DiacriticErr={val_der:.4f} (base={base_der:.4f}), ExactAcc={val_acc:.4f} (base={base_acc:.4f})"
        )
        if val_cer < best_cer:
            best_cer = val_cer
            torch.save(model.state_dict(), out_path)
            saved = True
            print(f"[CameraOCR v3] Cải thiện CER -> Đã lưu weights mới vào {out_path}!")

    if not saved:
        print("[CameraOCR v3] Baseline weights đã tối ưu nhất trên validation; giữ nguyên base weights.")


if __name__ == "__main__":
    main()
