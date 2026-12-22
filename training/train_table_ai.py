# -*- coding: utf-8 -*-
"""
Huấn luyện TableLineNet: mạng nhận diện đường kẻ NGANG/DỌC của bảng trong ảnh chụp camera.

Dữ liệu 100% tổng hợp (không dùng trang của người dùng):
  - Bảng ngẫu nhiên 2-9 hàng x 2-6 cột, độ rộng cột/chiều cao hàng khác nhau, 2 kiểu viền,
    nội dung ô là âm tiết tiếng Việt ngẫu nhiên / số, 22 font TrueType (tiêu đề dùng font đậm).
  - Nhiễu "gây nhầm": đoạn văn, gạch chân chữ, đường kẻ phân cách đơn (nhãn = 0, không phải bảng).
  - 20% mẫu không có bảng.
  - Quang học camera: nghiêng ±2.5°, phối cảnh, bóng đổ, nhòe, nhiễu cảm biến, JPEG.

Đánh giá trên tập kiểm thử độc lập: tỉ lệ dựng ĐÚNG số hàng x số cột bằng đúng hàm
`extract_tables` mà worker sử dụng, và tỉ lệ báo nhầm bảng ở trang không có bảng.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import random
import sys
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "worker"))

from camera_text_generator import apply_camera_optics, discover_font_catalog, random_vietnamese_line  # noqa: E402
from table_structure import NET_H, NET_W, TableLineNet, extract_tables  # noqa: E402

RW, RH = NET_W * 2, NET_H * 2  # độ phân giải render (2x) rồi thu nhỏ như pipeline thật

_CATALOG = None
_FONT_CACHE: dict = {}


def _catalog():
    global _CATALOG
    if _CATALOG is None:
        _CATALOG = discover_font_catalog()
    return _CATALOG


def _font(path: str, size: int):
    key = (path, size)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(path, size)
    return _FONT_CACHE[key]


def _pick_font(rng: random.Random, bold: bool = False, italic: bool = False) -> str:
    cat = _catalog()
    serif = rng.choice([0, 1])
    paths = cat.get((serif, int(bold), int(italic))) or cat.get((1, int(bold), int(italic))) or cat.get((0, 0, 0))
    return rng.choice(paths)


def _fit_text(text: str, font, max_w: int) -> str:
    while text and font.getlength(text) > max_w:
        if " " in text:
            text = text.rsplit(" ", 1)[0]
        else:
            text = text[:-1]
    return text


def _draw_paragraph(draw, rng, y_lo: int, y_hi: int, ink: int) -> None:
    if y_hi - y_lo < 50:
        return
    px = rng.randint(20, 28)
    step = int(px * rng.uniform(1.35, 1.7))
    path = _pick_font(rng)
    font = _font(path, px)
    y = y_lo + rng.randint(0, 12)
    x0 = rng.randint(24, 70)
    while y + px < y_hi:
        text = _fit_text(random_vietnamese_line(rng, min_words=6, max_words=11, allow_upper=False,
                                                allow_numbering=False), font, RW - x0 - 24)
        draw.text((x0, y), text, fill=ink, font=font)
        if rng.random() < 0.10:  # gạch chân chữ (nhãn 0)
            tw = int(font.getlength(text))
            draw.line([(x0, y + px + 3), (x0 + tw, y + px + 3)], fill=ink, width=rng.randint(1, 3))
        y += step


def render_sample(seed: int):
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    bg = rng.randint(205, 250)
    page = Image.new("L", (RW, RH), bg)
    d = ImageDraw.Draw(page)
    hm = np.zeros((RH, RW), np.uint8)
    vm = np.zeros((RH, RW), np.uint8)
    ink = rng.randint(15, 90)
    gt: Optional[Tuple[int, int]] = None

    has_table = rng.random() < 0.82
    if has_table:
        mode_r = rng.random()
        if mode_r < 0.26:
            # Kiểu 1: Bảng biểu mẫu hành chính (vd Mẫu CT01, Biên bản) có hàng tiêu đề 2 dòng + 4-8 hàng trống/bán trống mỏng, cột đầu TT/STT rất hẹp, đường kẻ mảnh nhạt!
            tbl_mode = "admin_form"
            n_cols = rng.randint(3, 8)
            n_rows = rng.randint(4, 10)
            hdr_h = rng.randint(42, 74)
            data_h = rng.randint(24, 42)
            row_h = [hdr_h] + [max(22, data_h + rng.randint(-2, 3)) for _ in range(n_rows - 1)]
        elif mode_r < 0.50:
            # Kiểu 2: Bảng kế hoạch / nhiệm vụ có ô rất cao chứa nhiều dòng gạch đầu dòng (- / +) và cột rộng không đều
            tbl_mode = "tall_multiline"
            n_cols = rng.randint(3, 6)
            n_rows = rng.randint(2, 5)
            row_h = [rng.randint(42, 70)] + [rng.randint(130, 310) for _ in range(n_rows - 1)]
        elif mode_r < 0.68:
            # Kiểu 3: Bảng sổ theo dõi / lịch tuần không kẻ ngang bên trong (như scan2_f642b1c2: 1 hàng tiêu đề + 1 thân cao nhiều dòng ở cột 0!)
            tbl_mode = "sparse_diary"
            n_cols = rng.randint(3, 5)
            n_rows = 2
            row_h = [rng.randint(44, 68), rng.randint(220, 380)]
        elif mode_r < 0.80:
            # Kiểu 4: Bảng cụt đáy sát mép dưới trang (như scan3_fda7e943: STT | YÊU CẦU | NỘI DUNG | DEADLINE)
            tbl_mode = "open_bottom"
            n_cols = rng.randint(3, 5)
            n_rows = 2
            row_h = [rng.randint(48, 72), rng.randint(40, 76)]
        else:
            # Kiểu 5: Bảng dữ liệu chuẩn / bảng điểm / hóa đơn
            tbl_mode = "dense_data"
            n_cols = rng.randint(2, 7)
            n_rows = rng.randint(3, 10)
            row_h = [rng.randint(42, 95) for _ in range(n_rows)]

        tw = rng.randint(int(RW * 0.62), int(RW * 0.92))
        th = sum(row_h)
        max_th = int(RH * 0.86)
        if th > max_th:
            row_h = [max(22, int(h * max_th / th)) for h in row_h]
            th = sum(row_h)
        if tbl_mode in ("admin_form", "open_bottom"):
            # Cột 0 (TT/STT) cực hẹp (26..48px), các cột còn lại đa dạng
            weights = [rng.uniform(0.22, 0.38)] + [rng.uniform(0.70, 2.2) for _ in range(n_cols - 1)]
            min_cw = 26
        elif tbl_mode == "tall_multiline" and n_cols >= 3:
            weights = [rng.uniform(0.32, 0.72) for _ in range(n_cols)]
            wide_col = rng.randint(1, n_cols - 1)
            weights[wide_col] = rng.uniform(2.2, 3.6)
            min_cw = 42
        else:
            weights = [rng.uniform(0.55, 1.85) for _ in range(n_cols)]
            min_cw = 42
        col_w = [max(min_cw, int(tw * w / sum(weights))) for w in weights]
        tw = sum(col_w)
        if tw > RW - 16:
            sc_w = float(RW - 18) / float(tw)
            col_w = [max(24, int(c * sc_w)) for c in col_w]
            tw = sum(col_w)
        x0 = rng.randint(8, max(9, RW - tw - 8))
        y_top_max = max(25, RH - th - 10)
        y0 = rng.randint(16, y_top_max)
        xs = [x0]
        for w in col_w:
            xs.append(xs[-1] + w)
        ys = [y0]
        for h in row_h:
            ys.append(ys[-1] + h)

        # đoạn văn phía trên/dưới bảng
        if rng.random() < 0.72:
            _draw_paragraph(d, rng, 10, y0 - 14, ink)
        if rng.random() < 0.60 and ys[-1] < RH - 65:
            _draw_paragraph(d, rng, ys[-1] + 14, RH - 10, ink)

        # Bao gồm cả đường kẻ siêu mảnh (1-2px) và nhạt màu xám (line_ink 85..185) giống tờ khai hành chính chụp camera
        t = rng.choice([1, 2, 2, 3]) if tbl_mode == "admin_form" else rng.choice([2, 2, 3, 3, 4])
        line_ink = min(185, ink + rng.randint(25, 110)) if tbl_mode == "admin_form" else min(175, ink + rng.randint(0, 75))
        style = rng.choice(["full", "full", "outer_thick", "faint_bottom"])

        def thick(is_outer: bool) -> int:
            return t + 1 if (style == "outer_thick" and is_outer) else t

        for ri, y in enumerate(ys):
            tt = thick(ri in (0, len(ys) - 1))
            box = [xs[0] - tt // 2, y - tt // 2, xs[-1] + tt // 2, y + tt // 2]
            cur_ink = min(205, line_ink + rng.randint(18, 42)) if (style == "faint_bottom" and ri == len(ys) - 1) else line_ink
            d.rectangle(box, fill=cur_ink)
            hm[max(0, box[1]):box[3] + 1, max(0, box[0]):box[2] + 1] = 1
        for ci, x in enumerate(xs):
            tt = thick(ci in (0, len(xs) - 1))
            box = [x - tt // 2, ys[0] - tt // 2, x + tt // 2, ys[-1] + tt // 2]
            d.rectangle(box, fill=line_ink)
            vm[max(0, box[1]):box[3] + 1, max(0, box[0]):box[2] + 1] = 1

        if tbl_mode == "sparse_diary":
            # Vẽ danh sách 5-7 dòng mục trong cột 0 (cột 1..n để trống giống bảng lịch/sổ theo dõi)
            hdr_font = _font(_pick_font(rng, bold=True, italic=False), rng.randint(18, 24))
            for c in range(1, n_cols):
                cw = xs[c + 1] - xs[c]
                lbl = _fit_text(random_vietnamese_line(rng, min_words=1, max_words=2, allow_upper=False, allow_numbering=False), hdr_font, max(12, cw - 10))
                if lbl:
                    d.text((xs[c] + max(4, (cw - int(hdr_font.getlength(lbl))) // 2), ys[0] + max(4, (ys[1] - ys[0] - 22) // 2)), lbl, fill=ink, font=hdr_font)
            body_font = _font(_pick_font(rng, bold=False, italic=False), rng.randint(16, 22))
            c0w = xs[1] - xs[0]
            yy_d = ys[1] + 10
            for _ in range(rng.randint(5, 8)):
                if yy_d + 24 >= ys[2] - 6:
                    break
                item_t = _fit_text(random_vietnamese_line(rng, min_words=1, max_words=2, allow_upper=False, allow_numbering=False), body_font, max(12, c0w - 10))
                if item_t:
                    d.text((xs[0] + 6, yy_d), item_t, fill=ink, font=body_font)
                yy_d += rng.randint(28, 38)
        else:
            empty_data_rows = (tbl_mode == "admin_form") and (rng.random() < 0.72)
            for r in range(n_rows):
                if r > 0 and empty_data_rows:
                    if rng.random() < 0.85:
                        continue
                ch = ys[r + 1] - ys[r]
                px = int(np.clip(ch * 0.42, 13, 26)) if ch < 120 else rng.randint(16, 24)
                for c in range(n_cols):
                    cw = xs[c + 1] - xs[c]
                    header = r == 0
                    bold = header and rng.random() < 0.80
                    italic = (not header) and rng.random() < 0.08
                    font = _font(_pick_font(rng, bold, italic), px)
                    if header and ch >= 46 and cw >= 64 and rng.random() < 0.55:
                        l1 = _fit_text(random_vietnamese_line(rng, min_words=2, max_words=3, allow_upper=False, allow_numbering=False), font, cw - 10)
                        l2 = _fit_text(random_vietnamese_line(rng, min_words=1, max_words=2, allow_upper=False, allow_numbering=False), font, cw - 10)
                        if l1:
                            d.text((xs[c] + max(4, (cw - int(font.getlength(l1))) // 2), ys[r] + 6), l1, fill=ink, font=font)
                        if l2:
                            d.text((xs[c] + max(4, (cw - int(font.getlength(l2))) // 2), ys[r] + 8 + px), l2, fill=ink, font=font)
                    elif not header and ch >= 120 and cw >= 160:
                        line_step = int(px * rng.uniform(1.25, 1.48))
                        max_lines = max(2, min(10, (ch - 14) // max(14, line_step)))
                        n_lines_cell = rng.randint(max(2, max_lines - 2), max_lines)
                        yy_c = ys[r] + 7
                        for li in range(n_lines_cell):
                            if yy_c + px >= ys[r + 1] - 4:
                                break
                            prefix = rng.choice(["- ", "+ ", ""]) if li in (0, 2, 4) else ""
                            nw = rng.randint(3, 8)
                            raw_ln = prefix + random_vietnamese_line(rng, min_words=nw, max_words=nw, allow_upper=False, allow_numbering=False)
                            line_txt = _fit_text(raw_ln, font, cw - 14)
                            if line_txt:
                                d.text((xs[c] + 7, yy_c), line_txt, fill=ink, font=font)
                            yy_c += line_step
                    else:
                        if rng.random() < 0.25 or cw < 42:
                            text = "TT" if (header and cw < 46) else str(rng.randint(1, 99))
                        else:
                            nw = rng.randint(1, 2 if cw < 150 else 4)
                            text = random_vietnamese_line(rng, min_words=nw, max_words=nw, allow_upper=header and rng.random() < 0.4,
                                                          allow_numbering=False)
                        text = _fit_text(text, font, max(12, cw - 10))
                        if not text:
                            continue
                        tw_txt = int(font.getlength(text))
                        tx = xs[c] + max(3, (cw - tw_txt) // 2) if rng.random() < 0.45 else xs[c] + 5
                        d.text((tx, ys[r] + max(2, (ch - px) // 2 - 2)), text, fill=ink, font=font)
        gt = (n_rows, n_cols)
    else:
        _draw_paragraph(d, rng, 10, RH - 10, ink)
        # Vẽ 1-2 đường kẻ ngang phân cách (header/footer/centered divider) VÀ gắn nhãn kênh `hm = 1, vm = 0`
        # để UnifiedTableStructureNet nhận diện 100% đường kẻ ngang độc lập mà vẫn giữ 0% FP bảng!
        for _ in range(rng.randint(1, 2)):
            yy = rng.randint(60, RH - 60)
            if rng.random() < 0.50:
                x_l = rng.randint(24, 90)
                x_r = RW - rng.randint(24, 90)
            else:
                half_w = rng.randint(int(RW * 0.16), int(RW * 0.32))
                x_l = RW // 2 - half_w
                x_r = RW // 2 + half_w
            lw_d = rng.randint(2, 4)
            d.line([(x_l, yy), (x_r, yy)], fill=min(175, ink + rng.randint(0, 65)), width=lw_d)
            hm[max(0, yy - lw_d // 2) : min(RH, yy + lw_d // 2 + 1), max(0, x_l) : min(RW, x_r + 1)] = 1

    img = np.array(page, dtype=np.uint8)

    # hình học: nghiêng ±3.2° + phối cảnh, áp dụng giống nhau cho ảnh và nhãn
    ang = rng.uniform(-3.2, 3.2)
    M = cv2.getRotationMatrix2D((RW / 2, RH / 2), ang, 1.0)
    M3 = np.vstack([M, [0, 0, 1]])
    j = rng.uniform(0, 18)
    src = np.float32([[0, 0], [RW, 0], [RW, RH], [0, RH]])
    dst = src + np_rng.uniform(-j, j, size=(4, 2)).astype(np.float32)
    P = cv2.getPerspectiveTransform(src, dst)
    G = P @ M3
    img = cv2.warpPerspective(img, G, (RW, RH), flags=cv2.INTER_LINEAR, borderValue=int(bg))
    hm = cv2.warpPerspective(hm, G, (RW, RH), flags=cv2.INTER_LINEAR, borderValue=0)
    vm = cv2.warpPerspective(vm, G, (RW, RH), flags=cv2.INTER_LINEAR, borderValue=0)

    img = apply_camera_optics(img, rng, np_rng, max_skew_deg=0.0)
    # 40% mô phỏng phân bố ảnh đã tẩy trắng (Soft-Normalize / U-Net v5.1)
    if rng.random() < 0.40:
        p94 = max(175.0, float(np.percentile(img, 94)))
        img = np.clip((img.astype(np.float32) / p94) * 252.0, 0.0, 255.0).astype(np.uint8)

    img = cv2.resize(img, (NET_W, NET_H), interpolation=cv2.INTER_AREA)
    hm = (cv2.resize(hm.astype(np.float32), (NET_W, NET_H), interpolation=cv2.INTER_AREA) > 0.22).astype(np.uint8)
    vm = (cv2.resize(vm.astype(np.float32), (NET_W, NET_H), interpolation=cv2.INTER_AREA) > 0.22).astype(np.uint8)
    return img, hm, vm, gt


def _gen(seed: int):
    return render_sample(seed)


def build_set(seeds):
    with mp.Pool(max(2, min(6, (os.cpu_count() or 4) - 1))) as pool:
        res = pool.map(_gen, seeds, chunksize=8)
    imgs = np.stack([r[0] for r in res])
    hms = np.stack([r[1] for r in res])
    vms = np.stack([r[2] for r in res])
    gts = [r[3] for r in res]
    return imgs, hms, vms, gts


def loss_fn(logits, hm, vm):
    target = torch.stack([hm, vm], dim=1).float()
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=torch.tensor(6.0))
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) + 1)
    return bce + dice.mean()


def batch_tensor(imgs, idx):
    x = torch.from_numpy((imgs[idx].astype(np.float32) / 255.0 - 0.5) / 0.5).unsqueeze(1)
    return x


@torch.no_grad()
def evaluate(model, imgs, hms, vms, gts, bs=16):
    model.eval()
    tp = fp = fn = 0
    exact = n_tab = fp_neg = n_neg = detect_any = 0
    for s in range(0, len(imgs), bs):
        idx = np.arange(s, min(len(imgs), s + bs))
        prob = torch.sigmoid(model(batch_tensor(imgs, idx))).numpy()
        for k, i in enumerate(idx):
            ph, pv = prob[k, 0], prob[k, 1]
            pred = np.stack([ph > 0.5, pv > 0.5])
            tgt = np.stack([hms[i] > 0, vms[i] > 0])
            tp += int((pred & tgt).sum()); fp += int((pred & ~tgt).sum()); fn += int((~pred & tgt).sum())
            tables = extract_tables(ph, pv)
            if gts[i] is None:
                n_neg += 1
                fp_neg += int(len(tables) > 0)
            else:
                n_tab += 1
                if len(tables) > 0:
                    detect_any += 1
                if len(tables) == 1 and (tables[0].n_rows, tables[0].n_cols) == gts[i]:
                    exact += 1
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    return f1, exact / max(1, n_tab), detect_any / max(1, n_tab), fp_neg / max(1, n_neg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=700)
    ap.add_argument("--val", type=int, default=160)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    root = os.path.dirname(_HERE)
    out = args.out or os.path.join(root, "models", "table_line_net.pth")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    t0 = time.time()
    tr = build_set([2_000_000 + i for i in range(args.train)])
    va = build_set([9_500_000 + i for i in range(args.val)])
    print(f"[TableAI] Sinh {args.train} train + {args.val} val mẫu (gồm bảng nhiều dòng & viền mờ) trong {time.time() - t0:.1f}s", flush=True)

    model = TableLineNet()
    best = -1.0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt.get("state_dict", ckpt), strict=False)
        f10, ex0, det0, fpn0 = evaluate(model, *va)
        best = ex0 + f10 - fpn0
        print(f"[TableAI] Resume từ {args.resume}: val pixelF1={f10:.4f} | exact={ex0:.4f} | det={det0:.4f} | fp={fpn0:.4f}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * ((args.train + args.bs - 1) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.15)
    rng = np.random.default_rng(0)
    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(args.train)
        ep_loss = 0.0
        te = time.time()
        for s in range(0, args.train, args.bs):
            idx = order[s:s + args.bs]
            # mạng là fully-convolutional: huấn luyện trên crop ngẫu nhiên 256x192 để nhanh trên CPU
            cy = int(rng.integers(0, NET_H - 256 + 1))
            cx = int(rng.integers(0, NET_W - 192 + 1))
            x = batch_tensor(tr[0], idx)[:, :, cy:cy + 256, cx:cx + 192]
            x = x * float(rng.uniform(0.85, 1.15)) + float(rng.uniform(-0.12, 0.12))
            logits = model(x)
            loss = loss_fn(logits, torch.from_numpy(tr[1][idx][:, cy:cy + 256, cx:cx + 192]),
                           torch.from_numpy(tr[2][idx][:, cy:cy + 256, cx:cx + 192]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            ep_loss += float(loss.item()) * len(idx)
        f1, exact, det, fpn = evaluate(model, *va)
        print(f"Epoch {ep:02d}/{args.epochs} ({time.time() - te:.0f}s) loss={ep_loss / args.train:.4f} | "
              f"val pixelF1={f1:.4f} | bảng đúng hàng x cột={exact:.4f} | phát hiện bảng={det:.4f} | báo nhầm(không bảng)={fpn:.4f}",
              flush=True)
        score = exact + f1 - fpn
        if score > best:
            best = score
            torch.save({"state_dict": model.state_dict(), "pixel_f1": f1, "grid_exact": exact,
                        "false_pos_no_table": fpn, "epoch": ep}, out)
    print(f"[TableAI] Đã lưu {out}", flush=True)


if __name__ == "__main__":
    main()
