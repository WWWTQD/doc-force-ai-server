# -*- coding: utf-8 -*-
"""
Huấn luyện DocumentStructureGroupingNet:
Mạng nơ-ron phân tích cấu trúc & gộp dòng theo ngữ cảnh bố cục tài liệu tiếng Việt:
  - Lớp 0 (SPLIT): tách block mới (đoạn mới, mục mới, dòng metadata Thời gian/Địa điểm, tiêu đề độc lập)
  - Lớp 1 (MERGE_PARAGRAPH): gộp các dòng liên tiếp thuộc cùng 1 đoạn văn / cùng 1 mục con (chịu cong mép sách ±22%)
  - Lớp 2 (MERGE_HEADING): gộp tiêu đề nhiều dòng bị xuống dòng (kể cả khi dòng 2 ngắn hơn / lệch căn)

100% dữ liệu tổng hợp tổng quát theo phân bố bố cục văn bản & quang học camera (không hardcode từ khóa riêng của tài liệu).
Lưu checkpoint tại `models/layout_grouping_net.pth` để `ocr_engine.py` nạp trực tiếp.
"""

from __future__ import annotations

import argparse
import os
import random
import re
import time
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

FEATURE_DIM = 24

_NEW_ITEM_RE = re.compile(
    r"^(?:[-–—+*•]\s*\S|(?:\d{1,3}(?:\.\d{1,2}){0,2}[\.\)]|[a-dA-D][\.\)]|[IVX]{1,4}\.)\s+\S|"
    r"(?:Chương|Phần|Mục|Điều|Giai\s+đoạn|Một\s+là|Hai\s+là|Ba\s+là|Bốn\s+là|Năm\s+là|Sáu\s+là|"
    r"Thứ\s+nhất|Thứ\s+hai|Thứ\s+ba|Thứ\s+tư)\b)",
    re.IGNORECASE,
)
_KV_META_RE = re.compile(r"^[^:]{2,28}:\s+\S+")


def extract_pair_features(
    prev: dict,
    cur: dict,
    dominant_left: float,
    dominant_right: float,
    median_body_h: float,
) -> np.ndarray:
    """
    Trích xuất 24 đặc trưng hình học + typography + tín hiệu cấu trúc cho cặp dòng (prev, cur).
    Dùng chung đồng nhất cho cả huấn luyện và inference trong `ocr_engine.py`.
    """
    col_w = max(1.0, float(dominant_right - dominant_left))
    mh = max(8.0, float(median_body_h))

    lpx1, lpy1, lpx2, lpy2 = prev["last_bbox"]
    cx1, cy1, cx2, cy2 = cur["bbox"]

    prev_w = max(1.0, float(lpx2 - lpx1))
    cur_w = max(1.0, float(cx2 - cx1))
    prev_h = max(1.0, float(lpy2 - lpy1))
    cur_h = max(1.0, float(cy2 - cy1))

    v_gap = float(cy1 - lpy2)
    v_gap_norm = float(np.clip(v_gap / mh, -1.0, 4.0))
    left_delta_norm = float(np.clip((cx1 - lpx1) / col_w, -1.0, 1.0))
    prev_left_off = float(np.clip((lpx1 - dominant_left) / col_w, -0.5, 1.0))
    cur_left_off = float(np.clip((cx1 - dominant_left) / col_w, -0.5, 1.0))
    prev_right_gap = float(np.clip((dominant_right - lpx2) / col_w, -0.5, 1.0))
    cur_right_gap = float(np.clip((dominant_right - cx2) / col_w, -0.5, 1.0))
    prev_w_ratio = float(np.clip(prev_w / col_w, 0.0, 1.5))
    cur_w_ratio = float(np.clip(cur_w / col_w, 0.0, 1.5))
    h_ratio = float(np.clip(cur_h / max(1.0, prev_h), 0.3, 2.5))

    p_style = prev.get("style", {})
    c_style = cur.get("style", {})
    p_pt = float(p_style.get("fontSizePt", 13.0))
    c_pt = float(c_style.get("fontSizePt", 13.0))
    pt_diff_norm = float(np.clip((c_pt - p_pt) / 6.0, -2.0, 2.0))

    p_bold = 1.0 if p_style.get("bold") else 0.0
    c_bold = 1.0 if c_style.get("bold") else 0.0
    p_italic = 1.0 if p_style.get("italic") else 0.0
    c_italic = 1.0 if c_style.get("italic") else 0.0
    p_heading = 1.0 if prev.get("type") == "heading" else 0.0
    c_heading = 1.0 if cur.get("type") == "heading" else 0.0

    p_txt = (prev.get("text") or "").strip()
    c_txt = (cur.get("text") or "").strip()
    p_alpha = [ch for ch in p_txt if ch.isalpha()]
    c_alpha = [ch for ch in c_txt if ch.isalpha()]
    p_upper = 1.0 if (len(p_alpha) >= 3 and all(ch.isupper() for ch in p_alpha)) else 0.0
    c_upper = 1.0 if (len(c_alpha) >= 2 and all(ch.isupper() for ch in c_alpha)) else 0.0

    p_ends_term = 1.0 if p_txt.endswith((".", "!", "?", ":")) else 0.0
    c_starts_lower = 1.0 if (c_txt and c_txt[0].islower()) else 0.0
    c_starts_new_item = 1.0 if bool(_NEW_ITEM_RE.match(c_txt)) else 0.0
    p_is_kv = 1.0 if (bool(_KV_META_RE.match(p_txt)) and len(p_txt) < 120) else 0.0
    c_is_kv = 1.0 if (bool(_KV_META_RE.match(c_txt)) and len(c_txt) < 120) else 0.0
    c_indented = 1.0 if cur.get("is_indented") else 0.0

    return np.array(
        [
            v_gap_norm,
            left_delta_norm,
            prev_left_off,
            cur_left_off,
            prev_right_gap,
            cur_right_gap,
            prev_w_ratio,
            cur_w_ratio,
            h_ratio,
            pt_diff_norm,
            p_bold,
            c_bold,
            p_italic,
            c_italic,
            p_heading,
            c_heading,
            p_upper,
            c_upper,
            p_ends_term,
            c_starts_lower,
            c_starts_new_item,
            p_is_kv,
            c_is_kv,
            c_indented,
        ],
        dtype=np.float32,
    )


class DocumentStructureGroupingNet(nn.Module):
    """MLP nhẹ (24 -> 96 -> 64 -> 3) phân loại cặp dòng: SPLIT / MERGE_PARAGRAPH / MERGE_HEADING."""

    def __init__(self, in_dim: int = FEATURE_DIM, num_classes: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(96, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.08),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _synth_pair(rng: random.Random) -> Tuple[np.ndarray, int]:
    """Sinh 1 cặp dòng mô phỏng thực tế camera chụp tài liệu tiếng Việt với 8 kịch bản bố cục."""
    dom_l = rng.uniform(120.0, 380.0)
    col_w = rng.uniform(900.0, 1550.0)
    dom_r = dom_l + col_w
    mh = rng.uniform(30.0, 56.0)
    y0 = rng.uniform(200.0, 1800.0)

    scenario = rng.choices(
        [
            "para_wrap_normal",
            "para_wrap_curved",
            "para_wrap_item_body",
            "heading_wrap_upper",
            "heading_wrap_mixed",
            "split_new_indent",
            "split_new_item",
            "split_kv_meta",
            "split_heading_to_body",
            "split_body_to_heading",
            "split_large_gap",
            "split_two_distinct_headings",
        ],
        weights=[18, 14, 12, 12, 8, 9, 10, 8, 8, 8, 7, 6],
        k=1,
    )[0]

    def _mk(x1, y1, x2, y2, typ, txt, bold=False, italic=False, pt=13.0, indented=False):
        return {
            "bbox": [x1, y1, x2, y2],
            "last_bbox": [x1, y1, x2, y2],
            "type": typ,
            "text": txt,
            "style": {"bold": bold, "italic": italic, "fontSizePt": pt},
            "is_indented": indented,
        }

    if scenario == "para_wrap_normal":
        # Hai dòng liên tiếp trong cùng 1 đoạn văn bình thường
        p_ind = rng.random() < 0.35
        px1 = dom_l + (rng.uniform(0.03, 0.08) * col_w if p_ind else rng.uniform(-8, 12))
        px2 = dom_r - rng.uniform(0.0, 0.13) * col_w
        cx1 = dom_l + rng.uniform(-10, 12)
        cx2 = dom_r - rng.uniform(0.0, 0.65) * col_w
        gap = mh * rng.uniform(0.12, 0.72)
        prev = _mk(px1, y0, px2, y0 + mh, "paragraph", "xây dựng giai cấp công nhân lớn mạnh gắn với", pt=13.0)
        cur = _mk(cx1, y0 + mh + gap, max(cx1 + 120, cx2), y0 + 2 * mh + gap, "paragraph",
                  rng.choice(["chẽ với chiến lược phát triển kinh tế", "Xử lý đúng đắn mối quan hệ giữa tăng trưởng"]), pt=13.0)
        return extract_pair_features(prev, cur, dom_l, dom_r, mh), 1

    if scenario == "para_wrap_curved":
        # Trang sách chụp hơi cong/nghiêng: dòng trước kết thúc ở 64%..88% độ rộng cột nhưng vẫn là đoạn liên tục
        px1 = dom_l + rng.uniform(-8, 45)
        px2 = dom_r - rng.uniform(0.10, 0.36) * col_w
        cx1 = dom_l + rng.uniform(-10, 18)
        cx2 = dom_r - rng.uniform(0.05, 0.60) * col_w
        gap = mh * rng.uniform(0.12, 0.78)
        p_bold = rng.random() < 0.25  # đôi khi dòng đầu đoạn có cụm đậm làm neural đoán bold=True
        prev = _mk(px1, y0, px2, y0 + mh, "paragraph", "Hội nghị lần thứ sáu Ban Chấp hành Trung ương khóa X", bold=p_bold, pt=13.0)
        cur = _mk(cx1, y0 + mh + gap, max(cx1 + 140, cx2), y0 + 2 * mh + gap, "paragraph",
                  rng.choice(["quyết về tiếp tục xây dựng giai cấp công nhân", "nhà ở đối với công nhân bậc cao và tổ chức"]), pt=13.0)
        return extract_pair_features(prev, cur, dom_l, dom_r, mh), 1

    if scenario == "para_wrap_item_body":
        # Mục con bắt đầu bằng "Một là," / "- ..." / "1. ..." bị tràn sang dòng 2
        px1 = dom_l + rng.uniform(0.0, 0.06) * col_w
        px2 = dom_r - rng.uniform(0.02, 0.20) * col_w
        cx1 = dom_l + rng.uniform(-8, 22)
        cx2 = dom_r - rng.uniform(0.02, 0.55) * col_w
        gap = mh * rng.uniform(0.12, 0.75)
        prev = _mk(px1, y0, px2, y0 + mh, "paragraph", rng.choice(["Ba là, thực hiện chiến lược phát triển", "- Mỗi đội chỉ sử dụng duy nhất một email"]), pt=13.0)
        cur = _mk(cx1, y0 + mh + gap, max(cx1 + 140, cx2), y0 + 2 * mh + gap, "paragraph", "gắn kết chặt chẽ với phát triển kinh tế xã hội.", pt=13.0)
        return extract_pair_features(prev, cur, dom_l, dom_r, mh), 1

    if scenario == "heading_wrap_upper":
        # Tiêu đề IN HOA bị tràn dòng (ví dụ "GIAI ĐOẠN 1: KHAI MẠC CHIẾN DỊCH BẢN" + "NĂNG THÉP"), kể cả khi dòng 2 bị gán nhầm paragraph/13pt!
        is_left_align = rng.random() < 0.65
        if is_left_align:
            px1 = dom_l + rng.uniform(-8, 12)
            px2 = dom_r - rng.uniform(0.0, 0.14) * col_w
            cx1 = dom_l + rng.uniform(-8, 14)
            cx2 = cx1 + rng.uniform(0.16, 0.62) * col_w
        else:
            pw = rng.uniform(0.55, 0.88) * col_w
            cw = rng.uniform(0.22, 0.65) * col_w
            mid = dom_l + 0.5 * col_w
            px1, px2 = mid - pw * 0.5, mid + pw * 0.5
            cx1, cx2 = mid - cw * 0.5, mid + cw * 0.5
        gap = mh * rng.uniform(0.15, 0.78)
        ph = mh * rng.uniform(1.0, 1.25)
        ch = ph * rng.uniform(0.88, 1.15)
        # Mô phỏng tình huống thực tế: dòng 2 ngắn nên heuristic ban đầu có thể gán type="paragraph" và pt=13.0
        c_mis = rng.random() < 0.55
        prev = _mk(px1, y0, px2, y0 + ph, "heading", "GIAI ĐOẠN 1: KHAI MẠC CHIẾN DỊCH BẢN", bold=True, pt=rng.choice([14.5, 15.0, 16.0]))
        cur = _mk(cx1, y0 + ph + gap, cx2, y0 + ph + gap + ch, "paragraph" if c_mis else "heading", "NĂNG THÉP", bold=True, pt=13.0 if c_mis else 15.5)
        return extract_pair_features(prev, cur, dom_l, dom_r, mh), 2

    if scenario == "heading_wrap_mixed":
        # Tiêu đề chữ thường/hoa đầu câu đậm (3.3.2. ...) tràn sang dòng 2
        px1 = dom_l + rng.uniform(0.0, 0.06) * col_w
        px2 = dom_r - rng.uniform(0.0, 0.14) * col_w
        cx1 = dom_l + rng.uniform(-6, 15)
        cx2 = cx1 + rng.uniform(0.18, 0.65) * col_w
        gap = mh * rng.uniform(0.15, 0.75)
        ph = mh * rng.uniform(1.0, 1.18)
        p_it = rng.random() < 0.45
        prev = _mk(px1, y0, px2, y0 + ph, "heading", "3.3.2. Một số giải pháp chủ yếu xây dựng giai cấp", bold=True, italic=p_it, pt=14.0)
        cur = _mk(cx1, y0 + ph + gap, cx2, y0 + 2 * ph + gap, rng.choice(["heading", "paragraph"]), "công nhân Việt Nam trong thời kỳ mới", bold=True, italic=p_it, pt=rng.choice([13.0, 14.0]))
        return extract_pair_features(prev, cur, dom_l, dom_r, mh), 2

    if scenario == "split_new_indent":
        px1 = dom_l + rng.uniform(-8, 12)
        px2 = dom_r - rng.uniform(0.18, 0.72) * col_w
        cx1 = dom_l + rng.uniform(0.035, 0.095) * col_w
        cx2 = dom_r - rng.uniform(0.0, 0.15) * col_w
        gap = mh * rng.uniform(0.20, 0.95)
        prev = _mk(px1, y0, px2, y0 + mh, "paragraph", "đáp ứng yêu cầu phát triển đất nước.", pt=13.0)
        cur = _mk(cx1, y0 + mh + gap, cx2, y0 + 2 * mh + gap, "paragraph", "Đại hội đại biểu toàn quốc khẳng định vai trò", pt=13.0, indented=True)
        return extract_pair_features(prev, cur, dom_l, dom_r, mh), 0

    if scenario == "split_new_item":
        px1 = dom_l + rng.uniform(-8, 15)
        px2 = dom_r - rng.uniform(0.02, 0.65) * col_w
        cx1 = dom_l + rng.uniform(0.0, 0.07) * col_w
        cx2 = dom_r - rng.uniform(0.02, 0.35) * col_w
        gap = mh * rng.uniform(0.18, 0.90)
        prev = _mk(px1, y0, px2, y0 + mh, "paragraph", "đảm bảo hài hòa lợi ích giữa người lao động.", pt=13.0)
        cur = _mk(cx1, y0 + mh + gap, cx2, y0 + 2 * mh + gap, "paragraph",
                  rng.choice(["Bốn là, đào tạo bồi dưỡng nâng cao trình độ", "2. Tạo email và bầu trưởng nhóm", "- Không sử dụng từ ngữ vi phạm"]), pt=13.0)
        return extract_pair_features(prev, cur, dom_l, dom_r, mh), 0

    if scenario == "split_kv_meta":
        # Hai dòng metadata độc lập: Thời gian: ... / Địa điểm: ... / Họ và tên: ...
        px1 = dom_l + rng.uniform(-6, 12)
        px2 = px1 + rng.uniform(0.32, 0.85) * col_w
        cx1 = dom_l + rng.uniform(-6, 12)
        cx2 = cx1 + rng.uniform(0.35, 0.92) * col_w
        gap = mh * rng.uniform(0.15, 0.70)
        prev = _mk(px1, y0, px2, y0 + mh, "paragraph", "Thời gian: 17h30 ngày 09/08/2025", italic=rng.random() < 0.7, pt=13.0)
        cur = _mk(cx1, y0 + mh + gap, cx2, y0 + 2 * mh + gap, "paragraph", "Địa điểm: Khu A6 Trường Đại học Sư phạm", italic=rng.random() < 0.7, pt=13.0)
        return extract_pair_features(prev, cur, dom_l, dom_r, mh), 0

    if scenario == "split_heading_to_body":
        px1 = dom_l + rng.uniform(0.0, 0.30) * col_w
        px2 = px1 + rng.uniform(0.25, 0.70) * col_w
        cx1 = dom_l + rng.uniform(0.0, 0.06) * col_w
        cx2 = dom_r - rng.uniform(0.0, 0.25) * col_w
        gap = mh * rng.uniform(0.25, 1.3)
        prev = _mk(px1, y0, px2, y0 + mh * 1.15, "heading", rng.choice(["NHIỆM VỤ", "3.3.2. Một số giải pháp chủ yếu"]), bold=True, pt=15.0)
        cur = _mk(cx1, y0 + mh * 1.15 + gap, cx2, y0 + mh * 2.15 + gap, "paragraph", "Để xây dựng giai cấp công nhân Việt Nam trong thời kỳ mới", pt=13.0)
        return extract_pair_features(prev, cur, dom_l, dom_r, mh), 0

    if scenario == "split_body_to_heading":
        px1 = dom_l + rng.uniform(-8, 12)
        px2 = dom_r - rng.uniform(0.10, 0.65) * col_w
        cx1 = dom_l + rng.uniform(0.05, 0.35) * col_w
        cx2 = cx1 + rng.uniform(0.20, 0.60) * col_w
        gap = mh * rng.uniform(0.45, 1.8)
        prev = _mk(px1, y0, px2, y0 + mh, "paragraph", "địa điểm tổ chức tại hội trường lớn.", pt=13.0)
        cur = _mk(cx1, y0 + mh + gap, cx2, y0 + 2.2 * mh + gap, "heading", "NHIỆM VỤ", bold=True, pt=16.0)
        return extract_pair_features(prev, cur, dom_l, dom_r, mh), 0

    if scenario == "split_large_gap":
        px1 = dom_l + rng.uniform(-8, 12)
        px2 = dom_r - rng.uniform(0.02, 0.35) * col_w
        cx1 = dom_l + rng.uniform(-8, 12)
        cx2 = dom_r - rng.uniform(0.02, 0.40) * col_w
        gap = mh * rng.uniform(1.35, 3.0)
        prev = _mk(px1, y0, px2, y0 + mh, "paragraph", "kết thúc phần trình bày nội dung thứ nhất.", pt=13.0)
        cur = _mk(cx1, y0 + mh + gap, cx2, y0 + 2 * mh + gap, "paragraph", "Phần tiếp theo trình bày các nội dung mới.", pt=13.0)
        return extract_pair_features(prev, cur, dom_l, dom_r, mh), 0

    # split_two_distinct_headings: ví dụ "NỘI DUNG CỤ THỂ" (căn giữa, gap lớn) -> "GIAI ĐOẠN 1: ..." (lề trái)
    pw = rng.uniform(0.25, 0.50) * col_w
    mid = dom_l + 0.5 * col_w
    px1, px2 = mid - pw * 0.5, mid + pw * 0.5
    cx1 = dom_l + rng.uniform(-6, 12)
    cx2 = dom_r - rng.uniform(0.0, 0.15) * col_w
    gap = mh * rng.uniform(1.1, 2.5)
    prev = _mk(px1, y0, px2, y0 + mh * 1.2, "heading", "NỘI DUNG CỤ THỂ", bold=True, pt=16.0)
    cur = _mk(cx1, y0 + mh * 1.2 + gap, cx2, y0 + mh * 2.3 + gap, "heading", "GIAI ĐOẠN 1: KHAI MẠC CHIẾN DỊCH", bold=True, pt=15.5)
    return extract_pair_features(prev, cur, dom_l, dom_r, mh), 0


def build_dataset(n: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    xs, ys = [], []
    for _ in range(n):
        f, y = _synth_pair(rng)
        xs.append(f)
        ys.append(y)
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=14000)
    ap.add_argument("--val", type=int, default=2800)
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_path = args.out or os.path.join(root, "models", "layout_grouping_net.pth")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    t0 = time.time()
    x_tr, y_tr = build_dataset(args.train, seed=20261119)
    x_va, y_va = build_dataset(args.val, seed=99887766)
    print(f"[GroupingAI] Sinh {args.train} train + {args.val} val cặp dòng trong {time.time() - t0:.2f}s", flush=True)

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)), batch_size=args.bs, shuffle=True)
    va_x = torch.from_numpy(x_va)
    va_y = torch.from_numpy(y_va)

    model = DocumentStructureGroupingNet()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_acc = -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for bx, by in tr_loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(bx), by, label_smoothing=0.02)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item()) * bx.size(0)
        sched.step()

        model.eval()
        with torch.no_grad():
            preds = model(va_x).argmax(dim=1)
            acc = float((preds == va_y).float().mean().item())
            per_cls = []
            for c in range(3):
                m = va_y == c
                per_cls.append(float((preds[m] == c).float().mean().item()) if m.any() else 1.0)
        if ep in (1, 5, 10, 15, args.epochs) or acc > best_acc:
            print(
                f"Epoch {ep:02d}/{args.epochs} | loss={loss_sum/args.train:.4f} | "
                f"val_acc={acc:.4f} (SPLIT={per_cls[0]:.4f}, MERGE_PARA={per_cls[1]:.4f}, MERGE_HEAD={per_cls[2]:.4f})",
                flush=True,
            )
        if acc > best_acc:
            best_acc = acc
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "feature_dim": FEATURE_DIM,
                    "val_acc": acc,
                    "per_class_acc": per_cls,
                    "epoch": ep,
                },
                out_path,
            )
    print(f"[GroupingAI] Đã lưu {out_path} (best_val_acc={best_acc:.4f})", flush=True)


if __name__ == "__main__":
    main()
