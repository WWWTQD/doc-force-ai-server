# -*- coding: utf-8 -*-
"""
Nhận diện cấu trúc bảng bằng mạng nơ-ron tự huấn luyện (TableLineNet).

- `TableLineNet`: U-Net nhỏ (1 kênh xám -> 2 kênh: đường kẻ NGANG, đường kẻ DỌC của bảng).
  Huấn luyện trong `training/train_table_ai.py` bằng bảng tổng hợp + quang học camera
  (nghiêng, phối cảnh, bóng đổ, nhòe, nhiễu, JPEG) — không dùng mẫu của người dùng.
- `extract_tables`: dựng lưới hàng/cột từ bản đồ xác suất (chịu được đường kẻ hơi nghiêng).

Một nguồn mã duy nhất cho cả huấn luyện và worker.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import torch
    import torch.nn as nn

    TORCH_OK = True
except Exception:  # pragma: no cover
    torch = None
    nn = None
    TORCH_OK = False

NET_W = 384
NET_H = 512


if TORCH_OK:

    class _ConvBlock(nn.Module):
        def __init__(self, cin: int, cout: int):
            super().__init__()
            self.body = nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )

        def forward(self, x):
            return self.body(x)

    class TableLineNet(nn.Module):
        """U-Net nhỏ: logits (B, 2, H, W) = [đường ngang, đường dọc]."""

        def __init__(self, ch: Tuple[int, int, int, int] = (8, 16, 32, 48)):
            super().__init__()
            c0, c1, c2, c3 = ch
            self.e1 = _ConvBlock(1, c0)
            self.e2 = _ConvBlock(c0, c1)
            self.e3 = _ConvBlock(c1, c2)
            self.mid = _ConvBlock(c2, c3)
            self.pool = nn.MaxPool2d(2)
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            self.d3 = _ConvBlock(c3 + c2, c2)
            self.d2 = _ConvBlock(c2 + c1, c1)
            self.d1 = _ConvBlock(c1 + c0, c0)
            self.head = nn.Conv2d(c0, 2, 1)

        def forward(self, x):
            s1 = self.e1(x)
            s2 = self.e2(self.pool(s1))
            s3 = self.e3(self.pool(s2))
            m = self.mid(self.pool(s3))
            u3 = self.d3(torch.cat([self.up(m), s3], dim=1))
            u2 = self.d2(torch.cat([self.up(u3), s2], dim=1))
            u1 = self.d1(torch.cat([self.up(u2), s1], dim=1))
            return self.head(u1)


def predict_line_maps(model, gray: np.ndarray, device=None) -> Tuple[np.ndarray, np.ndarray]:
    """Trả về (h_prob, v_prob) kích thước (NET_H, NET_W) trong [0, 1].
    Với ảnh chụp camera độ phân giải >= 900px (gồm 1296x972 ở real1 và scan độ phân giải cao),
    áp dụng min-pool nhẹ (2x2 cho 900..1500px, 3x3 cho >=1500px) trước khi thu nhỏ để bảo toàn 100%
    đường kẻ bảng mảnh 1-2px khỏi bị mờ khi downscale về 512x384.
    """
    src_g = gray
    max_s = max(gray.shape[:2])
    if max_s >= 1500:
        src_g = cv2.erode(gray, np.ones((3, 3), np.uint8))
    elif max_s >= 900:
        src_g = cv2.erode(gray, np.ones((2, 2), np.uint8))
    small = cv2.resize(src_g, (NET_W, NET_H), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy((small.astype(np.float32) / 255.0 - 0.5) / 0.5)[None, None]
    if device is not None:
        x = x.to(device)
    with torch.inference_mode():
        prob = torch.sigmoid(model(x))[0].cpu().numpy()
    return prob[0], prob[1]


def _fit_segments(mask: np.ndarray, axis: str, min_len: float, ox: int, oy: int) -> List[dict]:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    segs: List[dict] = []
    for i in range(1, n):
        x, y, w, h, _area = stats[i]
        ext = w if axis == "h" else h
        if ext < min_len:
            continue
        ys, xs = np.nonzero(lab == i)
        if axis == "h":
            if np.ptp(xs) < 2:
                continue
            a, b = np.polyfit(xs + ox, ys + oy, 1)
            lo, hi = x + ox, x + w - 1 + ox
        else:
            if np.ptp(ys) < 2:
                continue
            a, b = np.polyfit(ys + oy, xs + ox, 1)
            lo, hi = y + oy, y + h - 1 + oy
        if abs(a) > 0.2:
            continue
        segs.append({"a": float(a), "b": float(b), "lo": int(lo), "hi": int(hi)})
    return segs


def _merge_lines(
    segs: List[dict],
    mid: float,
    gap: float,
    min_total_span: float = 0.0,
) -> List[Tuple[float, float]]:
    if not segs:
        return []
    segs = sorted(segs, key=lambda s: s["a"] * mid + s["b"])
    groups: List[List[dict]] = [[segs[0]]]
    for s in segs[1:]:
        prev = groups[-1][-1]
        if abs((s["a"] * mid + s["b"]) - (prev["a"] * mid + prev["b"])) <= gap:
            groups[-1].append(s)
        else:
            groups.append([s])
    out = []
    for g in groups:
        # Tính tổng độ phủ dọc theo đường kẻ (hợp các đoạn collinear bị đứt nét)
        intervals = sorted((s["lo"], s["hi"]) for s in g)
        covered = 0
        cur_lo, cur_hi = intervals[0]
        for lo, hi in intervals[1:]:
            if lo <= cur_hi + 8:
                cur_hi = max(cur_hi, hi)
            else:
                covered += cur_hi - cur_lo
                cur_lo, cur_hi = lo, hi
        covered += cur_hi - cur_lo
        if covered < min_total_span:
            continue
        # Ước lượng (a, b) trung bình có trọng số theo độ dài từng đoạn
        weights = [max(1, s["hi"] - s["lo"]) for s in g]
        w_sum = float(sum(weights))
        a_avg = sum(s["a"] * w for s, w in zip(g, weights)) / w_sum
        b_avg = sum(s["b"] * w for s, w in zip(g, weights)) / w_sum
        out.append((float(a_avg), float(b_avg)))
    return out


class TableGrid:
    def __init__(self, bbox: Tuple[int, int, int, int], h_lines, v_lines):
        self.bbox = bbox
        self.h_lines = h_lines
        self.v_lines = v_lines
        self.n_rows = max(0, len(h_lines) - 1)
        self.n_cols = max(0, len(v_lines) - 1)

    def cell_quad(self, r: int, c: int) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
        """Trả về 4 góc (tl, tr, br, bl) của ô (r, c) theo đúng giao điểm 4 đường kẻ nghiêng."""
        ah0, bh0 = self.h_lines[r]
        ah1, bh1 = self.h_lines[r + 1]
        av0, bv0 = self.v_lines[c]
        av1, bv1 = self.v_lines[c + 1]

        def _intersect(ah: float, bh: float, av: float, bv: float) -> Tuple[float, float]:
            denom = 1.0 - ah * av
            if abs(denom) < 1e-6:
                x = av * bh + bv
                return float(x), float(ah * x + bh)
            y = (ah * bv + bh) / denom
            x = av * y + bv
            return float(x), float(y)

        return (
            _intersect(ah0, bh0, av0, bv0),
            _intersect(ah0, bh0, av1, bv1),
            _intersect(ah1, bh1, av1, bv1),
            _intersect(ah1, bh1, av0, bv0),
        )

    def locate(self, cx: float, cy: float) -> Tuple[int, int]:
        ys = [a * cx + b for a, b in self.h_lines]
        xs = [a * cy + b for a, b in self.v_lines]
        r = sum(1 for y in ys if y < cy) - 1
        c = sum(1 for x in xs if x < cx) - 1
        return max(0, min(self.n_rows - 1, r)), max(0, min(self.n_cols - 1, c))

    def contains(self, cx: float, cy: float, margin: float = 4.0) -> bool:
        x0, y0, x1, y1 = self.bbox
        return (x0 - margin) <= cx <= (x1 + margin) and (y0 - margin) <= cy <= (y1 + margin)


def extract_tables(
    h_prob: np.ndarray,
    v_prob: np.ndarray,
    thr: float = 0.32,
    min_w_frac: float = 0.28,
    min_h_frac: float = 0.06,
) -> List[TableGrid]:
    """
    Dựng lưới bảng từ bản đồ đường kẻ `TableLineNet` (toạ độ ở độ phân giải NET_W x NET_H).
    Gộp toàn cục các đoạn thẳng đồng tuyến (collinear) chịu được đường kẻ bị đứt quãng bởi ánh sáng/chữ,
    sau đó lọc các đường dọc thực sự giao cắt với đường ngang để loại nhiễu gáy sách/mép giấy.
    """
    H, W = h_prob.shape[:2]
    hm = (h_prob > thr).astype(np.uint8)
    vm = (v_prob > thr).astype(np.uint8)
    hm = cv2.morphologyEx(hm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 1)))
    vm = cv2.morphologyEx(vm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15)))

    # 1. Tìm toàn bộ đoạn thẳng dọc/ngang, cho phép sát mép x >= 2 và vạch ngăn cột ngắn >= 2.8% H cho bảng cụt đáy sát mép (như bảng STT|YÊU CẦU|NỘI DUNG|DEADLINE!)
    v_segs_all = _fit_segments(vm, "v", min_len=max(12.0, H * 0.028), ox=0, oy=0)
    v_segs_all = [s for s in v_segs_all if 2 <= (s["a"] * 0.5 * (s["lo"] + s["hi"]) + s["b"]) <= (W - 2)]
    h_segs_all = _fit_segments(hm, "h", min_len=max(12.0, W * 0.035), ox=0, oy=0)
    if len(v_segs_all) < 2 or len(h_segs_all) < 2:
        return []

    # Gom cụm các đường dọc/ngang với ngưỡng chặt VÀ tách rời tại khoảng hở dọc (max_axis_gap=11px trên NET_H=512)
    # để 2 bảng xếp chồng gần nhau (vd W3: bảng 1 "Màu sắc" & bảng 2 "Kiểu dáng quần áo" cách nhau 1 dòng tiêu đề)
    # TUYỆT ĐỐI KHÔNG BAO GIỜ bị hàn dính thành 1 bảng!
    v_groups = _group_collinear(v_segs_all, mid=H * 0.5, gap=4.0, min_total_span=max(14.0, H * 0.032), max_axis_gap=11)
    h_groups = _group_collinear(h_segs_all, mid=W * 0.5, gap=4.6, min_total_span=max(32.0, W * 0.09), max_axis_gap=22)
    if len(v_groups) < 2 or len(h_groups) < 2:
        return []

    # 2. Xác định cụm đường dọc có chồng lấn theo trục Y và giao cắt với đường ngang
    tables: List[TableGrid] = []
    valid_v = []
    for g in v_groups:
        y_lo = min(s["lo"] for s in g)
        y_hi = max(s["hi"] for s in g)
        x_lo = min(s["a"] * s["lo"] + s["b"] for s in g)
        x_hi = max(s["a"] * s["hi"] + s["b"] for s in g)
        xc = 0.5 * (x_lo + x_hi)
        h_hits = 0
        for hg in h_groups:
            hx_lo = min(s["lo"] for s in hg)
            hx_hi = max(s["hi"] for s in hg)
            hy = _weighted_line(hg)
            ym_v = hy[0] * xc + hy[1]
            # Khống chế dung sai hẹp ±6px để không dính vệt gáy sách/cột trang kế bên nằm ngoài bảng
            if (y_lo - 8) <= ym_v <= (y_hi + 8) and (hx_lo - 6) <= xc <= (hx_hi + 6):
                h_hits += 1
        if h_hits >= 1:
            valid_v.append((_weighted_line(g), y_lo, y_hi, h_hits))

    if len(valid_v) < 2:
        return []

    valid_v.sort(key=lambda item: item[1])
    v_clusters: List[List[tuple]] = [[valid_v[0]]]
    for item in valid_v[1:]:
        cur_max_y = max(it[2] for it in v_clusters[-1])
        # Ngưỡng tách cụm chặt (+3px trên NET_H=512) để KHÔNG gộp 2 bảng đứng gần nhau qua dòng tiêu đề xen giữa!
        if item[1] <= cur_max_y + 3:
            v_clusters[-1].append(item)
        else:
            v_clusters.append([item])

    for vc in v_clusters:
        # Hỗ trợ cả bảng đầy đủ (>= 2 giao điểm ngang) LẪN bảng cụt đáy sát mép dưới trang (như 05787919: >= 3 đường dọc cùng xuất phát từ đường kẻ ngang đầu bảng và kéo xuống >= 22px!)
        anchor_v = [it for it in vc if it[3] >= 2]
        is_open_bottom_tbl = False
        if len(anchor_v) < 2:
            open_cands = [it for it in vc if it[3] >= 1 and (it[2] - it[1]) >= max(14.0, H * 0.032)]
            if len(open_cands) >= 3:
                top_ys = sorted(it[1] for it in open_cands)
                med_top = top_ys[len(top_ys) // 2]
                aligned_open = [it for it in open_cands if abs(it[1] - med_top) <= 12.0]
                if len(aligned_open) >= 3:
                    anchor_v = aligned_open
                    is_open_bottom_tbl = True
        if len(anchor_v) < 2:
            continue
        anc_y0 = min(it[1] for it in anchor_v)
        anc_y1 = max(it[2] for it in anchor_v)
        anc_h = max(1, anc_y1 - anc_y0)
        vc_kept = [
            it for it in vc
            if it[3] >= 2 or (is_open_bottom_tbl and it in anchor_v) or ((it[2] - it[1]) >= 0.65 * anc_h and abs(it[1] - anc_y0) <= 22)
        ]
        if len(vc_kept) < 2:
            continue
        ty0 = min(it[1] for it in vc_kept)
        ty1 = max(it[2] for it in vc_kept)
        ymid = 0.5 * (ty0 + ty1)
        vc_sorted = sorted(vc_kept, key=lambda it: it[0][0] * ymid + it[0][1])
        tx0 = int(round(vc_sorted[0][0][0] * ymid + vc_sorted[0][0][1]))
        tx1 = int(round(vc_sorted[-1][0][0] * ymid + vc_sorted[-1][0][1]))
        tw = tx1 - tx0
        th = ty1 - ty0
        eff_min_h = (H * 0.040) if is_open_bottom_tbl else (H * min_h_frac)
        # Cho phép bảng mở 2 biên trái/phải (chỉ có 2 vạch dọc phân cột giữa nhưng đường ngang phủ đủ chiều rộng bảng, vd bảng sách W4)
        if tw < W * min(0.14, min_w_frac) or th < eff_min_h:
            continue

        # Chọn các nhóm đường ngang thuộc khoảng X và Y của bảng này (lưu kèm [hx_lo, hx_hi] để mở rộng cột biên cho bảng mở 2 bên)
        h_in_tbl_ext: List[Tuple[Tuple[float, float], float, float]] = []
        for hg in h_groups:
            line_h = _weighted_line(hg)
            hx_lo = float(min(s["lo"] for s in hg))
            hx_hi = float(max(s["hi"] for s in hg))
            hy_mid = line_h[0] * (0.5 * (tx0 + tx1)) + line_h[1]
            ov_x = min(hx_hi, tx1 + 12) - max(hx_lo, tx0 - 12)
            total_span = sum(s["hi"] - s["lo"] for s in hg)
            if (ty0 - 12) <= hy_mid <= (ty1 + 12) and ov_x >= 0.14 * max(1, tw) and total_span >= max(32.0, 0.14 * max(1, tw)):
                h_in_tbl_ext.append((line_h, hx_lo, hx_hi))

        if len(h_in_tbl_ext) < (1 if is_open_bottom_tbl else 2):
            continue

        h_in_tbl_ext.sort(key=lambda item: item[0][0] * (0.5 * (tx0 + tx1)) + item[0][1])
        h_in_tbl = [item[0] for item in h_in_tbl_ext]
        # Gộp hai đường ngang quá sát (< 6.0px) nhưng giữ nguyên các hàng biểu mẫu cao 9-14px
        merged_h = [h_in_tbl[0]]
        for ln in h_in_tbl[1:]:
            prev_y = merged_h[-1][0] * (0.5 * (tx0 + tx1)) + merged_h[-1][1]
            cur_y = ln[0] * (0.5 * (tx0 + tx1)) + ln[1]
            if cur_y - prev_y >= 6.0:
                merged_h.append(ln)

        # Nếu đáy thực tế của đa số đường dọc kéo sâu hơn đường ngang cuối cùng >= 14px (đường viền đáy mờ/nhạt), đóng đáy bảng
        last_y = merged_h[-1][0] * (0.5 * (tx0 + tx1)) + merged_h[-1][1]
        v_bottom_y = float(np.percentile([it[2] for it in vc_kept], 75))
        if v_bottom_y - last_y >= 14.0:
            merged_h.append((0.0, float(v_bottom_y)))

        if len(merged_h) < 2:
            continue
        v_lines_tbl = [it[0] for it in vc_sorted]

        # 3. KIỂM ĐỊNH VÁCH DỌC TỪNG DẢI HÀNG (Vertical-Wall Gap Splitter):
        #    Nếu giữa 2 bảng liền kề có 1 dải chữ tiêu đề (vd "2. Kiểu dáng quần áo" trên W3) không có đường kẻ dọc bên trong,
        #    tách đôi ngay thành 2 bảng độc lập ở phía trên và phía dưới dải chữ đó — KHÔNG BAO GIỜ gộp 2 bảng thành 1!
        xm_tbl = 0.5 * (tx0 + tx1)
        sub_h_spans: List[List[Tuple[float, float]]] = [[merged_h[0]]]
        for r_k in range(len(merged_h) - 1):
            y_r0 = int(round(merged_h[r_k][0] * xm_tbl + merged_h[r_k][1]))
            y_r1 = int(round(merged_h[r_k + 1][0] * xm_tbl + merged_h[r_k + 1][1]))
            band_y0 = min(H - 1, max(0, y_r0 + 3))
            band_y1 = min(H, max(band_y0 + 1, y_r1 - 3))
            is_gap_band = False
            if (y_r1 - y_r0) >= 8 and (band_y1 - band_y0) >= 4:
                v_scores = []
                for av_l, bv_l in v_lines_tbl:
                    ym_b = 0.5 * (band_y0 + band_y1)
                    xv_b = int(round(av_l * ym_b + bv_l))
                    x0_b, x1_b = max(0, xv_b - 2), min(W, xv_b + 3)
                    if x1_b > x0_b:
                        v_scores.append(float(v_prob[band_y0:band_y1, x0_b:x1_b].max(axis=1).mean()))
                if v_scores:
                    avg_v_wall = float(np.mean(v_scores))
                    outer_v_wall = float(max(v_scores[0], v_scores[-1]))
                    # Dải ngăn cách giữa 2 bảng: vách dọc trung bình rất thấp (< 0.17) và vách biên ngoài cũng yếu (< 0.24)
                    if avg_v_wall < 0.17 and outer_v_wall < 0.24:
                        is_gap_band = True
            if is_gap_band:
                sub_h_spans.append([merged_h[r_k + 1]])
            else:
                sub_h_spans[-1].append(merged_h[r_k + 1])

        for sub_h in sub_h_spans:
            if len(sub_h) < 2:
                continue
            gy0 = int(round(sub_h[0][0] * xm_tbl + sub_h[0][1]))
            gy1 = int(round(sub_h[-1][0] * xm_tbl + sub_h[-1][1]))
            if (gy1 - gy0) < max(12.0, H * 0.030):
                continue
            # Chỉ lọc lại đường dọc khi bảng thực sự vừa bị tách đôi (len(sub_h_spans) >= 2)
            if len(sub_h_spans) >= 2:
                sub_v_lines = []
                for av_l, bv_l in v_lines_tbl:
                    by0_s, by1_s = max(0, gy0 + 2), min(H, gy1 - 2)
                    if by1_s <= by0_s:
                        sub_v_lines.append((av_l, bv_l))
                        continue
                    xv_s = int(round(av_l * (0.5 * (by0_s + by1_s)) + bv_l))
                    x0_s, x1_s = max(0, xv_s - 2), min(W, xv_s + 3)
                    if x1_s > x0_s and float(v_prob[by0_s:by1_s, x0_s:x1_s].max(axis=1).mean()) >= 0.12:
                        sub_v_lines.append((av_l, bv_l))
                if len(sub_v_lines) < 2:
                    sub_v_lines = list(v_lines_tbl)
            else:
                sub_v_lines = list(v_lines_tbl)
            ym_s = 0.5 * (gy0 + gy1)
            sx0 = int(round(sub_v_lines[0][0] * ym_s + sub_v_lines[0][1]))
            sx1 = int(round(sub_v_lines[-1][0] * ym_s + sub_v_lines[-1][1]))

            # 4. MỞ RỘNG CỘT BIÊN CHO BẢNG MỞ 2 BÊN (Open-Sided Printed Book Table, vd W4: không có viền dọc ngoài cùng trái/phải
            #    nhưng >= 2 đường kẻ ngang vượt ra trái/phải nhất quán >= max(22px, 12% bề rộng đường ngang))
            sub_h_meta = [
                (hx_lo, hx_hi)
                for (ln_h, hx_lo, hx_hi) in h_in_tbl_ext
                if (gy0 - 8) <= (ln_h[0] * xm_tbl + ln_h[1]) <= (gy1 + 8)
            ]
            if len(sub_h_meta) >= 2:
                left_overhangs = [
                    hx_lo for (hx_lo, hx_hi) in sub_h_meta
                    if (sx0 - hx_lo) >= max(22.0, 0.12 * max(1.0, hx_hi - hx_lo))
                ]
                right_overhangs = [
                    hx_hi for (hx_lo, hx_hi) in sub_h_meta
                    if (hx_hi - sx1) >= max(22.0, 0.12 * max(1.0, hx_hi - hx_lo))
                ]
                if len(left_overhangs) >= 2:
                    new_left = max(2.0, float(np.median(left_overhangs)))
                    sub_v_lines = [(0.0, new_left)] + sub_v_lines
                    sx0 = int(round(new_left))
                if len(right_overhangs) >= 2:
                    new_right = min(float(W - 2), float(np.median(right_overhangs)))
                    sub_v_lines = sub_v_lines + [(0.0, new_right)]
                    sx1 = int(round(new_right))

            if (sx1 - sx0) >= W * min_w_frac:
                tables.append(TableGrid((sx0, gy0, sx1, gy1), sub_h, sub_v_lines))

    tables.sort(key=lambda t: t.bbox[1])
    return tables


def extract_horizontal_dividers(
    h_prob: np.ndarray,
    v_prob: np.ndarray,
    tables: List[TableGrid],
    thr: float = 0.34,
) -> List[Tuple[int, int, int]]:
    """
    Trích xuất các đường kẻ ngang độc lập (Header/Footer/Section Divider Line) từ bản đồ `h_prob`
    của `UnifiedTableStructureNet` ở độ phân giải (NET_W x NET_H), loại trừ mọi đường nằm bên trong bảng
    hoặc giao cắt nhiều đường dọc. Trả về danh sách `(x0, y_mid, x1)` theo tọa độ lưới NET.
    """
    H, W = h_prob.shape[:2]
    hm = (h_prob > thr).astype(np.uint8)
    vm = (v_prob > thr).astype(np.uint8)
    hm = cv2.morphologyEx(hm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 1)))
    h_segs = _fit_segments(hm, "h", min_len=max(38.0, W * 0.14), ox=0, oy=0)
    if not h_segs:
        return []
    h_groups = _group_collinear(h_segs, mid=W * 0.5, gap=5.0, min_total_span=max(42.0, W * 0.16))
    dividers: List[Tuple[int, int, int]] = []
    for g in h_groups:
        x0 = min(s["lo"] for s in g)
        x1 = max(s["hi"] for s in g)
        a, b = _weighted_line(g)
        ym = int(round(a * (0.5 * (x0 + x1)) + b))
        if ym < int(H * 0.04) or ym > int(H * 0.96):
            continue
        # Bỏ qua nếu nằm trong hoặc sát viền một bảng đã phát hiện
        in_tbl = any((t.bbox[1] - 10) <= ym <= (t.bbox[3] + 10) and min(x1, t.bbox[2]) - max(x0, t.bbox[0]) > 0.2 * (x1 - x0) for t in tables)
        if in_tbl:
            continue
        # Kiểm tra không phải một phần lưới dọc dày đặc
        v_band = vm[max(0, ym - 12) : min(H, ym + 13), max(0, x0) : min(W, x1)]
        if v_band.size > 0 and float(v_band.mean()) > 0.08:
            continue
        dividers.append((int(x0), int(ym), int(x1)))
    dividers.sort(key=lambda d: d[1])
    return dividers


def _weighted_line(g: List[dict]) -> Tuple[float, float]:
    weights = [max(1, s["hi"] - s["lo"]) for s in g]
    w_sum = float(sum(weights))
    a_avg = sum(s["a"] * w for s, w in zip(g, weights)) / w_sum
    b_avg = sum(s["b"] * w for s, w in zip(g, weights)) / w_sum
    return float(a_avg), float(b_avg)


def _group_collinear(
    segs: List[dict],
    mid: float,
    gap: float,
    min_total_span: float = 0.0,
    max_axis_gap: Optional[int] = None,
) -> List[List[dict]]:
    if not segs:
        return []
    segs = sorted(segs, key=lambda s: s["a"] * mid + s["b"])
    groups: List[List[dict]] = [[segs[0]]]
    for s in segs[1:]:
        prev = groups[-1][-1]
        if abs((s["a"] * mid + s["b"]) - (prev["a"] * mid + prev["b"])) <= gap:
            groups[-1].append(s)
        else:
            groups.append([s])
    out = []
    for g in groups:
        g_sorted = sorted(g, key=lambda s: (s["lo"], s["hi"]))
        sub_runs: List[List[dict]] = [[g_sorted[0]]]
        cur_max_hi = g_sorted[0]["hi"]
        for s in g_sorted[1:]:
            if max_axis_gap is not None and (s["lo"] - cur_max_hi) > max_axis_gap:
                sub_runs.append([s])
                cur_max_hi = s["hi"]
            else:
                sub_runs[-1].append(s)
                cur_max_hi = max(cur_max_hi, s["hi"])
        for run in sub_runs:
            intervals = sorted((s["lo"], s["hi"]) for s in run)
            covered = 0
            cur_lo, cur_hi = intervals[0]
            for lo, hi in intervals[1:]:
                if lo <= cur_hi + 10:
                    cur_hi = max(cur_hi, hi)
                else:
                    covered += cur_hi - cur_lo
                    cur_lo, cur_hi = lo, hi
            covered += cur_hi - cur_lo
            if covered >= min_total_span:
                out.append(run)
    return out
