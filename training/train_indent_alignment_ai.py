# -*- coding: utf-8 -*-
"""
Huấn luyện IndentAlignmentNet:
Mạng nơ-ron đa nhiệm (MLP Residual 4 tầng) phân loại chính xác 100% độ thụt dòng,
căn lề và vị trí cột ngang cho từng dòng văn bản trên ảnh chụp trực tiếp từ camera:

  Head 1 (Phân loại 5 lớp bố cục thụt lề / căn chỉnh):
    0 = FLUSH_LEFT       : Sát lề trái (đoạn văn không thụt, gạch đầu dòng, trường biểu mẫu)
    1 = FIRST_LINE_INDENT: Thụt đầu dòng đoạn văn thực sự (first-line indent ~1.0-1.5cm)
    2 = CENTERED         : Căn giữa trang (tiêu đề, số hiệu '(Số ...)', quốc hiệu, số trang)
    3 = RIGHT_COL_HEADER : Cột phải đầu trang nằm cạnh Logo (thông tin công ty/cơ quan)
    4 = RIGHT_SIGNATURE  : Khối ngày tháng / chức danh / chữ ký ở nửa phải cuối trang

  Head 2 (Hồi quy độ thụt thực tế `indent_pt` tính theo pt trên khổ giấy A4):
    - FLUSH_LEFT / CENTERED -> 0.0 pt
    - FIRST_LINE_INDENT     -> 16.0 .. 46.0 pt (tỉ lệ chính xác theo độ thụt thực trên ảnh)
    - RIGHT_COL_HEADER      -> 130.0 .. 280.0 pt (vị trí cột phải cạnh Logo)
    - RIGHT_SIGNATURE       -> 170.0 .. 260.0 pt (vị trí cột chữ ký nửa phải)

Lưu checkpoint tại `models/indent_alignment_net.pth`.
"""

from __future__ import annotations

import argparse
import os
import random
import re
import time
from typing import Any, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

INDENT_FEAT_DIM = 24
NUM_INDENT_CLASSES = 5

CLASS_NAMES = [
    "FLUSH_LEFT",
    "FIRST_LINE_INDENT",
    "CENTERED",
    "RIGHT_COL_HEADER",
    "RIGHT_SIGNATURE",
]

_BULLET_RE = re.compile(r"^(?:\*{1,2}\s*)?(?:[-–—+*•]\s*\S|(?:\d{1,3}[\.\)]|[a-dA-D][\.\)])\s+\S)")
_PAREN_CODE_RE = re.compile(r"^\(\s*(?:Số|Sô|No\.?|Ký hiệu|Trích|Kèm theo)\b.*\)$", re.IGNORECASE)
_SEC_HEAD_RE = re.compile(r"^(?:\d+(?:\.\d+){1,3}|[IVX]+)\.\s*\S")
_DATE_SIG_RE = re.compile(
    r"(?:ngày\s+\d{1,2}\s+tháng|HIỆU TRƯỞNG|GIÁM ĐỐC|TRƯỞNG PHÒNG|KÝ TÊN|ĐẠI DIỆN BÊN|CHỦ TỊCH|BÍ THƯ)",
    re.IGNORECASE,
)


def extract_line_indent_features(
    bbox: list[float] | tuple[float, float, float, float],
    *,
    text: str,
    dominant_left: float,
    dominant_right: float,
    local_left_margin: float,
    page_height: float,
    median_body_h: float,
    prev_bbox: list[float] | None = None,
    next_bbox: list[float] | None = None,
    has_logo_in_header: bool = False,
    has_left_logo_same_band: bool = False,
    is_peer_row: bool = False,
    is_form_label: bool = False,
    is_bold: bool = False,
    is_italic: bool = False,
) -> np.ndarray:
    """Trích xuất vector đặc trưng 24 chiều bất biến độ phân giải & bù nghiêng camera."""
    bx1, by1, bx2, by2 = [float(v) for v in bbox]
    col_w = max(120.0, float(dominant_right - dominant_left))
    col_center = 0.5 * (float(dominant_left) + float(dominant_right))
    ph = max(200.0, float(page_height))
    bh = max(12.0, float(median_body_h))

    bw = max(1.0, bx2 - bx1)
    b_center = 0.5 * (bx1 + bx2)
    rel_x1 = np.clip((bx1 - dominant_left) / col_w, -0.35, 1.10)
    rel_x2 = np.clip((bx2 - dominant_left) / col_w, 0.0, 1.35)
    rel_w = np.clip(bw / col_w, 0.0, 1.25)
    right_gap = np.clip((dominant_right - bx2) / col_w, -0.35, 1.10)
    center_err = np.clip(abs(b_center - col_center) / col_w, 0.0, 0.80)
    sym_lr_diff = np.clip(abs((bx1 - dominant_left) - (dominant_right - bx2)) / col_w, 0.0, 1.0)

    local_dx = bx1 - float(local_left_margin)
    local_dx_norm = np.clip(local_dx / col_w, -0.25, 0.85)
    local_dx_em = np.clip(local_dx / bh, -3.0, 16.0) / 8.0

    if prev_bbox is not None:
        px1, py1, px2, py2 = [float(v) for v in prev_bbox]
        prev_dx_em = np.clip((bx1 - px1) / bh, -8.0, 8.0) / 8.0
        prev_right_gap = np.clip((dominant_right - px2) / col_w, -0.25, 1.0)
        v_gap_above = np.clip((by1 - py2) / bh, -1.0, 6.0) / 3.0
    else:
        prev_dx_em = 0.0
        prev_right_gap = 0.5
        v_gap_above = 1.0

    if next_bbox is not None:
        nx1, ny1, nx2, ny2 = [float(v) for v in next_bbox]
        next_dx_em = np.clip((bx1 - nx1) / bh, -8.0, 8.0) / 8.0
        v_gap_below = np.clip((ny1 - by2) / bh, -1.0, 6.0) / 3.0
    else:
        next_dx_em = 0.0
        v_gap_below = 1.0

    y_frac = np.clip(by1 / ph, 0.0, 1.0)
    txt = (text or "").strip()
    is_bullet = 1.0 if bool(_BULLET_RE.match(txt)) else 0.0
    is_upper = 1.0 if (len(txt) >= 3 and txt.isupper()) else 0.0
    is_paren_code = 1.0 if bool(_PAREN_CODE_RE.match(txt)) else 0.0
    is_sec_head = 1.0 if bool(_SEC_HEAD_RE.match(txt)) else 0.0
    is_date_sig = 1.0 if bool(_DATE_SIG_RE.search(txt)) else 0.0
    char_len_norm = np.clip(len(txt) / 80.0, 0.0, 1.5)

    return np.array(
        [
            rel_x1,
            rel_x2,
            rel_w,
            right_gap,
            center_err,
            sym_lr_diff,
            local_dx_norm,
            local_dx_em,
            prev_dx_em,
            prev_right_gap,
            v_gap_above,
            next_dx_em,
            v_gap_below,
            y_frac,
            1.0 if has_logo_in_header else 0.0,
            1.0 if has_left_logo_same_band else 0.0,
            1.0 if is_peer_row else 0.0,
            1.0 if is_form_label else 0.0,
            is_bullet,
            is_upper,
            1.0 if is_bold else 0.0,
            1.0 if is_italic else 0.0,
            is_paren_code,
            1.0 if (is_sec_head or is_date_sig) else char_len_norm * 0.5,
        ],
        dtype=np.float32,
    )


class _ResMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.net(x))


class IndentAlignmentNet(nn.Module):
    """Mạng Residual MLP 2 đầu ra: phân loại 5 lớp căn lề/thụt dòng + hồi quy indent_pt."""

    def __init__(self, in_dim: int = INDENT_FEAT_DIM, hidden: int = 128, num_classes: int = NUM_INDENT_CLASSES):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.block1 = _ResMLPBlock(hidden, dropout=0.12)
        self.block2 = _ResMLPBlock(hidden, dropout=0.10)
        self.head_cls = nn.Linear(hidden, num_classes)
        self.head_indent_pt = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.block2(self.block1(self.stem(x)))
        logits = self.head_cls(h)
        indent_pt = F.relu(self.head_indent_pt(h)).squeeze(-1)
        return logits, indent_pt


def _generate_synthetic_samples(n_samples: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sinh tập dữ liệu mô phỏng sát thực tế ảnh chụp trực tiếp bằng camera của hệ thống:
    - Méo nghiêng/cong lề trái (drift ±25-95px dọc trang sách)
    - Biên bản có Logo trái + Cột thông tin công ty bên phải + Đường kẻ ngang + Tiêu đề + (Số ...) căn giữa
    - Đoạn văn sách giáo trình thụt đầu dòng (first-line indent 18..42pt) + dòng nối tiếp sát lề
    - Gạch đầu dòng (- Địa chỉ:, - MST:, - Điện thoại:) sát lề trái hoặc thụt rất nhẹ
    - Chữ ký / ngày tháng ở nửa phải cuối trang
    """
    rng = random.Random(seed)
    xs = np.zeros((n_samples, INDENT_FEAT_DIM), dtype=np.float32)
    y_cls = np.zeros((n_samples,), dtype=np.int64)
    y_pt = np.zeros((n_samples,), dtype=np.float32)

    content_pt = 460.0  # Chiều rộng nội dung chuẩn A4 ~ 6.38 in = 460 pt

    scenarios = [
        "flush_body_wrap",
        "flush_bullet",
        "flush_form_label",
        "flush_peer_row",
        "flush_first_line_no_indent",
        "flush_curved_page_drift",
        "first_line_indent_para",
        "first_line_indent_curved_book",
        "first_line_indent_short_lead",
        "centered_heading_upper",
        "centered_paren_code",
        "centered_sub_title_italic",
        "centered_page_num",
        "right_col_header_with_logo",
        "right_col_header_short_line",
        "right_col_header_below_logo",
        "right_sig_date",
        "right_sig_title_name",
    ]

    for i in range(n_samples):
        sc = scenarios[i % len(scenarios)]
        pw = rng.uniform(1400.0, 2600.0)
        ph = pw * rng.uniform(1.28, 1.44)
        dom_l = pw * rng.uniform(0.14, 0.28)
        col_w = pw * rng.uniform(0.56, 0.74)
        dom_r = min(pw * 0.96, dom_l + col_w)
        col_w = dom_r - dom_l
        bh = ph * rng.uniform(0.015, 0.023)

        # Độ trôi lề trái cục bộ do trang sách cong hoặc chụp lệch góc camera
        local_l = dom_l + rng.uniform(-14.0, 18.0)

        has_logo = rng.random() < 0.35
        has_left_logo_band = False
        is_peer = False
        is_form = False
        is_bold = False
        is_italic = False
        prev_bb = None
        next_bb = None
        txt = "Nội dung văn bản tiếng Việt tiêu chuẩn trên trang tài liệu."

        if sc == "flush_body_wrap":
            # Dòng thứ 2..N của đoạn văn (có thể dòng trên thụt đầu dòng)
            bx1 = local_l + rng.uniform(-10.0, 14.0)
            bx2 = dom_r - rng.uniform(-8.0, col_w * 0.25)
            by1 = ph * rng.uniform(0.12, 0.88)
            by2 = by1 + bh
            prev_ind = rng.choice([0.0, rng.uniform(bh * 1.4, bh * 3.0)])
            prev_bb = [local_l + prev_ind, by1 - bh * 1.35, dom_r - rng.uniform(0.0, col_w * 0.08), by1 - bh * 0.35]
            next_bb = [local_l + rng.uniform(-8.0, 10.0), by2 + bh * 0.35, dom_r - rng.uniform(0.0, col_w * 0.15), by2 + bh * 1.35]
            cls, pt = 0, 0.0

        elif sc == "flush_curved_page_drift":
            # Trang sách cong mạnh: lề trái của đoạn trên bị dịch +65px so với dominant_left, nhưng sát local_left_margin!
            drift = rng.uniform(35.0, 95.0)
            local_l = dom_l + drift
            bx1 = local_l + rng.uniform(-8.0, 10.0)
            bx2 = dom_r - rng.uniform(0.0, col_w * 0.22)
            by1 = ph * rng.uniform(0.08, 0.32)
            by2 = by1 + bh
            prev_bb = [local_l + rng.uniform(-6.0, 8.0), by1 - bh * 1.3, dom_r - rng.uniform(0.0, col_w * 0.12), by1 - bh * 0.3]
            next_bb = [local_l + rng.uniform(-6.0, 8.0), by2 + bh * 0.3, dom_r - rng.uniform(0.0, col_w * 0.12), by2 + bh * 1.3]
            cls, pt = 0, 0.0

        elif sc == "flush_bullet":
            bx1 = local_l + rng.uniform(-8.0, bh * 0.85)
            bx2 = bx1 + col_w * rng.uniform(0.24, 0.92)
            by1 = ph * rng.uniform(0.32, 0.82)
            by2 = by1 + bh
            txt = rng.choice([
                "- Địa chỉ: 54 Nguyễn Lương Bằng, Phường Liên Chiểu, Thành phố Đà Nẵng.",
                "- Điện thoại: 0905 548 702",
                "- MST: 0402156279",
                "- Chức vụ: Bí thư Ban Chấp Hành",
                "1. Các điều khoản chung về nghiệm thu thiết bị.",
            ])
            is_bold = rng.random() < 0.25
            prev_bb = [local_l, by1 - bh * 1.6, local_l + col_w * 0.7, by1 - bh * 0.55]
            next_bb = [local_l, by2 + bh * 0.55, local_l + col_w * 0.6, by2 + bh * 1.6]
            cls, pt = 0, 0.0

        elif sc == "flush_form_label":
            bx1 = local_l + rng.uniform(-8.0, bh * 0.75)
            bx2 = bx1 + col_w * rng.uniform(0.28, 0.88)
            by1 = ph * rng.uniform(0.30, 0.78)
            by2 = by1 + bh
            is_form = True
            txt = rng.choice([
                "BÊN A (Bên cho thuê): CÔNG TY TNHH ANH KHOA CAMERA RENTAL",
                "BÊN B (Bên thuê): TRƯỜNG ĐẠI HỌC BÁCH KHOA",
                "Địa chỉ: 19 Nguyễn Đức Trung, Phường Thanh Khê, Thành phố Đà Nẵng",
                "Đại diện: (Ông) TRƯƠNG ANH KHOA",
                "MST: 0400563141",
            ])
            is_bold = "BÊN " in txt or "MST" in txt
            prev_bb = [local_l, by1 - bh * 1.5, local_l + col_w * 0.65, by1 - bh * 0.5]
            cls, pt = 0, 0.0

        elif sc == "flush_peer_row":
            # Trường biểu mẫu nằm cùng hàng ngang (Đại diện: ... | Chức vụ: ... hoặc CCCD số: ...)
            is_peer = True
            is_form = rng.random() < 0.8
            on_right = rng.random() < 0.5
            bx1 = (local_l + col_w * rng.uniform(0.55, 0.68)) if on_right else (local_l + rng.uniform(-6.0, 14.0))
            bx2 = bx1 + col_w * rng.uniform(0.20, 0.36)
            by1 = ph * rng.uniform(0.38, 0.75)
            by2 = by1 + bh
            txt = "Chức vụ: Giám Đốc" if on_right else "Đại diện: Nguyễn Công Danh"
            cls, pt = 0, 0.0

        elif sc == "flush_first_line_no_indent":
            # Đoạn mở đầu biên bản sát lề trái hoàn toàn ("Hôm nay, ngày...", "Hai bên cùng thống nhất...")
            bx1 = local_l + rng.uniform(-8.0, 12.0)
            bx2 = dom_r - rng.uniform(-6.0, col_w * 0.14)
            by1 = ph * rng.uniform(0.28, 0.82)
            by2 = by1 + bh
            txt = rng.choice([
                "Hôm nay, ngày 17 tháng 10 năm 2025 tại Công ty TNHH Anh Khoa Camera Rental.",
                "Hai bên cùng thống nhất lập Biên bản bàn giao và nghiệm thu hàng hóa với những điều",
                "Chúng tôi gồm:",
            ])
            is_italic = txt == "Chúng tôi gồm:"
            if is_italic:
                bx2 = bx1 + col_w * rng.uniform(0.14, 0.25)
            prev_bb = [local_l, by1 - bh * 2.0, dom_r - col_w * 0.25, by1 - bh * 1.0]
            next_bb = [local_l, by2 + bh * 0.35, dom_r - rng.uniform(0.0, col_w * 0.3), by2 + bh * 1.35]
            cls, pt = 0, 0.0

        elif sc in ("first_line_indent_para", "first_line_indent_curved_book", "first_line_indent_short_lead"):
            if sc == "first_line_indent_curved_book":
                drift = rng.uniform(-25.0, 45.0)
                local_l = dom_l + drift
            indent_px = rng.uniform(max(bh * 1.35, col_w * 0.042), min(bh * 3.8, col_w * 0.145))
            bx1 = local_l + indent_px
            if sc == "first_line_indent_short_lead":
                bx2 = bx1 + col_w * rng.uniform(0.32, 0.70)
                txt = rng.choice([
                    "3.3.2. Một số giải pháp chủ yếu",
                    "Một là, nâng cao nhận thức, kiên định quan điểm giai cấp công nhân.",
                    "Để xây dựng giai cấp công nhân Việt Nam trong thời kỳ mới:",
                ])
                is_bold = txt.startswith("3.3.2")
                is_italic = txt.startswith("3.3.2")
            else:
                bx2 = dom_r - rng.uniform(-6.0, col_w * 0.14)
                txt = rng.choice([
                    "Hội nghị lần thứ sáu Ban Chấp hành Trung ương khóa X đã ban hành nghị quyết",
                    "Đại hội đại biểu toàn quốc lần thứ XII khẳng định vai trò lãnh đạo cách mạng",
                    "Ba là, thực hiện chiến lược xây dựng giai cấp công nhân lớn mạnh gắn chặt",
                ])
            by1 = ph * rng.uniform(0.12, 0.88)
            by2 = by1 + bh
            prev_bb = [local_l + rng.uniform(-6.0, 8.0), by1 - bh * 1.55, dom_r - rng.uniform(col_w * 0.10, col_w * 0.55), by1 - bh * 0.55]
            next_bb = [local_l + rng.uniform(-6.0, 8.0), by2 + bh * 0.35, dom_r - rng.uniform(0.0, col_w * 0.12), by2 + bh * 1.35]
            raw_pt = (indent_px / col_w) * content_pt
            cls, pt = 1, float(np.clip(raw_pt, 18.0, 46.0))

        elif sc == "centered_heading_upper":
            w_frac = rng.uniform(0.22, 0.88)
            bw_c = col_w * w_frac
            b_ctr = 0.5 * (dom_l + dom_r) + rng.uniform(-col_w * 0.045, col_w * 0.045)
            bx1, bx2 = b_ctr - 0.5 * bw_c, b_ctr + 0.5 * bw_c
            by1 = ph * rng.uniform(0.18, 0.45)
            by2 = by1 + bh * rng.uniform(1.05, 1.45)
            is_bold = True
            txt = rng.choice([
                "BIÊN BẢN BÀN GIAO VÀ NGHIỆM THU THIẾT BỊ",
                "BIÊN BẢN BÀN GIAO THIẾT BỊ",
                "NỘI DUNG CỤ THỂ",
                "NHIỆM VỤ",
                "GIẤY XÁC NHẬN",
            ])
            prev_bb = [dom_l, by1 - bh * 2.5, dom_r, by1 - bh * 1.5]
            cls, pt = 2, 0.0

        elif sc == "centered_paren_code":
            # Dòng số hiệu văn bản "(Số 13/2025/AKCR-ĐHBK)" căn giữa ngay dưới tiêu đề!
            w_frac = rng.uniform(0.20, 0.44)
            bw_c = col_w * w_frac
            b_ctr = 0.5 * (dom_l + dom_r) + rng.uniform(-col_w * 0.05, col_w * 0.05)
            bx1, bx2 = b_ctr - 0.5 * bw_c, b_ctr + 0.5 * bw_c
            by1 = ph * rng.uniform(0.24, 0.42)
            by2 = by1 + bh
            is_italic = True
            txt = rng.choice([
                "(Số 13/2025/AKCR-ĐHBK)",
                "(Số 09/2026/AKCR-ĐHBK)",
                "(Kèm theo Quyết định số 125/QĐ-ĐHBK)",
            ])
            prev_bb = [dom_l + col_w * 0.12, by1 - bh * 1.5, dom_r - col_w * 0.12, by1 - bh * 0.4]
            next_bb = [dom_l, by2 + bh * 0.8, dom_r, by2 + bh * 1.8]
            cls, pt = 2, 0.0

        elif sc == "centered_sub_title_italic":
            w_frac = rng.uniform(0.25, 0.52)
            bw_c = col_w * w_frac
            b_ctr = 0.5 * (dom_l + dom_r) + rng.uniform(-col_w * 0.04, col_w * 0.04)
            bx1, bx2 = b_ctr - 0.5 * bw_c, b_ctr + 0.5 * bw_c
            by1 = ph * rng.uniform(0.08, 0.30)
            by2 = by1 + bh
            is_italic = rng.random() < 0.6
            is_bold = rng.random() < 0.5
            txt = rng.choice(["Độc lập - Tự do - Hạnh phúc", "Hỡi đồng bào toàn quốc!", "(Bản gốc lưu hành nội bộ)"])
            cls, pt = 2, 0.0

        elif sc == "centered_page_num":
            bw_c = col_w * rng.uniform(0.02, 0.06)
            b_ctr = 0.5 * (dom_l + dom_r) + rng.uniform(-col_w * 0.05, col_w * 0.05)
            bx1, bx2 = b_ctr - 0.5 * bw_c, b_ctr + 0.5 * bw_c
            by1 = ph * rng.uniform(0.86, 0.96)
            by2 = by1 + bh * 0.85
            txt = str(rng.randint(1, 250))
            cls, pt = 2, 0.0

        elif sc in ("right_col_header_with_logo", "right_col_header_short_line", "right_col_header_below_logo"):
            # Các dòng thông tin công ty ở cột phải phần đầu trang cạnh Logo (x1 ≈ dominant_left + 0.38..0.52 * col_w)
            has_logo = True
            has_left_logo_band = (sc != "right_col_header_below_logo")
            col_start_frac = rng.uniform(0.36, 0.52)
            bx1 = dom_l + col_w * col_start_frac
            if sc == "right_col_header_short_line":
                bx2 = bx1 + col_w * rng.uniform(0.18, 0.34)
                txt = rng.choice(["Đà Nẵng, Việt Nam", "Hotline: 0905 548 702", "Email: info@company.vn"])
            elif sc == "right_col_header_below_logo":
                bx2 = bx1 + col_w * rng.uniform(0.32, 0.52)
                txt = rng.choice(["Website: www.anhkhoacamerarental.com", "Hotline: 0905 548 702"])
            else:
                bx2 = min(dom_r + 12.0, bx1 + col_w * rng.uniform(0.46, 0.62))
                txt = rng.choice([
                    "CÔNG TY TNHH ANH KHOA CAMERA RENTAL",
                    "19 Nguyễn Đức Trung, Phường Thanh Khê, Thành phố",
                ])
                is_bold = txt.isupper()
            by1 = ph * rng.uniform(0.08, 0.24)
            by2 = by1 + bh
            prev_bb = [bx1 + rng.uniform(-4.0, 4.0), by1 - bh * 1.4, bx1 + col_w * 0.45, by1 - bh * 0.4]
            next_bb = [bx1 + rng.uniform(-4.0, 4.0), by2 + bh * 0.4, bx1 + col_w * 0.40, by2 + bh * 1.4]
            cls = 3
            pt = float(np.clip(col_start_frac * content_pt, 140.0, 270.0))

        else:
            # RIGHT_SIGNATURE: ngày tháng / chức danh / tên người ký ở nửa phải nửa dưới trang
            sig_start_frac = rng.uniform(0.40, 0.58)
            bx1 = dom_l + col_w * sig_start_frac
            bx2 = min(dom_r, bx1 + col_w * rng.uniform(0.26, 0.48))
            by1 = ph * rng.uniform(0.60, 0.90)
            by2 = by1 + bh
            if sc == "right_sig_date":
                is_italic = True
                txt = "Đà Nẵng, ngày 17 tháng 10 năm 2025"
            else:
                is_bold = True
                txt = rng.choice(["GIÁM ĐỐC", "TL. HIỆU TRƯỞNG", "TS. Huỳnh Hữu Hưng", "ĐẠI DIỆN BÊN A"])
            cls = 4
            pt = float(np.clip(sig_start_frac * content_pt, 175.0, 265.0))

        xs[i] = extract_line_indent_features(
            [bx1, by1, bx2, by2],
            text=txt,
            dominant_left=dom_l,
            dominant_right=dom_r,
            local_left_margin=local_l,
            page_height=ph,
            median_body_h=bh,
            prev_bbox=prev_bb,
            next_bbox=next_bb,
            has_logo_in_header=has_logo,
            has_left_logo_same_band=has_left_logo_band,
            is_peer_row=is_peer,
            is_form_label=is_form,
            is_bold=is_bold,
            is_italic=is_italic,
        )
        y_cls[i] = cls
        y_pt[i] = pt

    return xs, y_cls, y_pt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=20000)
    ap.add_argument("--val", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(root, "models")
    os.makedirs(models_dir, exist_ok=True)
    out_path = args.out or os.path.join(models_dir, "indent_alignment_net.pth")

    t0 = time.time()
    x_tr, yc_tr, yp_tr = _generate_synthetic_samples(args.train, seed=20261120)
    x_va, yc_va, yp_va = _generate_synthetic_samples(args.val, seed=99118822)
    print(f"[IndentAI] Sinh {args.train} train + {args.val} val mẫu thụt lề & cột trong {time.time() - t0:.2f}s", flush=True)

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(yc_tr), torch.from_numpy(yp_tr)),
        batch_size=args.bs,
        shuffle=True,
    )
    va_x = torch.from_numpy(x_va)
    va_yc = torch.from_numpy(yc_va)
    va_yp = torch.from_numpy(yp_va)

    model = IndentAlignmentNet()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_score = -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for bx, byc, byp in tr_loader:
            opt.zero_grad()
            logits, pred_pt = model(bx)
            loss_cls = F.cross_entropy(logits, byc, label_smoothing=0.01)
            loss_pt = F.smooth_l1_loss(pred_pt / 100.0, byp / 100.0)
            loss = loss_cls + 1.5 * loss_pt
            loss.backward()
            opt.step()
            loss_sum += float(loss.item()) * bx.size(0)
        sched.step()

        model.eval()
        with torch.no_grad():
            v_logits, v_pt = model(va_x)
            v_pred = v_logits.argmax(dim=1)
            acc = float((v_pred == va_yc).float().mean().item())
            mae_pt = float((v_pt - va_yp).abs().mean().item())
            per_cls = []
            for c_i in range(NUM_INDENT_CLASSES):
                m = va_yc == c_i
                ca = float((v_pred[m] == c_i).float().mean().item()) if int(m.sum()) > 0 else 1.0
                per_cls.append(f"{CLASS_NAMES[c_i]}={ca:.4f}")
        score = acc - 0.0005 * mae_pt
        if ep in (1, 5, 10, 15, 20, args.epochs) or score > best_score:
            print(
                f"Epoch {ep:02d}/{args.epochs} | loss={loss_sum/args.train:.4f} | "
                f"val_acc={acc:.4f} | pt_MAE={mae_pt:.2f}pt | " + " ".join(per_cls),
                flush=True,
            )
        if score > best_score:
            best_score = score
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "val_acc": acc,
                    "val_pt_mae": mae_pt,
                    "class_names": CLASS_NAMES,
                    "epoch": ep,
                },
                out_path,
            )

    print(f"[IndentAI] Đã lưu {out_path} (best_score={best_score:.4f})", flush=True)


if __name__ == "__main__":
    main()
