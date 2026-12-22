# -*- coding: utf-8 -*-
"""
Huấn luyện mạng nơ-ron `TableCellLineBreakNet` (Model #9):
  Phân loại chính xác giữa hai dòng liên tiếp (line_k, line_{k+1}) bên trong CÙNG MỘT Ô BẢNG:
    - Lớp 0 (SAME_PARA = " "): Dòng dưới là phần nối tiếp bị xuống hàng tự động của dòng trên
      (vd tiêu đề cột "Họ, chữ đệm" + "và tên", hoặc câu bị wrap trong cùng 1 gạch đầu dòng).
    - Lớp 1 (NEWLINE = "\\n"): Dòng dưới PHẢI XUỐNG HÀNG riêng biệt trong ô
      (vd gạch đầu dòng mới "- ", "+ ", "• ", số thứ tự "1.", sau dấu ":", giờ + ngày "07h00p\\n10/08/2025",
       email/link riêng dòng, dòng ngắn đứng độc lập, hoặc cách dọc lớn giữa 2 ý trong ô).

Dữ liệu 100% tổng hợp (20.000 mẫu train + 4.000 mẫu val) mô phỏng đầy đủ mọi kiểu ô bảng tiếng Việt
chụp từ camera (cả bảng kế hoạch nhiều gạch đầu dòng, bảng hành chính cột hẹp, bảng điểm/hóa đơn).
Lưu checkpoint tại `models/table_cell_linebreak_net.pth`.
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

CELL_LB_FEAT_DIM = 20

_BULLET_START_RE = re.compile(r"^\s*(?:[-–—+*•▪▫➢➤]|o\s+)")
_NUM_START_RE = re.compile(r"^\s*(?:\d{1,2}[.)]|[a-zA-Z][.)]|(?:Bước|Giai đoạn|Mục|Phần|Lưu ý|Ghi chú)\b)", re.IGNORECASE)
_TIME_RE = re.compile(r"(?:\b\d{1,2}\s*[hHgG:]\s*\d{0,2}p?\b|\b\d{1,2}:\d{2}\b)")
_DATE_RE = re.compile(r"\b\d{1,2}[/\-.]\d{1,2}(?:[/\-.]\d{2,4})?\b")
_EMAIL_URL_RE = re.compile(r"(?:@|gmail\.com|yahoo\.|http://|https://|www\.)", re.IGNORECASE)
_SENTENCE_END_RE = re.compile(r"[.!?:;]\s*$")


class _ResMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x + self.net(x))


class TableCellLineBreakNet(nn.Module):
    """Mạng Residual MLP 3 tầng dự đoán xác suất xuống dòng (`\\n`) giữa 2 dòng liên tiếp trong ô bảng."""

    def __init__(self, in_dim: int = CELL_LB_FEAT_DIM, hidden: int = 96):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
        )
        self.b1 = _ResMLPBlock(hidden, dropout=0.10)
        self.b2 = _ResMLPBlock(hidden, dropout=0.10)
        self.b3 = _ResMLPBlock(hidden, dropout=0.08)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.b3(self.b2(self.b1(h)))
        return self.head(h)


def extract_cell_line_pair_features(
    curr_line: dict,
    next_line: dict,
    cell_x0: float,
    cell_x1: float,
    median_line_h: float,
    is_header_row: bool = False,
) -> np.ndarray:
    """
    Trích xuất vector 20 chiều chuẩn hóa cho cặp dòng liên tiếp (curr_line, next_line) trong một ô bảng.
    Mỗi dict gồm: `x0`, `y0`, `x1`, `y1`, `text`.
    """
    cell_w = max(24.0, float(cell_x1 - cell_x0))
    lh = max(12.0, float(median_line_h))

    cx0, cy0, cx1, cy1 = float(curr_line["x0"]), float(curr_line["y0"]), float(curr_line["x1"]), float(curr_line["y1"])
    nx0, ny0, nx1, ny1 = float(next_line["x0"]), float(next_line["y0"]), float(next_line["x1"]), float(next_line["y1"])
    ct = (curr_line.get("text") or "").strip()
    nt = (next_line.get("text") or "").strip()

    cw = max(1.0, cx1 - cx0)
    nw = max(1.0, nx1 - nx0)
    fill_curr = float(np.clip(cw / cell_w, 0.0, 1.2))
    fill_next = float(np.clip(nw / cell_w, 0.0, 1.2))
    right_gap_curr = float(np.clip((cell_x1 - cx1) / cell_w, -0.1, 1.0))
    left_off_curr = float(np.clip((cx0 - cell_x0) / cell_w, -0.1, 1.0))
    left_off_next = float(np.clip((nx0 - cell_x0) / cell_w, -0.1, 1.0))
    indent_diff = float(np.clip((nx0 - cx0) / cell_w, -0.6, 0.6))
    v_gap_ratio = float(np.clip((ny0 - cy1) / lh, -0.5, 3.5))

    curr_center_err = abs(((cx0 + cx1) * 0.5) - ((cell_x0 + cell_x1) * 0.5)) / cell_w
    next_center_err = abs(((nx0 + nx1) * 0.5) - ((cell_x0 + cell_x1) * 0.5)) / cell_w
    both_centered = 1.0 if (curr_center_err < 0.14 and next_center_err < 0.14 and fill_curr < 0.80 and fill_next < 0.80) else 0.0

    next_bullet = 1.0 if _BULLET_START_RE.match(nt) else 0.0
    curr_bullet = 1.0 if _BULLET_START_RE.match(ct) else 0.0
    next_num = 1.0 if _NUM_START_RE.match(nt) else 0.0
    curr_ends_colon = 1.0 if ct.endswith(":") else 0.0
    curr_ends_sent = 1.0 if _SENTENCE_END_RE.search(ct) else 0.0
    time_date_pair = 1.0 if (
        (_TIME_RE.search(ct) and _DATE_RE.search(nt))
        or (_DATE_RE.search(ct) and _TIME_RE.search(nt))
        or (_DATE_RE.search(ct) and _DATE_RE.search(nt))
    ) else 0.0
    email_or_url = 1.0 if (_EMAIL_URL_RE.search(ct) or _EMAIL_URL_RE.search(nt)) else 0.0
    next_starts_upper = 1.0 if (nt and nt[0].isupper()) else 0.0
    next_starts_lower = 1.0 if (nt and nt[0].islower()) else 0.0
    curr_is_short = 1.0 if (len(ct) <= 18 and fill_curr < 0.55) else 0.0
    hdr_flag = 1.0 if is_header_row else 0.0
    len_curr_norm = float(np.clip(len(ct) / 60.0, 0.0, 1.5))

    return np.array(
        [
            fill_curr,
            fill_next,
            right_gap_curr,
            left_off_curr,
            left_off_next,
            indent_diff,
            v_gap_ratio,
            both_centered,
            next_bullet,
            curr_bullet,
            next_num,
            curr_ends_colon,
            curr_ends_sent,
            time_date_pair,
            email_or_url,
            next_starts_upper,
            next_starts_lower,
            curr_is_short,
            hdr_flag,
            len_curr_norm,
        ],
        dtype=np.float32,
    )


def _synth_pair(rng: random.Random) -> Tuple[np.ndarray, int]:
    cell_x0 = rng.uniform(100.0, 800.0)
    cell_w = rng.uniform(110.0, 820.0)
    cell_x1 = cell_x0 + cell_w
    lh = rng.uniform(22.0, 44.0)
    y0 = rng.uniform(200.0, 1800.0)

    scenario = rng.choices(
        [
            "bullet_new",           # 1: - Item A ... \n - Item B (or + Sub-item)
            "bullet_wrap",          # 0: - Item A wraps onto line 2 without bullet
            "num_new",              # 1: 1. ... \n 2. ...
            "colon_new",            # 1: Gửi về mail BTC: \n email / để: / + item
            "sent_short_new",       # 1: ...chương trình. (short line) \n Câu mới độc lập
            "time_date_new",        # 1: 07h00p \n 10/08/2025
            "large_vgap_new",       # 1: Extra vertical spacing between two thoughts in cell
            "email_standalone",     # 1: email / url line separated from label or next word
            "stacked_list_new",     # 1: Chúa nhật \n Thứ hai \n Thứ ba (danh sách mục ngắn không gạch đầu dòng!)
            "centered_stack_new",   # 1: Cao, gầy \n hoặc \n vừa người. (căn giữa nhiều dòng riêng trong ô bảng!)
            "header_wrap",          # 0: Wrapped 2-line column header ("Họ, chữ đệm" + "và tên")
            "narrow_col_wrap",      # 0: Wrapped narrow column ("Đặt tên" + "team," + "slogan.")
            "body_wrap",            # 0: Normal full-width wrapped sentence inside cell
            "hanging_bullet_wrap",  # 0: "- Mỗi đội..." followed by indented continuation
        ],
        weights=[13, 14, 7, 9, 8, 8, 7, 5, 13, 12, 9, 10, 12, 9],
        k=1,
    )[0]

    is_hdr = False
    if scenario == "stacked_list_new":
        # Danh sách các mục ngắn xếp dọc trong 1 ô bảng không cần dấu gạch đầu dòng (vd: Chúa nhật\nThứ hai\nThứ ba..., hoặc danh sách tên/khoa/phòng)
        cx0 = cell_x0 + rng.uniform(4, 18)
        cw = cell_w * rng.uniform(0.18, 0.58)
        nx0 = cell_x0 + rng.uniform(4, 18)
        nw = cell_w * rng.uniform(0.18, 0.62)
        vgap = lh * rng.uniform(0.10, 0.65)
        ct = rng.choice(["Chúa nhật", "Thứ hai", "Thứ ba", "Thứ tư", "Thứ năm", "Thứ sáu", "Nguyễn Văn A", "Kế toán", "Nhân sự", "Màu lai nóng:", "Vừa đủ rộng"])
        nt = rng.choice(["Thứ hai", "Thứ ba", "Thứ tư", "Thứ năm", "Thứ sáu", "Thứ bảy", "Trần Thị B", "Kinh doanh", "Kỹ thuật", "Hành chính", "Màu lai lạnh:"])
        label = 1
    elif scenario == "centered_stack_new":
        # Các dòng ngắn căn giữa xếp chồng trong ô bảng (vd: "Cao, gầy\nhoặc\nvừa người.", "Vui vẻ, cởi mở,\nphóng khoáng,\nnhiệt tình.")
        cw = cell_w * rng.uniform(0.24, 0.72)
        nw = cell_w * rng.uniform(0.24, 0.72)
        cx0 = cell_x0 + (cell_w - cw) * 0.5 + rng.uniform(-6.0, 6.0)
        nx0 = cell_x0 + (cell_w - nw) * 0.5 + rng.uniform(-6.0, 6.0)
        vgap = lh * rng.uniform(0.12, 0.60)
        ct = rng.choice(["Cao, gầy", "hoặc", "Trắng, hồng,", "xanh, vàng nhẹ,", "Vui vẻ, cởi mở,", "phóng khoáng,", "Kẻ ngang,", "Trắng hoặc", "Vừa người,"])
        nt = rng.choice(["hoặc", "vừa người.", "xanh, vàng nhẹ,", "đỏ cam.", "phóng khoáng,", "nhiệt tình.", "sọc dọc, hoa vừa", "ngăm ngăm", "hơi gầy"])
        label = 1
    elif scenario == "bullet_new":
        # Dòng trên là cuối ý trước (có thể dài hoặc ngắn), dòng dưới bắt đầu bằng - / + / •
        cx0 = cell_x0 + rng.uniform(4, 24)
        cw = cell_w * rng.uniform(0.25, 0.94)
        nx0 = cell_x0 + rng.uniform(4, 34)
        nw = cell_w * rng.uniform(0.35, 0.94)
        vgap = lh * rng.uniform(0.15, 0.95)
        ct = rng.choice(["- Tên đội ngắn gọn, phù hợp chương trình.", "chương trình.", "hệ thống quản lý.", "điều phối nhóm.", "giới thiệu nhóm."])
        nt = rng.choice(["- Không sử dụng từ ngữ vi phạm", "+ Xác nhận email làm việc", "+ Cung cấp tên đội và slogan.", "• Nộp báo cáo đúng hạn", "- Gửi email đến BTC"])
        label = 1
    elif scenario == "bullet_wrap":
        cx0 = cell_x0 + rng.uniform(4, 18)
        cw = cell_w * rng.uniform(0.76, 0.96)
        nx0 = cell_x0 + rng.uniform(4, 26)
        nw = cell_w * rng.uniform(0.25, 0.95)
        vgap = lh * rng.uniform(0.08, 0.55)
        ct = rng.choice(["- Tên đội và slogan cần ngắn gọn,", "- Không sử dụng từ ngữ vi phạm", "+ Xác nhận email làm việc chính", "- Mỗi đội cần thống nhất một"])
        nt = rng.choice(["dễ nhớ, phù hợp với tinh thần của", "thuần phong mỹ tục và không liên", "thức của nhóm.", "người làm Leader, chịu trách"])
        label = 0
    elif scenario == "hanging_bullet_wrap":
        cx0 = cell_x0 + rng.uniform(4, 14)
        cw = cell_w * rng.uniform(0.78, 0.96)
        nx0 = cx0 + rng.uniform(8, 28)
        nw = cell_w * rng.uniform(0.28, 0.90)
        vgap = lh * rng.uniform(0.08, 0.52)
        ct = "- Mỗi đội chỉ sử dụng duy nhất một"
        nt = "email, đặt theo định dạng chuẩn"
        label = 0
    elif scenario == "num_new":
        cx0 = cell_x0 + rng.uniform(4, 20)
        cw = cell_w * rng.uniform(0.30, 0.94)
        nx0 = cell_x0 + rng.uniform(4, 24)
        nw = cell_w * rng.uniform(0.35, 0.94)
        vgap = lh * rng.uniform(0.15, 0.90)
        ct = rng.choice(["1. Hoàn thành khảo sát ban đầu.", "kế hoạch đề ra.", "theo đúng quy định."])
        nt = rng.choice(["2. Báo cáo kết quả thực hiện.", "a) Chuẩn bị hồ sơ", "Bước 2: Kiểm tra thiết bị", "Lưu ý: Nộp bản mềm"])
        label = 1
    elif scenario == "colon_new":
        cx0 = cell_x0 + rng.uniform(4, 22)
        cw = cell_w * rng.uniform(0.18, 0.85)
        nx0 = cell_x0 + rng.uniform(4, 26)
        nw = cell_w * rng.uniform(0.15, 0.88)
        vgap = lh * rng.uniform(0.12, 1.60)
        ct = rng.choice(["- Gửi về mail BTC:", "- Gửi email đến BTC theo địa chỉ:", "để:", "Ghi chú:", "Yêu cầu:"])
        nt = rng.choice(["bannangthep@gmail.com", "để:", "+ Xác nhận email làm việc", "- Chuẩn bị tài liệu", "Nguyễn Văn A"])
        label = 1
    elif scenario == "sent_short_new":
        cx0 = cell_x0 + rng.uniform(4, 20)
        cw = cell_w * rng.uniform(0.16, 0.62)  # kết câu sớm, dư khoảng trắng phải lớn!
        nx0 = cell_x0 + rng.uniform(4, 24)
        nw = cell_w * rng.uniform(0.30, 0.94)
        vgap = lh * rng.uniform(0.22, 1.10)
        ct = rng.choice(["chương trình.", "suốt Chiến dịch.", "điều phối nhóm.", "hết hạn nộp."])
        nt = rng.choice(["Mỗi đội cần thống nhất một người", "Ban tổ chức sẽ kiểm tra", "Liên hệ phụ trách khi cần"])
        label = 1
    elif scenario == "time_date_new":
        cell_w = rng.uniform(110.0, 260.0)
        cell_x1 = cell_x0 + cell_w
        cw = cell_w * rng.uniform(0.35, 0.68)
        nw = cell_w * rng.uniform(0.45, 0.78)
        cx0 = cell_x0 + (cell_w - cw) * 0.5 + rng.uniform(-6, 6)
        nx0 = cell_x0 + (cell_w - nw) * 0.5 + rng.uniform(-6, 6)
        vgap = lh * rng.uniform(0.15, 0.75)
        ct = rng.choice(["07h00p", "17h30", "08:30", "23h59p", "09/08/2025"])
        nt = rng.choice(["10/08/2025", "15/09/2026", "01/12/2025", "14h00"])
        label = 1
    elif scenario == "large_vgap_new":
        cx0 = cell_x0 + rng.uniform(4, 22)
        cw = cell_w * rng.uniform(0.22, 0.88)
        nx0 = cell_x0 + rng.uniform(4, 22)
        nw = cell_w * rng.uniform(0.22, 0.88)
        vgap = lh * rng.uniform(1.15, 2.80)
        ct = rng.choice(["Gửi email đến BTC theo địa chỉ:", "Thông tin đội trưởng", "Địa điểm tập trung"])
        nt = rng.choice(["để:", "Phòng 302 Khu A", "Khu A6 Đại học Sư phạm"])
        label = 1
    elif scenario == "email_standalone":
        cx0 = cell_x0 + rng.uniform(4, 20)
        cw = cell_w * rng.uniform(0.35, 0.78)
        nx0 = cell_x0 + rng.uniform(4, 20)
        nw = cell_w * rng.uniform(0.15, 0.82)
        vgap = lh * rng.uniform(0.18, 1.20)
        ct = rng.choice(["info.team@gmail.com", "https://docforge.vn"])
        nt = rng.choice(["để:", "Hạn chót trước 17h", "+ Xác nhận đăng ký"])
        label = 1
    elif scenario == "header_wrap":
        is_hdr = True
        cell_w = rng.uniform(100.0, 320.0)
        cell_x1 = cell_x0 + cell_w
        cw = cell_w * rng.uniform(0.45, 0.88)
        nw = cell_w * rng.uniform(0.30, 0.82)
        cx0 = cell_x0 + (cell_w - cw) * 0.5
        nx0 = cell_x0 + (cell_w - nw) * 0.5
        vgap = lh * rng.uniform(0.10, 0.55)
        ct = rng.choice(["Họ, chữ đệm", "Ngày, tháng,", "Số định danh", "Mối quan hệ", "Giới", "Đơn vị"])
        nt = rng.choice(["và tên", "năm sinh", "cá nhân", "với chủ hộ", "tính", "tính tiền"])
        label = 0
    elif scenario == "narrow_col_wrap":
        cell_w = rng.uniform(95.0, 240.0)
        cell_x1 = cell_x0 + cell_w
        cx0 = cell_x0 + rng.uniform(4, 16)
        nx0 = cell_x0 + rng.uniform(4, 16)
        cw = cell_w * rng.uniform(0.50, 0.92)
        nw = cell_w * rng.uniform(0.35, 0.90)
        vgap = lh * rng.uniform(0.08, 0.52)
        ct = rng.choice(["Đặt tên", "team,", "Tạo", "email,", "bầu", "Leader", "Nghiệm thu"])
        nt = rng.choice(["team,", "slogan.", "email,", "bầu", "Leader", "team.", "thiết bị"])
        label = 0
    else:  # body_wrap
        cx0 = cell_x0 + rng.uniform(4, 20)
        nx0 = cell_x0 + rng.uniform(4, 22)
        cw = cell_w * rng.uniform(0.74, 0.97)
        nw = cell_w * rng.uniform(0.22, 0.96)
        vgap = lh * rng.uniform(0.08, 0.55)
        ct = rng.choice(["dễ nhớ, phù hợp với tinh thần của", "thuần phong mỹ tục và không liên", "nhiệm chính trong việc liên lạc và", "không thay đổi trong suốt Chiến"])
        nt = rng.choice(["chương trình.", "quan đến chính trị hay tôn giáo.", "điều phối nhóm.", "dịch."])
        label = 0

    curr_d = {"x0": cx0, "y0": y0, "x1": min(cell_x1, cx0 + cw), "y1": y0 + lh, "text": ct}
    next_d = {"x0": nx0, "y0": y0 + lh + vgap, "x1": min(cell_x1, nx0 + nw), "y1": y0 + 2 * lh + vgap, "text": nt}
    feat = extract_cell_line_pair_features(curr_d, next_d, cell_x0, cell_x1, lh, is_header_row=is_hdr)
    return feat, label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=20000)
    ap.add_argument("--val", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    args = ap.parse_args()

    torch.set_num_threads(4)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_path = os.path.join(root, "models", "table_cell_linebreak_net.pth")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    t0 = time.time()
    rng_tr = random.Random(20261122)
    rng_va = random.Random(99887766)
    tr_data = [_synth_pair(rng_tr) for _ in range(args.train)]
    va_data = [_synth_pair(rng_va) for _ in range(args.val)]
    X_tr = torch.from_numpy(np.stack([d[0] for d in tr_data]))
    y_tr = torch.tensor([d[1] for d in tr_data], dtype=torch.long)
    X_va = torch.from_numpy(np.stack([d[0] for d in va_data]))
    y_va = torch.tensor([d[1] for d in va_data], dtype=torch.long)
    print(f"[CellLineBreakAI] Sinh {args.train} train + {args.val} val cặp dòng trong ô bảng trong {time.time() - t0:.2f}s", flush=True)

    tr_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=args.bs, shuffle=True)
    model = TableCellLineBreakNet()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_acc = -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for xb, yb in tr_loader:
            opt.zero_grad()
            logits = model(xb)
            loss = F.cross_entropy(logits, yb, label_smoothing=0.02)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item()) * len(xb)
        sched.step()

        model.eval()
        with torch.no_grad():
            vl = model(X_va)
            preds = vl.argmax(1)
            acc = float((preds == y_va).float().mean().item())
            m0 = y_va == 0
            m1 = y_va == 1
            acc0 = float((preds[m0] == 0).float().mean().item())
            acc1 = float((preds[m1] == 1).float().mean().item())
        if ep in (1, 2, 5, 10, 15, args.epochs) or acc > best_acc:
            print(f"Epoch {ep:02d}/{args.epochs} | loss={loss_sum/len(X_tr):.4f} | val_acc={acc:.4f} (SAME_PARA={acc0:.4f}, NEWLINE={acc1:.4f})", flush=True)
        if acc > best_acc:
            best_acc = acc
            torch.save({"state_dict": model.state_dict(), "val_acc": acc, "acc_same": acc0, "acc_newline": acc1, "epoch": ep}, out_path)

    print(f"[CellLineBreakAI] Đã lưu {out_path} (best_val_acc={best_acc:.4f})", flush=True)


if __name__ == "__main__":
    main()
