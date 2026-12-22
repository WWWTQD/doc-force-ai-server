# -*- coding: utf-8 -*-
"""
Huấn luyện lại DeepDocumentTypographyResNet v4 (Native-Height Multi-Window) trên 22 font TrueType thật
(Times New Roman, Georgia, Arial, Calibri, Tahoma, Verdana - đủ Regular/Bold/Italic/Bold-Italic)
kết hợp mô phỏng quang học camera chụp sách/tài liệu thật:
  - Chuẩn hóa chiều cao chữ cố định 26px (tỉ lệ gốc 1:1, cắt cửa sổ 128x32) — KHÔNG BAO GIỜ ép dòng dài
    1400px xuống chiều cao 4px như trước đây!
  - Mô phỏng dải bút dạ quang (highlighter band), gạch chân in/bút bi sát nét chân chữ, bóng gáy sách,
    nếp gấp giấy, mờ tiêu cự và phân bố ảnh sau Soft-Normalize / U-Net v5.1.
  - Bổ sung hard negatives cho gạch chân (mép dưới dải highlight không có gạch chân, rìa dòng kế dưới)
    và hard negatives cho in nghiêng (nghiêng camera ±2.5° không phải chữ Italic).

Lưu checkpoint tương thích 100% với `ocr_engine.py` tại `models/typography_real_best.pth`.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Dataset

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


class _ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + x)


class DeepDocumentTypographyResNet(nn.Module):
    """Kiến trúc 5 đầu ra (Bold, Italic, Serif, FontSize, Underline) khớp hoàn toàn với `ocr_engine.py`."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )
        self.res1 = _ResidualBlock(32)
        self.down1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.res2 = _ResidualBlock(64)
        self.down2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        self.res3 = _ResidualBlock(128)
        self.down3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )
        self.res4 = _ResidualBlock(256)
        self.res5 = _ResidualBlock(256)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.3)

        self.head_bold = nn.Sequential(
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 2)
        )
        self.head_italic = nn.Sequential(
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 2)
        )
        self.head_serif = nn.Sequential(
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 2)
        )
        self.head_size = nn.Sequential(
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Linear(128, 1)
        )
        self.head_underline = nn.Sequential(
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 2)
        )

    def forward(self, x: torch.Tensor):
        x = self.res1(self.stem(x))
        x = self.res2(self.down1(x))
        x = self.res3(self.down2(x))
        x = self.res5(self.res4(self.down3(x)))
        feat = self.dropout(self.global_pool(x).flatten(1))
        return (
            self.head_bold(feat),
            self.head_italic(feat),
            self.head_serif(feat),
            self.head_size(feat).squeeze(-1),
            self.head_underline(feat),
        )


def _tight_vertical_band(crop: np.ndarray, pad_top: int = 3, pad_bot: int = 5) -> np.ndarray:
    """Co nhẹ biên trên/dưới quanh vùng mực (giữ thêm pad_bot để không cắt mất nét gạch chân)."""
    if crop.size == 0 or crop.shape[0] < 10:
        return crop
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    p85 = float(np.percentile(gray, 85))
    thresh = max(40.0, p85 - 28.0)
    row_ink = (gray < thresh).sum(axis=1)
    nz = np.where(row_ink >= max(2, int(gray.shape[1] * 0.015)))[0]
    if len(nz) >= 6:
        y0 = max(0, int(nz[0]) - pad_top)
        y1 = min(gray.shape[0], int(nz[-1]) + pad_bot + 1)
        if (y1 - y0) >= 10:
            return gray[y0:y1, :]
    return gray


def preprocess_crop_for_typo(crop: np.ndarray, window_pos: float | None = None) -> np.ndarray:
    """
    Chuẩn hóa ảnh dòng chữ về khung 32x128 theo CHIỀU CAO GỐC (nh = 26px, giữ tỉ lệ 1:1):
      - Nếu dòng rộng hơn 124px sau khi scale theo chiều cao -> cắt cửa sổ 124px theo `window_pos`
        (mặc định 0.5 = giữa dòng), tuyệt đối KHÔNG bóp méo chiều cao chữ xuống 4px!
      - Nếu dòng ngắn hơn 124px -> căn giữa trên nền sáng cùng tông nền dòng.
    """
    if crop is None or crop.size == 0:
        return np.full((32, 128), 255, dtype=np.uint8)
    gray = _tight_vertical_band(crop)
    ch, cw = gray.shape[:2]
    if ch < 4 or cw < 4:
        return np.full((32, 128), 255, dtype=np.uint8)

    target_h = 26
    scale = float(target_h) / float(max(1, ch))
    nw = max(8, int(round(cw * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(gray, (nw, target_h), interpolation=interp)

    bg_fill = int(np.clip(np.percentile(resized, 92), 185, 255))
    canvas = np.full((32, 128), bg_fill, dtype=np.uint8)
    oy = (32 - target_h) // 2

    if nw <= 124:
        ox = (128 - nw) // 2
        canvas[oy : oy + target_h, ox : ox + nw] = resized
    else:
        pos = 0.5 if window_pos is None else float(np.clip(window_pos, 0.0, 1.0))
        max_x0 = nw - 124
        x0 = int(round(pos * max_x0))
        canvas[oy : oy + target_h, 2:126] = resized[:, x0 : x0 + 124]
    return canvas


def extract_native_typo_windows(crop: np.ndarray, max_windows: int = 5) -> List[np.ndarray]:
    """
    Tách một ảnh dòng chữ bất kỳ thành 1..max_windows cửa sổ 32x128 ở độ phân giải chữ gốc (nh=26px),
    đảm bảo đánh giá chính xác Bold / Italic / Underline trên cả dòng ngắn lẫn dòng rộng 1500px.
    """
    if crop is None or crop.size == 0:
        return [np.full((32, 128), 255, dtype=np.uint8)]
    gray = _tight_vertical_band(crop)
    ch, cw = gray.shape[:2]
    if ch < 4 or cw < 4:
        return [np.full((32, 128), 255, dtype=np.uint8)]
    nw = max(8, int(round(cw * (26.0 / float(max(1, ch))))))
    if nw <= 145:
        return [preprocess_crop_for_typo(gray, window_pos=0.5)]
    n_win = min(max_windows, max(2, int(round(nw / 110.0))))
    positions = np.linspace(0.06, 0.94, n_win)
    return [preprocess_crop_for_typo(gray, window_pos=float(p)) for p in positions]


def synthesize_typo_sample(
    catalog: dict,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> Tuple[np.ndarray, int, int, int, float, int]:
    keys = [k for k, paths in catalog.items() if paths]
    is_serif, is_bold, is_italic = rng.choice(keys)
    fpath = rng.choice(catalog[(is_serif, is_bold, is_italic)])

    size_pt = rng.choice([11.5, 12.0, 12.5, 13.0, 13.5, 14.0, 15.0, 16.0, 17.0, 18.0])
    dpi_factor = rng.uniform(1.8, 2.6)
    font_px = max(20, int(round(size_pt * dpi_factor)))

    try:
        font = _get_font(fpath, font_px)
    except Exception:
        font = ImageFont.load_default()

    # Sinh cả cụm ngắn (2-3 từ) lẫn dòng đầy đủ (4-10 từ) rồi lấy cửa sổ native-height 128x32
    short_phrase_mode = rng.random() < 0.35
    n_words = rng.randint(2, 4) if short_phrase_mode else rng.randint(5, 10)
    text = random_vietnamese_line(
        rng,
        min_words=n_words,
        max_words=max(n_words, n_words + 1),
        allow_upper=(size_pt >= 14.0 or rng.random() < 0.22),
        allow_numbering=(rng.random() < 0.28),
    )
    if short_phrase_mode and rng.random() < 0.40:
        text = text.rstrip(".,:") + rng.choice([":", ",", "."])
    if len(text) > 56:
        text = text[:56].strip()

    dummy = Image.new("L", (10, 10), 255)
    d = ImageDraw.Draw(dummy)
    bbox = d.textbbox((0, 0), text, font=font)
    tw = max(32, bbox[2] - bbox[0])
    th = max(20, bbox[3] - bbox[1])

    pad_x = rng.randint(8, 16)
    pad_y = rng.randint(5, 11)
    w = tw + pad_x * 2
    h = th + pad_y * 2 + 4
    bg = rng.randint(196, 252)
    ink = rng.randint(12, 85)

    img = Image.new("L", (w, h), bg)
    draw = ImageDraw.Draw(img)

    # 30% mô phỏng dải bút dạ quang (highlighter band) phía sau chữ giống trang sách học sinh/sinh viên
    has_highlighter = rng.random() < 0.30
    if has_highlighter:
        hl_val = rng.randint(118, 178)
        hl_y0 = max(0, pad_y - rng.randint(1, 5))
        hl_y1 = min(h - 1, pad_y + th + rng.randint(1, 5))
        hl_x0 = max(0, pad_x - rng.randint(0, 6))
        hl_x1 = min(w - 1, pad_x + tw + rng.randint(0, 6))
        draw.rectangle([hl_x0, hl_y0, hl_x1, hl_y1], fill=hl_val)

    draw.text((pad_x - bbox[0], pad_y - bbox[1]), text, fill=ink, font=font)

    # 38% mẫu có gạch chân (in thật hoặc gạch tay hơi lượn, đôi khi nằm trên nền dạ quang hoặc chạm descender)
    is_underline = 1 if rng.random() < 0.38 else 0
    if is_underline:
        ul_y = min(h - 2, pad_y + th + rng.randint(-2, 3))
        ul_x0 = max(2, pad_x + rng.randint(-2, max(1, int(tw * 0.05))))
        ul_x1 = min(w - 2, pad_x + tw - rng.randint(0, max(1, int(tw * 0.05))))
        ul_ink = min(145, ink + rng.randint(0, 32))
        ul_w = rng.choice([1, 2, 2, 3])
        if ul_x1 > ul_x0 + 14:
            if rng.random() < 0.45:
                # Gạch tay bằng bút bi/bút chì hơi lượn nhẹ 1-2px
                pts_ul = []
                n_seg = rng.randint(4, 8)
                for si in range(n_seg + 1):
                    px = int(ul_x0 + (ul_x1 - ul_x0) * si / n_seg)
                    py = int(np.clip(ul_y + rng.randint(-1, 1), 1, h - 2))
                    pts_ul.append((px, py))
                draw.line(pts_ul, fill=ul_ink, width=ul_w)
            else:
                draw.line([(ul_x0, ul_y), (ul_x1, ul_y)], fill=ul_ink, width=ul_w)
    else:
        # 24% hard negative cho gạch chân: mép chữ dòng dưới HOẶC đường viền bảng ngang sát rìa đáy ảnh (KHÔNG phải underline!)
        r_hn = rng.random()
        if r_hn < 0.14:
            bleed_txt = random_vietnamese_line(rng, min_words=2, max_words=5, allow_upper=False, allow_numbering=False)
            draw.text((pad_x, h - rng.randint(2, 5)), bleed_txt, fill=min(200, ink + 25), font=font)
        elif r_hn < 0.24:
            # Đường viền bảng ngang kéo tràn suốt toàn chiều rộng ảnh ở mép cực đáy (h - 1..2) hoặc mép đỉnh (0..1)
            y_tbl_edge = h - 1 if rng.random() < 0.7 else 1
            draw.line([(0, y_tbl_edge), (w - 1, y_tbl_edge)], fill=min(155, ink + rng.randint(10, 45)), width=rng.choice([1, 2]))

    raw_arr = np.array(img, dtype=np.uint8)

    # 34% mô phỏng vết gấp giấy / bóng gáy sách cục bộ
    if rng.random() < 0.34:
        crease_x = rng.randint(int(w * 0.15), int(w * 0.85))
        crease_w = rng.randint(8, 22)
        xs_grid = np.arange(w, dtype=np.float32)[None, :]
        crease_profile = np.exp(-((xs_grid - crease_x) ** 2) / (2.0 * (crease_w * 0.45) ** 2))
        drop_amt = rng.uniform(18.0, 56.0)
        raw_arr = np.clip(raw_arr.astype(np.float32) - drop_amt * crease_profile, 0.0, 255.0).astype(np.uint8)
        if rng.random() < 0.5:
            raw_arr = cv2.GaussianBlur(raw_arr, (3, 3), sigmaX=rng.uniform(0.65, 1.30))

    # Góc nghiêng dư ±2.5° của camera để mạng phân biệt vững giữa Italic thật vs dòng thẳng bị nghiêng nhẹ
    gray = apply_camera_optics(raw_arr, rng, np_rng, max_skew_deg=2.5)

    # 50% mô phỏng ảnh sau Soft-Luma Normalization / U-Net v5.1 (khử phần lớn dải highlight nhưng giữ nguyên nét mực)
    if rng.random() < 0.50:
        if has_highlighter and rng.random() < 0.65:
            # Sau soft_normalize_luma, nền highlight sáng lên nhưng đôi khi còn sót viền xám nhẹ
            p88 = max(145.0, float(np.percentile(gray, 88)))
            gray = np.clip((gray.astype(np.float32) / p88) * 246.0, 0.0, 255.0).astype(np.uint8)
        else:
            p95 = max(175.0, float(np.percentile(gray, 95)))
            gray = np.clip((gray.astype(np.float32) / p95) * 254.0, 0.0, 255.0).astype(np.uint8)
        gamma = rng.uniform(0.82, 1.35)
        gray = np.clip(255.0 * np.power(gray.astype(np.float32) / 255.0, gamma), 0.0, 255.0).astype(np.uint8)

    # Cắt cửa sổ native-height 32x128 tại vị trí ngẫu nhiên trên dòng
    win_pos = rng.uniform(0.05, 0.95)
    canvas = preprocess_crop_for_typo(gray, window_pos=win_pos)
    return canvas, is_bold, is_italic, is_serif, float(size_pt), is_underline


class TypographyDataset(Dataset):
    def __init__(self, samples: List[Tuple[np.ndarray, int, int, int, float, int]]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        canvas, b, it, sf, sz, ul = self.samples[idx]
        x = torch.from_numpy(canvas.astype(np.float32) / 255.0).unsqueeze(0)
        return (
            x,
            torch.tensor(b, dtype=torch.long),
            torch.tensor(it, dtype=torch.long),
            torch.tensor(sf, dtype=torch.long),
            torch.tensor(sz, dtype=torch.float32),
            torch.tensor(ul, dtype=torch.long),
        )


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    tot = 0
    ok_b = ok_i = ok_s = ok_u = 0
    mae_sz = 0.0
    with torch.no_grad():
        for x, b, it, sf, sz, ul in loader:
            x = x.to(device)
            pb, pi, ps, psz, pu = model(x)
            ok_b += int((pb.argmax(1).cpu() == b).sum().item())
            ok_i += int((pi.argmax(1).cpu() == it).sum().item())
            ok_s += int((ps.argmax(1).cpu() == sf).sum().item())
            ok_u += int((pu.argmax(1).cpu() == ul).sum().item())
            mae_sz += float(torch.abs(psz.cpu() - sz).sum().item())
            tot += int(x.size(0))
    return ok_b / tot, ok_i / tot, ok_s / tot, mae_sz / tot, ok_u / tot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-samples", type=int, default=8000)
    parser.add_argument("--val-samples", type=int, default=1200)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=9e-4)
    parser.add_argument("--resume-weights", type=str, default="")
    args = parser.parse_args()

    try:
        torch.set_num_threads(4)
    except Exception:
        pass

    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(root_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    out_path = os.path.join(models_dir, "typography_real_best.pth")

    catalog = discover_font_catalog(os.path.join(models_dir, "fonts"))
    print(f"[TypographyAI v4] Số lượng TrueType fonts khả dụng: {sum(len(v) for v in catalog.values())}")

    t0 = time.time()
    tr_rng = random.Random(20261121)
    tr_np = np.random.default_rng(20261121)
    va_rng = random.Random(88776655)
    va_np = np.random.default_rng(88776655)

    train_samples = [synthesize_typo_sample(catalog, tr_rng, tr_np) for _ in range(args.train_samples)]
    val_samples = [synthesize_typo_sample(catalog, va_rng, va_np) for _ in range(args.val_samples)]
    print(f"[TypographyAI v4] Đã sinh {len(train_samples)} mẫu train + {len(val_samples)} mẫu val (Native-Height 26px) trong {time.time()-t0:.2f}s.")

    train_loader = DataLoader(TypographyDataset(train_samples), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TypographyDataset(val_samples), batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DeepDocumentTypographyResNet().to(device)
    best_avg_acc = -1.0
    if args.resume_weights and os.path.exists(args.resume_weights):
        ckpt = torch.load(args.resume_weights, map_location=device)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
        ab0, ai0, asf0, mae0, au0 = evaluate(model, val_loader, device)
        best_avg_acc = (ab0 + ai0 + asf0 + au0) / 4.0
        print(f"[TypographyAI v4] Resume từ {args.resume_weights}: val Bold={ab0:.4f} Italic={ai0:.4f} Underline={au0:.4f} Serif={asf0:.4f} SizeMAE={mae0:.2f}pt")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        loss_sum = 0.0
        n_tot = 0
        for x, b, it, sf, sz, ul in train_loader:
            x = x.to(device)
            b, it, sf, sz, ul = b.to(device), it.to(device), sf.to(device), sz.to(device), ul.to(device)
            optimizer.zero_grad()
            pb, pi, ps, psz, pu = model(x)
            loss = (
                1.3 * F.cross_entropy(pb, b, label_smoothing=0.02)
                + 2.0 * F.cross_entropy(pi, it, label_smoothing=0.02)
                + 0.8 * F.cross_entropy(ps, sf, label_smoothing=0.02)
                + 1.8 * F.cross_entropy(pu, ul, label_smoothing=0.02)
                + 0.08 * F.smooth_l1_loss(psz, sz)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            loss_sum += float(loss.item()) * x.size(0)
            n_tot += int(x.size(0))
        scheduler.step()

        ab, ai, asf, mae, au = evaluate(model, val_loader, device)
        # Ưu tiên tối đa 3 thuộc tính cốt lõi Bold + Italic + Underline
        score = 0.32 * ab + 0.34 * ai + 0.28 * au + 0.06 * asf
        print(
            f"Epoch {ep:02d}/{args.epochs} ({time.time()-ep_t0:.1f}s) | loss={loss_sum/n_tot:.4f} | "
            f"val Bold={ab:.4f} Italic={ai:.4f} Underline={au:.4f} Serif={asf:.4f} SizeMAE={mae:.2f}pt"
        )
        if score > best_avg_acc:
            best_avg_acc = score
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": ep,
                    "preprocess_mode": "native_height_26px",
                    "val_bold_acc": ab,
                    "val_italic_acc": ai,
                    "val_underline_acc": au,
                    "val_serif_acc": asf,
                    "val_size_mae": mae,
                },
                out_path,
            )
    print(f"[TypographyAI v4] Hoàn tất! Đã lưu model vào {out_path} (weighted_score={best_avg_acc:.4f}).")


if __name__ == "__main__":
    main()
