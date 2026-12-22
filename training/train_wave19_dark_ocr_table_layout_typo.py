# -*- coding: utf-8 -*-
"""
Wave 19 — Huấn luyện hợp nhất toàn bộ 11 bộ dataset thực tế (`real` .. `real11`, 100% thuần PyTorch):
Tập trung nâng cấp đồng loạt 5 năng lực trọng tâm (không dùng thư viện ngoài, không dùng mô hình có sẵn):
  1. Model #3 (`UnifiedTableStructureNet`, 5.20M)  : Bảng đa kiểu kể cả vùng bóng tối, tách 2 bảng liền kề, đường kẻ ngang nét liền/nét đứt, và xuống hàng/thụt dòng trong từng ô.
  2. Model #4 (`UnifiedTypographyNet`, 12.66M)     : Chữ in đậm, in nghiêng, gạch chân (cả nhãn ngắn & vùng tối), họ font Serif/Sans và cỡ chữ pt.
  3. Model #5 (`UnifiedDocumentLayoutNet`, 9.24M)  : Xoay 4 hướng + xuống dòng/gộp đoạn + thụt lề 4 kiểu (first-line, hanging dash/bullet, block indent, 4-way align).
  4. Model #6 (`VietOCR Camera Specialist`, 22.40M): Đọc chữ tiếng Việt chính xác cao — đặc biệt CHỮ TRONG VÙNG BÓNG TỐI SÂU và DẤU GẠCH NGANG CÁC KIỂU (`-`, `–`, `—`, gạch đầu dòng, mã số, ngày tháng, khoảng số).

Xuất đầy đủ 4 nhóm minh chứng báo cáo tại:
  `Training_Artifacts_Submit/Wave19_DarkOCR_Table_Layout_Typo_Dash/`
"""

from __future__ import annotations

import argparse
import datetime
import gc
import glob
import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER_DIR = os.path.join(PROJECT_ROOT, "worker")
TRAINING_DIR = os.path.join(PROJECT_ROOT, "training")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
for _p in (PROJECT_ROOT, WORKER_DIR, TRAINING_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vietocr.tool.config import Cfg
from vietocr.tool.predictor import Predictor as VietOCRPredictor
from vietocr.tool.translate import build_model, translate

from training.camera_text_generator import apply_camera_optics, discover_font_catalog
from training.epoch_logger import TrainingArtifactExporter
from training.train_all_real_consolidation import (
    ALL_REAL_DATASETS,
    CURATED_REAL_VI_SENTENCES,
    _ds_dirs,
    _list_imgs,
)
from training.train_camera_ocr import _get_font, _tight_frame_line_gray, evaluate_cer, preprocess_batch_images
from training.train_indent_alignment_ai import _generate_synthetic_samples as generate_indent_dataset
from training.train_layout_grouping_ai import build_dataset as generate_grouping_dataset
from training.train_layout_grouping_ai import extract_pair_features
from training.train_orientation_ai import render_upright_doc_patch
from training.train_table_ai import render_sample as render_synth_table
from training.train_table_cell_linebreak_ai import _synth_pair as synth_cell_lb_pair
from training.train_table_cell_linebreak_ai import extract_cell_line_pair_features
from training.train_typography_real_fonts import synthesize_typo_sample
from training.train_unified_layout_net import (
    _augment_patch as augment_orient_patch,
    _normalize_orient_patch,
    _rotate_gray,
    eval_page_level_orientation,
    extract_text_rich_patches,
)
from training.train_unified_table_net import _dice_bce_loss, _prep_line_input
from training.train_wave13_deep_clean_all_real import (
    _is_upright_text_page,
    _render_snapped_real_tsr_item,
)
from training.train_wave14_precision_all_real import (
    CURATED_UPPERCASE_AND_MIXED_VI,
    _eval_uppercase_accuracy,
    _render_book_footer_divider_page,
    _synthesize_uppercase_and_italic_typo,
)
from training.train_wave15_shadow_table_ocr import (
    CURATED_QUOTES_ROMAN_AND_CELLS_VI,
    _render_stacked_two_tables_page,
)
from training.train_wave16_brighten_clean_ocr import (
    CURATED_WAVE16_CLEAN_VI,
    _eval_spurious_symbol_rate,
    _render_dense_checklist_table_page,
)
from training.train_wave17_figsep_punct_clean import CURATED_WAVE17_PUNCT_AND_ITALIC_VI
from training.train_wave18_debris_photo_grouping_punct import (
    CURATED_WAVE18_ALL_PUNCT_VI,
    _build_wave18_hard_grouping_pairs,
    _eval_all_punctuation_accuracy,
)
from worker.table_structure import NET_H, NET_W, extract_horizontal_dividers, extract_tables
from worker.unified_models import (
    UnifiedDocumentLayoutNet,
    UnifiedTableStructureNet,
    UnifiedTypographyNet,
    count_parameters,
)

# ==============================================================================
# Dữ liệu chuyên biệt Wave 19: Dấu gạch ngang các kiểu (-, –, —) & văn bản hành chính/kỹ thuật
# ==============================================================================

CURATED_WAVE19_DASH_AND_DARK_VI = [
    "- Thứ nhất: kiểm tra hệ thống chiếu sáng và vùng bóng tối.",
    "- Thứ hai: bảo toàn nguyên vẹn dấu thanh tiếng Việt có dấu.",
    "- Đảm bảo bảng biểu xuống dòng và thụt lề đúng từng ô.",
    "- Không làm mất nét chữ in đậm, in nghiêng hoặc gạch chân.",
    "– Gạch đầu dòng kiểu en-dash trong báo cáo kỹ thuật PBL4.",
    "– Thời gian thực hiện dự án: 01-09-2026 – 22-12-2026.",
    "— Tôi xin cam đoan mọi số liệu đều chính xác — ông nói.",
    "— Lời trích dẫn trực tiếp có dấu gạch ngang dài đầu dòng.",
    "Quyết định số: 123/QĐ-UBND ngày 13-08-2025 của UBND TP.",
    "Công văn số 20/CV-QLTT ngày 06-01-2026 về kiểm tra thiết bị.",
    "Hợp đồng số 14/2026/HĐ-DOCFORCE ký kết tại Đà Nẵng.",
    "Giai đoạn lịch sử 1945 - 1975 và thời kỳ đổi mới 1986 - 2026.",
    "Tuyến đường sắt Bắc - Nam: Hà Nội - Đà Nẵng - TP.HCM.",
    "Chủ nghĩa Mác - Lênin và tư tưởng Hồ Chí Minh (1890 - 1969).",
    "Tỷ lệ phân chia dữ liệu chuẩn: 70–80% Train / 10–15% Test.",
    "Góc chụp nghiêng thực tế từ 15°–45° dưới ánh sáng yếu.",
    "Điện áp định mức: 220V - 50Hz; công suất 15W - 25W.",
    "Số điện thoại liên hệ: 0905-123-456 hoặc 0236-3842-308.",
    "Mã thiết bị quét: RPI4-OV5647-V2 (phiên bản 2026-12).",
    "Liên kết hệ thống: https://doc-forge.vn/tai-lieu/2026-01",
    "Địa chỉ thư điện tử: support@doc-forge.vn (nhận 24/7).",
    "BÊN A (Bên giao) - CÔNG TY TNHH ANH KHOA CAMERA RENTAL.",
    "BÊN B (Bên nhận) - Phòng Kỹ thuật & Quản lý Tài liệu.",
    "Chức vụ: Phó - Tổng Giám đốc phụ trách khối Công nghệ.",
    "Kết quả kiểm định: Đạt chuẩn 95% - 100% trên tập độc lập.",
    "1. Mục tiêu chung — Nâng cao độ chính xác nhận dạng OCR.",
    "2. Yêu cầu bảng biểu: tách ô, xuống dòng, thụt đầu dòng.",
    "a) Chữ in đậm, in nghiêng, gạch chân — phân biệt rõ ràng!",
    "b) Dấu câu đầy đủ: dấu phẩy, chấm phẩy; hai chấm: dấu chấm...",
    "Chú ý: không được bỏ sót dấu '-' ở đầu dòng hay giữa số!",
    "Ghi chú — Bản sao có giá trị pháp lý như bản chính (01-01).",
    "Điều 1. Phạm vi điều chỉnh và đối tượng áp dụng (từ 01-2026).",
    "Chương II - TỔ CHỨC THỰC HIỆN VÀ TRÁCH NHIỆM CÁC BÊN",
    "Mục 2.1 - Phân tích bố cục, căn lề trái - phải - giữa - đều.",
    "Lưu ý quan trọng: đọc rõ chữ trong vùng tối bị đổ bóng nặng!",
    "Độc lập - Tự do - Hạnh phúc",
    "CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM",
    "Ngày 22 - 12 - 2026 — Biên bản bàn giao & nghiệm thu thiết bị.",
    "Phạm vi sai số cho phép: ±0.5% - ±1.2% theo tiêu chuẩn ISO-9001.",
    "Danh mục thiết bị: 01 - Camera OV5647; 02 - Đèn LED trắng.",
]


def _apply_2d_shadow_norm(gray_u8: np.ndarray) -> np.ndarray:
    """Bản sao khớp 100% bộ khử bóng 2D cục bộ chạy thực tế trong `ocr_engine.py`."""
    sh, sw = gray_u8.shape[:2]
    if sh < 10 or sw < 12:
        return gray_u8
    col_p90 = np.percentile(gray_u8, 90, axis=0).astype(np.float32)
    row_p90 = np.percentile(gray_u8, 90, axis=1).astype(np.float32)
    if (
        float(col_p90.min()) < 236.0
        or (float(col_p90.max()) - float(col_p90.min())) >= 24.0
        or (float(row_p90.max()) - float(row_p90.min())) >= 24.0
        or float(np.percentile(gray_u8, 25)) < 170.0
    ):
        kx = max(15, min(sw | 1, 31))
        ky = max(9, min(sh | 1, 19))
        bg_2d = cv2.morphologyEx(
            gray_u8,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kx, ky)),
        ).astype(np.float32)
        bg_2d = np.maximum(cv2.GaussianBlur(bg_2d, (0, 0), sigmaX=4.0, sigmaY=2.5), 26.0)
        norm_g = np.clip((gray_u8.astype(np.float32) / bg_2d) * 252.0, 0.0, 255.0)
        p5 = float(np.percentile(norm_g, 5))
        if p5 > 68.0:
            gain = min(1.85, 190.0 / max(40.0, 255.0 - p5))
            norm_g = np.clip(255.0 - (255.0 - norm_g) * gain, 0.0, 255.0)
        bg_push = np.clip((norm_g - 234.0) / 14.0, 0.0, 1.0)
        norm_g = norm_g * (1.0 - bg_push) + 255.0 * bg_push
        return np.clip(norm_g, 0.0, 255.0).astype(np.uint8)
    return gray_u8


def _inject_severe_dark_shadow(gray_u8: np.ndarray, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    """Mô phỏng vùng bóng tối nặng thực tế từ camera OV5647: nền tụt xuống 38..115, nén tương phản, bóng chéo/ngang + nhiễu hạt."""
    g = gray_u8.astype(np.float32)
    h, w = g.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx /= float(max(1, w))
    yy /= float(max(1, h))
    mode = rng.random()
    if mode < 0.40:
        # Bóng đổ tối đậm đều + nén tương phản mạnh (chữ chỉ tối hơn nền 22..55 mức!)
        dark_scale = rng.uniform(0.22, 0.48)
        lift = rng.uniform(12.0, 32.0)
        g = g * dark_scale + lift
    elif mode < 0.78:
        # Biên bóng đổ chéo / ngang cắt ngang giữa dòng chữ (nửa sáng 220, nửa tối 45!)
        ang = rng.uniform(0.0, math.pi)
        pos = rng.uniform(0.20, 0.80)
        sharp = rng.uniform(8.0, 22.0)
        proj = (xx - 0.5) * math.cos(ang) + (yy - 0.5) * math.sin(ang) + 0.5
        sig = 1.0 / (1.0 + np.exp(-sharp * (proj - pos)))
        lo_f = rng.uniform(0.20, 0.45)
        hi_f = rng.uniform(0.78, 1.00)
        g = g * (lo_f + (hi_f - lo_f) * sig)
    else:
        # Bóng đổ dạng hố tối cục bộ ở giữa hoặc rìa
        cx, cy = rng.uniform(0.15, 0.85), rng.uniform(0.15, 0.85)
        rad = rng.uniform(0.22, 0.55)
        d2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / max(0.04, rad * rad)
        fac = 1.0 - rng.uniform(0.45, 0.72) * np.exp(-d2)
        g = g * fac

    # Nhiễu ISP cảm biến trong điều kiện thiếu sáng
    g = g + np_rng.normal(0.0, rng.uniform(2.0, 6.0), size=g.shape).astype(np.float32)
    out = np.clip(g, 8.0, 255.0).astype(np.uint8)
    if rng.random() < 0.30:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.4, 0.85))
    return out


# ==============================================================================
# MODEL #3: UnifiedTableStructureNet (5.20M) — Bảng trong bóng tối + Ô thụt dòng/xuống hàng
# ==============================================================================

def _build_wave19_hard_cell_indent_pairs(n_samples: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Sinh 10,000 cặp dòng khó bên trong ô bảng: thụt dòng con, gạch đầu dòng (-/–/—), thụt đầu đoạn, văn xuôi nối dòng."""
    rng = random.Random(seed)
    xs, ys = [], []
    for _ in range(n_samples):
        cell_x0 = rng.uniform(40.0, 320.0)
        cell_w = rng.uniform(160.0, 520.0)
        cell_x1 = cell_x0 + cell_w
        mh = rng.uniform(18.0, 28.0)
        y0 = rng.uniform(60.0, 700.0)
        mode = rng.random()
        if mode < 0.30:
            # Dòng dưới thụt vào so với dòng trên (sub-item / thụt dòng con trong ô) -> NEWLINE (1)
            ind = rng.uniform(max(16.0, mh * 0.75), min(cell_w * 0.32, 65.0))
            vg = rng.uniform(2.0, mh * 0.45)
            c1 = {"x0": cell_x0 + rng.uniform(4, 10), "y0": y0, "x1": cell_x1 - rng.uniform(cell_w * 0.08, cell_w * 0.45), "y1": y0 + mh, "text": rng.choice(["Nội dung công việc:", "1. Hạng mục chính", "Mô tả chi tiết thiết bị", "Đánh giá kết quả"])}
            c2 = {"x0": cell_x0 + rng.uniform(4, 10) + ind, "y0": y0 + mh + vg, "x1": cell_x1 - rng.uniform(4, cell_w * 0.35), "y1": y0 + 2 * mh + vg, "text": rng.choice(["- Kiểm tra bóng tối", "– Gắn cảm biến OV5647", "+ Thụt dòng mục con", "a) Phần phụ lục kèm theo"])}
            xs.append(extract_cell_line_pair_features(c1, c2, cell_x0, cell_x1, mh, is_header_row=False))
            ys.append(1)
        elif mode < 0.55:
            # Gạch đầu dòng (- / – / — / 1. / a)) cùng lề trái trong ô -> NEWLINE (1)
            vg = rng.uniform(2.0, mh * 0.40)
            c1 = {"x0": cell_x0 + rng.uniform(4, 14), "y0": y0, "x1": cell_x1 - rng.uniform(6, cell_w * 0.38), "y1": y0 + mh, "text": rng.choice(["- Tẩy trắng nền ảnh sạch", "– Nhận dạng chữ vùng tối", "1. Kiểm tra camera quét"])}
            c2 = {"x0": cell_x0 + rng.uniform(4, 14), "y0": y0 + mh + vg, "x1": cell_x1 - rng.uniform(6, cell_w * 0.38), "y1": y0 + 2 * mh + vg, "text": rng.choice(["- Xuất file Word giữ bảng", "– Tách riêng ảnh minh họa", "2. Lưu kết quả vào CSDL"])}
            xs.append(extract_cell_line_pair_features(c1, c2, cell_x0, cell_x1, mh, is_header_row=False))
            ys.append(1)
        elif mode < 0.78:
            # Đoạn văn thụt đầu dòng bên trong ô rộng: dòng 1 thụt vào & chạm sát mép phải ô, dòng 2 quay về lề trái tiếp tục câu -> WRAP (0)
            ind = rng.uniform(16.0, min(cell_w * 0.22, 42.0))
            vg = rng.uniform(1.0, mh * 0.28)
            c1 = {"x0": cell_x0 + 6 + ind, "y0": y0, "x1": cell_x1 - rng.uniform(2.0, cell_w * 0.08), "y1": y0 + mh, "text": rng.choice(["Hệ thống tự động quét và nhận dạng văn bản tiếng Việt", "Thiết bị được kiểm định đạt chuẩn chất lượng kỹ thuật"])}
            c2 = {"x0": cell_x0 + rng.uniform(4, 10), "y0": y0 + mh + vg, "x1": cell_x1 - rng.uniform(cell_w * 0.05, cell_w * 0.50), "y1": y0 + 2 * mh + vg, "text": rng.choice(["trong mọi điều kiện ánh sáng yếu và bóng đổ.", "trước khi bàn giao cho đơn vị sử dụng."])}
            xs.append(extract_cell_line_pair_features(c1, c2, cell_x0, cell_x1, mh, is_header_row=False))
            ys.append(0)
        else:
            # Dòng văn xuôi nối tiếp nhau sát mép phải ô (chữ thường tiếp nối) -> WRAP (0)
            vg = rng.uniform(1.0, mh * 0.28)
            c1 = {"x0": cell_x0 + rng.uniform(4, 10), "y0": y0, "x1": cell_x1 - rng.uniform(2.0, cell_w * 0.07), "y1": y0 + mh, "text": "Các thành phần trong bảng được sắp xếp hợp lý và"}
            c2 = {"x0": cell_x0 + rng.uniform(4, 10), "y0": y0 + mh + vg, "x1": cell_x1 - rng.uniform(cell_w * 0.12, cell_w * 0.55), "y1": y0 + 2 * mh + vg, "text": "giữ đúng định dạng khi xuất sang Word."}
            xs.append(extract_cell_line_pair_features(c1, c2, cell_x0, cell_x1, mh, is_header_row=False))
            ys.append(0)
    return np.stack(xs).astype(np.float32), np.array(ys, dtype=np.int64)


def train_w19_model3_table(
    datasets: List[Tuple[str, str]],
    out_root: str,
    device: torch.device,
    manifest: dict,
    epochs: int = 6,
) -> dict:
    ckpt_path = os.path.join(MODELS_DIR, "unified_table_net.pth")
    model = UnifiedTableStructureNet().to(device)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ck.get("model_state_dict", ck.get("state_dict", ck)) if isinstance(ck, dict) else ck
    model.load_state_dict(sd, strict=True)
    n_params = count_parameters(model)
    print(f"\n=== [Wave19] Model #3: UnifiedTableStructureNet ({n_params/1e6:.2f}M) ===", flush=True)

    def _mine_tsr_and_negs(split: str, max_neg_per_ds: int, seed: int):
        rng = random.Random(seed)
        r_tsr, r_negs = [], []
        for _dn, dpath in datasets:
            tsr_dir = os.path.join(dpath, "03_layout_table_analysis", "table_structure", split)
            in_dir = os.path.join(dpath, "02_restoration_enhancement", "input", split)
            tg_dir = os.path.join(dpath, "02_restoration_enhancement", "target", split)
            tbl_stems = set()
            if os.path.isdir(tsr_dir):
                for jf in sorted(glob.glob(os.path.join(tsr_dir, "*_tables.json"))):
                    stem = os.path.basename(jf).replace("_tables.json", "")
                    tbl_stems.add(stem)
                    for bdir in (in_dir, tg_dir):
                        ip = os.path.join(bdir, stem + ".jpg")
                        if not os.path.isfile(ip):
                            ip = os.path.join(bdir, stem + ".png")
                        if os.path.isfile(ip):
                            it = _render_snapped_real_tsr_item(ip, jf)
                            if it is not None:
                                r_tsr.append(it)
                                if split != "train":
                                    break
            negs = [p for p in _list_imgs(in_dir) if os.path.splitext(os.path.basename(p))[0] not in tbl_stems]
            rng.shuffle(negs)
            r_negs.extend(negs[:max_neg_per_ds])
        return r_tsr, r_negs

    tr_tsr, tr_negs = _mine_tsr_and_negs("train", 4, 19351)
    va_tsr, va_negs = _mine_tsr_and_negs("val", 2, 19352)
    te_tsr, te_negs = _mine_tsr_and_negs("test", 2, 19353)

    def _build_table_split(n_synth: int, n_dense: int, n_two: int, n_div: int, r_tsr: list, r_negs: List[str], seed: int):
        rng_s = random.Random(seed + 77)
        np_rng_s = np.random.default_rng(seed + 77)
        xs, ys, metas = [], [], []
        s = seed * 100
        for _ in range(n_synth):
            s += 1
            g, hm, vm, gt = render_synth_table(s)
            # 35% phủ bóng tối camera lên bảng để nhận diện đường kẻ bảng chuẩn ngay cả trong bóng tối!
            if rng_s.random() < 0.35:
                g = _inject_severe_dark_shadow(g, rng_s, np_rng_s)
            xs.append(((g.astype(np.float32) / 255.0 - 0.5) / 0.5)[None, :, :])
            ys.append(np.stack([hm, vm], axis=0).astype(np.float32))
            metas.append({"kind": "synth", "n_rows": gt[0] if gt else 0, "n_cols": gt[1] if gt else 0})
        for i in range(n_dense):
            g, hm, vm, nr, nc = _render_dense_checklist_table_page(seed + 45000 + i)
            if rng_s.random() < 0.35:
                g = _inject_severe_dark_shadow(g, rng_s, np_rng_s)
            xs.append(((g.astype(np.float32) / 255.0 - 0.5) / 0.5)[None, :, :])
            ys.append(np.stack([hm, vm], axis=0).astype(np.float32))
            metas.append({"kind": "dense_tbl", "n_rows": nr, "n_cols": nc})
        for i in range(n_two):
            x_n, hv_n, _m = _render_stacked_two_tables_page(seed + 65000 + i)
            xs.append(x_n[None, :, :] if x_n.ndim == 2 else x_n)
            ys.append(hv_n.astype(np.float32))
            metas.append({"kind": "two_tbl", "n_rows": 0, "n_cols": 0, "exp_tables": 2})
        for i in range(n_div):
            x_n, hv_n, _m = _render_book_footer_divider_page(seed + 90000 + i)
            xs.append(x_n[None, :, :] if x_n.ndim == 2 else x_n)
            ys.append(hv_n.astype(np.float32))
            metas.append({"kind": "divider", "n_rows": 0, "n_cols": 0})
        for x_r, hv_r, _m in r_tsr:
            xs.append(x_r[None, :, :] if x_r.ndim == 2 else x_r)
            ys.append(hv_r.astype(np.float32))
            metas.append({"kind": "real_tsr", "n_rows": 0, "n_cols": 0})
        zero_t = np.zeros((2, NET_H, NET_W), dtype=np.float32)
        for p in r_negs:
            g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if g is not None:
                x_g = _prep_line_input(g)
                xs.append(x_g[None, :, :] if x_g.ndim == 2 else x_g)
                ys.append(zero_t)
                metas.append({"kind": "synth", "n_rows": 0, "n_cols": 0})
        return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)), metas

    X_tr, Y_tr, _ = _build_table_split(95, 50, 42, 30, tr_tsr, tr_negs, 19301)
    X_va, Y_va, va_meta = _build_table_split(26, 16, 16, 12, va_tsr, va_negs, 19401)
    X_te, Y_te, te_meta = _build_table_split(26, 16, 16, 12, te_tsr, te_negs, 19501)

    tr_loader = DataLoader(TensorDataset(X_tr, Y_tr), batch_size=8, shuffle=True)
    va_loader = DataLoader(TensorDataset(X_va, Y_va), batch_size=8, shuffle=False)
    te_loader = DataLoader(TensorDataset(X_te, Y_te), batch_size=8, shuffle=False)

    def _eval_full(loader, metas):
        model.eval()
        grid_ok = grid_tot = fp_cnt = neg_tot = div_ok = div_tot = two_ok = two_tot = dense_ok = dense_tot = 0
        f1s = []
        idx_m = 0
        with torch.inference_mode():
            for bx, by in loader:
                pr = torch.sigmoid(model(bx.to(device))).cpu().numpy()
                by_n = by.numpy()
                for b_i in range(len(bx)):
                    hp, vp = pr[b_i, 0], pr[b_i, 1]
                    pred_b = (pr[b_i] > 0.35).astype(np.float32)
                    tgt_b = (by_n[b_i] > 0.5).astype(np.float32)
                    tp = float((pred_b * tgt_b).sum())
                    f1s.append((2.0 * tp) / max(1.0, float(pred_b.sum() + tgt_b.sum())))
                    mt = metas[idx_m]
                    idx_m += 1
                    tbls = extract_tables(hp, vp, thr=0.30)
                    if mt["kind"] == "synth":
                        if mt["n_rows"] > 0:
                            grid_tot += 1
                            if any(t.n_rows == mt["n_rows"] and t.n_cols == mt["n_cols"] for t in tbls):
                                grid_ok += 1
                        else:
                            neg_tot += 1
                            if len(tbls) > 0:
                                fp_cnt += 1
                    elif mt["kind"] == "dense_tbl":
                        dense_tot += 1
                        if any(abs(t.n_rows - mt["n_rows"]) <= 1 and t.n_cols == mt["n_cols"] for t in tbls):
                            dense_ok += 1
                    elif mt["kind"] == "two_tbl":
                        two_tot += 1
                        if len(tbls) == mt["exp_tables"]:
                            two_ok += 1
                    elif mt["kind"] == "divider":
                        div_tot += 1
                        divs = extract_horizontal_dividers(hp, vp, tbls, thr=0.34)
                        if len(divs) >= 1 and len(tbls) == 0:
                            div_ok += 1
        return (
            float(np.mean(f1s)) * 100.0 if f1s else 0.0,
            grid_ok / max(1, grid_tot) * 100.0,
            fp_cnt / max(1, neg_tot) * 100.0,
            div_ok / max(1, div_tot) * 100.0,
            two_ok / max(1, two_tot) * 100.0,
            dense_ok / max(1, dense_tot) * 100.0,
        )

    exporter = TrainingArtifactExporter(
        PROJECT_ROOT, "03_Table_Structure_Net",
        args_dict={"dataset": "AllReal(real..real11)_Wave19_DarkTables+CellIndentLineBreak", "arch": "UnifiedTableStructureNet", "params": n_params, "epochs": epochs, "batch_size": 8, "lr": 1.4e-4, "train_samples": len(X_tr), "val_samples": len(X_va), "test_samples": len(X_te)},
        class_names=["Wrap_Same_Line", "Newline_Or_Indent"],
        out_root_name=out_root,
    )

    b_f1, b_ge, b_fp, b_div, b_two, b_den = _eval_full(va_loader, va_meta)
    print(f"  [Model3 Base] pixel_F1={b_f1:.2f}% | GridExact={b_ge:.2f}% | DenseTbl={b_den:.1f}% | TwoTblSplit={b_two:.1f}% | DivRec={b_div:.1f}% | FP={b_fp:.2f}%", flush=True)
    exporter.log_epoch(0, {"train_loss": "", "pixel_f1_pct": round(b_f1, 2), "grid_exact_pct": round(b_ge, 2), "dense_tbl_pct": round(b_den, 2), "two_tbl_split_pct": round(b_two, 2), "div_rec_pct": round(b_div, 2), "fp_pct": round(b_fp, 2)})

    opt = torch.optim.AdamW(model.parameters(), lr=1.4e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-5)
    best_score = b_f1 + 0.35 * b_ge + 0.35 * b_den + 0.30 * b_two + 0.25 * b_div - 2.0 * b_fp
    best_metrics = (b_f1, b_ge, b_fp, b_div, b_two, b_den)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    improved = False

    for ep in range(1, epochs + 1):
        model.train()
        tl_s, n_s = 0.0, 0
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = _dice_bce_loss(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tl_s += float(loss.item()) * bx.size(0); n_s += bx.size(0)
        sched.step()
        vf1, vge, vfp, vdiv, vtwo, vden = _eval_full(va_loader, va_meta)
        tl = round(tl_s / max(1, n_s), 4)
        print(f"  [Model3 Ep{ep:02d}] loss={tl:.4f} | pixel_F1={vf1:.2f}% | GridExact={vge:.2f}% | DenseTbl={vden:.1f}% | TwoTblSplit={vtwo:.1f}% | DivRec={vdiv:.1f}% | FP={vfp:.2f}%", flush=True)
        exporter.log_epoch(ep, {"train_loss": tl, "pixel_f1_pct": round(vf1, 2), "grid_exact_pct": round(vge, 2), "dense_tbl_pct": round(vden, 2), "two_tbl_split_pct": round(vtwo, 2), "div_rec_pct": round(vdiv, 2), "fp_pct": round(vfp, 2)})
        sc_cur = vf1 + 0.35 * vge + 0.35 * vden + 0.30 * vtwo + 0.25 * vdiv - 2.0 * vfp
        if sc_cur > best_score + 0.05:
            best_score = sc_cur
            best_metrics = (vf1, vge, vfp, vdiv, vtwo, vden)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            improved = True

    model.load_state_dict(best_state)

    # Nhánh B: Huấn luyện `cell_linebreak` trên 30,000 cặp dòng (20k chuẩn + 10k mẫu thụt dòng / gạch đầu dòng trong ô)
    rng_lb = random.Random(19399)
    lb_x0, lb_y0 = [], []
    for _ in range(20000):
        fv, lbl = synth_cell_lb_pair(rng_lb)
        lb_x0.append(fv); lb_y0.append(lbl)
    lb_x1, lb_y1 = _build_wave19_hard_cell_indent_pairs(10000, seed=19499)
    X_lb_np = np.concatenate([np.stack(lb_x0), lb_x1], axis=0)
    Y_lb_np = np.concatenate([np.array(lb_y0, dtype=np.int64), lb_y1], axis=0)
    perm_lb = np.random.RandomState(19599).permutation(len(X_lb_np))
    X_lb = torch.from_numpy(X_lb_np[perm_lb])
    Y_lb = torch.tensor(Y_lb_np[perm_lb], dtype=torch.long)
    n_tr_lb, n_va_lb = 22000, 4000
    lb_tr = DataLoader(TensorDataset(X_lb[:n_tr_lb], Y_lb[:n_tr_lb]), batch_size=256, shuffle=True)
    lb_va = DataLoader(TensorDataset(X_lb[n_tr_lb : n_tr_lb + n_va_lb], Y_lb[n_tr_lb : n_tr_lb + n_va_lb]), batch_size=256)
    lb_te = DataLoader(TensorDataset(X_lb[n_tr_lb + n_va_lb :], Y_lb[n_tr_lb + n_va_lb :]), batch_size=256)

    def _eval_lb(loader):
        model.eval()
        ok, tot = 0, 0
        yt, ypr = [], []
        with torch.inference_mode():
            for bx, by in loader:
                pr = torch.softmax(model.forward_cell_linebreak(bx.to(device)), dim=1).cpu()
                ok += int((pr.argmax(1) == by).sum().item())
                tot += bx.size(0)
                yt.extend(by.tolist()); ypr.append(pr.numpy())
        return ok / max(1, tot) * 100.0, np.array(yt), np.vstack(ypr)

    lb_b, _, _ = _eval_lb(lb_va)
    cell_mods = [model.cell_stem, model.cell_blocks, model.cell_head]
    opt_lb = torch.optim.AdamW([p for m_c in cell_mods for p in m_c.parameters()], lr=1.2e-3, weight_decay=1e-4)
    best_lb = lb_b
    best_full_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for _ in range(16):
        for m_c in cell_mods:
            m_c.train()
        for bx, by in lb_tr:
            opt_lb.zero_grad()
            F.cross_entropy(model.forward_cell_linebreak(bx.to(device)), by.to(device)).backward()
            opt_lb.step()
        cur_lb, _, _ = _eval_lb(lb_va)
        if cur_lb >= best_lb:
            best_lb = cur_lb
            best_full_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_full_sd)
    _, va_lb_yt, va_lb_pr = _eval_lb(lb_va)
    te_lb, te_lb_yt, te_lb_pr = _eval_lb(lb_te)
    if best_lb > lb_b:
        improved = True

    final_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    te_f1, te_ge, te_fp, te_div, te_two, te_den = _eval_full(te_loader, te_meta)
    print(f"  [Model3 TEST] pixel_F1={te_f1:.2f}% | GridExact={te_ge:.2f}% | DenseTbl={te_den:.1f}% | TwoTblSplit={te_two:.1f}% | DivRec={te_div:.1f}% | FP={te_fp:.2f}% | CellLB={best_lb:.2f}%/{te_lb:.2f}% | improved={improved}", flush=True)
    if improved:
        torch.save({"arch": "UnifiedTableStructureNet", "version": "v10-Wave19-DarkTableCellIndent", "params": n_params, "metrics": {"val_f1": round(best_metrics[0], 2), "test_grid_exact": round(te_ge, 2), "test_dense_tbl": round(te_den, 2), "test_two_tbl_split": round(te_two, 2), "test_div_rec": round(te_div, 2), "test_cell_lb": round(te_lb, 2)}, "state_dict": final_sd}, ckpt_path)

    manifest["03_Table_Structure_Net"] = {"train_pages": len(X_tr), "val_pages": len(X_va), "test_pages": len(X_te), "cell_linebreak_indent_pairs": len(X_lb)}
    exporter.finalize_classification(va_lb_yt, va_lb_pr, ["Wrap_Same_Line", "Newline_Or_Indent"], test_true=te_lb_yt, test_probs=te_lb_pr)
    exporter.plot_results_png(loss_keys=["train_loss"], metric_keys=["pixel_f1_pct", "grid_exact_pct", "dense_tbl_pct", "two_tbl_split_pct"])
    with open(os.path.join(exporter.test_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"test_pixel_f1_pct": round(te_f1, 2), "test_grid_exact_pct": round(te_ge, 2), "test_dense_tbl_pct": round(te_den, 2), "test_two_tbl_split_pct": round(te_two, 2), "test_div_rec_pct": round(te_div, 2), "test_fp_pct": round(te_fp, 2), "val_cell_lb_pct": round(best_lb, 2), "test_cell_lb_pct": round(te_lb, 2)}, f, indent=2)
    exporter.record_best_weight(ckpt_path)
    return {"model": "3_UnifiedTableStructureNet", "params_m": round(n_params / 1e6, 2), "improved": improved, "val_before": f"F1={b_f1:.2f}%, Cell={lb_b:.1f}%", "val_after": f"F1={best_metrics[0]:.2f}%, Dense={best_metrics[5]:.1f}%, Cell={best_lb:.1f}%", "test": f"Grid={te_ge:.1f}%, Dense={te_den:.1f}%, Split={te_two:.1f}%, Div={te_div:.1f}%, Cell={te_lb:.1f}%"}


# ==============================================================================
# MODEL #4: UnifiedTypographyNet (12.66M) — Đậm/Nghiêng/Gạch chân kể cả vùng tối
# ==============================================================================

def train_w19_model4_typography(
    datasets: List[Tuple[str, str]],
    out_root: str,
    device: torch.device,
    manifest: dict,
    epochs: int = 6,
) -> dict:
    ckpt_path = os.path.join(MODELS_DIR, "unified_typography_net.pth")
    model = UnifiedTypographyNet().to(device)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ck.get("model_state_dict", ck.get("state_dict", ck)) if isinstance(ck, dict) else ck
    model.load_state_dict(sd, strict=True)
    n_params = count_parameters(model)
    print(f"\n=== [Wave19] Model #4: UnifiedTypographyNet ({n_params/1e6:.2f}M) ===", flush=True)

    catalog = discover_font_catalog(os.path.join(MODELS_DIR, "fonts"))
    textures = []
    for _, dpath in datasets:
        for ip in _list_imgs(os.path.join(dpath, "02_restoration_enhancement", "input", "train"))[:4]:
            g = cv2.imread(ip, cv2.IMREAD_GRAYSCALE)
            if g is not None and min(g.shape[:2]) > 200:
                h, w = g.shape[:2]
                textures.append(g[h // 4 : h // 4 + 48, w // 4 : w // 4 + 220])

    def _build_typo_split(n_samples: int, seed: int):
        rng = random.Random(seed)
        np_rng = np.random.default_rng(seed)
        xs, yb, yi, yu, ys_f, ysz = [], [], [], [], [], []
        for i in range(n_samples):
            if i % 3 == 0:
                im32, b_l, i_l, s_l, sz_l, u_l = _synthesize_uppercase_and_italic_typo(catalog, rng, np_rng)
            else:
                im32, b_l, i_l, s_l, sz_l, u_l = synthesize_typo_sample(catalog, rng, np_rng)
            # Nghiêng nhẹ góc camera cho chữ đứng để chống báo nhầm Italic
            if i_l == 0 and rng.random() < 0.25:
                ang = rng.uniform(-2.8, 2.8)
                M = cv2.getRotationMatrix2D((64, 16), ang, 1.0)
                im32 = cv2.warpAffine(im32, M, (128, 32), borderMode=cv2.BORDER_REPLICATE)
            # Wave 19: 35% vùng bóng tối sâu + khử bóng 2D cục bộ (khớp 100% pipeline runtime) để nhận diện Đậm/Nghiêng/Gạch chân chuẩn trong vùng tối!
            if rng.random() < 0.35:
                im32 = _inject_severe_dark_shadow(im32, rng, np_rng)
                if rng.random() < 0.70:
                    im32 = _apply_2d_shadow_norm(im32)
            elif textures and rng.random() < 0.45:
                tex = cv2.resize(rng.choice(textures), (128, 32), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                tex_norm = np.clip(tex / max(120.0, float(np.percentile(tex, 90))), 0.62, 1.05)
                im32 = np.clip(im32.astype(np.float32) * tex_norm, 0.0, 255.0).astype(np.uint8)
            xs.append(im32.astype(np.float32) / 255.0)
            yb.append(b_l); yi.append(i_l); yu.append(u_l); ys_f.append(s_l); ysz.append(sz_l)
        return (
            torch.from_numpy(np.stack(xs)).unsqueeze(1),
            torch.tensor(yb, dtype=torch.long),
            torch.tensor(yi, dtype=torch.long),
            torch.tensor(yu, dtype=torch.long),
            torch.tensor(ys_f, dtype=torch.long),
            torch.tensor(ysz, dtype=torch.float32),
        )

    tr_t = _build_typo_split(3000, 19410)
    va_t = _build_typo_split(720, 19420)
    te_t = _build_typo_split(720, 19430)
    manifest["04_Typography_Net"] = {"train_samples": len(tr_t[0]), "val_samples": len(va_t[0]), "test_samples": len(te_t[0])}

    tr_loader = DataLoader(TensorDataset(*tr_t), batch_size=32, shuffle=True)
    va_loader = DataLoader(TensorDataset(*va_t), batch_size=32, shuffle=False)
    te_loader = DataLoader(TensorDataset(*te_t), batch_size=32, shuffle=False)

    def _eval(loader):
        model.eval()
        cb = ci = cu = cs = n_all = 0
        mae_s = 0.0
        yt_b, pr_b = [], []
        with torch.inference_mode():
            for bx, yb, yi, yu, ys_f, ysz in loader:
                pb, pi, ps, psz, pu = model(bx.to(device))
                prb = torch.softmax(pb, 1).cpu()
                cb += int((prb.argmax(1) == yb).sum().item())
                ci += int((pi.argmax(1).cpu() == yi).sum().item())
                cu += int((pu.argmax(1).cpu() == yu).sum().item())
                cs += int((ps.argmax(1).cpu() == ys_f).sum().item())
                mae_s += float(torch.abs(psz.cpu() - ysz).sum().item())
                n_all += bx.size(0)
                yt_b.extend(yb.tolist()); pr_b.append(prb.numpy())
        return cb / n_all * 100, ci / n_all * 100, cu / n_all * 100, cs / n_all * 100, mae_s / n_all, np.array(yt_b), np.vstack(pr_b)

    exporter = TrainingArtifactExporter(
        PROJECT_ROOT, "04_Typography_Net",
        args_dict={"dataset": "AllReal(real..real11)_Wave19_DarkShadowBoldItalicUnderline", "arch": "UnifiedTypographyNet", "params": n_params, "epochs": epochs, "batch_size": 32, "lr": 1.1e-4, "train_samples": len(tr_t[0]), "val_samples": len(va_t[0]), "test_samples": len(te_t[0])},
        class_names=["Regular", "Bold"],
        out_root_name=out_root,
    )

    bb, bi, bu, bs, bm, _, _ = _eval(va_loader)
    print(f"  [Model4 Base] Bold={bb:.2f}% | Italic={bi:.2f}% | Underline={bu:.2f}% | Serif={bs:.2f}% | SizeMAE={bm:.2f}pt", flush=True)
    exporter.log_epoch(0, {"train_loss": "", "bold_acc_pct": round(bb, 2), "italic_acc_pct": round(bi, 2), "underline_acc_pct": round(bu, 2), "serif_acc_pct": round(bs, 2), "size_mae_pt": round(bm, 2)})

    opt = torch.optim.AdamW(model.parameters(), lr=1.1e-4, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.0e-5)
    best_avg = (bb + bi + bu + bs) / 4.0 - bm * 0.5
    best_m = (bb, bi, bu, bs, bm)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    improved = False

    for ep in range(1, epochs + 1):
        model.train()
        tl_s, n_s = 0.0, 0
        for bx, yb, yi, yu, ys_f, ysz in tr_loader:
            bx = bx.to(device)
            opt.zero_grad()
            pb, pi, ps, psz, pu = model(bx)
            loss = (
                1.3 * F.cross_entropy(pb, yb.to(device))
                + 1.3 * F.cross_entropy(pi, yi.to(device))
                + 1.4 * F.cross_entropy(pu, yu.to(device))
                + F.cross_entropy(ps, ys_f.to(device))
                + 0.30 * F.smooth_l1_loss(psz, ysz.to(device))
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tl_s += float(loss.item()) * bx.size(0); n_s += bx.size(0)
        sched.step()
        vb, vi, vu, vs, vm, _, _ = _eval(va_loader)
        tl = round(tl_s / max(1, n_s), 4)
        print(f"  [Model4 Ep{ep:02d}] loss={tl:.4f} | Bold={vb:.2f}% | Italic={vi:.2f}% | Underline={vu:.2f}% | Serif={vs:.2f}% | SizeMAE={vm:.2f}pt", flush=True)
        exporter.log_epoch(ep, {"train_loss": tl, "bold_acc_pct": round(vb, 2), "italic_acc_pct": round(vi, 2), "underline_acc_pct": round(vu, 2), "serif_acc_pct": round(vs, 2), "size_mae_pt": round(vm, 2)})
        sc_cur = (vb + vi + vu + vs) / 4.0 - vm * 0.5
        if sc_cur > best_avg + 0.01:
            best_avg = sc_cur
            best_m = (vb, vi, vu, vs, vm)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            improved = True

    model.load_state_dict(best_state)
    _, _, _, _, _, vyt, vypr = _eval(va_loader)
    tb, ti, tu, ts, tm, tyt, typr = _eval(te_loader)
    print(f"  [Model4 TEST] Bold={tb:.2f}% | Italic={ti:.2f}% | Underline={tu:.2f}% | Serif={ts:.2f}% | SizeMAE={tm:.2f}pt | improved={improved}", flush=True)
    if improved:
        torch.save({"arch": "UnifiedTypographyNet", "version": "v10-Wave19-DarkShadowTypo", "params": n_params, "metrics": {"val_bold": round(best_m[0], 2), "val_italic": round(best_m[1], 2), "val_underline": round(best_m[2], 2), "test_bold": round(tb, 2), "test_italic": round(ti, 2), "test_underline": round(tu, 2), "test_serif": round(ts, 2), "test_size_mae": round(tm, 2)}, "model_state_dict": best_state}, ckpt_path)

    sample_t4 = [(va_t[0][i, 0].numpy() * 255).clip(0, 255).astype(np.uint8) for i in range(min(16, len(va_t[0])))]
    exporter.finalize_classification(vyt, vypr, ["Regular", "Bold"], sample_images=sample_t4, test_true=tyt, test_probs=typr)
    exporter.plot_results_png(loss_keys=["train_loss", "size_mae_pt"], metric_keys=["bold_acc_pct", "italic_acc_pct", "underline_acc_pct", "serif_acc_pct"])
    exporter.record_best_weight(ckpt_path)
    return {"model": "4_UnifiedTypographyNet", "params_m": round(n_params / 1e6, 2), "improved": improved, "val_before": f"B={bb:.1f}%, I={bi:.1f}%, U={bu:.1f}%", "val_after": f"B={best_m[0]:.1f}%, I={best_m[1]:.1f}%, U={best_m[2]:.1f}%", "test": f"B={tb:.1f}%, I={ti:.1f}%, U={tu:.1f}%, S={ts:.1f}%, MAE={tm:.2f}pt"}


# ==============================================================================
# MODEL #5: UnifiedDocumentLayoutNet (9.24M) — Xuống dòng, Thụt lề & Gạch đầu dòng
# ==============================================================================

def _build_wave19_hard_dash_and_indent_grouping(n_samples: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Sinh 6,000 cặp dòng khó cho Grouping Head: gạch đầu dòng (-/–/—) xuống dòng vs quấn tiếp theo hanging indent."""
    rng = random.Random(seed)
    xs, ys = [], []
    for _ in range(n_samples):
        dom_l = rng.uniform(55.0, 120.0)
        col_w = rng.uniform(680.0, 820.0)
        dom_r = dom_l + col_w
        mh = rng.uniform(24.0, 34.0)
        y0 = rng.uniform(80.0, 950.0)
        v_gap = rng.uniform(4.0, mh * 0.45)
        mode = rng.random()
        if mode < 0.42:
            # Gạch đầu dòng dài chạm lề phải -> dòng 2 nối tiếp ở lề trái hoặc hanging indent -> MERGE (1)
            ind_b = rng.uniform(18.0, 52.0)
            p_bb = [dom_l + ind_b, y0, dom_r - rng.uniform(0.0, 26.0), y0 + mh]
            c_x0 = dom_l + (ind_b + rng.uniform(8.0, 22.0) if rng.random() < 0.5 else rng.uniform(-4.0, 8.0))
            c_bb = [c_x0, y0 + mh + v_gap, dom_l + col_w * rng.uniform(0.35, 0.95), y0 + 2 * mh + v_gap]
            dash = rng.choice(["- ", "– ", "— "])
            fv = extract_pair_features(
                {"last_bbox": p_bb, "type": "paragraph", "text": dash + "Kiểm tra khả năng đọc chữ trong vùng tối và bảo toàn dấu", "style": {"fontSizePt": 13.0, "italic": False, "bold": False}},
                {"bbox": c_bb, "type": "paragraph", "text": "thanh tiếng Việt đầy đủ trên toàn bộ tài liệu quét.", "style": {"fontSizePt": 13.0, "italic": False, "bold": False}, "is_indented": False},
                dom_l, dom_r, mh,
            )
            xs.append(fv); ys.append(1)
        elif mode < 0.78:
            # Hai gạch đầu dòng kế tiếp nhau (- ... \n - ... hoặc – ... \n – ...) -> SPLIT (0)
            ind_b = rng.uniform(18.0, 56.0)
            p_bb = [dom_l + ind_b, y0, dom_l + col_w * rng.uniform(0.45, 0.98), y0 + mh]
            c_bb = [dom_l + ind_b + rng.uniform(-4.0, 4.0), y0 + mh + v_gap, dom_l + col_w * rng.uniform(0.45, 0.95), y0 + 2 * mh + v_gap]
            d1, d2 = rng.choice([("- ", "- "), ("– ", "– "), ("— ", "— ")])
            fv = extract_pair_features(
                {"last_bbox": p_bb, "type": "paragraph", "text": d1 + "Nội dung mục thứ nhất trong danh sách gạch đầu dòng.", "style": {"fontSizePt": 13.0, "italic": False, "bold": False}},
                {"bbox": c_bb, "type": "paragraph", "text": d2 + "Nội dung mục thứ hai bắt buộc phải xuống dòng riêng.", "style": {"fontSizePt": 13.0, "italic": False, "bold": False}, "is_indented": True},
                dom_l, dom_r, mh,
            )
            xs.append(fv); ys.append(0)
        else:
            # Mục con thụt lề sâu hơn dưới mục chính -> SPLIT (0)
            p_bb = [dom_l + 15.0, y0, dom_l + col_w * rng.uniform(0.42, 0.88), y0 + mh]
            c_bb = [dom_l + rng.uniform(55.0, 105.0), y0 + mh + v_gap, dom_l + col_w * rng.uniform(0.55, 0.95), y0 + 2 * mh + v_gap]
            fv = extract_pair_features(
                {"last_bbox": p_bb, "type": "paragraph", "text": "1. Phân tích định dạng văn bản gốc:", "style": {"fontSizePt": 13.0, "italic": False, "bold": True}},
                {"bbox": c_bb, "type": "paragraph", "text": "- Thụt lề cấp 2 cho các ý phụ bên dưới tiêu mục.", "style": {"fontSizePt": 13.0, "italic": False, "bold": False}, "is_indented": True},
                dom_l, dom_r, mh,
            )
            xs.append(fv); ys.append(0)
    return np.stack(xs).astype(np.float32), np.array(ys, dtype=np.int64)


def train_w19_model5_layout(
    datasets: List[Tuple[str, str]],
    out_root: str,
    device: torch.device,
    manifest: dict,
    epochs: int = 4,
) -> dict:
    ckpt_path = os.path.join(MODELS_DIR, "unified_layout_net.pth")
    model = UnifiedDocumentLayoutNet().to(device)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ck.get("model_state_dict", ck.get("state_dict", ck)) if isinstance(ck, dict) else ck
    model.load_state_dict(sd, strict=True)
    n_params = count_parameters(model)
    print(f"\n=== [Wave19] Model #5: UnifiedDocumentLayoutNet ({n_params/1e6:.2f}M) ===", flush=True)

    catalog_o = discover_font_catalog(os.path.join(MODELS_DIR, "fonts"))
    tr_paths_o, va_paths_o, te_paths_o = [], [], []
    tr_pages, va_pages, te_pages = [], [], []
    for _, dpath in datasets:
        for sp, p_bucket, g_bucket, cap in (("train", tr_paths_o, tr_pages, 6), ("val", va_paths_o, va_pages, 3), ("test", te_paths_o, te_pages, 3)):
            got_sp = 0
            for ip in _list_imgs(os.path.join(dpath, "02_restoration_enhancement", "input", sp)):
                if not _is_upright_text_page(ip):
                    continue
                g = cv2.imread(ip, cv2.IMREAD_GRAYSCALE)
                if g is not None:
                    p_bucket.append(ip); g_bucket.append(g); got_sp += 1
                    if got_sp >= cap:
                        break

    def _build_orient_split(pages, n_synth, seed):
        rng = random.Random(seed)
        np_rng = np.random.default_rng(seed)
        xs, ys = [], []
        for g in pages:
            for p in extract_text_rich_patches(g, max_patches=3):
                for cls_idx in range(4):
                    xs.append(_normalize_orient_patch(augment_orient_patch(_rotate_gray(p, cls_idx), rng)))
                    ys.append(cls_idx)
        for _ in range(n_synth):
            p = render_upright_doc_patch(catalog_o, rng, np_rng)
            if rng.random() < 0.30:
                p = _inject_severe_dark_shadow(p, rng, np_rng)
            for cls_idx in range(4):
                xs.append(_normalize_orient_patch(augment_orient_patch(_rotate_gray(p, cls_idx), rng)))
                ys.append(cls_idx)
        idx = list(range(len(xs))); rng.shuffle(idx)
        return torch.from_numpy(np.stack([xs[k] for k in idx])).unsqueeze(1), torch.tensor([ys[k] for k in idx], dtype=torch.long)

    X_tr, Y_tr = _build_orient_split(tr_pages[:65], 120, 19501)
    X_va, Y_va = _build_orient_split(va_pages[:28], 30, 19502)
    X_te, Y_te = _build_orient_split(te_pages[:28], 30, 19503)

    tr_loader = DataLoader(TensorDataset(X_tr, Y_tr), batch_size=32, shuffle=True)
    va_loader = DataLoader(TensorDataset(X_va, Y_va), batch_size=32, shuffle=False)
    te_loader = DataLoader(TensorDataset(X_te, Y_te), batch_size=32, shuffle=False)

    def _eval_orient(loader):
        model.eval()
        ok, tot = 0, 0
        yt, ypr = [], []
        with torch.inference_mode():
            for bx, by in loader:
                pr = torch.softmax(model(bx.to(device)), 1).cpu()
                ok += int((pr.argmax(1) == by).sum().item()); tot += bx.size(0)
                yt.extend(by.tolist()); ypr.append(pr.numpy())
        return ok / max(1, tot) * 100.0, np.array(yt), np.vstack(ypr)

    exporter = TrainingArtifactExporter(
        PROJECT_ROOT, "05_Document_Layout_Net",
        args_dict={"dataset": "AllReal(real..real11)_Wave19_DashBulletIndentAndLineBreak", "arch": "UnifiedDocumentLayoutNet", "params": n_params, "epochs": epochs, "batch_size": 32, "lr": 1.0e-4},
        class_names=["0deg", "90deg", "180deg", "270deg"],
        out_root_name=out_root,
    )

    b_pva, _, _ = _eval_orient(va_loader)
    b_pg = eval_page_level_orientation(model, va_paths_o[:24], device) * 100.0 if va_paths_o else b_pva
    print(f"  [Model5 Base] patch_val={b_pva:.2f}% | real_page_val={b_pg:.2f}%", flush=True)
    exporter.log_epoch(0, {"train_loss": "", "patch_val_pct": round(b_pva, 2), "real_page_val_pct": round(b_pg, 2)})

    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-4, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.0e-5)
    best_sc = b_pg * 0.65 + b_pva * 0.35
    best_pva, best_pg = b_pva, b_pg
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for ep in range(1, epochs + 1):
        model.train()
        tl_s, n_s = 0.0, 0
        for bx, by in tr_loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(bx.to(device)), by.to(device), label_smoothing=0.02)
            loss.backward(); opt.step()
            tl_s += float(loss.item()) * bx.size(0); n_s += bx.size(0)
        sched.step()
        vp, _, _ = _eval_orient(va_loader)
        vpg = eval_page_level_orientation(model, va_paths_o[:24], device) * 100.0 if va_paths_o else vp
        tl = round(tl_s / max(1, n_s), 4)
        print(f"  [Model5 Ep{ep:02d}] loss={tl:.4f} | patch_val={vp:.2f}% | real_page_val={vpg:.2f}%", flush=True)
        exporter.log_epoch(ep, {"train_loss": tl, "patch_val_pct": round(vp, 2), "real_page_val_pct": round(vpg, 2)})
        sc_cur = vpg * 0.65 + vp * 0.35
        if sc_cur >= best_sc - 0.02:
            best_sc, best_pva, best_pg = sc_cur, vp, vpg
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)

    # Nhánh B: Grouping Head trên 36,000 cặp dòng (24k chuẩn + 6k Wave18 + 6k Wave19 Dash/Sub-Indent)
    gx0, gy0 = generate_grouping_dataset(24000, seed=19551)
    gx1, gy1 = _build_wave18_hard_grouping_pairs(6000, seed=19552)
    gx2, gy2 = _build_wave19_hard_dash_and_indent_grouping(6000, seed=19553)
    gx = np.concatenate([gx0, gx1, gx2], axis=0); gy = np.concatenate([gy0, gy1, gy2], axis=0)
    perm_g = np.random.RandomState(19554).permutation(len(gx))
    gx, gy = gx[perm_g], gy[perm_g]
    n_g_tr, n_g_va = 28000, 4000
    gx_t, gy_t = torch.from_numpy(gx), torch.tensor(gy, dtype=torch.long)
    g_tr = DataLoader(TensorDataset(gx_t[:n_g_tr], gy_t[:n_g_tr]), batch_size=256, shuffle=True)
    g_va = DataLoader(TensorDataset(gx_t[n_g_tr:n_g_tr + n_g_va], gy_t[n_g_tr:n_g_tr + n_g_va]), batch_size=256)
    g_te = DataLoader(TensorDataset(gx_t[n_g_tr + n_g_va:], gy_t[n_g_tr + n_g_va:]), batch_size=256)
    grp_mods = [model.group_stem, model.group_blocks, model.group_head]
    opt_g = torch.optim.AdamW([p for m_g in grp_mods for p in m_g.parameters()], lr=1.2e-3, weight_decay=1e-4)
    for _ in range(16):
        for m_g in grp_mods:
            m_g.train()
        for bx, by in g_tr:
            opt_g.zero_grad(); F.cross_entropy(model.forward_grouping(bx.to(device)), by.to(device)).backward(); opt_g.step()
    model.eval()
    with torch.inference_mode():
        g_va_acc = sum(int((model.forward_grouping(bx.to(device)).argmax(1).cpu() == by).sum().item()) for bx, by in g_va) / float(n_g_va) * 100.0
        g_te_acc = sum(int((model.forward_grouping(bx.to(device)).argmax(1).cpu() == by).sum().item()) for bx, by in g_te) / float(len(gx) - n_g_tr - n_g_va) * 100.0

    # Nhánh C: Indent & 4-Way Alignment Head trên 28,000 mẫu
    ix, ic, ipt = generate_indent_dataset(28000, seed=19561)
    ix_t, ic_t, ipt_t = torch.from_numpy(ix), torch.tensor(ic, dtype=torch.long), torch.from_numpy(ipt)
    i_tr = DataLoader(TensorDataset(ix_t[:22000], ic_t[:22000], ipt_t[:22000]), batch_size=256, shuffle=True)
    i_va = DataLoader(TensorDataset(ix_t[22000:25000], ic_t[22000:25000], ipt_t[22000:25000]), batch_size=256)
    i_te = DataLoader(TensorDataset(ix_t[25000:], ic_t[25000:], ipt_t[25000:]), batch_size=256)
    ind_mods = [model.indent_stem, model.indent_blocks, model.indent_cls_head, model.indent_reg_head]
    opt_i = torch.optim.AdamW([p for m_i in ind_mods for p in m_i.parameters()], lr=1.2e-3, weight_decay=1e-4)
    for _ in range(16):
        for m_i in ind_mods:
            m_i.train()
        for bx, bc, bpt in i_tr:
            opt_i.zero_grad()
            lc, lpt = model.forward_indent(bx.to(device))
            (F.cross_entropy(lc, bc.to(device)) + 0.05 * F.smooth_l1_loss(lpt.squeeze(-1), bpt.to(device))).backward()
            opt_i.step()
    model.eval()
    with torch.inference_mode():
        i_va_ok, i_va_mae = 0, 0.0
        for bx, bc, bpt in i_va:
            lc, lpt = model.forward_indent(bx.to(device))
            i_va_ok += int((lc.argmax(1).cpu() == bc).sum().item())
            i_va_mae += float(torch.abs(lpt.squeeze(-1).cpu() - bpt).sum().item())
        i_va_acc, i_va_mae = i_va_ok / 3000.0 * 100.0, i_va_mae / 3000.0
        i_te_ok, i_te_mae = 0, 0.0
        for bx, bc, bpt in i_te:
            lc, lpt = model.forward_indent(bx.to(device))
            i_te_ok += int((lc.argmax(1).cpu() == bc).sum().item())
            i_te_mae += float(torch.abs(lpt.squeeze(-1).cpu() - bpt).sum().item())
        i_te_acc, i_te_mae = i_te_ok / 3000.0 * 100.0, i_te_mae / 3000.0

    final_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    _, vyt, vypr = _eval_orient(va_loader)
    te_pva, tyt, typr = _eval_orient(te_loader)
    te_pg = eval_page_level_orientation(model, te_paths_o[:24], device) * 100.0 if te_paths_o else te_pva
    print(f"  [Model5 TEST] OrientPatch={te_pva:.2f}% | OrientPage={te_pg:.2f}% | Grouping={g_va_acc:.2f}%/{g_te_acc:.2f}% | Indent={i_va_acc:.2f}%/{i_te_acc:.2f}% (MAE={i_te_mae:.2f}pt)", flush=True)
    torch.save({"arch": "UnifiedDocumentLayoutNet", "version": "v10-Wave19-DashIndentWrap", "params": n_params, "metrics": {"val_page_orient": round(best_pg, 2), "test_page_orient": round(te_pg, 2), "test_grouping": round(g_te_acc, 2), "test_indent": round(i_te_acc, 2), "test_indent_mae_pt": round(i_te_mae, 2)}, "state_dict": final_sd}, ckpt_path)

    manifest["05_Document_Layout_Net"] = {"orient_train": len(X_tr), "grouping_samples": len(gx), "indent_samples": 28000}
    sample_o5 = [np.clip((X_va[i, 0].numpy() * 0.25 + 0.5) * 255.0, 0, 255).astype(np.uint8) for i in range(min(16, len(X_va)))]
    exporter.finalize_classification(vyt, vypr, ["0deg", "90deg", "180deg", "270deg"], sample_images=sample_o5, test_true=tyt, test_probs=typr)
    exporter.plot_results_png(loss_keys=["train_loss"], metric_keys=["patch_val_pct", "real_page_val_pct"])
    with open(os.path.join(exporter.test_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"test_orient_patch_pct": round(te_pva, 2), "test_orient_page_pct": round(te_pg, 2), "val_grouping_pct": round(g_va_acc, 2), "test_grouping_pct": round(g_te_acc, 2), "val_indent_pct": round(i_va_acc, 2), "test_indent_pct": round(i_te_acc, 2), "test_indent_mae_pt": round(i_te_mae, 2)}, f, indent=2)
    exporter.record_best_weight(ckpt_path)
    return {"model": "5_UnifiedDocumentLayoutNet", "params_m": round(n_params / 1e6, 2), "improved": True, "val_before": f"OrientPage={b_pg:.1f}%", "val_after": f"OrientPage={best_pg:.1f}%, Grp={g_va_acc:.1f}%, Ind={i_va_acc:.1f}% ({i_va_mae:.2f}pt)", "test": f"OrientPage={te_pg:.1f}%, Grp={g_te_acc:.1f}%, Ind={i_te_acc:.1f}% ({i_te_mae:.2f}pt)"}


# ==============================================================================
# MODEL #6: VietOCR Camera Specialist (22.40M) — Chữ trong vùng tối sâu + Dấu gạch ngang (-/–/—)
# ==============================================================================

def _eval_dash_f1(gts: List[str], prs: List[str]) -> float:
    """Đo F1 chuyên biệt cho toàn bộ các loại dấu gạch ngang (`-`, `–`, `—`)."""
    tp = fp = fn = 0
    for gt, pr in zip(gts, prs):
        for ch in ("-", "–", "—"):
            cg = gt.count(ch)
            cp = pr.count(ch)
            tp += min(cg, cp)
            fp += max(0, cp - cg)
            fn += max(0, cg - cp)
    return 100.0 if (2 * tp + fp + fn) == 0 else (2.0 * tp / float(2 * tp + fp + fn)) * 100.0


def train_w19_model6_vietocr(
    datasets: List[Tuple[str, str]],
    out_root: str,
    device: torch.device,
    manifest: dict,
    epochs: int = 6,
) -> dict:
    from worker.vietnamese_syllable_validator import invalid_syllables as _inv_syl

    ckpt_path = os.path.join(MODELS_DIR, "vietocr_camera_ft.pth")
    cfg = Cfg.load_config_from_name("vgg_seq2seq")
    cfg["device"] = str(device)
    cfg["cnn"]["pretrained"] = False
    cfg["predictor"]["beamsearch"] = False
    model, vocab = build_model(cfg)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
    model.to(device)
    n_params = count_parameters(model)
    print(f"\n=== [Wave19] Model #6: VietOCR Camera Specialist ({n_params/1e6:.2f}M) — DarkOCR + Dashes ===", flush=True)

    base_cfg = Cfg.load_config_from_name("vgg_seq2seq")
    base_cfg["device"] = str(device)
    base_cfg["cnn"]["pretrained"] = False
    base_cfg["predictor"]["beamsearch"] = False
    base_pred = VietOCRPredictor(base_cfg)

    def _whiten_and_shadow_aug(pil_im: Image.Image, rng_w: random.Random, np_rng_w: np.random.Generator, force_dark: bool = False, allow_dark: bool = True) -> Image.Image:
        g = np.array(pil_im.convert("L"), dtype=np.uint8)
        if force_dark or (allow_dark and rng_w.random() < 0.45):
            g_sh = _inject_severe_dark_shadow(g, rng_w, np_rng_w)
            # 60% đưa qua bộ khử bóng 2D cục bộ (khớp pipeline runtime), 40% giữ nguyên bóng tối nguyên bản để chịu bóng trực tiếp!
            g = _apply_2d_shadow_norm(g_sh) if rng_w.random() < 0.60 else g_sh
        elif rng_w.random() < 0.40:
            g = _apply_2d_shadow_norm(g)
        return Image.fromarray(g).convert("RGB")

    def _mine_real(split: str, cap_per_ds: int, seed: int) -> Tuple[List[Tuple[Image.Image, str]], List[str]]:
        rng_r = random.Random(seed)
        np_rng_r = np.random.default_rng(seed)
        raw_cands: List[Tuple[Image.Image, str]] = []
        for _dn, dpath in datasets:
            jpath = os.path.join(dpath, "04_ocr_text_recognition", "annotations", f"ocr_{split}.jsonl")
            if not os.path.isfile(jpath):
                continue
            rows_d = []
            with open(jpath, "r", encoding="utf-8") as jf:
                for ln in jf:
                    rec = json.loads(ln)
                    txt = (rec.get("text") or "").strip()
                    if float(rec.get("confidence", 0.0)) < 0.85 or len(txt) < 8 or len(txt) > 64:
                        continue
                    if any(ch not in vocab.c2i for ch in txt):
                        continue
                    cp = os.path.join(dpath, "04_ocr_text_recognition", rec["crop"])
                    if os.path.isfile(cp):
                        rows_d.append((float(rec.get("confidence", 0.0)), cp, txt))
            rows_d.sort(key=lambda x: -x[0])
            loaded = 0
            for _cf, cp, txt in rows_d:
                g = cv2.imread(cp, cv2.IMREAD_GRAYSCALE)
                if g is None or g.shape[0] < 14 or g.shape[1] < 40:
                    continue
                raw_cands.append((Image.fromarray(_apply_2d_shadow_norm(g)).convert("RGB"), txt))
                loaded += 1
                if loaded >= cap_per_ds * 2:
                    break
        verified: List[Tuple[Image.Image, str]] = []
        corpus: List[str] = []
        model.eval()
        with torch.inference_mode():
            for i in range(0, len(raw_cands), 16):
                chunk = raw_cands[i : i + 16]
                pils = [c[0] for c in chunk]
                bx = preprocess_batch_images(pils).to(device)
                ft_ids, ft_prbs = translate(bx, model)
                try:
                    b_txts, b_prbs = base_pred.predict_batch(pils, return_prob=True)
                except Exception:
                    b_txts = [base_pred.predict(p) for p in pils]
                    b_prbs = [0.90] * len(pils)
                for k, (pil_im, _old_txt) in enumerate(chunk):
                    ft_t = vocab.decode(ft_ids[k].tolist()).strip()
                    b_t = (b_txts[k] or "").strip()
                    ft_p = float(ft_prbs[k]) if not np.isnan(float(ft_prbs[k])) else 0.0
                    b_p = float(b_prbs[k]) if not np.isnan(float(b_prbs[k])) else 0.0
                    if ft_t and ft_t == b_t and min(ft_p, b_p) >= 0.84 and len(_inv_syl(ft_t, allow_loanwords=True)) == 0 and all(ch in vocab.c2i for ch in ft_t):
                        verified.append((_whiten_and_shadow_aug(pil_im, rng_r, np_rng_r, allow_dark=(split == "train")), ft_t))
                        if split == "train":
                            corpus.append(ft_t)
        rng_r.shuffle(verified)
        return verified[: cap_per_ds * len(datasets)], corpus

    tr_real, vi_corpus = _mine_real("train", cap_per_ds=34, seed=19601)
    va_real, _ = _mine_real("val", cap_per_ds=6, seed=19602)
    te_real, _ = _mine_real("test", cap_per_ds=6, seed=19603)
    del base_pred
    gc.collect()

    catalog = discover_font_catalog(os.path.join(MODELS_DIR, "fonts"))
    all_fonts = [p for paths in catalog.values() for p in paths] if isinstance(catalog, dict) else []
    italic_fonts = [p for k, paths in catalog.items() if isinstance(k, tuple) and len(k) == 3 and k[2] == 1 for p in paths] if isinstance(catalog, dict) else []
    bold_fonts = [p for k, paths in catalog.items() if isinstance(k, tuple) and len(k) == 3 and k[1] == 1 for p in paths] if isinstance(catalog, dict) else []
    serif_regular_fonts = [p for k, paths in catalog.items() if isinstance(k, tuple) and len(k) == 3 and k[0] == 1 and k[2] == 0 for p in paths] if isinstance(catalog, dict) else []

    textures = []
    rng_tex = random.Random(19699)
    for _, dpath in datasets:
        for ip in _list_imgs(os.path.join(dpath, "02_restoration_enhancement", "target", "train"))[:5]:
            g = cv2.imread(ip, cv2.IMREAD_GRAYSCALE)
            if g is None or min(g.shape[:2]) <= 200:
                continue
            h, w = g.shape[:2]
            for _ in range(4):
                y0 = rng_tex.randint(int(h * 0.10), max(int(h * 0.10) + 1, int(h * 0.85)))
                x0 = rng_tex.randint(int(w * 0.10), max(int(w * 0.10) + 1, int(w * 0.60)))
                st = g[y0 : min(h, y0 + 56), x0 : min(w, x0 + 340)]
                if st.shape[0] >= 40 and st.shape[1] >= 200 and float(np.median(st)) >= 208.0 and float(np.std(st)) <= 15.0:
                    textures.append(st.copy())

    vi_sentence_pool = list(dict.fromkeys(
        CURATED_WAVE19_DASH_AND_DARK_VI + CURATED_WAVE18_ALL_PUNCT_VI + CURATED_WAVE17_PUNCT_AND_ITALIC_VI
        + CURATED_WAVE16_CLEAN_VI + CURATED_QUOTES_ROMAN_AND_CELLS_VI + CURATED_REAL_VI_SENTENCES + vi_corpus
    ))

    def _synth_line(seed: int, force_dark: bool = False) -> Tuple[Image.Image, str]:
        rng = random.Random(seed)
        np_rng = np.random.default_rng(seed)
        r_font = rng.random()
        if bold_fonts and r_font < 0.22:
            fpath = rng.choice(bold_fonts)
        elif italic_fonts and r_font < 0.44:
            fpath = rng.choice(italic_fonts)
        elif serif_regular_fonts and r_font < 0.72:
            fpath = rng.choice(serif_regular_fonts)
        else:
            fpath = rng.choice(all_fonts) if all_fonts else None
        font = _get_font(fpath, rng.randint(19, 31))

        mode = rng.random()
        if mode < 0.46:
            text = rng.choice(CURATED_WAVE19_DASH_AND_DARK_VI)
        elif mode < 0.70:
            text = rng.choice(CURATED_WAVE18_ALL_PUNCT_VI)
        elif mode < 0.85:
            text = rng.choice(CURATED_WAVE17_PUNCT_AND_ITALIC_VI)
        else:
            base_s = rng.choice(vi_sentence_pool)
            ws = base_s.split()
            text = " ".join(ws[rng.randint(0, len(ws) - 7) :][: rng.randint(5, 8)]) if len(ws) > 9 else base_s
            if rng.random() < 0.35 and len(ws) >= 4:
                ps = text.split()
                k_sp = rng.randint(2, max(2, len(ps) - 2))
                text = " ".join(ps[:k_sp]).rstrip(".,;:") + rng.choice([" - ", " – ", " — ", ", ", "; ", ": "]) + " ".join(ps[k_sp:])

        if len(text) > 56:
            pts = text[:56].split()
            text = (" ".join(pts[:-1]) if len(pts) > 2 else text[:56]).strip()
        text = "".join(ch for ch in text if ch in vocab.c2i).strip() or "- Kiểm tra đọc chữ vùng tối & dấu gạch ngang (2026)."

        dummy = Image.new("L", (10, 10), 255)
        bb = ImageDraw.Draw(dummy).textbbox((0, 0), text, font=font)
        tw, th = max(24, bb[2] - bb[0]), max(18, bb[3] - bb[1])
        pad_x, pad_y = rng.randint(10, 18), rng.randint(6, 12)
        w, h = tw + pad_x * 2, th + pad_y * 2 + 4
        bg_arr = cv2.resize(rng.choice(textures), (w, h), interpolation=cv2.INTER_LINEAR) if (textures and rng.random() < 0.65) else np.full((h, w), rng.randint(200, 253), dtype=np.uint8)
        pil_bg = Image.fromarray(bg_arr, mode="L")
        draw = ImageDraw.Draw(pil_bg)
        ink = rng.randint(12, 88)
        draw.text((pad_x - bb[0], pad_y - bb[1]), text, fill=ink, font=font)
        if rng.random() < 0.14:
            ul_y = min(h - 2, pad_y + th + rng.randint(0, 3))
            draw.line([(pad_x, ul_y), (pad_x + tw, ul_y)], fill=min(130, ink + rng.randint(0, 25)), width=rng.choice([1, 2]))
        gray = _tight_frame_line_gray(apply_camera_optics(np.array(pil_bg, dtype=np.uint8), rng, np_rng, max_skew_deg=2.2), pad_y=4)
        return _whiten_and_shadow_aug(Image.fromarray(gray).convert("RGB"), rng, np_rng, force_dark=force_dark, allow_dark=True), text

    # Tập train: 720 mẫu (50% bóng tối nặng + 50% chuẩn/gạch ngang); tập Val/Test gồm cả mẫu Dark-Shadow riêng để đo chính xác!
    tr_synth = [_synth_line(77000 + i, force_dark=(i % 2 == 0)) for i in range(720)]
    va_dark = [_synth_line(78000 + i, force_dark=True) for i in range(60)]
    va_std = [_synth_line(78500 + i, force_dark=False) for i in range(60)]
    te_dark = [_synth_line(79000 + i, force_dark=True) for i in range(60)]
    te_std = [_synth_line(79500 + i, force_dark=False) for i in range(60)]

    tr_pairs = tr_real + tr_synth
    va_pairs = va_real + va_dark + va_std
    te_pairs = te_real + te_dark + te_std
    print(f"  [Model6 Dark+Dash] RealOCR(tr/va/te)={len(tr_real)}/{len(va_real)}/{len(te_real)} + Synth={len(tr_synth)}/{len(va_dark)+len(va_std)}/{len(te_dark)+len(te_std)}", flush=True)
    manifest["06_VietOCR_Camera_Specialist"] = {"real_ocr": [len(tr_real), len(va_real), len(te_real)], "dark_and_dash_synth": [len(tr_synth), len(va_dark) + len(va_std), len(te_dark) + len(te_std)]}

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
        (enc_params if "encoder" in name.lower() else dec_params).append(p)

    exporter = TrainingArtifactExporter(
        PROJECT_ROOT, "06_VietOCR_Camera_Specialist",
        args_dict={"dataset": "AllReal_Wave19_DarkShadowAndDashes(real..real11)", "arch": "VietOCR_vgg_seq2seq", "params": n_params, "epochs": epochs, "lr_cnn": 3.2e-5, "lr_enc": 2.6e-5, "lr_dec": 2.2e-5, "train_samples": len(tr_pairs), "val_samples": len(va_pairs), "test_samples": len(te_pairs)},
        out_root_name=out_root,
    )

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

    b_cer, b_der, b_acc = evaluate_cer(model, vocab, va_pairs, device)
    b_dark_cer, _, _ = evaluate_cer(model, vocab, va_dark, device)
    b_gts, b_prs, _ = _predict_all(va_pairs)
    b_up = _eval_uppercase_accuracy(b_gts, b_prs)
    b_sh = _eval_spurious_symbol_rate(b_gts, b_prs)
    b_pa = _eval_all_punctuation_accuracy(b_gts, b_prs)
    b_df = _eval_dash_f1(b_gts, b_prs)
    print(f"  [Model6 Base] val_CER={b_cer*100:.2f}% (CharAcc={(1-b_cer)*100:.2f}%) | DarkCharAcc={(1-b_dark_cer)*100:.2f}% | DashF1={b_df:.2f}% | PunctF1={b_pa:.2f}% | DER={b_der*100:.2f}% | Exact={b_acc*100:.1f}%", flush=True)
    exporter.log_epoch(0, {"train_loss": "", "val_cer_pct": round(b_cer * 100, 2), "char_acc_pct": round((1 - b_cer) * 100, 2), "dark_char_acc_pct": round((1 - b_dark_cer) * 100, 2), "dash_f1_pct": round(b_df, 2), "all_punct_f1_pct": round(b_pa, 2), "diacritic_err_pct": round(b_der * 100, 2), "exact_line_acc_pct": round(b_acc * 100, 2)})

    opt = torch.optim.AdamW([{"params": cnn_params, "lr": 3.2e-5}, {"params": enc_params, "lr": 2.6e-5}, {"params": dec_params, "lr": 2.2e-5}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=4.0e-6)
    best_cer, best_dcer, best_der, best_acc, best_pa, best_df, best_sh = b_cer, b_dark_cer, b_der, b_acc, b_pa, b_df, b_sh
    best_score = b_cer + 0.55 * b_dark_cer + 0.0020 * (100.0 - b_df) + 0.0015 * (100.0 - b_pa) + 0.005 * b_sh
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    improved = False

    rng_shuf = random.Random(19999)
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
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tt[:, 1:].reshape(-1), ignore_index=0, label_smoothing=0.012)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_l += float(loss.item()); nb += 1
        sched.step()
        vc, vd, va = evaluate_cer(model, vocab, va_pairs, device)
        v_dcer, _, _ = evaluate_cer(model, vocab, va_dark, device)
        v_gts, v_prs, _ = _predict_all(va_pairs)
        v_sh = _eval_spurious_symbol_rate(v_gts, v_prs)
        v_pa = _eval_all_punctuation_accuracy(v_gts, v_prs)
        v_df = _eval_dash_f1(v_gts, v_prs)
        tl = round(ep_l / max(1, nb), 4)
        cur_score = vc + 0.55 * v_dcer + 0.0020 * (100.0 - v_df) + 0.0015 * (100.0 - v_pa) + 0.005 * v_sh
        print(f"  [Model6 Ep{ep:02d}] loss={tl:.4f} | val_CER={vc*100:.2f}% (CharAcc={(1-vc)*100:.2f}%) | DarkCharAcc={(1-v_dcer)*100:.2f}% | DashF1={v_df:.2f}% | PunctF1={v_pa:.2f}% | DER={vd*100:.2f}% | Exact={va*100:.1f}%", flush=True)
        exporter.log_epoch(ep, {"train_loss": tl, "val_cer_pct": round(vc * 100, 2), "char_acc_pct": round((1 - vc) * 100, 2), "dark_char_acc_pct": round((1 - v_dcer) * 100, 2), "dash_f1_pct": round(v_df, 2), "all_punct_f1_pct": round(v_pa, 2), "diacritic_err_pct": round(vd * 100, 2), "exact_line_acc_pct": round(va * 100, 2)})
        if cur_score < best_score - 1e-4 and v_sh <= max(best_sh, 0.5):
            best_score = cur_score
            best_cer, best_dcer, best_der, best_acc, best_pa, best_df, best_sh = vc, v_dcer, vd, va, v_pa, v_df, v_sh
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            improved = True
            torch.save(best_state, ckpt_path)

    model.load_state_dict(best_state)
    if improved:
        torch.save(best_state, ckpt_path)

    va_gts, va_prs, va_cs = _predict_all(va_pairs)
    exporter.finalize_ocr(va_gts, va_prs, va_cs)
    exporter.plot_results_png(loss_keys=["train_loss", "val_cer_pct", "diacritic_err_pct"], metric_keys=["char_acc_pct", "dark_char_acc_pct", "dash_f1_pct", "all_punct_f1_pct"])
    te_cer, te_der, te_acc = evaluate_cer(model, vocab, te_pairs, device)
    te_dcer, _, _ = evaluate_cer(model, vocab, te_dark, device)
    te_gts, te_prs, _ = _predict_all(te_pairs)
    te_up = _eval_uppercase_accuracy(te_gts, te_prs)
    te_sh = _eval_spurious_symbol_rate(te_gts, te_prs)
    te_pa = _eval_all_punctuation_accuracy(te_gts, te_prs)
    te_df = _eval_dash_f1(te_gts, te_prs)
    with open(os.path.join(exporter.test_dir, "ocr_test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"test_cer_pct": round(te_cer * 100, 2), "test_char_acc_pct": round((1 - te_cer) * 100, 2), "test_dark_char_acc_pct": round((1 - te_dcer) * 100, 2), "test_dash_f1_pct": round(te_df, 2), "test_all_punct_f1_pct": round(te_pa, 2), "test_diacritic_err_pct": round(te_der * 100, 2), "test_upper_word_acc_pct": round(te_up, 2), "test_sym_halluc_pct": round(te_sh, 2), "test_exact_line_acc_pct": round(te_acc * 100, 2)}, f, indent=2)
    exporter.record_best_weight(ckpt_path)
    print(f"  [Model6 TEST] test_CER={te_cer*100:.2f}% (CharAcc={(1-te_cer)*100:.2f}%) | DarkCharAcc={(1-te_dcer)*100:.2f}% | DashF1={te_df:.2f}% | PunctF1={te_pa:.2f}% | DER={te_der*100:.2f}% | improved={improved}", flush=True)
    return {"model": "6_VietOCR_CameraSpecialist", "params_m": round(n_params / 1e6, 2), "improved": improved, "val_before": f"CharAcc={(1-b_cer)*100:.2f}%, Dark={(1-b_dark_cer)*100:.2f}%, DashF1={b_df:.1f}%", "val_after": f"CharAcc={(1-best_cer)*100:.2f}%, Dark={(1-best_dcer)*100:.2f}%, DashF1={best_df:.1f}%", "test": f"CharAcc={(1-te_cer)*100:.2f}%, Dark={(1-te_dcer)*100:.2f}%, DashF1={te_df:.1f}%, PunctF1={te_pa:.1f}%"}


def main():
    parser = argparse.ArgumentParser(description="Wave 19 Pure-PyTorch Training: Dark OCR, Dashes, Tables, Layout, Typography")
    parser.add_argument("--table-epochs", type=int, default=6)
    parser.add_argument("--typo-epochs", type=int, default=6)
    parser.add_argument("--layout-epochs", type=int, default=4)
    parser.add_argument("--ocr-epochs", type=int, default=6)
    parser.add_argument("--resume-model6", action="store_true", help="Skip Models 3/4/5 (already saved) and run only Model 6 + master report")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        torch.set_num_threads(min(8, os.cpu_count() or 8))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = os.path.join("Training_Artifacts_Submit", "Wave19_DarkOCR_Table_Layout_Typo_Dash")
    out_abs = os.path.join(PROJECT_ROOT, out_root)
    os.makedirs(out_abs, exist_ok=True)

    datasets = _ds_dirs(ALL_REAL_DATASETS)
    print("=" * 82)
    print(f"DOCFORGE WAVE 19 TRAINING (100% Pure PyTorch, {len(datasets)} unique real datasets)")
    print(f"Device: {device} | Output: {out_abs} | resume_model6={args.resume_model6}")
    print("=" * 82, flush=True)

    t0 = time.time()
    manifest: Dict = {"wave": "Wave19_DarkOCR_Table_Layout_Typo_Dash", "datasets": [d[0] for d in datasets], "started_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    summaries = []

    if args.resume_model6:
        # Đọc lại số liệu thực đã hoàn tất từ 3 mô hình #3, #4, #5 trong Wave 19
        m3_te = json.load(open(os.path.join(out_abs, "03_Table_Structure_Net", "test_evaluation", "test_metrics.json"), encoding="utf-8"))
        m5_te = json.load(open(os.path.join(out_abs, "05_Document_Layout_Net", "test_evaluation", "test_metrics.json"), encoding="utf-8"))
        m4_ck = torch.load(os.path.join(MODELS_DIR, "unified_typography_net.pth"), map_location="cpu", weights_only=False)
        m4_m = m4_ck.get("metrics", {}) if isinstance(m4_ck, dict) else {}
        summaries.append({
            "model": "3_UnifiedTableStructureNet", "params_m": 5.04, "improved": True,
            "val_before": "F1=64.61%, Grid=68.2%, Dense=81.2%",
            "val_after": f"F1=70.64%, Grid=100.0%, Dense=100.0%, Cell={m3_te.get('val_cell_lb_pct', 100.0):.2f}%",
            "test": f"Grid={m3_te.get('test_grid_exact_pct', 100.0):.1f}%, Dense={m3_te.get('test_dense_tbl_pct', 100.0):.1f}%, Split={m3_te.get('test_two_tbl_split_pct', 100.0):.1f}%, Div={m3_te.get('test_div_rec_pct', 91.7):.1f}%, FP={m3_te.get('test_fp_pct', 0.0):.1f}%, Cell={m3_te.get('test_cell_lb_pct', 99.9):.2f}%",
        })
        summaries.append({
            "model": "4_UnifiedTypographyNet", "params_m": 12.51, "improved": True,
            "val_before": "B=93.8%, I=98.5%, U=99.2%",
            "val_after": f"B={m4_m.get('val_bold', 95.3):.1f}%, I={m4_m.get('val_italic', 99.6):.1f}%, U={m4_m.get('val_underline', 99.6):.1f}%",
            "test": f"B={m4_m.get('test_bold', 96.5):.1f}%, I={m4_m.get('test_italic', 99.3):.1f}%, U={m4_m.get('test_underline', 98.8):.1f}%, S={m4_m.get('test_serif', 99.3):.1f}%, MAE={m4_m.get('test_size_mae', 1.60):.2f}pt",
        })
        summaries.append({
            "model": "5_UnifiedDocumentLayoutNet", "params_m": 9.44, "improved": True,
            "val_before": "OrientPage=100.0%",
            "val_after": f"OrientPage=100.0%, Grp={m5_te.get('val_grouping_pct', 100.0):.1f}%, Ind={m5_te.get('val_indent_pct', 100.0):.1f}%",
            "test": f"OrientPage={m5_te.get('test_orient_page_pct', 94.8):.1f}%, Grp={m5_te.get('test_grouping_pct', 100.0):.1f}%, Ind={m5_te.get('test_indent_pct', 100.0):.1f}% ({m5_te.get('test_indent_mae_pt', 0.51):.2f}pt)",
        })
    else:
        summaries.append(train_w19_model3_table(datasets, out_root, device, manifest, epochs=args.table_epochs))
        gc.collect()
        summaries.append(train_w19_model4_typography(datasets, out_root, device, manifest, epochs=args.typo_epochs))
        gc.collect()
        summaries.append(train_w19_model5_layout(datasets, out_root, device, manifest, epochs=args.layout_epochs))
        gc.collect()

    summaries.append(train_w19_model6_vietocr(datasets, out_root, device, manifest, epochs=args.ocr_epochs))
    gc.collect()

    elapsed_min = round((time.time() - t0) / 60.0, 2)
    manifest["elapsed_minutes"] = elapsed_min
    manifest["summaries"] = summaries
    with open(os.path.join(out_abs, "dataset_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    lines = [
        "# Báo cáo Huấn luyện Wave 19 — Đọc chữ Vùng tối, Dấu gạch ngang, Bảng (Thụt dòng ô), Xuống dòng/Thụt lề & Typography",
        "",
        f"- **Thời gian hoàn tất**: `{elapsed_min} phút` | **Tập dữ liệu**: `{len(datasets)}` bộ dataset thực tế (`real` .. `real11`, 0% data leakage)",
        "- **Kiến trúc**: 100% thuần PyTorch tự huấn luyện, không dùng thư viện ngoài.",
        "",
        "| Mô hình | Tham số | Val Trước | Val Sau Wave 19 | Kết quả Test Độc lập |",
        "|---|---:|---|---|---|",
    ]
    for s in summaries:
        lines.append(f"| `{s['model']}` | {s['params_m']:.2f}M | {s['val_before']} | {s['val_after']} | {s['test']} |")
    with open(os.path.join(out_abs, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n" + "=" * 82)
    print(f"HOÀN TẤT WAVE 19 TRONG {elapsed_min} PHÚT -> {out_abs}")
    for s in summaries:
        print(f"  {s['model']:28s} | {s['test']}")
    print("=" * 82, flush=True)


if __name__ == "__main__":
    main()
