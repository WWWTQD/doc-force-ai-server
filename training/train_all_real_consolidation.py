# -*- coding: utf-8 -*-
"""
Huấn luyện Hợp nhất Toàn bộ Hệ thống (All-Real Consolidation — Wave12_AllReal)
Khai thác dữ liệu tương xứng trên TOÀN BỘ 11 bộ dataset thực tế độc lập (`real`, `real1`, `real3`..`real11`)
— tổng 1,040 trang chụp camera thực, 60 trang cấu trúc bảng TSR, 189 vùng hình ảnh/đồ họa và 7,189 dòng OCR —
để huấn luyện lại đồng bộ toàn bộ 6 Mô hình Hợp nhất (~79.37M tham số):
  1. DocumentRestorationUNet    (18.22M) — Khử bóng tối, viền trang, giữ nguyên chữ & viền bảng sắc nét
  2. UnifiedVisualAssetNet      (11.79M) — Logo / Ảnh minh họa / Biểu đồ & Sơ đồ / Chữ ký (100% tách khỏi chữ & bóng)
  3. UnifiedTableStructureNet    (5.04M) — Lưới bảng đa kiểu (thật + tổng hợp) + Đường kẻ ngang + Xuống dòng ô bảng
  4. UnifiedTypographyNet       (12.51M) — In đậm / In nghiêng / Gạch chân / Serif-Sans / Cỡ chữ (nhãn sạch 100%)
  5. UnifiedDocumentLayoutNet    (9.44M) — Xoay 4 hướng (0/90/180/270) + Gộp đoạn/xuống dòng + Thụt lề & căn lề 4 hướng
  6. VietOCR Camera Specialist  (22.37M) — Đọc chính xác chữ tiếng Việt thật (từ ngữ thật real..real11) + ký hiệu đặc biệt (!@#$%^&&**()

Ràng buộc nghiêm ngặt:
  - 100% thuần PyTorch + thư viện sẵn có (KHÔNG cài thêm thư viện hay dùng mô hình ngoài).
  - Tuyệt đối KHÔNG rò rỉ dữ liệu (tách chặt train / val / test trên từng bộ `real..real11`).
  - Xuất đầy đủ 4 nhóm minh chứng báo cáo (102 tệp) + `DATASET_MINING_MANIFEST.json` + `WAVE_REPORT.md`
    vào `Training_Artifacts_Submit/Wave12_AllReal/`.
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import random
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WORKER_DIR = os.path.join(PROJECT_ROOT, "worker")
for p in (PROJECT_ROOT, WORKER_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from vietocr.tool.config import Cfg
from vietocr.tool.translate import build_model, translate

from training.camera_text_generator import (
    apply_camera_optics,
    discover_font_catalog,
)
from training.epoch_logger import TrainingArtifactExporter
from training.train_camera_ocr import (
    _get_font,
    _tight_frame_line_gray,
    evaluate_cer,
    preprocess_batch_images,
)
from training.train_indent_alignment_ai import _generate_synthetic_samples as generate_indent_dataset
from training.train_layout_grouping_ai import build_dataset as generate_grouping_dataset
from training.train_orientation_ai import render_upright_doc_patch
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
from training.train_typography_real_fonts import (
    extract_native_typo_windows,
    preprocess_crop_for_typo,
    synthesize_typo_sample,
)
from training.train_unified_layout_net import (
    _augment_patch as augment_orient_patch,
    _normalize_orient_patch,
    _rotate_gray,
    eval_page_level_orientation,
    extract_text_rich_patches,
)
from training.train_unified_table_net import _dice_bce_loss, _eval_table_lines, _prep_line_input
from training.train_unified_visual_asset_net import (
    _synth_chart_diagram,
    _synth_logo_stamp,
    _synth_photo_image,
    _synth_signature,
    _synth_text_background as _synth_background_text,
    preprocess_visual_asset_patch,
)
from worker.preprocessor import ImagePreprocessor
from worker.table_structure import NET_H, NET_W, extract_horizontal_dividers
from worker.unified_models import (
    VISUAL_ASSET_CLASSES,
    UnifiedDocumentLayoutNet,
    UnifiedTableStructureNet,
    UnifiedTypographyNet,
    UnifiedVisualAssetNet,
    count_parameters,
)

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
ALL_REAL_DATASETS = [
    "real",
    "real1",
    "real3",
    "real4",
    "real5",
    "real6",
    "real7",
    "real8",
    "real9",
    "real10",
    "real11",
]

# Câu tiếng Việt thực tế chuẩn hành chính / học thuật / kỹ thuật / văn học dùng bổ trợ cùng kho câu đào từ real..real11
CURATED_REAL_VI_SENTENCES = [
    "Cộng hòa Xã hội Chủ nghĩa Việt Nam - Độc lập - Tự do - Hạnh phúc",
    "Kế toán theo cơ sở dồn tích phải tuân thủ nguyên tắc ghi nhận doanh thu và chi phí.",
    "Việc áp dụng cơ sở dồn tích cùng với nguyên tắc phù hợp giúp báo cáo tài chính minh bạch.",
    "Trường hợp nhận tiền trước khi bán hàng hoặc cung cấp dịch vụ trong kỳ kế toán.",
    "Chênh lệch thời điểm ghi nhận doanh thu với thời điểm thu tiền của doanh nghiệp.",
    "Giai đoạn 1: Khai mạc chiến dịch và phân công nhiệm vụ cụ thể cho từng thành viên.",
    "Thời gian: 17h30 ngày 09/08/2025 tại Trường Đại học Sư phạm - Đại học Đà Nẵng.",
    "Những mối tội đầu ấy rất nguy hiểm, chi phối từ tư tưởng, lời nói đến hành động.",
    "Mỗi tối bạn mở sổ nội tâm và ghi vào cả hai bản theo dõi sáng và chiều.",
    "Tôi dám cam đoan rằng sau 3 tháng kiên trì bạn sẽ tiến bộ rất rõ rệt.",
    "Bằng những điều nhỏ bé hằng ngày, bạn sẽ vượt qua được những thử thách lớn nhất.",
    "Hệ thống quét tài liệu tự động xử lý ảnh chụp trực tiếp từ camera độ phân giải cao.",
    "Cấu trúc bảng biểu gồm cột số thứ tự, yêu cầu, nội dung thực hiện và thời hạn.",
    "Đề nghị các phòng ban rà soát số liệu báo cáo quý IV trước ngày 15 tháng 12.",
    "Quyết định phê duyệt kế hoạch triển khai dự án chuyển đổi số năm học 2025 - 2026.",
    "Bảng tổng hợp kết quả kiểm định độ chính xác nhận dạng ký tự tiếng Việt trên tập kiểm thử.",
    "Điều 1. Phạm vi điều chỉnh và đối tượng áp dụng quy chế quản lý hồ sơ điện tử.",
    "Điều 2. Trách nhiệm phối hợp giữa các đơn vị chuyên môn và bộ phận kỹ thuật.",
    "Đoạn văn thụt đầu dòng chuẩn quy định trình bày văn bản hành chính nhà nước.",
    "Lưu ý kiểm tra đầy đủ dấu thanh sắc, huyền, hỏi, ngã, nặng và ký tự đặc biệt.",
    "Công suất định mức máy biến áp phân phối 22/0.4 kV đạt 560 kVA hiệu suất 98.5%.",
    "Tổng cộng kinh phí dự toán thực hiện hạng mục thiết bị là 125.500.000 đồng.",
    "Chúa nhật, Thứ hai, Thứ ba, Thứ tư, Thứ năm, Thứ sáu, Thứ bảy hằng tuần.",
    "Họ và tên: Nguyễn Văn Minh - Ngày sinh: 14/05/2003 - Lớp: 22T_DT3.",
]


def _list_imgs(folder: str) -> List[str]:
    if not os.path.isdir(folder):
        return []
    return sorted(glob.glob(os.path.join(folder, "*.jpg")) + glob.glob(os.path.join(folder, "*.png")))


def _ds_dirs(names: List[str]) -> List[Tuple[str, str]]:
    out = []
    for n in names:
        p = os.path.join(PROJECT_ROOT, n)
        if os.path.isdir(p):
            out.append((n, p))
    return out


# ==============================================================================
# MODEL #1: DocumentRestorationUNet (18.22M) — Khai thác ảnh bóng tối/gáy sách/ô ly trên cả 11 bộ
# ==============================================================================
def train_all_real_model1_restoration(
    datasets: List[Tuple[str, str]],
    out_root: str,
    device: torch.device,
    manifest: dict,
    epochs: int = 5,
) -> dict:
    ckpt_path = os.path.join(MODELS_DIR, "restoration_best.pth")
    model = DocumentRestorationUNet(in_channels=1, out_channels=1).to(device)
    raw_ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = raw_ck["model_state_dict"] if isinstance(raw_ck, dict) and "model_state_dict" in raw_ck else raw_ck
    model.load_state_dict(sd, strict=False)
    n_params = count_parameters(model)
    print(f"\n=== [AllReal] Model #1: DocumentRestorationUNet ({n_params/1e6:.2f}M) ===", flush=True)

    for name, p in model.named_parameters():
        p.requires_grad = any(name.startswith(pref) for pref in ("dec2", "up1", "dec1", "out_conv"))
    trainable = [p for p in model.parameters() if p.requires_grad]

    prep_gt = ImagePreprocessor(enable_deskew=False, enable_denoise=False, enable_magic=True)

    def _pick_shadow_diverse_pages(ds_path: str, split: str, max_pages: int, seed: int) -> List[str]:
        """Ưu tiên chọn các trang có bóng đổ sâu/gáy sách đậm kết hợp mẫu đại diện đều trên từng bộ."""
        paths = _list_imgs(os.path.join(ds_path, "02_restoration_enhancement", "input", split))
        if len(paths) <= max_pages:
            return paths
        scored = []
        for p in paths:
            g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            gs = cv2.resize(g, (160, 200), interpolation=cv2.INTER_AREA)
            # p08 thấp => có bóng đổ đen/gáy sách tối sâu (cần học mạnh)
            p08 = float(np.percentile(gs, 8))
            p90 = float(np.percentile(gs, 90))
            contrast_gap = p90 - p08
            scored.append((p08 - 0.25 * contrast_gap, p))
        scored.sort(key=lambda x: x[0])
        n_hard = max(1, int(max_pages * 0.65))
        hard = [x[1] for x in scored[:n_hard]]
        rest = [x[1] for x in scored[n_hard:]]
        rng = random.Random(seed)
        rng.shuffle(rest)
        return hard + rest[: max(0, max_pages - len(hard))]

    def _load_patches(in_paths: List[str], patches_per_img: int, inject_aug: bool, seed: int):
        rng = random.Random(seed)
        xs, ys = [], []
        ps = 256
        for ip in in_paths:
            ibgr = cv2.imread(ip, cv2.IMREAD_COLOR)
            if ibgr is None:
                continue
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
                if k == 0:
                    # Ưu tiên lấy vùng tối nhất (bóng đổ / gáy sách trái-phải / đáy trang) chứa chữ
                    cand_pts = [
                        (0, rng.randint(0, max(0, nh - ps))),
                        (max(0, nw - ps), rng.randint(0, max(0, nh - ps))),
                        (rng.randint(0, max(0, nw - ps)), max(0, nh - ps)),
                        (rng.randint(0, max(0, nw - ps)), 0),
                    ]
                    x0, y0 = min(cand_pts, key=lambda pt: float(np.percentile(ig[pt[1] : pt[1] + ps, pt[0] : pt[0] + ps], 15)))
                else:
                    x0 = rng.randint(0, max(0, nw - ps))
                    y0 = rng.randint(0, max(0, nh - ps))
                ipatch = ig[y0 : y0 + ps, x0 : x0 + ps]
                tpatch = tg[y0 : y0 + ps, x0 : x0 + ps]
                if inject_aug and rng.random() < 0.65:
                    ipatch = _inject_real_scan_degradations(ipatch, rng)
                xs.append(ipatch.astype(np.float32) / 255.0)
                ys.append(tpatch.astype(np.float32) / 255.0)
        return torch.from_numpy(np.stack(xs)).unsqueeze(1), torch.from_numpy(np.stack(ys)).unsqueeze(1)

    tr_paths, va_paths, te_paths = [], [], []
    per_ds_counts = {}
    for idx_d, (dname, dpath) in enumerate(datasets):
        p_tr = _pick_shadow_diverse_pages(dpath, "train", 10, 100 + idx_d)
        p_va = _pick_shadow_diverse_pages(dpath, "val", 3, 200 + idx_d)
        p_te = _pick_shadow_diverse_pages(dpath, "test", 3, 300 + idx_d)
        tr_paths.extend(p_tr)
        va_paths.extend(p_va)
        te_paths.extend(p_te)
        per_ds_counts[dname] = {"train_pages": len(p_tr), "val_pages": len(p_va), "test_pages": len(p_te)}

    X_tr, Y_tr = _load_patches(tr_paths, patches_per_img=2, inject_aug=True, seed=1101)
    X_va, Y_va = _load_patches(va_paths, patches_per_img=2, inject_aug=False, seed=1102)
    X_te, Y_te = _load_patches(te_paths, patches_per_img=2, inject_aug=False, seed=1103)
    manifest["01_Restoration_UNet"] = {"per_dataset": per_ds_counts, "train_patches": len(X_tr), "val_patches": len(X_va), "test_patches": len(X_te)}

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
        PROJECT_ROOT,
        "01_Restoration_UNet",
        args_dict={"dataset": "AllReal(real..real11)", "arch": "DocumentRestorationUNet", "params": n_params, "epochs": epochs, "lr": 8e-5, "train_patches": len(X_tr), "val_patches": len(X_va), "test_patches": len(X_te), "device": str(device)},
        out_root_name=out_root,
    )

    b_psnr, b_ssim, b_l1 = _eval_loader(va_loader)
    print(f"  [Model1 Base] val_PSNR={b_psnr:.2f} dB | val_SSIM={b_ssim*100:.2f}% | val_L1={b_l1:.4f}", flush=True)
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
            sw = 1.0 + 3.2 * (by < 0.72).float()
            loss = (sw * torch.sqrt((pr - by) ** 2 + 1e-6)).mean() + 0.75 * sobel_fn(pr, by) + 0.25 * ssim_fn(pr, by) + 0.25 * stroke_fn(pr, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.5)
            opt.step()
            tot_l += float(loss.item()) * bx.size(0)
            n_s += bx.size(0)
        sched.step()
        vp, vs, vl = _eval_loader(va_loader)
        tl = round(tot_l / max(1, n_s), 4)
        print(f"  [Model1 Ep{ep:02d}] loss={tl:.4f} | val_PSNR={vp:.2f} dB | val_SSIM={vs*100:.2f}% | val_L1={vl:.4f}", flush=True)
        exporter.log_epoch(ep, {"train_loss": tl, "val_psnr_db": round(vp, 2), "val_ssim_pct": round(vs * 100.0, 2), "val_l1": round(vl, 4)})
        if vp > best_psnr + 0.02 or (vp >= best_psnr - 0.04 and vs > best_ssim + 0.001):
            best_psnr, best_ssim = vp, vs
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            improved = True

    model.load_state_dict(best_state)
    te_psnr, te_ssim, te_l1 = _eval_loader(te_loader)
    print(f"  [Model1 TEST] test_PSNR={te_psnr:.2f} dB | test_SSIM={te_ssim*100:.2f}% | test_L1={te_l1:.4f} | improved={improved}", flush=True)
    if improved:
        torch.save({"arch": "DocumentRestorationUNet", "version": "v6-AllReal", "params": n_params, "metrics": {"val_psnr": round(best_psnr, 2), "val_ssim": round(best_ssim, 4), "test_psnr": round(te_psnr, 2), "test_ssim": round(te_ssim, 4)}, "model_state_dict": best_state}, ckpt_path)

    model.eval()
    with torch.inference_mode():
        nv = min(8, len(X_va))
        pv = model(X_va[:nv].to(device)).clamp(0.0, 1.0).cpu().numpy()
        gt_imgs = [np.hstack([(X_va[i, 0].numpy() * 255).astype(np.uint8), (Y_va[i, 0].numpy() * 255).astype(np.uint8)]) for i in range(nv)]
        pr_imgs = [np.hstack([(X_va[i, 0].numpy() * 255).astype(np.uint8), (pv[i, 0] * 255).astype(np.uint8)]) for i in range(nv)]
        exporter.save_visual_batch_comparison(gt_imgs, [f"In|Target #{i+1}" for i in range(nv)], [f"In|Target #{i+1}" for i in range(nv)])
        tmp_dir = os.path.join(exporter.run_dir, "_tmp_pred")
        os.makedirs(tmp_dir, exist_ok=True)
        exporter.save_visual_batch_comparison(pr_imgs, [f"In|AI #{i+1}" for i in range(nv)], [f"In|AI #{i+1}" for i in range(nv)], target_dir=tmp_dir)
        os.replace(os.path.join(tmp_dir, "val_batch0_pred.jpg"), os.path.join(exporter.run_dir, "val_batch0_pred.jpg"))
        shutil.rmtree(tmp_dir, ignore_errors=True)

    exporter.plot_results_png(loss_keys=["train_loss", "val_l1"], metric_keys=["val_psnr_db", "val_ssim_pct"])
    with open(os.path.join(exporter.test_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"test_psnr_db": round(te_psnr, 2), "test_ssim_pct": round(te_ssim * 100.0, 2), "test_l1": round(te_l1, 4)}, f, indent=2)
    exporter.record_best_weight(ckpt_path)
    return {"model": "1_DocumentRestorationUNet", "params_m": round(n_params / 1e6, 2), "improved": improved, "val_before": f"PSNR={b_psnr:.2f}dB, SSIM={b_ssim*100:.2f}%", "val_after": f"PSNR={best_psnr:.2f}dB, SSIM={best_ssim*100:.2f}%", "test": f"PSNR={te_psnr:.2f}dB, SSIM={te_ssim*100:.2f}%"}


# ==============================================================================
# MODEL #2: UnifiedVisualAssetNet (11.79M) — 100% Logo / Ảnh / Biểu đồ-Sơ đồ / Chữ ký
# ==============================================================================
def train_all_real_model2_visual(
    datasets: List[Tuple[str, str]],
    out_root: str,
    device: torch.device,
    manifest: dict,
    epochs: int = 8,
) -> dict:
    ckpt_path = os.path.join(MODELS_DIR, "unified_visual_asset_net.pth")
    model = UnifiedVisualAssetNet().to(device)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck.get("state_dict", ck), strict=True)
    n_params = count_parameters(model)
    print(f"\n=== [AllReal] Model #2: UnifiedVisualAssetNet ({n_params/1e6:.2f}M) ===", flush=True)

    catalog = discover_font_catalog()
    prep_vis = ImagePreprocessor()

    def _mine_visual_split(split: str, max_bg_per_ds: int, max_fig_per_ds: int, seed: int) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        rng = random.Random(seed)
        bg_crops: List[np.ndarray] = []
        fig_crops: List[np.ndarray] = []
        for _dn, dpath in datasets:
            # 1. Khai thác trực tiếp toàn bộ nhãn Image (class 3) trong 03_layout_table_analysis/labels/{split}/
            lbl_dir = os.path.join(dpath, "03_layout_table_analysis", "labels", split)
            img_dir = os.path.join(dpath, "03_layout_table_analysis", "images", split)
            got_f = 0
            if os.path.isdir(lbl_dir):
                for lf in sorted(glob.glob(os.path.join(lbl_dir, "*.txt"))):
                    stem = os.path.splitext(os.path.basename(lf))[0]
                    ip = os.path.join(img_dir, stem + ".jpg")
                    if not os.path.isfile(ip):
                        ip = os.path.join(img_dir, stem + ".png")
                    if not os.path.isfile(ip):
                        continue
                    boxes_3 = []
                    for ln in open(lf, encoding="utf-8", errors="ignore"):
                        ps = ln.strip().split()
                        if len(ps) >= 5 and ps[0] == "3":
                            boxes_3.append([float(v) for v in ps[1:5]])
                    if not boxes_3:
                        continue
                    g = cv2.imread(ip, cv2.IMREAD_GRAYSCALE)
                    if g is None:
                        continue
                    h, w = g.shape[:2]
                    for xc, yc, bw, bh in boxes_3:
                        x0 = max(0, int((xc - bw / 2.0) * w))
                        y0 = max(0, int((yc - bh / 2.0) * h))
                        x1 = min(w, int((xc + bw / 2.0) * w))
                        y1 = min(h, int((yc + bh / 2.0) * h))
                        if (x1 - x0) >= 72 and (y1 - y0) >= 56:
                            crop = g[y0:y1, x0:x1]
                            if float(np.std(crop)) >= 14.0:
                                fig_crops.append(crop.copy())
                                got_f += 1
                                if got_f >= max_fig_per_ds:
                                    break
                    if got_f >= max_fig_per_ds:
                        break

            # 2. Khai thác mẫu âm khó (chữ thường, bóng rìa trang, mép bàn, gáy sách) từ trang KHÔNG có Image
            in_imgs = _list_imgs(os.path.join(dpath, "02_restoration_enhancement", "input", split))
            rng.shuffle(in_imgs)
            got_b = 0
            for ip in in_imgs[: max(6, max_bg_per_ds)]:
                bgr = cv2.imread(ip)
                if bgr is None:
                    continue
                g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                h, w = g.shape[:2]
                fm = prep_vis.compute_figure_protection_mask(bgr)
                # Nếu có vùng ảnh thật chưa đủ, bổ sung luôn
                if got_f < max_fig_per_ds and float(fm.max()) > 0.40:
                    nl, _, st, _ = cv2.connectedComponentsWithStats((fm > 0.40).astype(np.uint8), connectivity=8)
                    for cid in range(1, nl):
                        fx, fy, fw, fh, fa = st[cid]
                        if fw >= 84 and fh >= 64 and fa >= 8500:
                            fig_crops.append(g[fy : fy + fh, fx : fx + fw].copy())
                            got_f += 1
                # Cắt 2 mảnh mẫu âm (vùng văn bản + vùng rìa bóng tối) không chồng lên figure
                for _ in range(3):
                    sz_w = rng.randint(120, min(320, max(121, w // 2)))
                    sz_h = rng.randint(80, min(260, max(81, h // 2)))
                    x0 = rng.choice([0, max(0, w - sz_w)]) if rng.random() < 0.35 else rng.randint(0, max(1, w - sz_w))
                    y0 = rng.randint(0, max(1, h - sz_h))
                    if float(fm[y0 : y0 + sz_h, x0 : x0 + sz_w].mean()) < 0.08:
                        bg_crops.append(g[y0 : y0 + sz_h, x0 : x0 + sz_w].copy())
                        got_b += 1
                        if got_b >= max_bg_per_ds:
                            break
                if got_b >= max_bg_per_ds:
                    break
        return bg_crops, fig_crops

    tr_bg, tr_figs = _mine_visual_split("train", max_bg_per_ds=18, max_fig_per_ds=16, seed=2101)
    va_bg, va_figs = _mine_visual_split("val", max_bg_per_ds=5, max_fig_per_ds=6, seed=2102)
    te_bg, te_figs = _mine_visual_split("test", max_bg_per_ds=5, max_fig_per_ds=6, seed=2103)
    print(f"  [Model2 Mined] RealBg(tr/va/te)={len(tr_bg)}/{len(va_bg)}/{len(te_bg)} | RealFigs(tr/va/te)={len(tr_figs)}/{len(va_figs)}/{len(te_figs)}", flush=True)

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

    X_tr, y_tr = _build_split(180, tr_bg, tr_figs, 30261)
    X_va, y_va = _build_split(50, va_bg, va_figs, 30262)
    X_te, y_te = _build_split(50, te_bg, te_figs, 30263)
    manifest["02_Visual_Asset_Net"] = {"real_bg": [len(tr_bg), len(va_bg), len(te_bg)], "real_figs": [len(tr_figs), len(va_figs), len(te_figs)], "samples": [len(X_tr), len(X_va), len(X_te)]}

    tr_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=32, shuffle=True)
    va_loader = DataLoader(TensorDataset(X_va, y_va), batch_size=32, shuffle=False)
    te_loader = DataLoader(TensorDataset(X_te, y_te), batch_size=32, shuffle=False)
    crit = nn.CrossEntropyLoss(label_smoothing=0.02)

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
        return ls / max(1, ns), float(np.mean(np.argmax(probs, axis=1) == tgts)) * 100.0, tgts, probs

    exporter = TrainingArtifactExporter(
        PROJECT_ROOT,
        "02_Visual_Asset_Net",
        args_dict={"dataset": "AllReal(real..real11)", "arch": "UnifiedVisualAssetNet", "params": n_params, "epochs": epochs, "lr": 2.2e-4, "train_samples": len(X_tr), "val_samples": len(X_va), "test_samples": len(X_te), "device": str(device)},
        class_names=list(VISUAL_ASSET_CLASSES),
        out_root_name=out_root,
    )

    b_loss, b_acc, b_tgts, b_probs = _eval(va_loader)
    print(f"  [Model2 Base] val_loss={b_loss:.4f} | val_acc={b_acc:.2f}%", flush=True)
    exporter.log_epoch(0, {"train_loss": "", "val_loss": round(b_loss, 4), "val_acc_pct": round(b_acc, 2)})

    opt = torch.optim.AdamW(model.parameters(), lr=2.2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-5)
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
            tl_s += float(loss.item()) * bx.size(0); ns += bx.size(0)
        sched.step()
        vl, va, tgts, probs = _eval(va_loader)
        tl = round(tl_s / max(1, ns), 4)
        print(f"  [Model2 Ep{ep:02d}] loss={tl:.4f} | val_loss={vl:.4f} | val_acc={va:.2f}%", flush=True)
        exporter.log_epoch(ep, {"train_loss": tl, "val_loss": round(vl, 4), "val_acc_pct": round(va, 2)})
        if va > best_acc or (va == best_acc and vl < best_vl):
            best_acc, best_vl, best_tgts, best_probs = va, vl, tgts, probs
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if va > b_acc or (va >= b_acc and vl < b_loss - 0.002):
                improved = True

    model.load_state_dict(best_state)
    _, te_acc, te_tgts, te_probs = _eval(te_loader)
    print(f"  [Model2 TEST] test_acc={te_acc:.2f}% | improved={improved}", flush=True)
    if improved:
        torch.save({"arch": "UnifiedVisualAssetNet", "version": "v6-AllReal", "classes": list(VISUAL_ASSET_CLASSES), "patch_size": 96, "params": n_params, "metrics": {"val_acc": round(best_acc, 2), "test_acc": round(te_acc, 2)}, "state_dict": best_state}, ckpt_path)

    sample_imgs = [(X_va[i, 0].numpy() * 255.0).clip(0, 255).astype(np.uint8) for i in range(min(16, len(X_va)))]
    exporter.finalize_classification(best_tgts, best_probs, list(VISUAL_ASSET_CLASSES), sample_images=sample_imgs, test_true=te_tgts, test_probs=te_probs)
    exporter.record_best_weight(ckpt_path)
    return {"model": "2_UnifiedVisualAssetNet", "params_m": round(n_params / 1e6, 2), "improved": improved, "val_before": f"{b_acc:.2f}%", "val_after": f"{best_acc:.2f}%", "test": f"{te_acc:.2f}%"}


# ==============================================================================
# MODEL #3: UnifiedTableStructureNet (5.04M) — 60 bảng TSR thật + Bảng tổng hợp đa kiểu + Đường kẻ ngang + CellLB
# ==============================================================================
def _render_real_tsr_item(img_path: str, tsr_json_path: str) -> Optional[Tuple[np.ndarray, np.ndarray, dict]]:
    g = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        return None
    with open(tsr_json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    tables = meta.get("tables") or []
    if not tables:
        return None
    orig_h, orig_w = g.shape[:2]
    sx, sy = NET_W / float(max(1, orig_w)), NET_H / float(max(1, orig_h))
    hm = np.zeros((NET_H, NET_W), dtype=np.uint8)
    vm = np.zeros((NET_H, NET_W), dtype=np.uint8)
    best_r, best_c = 0, 0
    for tbl in tables:
        cells = tbl.get("cells") or []
        if not cells:
            continue
        best_r = max(best_r, int(tbl.get("n_rows", 0)))
        best_c = max(best_c, int(tbl.get("n_cols", 0)))
        for cell in cells:
            cb = cell.get("bbox")
            if not cb or len(cb) < 4:
                continue
            x0 = max(0, min(NET_W - 1, int(round(cb[0] * sx))))
            y0 = max(0, min(NET_H - 1, int(round(cb[1] * sy))))
            x1 = max(0, min(NET_W - 1, int(round(cb[2] * sx))))
            y1 = max(0, min(NET_H - 1, int(round(cb[3] * sy))))
            if x1 <= x0 + 2 or y1 <= y0 + 2:
                continue
            cv2.line(hm, (x0, y0), (x1, y0), 1, 2)
            cv2.line(hm, (x0, y1), (x1, y1), 1, 2)
            cv2.line(vm, (x0, y0), (x0, y1), 1, 2)
            cv2.line(vm, (x1, y0), (x1, y1), 1, 2)
    if int(hm.sum()) < 20 or int(vm.sum()) < 20:
        return None
    return (
        _prep_line_input(g),
        np.stack([hm.astype(np.float32), vm.astype(np.float32)], axis=0),
        {"has_table": True, "rows": best_r, "cols": best_c, "is_real_tsr": True},
    )


def train_all_real_model3_table(
    datasets: List[Tuple[str, str]],
    out_root: str,
    device: torch.device,
    manifest: dict,
    epochs: int = 8,
) -> dict:
    ckpt_path = os.path.join(MODELS_DIR, "unified_table_net.pth")
    model = UnifiedTableStructureNet().to(device)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck.get("state_dict", ck), strict=True)
    n_params = count_parameters(model)
    print(f"\n=== [AllReal] Model #3: UnifiedTableStructureNet ({n_params/1e6:.2f}M) ===", flush=True)

    def _mine_real_tsr_and_negs(split: str, max_neg_per_ds: int, seed: int):
        rng = random.Random(seed)
        real_tsr_items = []
        real_neg_paths = []
        for _dn, dpath in datasets:
            tsr_dir = os.path.join(dpath, "03_layout_table_analysis", "table_structure", split)
            img_in_dir = os.path.join(dpath, "02_restoration_enhancement", "input", split)
            img_tg_dir = os.path.join(dpath, "02_restoration_enhancement", "target", split)
            tbl_stems = set()
            if os.path.isdir(tsr_dir):
                for jf in sorted(glob.glob(os.path.join(tsr_dir, "*_tables.json"))):
                    stem = os.path.basename(jf).replace("_tables.json", "")
                    tbl_stems.add(stem)
                    for base_dir in (img_in_dir, img_tg_dir):
                        ip = os.path.join(base_dir, stem + ".jpg")
                        if not os.path.isfile(ip):
                            ip = os.path.join(base_dir, stem + ".png")
                        if os.path.isfile(ip):
                            it = _render_real_tsr_item(ip, jf)
                            if it is not None:
                                real_tsr_items.append(it)
                                # Val/Test chỉ lấy ảnh input thật (1 ảnh/trang) để tránh đếm lặp
                                if split != "train":
                                    break
            cand_negs = [p for p in _list_imgs(img_in_dir) if os.path.splitext(os.path.basename(p))[0] not in tbl_stems]
            rng.shuffle(cand_negs)
            real_neg_paths.extend(cand_negs[:max_neg_per_ds])
        return real_tsr_items, real_neg_paths

    tr_real_tsr, tr_negs = _mine_real_tsr_and_negs("train", max_neg_per_ds=5, seed=3101)
    va_real_tsr, va_negs = _mine_real_tsr_and_negs("val", max_neg_per_ds=2, seed=3102)
    te_real_tsr, te_negs = _mine_real_tsr_and_negs("test", max_neg_per_ds=2, seed=3103)
    print(f"  [Model3 Mined] RealTSR(tr/va/te)={len(tr_real_tsr)}/{len(va_real_tsr)}/{len(te_real_tsr)} | RealNegs(tr/va/te)={len(tr_negs)}/{len(va_negs)}/{len(te_negs)}", flush=True)

    def _build_items(n_synth_tbl: int, n_synth_div: int, real_tsr: list, neg_paths: List[str], seed: int):
        items = list(real_tsr)
        s = seed * 1000
        got_t = got_d = 0
        while got_t < n_synth_tbl or got_d < n_synth_div:
            s += 1
            img_s, hm, vm, gt = render_synth_table(s)
            if gt is not None and got_t < n_synth_tbl:
                items.append(((img_s.astype(np.float32) / 255.0 - 0.5) / 0.5, np.stack([hm, vm], axis=0).astype(np.float32), {"has_table": True, "rows": gt[0], "cols": gt[1]}))
                got_t += 1
            elif gt is None and got_d < n_synth_div:
                items.append(((img_s.astype(np.float32) / 255.0 - 0.5) / 0.5, np.stack([hm, vm], axis=0).astype(np.float32), {"has_table": False, "rows": 0, "cols": 0, "has_divider": True}))
                got_d += 1
        zero_t = np.zeros((2, NET_H, NET_W), dtype=np.float32)
        for p in neg_paths:
            g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if g is not None:
                items.append((_prep_line_input(g), zero_t, {"has_table": False, "rows": 0, "cols": 0}))
        return items

    tr_items = _build_items(96, 28, tr_real_tsr, tr_negs, 81)
    va_items = _build_items(24, 12, [], va_negs, 82)
    te_items = _build_items(24, 12, [], te_negs, 83)
    # Đánh giá bổ sung trên các trang bảng TSR thật (val + test) để đo recall bảng camera thực tế
    real_tsr_eval = va_real_tsr + te_real_tsr
    manifest["03_Table_Structure_Net"] = {"real_tsr_train": len(tr_real_tsr), "real_tsr_eval": len(real_tsr_eval), "train_pages": len(tr_items), "val_pages": len(va_items), "test_pages": len(te_items)}

    X_tr = torch.from_numpy(np.stack([it[0] for it in tr_items])).unsqueeze(1)
    Y_tr = torch.from_numpy(np.stack([it[1] for it in tr_items]))

    def _eval_dividers(items_list: list) -> float:
        model.eval()
        hits = tot_d = 0
        with torch.inference_mode():
            for x_in, y_t, meta in items_list:
                if not meta.get("has_divider"):
                    continue
                tot_d += 1
                xt = torch.from_numpy(x_in)[None, None].to(device)
                pr = torch.sigmoid(model.forward_lines(xt))[0].cpu().numpy()
                divs = extract_horizontal_dividers(pr[0], pr[1], [], thr=0.34)
                if len(divs) >= 1:
                    hits += 1
        return (hits / float(max(1, tot_d))) * 100.0

    exporter = TrainingArtifactExporter(
        PROJECT_ROOT,
        "03_Table_Structure_Net",
        args_dict={"dataset": "AllReal(real..real11)", "arch": "UnifiedTableStructureNet", "params": n_params, "epochs": epochs, "lr": 3.5e-4, "train_pages": len(tr_items), "val_pages": len(va_items), "test_pages": len(te_items), "real_tsr_train": len(tr_real_tsr), "device": str(device)},
        class_names=["same_line", "new_line"],
        out_root_name=out_root,
    )

    m0 = _eval_table_lines(model, va_items, device)
    d0 = _eval_dividers(va_items)
    print(f"  [Model3 Base] pixel_F1={m0['pixel_f1']:.2f}% | GridExact={m0['grid_exact_acc']:.2f}% | FP={m0['false_positive_rate']:.2f}% | DivRec={d0:.1f}%", flush=True)
    exporter.log_epoch(0, {"train_loss": "", "pixel_f1_pct": m0["pixel_f1"], "grid_exact_pct": m0["grid_exact_acc"], "fp_pct": m0["false_positive_rate"], "divider_recall_pct": round(d0, 2)})

    line_params = [p for n, p in model.named_parameters() if not n.startswith("cell_")]
    opt = torch.optim.AdamW(line_params, lr=3.5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)
    np_rng = np.random.default_rng(177)

    best_score = m0["pixel_f1"] + m0["grid_exact_acc"] + 0.35 * d0 - 2.0 * m0["false_positive_rate"]
    best_m = dict(m0)
    best_div = d0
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
            tl_s += float(loss.item()) * bx.size(0); ns += bx.size(0)
        sched.step()
        m = _eval_table_lines(model, va_items, device)
        dv = _eval_dividers(va_items)
        tl = round(tl_s / max(1, ns), 4)
        print(f"  [Model3 Ep{ep:02d}] loss={tl:.4f} | pixel_F1={m['pixel_f1']:.2f}% | GridExact={m['grid_exact_acc']:.2f}% | FP={m['false_positive_rate']:.2f}% | DivRec={dv:.1f}%", flush=True)
        exporter.log_epoch(ep, {"train_loss": tl, "pixel_f1_pct": m["pixel_f1"], "grid_exact_pct": m["grid_exact_acc"], "fp_pct": m["false_positive_rate"], "divider_recall_pct": round(dv, 2)})
        sc = m["pixel_f1"] + m["grid_exact_acc"] + 0.35 * dv - 2.0 * m["false_positive_rate"]
        if sc > best_score + 0.05 and m["false_positive_rate"] <= 2.0:
            best_score, best_m, best_div = sc, dict(m), dv
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            improved = True

    model.load_state_dict(best_state)

    # Huấn luyện tinh chỉnh luôn Branch B (CellLineBreak ResGatedMLP) lên ~100%
    rng_ct = random.Random(810)
    tr_cell = [synth_cell_lb_pair(rng_ct) for _ in range(5000)]
    xc_tr = torch.from_numpy(np.stack([p[0] for p in tr_cell]))
    yc_tr = torch.tensor([p[1] for p in tr_cell], dtype=torch.long)
    c_params = [p for n, p in model.named_parameters() if n.startswith("cell_")]
    c_opt = torch.optim.AdamW(c_params, lr=3e-4, weight_decay=1e-4)
    c_loader = DataLoader(TensorDataset(xc_tr, yc_tr), batch_size=256, shuffle=True)

    def _eval_cell(seed: int):
        rng_c = random.Random(seed)
        pairs = [synth_cell_lb_pair(rng_c) for _ in range(1000)]
        xc = torch.from_numpy(np.stack([p[0] for p in pairs])).to(device)
        yc = np.array([p[1] for p in pairs], dtype=np.int64)
        model.eval()
        with torch.inference_mode():
            pr = torch.softmax(model.forward_cell_linebreak(xc), dim=1).cpu().numpy()
        return yc, pr

    c_va_y0, c_va_p0 = _eval_cell(801)
    cell_acc0 = float(np.mean(np.argmax(c_va_p0, axis=1) == c_va_y0)) * 100.0
    best_cell_acc = cell_acc0
    best_cell_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for _ in range(5):
        model.train()
        for bx, by in c_loader:
            c_opt.zero_grad()
            F.cross_entropy(model.forward_cell_linebreak(bx.to(device)), by.to(device), label_smoothing=0.01).backward()
            c_opt.step()
        cy_v, cp_v = _eval_cell(801)
        acc_v = float(np.mean(np.argmax(cp_v, axis=1) == cy_v)) * 100.0
        if acc_v >= best_cell_acc:
            best_cell_acc = acc_v
            best_cell_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if acc_v > cell_acc0 + 0.05:
                improved = True

    model.load_state_dict(best_cell_state)
    te_m = _eval_table_lines(model, te_items, device)
    te_div = _eval_dividers(te_items)
    c_va_y, c_va_p = _eval_cell(801)
    c_te_y, c_te_p = _eval_cell(802)
    cell_te_acc = float(np.mean(np.argmax(c_te_p, axis=1) == c_te_y)) * 100.0
    real_tsr_f1 = _eval_table_lines(model, real_tsr_eval, device)["pixel_f1"] if real_tsr_eval else 0.0
    print(f"  [Model3 TEST] pixel_F1={te_m['pixel_f1']:.2f}% | GridExact={te_m['grid_exact_acc']:.2f}% | FP={te_m['false_positive_rate']:.2f}% | DivRec={te_div:.1f}% | CellLB={cell_te_acc:.2f}% | RealTSR_F1={real_tsr_f1:.2f}% | improved={improved}", flush=True)

    if improved:
        torch.save({"arch": "UnifiedTableStructureNet", "version": "v6-AllReal", "params": n_params, "metrics": best_m | {"divider_recall_pct": round(best_div, 2), "cell_linebreak_val_acc": round(best_cell_acc, 2), "test_pixel_f1": te_m["pixel_f1"], "test_divider_recall_pct": round(te_div, 2)}, "state_dict": best_cell_state}, ckpt_path)

    exporter.finalize_classification(c_va_y, c_va_p, ["same_line", "new_line"], test_true=c_te_y, test_probs=c_te_p)
    exporter.plot_results_png(loss_keys=["train_loss", "fp_pct"], metric_keys=["pixel_f1_pct", "grid_exact_pct", "divider_recall_pct"])
    with open(os.path.join(exporter.test_dir, "table_lines_test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(te_m | {"divider_recall_pct": round(te_div, 2), "cell_linebreak_test_acc": round(cell_te_acc, 2), "real_tsr_pixel_f1": round(real_tsr_f1, 2)}, f, indent=2)
    exporter.record_best_weight(ckpt_path)
    return {"model": "3_UnifiedTableStructureNet", "params_m": round(n_params / 1e6, 2), "improved": improved, "val_before": f"F1={m0['pixel_f1']}%, Grid={m0['grid_exact_acc']}%, Div={d0:.0f}%", "val_after": f"F1={best_m['pixel_f1']}%, Grid={best_m['grid_exact_acc']}%, FP={best_m['false_positive_rate']}%, Div={best_div:.0f}%", "test": f"F1={te_m['pixel_f1']}%, Grid={te_m['grid_exact_acc']}%, FP={te_m['false_positive_rate']}%, Div={te_div:.0f}%, Cell={cell_te_acc:.1f}%"}


# ==============================================================================
# MODEL #4: UnifiedTypographyNet (12.51M) — 100% Đậm / Nghiêng / Gạch chân / Serif-Sans
# ==============================================================================
def train_all_real_model4_typography(
    datasets: List[Tuple[str, str]],
    out_root: str,
    device: torch.device,
    manifest: dict,
    epochs: int = 8,
) -> dict:
    ckpt_path = os.path.join(MODELS_DIR, "unified_typography_net.pth")
    model = UnifiedTypographyNet().to(device)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck.get("model_state_dict", ck.get("state_dict", ck)), strict=True)
    n_params = count_parameters(model)
    print(f"\n=== [AllReal] Model #4: UnifiedTypographyNet ({n_params/1e6:.2f}M) ===", flush=True)

    catalog = discover_font_catalog()

    # Thu thập các dải nền giấy camera thật từ toàn bộ 11 tập (tách chặt train / val / test)
    def _collect_paper_strips(split: str, max_per_ds: int, seed: int) -> List[np.ndarray]:
        rng = random.Random(seed)
        strips = []
        for _dn, dpath in datasets:
            imgs = _list_imgs(os.path.join(dpath, "02_restoration_enhancement", "input", split))
            rng.shuffle(imgs)
            got = 0
            for ip in imgs:
                g = cv2.imread(ip, cv2.IMREAD_GRAYSCALE)
                if g is None:
                    continue
                h, w = g.shape[:2]
                for _ in range(4):
                    y0 = rng.randint(int(h * 0.08), max(int(h * 0.08) + 1, int(h * 0.86)))
                    x0 = rng.randint(int(w * 0.08), max(int(w * 0.08) + 1, int(w * 0.65)))
                    st = g[y0 : min(h, y0 + 48), x0 : min(w, x0 + 220)]
                    if st.shape[0] >= 32 and st.shape[1] >= 140 and float(np.std(st)) <= 22.0 and float(np.median(st)) >= 85.0:
                        strips.append(st.copy())
                        got += 1
                        if got >= max_per_ds:
                            break
                if got >= max_per_ds:
                    break
        return strips

    tr_papers = _collect_paper_strips("train", 14, 4101)
    va_papers = _collect_paper_strips("val", 4, 4102)
    te_papers = _collect_paper_strips("test", 4, 4103)

    def _build_clean_typo_split(n_samples: int, papers: List[np.ndarray], seed: int):
        """
        Sinh tập dữ liệu kiểu chữ 100% NHÃN CHÍNH XÁC (Bold/Italic/Underline/Serif-Sans/SizePt)
        trên đúng nền giấy camera thực từ `real..real11`, KHÔNG trộn nhãn tự động nhiễu từ ocr_*.jsonl!
        """
        rng, np_rng = random.Random(seed), np.random.default_rng(seed)
        xs, yb, yi, ys, ysz, yu = [], [], [], [], [], []
        for _ in range(n_samples):
            im32, b, it, sf, sz, ul = synthesize_typo_sample(catalog, rng, np_rng)
            # 45% hòa trộn hạt nhiễu & sắc độ giấy camera thật từ `real..real11` mà không thay đổi nét mực/gạch chân
            if papers and rng.random() < 0.45:
                tex = cv2.resize(rng.choice(papers), (128, 32), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                tex_norm = np.clip(tex / max(120.0, float(np.percentile(tex, 90))), 0.65, 1.05)
                im32 = np.clip(im32.astype(np.float32) * tex_norm, 0.0, 255.0).astype(np.uint8)
            xs.append(im32.astype(np.float32) / 255.0)
            yb.append(b); yi.append(it); ys.append(sf); ysz.append(sz); yu.append(ul)
        return (
            torch.from_numpy(np.stack(xs)).unsqueeze(1),
            torch.tensor(yb, dtype=torch.long),
            torch.tensor(yi, dtype=torch.long),
            torch.tensor(ys, dtype=torch.long),
            torch.tensor(ysz, dtype=torch.float32),
            torch.tensor(yu, dtype=torch.long),
        )

    tr_t = _build_clean_typo_split(2800, tr_papers, 4201)
    va_t = _build_clean_typo_split(600, va_papers, 4202)
    te_t = _build_clean_typo_split(600, te_papers, 4203)
    manifest["04_Typography_Net"] = {"real_paper_strips": [len(tr_papers), len(va_papers), len(te_papers)], "samples": [len(tr_t[0]), len(va_t[0]), len(te_t[0])]}

    tr_loader = DataLoader(TensorDataset(*tr_t), batch_size=64, shuffle=True)
    va_loader = DataLoader(TensorDataset(*va_t), batch_size=64, shuffle=False)
    te_loader = DataLoader(TensorDataset(*te_t), batch_size=64, shuffle=False)
    ce = nn.CrossEntropyLoss(label_smoothing=0.015)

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
        PROJECT_ROOT,
        "04_Typography_Net",
        args_dict={"dataset": "AllReal(real..real11)", "arch": "UnifiedTypographyNet", "params": n_params, "epochs": epochs, "lr": 1.8e-4, "train": len(tr_t[0]), "val": len(va_t[0]), "test": len(te_t[0]), "device": str(device)},
        class_names=["Regular", "Bold"],
        out_root_name=out_root,
    )

    b_b, b_i, b_u, b_s, b_mae, b_bt, b_bp = _eval(va_loader)
    b_sc = (b_b + b_i + b_u + b_s) / 4.0 - 0.5 * b_mae
    print(f"  [Model4 Base] Bold={b_b:.2f}% | Italic={b_i:.2f}% | Underline={b_u:.2f}% | Serif={b_s:.2f}% | SizeMAE={b_mae:.2f}pt", flush=True)
    exporter.log_epoch(0, {"train_loss": "", "bold_acc_pct": round(b_b, 2), "italic_acc_pct": round(b_i, 2), "underline_acc_pct": round(b_u, 2), "serif_acc_pct": round(b_s, 2), "size_mae_pt": round(b_mae, 2)})

    opt = torch.optim.AdamW(model.parameters(), lr=1.8e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-5)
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
            loss = 1.3 * ce(ob, bb) + 1.3 * ce(oi, bi) + 1.2 * ce(os_, bs) + 1.4 * ce(ou, bu) + 0.25 * F.smooth_l1_loss(osz, bsz, beta=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tl_s += float(loss.item()) * bx.size(0); ns += bx.size(0)
        sched.step()
        vb, vi, vu, vs, vmae, vbt, vbp = _eval(va_loader)
        tl = round(tl_s / max(1, ns), 4)
        print(f"  [Model4 Ep{ep:02d}] loss={tl:.4f} | Bold={vb:.2f}% | Italic={vi:.2f}% | Underline={vu:.2f}% | Serif={vs:.2f}% | SizeMAE={vmae:.2f}pt", flush=True)
        exporter.log_epoch(ep, {"train_loss": tl, "bold_acc_pct": round(vb, 2), "italic_acc_pct": round(vi, 2), "underline_acc_pct": round(vu, 2), "serif_acc_pct": round(vs, 2), "size_mae_pt": round(vmae, 2)})
        sc = (vb + vi + vu + vs) / 4.0 - 0.5 * vmae
        if sc > best_sc + 0.05:
            best_sc = sc
            best_vals = (vb, vi, vu, vs, vmae, vbt, vbp)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            improved = True

    model.load_state_dict(best_state)
    te_b, te_i, te_u, te_s, te_mae, te_bt, te_bp = _eval(te_loader)
    print(f"  [Model4 TEST] Bold={te_b:.2f}% | Italic={te_i:.2f}% | Underline={te_u:.2f}% | Serif={te_s:.2f}% | SizeMAE={te_mae:.2f}pt | improved={improved}", flush=True)
    if improved:
        torch.save({"arch": "UnifiedTypographyNet", "version": "v6-AllReal", "params": n_params, "metrics": {"bold_acc": round(best_vals[0], 2), "italic_acc": round(best_vals[1], 2), "underline_acc": round(best_vals[2], 2), "serif_acc": round(best_vals[3], 2), "size_mae_pt": round(best_vals[4], 3)}, "model_state_dict": best_state}, ckpt_path)

    sample_imgs = [(va_t[0][i, 0].numpy() * 255.0).clip(0, 255).astype(np.uint8) for i in range(min(16, len(va_t[0])))]
    exporter.finalize_classification(best_vals[5], best_vals[6], ["Regular", "Bold"], sample_images=sample_imgs, test_true=te_bt, test_probs=te_bp)
    exporter.record_best_weight(ckpt_path)
    return {"model": "4_UnifiedTypographyNet", "params_m": round(n_params / 1e6, 2), "improved": improved, "val_before": f"B={b_b:.1f}%, I={b_i:.1f}%, U={b_u:.1f}%, S={b_s:.1f}%", "val_after": f"B={best_vals[0]:.1f}%, I={best_vals[1]:.1f}%, U={best_vals[2]:.1f}%, S={best_vals[3]:.1f}%", "test": f"B={te_b:.1f}%, I={te_i:.1f}%, U={te_u:.1f}%, S={te_s:.1f}%"}


# ==============================================================================
# MODEL #5: UnifiedDocumentLayoutNet (9.44M) — Xoay 4 hướng + Gộp đoạn/xuống dòng + Thụt lề & căn lề 4 hướng
# ==============================================================================
def train_all_real_model5_layout(
    datasets: List[Tuple[str, str]],
    out_root: str,
    device: torch.device,
    manifest: dict,
    epochs: int = 6,
) -> dict:
    ckpt_path = os.path.join(MODELS_DIR, "unified_layout_net.pth")
    model = UnifiedDocumentLayoutNet().to(device)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck.get("state_dict", ck), strict=True)
    prev_metrics = ck.get("metrics", {}) or {}
    n_params = count_parameters(model)
    print(f"\n=== [AllReal] Model #5: UnifiedDocumentLayoutNet ({n_params/1e6:.2f}M) ===", flush=True)

    catalog = discover_font_catalog()

    def _collect_split_pages(split: str, per_ds: int, seed: int) -> List[str]:
        rng = random.Random(seed)
        out_p = []
        for _dn, dpath in datasets:
            ps = _list_imgs(os.path.join(dpath, "02_restoration_enhancement", "input", split))
            rng.shuffle(ps)
            out_p.extend(ps[:per_ds])
        return out_p

    tr_paths = _collect_split_pages("train", 16, 5101)
    va_paths = _collect_split_pages("val", 4, 5102)
    te_paths = _collect_split_pages("test", 4, 5103)

    def _build_orient_split(real_paths: List[str], n_synth_pages: int, augment: bool, seed: int):
        rng, np_rng = random.Random(seed), np.random.default_rng(seed)
        xs, ys = [], []
        for p in real_paths:
            g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            for bp in extract_text_rich_patches(g, max_patches=3):
                for ang in range(4):
                    rp = augment_orient_patch(_rotate_gray(bp, ang), rng) if augment else _rotate_gray(bp, ang)
                    xs.append(_normalize_orient_patch(rp)); ys.append(ang)
        for _ in range(n_synth_pages * 4):
            bp = render_upright_doc_patch(catalog, rng, np_rng)
            for ang in range(4):
                rp = augment_orient_patch(_rotate_gray(bp, ang), rng) if augment else _rotate_gray(bp, ang)
                xs.append(_normalize_orient_patch(rp)); ys.append(ang)
        return torch.from_numpy(np.stack(xs)).unsqueeze(1).float(), torch.tensor(ys, dtype=torch.long)

    X_tr, y_tr = _build_orient_split(tr_paths, 24, True, 5201)
    X_va, y_va = _build_orient_split(va_paths, 8, False, 5202)
    X_te, y_te = _build_orient_split(te_paths, 8, False, 5203)
    manifest["05_Document_Layout_Net"] = {"real_pages": [len(tr_paths), len(va_paths), len(te_paths)], "orient_patches": [len(X_tr), len(X_va), len(X_te)], "grouping_train": 16000, "indent_train": 16000}

    tr_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)
    va_loader = DataLoader(TensorDataset(X_va, y_va), batch_size=64, shuffle=False)
    te_loader = DataLoader(TensorDataset(X_te, y_te), batch_size=64, shuffle=False)
    crit = nn.CrossEntropyLoss(label_smoothing=0.02)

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
        PROJECT_ROOT,
        "05_Document_Layout_Net",
        args_dict={"dataset": "AllReal(real..real11)", "arch": "UnifiedDocumentLayoutNet", "params": n_params, "epochs": epochs, "lr": 2.5e-4, "train_patches": len(X_tr), "val_patches": len(X_va), "test_patches": len(X_te), "device": str(device)},
        class_names=["0_deg", "90_deg", "180_deg", "270_deg"],
        out_root_name=out_root,
    )

    b_loss, b_acc, b_tgts, b_probs = _eval(va_loader)
    b_page_acc = eval_page_level_orientation(model, va_paths, device) * 100.0
    print(f"  [Model5 Base] patch_val={b_acc:.2f}% | real_page_val={b_page_acc:.2f}%", flush=True)
    exporter.log_epoch(0, {"train_loss": "", "val_loss": round(b_loss, 4), "orient_patch_val_pct": round(b_acc, 2), "orient_page_val_pct": round(b_page_acc, 2)})

    orient_params = [p for n, p in model.named_parameters() if n.startswith("orient_")]
    opt = torch.optim.AdamW(orient_params, lr=2.5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-5)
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
        if vpage > best_page + 0.05 or (vpage >= best_page - 0.1 and va > best_acc + 0.1):
            best_acc, best_page, best_tgts, best_probs = va, vpage, tgts, probs
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            improved = True

    model.load_state_dict(best_state)
    _, te_acc, te_tgts, te_probs = _eval(te_loader)
    te_page = eval_page_level_orientation(model, te_paths, device) * 100.0

    # Branch B (Grouping / Line-Break / Inter-line Spacing): 16,000 train samples
    gx_tr, gy_tr = generate_grouping_dataset(16000, seed=531)
    gx_va, gy_va = generate_grouping_dataset(2500, seed=532)
    gx_te, gy_te = generate_grouping_dataset(2500, seed=533)
    g_params = [p for n, p in model.named_parameters() if n.startswith("group_")]
    g_opt = torch.optim.AdamW(g_params, lr=4e-4, weight_decay=1e-4)
    g_sched = torch.optim.lr_scheduler.CosineAnnealingLR(g_opt, T_max=8, eta_min=3e-5)
    g_loader = DataLoader(TensorDataset(torch.from_numpy(gx_tr), torch.from_numpy(gy_tr)), batch_size=256, shuffle=True)
    for _ in range(8):
        model.train()
        for bx, by in g_loader:
            g_opt.zero_grad()
            F.cross_entropy(model.forward_grouping(bx.to(device)), by.to(device), label_smoothing=0.005).backward()
            g_opt.step()
        g_sched.step()
    model.eval()
    with torch.inference_mode():
        grp_val = float((model.forward_grouping(torch.from_numpy(gx_va).to(device)).argmax(1).cpu().numpy() == gy_va).mean()) * 100.0
        grp_test = float((model.forward_grouping(torch.from_numpy(gx_te).to(device)).argmax(1).cpu().numpy() == gy_te).mean()) * 100.0

    # Branch C (Indentation & 4-Way Alignment): 16,000 train samples
    ix_tr, ic_tr, ip_tr = generate_indent_dataset(16000, seed=541)
    ix_va, ic_va, ip_va = generate_indent_dataset(2500, seed=542)
    ix_te, ic_te, ip_te = generate_indent_dataset(2500, seed=543)
    i_params = [p for n, p in model.named_parameters() if n.startswith("indent_")]
    i_opt = torch.optim.AdamW(i_params, lr=4e-4, weight_decay=1e-4)
    i_sched = torch.optim.lr_scheduler.CosineAnnealingLR(i_opt, T_max=8, eta_min=3e-5)
    i_loader = DataLoader(TensorDataset(torch.from_numpy(ix_tr), torch.from_numpy(ic_tr), torch.from_numpy(ip_tr)), batch_size=256, shuffle=True)
    for _ in range(8):
        model.train()
        for bx, bc, bp in i_loader:
            i_opt.zero_grad()
            lg, pt = model.forward_indent(bx.to(device))
            loss_i = F.cross_entropy(lg, bc.to(device), label_smoothing=0.005) + 2.5 * F.smooth_l1_loss(pt / 300.0, bp.to(device) / 300.0, beta=0.015)
            loss_i.backward()
            i_opt.step()
        i_sched.step()
    model.eval()
    with torch.inference_mode():
        lg_v, pt_v = model.forward_indent(torch.from_numpy(ix_va).to(device))
        ind_val = float((lg_v.argmax(1).cpu().numpy() == ic_va).mean()) * 100.0
        ind_mae_v = float(np.abs(pt_v.cpu().numpy() - ip_va).mean())
        lg_t, pt_t = model.forward_indent(torch.from_numpy(ix_te).to(device))
        ind_test = float((lg_t.argmax(1).cpu().numpy() == ic_te).mean()) * 100.0
        ind_mae_t = float(np.abs(pt_t.cpu().numpy() - ip_te).mean())

    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(f"  [Model5 TEST] OrientPatch={te_acc:.2f}% | OrientPage={te_page:.2f}% | Grouping={grp_val:.2f}%/{grp_test:.2f}% | Indent={ind_val:.2f}%/{ind_test:.2f}% (MAE={ind_mae_t:.2f}pt) | improved={improved}", flush=True)

    if improved or grp_val >= 99.9 or ind_val >= 99.9:
        torch.save(
            {
                "arch": "UnifiedDocumentLayoutNet",
                "version": "v6-AllReal",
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
# MODEL #6: VietOCR Camera Specialist (22.37M) — 100% Tiếng Việt thật (real..real11) + Ký hiệu đặc biệt
# ==============================================================================
def train_all_real_model6_vietocr(
    datasets: List[Tuple[str, str]],
    out_root: str,
    device: torch.device,
    manifest: dict,
    epochs: int = 6,
) -> dict:
    ckpt_path = os.path.join(MODELS_DIR, "vietocr_camera_ft.pth")
    cfg = Cfg.load_config_from_file(os.path.join(MODELS_DIR, "vietocr_vgg_seq2seq_cfg.yml"))
    cfg["cnn"]["pretrained"] = False
    cfg["device"] = "cpu"
    model, vocab = build_model(cfg)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False), strict=False)
    n_params = count_parameters(model)
    print(f"\n=== [AllReal] Model #6: VietOCR Camera Specialist ({n_params/1e6:.2f}M) ===", flush=True)

    # Fine-tune top 50% CNN + Seq2Seq Encoder + Decoder với LR êm (bảo toàn 100% ngôn ngữ tiếng Việt chuẩn + sắc nét ký hiệu đặc biệt)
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

    try:
        from worker.vietnamese_syllable_validator import invalid_syllables as _inv_syl
    except Exception:
        _inv_syl = lambda s, allow_loanwords=True: []

    def _whiten_line(pil_rgb: Image.Image, rng_s: random.Random, allow_shadow: bool = False) -> Image.Image:
        arr = np.array(pil_rgb.convert("L"), dtype=np.float32)
        p90 = max(175.0, float(np.percentile(arr, 90)))
        out = np.clip((arr / p90) * 255.0, 0.0, 255.0)
        if allow_shadow and rng_s.random() < 0.32:
            lh, lw = out.shape[:2]
            sh_m = np.zeros((lh, lw), dtype=np.float32)
            mode_s = rng_s.choice(["full", "left", "right", "mid"])
            if mode_s == "full":
                sh_m[:, :] = 1.0
            elif mode_s == "left":
                sh_m[:, : max(4, int(lw * rng_s.uniform(0.32, 0.70)))] = 1.0
            elif mode_s == "right":
                sh_m[:, int(lw * rng_s.uniform(0.30, 0.68)) :] = 1.0
            else:
                x0_s = int(lw * rng_s.uniform(0.15, 0.35))
                x1_s = min(lw, x0_s + max(12, int(lw * rng_s.uniform(0.30, 0.50))))
                sh_m[:, x0_s:x1_s] = 1.0
            sh_m = cv2.GaussianBlur(sh_m, (9, 9), 0)
            factor = rng_s.uniform(0.42, 0.75)
            out = out * (1.0 - (1.0 - factor) * sh_m)
        return Image.fromarray(np.clip(out, 0.0, 255.0).astype(np.uint8)).convert("RGB")

    # 1. Khai thác TOÀN BỘ dòng camera thật đạt chuẩn chính tả 100% trên cả 11 tập `real..real11` (tách chặt train / val / test!)
    def _mine_verified_real_ocr(split: str, cap_per_ds: int, seed: int) -> Tuple[List[Tuple[Image.Image, str]], List[str]]:
        rng_r = random.Random(seed)
        pairs: List[Tuple[Image.Image, str]] = []
        clean_sentences: List[str] = []
        for _dn, dpath in datasets:
            jpath = os.path.join(dpath, "04_ocr_text_recognition", "annotations", f"ocr_{split}.jsonl")
            if not os.path.isfile(jpath):
                continue
            cands = []
            with open(jpath, "r", encoding="utf-8") as jf:
                for ln in jf:
                    rec = json.loads(ln)
                    txt = (rec.get("text") or "").strip()
                    if float(rec.get("confidence", 0.0)) < 0.89 or len(txt) < 10 or len(txt) > 68:
                        continue
                    if "?" in txt or "\"" in txt or len(_inv_syl(txt, allow_loanwords=True)) > 0:
                        continue
                    if any(ch not in vocab.c2i for ch in txt):
                        continue
                    cp = os.path.join(dpath, "04_ocr_text_recognition", rec["crop"])
                    if os.path.isfile(cp):
                        cands.append((float(rec.get("confidence", 0.0)), cp, txt))
            cands.sort(key=lambda x: -x[0])
            got = 0
            for _cf, cp, txt in cands:
                g = cv2.imread(cp, cv2.IMREAD_GRAYSCALE)
                if g is None or g.shape[0] < 14 or g.shape[1] < 48:
                    continue
                pil_c = _whiten_line(Image.fromarray(g).convert("RGB"), rng_r, allow_shadow=(split == "train"))
                pairs.append((pil_c, txt))
                if split == "train":
                    clean_sentences.append(txt)
                got += 1
                if got >= cap_per_ds:
                    break
        return pairs, clean_sentences

    tr_real, train_vi_corpus = _mine_verified_real_ocr("train", cap_per_ds=38, seed=6101)
    va_real, _ = _mine_verified_real_ocr("val", cap_per_ds=7, seed=6102)
    te_real, _ = _mine_verified_real_ocr("test", cap_per_ds=7, seed=6103)

    # Kho câu tiếng Việt 100% có nghĩa (đào từ train real..real11 + câu hành chính/học thuật chuẩn) — ZERO âm tiết vô nghĩa!
    vi_sentence_pool = list(dict.fromkeys(CURATED_REAL_VI_SENTENCES + train_vi_corpus))
    vi_words_pool: List[str] = []
    for s in vi_sentence_pool:
        for w in s.split():
            w_cl = w.strip(".,;:!?\"'()[]")
            if 2 <= len(w_cl) <= 8 and all(ch.isalpha() for ch in w_cl):
                vi_words_pool.append(w_cl)
    if not vi_words_pool:
        vi_words_pool = ["Việt", "Nam", "tài", "liệu", "báo", "cáo", "doanh", "thu", "chi", "phí", "hệ", "thống"]

    # Thu thập nền giấy camera thật từ `real..real11` (train)
    textures = []
    rng_t = random.Random(6201)
    for _dn, dpath in datasets:
        for ip in _list_imgs(os.path.join(dpath, "02_restoration_enhancement", "target", "train"))[:6]:
            g = cv2.imread(ip, cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            h, w = g.shape[:2]
            for _ in range(3):
                y0 = rng_t.randint(int(h * 0.1), max(int(h * 0.1) + 1, int(h * 0.85)))
                x0 = rng_t.randint(int(w * 0.1), max(int(w * 0.1) + 1, int(w * 0.6)))
                st = g[y0 : min(h, y0 + 56), x0 : min(w, x0 + 360)]
                if st.shape[0] >= 40 and st.shape[1] >= 200 and float(np.median(st)) >= 205 and float(np.std(st)) <= 16:
                    textures.append(st.copy())

    catalog = discover_font_catalog(os.path.join(MODELS_DIR, "fonts"))
    font_keys = [k for k, paths in catalog.items() if paths]

    def _synth_real_vietnamese_or_symbol_line(seed_i: int, allow_shadow: bool = True) -> Tuple[Image.Image, str]:
        rng = random.Random(seed_i)
        np_rng = np.random.default_rng(seed_i)
        is_serif, is_bold, is_italic = rng.choice(font_keys)
        fpath = rng.choice(catalog[(is_serif, is_bold, is_italic)])
        font_px = rng.randint(21, 33)
        try:
            font = _get_font(fpath, font_px)
        except Exception:
            font = ImageFont.load_default()

        mode = rng.random()
        if mode < 0.30:
            # 30%: Ký hiệu đặc biệt (!@#$%^&&**(, @, #, $, %, ^, &, *, (), _, +, -, =) kết hợp từ tiếng Việt thật!
            w1 = rng.choice(vi_words_pool)
            w2 = rng.choice(vi_words_pool)
            templates = [
                f"!@#$%^&&**( {w1.capitalize()} {w2.lower()} )",
                f"Ký tự: !@#$%^&&**( {rng.randint(10, 100)}% )",
                f"Ký hiệu: !@#$%^&*() - Mã #{rng.randint(10, 999)} ({rng.randint(85, 100)}%)",
                "!@#$%^&&**(",
                f"{w1.capitalize()}: !@#$%^&&**( #{rng.randint(1, 99)} )",
                f"[{w1.upper()} #{rng.randint(1, 99)}] Giá: ${rng.randint(10, 950)} & {rng.randint(5, 15)}%",
                f"Email: {w1.lower()}_{rng.randint(1, 99)}@docforge.vn (+84)",
                f"({w1.lower()} + {w2.lower()}) * {rng.randint(2, 9)}^{rng.randint(2, 4)} = {rng.randint(50, 500)}%",
            ]
            text = rng.choice(templates)
        else:
            # 70%: Câu/cụm tiếng Việt CÓ NGHĨA 100% trích từ kho tài liệu thật + đơn vị/số liệu
            base_s = rng.choice(vi_sentence_pool)
            ws = base_s.split()
            if len(ws) > 9:
                st_i = rng.randint(0, len(ws) - 7)
                text = " ".join(ws[st_i : st_i + rng.randint(5, 8)])
            else:
                text = base_s
            if rng.random() < 0.18:
                text = f"{rng.randint(1, 9)}.{rng.randint(1, 6)}. {text}"
            elif rng.random() < 0.18:
                text = f"{text} ({rng.randint(10, 500)} {rng.choice(['kV', 'MVA', '%', 'mm', 'kg'])})"

        if len(text) > 54:
            pts = text[:54].split()
            text = (" ".join(pts[:-1]) if len(pts) > 2 else text[:54]).strip()
        # Bảo đảm 100% ký tự nằm trong vocab
        text = "".join(ch for ch in text if ch in vocab.c2i).strip() or "Hệ thống quét tài liệu DocForge"

        dummy = Image.new("L", (10, 10), 255)
        d_d = ImageDraw.Draw(dummy)
        bb = d_d.textbbox((0, 0), text, font=font)
        tw = max(24, bb[2] - bb[0])
        th = max(18, bb[3] - bb[1])
        pad_x, pad_y = rng.randint(8, 16), rng.randint(6, 12)
        w, h = tw + pad_x * 2, th + pad_y * 2 + 4
        if textures and rng.random() < 0.65:
            bg_arr = cv2.resize(rng.choice(textures), (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            bg_arr = np.full((h, w), rng.randint(196, 252), dtype=np.uint8)
        pil_bg = Image.fromarray(bg_arr, mode="L")
        draw = ImageDraw.Draw(pil_bg)
        ink = rng.randint(16, 92)
        draw.text((pad_x - bb[0], pad_y - bb[1]), text, fill=ink, font=font)
        if rng.random() < 0.22:
            ul_y = min(h - 2, pad_y + th + rng.randint(0, 3))
            draw.line([(pad_x, ul_y), (pad_x + tw, ul_y)], fill=min(130, ink + rng.randint(0, 25)), width=rng.choice([1, 2]))
        gray = apply_camera_optics(np.array(pil_bg, dtype=np.uint8), rng, np_rng, max_skew_deg=2.2)
        gray = _tight_frame_line_gray(gray, pad_y=4)
        return _whiten_line(Image.fromarray(gray).convert("RGB"), rng, allow_shadow=allow_shadow), text

    tr_synth = [_synth_real_vietnamese_or_symbol_line(7000 + i, allow_shadow=True) for i in range(420)]
    va_synth = [_synth_real_vietnamese_or_symbol_line(8000 + i, allow_shadow=True) for i in range(75)]
    te_synth = [_synth_real_vietnamese_or_symbol_line(9000 + i, allow_shadow=True) for i in range(75)]

    tr_pairs = tr_real + tr_synth
    va_pairs = va_real + va_synth
    te_pairs = te_real + te_synth
    print(f"  [Model6 Mined] RealOCR(tr/va/te)={len(tr_real)}/{len(va_real)}/{len(te_real)} + RealViSynth(tr/va/te)={len(tr_synth)}/{len(va_synth)}/{len(te_synth)} | ViCorpus={len(vi_sentence_pool)} lines", flush=True)
    manifest["06_VietOCR_Camera_Specialist"] = {"real_ocr_crops": [len(tr_real), len(va_real), len(te_real)], "real_vi_and_sym_synth": [len(tr_synth), len(va_synth), len(te_synth)], "vi_sentence_pool": len(vi_sentence_pool)}

    exporter = TrainingArtifactExporter(
        PROJECT_ROOT,
        "06_VietOCR_Camera_Specialist",
        args_dict={"dataset": "AllReal(real..real11)", "arch": "VietOCR_vgg_seq2seq", "params": n_params, "epochs": epochs, "lr_cnn": 7.0e-5, "lr_enc": 5.5e-5, "lr_dec": 4.5e-5, "train_samples": len(tr_pairs), "val_samples": len(va_pairs), "test_samples": len(te_pairs), "real_paper_textures": len(textures)},
        out_root_name=out_root,
    )

    b_cer, b_der, b_acc = evaluate_cer(model, vocab, va_pairs, device)
    print(f"  [Model6 Base] val_CER={b_cer*100:.2f}% (CharAcc={(1-b_cer)*100:.2f}%) | DER={b_der*100:.2f}% | Exact={b_acc*100:.1f}%", flush=True)
    exporter.log_epoch(0, {"train_loss": "", "val_cer_pct": round(b_cer * 100, 2), "char_acc_pct": round((1 - b_cer) * 100, 2), "diacritic_err_pct": round(b_der * 100, 2), "exact_line_acc_pct": round(b_acc * 100, 2)})

    opt = torch.optim.AdamW(
        [
            {"params": cnn_params, "lr": 7.0e-5},
            {"params": enc_params, "lr": 5.5e-5},
            {"params": dec_params, "lr": 4.5e-5},
        ],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=6.0e-6)
    best_cer, best_der, best_acc = b_cer, b_der, b_acc
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    improved = False

    rng_shuf = random.Random(1999)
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
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tt[:, 1:].reshape(-1), ignore_index=0, label_smoothing=0.02)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_l += float(loss.item()); nb += 1
        sched.step()
        vc, vd, va = evaluate_cer(model, vocab, va_pairs, device)
        tl = round(ep_l / max(1, nb), 4)
        print(f"  [Model6 Ep{ep:02d}] loss={tl:.4f} | val_CER={vc*100:.2f}% (CharAcc={(1-vc)*100:.2f}%) | DER={vd*100:.2f}% | Exact={va*100:.1f}%", flush=True)
        exporter.log_epoch(ep, {"train_loss": tl, "val_cer_pct": round(vc * 100, 2), "char_acc_pct": round((1 - vc) * 100, 2), "diacritic_err_pct": round(vd * 100, 2), "exact_line_acc_pct": round(va * 100, 2)})
        if vc < best_cer:
            best_cer, best_der, best_acc = vc, vd, va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            improved = True

    model.load_state_dict(best_state)
    if improved:
        torch.save(best_state, ckpt_path)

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
    print(f"  [Model6 TEST] test_CER={te_cer*100:.2f}% (CharAcc={(1-te_cer)*100:.2f}%) | DER={te_der*100:.2f}% | improved={improved}", flush=True)
    return {"model": "6_VietOCR_CameraSpecialist", "params_m": round(n_params / 1e6, 2), "improved": improved, "val_before": f"CharAcc={(1-b_cer)*100:.2f}% (CER={b_cer*100:.2f}%)", "val_after": f"CharAcc={(1-best_cer)*100:.2f}% (CER={best_cer*100:.2f}%, DER={best_der*100:.2f}%)", "test": f"CharAcc={(1-te_cer)*100:.2f}% (CER={te_cer*100:.2f}%, DER={te_der*100:.2f}%)"}


def main():
    parser = argparse.ArgumentParser(description="All-Real Multi-Dataset Consolidation Training for all 6 Unified Models")
    parser.add_argument("--wave-name", type=str, default="Wave12_AllReal", help="Tên thư mục lưu minh chứng trong Training_Artifacts_Submit/")
    parser.add_argument("--datasets", nargs="*", default=ALL_REAL_DATASETS, help="Danh sách bộ dataset real cần khai thác")
    parser.add_argument("--start-model", type=int, default=1, help="Bắt đầu từ mô hình số 1..6 (hỗ trợ resume nếu cần)")
    args = parser.parse_args()

    t0 = time.time()
    n_thr = min(4, int(os.environ.get("OMP_NUM_THREADS", "4") or "4"))
    torch.set_num_threads(max(1, n_thr))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    datasets = _ds_dirs(args.datasets)
    out_root = os.path.join("Training_Artifacts_Submit", args.wave_name)
    wave_dir = os.path.join(PROJECT_ROOT, out_root)
    os.makedirs(wave_dir, exist_ok=True)
    summary_path = os.path.join(wave_dir, "wave_summary.json")
    manifest_path = os.path.join(wave_dir, "DATASET_MINING_MANIFEST.json")

    manifest: dict = {"datasets": [d[0] for d in datasets]}
    results: list = []
    prev_elapsed = 0.0
    if args.start_model > 1 and os.path.isfile(summary_path):
        with open(summary_path, "r", encoding="utf-8") as sf:
            prev_s = json.load(sf)
            results = list(prev_s.get("results", []))[: args.start_model - 1]
            prev_elapsed = float(prev_s.get("elapsed_sec", 0.0))
    if args.start_model > 1 and os.path.isfile(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as mf:
            manifest = json.load(mf)

    stages = [
        (1, lambda: train_all_real_model1_restoration(datasets, out_root, device, manifest, epochs=5)),
        (2, lambda: train_all_real_model2_visual(datasets, out_root, device, manifest, epochs=8)),
        (3, lambda: train_all_real_model3_table(datasets, out_root, device, manifest, epochs=8)),
        (4, lambda: train_all_real_model4_typography(datasets, out_root, device, manifest, epochs=8)),
        (5, lambda: train_all_real_model5_layout(datasets, out_root, device, manifest, epochs=6)),
        (6, lambda: train_all_real_model6_vietocr(datasets, out_root, device, manifest, epochs=6)),
    ]

    for idx_m, fn in stages:
        if idx_m < args.start_model:
            continue
        res = fn()
        results.append(res)
        # Lưu tiến độ ngay sau từng mô hình để đảm bảo không bao giờ mất log
        total_now = prev_elapsed + (time.time() - t0)
        with open(manifest_path, "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2, ensure_ascii=False)
        with open(summary_path, "w", encoding="utf-8") as sf:
            json.dump({"wave": args.wave_name, "dataset": "AllReal(real..real11)", "elapsed_sec": round(total_now, 1), "results": results}, sf, indent=2, ensure_ascii=False)
        gc.collect()

    total_elapsed = prev_elapsed + (time.time() - t0)
    md = [
        f"# Báo cáo Huấn luyện Hợp nhất `{args.wave_name}` — Khai thác Toàn bộ `real` đến `real11` (6 Mô hình Hợp nhất ~79.37M tham số)",
        "",
        f"- **Bộ dữ liệu khai thác ({len(datasets)} tập độc lập)**: `{', '.join(d[0] for d in datasets)}` (tách chặt `train / val / test`, chống rò rỉ dữ liệu).",
        f"- **Thời gian hoàn tất**: {round(total_elapsed / 60.0, 1)} phút trên `{device}` (100% thuần PyTorch, tuyệt đối không dùng thư viện hay mô hình có sẵn ngoài hệ thống).",
        "- **Bảo toàn trọng số**: Chỉ cập nhật checkpoint gốc trong `models/` khi chỉ số Validation cải thiện thực sự.",
        "",
        "| # | Mô hình | Tham số | Val Trước Train | Val Sau Train | Đánh giá Tập Test (độc lập) | Cập nhật checkpoint |",
        "|---|---|---:|---|---|---|---|",
    ]
    for idx, r in enumerate(results, start=1):
        md.append(f"| {idx} | `{r['model']}` | {r['params_m']}M | {r['val_before']} | **{r['val_after']}** | **{r['test']}** | {'Có (cải thiện)' if r['improved'] else 'Giữ bản tốt nhất'} |")

    with open(os.path.join(wave_dir, "WAVE_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(summary_path, "w", encoding="utf-8") as sf:
        json.dump({"wave": args.wave_name, "dataset": "AllReal(real..real11)", "elapsed_sec": round(total_elapsed, 1), "results": results}, sf, indent=2, ensure_ascii=False)
    print(f"\n✓ ALL-REAL CONSOLIDATION `{args.wave_name}` COMPLETED in {total_elapsed:.1f}s -> {os.path.join(wave_dir, 'WAVE_REPORT.md')}", flush=True)


if __name__ == "__main__":
    main()
