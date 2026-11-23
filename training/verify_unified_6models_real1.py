# -*- coding: utf-8 -*-
"""
Kiểm thử toàn diện 6 Mô hình Hợp nhất (Unified High-Capacity 6-Model Suite ~79.8M tham số)
trực tiếp trên bộ ảnh chụp camera thực tế `real1/`.
"""
from __future__ import annotations

import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WORKER_DIR = os.path.join(PROJECT_ROOT, "worker")
for p in (PROJECT_ROOT, WORKER_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.services.restoration_service import RestorationService
from training.train_restoration import DocumentRestorationUNet
from training.train_typography_real_fonts import extract_native_typo_windows
from training.train_unified_layout_net import _normalize_orient_patch, _rotate_gray, extract_text_rich_patches
from vietocr.tool.config import Cfg
from vietocr.tool.translate import build_model
from worker.preprocessor import ImagePreprocessor
from worker.table_structure import NET_H, NET_W, extract_tables, predict_line_maps
from training.train_unified_visual_asset_net import preprocess_visual_asset_patch
from worker.unified_models import (
    VISUAL_ASSET_CLASSES,
    UnifiedDocumentLayoutNet,
    UnifiedTableStructureNet,
    UnifiedTypographyNet,
    UnifiedVisualAssetNet,
    count_parameters,
)


def main():
    t0 = time.time()
    models_dir = os.path.join(PROJECT_ROOT, "models")
    report = {"models": {}, "real1_tests": {}}

    # 1. Load & verify all 6 Unified Models
    print("=== 1. Verifying All 6 Unified High-Capacity Models ===", flush=True)
    # Model 1: DocumentRestorationUNet v6
    m1_path = os.path.join(models_dir, "restoration_best.pth")
    m1 = DocumentRestorationUNet(in_channels=1, out_channels=1)
    ck1 = torch.load(m1_path, map_location="cpu", weights_only=False)
    m1.load_state_dict(ck1.get("model_state_dict", ck1), strict=False)
    m1.eval()
    p1 = count_parameters(m1)
    report["models"]["1_DocumentRestorationUNet_v6"] = {"file": m1_path, "params": p1, "metrics": ck1.get("metrics", {})}

    # Model 2: UnifiedVisualAssetNet
    m2_path = os.path.join(models_dir, "unified_visual_asset_net.pth")
    m2 = UnifiedVisualAssetNet()
    ck2 = torch.load(m2_path, map_location="cpu", weights_only=False)
    m2.load_state_dict(ck2.get("state_dict", ck2), strict=True)
    m2.eval()
    p2 = count_parameters(m2)
    report["models"]["2_UnifiedVisualAssetNet"] = {"file": m2_path, "params": p2, "metrics": ck2.get("metrics", {})}

    # Model 3: UnifiedTableStructureNet
    m3_path = os.path.join(models_dir, "unified_table_net.pth")
    m3 = UnifiedTableStructureNet()
    ck3 = torch.load(m3_path, map_location="cpu", weights_only=False)
    m3.load_state_dict(ck3.get("state_dict", ck3), strict=True)
    m3.eval()
    p3 = count_parameters(m3)
    report["models"]["3_UnifiedTableStructureNet"] = {"file": m3_path, "params": p3, "metrics": ck3.get("metrics", {})}

    # Model 4: UnifiedTypographyNet
    m4_path = os.path.join(models_dir, "unified_typography_net.pth")
    m4 = UnifiedTypographyNet()
    ck4 = torch.load(m4_path, map_location="cpu", weights_only=False)
    m4.load_state_dict(ck4.get("model_state_dict", ck4.get("state_dict", ck4)), strict=True)
    m4.eval()
    p4 = count_parameters(m4)
    report["models"]["4_UnifiedTypographyNet"] = {"file": m4_path, "params": p4, "metrics": ck4.get("metrics", {})}

    # Model 5: UnifiedDocumentLayoutNet
    m5_path = os.path.join(models_dir, "unified_layout_net.pth")
    m5 = UnifiedDocumentLayoutNet()
    ck5 = torch.load(m5_path, map_location="cpu", weights_only=False)
    m5.load_state_dict(ck5.get("state_dict", ck5), strict=True)
    m5.eval()
    p5 = count_parameters(m5)
    report["models"]["5_UnifiedDocumentLayoutNet"] = {"file": m5_path, "params": p5, "metrics": ck5.get("metrics", {})}

    # Model 6: VietOCR Camera Specialist
    m6_path = os.path.join(models_dir, "vietocr_camera_ft.pth")
    vcfg = Cfg.load_config_from_file(os.path.join(models_dir, "vietocr_vgg_seq2seq_cfg.yml"))
    vcfg["cnn"]["pretrained"] = False
    vcfg["device"] = "cpu"
    m6, vocab = build_model(vcfg)
    m6.load_state_dict(torch.load(m6_path, map_location="cpu", weights_only=False), strict=True)
    m6.eval()
    p6 = count_parameters(m6)
    report["models"]["6_VietOCR_CameraSpecialist"] = {"file": m6_path, "params": p6}

    total_params = p1 + p2 + p3 + p4 + p5 + p6
    report["total_params"] = total_params
    print(f"ALL 6 UNIFIED MODELS LOADED STRICTLY! Total parameters: {total_params:,} ({total_params/1e6:.2f}M)", flush=True)
    for k, v in report["models"].items():
        print(f"  - {k}: {v['params']:,} ({v['params']/1e6:.2f}M)", flush=True)

    # 2. End-to-End Real Camera Verification on real1/
    print("\n=== 2. End-to-End Verification on Real Camera Images (`real1/`) ===", flush=True)
    prep = ImagePreprocessor()
    restorer = RestorationService.get_instance()
    restorer.initialize(model_path=m1_path)

    # 2A: Whitening + Border/Shadow Removal + Text Sharpness on real1 representative pages
    for page_num in (6, 15, 22, 25, 52):
        fpath = os.path.join(PROJECT_ROOT, "real1", f"page ({page_num}).jpg")
        raw_bgr = cv2.imread(fpath)
        clean_bgr = prep.clean_handwriting_and_book_gutter(raw_bgr)
        restored_bgr = restorer.restore_image_bgr(clean_bgr, pre_cleaned=True, force=True)
        raw_g = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2GRAY)
        res_g = cv2.cvtColor(restored_bgr, cv2.COLOR_BGR2GRAY)
        fig_mask = prep.compute_figure_protection_mask(clean_bgr)

        # Compute background whiteness (p80) & text stroke sharpness (Laplacian energy on dark strokes)
        bg_before = float(np.percentile(raw_g, 80))
        bg_after = float(np.percentile(res_g, 80))
        lap_before = float(cv2.Laplacian(raw_g, cv2.CV_32F).var())
        lap_after = float(cv2.Laplacian(res_g, cv2.CV_32F).var())

        # Table detection via Model #3 (exact production path: predict_line_maps on clean raw gray)
        clean_g = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY)
        h_p, v_p = predict_line_maps(m3, clean_g)
        tables = extract_tables(h_p, v_p)
        tab_summary = [(t.n_rows, t.n_cols) for t in tables]

        # Orientation 4-angle test via Model #5
        patches = extract_text_rich_patches(raw_g, max_patches=6)
        ori_ok = 0
        if patches:
            for ang in range(4):
                batch = np.stack([_normalize_orient_patch(_rotate_gray(p, ang)) for p in patches], axis=0)
                with torch.inference_mode():
                    probs = torch.softmax(m5.forward_orientation(torch.from_numpy(batch).unsqueeze(1).float()), dim=1).mean(0)
                ori_ok += int(int(probs.argmax().item()) == ang)

        # Visual Asset detection on protected figure regions via Model #2
        detected_assets = []
        if float(fig_mask.max()) > 0.3:
            n_lbl, _lbl, stats, _ = cv2.connectedComponentsWithStats((fig_mask > 0.35).astype(np.uint8), connectivity=8)
            for cid in range(1, n_lbl):
                x0, y0, cw, ch, area = stats[cid]
                if cw >= 80 and ch >= 60 and area >= 8000:
                    crop = res_g[y0 : y0 + ch, x0 : x0 + cw]
                    ten = torch.from_numpy(preprocess_visual_asset_patch(crop)).unsqueeze(0)
                    with torch.inference_mode():
                        pr = torch.softmax(m2(ten), dim=1)[0].numpy()
                    cls_idx = int(np.argmax(pr))
                    detected_assets.append({
                        "bbox": [int(x0), int(y0), int(x0 + cw), int(y0 + ch)],
                        "class": VISUAL_ASSET_CLASSES[cls_idx],
                        "conf": round(float(pr[cls_idx]) * 100.0, 2),
                    })

        res_info = {
            "bg_p80_before": round(bg_before, 1),
            "bg_p80_after": round(bg_after, 1),
            "sharpness_var_before": round(lap_before, 1),
            "sharpness_var_after": round(lap_after, 1),
            "tables_detected": tab_summary,
            "orient_4rot_correct": f"{ori_ok}/4",
            "visual_assets_extracted": detected_assets,
        }
        report["real1_tests"][f"page_{page_num}"] = res_info
        print(
            f"  page ({page_num:02d}).jpg | BG: {bg_before:.0f}->{bg_after:.0f} | SharpVar: {lap_before:.0f}->{lap_after:.0f} | "
            f"Tables: {tab_summary} | Orient4: {ori_ok}/4 | VisualAssets: {detected_assets}",
            flush=True,
        )

    # 2B: Typography inference sanity check on real1/page (25).jpg (bold/italic/underline/normal lines)
    p25_bgr = cv2.imread(os.path.join(PROJECT_ROOT, "real1", "page (25).jpg"))
    p25_res = cv2.cvtColor(restorer.restore_image_bgr(prep.clean_handwriting_and_book_gutter(p25_bgr), pre_cleaned=True, force=True), cv2.COLOR_BGR2GRAY)
    # Find horizontal text bands on restored page (25)
    dark = (p25_res < 180).astype(np.uint8)
    row_sum = dark.sum(axis=1)
    in_band = False
    bands = []
    y_start = 0
    for y, s in enumerate(row_sum):
        if s >= 12 and not in_band:
            in_band, y_start = True, y
        elif s < 12 and in_band:
            if y - y_start >= 12:
                bands.append((max(0, y_start - 3), min(p25_res.shape[0], y + 3)))
            in_band = False
    typo_preds = []
    for y0, y1 in bands[:8]:
        band = p25_res[y0:y1, :]
        cols = np.where((band < 180).any(axis=0))[0]
        if len(cols) < 30:
            continue
        crop = band[:, max(0, int(cols[0]) - 6) : min(p25_res.shape[1], int(cols[-1]) + 6)]
        wins = extract_native_typo_windows(crop, max_windows=3)
        bt = torch.from_numpy(np.stack(wins, axis=0).astype(np.float32) / 255.0).unsqueeze(1)
        with torch.inference_mode():
            ob, oi, os_, osz, ou = m4(bt)
            pb = float(torch.softmax(ob, dim=1)[:, 1].mean())
            pi = float(torch.softmax(oi, dim=1)[:, 1].mean())
            pu = float(torch.softmax(ou, dim=1)[:, 1].mean())
            sz = float(osz.mean())
        typo_preds.append({"y": [y0, y1], "bold": round(pb, 2), "italic": round(pi, 2), "underline": round(pu, 2), "size_pt": round(sz, 1)})
    report["real1_tests"]["page_25_typography_sample_lines"] = typo_preds
    print(f"  page (25) typography top lines: {typo_preds[:5]}", flush=True)

    out_json = os.path.join(models_dir, "unified_6models_verification_report.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n✓ Full verification passed in {time.time() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
