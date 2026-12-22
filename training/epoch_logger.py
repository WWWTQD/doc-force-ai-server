# -*- coding: utf-8 -*-
"""
Bộ xuất minh chứng huấn luyện chuẩn báo cáo kỹ thuật (`TrainingArtifactExporter`) cho tất cả script PyTorch.
Tự động sinh trọn bộ 4 nhóm file minh chứng trong `Training_Artifacts_Submit/<run_name>/`:
  1. Số liệu từng epoch & cấu hình : `args.yaml`, `results.csv`, `train_log.txt` (ghi nối ngay sau từng epoch - chống mất log khi crash)
  2. Biểu đồ Loss & Phần trăm (%)  : `results.png`, `PR_curve.png`, `F1_curve.png`, `P_curve.png`, `R_curve.png`
  3. Ma trận nhầm lẫn              : `confusion_matrix.png`, `confusion_matrix_normalized.png`
  4. Ảnh đối chiếu & đánh giá Test : `val_batch0_labels.jpg`, `val_batch0_pred.jpg`, `ocr_metrics.csv`, `sample_predictions.txt`, `test_evaluation/`

100% thuần Python + NumPy + Pillow + OpenCV + PyTorch (không cài thêm bất kỳ thư viện ngoài nào).
"""
from __future__ import annotations

import csv
import datetime
import json
import os
import shutil
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


def _load_font(project_root: str, size: int, bold: bool = False):
    candidates = [
        os.path.join(project_root, "models", "fonts", "Arial-Bold.ttf" if bold else "Arial.ttf"),
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in candidates:
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _write_simple_yaml(path: str, data: Dict[str, Any]) -> None:
    lines = []
    for k, v in data.items():
        if isinstance(v, (list, tuple)):
            lines.append(f"{k}: [{', '.join(repr(x) for x in v)}]")
        elif isinstance(v, dict):
            lines.append(f"{k}:")
            for sk, sv in v.items():
                lines.append(f"  {sk}: {sv}")
        elif isinstance(v, bool):
            lines.append(f"{k}: {'true' if v else 'false'}")
        elif v is None:
            lines.append(f"{k}: null")
        else:
            lines.append(f"{k}: {v}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _edit_distance(a: Sequence[Any], b: Sequence[Any]) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        ai = a[i - 1]
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if ai == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


class TrainingArtifactExporter:
    """Quản lý ghi log từng epoch & tự động xuất toàn bộ biểu đồ, ma trận nhầm lẫn, ảnh đối chiếu để nộp báo cáo."""

    def __init__(
        self,
        project_root: str,
        run_name: str,
        args_dict: Optional[Dict[str, Any]] = None,
        class_names: Optional[List[str]] = None,
        out_root_name: str = "Training_Artifacts_Submit",
        save_every_epoch: bool = False,
    ):
        self.project_root = project_root
        self.run_name = run_name
        self.class_names = list(class_names) if class_names else []
        self.save_every_epoch = save_every_epoch

        self.run_dir = os.path.join(project_root, out_root_name, run_name)
        self.weights_dir = os.path.join(self.run_dir, "weights")
        self.test_dir = os.path.join(self.run_dir, "test_evaluation")
        os.makedirs(self.run_dir, exist_ok=True)
        os.makedirs(self.weights_dir, exist_ok=True)
        os.makedirs(self.test_dir, exist_ok=True)

        self.csv_path = os.path.join(self.run_dir, "results.csv")
        self.log_path = os.path.join(self.run_dir, "train_log.txt")
        self.args_path = os.path.join(self.run_dir, "args.yaml")
        self.history: List[Dict[str, Any]] = []

        meta_args = {
            "run_name": run_name,
            "started_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "class_names": self.class_names,
            **(args_dict or {}),
        }
        _write_simple_yaml(self.args_path, meta_args)
        with open(self.log_path, "w", encoding="utf-8") as f:
            f.write(f"=== DocForge Training Artifact Log: {run_name} ({meta_args['started_at']}) ===\n")

    def log_epoch(
        self,
        epoch: int,
        metrics: Dict[str, Any],
        model: Optional[torch.nn.Module] = None,
        extra_ckpt: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Ghi nối trực tiếp sau mỗi epoch vào `results.csv` và `train_log.txt` (an toàn ngay cả khi crash giữa chừng)."""
        row: Dict[str, Any] = {"epoch": epoch, **metrics}
        self.history.append(row)

        fieldnames = list(self.history[0].keys())
        for r in self.history:
            for k in r.keys():
                if k not in fieldnames:
                    fieldnames.append(k)
        with open(self.csv_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.history)

        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        summary = " | ".join(f"{k}={v}" for k, v in metrics.items())
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(f"[{ts}] Epoch {epoch:03d} | {summary}\n")

        if self.save_every_epoch and model is not None:
            ep_dir = os.path.join(self.weights_dir, "epochs")
            os.makedirs(ep_dir, exist_ok=True)
            payload = {
                "epoch": epoch,
                "metrics": metrics,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            }
            if extra_ckpt:
                payload.update(extra_ckpt)
            torch.save(payload, os.path.join(ep_dir, f"epoch_{epoch:03d}.pth"))

    def record_best_weight(self, ckpt_path: str, copy_into_weights: bool = False) -> None:
        """Lưu thông tin hoặc bản sao `best.pth` vào `weights/` kèm ghi chú cho gói nộp nhẹ không chứa weights."""
        if copy_into_weights and os.path.isfile(ckpt_path):
            ext = os.path.splitext(ckpt_path)[1] or ".pth"
            shutil.copy2(ckpt_path, os.path.join(self.weights_dir, f"best{ext}"))
        size_mb = round(os.path.getsize(ckpt_path) / (1024 * 1024), 2) if os.path.isfile(ckpt_path) else 0.0
        with open(os.path.join(self.weights_dir, "README_WEIGHTS.txt"), "w", encoding="utf-8") as f:
            f.write(
                f"Best checkpoint source : {ckpt_path}\n"
                f"File size              : {size_mb} MB\n"
                f"Note                   : Nếu cổng nộp bài giới hạn dung lượng, bỏ thư mục weights/ khi nén và đính kèm link Google Drive/GitHub Releases.\n"
            )

    # ── Biểu đồ đường cong học (`results.png`) ─────────────────────────────
    def plot_results_png(
        self,
        out_path: Optional[str] = None,
        loss_keys: Optional[List[str]] = None,
        metric_keys: Optional[List[str]] = None,
        title: Optional[str] = None,
    ) -> str:
        out_path = out_path or os.path.join(self.run_dir, "results.png")
        if not self.history:
            return out_path
        epochs = [int(r["epoch"]) for r in self.history]
        num_keys = [
            k for k in self.history[0].keys()
            if k != "epoch" and any(isinstance(r.get(k), (int, float)) for r in self.history)
        ]
        if loss_keys is None:
            loss_keys = [k for k in num_keys if any(tok in k.lower() for tok in ("loss", "mae", "cer", "wer", "der", "l1", "fp", "err"))]
        if metric_keys is None:
            metric_keys = [k for k in num_keys if k not in loss_keys]
        if not loss_keys and num_keys:
            loss_keys = [num_keys[0]]
        if not metric_keys and num_keys:
            metric_keys = [num_keys[-1]]

        palette = [
            (220, 38, 38), (245, 158, 11), (0, 112, 243),
            (16, 185, 129), (124, 58, 237), (236, 72, 153),
        ]
        W, H = 1280, 560
        img = Image.new("RGB", (W, H), (255, 255, 255))
        d = ImageDraw.Draw(img)
        f_title = _load_font(self.project_root, 21, bold=True)
        f_sub = _load_font(self.project_root, 13, bold=False)
        f_ax = _load_font(self.project_root, 14, bold=True)
        f_tick = _load_font(self.project_root, 12, bold=False)
        f_val = _load_font(self.project_root, 11, bold=True)

        d.text((34, 18), title or f"Training Curves — {self.run_name}", fill=(23, 23, 23), font=f_title)
        d.text((34, 48), f"Total epochs logged: {len(epochs)} | Exported to results.csv & results.png", fill=(102, 102, 102), font=f_sub)
        d.line([(34, 74), (W - 34, 74)], fill=(235, 235, 235), width=2)

        panels = [
            ((74, 118, 608, 455), loss_keys[:4], "Loss / Error Curves (giam dan)"),
            ((698, 118, 1236, 455), metric_keys[:4], "Accuracy / F1 / Quality Curves (tang dan)"),
        ]
        for (x0, y0, x1, y1), keys, ylab in panels:
            d.rectangle([x0, y0, x1, y1], fill=(250, 250, 250), outline=(228, 228, 228), width=1)
            d.text((x0, y0 - 24), ylab, fill=(23, 23, 23), font=f_ax)
            vals = [float(r[k]) for k in keys for r in self.history if isinstance(r.get(k), (int, float))]
            if not vals:
                continue
            vmin_r, vmax_r = min(vals), max(vals)
            span = max(1e-4, vmax_r - vmin_r)
            vmin = max(0.0, vmin_r - 0.12 * span)
            vmax = vmax_r + 0.12 * span
            for gi in range(5):
                frac = gi / 4.0
                gy = int(round(y1 - frac * (y1 - y0)))
                gv = vmin + frac * (vmax - vmin)
                d.line([(x0, gy), (x1, gy)], fill=(232, 232, 232), width=1)
                lbl = f"{gv:.3f}" if vmax <= 2.0 else f"{gv:.1f}"
                d.text((x0 - 52, gy - 7), lbl, fill=(110, 110, 110), font=f_tick)

            n = len(epochs)
            def _px(i: int) -> int:
                return (x0 + x1) // 2 if n <= 1 else int(round(x0 + 24 + (i / float(n - 1)) * (x1 - x0 - 48)))
            def _py(v: float) -> int:
                cl = max(vmin, min(vmax, v))
                return int(round(y1 - ((cl - vmin) / max(1e-6, vmax - vmin)) * (y1 - y0 - 16) - 8))

            step_x = max(1, n // 12)
            for i, ep in enumerate(epochs):
                if i % step_x == 0 or i == n - 1:
                    px = _px(i)
                    d.line([(px, y1), (px, y1 + 5)], fill=(140, 140, 140), width=1)
                    d.text((px - 10, y1 + 8), f"E{ep}", fill=(90, 90, 90), font=f_tick)

            lx, ly = x0, y1 + 42
            for ki, k in enumerate(keys):
                col = palette[(ki + (0 if x0 < 500 else 2)) % len(palette)]
                pts = [(_px(i), _py(float(r[k])), float(r[k])) for i, r in enumerate(self.history) if isinstance(r.get(k), (int, float))]
                for i in range(len(pts) - 1):
                    d.line([(pts[i][0], pts[i][1]), (pts[i + 1][0], pts[i + 1][1])], fill=col, width=3)
                for i, (px, py, val) in enumerate(pts):
                    d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=col, outline=(255, 255, 255), width=1)
                    if i == 0 or i == len(pts) - 1:
                        vtxt = f"{val:.3f}" if vmax <= 2.0 else f"{val:.1f}"
                        dy = -16 if ki % 2 == 0 else 7
                        d.text((px - 14, max(y0 + 2, min(y1 - 14, py + dy))), vtxt, fill=col, font=f_val)
                d.rectangle([lx, ly + 3, lx + 12, ly + 11], fill=col)
                d.text((lx + 16, ly), k, fill=(45, 45, 45), font=f_tick)
                lx += max(115, len(k) * 7 + 28)
                if lx > x1 - 90:
                    lx = x0
                    ly += 18

        img.save(out_path)
        return out_path

    # ── Ma trận nhầm lẫn (`confusion_matrix.png` & `_normalized.png`) ──────
    def _draw_confusion_matrix(
        self,
        cm: np.ndarray,
        class_names: List[str],
        out_path: str,
        normalized: bool,
        title: str,
    ) -> None:
        nc = len(class_names)
        cell = max(62, min(110, 560 // max(1, nc)))
        pad_l, pad_t, pad_r, pad_b = 170, 95, 40, 115
        W = pad_l + nc * cell + pad_r
        H = pad_t + nc * cell + pad_b
        img = Image.new("RGB", (W, H), (255, 255, 255))
        d = ImageDraw.Draw(img)
        f_title = _load_font(self.project_root, 18, bold=True)
        f_lbl = _load_font(self.project_root, 12, bold=True)
        f_val = _load_font(self.project_root, 13, bold=True)

        d.text((24, 18), title, fill=(23, 23, 23), font=f_title)
        d.text((24, 46), "Hang = Nhan goc (True) | Cot = AI du doan (Predicted)", fill=(102, 102, 102), font=_load_font(self.project_root, 12))

        if normalized:
            row_sums = np.maximum(1.0, cm.sum(axis=1, keepdims=True).astype(np.float64))
            mat = (cm.astype(np.float64) / row_sums) * 100.0
            vmax = 100.0
        else:
            mat = cm.astype(np.float64)
            vmax = max(1.0, float(mat.max()))

        for r in range(nc):
            # Row label
            d.text((16, pad_t + r * cell + cell // 2 - 7), class_names[r][:20], fill=(30, 30, 30), font=f_lbl)
            for c in range(nc):
                val = float(mat[r, c])
                t = max(0.0, min(1.0, val / vmax))
                # Blue gradient (clean scientific heatmap)
                R = int(round(248 - t * 228))
                G = int(round(250 - t * 150))
                B = int(round(255 - t * 35))
                x0, y0 = pad_l + c * cell, pad_t + r * cell
                d.rectangle([x0, y0, x0 + cell, y0 + cell], fill=(R, G, B), outline=(220, 225, 235), width=1)
                txt = f"{val:.1f}%" if normalized else f"{int(round(val))}"
                tcol = (255, 255, 255) if t >= 0.55 else (23, 23, 23)
                d.text((x0 + cell // 2 - len(txt) * 4, y0 + cell // 2 - 7), txt, fill=tcol, font=f_val)

        # Column labels
        for c in range(nc):
            x0 = pad_l + c * cell
            d.text((x0 + 6, pad_t + nc * cell + 12), class_names[c][:13], fill=(30, 30, 30), font=f_lbl)
        d.text((pad_l + (nc * cell) // 2 - 50, H - 34), "Predicted Class", fill=(90, 90, 90), font=f_lbl)
        img.save(out_path)

    # ── Biểu đồ PR_curve, F1_curve, P_curve, R_curve ───────────────────────
    def _draw_single_curve(
        self,
        out_path: str,
        title: str,
        subtitle: str,
        xlabel: str,
        ylabel: str,
        curves: List[Tuple[str, np.ndarray, np.ndarray, Tuple[int, int, int], int]],
    ) -> None:
        W, H = 900, 560
        img = Image.new("RGB", (W, H), (255, 255, 255))
        d = ImageDraw.Draw(img)
        f_title = _load_font(self.project_root, 19, bold=True)
        f_sub = _load_font(self.project_root, 12)
        f_ax = _load_font(self.project_root, 13, bold=True)
        f_tick = _load_font(self.project_root, 11)

        d.text((30, 16), title, fill=(23, 23, 23), font=f_title)
        d.text((30, 44), subtitle, fill=(102, 102, 102), font=f_sub)
        x0, y0, x1, y1 = 76, 86, 650, 480
        d.rectangle([x0, y0, x1, y1], fill=(250, 250, 250), outline=(225, 225, 225), width=1)

        for gi in range(6):
            frac = gi / 5.0
            gy = int(round(y1 - frac * (y1 - y0)))
            gx = int(round(x0 + frac * (x1 - x0)))
            d.line([(x0, gy), (x1, gy)], fill=(234, 234, 234), width=1)
            d.line([(gx, y0), (gx, y1)], fill=(234, 234, 234), width=1)
            d.text((x0 - 44, gy - 6), f"{frac * 100:.0f}%", fill=(105, 105, 105), font=f_tick)
            d.text((gx - 12, y1 + 8), f"{frac:.1f}", fill=(105, 105, 105), font=f_tick)

        d.text(((x0 + x1) // 2 - 42, y1 + 32), xlabel, fill=(45, 45, 45), font=f_ax)
        d.text((14, y0 - 20), ylabel, fill=(45, 45, 45), font=f_ax)

        ly = y0 + 8
        for name, xs, ys, col, lw in curves:
            pts = [
                (
                    int(round(x0 + float(np.clip(xv, 0.0, 1.0)) * (x1 - x0))),
                    int(round(y1 - float(np.clip(yv, 0.0, 1.0)) * (y1 - y0))),
                )
                for xv, yv in zip(xs, ys)
            ]
            for i in range(len(pts) - 1):
                d.line([pts[i], pts[i + 1]], fill=col, width=lw)
            d.rectangle([x1 + 18, ly + 4, x1 + 32, ly + 12], fill=col)
            d.text((x1 + 38, ly), name[:28], fill=(35, 35, 35), font=f_tick)
            ly += 22

        img.save(out_path)

    def _export_classification_curves_and_cm(
        self,
        target_dir: str,
        y_true: np.ndarray,
        y_probs: np.ndarray,
        class_names: List[str],
        tag: str,
    ) -> Dict[str, Any]:
        y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
        y_probs = np.asarray(y_probs, dtype=np.float64)
        nc = len(class_names)
        y_pred = np.argmax(y_probs, axis=1)

        # Confusion Matrix
        cm = np.zeros((nc, nc), dtype=np.int64)
        for yt, yp in zip(y_true, y_pred):
            if 0 <= yt < nc and 0 <= yp < nc:
                cm[yt, yp] += 1
        self._draw_confusion_matrix(cm, class_names, os.path.join(target_dir, "confusion_matrix.png"), False, f"Confusion Matrix ({tag})")
        self._draw_confusion_matrix(cm, class_names, os.path.join(target_dir, "confusion_matrix_normalized.png"), True, f"Confusion Matrix Normalized % ({tag})")

        # Sweep confidence thresholds [0.0 .. 1.0] for P, R, F1, PR curves
        confs = np.linspace(0.0, 1.0, 51)
        palette = [(0, 112, 243), (16, 185, 129), (245, 158, 11), (124, 58, 237), (236, 72, 153), (14, 165, 233)]
        p_curves, r_curves, f1_curves, pr_curves = [], [], [], []
        all_p_mat, all_r_mat, all_f1_mat = [], [], []
        ap_per_class = {}

        for c in range(nc):
            yt_c = (y_true == c)
            sc_c = y_probs[:, c]
            ps, rs, f1s = [], [], []
            for th in confs:
                yp_c = (sc_c >= th)
                tp = float(np.sum(yt_c & yp_c))
                fp = float(np.sum((~yt_c) & yp_c))
                fn = float(np.sum(yt_c & (~yp_c)))
                p = tp / max(1.0, tp + fp) if (tp + fp) > 0 else 1.0
                r = tp / max(1.0, tp + fn) if (tp + fn) > 0 else 0.0
                f1 = (2.0 * p * r) / max(1e-9, p + r)
                ps.append(p); rs.append(r); f1s.append(f1)
            p_arr, r_arr, f1_arr = np.array(ps), np.array(rs), np.array(f1s)
            all_p_mat.append(p_arr); all_r_mat.append(r_arr); all_f1_mat.append(f1_arr)
            # Sort by recall ascending for PR area (AP)
            order = np.argsort(r_arr)
            ap = float(np.trapz(p_arr[order], r_arr[order]))
            ap_per_class[class_names[c]] = round(ap * 100.0, 2)
            col = palette[c % len(palette)]
            p_curves.append((class_names[c], confs, p_arr, col, 2))
            r_curves.append((class_names[c], confs, r_arr, col, 2))
            f1_curves.append((class_names[c], confs, f1_arr, col, 2))
            pr_curves.append((f"{class_names[c]} (AP={ap*100:.1f}%)", r_arr[order], p_arr[order], col, 2))

        mean_p = np.mean(all_p_mat, axis=0)
        mean_r = np.mean(all_r_mat, axis=0)
        mean_f1 = np.mean(all_f1_mat, axis=0)
        best_i = int(np.argmax(mean_f1))
        m_ap = float(np.mean(list(ap_per_class.values())))

        p_curves.append((f"all classes {mean_p[best_i]*100:.1f}%", confs, mean_p, (23, 23, 23), 4))
        r_curves.append((f"all classes {mean_r[best_i]*100:.1f}%", confs, mean_r, (23, 23, 23), 4))
        f1_curves.append((f"all {mean_f1[best_i]*100:.1f}% @ {confs[best_i]:.2f}", confs, mean_f1, (23, 23, 23), 4))
        ord_m = np.argsort(mean_r)
        pr_curves.append((f"all mAP={m_ap:.1f}%", mean_r[ord_m], mean_p[ord_m], (23, 23, 23), 4))

        self._draw_single_curve(os.path.join(target_dir, "P_curve.png"), f"Precision-Confidence Curve ({tag})", f"Optimal F1 conf = {confs[best_i]:.2f}", "Confidence", "Precision", p_curves)
        self._draw_single_curve(os.path.join(target_dir, "R_curve.png"), f"Recall-Confidence Curve ({tag})", f"Optimal F1 conf = {confs[best_i]:.2f}", "Confidence", "Recall", r_curves)
        self._draw_single_curve(os.path.join(target_dir, "F1_curve.png"), f"F1-Confidence Curve ({tag})", f"Best macro F1 = {mean_f1[best_i]*100:.2f}% at conf = {confs[best_i]:.2f}", "Confidence", "F1 Score", f1_curves)
        self._draw_single_curve(os.path.join(target_dir, "PR_curve.png"), f"Precision-Recall Curve ({tag})", f"Macro mAP = {m_ap:.2f}%", "Recall", "Precision", pr_curves)

        acc = float(np.mean(y_true == y_pred)) * 100.0
        summary = {
            "accuracy_pct": round(acc, 2),
            "macro_f1_pct": round(float(mean_f1[best_i]) * 100.0, 2),
            "macro_precision_pct": round(float(mean_p[best_i]) * 100.0, 2),
            "macro_recall_pct": round(float(mean_r[best_i]) * 100.0, 2),
            "macro_mAP_pct": round(m_ap, 2),
            "optimal_conf": round(float(confs[best_i]), 2),
            "ap_per_class_pct": ap_per_class,
        }
        with open(os.path.join(target_dir, "metrics_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        return summary

    def save_visual_batch_comparison(
        self,
        images_u8: List[np.ndarray],
        gt_labels: List[str],
        pred_labels: List[str],
        target_dir: Optional[str] = None,
    ) -> None:
        """Xuất cặp ảnh đối chiếu `val_batch0_labels.jpg` (Nhãn gốc) và `val_batch0_pred.jpg` (AI dự đoán)."""
        target_dir = target_dir or self.run_dir
        n = min(16, len(images_u8))
        if n == 0:
            return
        cols = 4
        rows = (n + cols - 1) // cols
        cell_w, cell_h, banner_h = 220, 170, 30

        def _render(labels: List[str], out_name: str, is_pred: bool):
            canvas = Image.new("RGB", (cols * cell_w + 20, rows * (cell_h + banner_h) + 20), (245, 245, 245))
            d = ImageDraw.Draw(canvas)
            f = _load_font(self.project_root, 12, bold=True)
            for i in range(n):
                r, c = divmod(i, cols)
                x0, y0 = 10 + c * cell_w + 4, 10 + r * (cell_h + banner_h) + 4
                arr = images_u8[i]
                if arr.ndim == 2:
                    arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
                elif arr.shape[2] == 3:
                    arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
                pil = Image.fromarray(arr).resize((cell_w - 8, cell_h - 4), Image.BILINEAR)
                canvas.paste(pil, (x0, y0 + banner_h))
                ok = (pred_labels[i] == gt_labels[i])
                bg = (22, 163, 74) if (not is_pred or ok) else (220, 38, 38)
                d.rectangle([x0, y0, x0 + cell_w - 8, y0 + banner_h], fill=bg)
                d.text((x0 + 6, y0 + 7), labels[i][:28], fill=(255, 255, 255), font=f)
            canvas.save(os.path.join(target_dir, out_name), quality=92)

        _render(gt_labels, "val_batch0_labels.jpg", False)
        _render(pred_labels, "val_batch0_pred.jpg", True)

    def finalize_classification(
        self,
        y_true: np.ndarray,
        y_probs: np.ndarray,
        class_names: Optional[List[str]] = None,
        sample_images: Optional[List[np.ndarray]] = None,
        test_true: Optional[np.ndarray] = None,
        test_probs: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        names = class_names or self.class_names or [f"class_{i}" for i in range(y_probs.shape[1])]
        self.plot_results_png()
        val_summary = self._export_classification_curves_and_cm(self.run_dir, y_true, y_probs, names, f"{self.run_name} VAL")
        if sample_images:
            yp = np.argmax(y_probs, axis=1)
            confs = np.max(y_probs, axis=1)
            gt_l = [f"GT: {names[int(y)]}" for y in y_true[: len(sample_images)]]
            pr_l = [f"Pred: {names[int(y)]} ({c*100:.0f}%)" for y, c in zip(yp[: len(sample_images)], confs[: len(sample_images)])]
            self.save_visual_batch_comparison(sample_images, gt_l, pr_l, self.run_dir)
        if test_true is not None and test_probs is not None:
            self._export_classification_curves_and_cm(self.test_dir, test_true, test_probs, names, f"{self.run_name} TEST")
        return val_summary

    def finalize_ocr(
        self,
        gt_texts: List[str],
        pred_texts: List[str],
        confs: Optional[List[float]] = None,
    ) -> Dict[str, float]:
        """Xuất `ocr_metrics.csv`, `sample_predictions.txt` và `results.png` theo chuẩn báo cáo OCR."""
        self.plot_results_png()
        tot_chars = tot_char_err = tot_words = tot_word_err = exact = 0
        lines_out = ["IDX | CONF  | MATCH | GROUND TRUTH (GOC)  ==>  AI PREDICTION (DOC RA)", "-" * 100]
        for idx, (gt, pr) in enumerate(zip(gt_texts, pred_texts), start=1):
            gt_s, pr_s = gt.strip(), pr.strip()
            tot_chars += max(1, len(gt_s))
            tot_char_err += _edit_distance(gt_s, pr_s)
            gt_w, pr_w = gt_s.split(), pr_s.split()
            tot_words += max(1, len(gt_w))
            tot_word_err += _edit_distance(gt_w, pr_w)
            ok = (gt_s == pr_s)
            exact += int(ok)
            c_str = f"{confs[idx - 1]*100:5.1f}%" if confs and idx - 1 < len(confs) else "  N/A "
            lines_out.append(f"{idx:03d} | {c_str} | {'  OK ' if ok else ' DIFF'} | {gt_s}  ==>  {pr_s}")

        cer = (tot_char_err / max(1, tot_chars)) * 100.0
        wer = (tot_word_err / max(1, tot_words)) * 100.0
        char_acc = max(0.0, 100.0 - cer)
        exact_acc = (exact / max(1, len(gt_texts))) * 100.0

        metrics = {
            "cer_pct": round(cer, 2),
            "wer_pct": round(wer, 2),
            "char_accuracy_pct": round(char_acc, 2),
            "exact_line_accuracy_pct": round(exact_acc, 2),
            "num_samples": len(gt_texts),
        }
        with open(os.path.join(self.run_dir, "ocr_metrics.csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(metrics.keys()))
            w.writeheader()
            w.writerow(metrics)
        with open(os.path.join(self.run_dir, "sample_predictions.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines_out) + "\n")
        return metrics


# Backward-compatible alias
EpochHistoryLogger = TrainingArtifactExporter
