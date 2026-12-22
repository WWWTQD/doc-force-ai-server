# Báo cáo Tổng hợp Tiến hóa Huấn luyện 6 Đợt Liên tiếp (`Wave1_real` → `Wave6_real6`)

- **Tổng số mô hình**: **6 mô hình hợp nhất (~79.37M tham số)** — 100% thuần PyTorch, không dùng thêm thư viện hay model ngoài.
- **Dữ liệu huấn luyện**: 6 bộ dataset thực tế không trùng lặp (`real`, `real1`, `real3`, `real4`, `real5`, `real6` — 287 trang gốc duy nhất + 430 trang augment tập Train; đã loại `real2` trùng SHA-256 với `real1` để đảm bảo **0% data leakage**).
- **Tổng số file minh chứng đã sinh**: **611 files** (CSV từng epoch, biểu đồ `results.png`, ma trận nhầm lẫn `%`, đường cong `PR/F1/P/R`, ảnh đối chiếu `val_batch0_*`, `ocr_metrics.csv`, `sample_predictions.txt`, `test_evaluation/`).

![6-Wave Progression](ALL_6_WAVES_PROGRESSION.png)

## Bảng đối chiếu Kết quả Tập Test độc lập qua 6 Đợt huấn luyện

| Đợt (Wave) | Dataset | Model #1 Restoration (Test) | Model #2 VisualAsset (Test) | Model #3 Table (Test) | Model #4 Typography (Test) | Model #5 Layout/Indent (Test) | Model #6 VietOCR (Test) | Minh chứng |
|---|---|---|---|---|---|---|---|---:|
| [`Wave1_real`](Wave1_real/WAVE_REPORT.md) | `real` | PSNR=26.37dB, SSIM=95.78% | 100.00% | F1=96.42%, Grid=100.0%, FP=0.0% | B=98.1%, I=98.9%, U=98.9% | Patch=97.0%, Page=0.0% | CharAcc=91.62% (CER=8.38%) | 101 files |
| [`Wave2_real1`](Wave2_real1/WAVE_REPORT.md) | `real1` | PSNR=22.60dB, SSIM=87.47% | 100.00% | F1=96.3%, Grid=100.0%, FP=0.0% | B=98.0%, I=99.7%, U=98.9% | OrientPage=100.0%, Grp=100.0%, Ind=100.0% (0.54pt) | CharAcc=93.90% (CER=6.10%) | 102 files |
| [`Wave3_real3`](Wave3_real3/WAVE_REPORT.md) | `real3` | PSNR=25.77dB, SSIM=91.46% | 100.00% | F1=97.29%, Grid=100.0%, FP=0.0% | B=98.9%, I=99.7%, U=98.9% | OrientPage=95.0%, Grp=100.0%, Ind=100.0% (0.50pt) | CharAcc=94.54% (CER=5.46%) | 102 files |
| [`Wave4_real4`](Wave4_real4/WAVE_REPORT.md) | `real4` | PSNR=25.88dB, SSIM=92.45% | 100.00% | F1=96.88%, Grid=100.0%, FP=0.0% | B=98.2%, I=99.4%, U=98.5% | OrientPage=100.0%, Grp=100.0%, Ind=100.0% (0.51pt) | CharAcc=93.99% (CER=6.01%) | 102 files |
| [`Wave5_real5`](Wave5_real5/WAVE_REPORT.md) | `real5` | PSNR=26.88dB, SSIM=97.68% | 100.00% | F1=97.42%, Grid=100.0%, FP=0.0% | B=97.7%, I=99.4%, U=98.6% | OrientPage=100.0%, Grp=100.0%, Ind=100.0% (0.76pt) | CharAcc=94.50% (CER=5.50%) | 102 files |
| [`Wave6_real6`](Wave6_real6/WAVE_REPORT.md) | `real6` | PSNR=27.08dB, SSIM=93.35% | 100.00% | F1=97.49%, Grid=100.0%, FP=0.0% | B=97.4%, I=99.7%, U=99.1% | OrientPage=88.9%, Grp=100.0%, Ind=100.0% (0.54pt) | CharAcc=94.86% (CER=5.14%) | 102 files |
