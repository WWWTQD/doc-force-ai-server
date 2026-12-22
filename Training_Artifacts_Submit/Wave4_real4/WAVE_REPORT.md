# Báo cáo Huấn luyện Đợt `Wave4_real4` — Bộ Dataset `real4` (6 Mô hình Hợp nhất ~79.37M tham số)

- **Thời gian hoàn tất**: 125.7 phút trên `cpu` (100% thuần PyTorch, không dùng thêm thư viện hay model ngoài).
- **Nguyên tắc chống quá khớp (Domain Generalization)**: Huấn luyện kết hợp tập Train + Augment thực tế của `real4` với dữ liệu tổng hợp đa dạng để nhận diện tốt mọi loại tài liệu mới chưa từng có trong dataset.
- **Bảo toàn trọng số**: Chỉ ghi đè checkpoint gốc trong `models/` khi chỉ số Validation thực sự cải thiện.

| # | Mô hình | Tham số | Val Trước Train | Val Sau Train | Đánh giá Tập Test (độc lập) | Cập nhật checkpoint |
|---|---|---:|---|---|---|---|
| 1 | `1_DocumentRestorationUNet` | 18.22M | PSNR=23.96dB, SSIM=90.72% | **PSNR=24.01dB, SSIM=90.68%** | **PSNR=25.88dB, SSIM=92.45%** | Có (cải thiện) |
| 2 | `2_UnifiedVisualAssetNet` | 11.79M | 100.00% | **100.00%** | **100.00%** | Giữ bản tốt nhất |
| 3 | `3_UnifiedTableStructureNet` | 5.04M | F1=97.55%, Grid=100.0%, FP=0.0% | **F1=97.55%, Grid=100.0%, FP=0.0%** | **F1=96.88%, Grid=100.0%, FP=0.0%** | Giữ bản tốt nhất |
| 4 | `4_UnifiedTypographyNet` | 12.51M | B=97.1%, I=99.7%, U=100.0% | **B=97.7%, I=99.7%, U=100.0%** | **B=98.2%, I=99.4%, U=98.5%** | Có (cải thiện) |
| 5 | `5_UnifiedDocumentLayoutNet` | 9.44M | OrientPage=95.8% | **OrientPage=100.0%, Grp=100.0%, Ind=100.0% (0.52pt)** | **OrientPage=100.0%, Grp=100.0%, Ind=100.0% (0.51pt)** | Có (cải thiện) |
| 6 | `6_VietOCR_CameraSpecialist` | 22.37M | CharAcc=94.55% (CER=5.45%) | **CharAcc=94.55% (CER=5.45%)** | **CharAcc=93.99% (CER=6.01%)** | Giữ bản tốt nhất |
