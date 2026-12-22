# Báo cáo Huấn luyện Đợt `Wave6_real6` — Bộ Dataset `real6` (6 Mô hình Hợp nhất ~79.37M tham số)

- **Thời gian hoàn tất**: 73.0 phút trên `cpu` (100% thuần PyTorch, không dùng thêm thư viện hay model ngoài).
- **Nguyên tắc chống quá khớp (Domain Generalization)**: Huấn luyện kết hợp tập Train + Augment thực tế của `real6` với dữ liệu tổng hợp đa dạng để nhận diện tốt mọi loại tài liệu mới chưa từng có trong dataset.
- **Bảo toàn trọng số**: Chỉ ghi đè checkpoint gốc trong `models/` khi chỉ số Validation thực sự cải thiện.

| # | Mô hình | Tham số | Val Trước Train | Val Sau Train | Đánh giá Tập Test (độc lập) | Cập nhật checkpoint |
|---|---|---:|---|---|---|---|
| 1 | `1_DocumentRestorationUNet` | 18.22M | PSNR=26.67dB, SSIM=93.76% | **PSNR=27.11dB, SSIM=94.03%** | **PSNR=27.08dB, SSIM=93.35%** | Có (cải thiện) |
| 2 | `2_UnifiedVisualAssetNet` | 11.79M | 100.00% | **100.00%** | **100.00%** | Giữ bản tốt nhất |
| 3 | `3_UnifiedTableStructureNet` | 5.04M | F1=97.36%, Grid=100.0%, FP=0.0% | **F1=97.36%, Grid=100.0%, FP=0.0%** | **F1=97.49%, Grid=100.0%, FP=0.0%** | Giữ bản tốt nhất |
| 4 | `4_UnifiedTypographyNet` | 12.51M | B=97.7%, I=100.0%, U=100.0% | **B=98.0%, I=100.0%, U=100.0%** | **B=97.4%, I=99.7%, U=99.1%** | Có (cải thiện) |
| 5 | `5_UnifiedDocumentLayoutNet` | 9.44M | OrientPage=100.0% | **OrientPage=100.0%, Grp=100.0%, Ind=100.0% (0.54pt)** | **OrientPage=88.9%, Grp=100.0%, Ind=100.0% (0.54pt)** | Có (cải thiện) |
| 6 | `6_VietOCR_CameraSpecialist` | 22.37M | CharAcc=92.69% (CER=7.31%) | **CharAcc=94.46% (CER=5.54%)** | **CharAcc=94.86% (CER=5.14%)** | Có (cải thiện) |
