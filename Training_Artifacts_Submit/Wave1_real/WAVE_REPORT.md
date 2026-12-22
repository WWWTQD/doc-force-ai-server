# Báo cáo Huấn luyện Đợt `Wave1_real` — Bộ Dataset `real` (6 Mô hình Hợp nhất ~79.37M tham số)

- **Thời gian hoàn tất**: 36.5 phút trên `cpu` (100% thuần PyTorch, không dùng thêm thư viện hay model ngoài).
- **Nguyên tắc chống quá khớp (Domain Generalization)**: Huấn luyện kết hợp tập Train + Augment thực tế của `real` với dữ liệu tổng hợp đa dạng để nhận diện tốt mọi loại tài liệu mới chưa từng có trong dataset.
- **Bảo toàn trọng số**: Chỉ ghi đè checkpoint gốc trong `models/` khi chỉ số Validation thực sự cải thiện.

| # | Mô hình | Tham số | Val Trước Train | Val Sau Train | Đánh giá Tập Test (độc lập) | Cập nhật checkpoint |
|---|---|---:|---|---|---|---|
| 1 | `1_DocumentRestorationUNet` | 18.22M | PSNR=23.48dB, SSIM=92.70% | **PSNR=24.19dB, SSIM=93.31%** | **PSNR=26.37dB, SSIM=95.78%** | Có (cải thiện) |
| 2 | `2_UnifiedVisualAssetNet` | 11.79M | 91.67% | **100.00%** | **100.00%** | Có (cải thiện) |
| 3 | `3_UnifiedTableStructureNet` | 5.04M | F1=97.12%, Grid=100.0%, FP=0.0% | **F1=97.5%, Grid=100.0%, FP=0.0%** | **F1=96.42%, Grid=100.0%, FP=0.0%** | Có (cải thiện) |
| 4 | `4_UnifiedTypographyNet` | 12.51M | B=97.7%, I=100.0%, U=100.0% | **B=98.5%, I=100.0%, U=100.0%** | **B=98.1%, I=98.9%, U=98.9%** | Có (cải thiện) |
| 5 | `5_UnifiedDocumentLayoutNet` | 9.44M | Patch=88.9%, Page=0.0% | **Patch=91.7%, Page=33.3%** | **Patch=97.0%, Page=0.0%** | Có (cải thiện) |
| 6 | `6_VietOCR_CameraSpecialist` | 22.37M | CharAcc=90.75% (CER=9.25%) | **CharAcc=90.75% (CER=9.25%)** | **CharAcc=91.62% (CER=8.38%)** | Giữ bản tốt nhất |
