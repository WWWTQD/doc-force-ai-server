# Báo cáo Huấn luyện Đợt `Wave7_real7` — Bộ Dataset `real7` (6 Mô hình Hợp nhất ~79.37M tham số)

- **Thời gian hoàn tất**: 52.5 phút trên `cpu` (100% thuần PyTorch, không dùng thêm thư viện hay model ngoài).
- **Nguyên tắc chống quá khớp (Domain Generalization)**: Huấn luyện kết hợp tập Train + Augment thực tế của `real7` với dữ liệu tổng hợp đa dạng để nhận diện tốt mọi loại tài liệu mới chưa từng có trong dataset.
- **Bảo toàn trọng số**: Chỉ ghi đè checkpoint gốc trong `models/` khi chỉ số Validation thực sự cải thiện.

| # | Mô hình | Tham số | Val Trước Train | Val Sau Train | Đánh giá Tập Test (độc lập) | Cập nhật checkpoint |
|---|---|---:|---|---|---|---|
| 1 | `1_DocumentRestorationUNet` | 18.22M | PSNR=22.16dB, SSIM=95.84% | **PSNR=22.34dB, SSIM=97.00%** | **PSNR=18.70dB, SSIM=92.79%** | Có (cải thiện) |
| 2 | `2_UnifiedVisualAssetNet` | 11.79M | 100.00% | **100.00%** | **100.00%** | Giữ bản tốt nhất |
| 3 | `3_UnifiedTableStructureNet` | 5.04M | F1=95.34%, Grid=100.0%, FP=0.0% | **F1=97.42%, Grid=100.0%, FP=0.0%** | **F1=97.13%, Grid=100.0%, FP=0.0%** | Có (cải thiện) |
| 4 | `4_UnifiedTypographyNet` | 12.51M | B=98.3%, I=100.0%, U=100.0% | **B=98.3%, I=100.0%, U=100.0%** | **B=98.3%, I=99.7%, U=99.1%** | Giữ bản tốt nhất |
| 5 | `5_UnifiedDocumentLayoutNet` | 9.44M | OrientPage=97.9% | **OrientPage=100.0%, Grp=100.0%, Ind=100.0% (0.56pt)** | **OrientPage=100.0%, Grp=100.0%, Ind=100.0% (0.54pt)** | Có (cải thiện) |
| 6 | `6_VietOCR_CameraSpecialist` | 22.37M | CharAcc=94.74% (CER=5.26%) | **CharAcc=94.97% (CER=5.03%)** | **CharAcc=93.76% (CER=6.24%)** | Có (cải thiện) |
