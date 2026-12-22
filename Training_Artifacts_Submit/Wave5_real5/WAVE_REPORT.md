# Báo cáo Huấn luyện Đợt `Wave5_real5` — Bộ Dataset `real5` (6 Mô hình Hợp nhất ~79.37M tham số)

- **Thời gian hoàn tất**: 62.0 phút trên `cpu` (100% thuần PyTorch, không dùng thêm thư viện hay model ngoài).
- **Nguyên tắc chống quá khớp (Domain Generalization)**: Huấn luyện kết hợp tập Train + Augment thực tế của `real5` với dữ liệu tổng hợp đa dạng để nhận diện tốt mọi loại tài liệu mới chưa từng có trong dataset.
- **Bảo toàn trọng số**: Chỉ ghi đè checkpoint gốc trong `models/` khi chỉ số Validation thực sự cải thiện.

| # | Mô hình | Tham số | Val Trước Train | Val Sau Train | Đánh giá Tập Test (độc lập) | Cập nhật checkpoint |
|---|---|---:|---|---|---|---|
| 1 | `1_DocumentRestorationUNet` | 18.22M | PSNR=24.98dB, SSIM=93.72% | **PSNR=26.99dB, SSIM=94.08%** | **PSNR=26.88dB, SSIM=97.68%** | Có (cải thiện) |
| 2 | `2_UnifiedVisualAssetNet` | 11.79M | 100.00% | **100.00%** | **100.00%** | Giữ bản tốt nhất |
| 3 | `3_UnifiedTableStructureNet` | 5.04M | F1=97.61%, Grid=100.0%, FP=0.0% | **F1=97.7%, Grid=100.0%, FP=0.0%** | **F1=97.42%, Grid=100.0%, FP=0.0%** | Có (cải thiện) |
| 4 | `4_UnifiedTypographyNet` | 12.51M | B=98.3%, I=99.7%, U=100.0% | **B=98.3%, I=99.7%, U=100.0%** | **B=97.7%, I=99.4%, U=98.6%** | Giữ bản tốt nhất |
| 5 | `5_UnifiedDocumentLayoutNet` | 9.44M | OrientPage=100.0% | **OrientPage=100.0%, Grp=100.0%, Ind=100.0% (0.76pt)** | **OrientPage=100.0%, Grp=100.0%, Ind=100.0% (0.76pt)** | Có (cải thiện) |
| 6 | `6_VietOCR_CameraSpecialist` | 22.37M | CharAcc=94.60% (CER=5.40%) | **CharAcc=94.93% (CER=5.07%)** | **CharAcc=94.50% (CER=5.50%)** | Có (cải thiện) |
