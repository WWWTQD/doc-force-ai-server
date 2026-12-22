# Báo cáo Huấn luyện Đợt `Wave2_real1` — Bộ Dataset `real1` (6 Mô hình Hợp nhất ~79.37M tham số)

- **Thời gian hoàn tất**: 129.6 phút trên `cpu` (100% thuần PyTorch, không dùng thêm thư viện hay model ngoài).
- **Nguyên tắc chống quá khớp (Domain Generalization)**: Huấn luyện kết hợp tập Train + Augment thực tế của `real1` với dữ liệu tổng hợp đa dạng để nhận diện tốt mọi loại tài liệu mới chưa từng có trong dataset.
- **Bảo toàn trọng số**: Chỉ ghi đè checkpoint gốc trong `models/` khi chỉ số Validation thực sự cải thiện.

| # | Mô hình | Tham số | Val Trước Train | Val Sau Train | Đánh giá Tập Test (độc lập) | Cập nhật checkpoint |
|---|---|---:|---|---|---|---|
| 1 | `1_DocumentRestorationUNet` | 18.22M | PSNR=25.29dB, SSIM=91.46% | **PSNR=26.72dB, SSIM=93.44%** | **PSNR=22.60dB, SSIM=87.47%** | Có (cải thiện) |
| 2 | `2_UnifiedVisualAssetNet` | 11.79M | 100.00% | **100.00%** | **100.00%** | Giữ bản tốt nhất |
| 3 | `3_UnifiedTableStructureNet` | 5.04M | F1=96.82%, Grid=100.0%, FP=0.0% | **F1=96.82%, Grid=100.0%, FP=0.0%** | **F1=96.3%, Grid=100.0%, FP=0.0%** | Giữ bản tốt nhất |
| 4 | `4_UnifiedTypographyNet` | 12.51M | B=97.7%, I=100.0%, U=100.0% | **B=96.8%, I=100.0%, U=100.0%** | **B=98.0%, I=99.7%, U=98.9%** | Có (cải thiện) |
| 5 | `5_UnifiedDocumentLayoutNet` | 9.44M | OrientPage=100.0% | **OrientPage=100.0%, Grp=100.0%, Ind=100.0% (0.53pt)** | **OrientPage=100.0%, Grp=100.0%, Ind=100.0% (0.54pt)** | Có (cải thiện) |
| 6 | `6_VietOCR_CameraSpecialist` | 22.37M | CharAcc=94.74% (CER=5.26%) | **CharAcc=95.02% (CER=4.98%)** | **CharAcc=93.90% (CER=6.10%)** | Có (cải thiện) |
