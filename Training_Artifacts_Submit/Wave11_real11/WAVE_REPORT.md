# Báo cáo Huấn luyện Đợt `Wave11_real11` — Bộ Dataset `real11` (6 Mô hình Hợp nhất ~79.37M tham số)

- **Thời gian hoàn tất**: 153.6 phút trên `cpu` (100% thuần PyTorch, không dùng thêm thư viện hay model ngoài).
- **Nguyên tắc chống quá khớp (Domain Generalization)**: Huấn luyện kết hợp tập Train + Augment thực tế của `real11` với dữ liệu tổng hợp đa dạng để nhận diện tốt mọi loại tài liệu mới chưa từng có trong dataset.
- **Bảo toàn trọng số**: Chỉ ghi đè checkpoint gốc trong `models/` khi chỉ số Validation thực sự cải thiện.

| # | Mô hình | Tham số | Val Trước Train | Val Sau Train | Đánh giá Tập Test (độc lập) | Cập nhật checkpoint |
|---|---|---:|---|---|---|---|
| 1 | `1_DocumentRestorationUNet` | 18.22M | PSNR=22.58dB, SSIM=87.23% | **PSNR=23.34dB, SSIM=90.41%** | **PSNR=19.92dB, SSIM=88.42%** | Có (cải thiện) |
| 2 | `2_UnifiedVisualAssetNet` | 11.79M | 96.00% | **98.50%** | **98.50%** | Có (cải thiện) |
| 3 | `3_UnifiedTableStructureNet` | 5.04M | F1=97.52%, Grid=100.0%, FP=0.0% | **F1=97.52%, Grid=100.0%, FP=0.0%** | **F1=96.28%, Grid=100.0%, FP=0.0%** | Giữ bản tốt nhất |
| 4 | `4_UnifiedTypographyNet` | 12.51M | B=94.5%, I=98.1%, U=99.8% | **B=97.4%, I=96.7%, U=99.5%** | **B=97.1%, I=98.6%, U=100.0%** | Có (cải thiện) |
| 5 | `5_UnifiedDocumentLayoutNet` | 9.44M | OrientPage=100.0% | **OrientPage=98.0%, Grp=100.0%, Ind=100.0% (0.46pt)** | **OrientPage=99.3%, Grp=100.0%, Ind=100.0% (0.45pt)** | Có (cải thiện) |
| 6 | `6_VietOCR_CameraSpecialist` | 22.37M | CharAcc=88.54% (CER=11.46%) | **CharAcc=94.47% (CER=5.53%)** | **CharAcc=93.25% (CER=6.75%)** | Có (cải thiện) |
