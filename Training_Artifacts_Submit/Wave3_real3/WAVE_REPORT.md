# Báo cáo Huấn luyện Đợt `Wave3_real3` — Bộ Dataset `real3` (6 Mô hình Hợp nhất ~79.37M tham số)

- **Thời gian hoàn tất**: 58.4 phút trên `cpu` (100% thuần PyTorch, không dùng thêm thư viện hay model ngoài).
- **Nguyên tắc chống quá khớp (Domain Generalization)**: Huấn luyện kết hợp tập Train + Augment thực tế của `real3` với dữ liệu tổng hợp đa dạng để nhận diện tốt mọi loại tài liệu mới chưa từng có trong dataset.
- **Bảo toàn trọng số**: Chỉ ghi đè checkpoint gốc trong `models/` khi chỉ số Validation thực sự cải thiện.

| # | Mô hình | Tham số | Val Trước Train | Val Sau Train | Đánh giá Tập Test (độc lập) | Cập nhật checkpoint |
|---|---|---:|---|---|---|---|
| 1 | `1_DocumentRestorationUNet` | 18.22M | PSNR=24.11dB, SSIM=89.34% | **PSNR=25.24dB, SSIM=90.37%** | **PSNR=25.77dB, SSIM=91.46%** | Có (cải thiện) |
| 2 | `2_UnifiedVisualAssetNet` | 11.79M | 100.00% | **100.00%** | **100.00%** | Giữ bản tốt nhất |
| 3 | `3_UnifiedTableStructureNet` | 5.04M | F1=97.8%, Grid=100.0%, FP=0.0% | **F1=97.8%, Grid=100.0%, FP=0.0%** | **F1=97.29%, Grid=100.0%, FP=0.0%** | Giữ bản tốt nhất |
| 4 | `4_UnifiedTypographyNet` | 12.51M | B=97.5%, I=99.7%, U=100.0% | **B=97.5%, I=99.7%, U=100.0%** | **B=98.9%, I=99.7%, U=98.9%** | Giữ bản tốt nhất |
| 5 | `5_UnifiedDocumentLayoutNet` | 9.44M | OrientPage=12.5% | **OrientPage=91.7%, Grp=100.0%, Ind=100.0% (0.49pt)** | **OrientPage=95.0%, Grp=100.0%, Ind=100.0% (0.50pt)** | Có (cải thiện) |
| 6 | `6_VietOCR_CameraSpecialist` | 22.37M | CharAcc=94.97% (CER=5.03%) | **CharAcc=94.97% (CER=5.03%)** | **CharAcc=94.54% (CER=5.46%)** | Giữ bản tốt nhất |
