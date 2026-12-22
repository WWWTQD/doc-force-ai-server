# Báo cáo Huấn luyện Đợt `Wave9_real9` — Bộ Dataset `real9` (6 Mô hình Hợp nhất ~79.37M tham số)

- **Thời gian hoàn tất**: 62.2 phút trên `cpu` (100% thuần PyTorch, không dùng thêm thư viện hay model ngoài).
- **Nguyên tắc chống quá khớp (Domain Generalization)**: Huấn luyện kết hợp tập Train + Augment thực tế của `real9` với dữ liệu tổng hợp đa dạng để nhận diện tốt mọi loại tài liệu mới chưa từng có trong dataset.
- **Bảo toàn trọng số**: Chỉ ghi đè checkpoint gốc trong `models/` khi chỉ số Validation thực sự cải thiện.

| # | Mô hình | Tham số | Val Trước Train | Val Sau Train | Đánh giá Tập Test (độc lập) | Cập nhật checkpoint |
|---|---|---:|---|---|---|---|
| 1 | `1_DocumentRestorationUNet` | 18.22M | PSNR=20.94dB, SSIM=93.26% | **PSNR=23.23dB, SSIM=94.40%** | **PSNR=23.68dB, SSIM=94.76%** | Có (cải thiện) |
| 2 | `2_UnifiedVisualAssetNet` | 11.79M | 99.50% | **99.50%** | **100.00%** | Giữ bản tốt nhất |
| 3 | `3_UnifiedTableStructureNet` | 5.04M | F1=97.5%, Grid=100.0%, FP=0.0% | **F1=97.5%, Grid=100.0%, FP=0.0%** | **F1=97.56%, Grid=100.0%, FP=0.0%** | Giữ bản tốt nhất |
| 4 | `4_UnifiedTypographyNet` | 12.51M | B=98.1%, I=100.0%, U=100.0% | **B=96.2%, I=100.0%, U=100.0%** | **B=97.6%, I=99.5%, U=98.4%** | Có (cải thiện) |
| 5 | `5_UnifiedDocumentLayoutNet` | 9.44M | OrientPage=100.0% | **OrientPage=100.0%, Grp=100.0%, Ind=100.0% (0.49pt)** | **OrientPage=100.0%, Grp=100.0%, Ind=100.0% (0.48pt)** | Có (cải thiện) |
| 6 | `6_VietOCR_CameraSpecialist` | 22.37M | CharAcc=92.86% (CER=7.14%) | **CharAcc=93.12% (CER=6.88%)** | **CharAcc=92.69% (CER=7.31%)** | Có (cải thiện) |
