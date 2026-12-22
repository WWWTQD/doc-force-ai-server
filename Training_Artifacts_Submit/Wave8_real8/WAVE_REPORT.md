# Báo cáo Huấn luyện Đợt `Wave8_real8` — Bộ Dataset `real8` (6 Mô hình Hợp nhất ~79.37M tham số)

- **Thời gian hoàn tất**: 138.5 phút trên `cpu` (100% thuần PyTorch, không dùng thêm thư viện hay model ngoài).
- **Nguyên tắc chống quá khớp (Domain Generalization)**: Huấn luyện kết hợp tập Train + Augment thực tế của `real8` với dữ liệu tổng hợp đa dạng để nhận diện tốt mọi loại tài liệu mới chưa từng có trong dataset.
- **Bảo toàn trọng số**: Chỉ ghi đè checkpoint gốc trong `models/` khi chỉ số Validation thực sự cải thiện.

| # | Mô hình | Tham số | Val Trước Train | Val Sau Train | Đánh giá Tập Test (độc lập) | Cập nhật checkpoint |
|---|---|---:|---|---|---|---|
| 1 | `1_DocumentRestorationUNet` | 18.22M | PSNR=21.81dB, SSIM=94.24% | **PSNR=22.92dB, SSIM=94.90%** | **PSNR=19.24dB, SSIM=91.02%** | Có (cải thiện) |
| 2 | `2_UnifiedVisualAssetNet` | 11.79M | 100.00% | **100.00%** | **96.50%** | Giữ bản tốt nhất |
| 3 | `3_UnifiedTableStructureNet` | 5.04M | F1=96.58%, Grid=100.0%, FP=0.0% | **F1=97.51%, Grid=100.0%, FP=0.0%** | **F1=96.67%, Grid=100.0%, FP=11.11%** | Có (cải thiện) |
| 4 | `4_UnifiedTypographyNet` | 12.51M | B=98.3%, I=100.0%, U=100.0% | **B=98.3%, I=100.0%, U=100.0%** | **B=98.3%, I=99.7%, U=99.2%** | Giữ bản tốt nhất |
| 5 | `5_UnifiedDocumentLayoutNet` | 9.44M | OrientPage=100.0% | **OrientPage=100.0%, Grp=100.0%, Ind=100.0% (0.55pt)** | **OrientPage=80.8%, Grp=100.0%, Ind=100.0% (0.54pt)** | Có (cải thiện) |
| 6 | `6_VietOCR_CameraSpecialist` | 22.37M | CharAcc=84.26% (CER=15.74%) | **CharAcc=95.20% (CER=4.80%)** | **CharAcc=92.80% (CER=7.20%)** | Có (cải thiện) |
