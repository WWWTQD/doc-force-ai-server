# Báo cáo Huấn luyện Đợt `Wave10_real10` — Bộ Dataset `real10` (6 Mô hình Hợp nhất ~79.37M tham số)

- **Thời gian hoàn tất**: 127.3 phút trên `cpu` (100% thuần PyTorch, không dùng thêm thư viện hay model ngoài).
- **Nguyên tắc chống quá khớp (Domain Generalization)**: Huấn luyện kết hợp tập Train + Augment thực tế của `real10` với dữ liệu tổng hợp đa dạng để nhận diện tốt mọi loại tài liệu mới chưa từng có trong dataset.
- **Bảo toàn trọng số**: Chỉ ghi đè checkpoint gốc trong `models/` khi chỉ số Validation thực sự cải thiện.

| # | Mô hình | Tham số | Val Trước Train | Val Sau Train | Đánh giá Tập Test (độc lập) | Cập nhật checkpoint |
|---|---|---:|---|---|---|---|
| 1 | `1_DocumentRestorationUNet` | 18.22M | PSNR=22.89dB, SSIM=93.35% | **PSNR=25.66dB, SSIM=95.85%** | **PSNR=25.60dB, SSIM=95.79%** | Có (cải thiện) |
| 2 | `2_UnifiedVisualAssetNet` | 11.79M | 87.50% | **99.00%** | **100.00%** | Có (cải thiện) |
| 3 | `3_UnifiedTableStructureNet` | 5.04M | F1=97.55%, Grid=100.0%, FP=0.0% | **F1=97.55%, Grid=100.0%, FP=0.0%** | **F1=97.66%, Grid=100.0%, FP=0.0%** | Giữ bản tốt nhất |
| 4 | `4_UnifiedTypographyNet` | 12.51M | B=96.3%, I=100.0%, U=100.0% | **B=97.4%, I=100.0%, U=100.0%** | **B=97.7%, I=99.5%, U=98.7%** | Có (cải thiện) |
| 5 | `5_UnifiedDocumentLayoutNet` | 9.44M | OrientPage=100.0% | **OrientPage=100.0%, Grp=100.0%, Ind=100.0% (0.51pt)** | **OrientPage=100.0%, Grp=100.0%, Ind=100.0% (0.49pt)** | Có (cải thiện) |
| 6 | `6_VietOCR_CameraSpecialist` | 22.37M | CharAcc=94.65% (CER=5.35%) | **CharAcc=94.91% (CER=5.09%)** | **CharAcc=92.72% (CER=7.28%)** | Có (cải thiện) |
