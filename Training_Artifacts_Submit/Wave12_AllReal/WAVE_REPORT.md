# Báo cáo Huấn luyện Hợp nhất `Wave12_AllReal` — Khai thác Toàn bộ `real` đến `real11` (6 Mô hình Hợp nhất ~79.37M tham số)

- **Bộ dữ liệu khai thác (11 tập độc lập)**: `real, real1, real3, real4, real5, real6, real7, real8, real9, real10, real11` (tách chặt `train / val / test`, chống rò rỉ dữ liệu).
- **Thời gian hoàn tất**: 160.3 phút trên `cpu` (100% thuần PyTorch, tuyệt đối không dùng thư viện hay mô hình có sẵn ngoài hệ thống).
- **Bảo toàn trọng số**: Chỉ cập nhật checkpoint gốc trong `models/` khi chỉ số Validation cải thiện thực sự.

| # | Mô hình | Tham số | Val Trước Train | Val Sau Train | Đánh giá Tập Test (độc lập) | Cập nhật checkpoint |
|---|---|---:|---|---|---|---|
| 1 | `1_DocumentRestorationUNet` | 18.22M | PSNR=23.50dB, SSIM=92.27% | **PSNR=24.41dB, SSIM=93.04%** | **PSNR=22.67dB, SSIM=91.88%** | Có (cải thiện) |
| 2 | `2_UnifiedVisualAssetNet` | 11.79M | 92.40% | **97.20%** | **95.60%** | Có (cải thiện) |
| 3 | `3_UnifiedTableStructureNet` | 5.04M | F1=93.61%, Grid=100.0%, Div=83% | **F1=91.15%, Grid=100.0%, FP=0.0%, Div=100%** | **F1=88.38%, Grid=95.83%, FP=0.0%, Div=100%, Cell=100.0%** | Có (cải thiện) |
| 4 | `4_UnifiedTypographyNet` | 12.51M | B=96.7%, I=98.0%, U=97.3%, S=95.8% | **B=98.5%, I=99.7%, U=99.3%, S=98.5%** | **B=97.2%, I=98.3%, U=99.2%, S=99.0%** | Có (cải thiện) |
| 5 | `5_UnifiedDocumentLayoutNet` | 9.44M | OrientPage=93.0% | **OrientPage=95.3%, Grp=100.0%, Ind=100.0% (0.31pt)** | **OrientPage=91.5%, Grp=100.0%, Ind=100.0% (0.31pt)** | Có (cải thiện) |
| 6 | `6_VietOCR_CameraSpecialist` | 22.37M | CharAcc=94.72% (CER=5.28%) | **CharAcc=95.59% (CER=4.41%, DER=0.55%)** | **CharAcc=95.58% (CER=4.42%, DER=0.46%)** | Có (cải thiện) |
