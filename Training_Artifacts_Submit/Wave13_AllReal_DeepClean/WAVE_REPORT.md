# Báo cáo Huấn luyện Sâu & Làm sạch Toàn diện `Wave13_AllReal_DeepClean` — Toàn bộ `real` đến `real11` (6 Mô hình Hợp nhất ~79.37M tham số)

- **Bộ dữ liệu khai thác (11 tập độc lập)**: `real, real1, real3, real4, real5, real6, real7, real8, real9, real10, real11` (tách chặt `train / val / test`, chống rò rỉ dữ liệu).
- **Thời gian hoàn tất**: 310.7 phút trên `cpu` (100% thuần PyTorch, tuyệt đối không dùng thư viện hay mô hình có sẵn ngoài hệ thống).
- **Đột phá Wave 13**: (1) Mở khóa 96% `DocumentRestorationUNet` gồm ASPP bottleneck & AttentionGates với `DocumentCleanLoss` đa tỉ lệ; (2) Lọc thuần độ tinh khiết 5 lớp ảnh/logo/biểu đồ/chữ ký; (3) Ink-Snapping đường kẻ bảng TSR thật + crop bám nét kẻ; (4) 3,600 mẫu kiểu chữ sạch trên nền giấy thật; (5) Lọc trang văn bản đứng + 18,000 mẫu Grouping & Indent/Align 4 hướng; (6) Lọc đồng thuận kép Base+FT loại sạch 100% nhãn OCR nhiễu cũ.

| # | Mô hình | Tham số | Val Trước Train | Val Sau Train | Đánh giá Tập Test (độc lập) | Cập nhật checkpoint |
|---|---|---:|---|---|---|---|
| 1 | `1_DocumentRestorationUNet` | 18.22M | PSNR=23.03dB, SSIM=92.86% | **PSNR=25.19dB, SSIM=94.79%, Bg=99.3%** | **PSNR=24.42dB, SSIM=93.73%, Bg=99.1%** | Có (cải thiện) |
| 2 | `2_UnifiedVisualAssetNet` | 11.79M | 96.00% | **96.33%** | **96.67%** | Có (cải thiện) |
| 3 | `3_UnifiedTableStructureNet` | 5.04M | F1=91.97%, Grid=100.0%, Div=83% | **F1=91.69%, Grid=100.0%, FP=0.0%, Div=92%** | **F1=90.78%, Grid=100.0%, FP=2.94%, Div=92%, Cell=100.0%** | Có (cải thiện) |
| 4 | `4_UnifiedTypographyNet` | 12.51M | B=98.1%, I=99.2%, U=99.5%, S=99.2% | **B=98.8%, I=99.4%, U=99.7%, S=99.4%** | **B=97.8%, I=98.6%, U=98.6%, S=99.2%** | Có (cải thiện) |
| 5 | `5_UnifiedDocumentLayoutNet` | 9.44M | OrientPage=100.0% | **OrientPage=100.0%, Grp=100.0%, Ind=100.0% (0.30pt)** | **OrientPage=96.5%, Grp=100.0%, Ind=100.0% (0.33pt)** | Có (cải thiện) |
| 6 | `6_VietOCR_CameraSpecialist` | 22.37M | CharAcc=97.57% (CER=2.43%) | **CharAcc=97.74% (CER=2.26%, DER=0.20%)** | **CharAcc=97.20% (CER=2.80%, DER=0.39%)** | Có (cải thiện) |
