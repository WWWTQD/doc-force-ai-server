# Báo cáo Huấn luyện Sâu & Chính xác Toàn diện `Wave14_AllReal_PrecisionClean` — Toàn bộ `real` đến `real11` (6 Mô hình Hợp nhất ~79.37M tham số)

- **Bộ dữ liệu khai thác (11 tập độc lập)**: `real, real1, real3, real4, real5, real6, real7, real8, real9, real10, real11` (tách chặt `train / val / test`, chống rò rỉ dữ liệu).
- **Thời gian hoàn tất**: 170.2 phút tổng cộng (Model #1: 76.1p + Models #2–#5: 63.5p + Model #6: 30.6p) trên `cpu` (100% thuần PyTorch, tuyệt đối không dùng thư viện hay mô hình có sẵn ngoài hệ thống).
- **Đột phá Wave 14**: (1) Làm sạch toàn diện sâu (tẩy sạch thẻ đen rìa trang, vệt xấp giấy cong đáy trang, giữ nguyên chữ trong bóng tối & bảo toàn mịn ảnh đơn sắc Raspberry Pi); (2) Ảnh đơn sắc + logo/biểu đồ/chữ ký + hard-negatives; (3) Bảng TSR thật + bảng cụt đáy + đường kẻ ngang phân cách chân/giữa trang 100%; (4) 4,200 mẫu kiểu chữ gồm CHỮ HOA Đậm/Nghiêng/Gạch chân + thơ nghiêng không đậm; (5) 22,000 mẫu Grouping & 22,000 mẫu Căn lề 4 hướng / Thụt lề `leftIndentPt`; (6) Chuyên sâu CHỮ HOA tiếng Việt có dấu (toàn dòng & xen giữa câu) + ký hiệu đặc biệt.

| # | Mô hình | Tham số | Val Trước Train | Val Sau Train | Đánh giá Tập Test (độc lập) | Cập nhật checkpoint |
|---|---|---:|---|---|---|---|
| 1 | `1_DocumentRestorationUNet` | 18.22M | PSNR=23.81dB, SSIM=94.28% | **PSNR=23.98dB, SSIM=94.37%, Bg=99.2%** | **PSNR=23.80dB, SSIM=93.34%, Bg=99.0%** | Có (cải thiện) |
| 2 | `2_UnifiedVisualAssetNet` | 11.79M | 92.29% | **95.43%** | **95.71%** | Có (cải thiện) |
| 3 | `3_UnifiedTableStructureNet` | 5.04M | F1=72.03%, Grid=100.0%, Div=92% | **F1=88.33%, Grid=100.0%, FP=0.0%, Div=92%** | **F1=91.05%, Grid=100.0%, FP=0.0%, Div=92%, Cell=100.0%** | Có (cải thiện) |
| 4 | `4_UnifiedTypographyNet` | 12.51M | B=99.0%, I=99.6%, U=99.4%, S=99.0% | **B=99.3%, I=99.7%, U=99.6%, S=98.8%** | **B=98.9%, I=99.3%, U=98.8%, S=99.6%** | Có (cải thiện) |
| 5 | `5_UnifiedDocumentLayoutNet` | 9.44M | OrientPage=100.0% | **OrientPage=100.0%, Grp=100.0%, Ind=100.0% (0.24pt)** | **OrientPage=95.0%, Grp=100.0%, Ind=100.0% (0.23pt)** | Có (cải thiện) |
| 6 | `6_VietOCR_CameraSpecialist` | 22.37M | CharAcc=95.78%, Upper=81.0% | **CharAcc=97.31%, Upper=87.8%, DER=0.58%** | **CharAcc=96.37%, Upper=84.4%, DER=1.06%** | Có (cải thiện) |