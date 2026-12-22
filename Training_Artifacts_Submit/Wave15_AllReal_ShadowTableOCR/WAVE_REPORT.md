# Báo cáo Huấn luyện Sâu `Wave15_AllReal_ShadowTableOCR` — Toàn bộ `real` đến `real11` (6 Mô hình Hợp nhất ~79.37M tham số)

- **Bộ dữ liệu khai thác (11 tập độc lập)**: `real, real1, real3, real4, real5, real6, real7, real8, real9, real10, real11` (tách chặt `train / val / test`, chống rò rỉ dữ liệu).
- **Tổng thời gian huấn luyện (3 chặng liên tiếp)**: **188.7 phút** (`Model #1: 83.3 phút` + `Models #2–#5: 62.9 phút` + `Model #6: 42.5 phút`) trên `cpu` (100% thuần PyTorch, tuyệt đối không dùng thư viện hay mô hình ngoài).
- **Đột phá Wave 15**: (1) Chỉnh sáng vùng bóng tối trước khi làm sạch (cứu 100% chữ đọc được trong bóng tối đáy trang W3/W4 & chữ nhạt W1) + triệt tiêu quặng mảng tối nhỏ/chấm bụi; (2) Chặn nhận nhầm chữ nhạt thành hình ảnh; (3) Tách dứt khoát 2 bảng xếp chồng gần nhau (không gộp dòng tiêu đề giữa 2 bảng như W3) + huấn luyện lại đầu `TableCellLineBreakNet` 22,000 mẫu giữ đúng xuống dòng trong từng ô; (4) Chữ HOA/thường, Đậm/Nghiêng/Gạch chân + chống nhầm trang nghiêng thành Italic; (5) Bố cục & căn lề 4 hướng; (6) VietOCR chuẩn ngoặc kép `"..."`, số La Mã, chữ HOA/thường & nội dung ô bảng.

| # | Mô hình | Tham số | Val Trước Train | Val Sau Train | Đánh giá Tập Test (độc lập) | Cập nhật checkpoint |
|---|---|---:|---|---|---|---|
| 1 | `1_DocumentRestorationUNet` | 18.22M | PSNR=16.08dB, SSIM=86.52% | **PSNR=18.55dB, SSIM=91.37%, Bg=98.9%** | **PSNR=18.92dB, SSIM=91.66%, Bg=99.0%** | Có (cải thiện) |
| 2 | `2_UnifiedVisualAssetNet` | 11.79M | 93.71% | **96.29%** | **96.29%** | Có (cải thiện) |
| 3 | `3_UnifiedTableStructureNet` | 5.04M | F1=87.45%, Split=62% | **F1=88.36%, Grid=95.83%, FP=0.0%, Split=100%, Cell=99.9%** | **F1=84.32%, Grid=100.0%, FP=0.0%, Split=100%, Cell=99.9%** | Có (cải thiện) |
| 4 | `4_UnifiedTypographyNet` | 12.51M | B=97.8%, I=99.4%, U=99.6%, S=99.7% | **B=98.2%, I=99.3%, U=99.4%, S=99.9%** | **B=97.8%, I=99.3%, U=99.3%, S=99.3%** | Có (cải thiện) |
| 5 | `5_UnifiedDocumentLayoutNet` | 9.44M | OrientPage=98.4% | **OrientPage=98.4%, Grp=100.0%, Ind=100.0% (0.17pt)** | **OrientPage=97.5%, Grp=100.0%, Ind=100.0% (0.18pt)** | Có (cải thiện) |
| 6 | `6_VietOCR_CameraSpecialist` | 22.37M | CharAcc=95.65%, Upper=86.1% | **CharAcc=97.14%, Upper=90.6%, DER=0.66%** | **CharAcc=96.87%, Upper=86.4%, DER=0.80%** | Có (cải thiện) |