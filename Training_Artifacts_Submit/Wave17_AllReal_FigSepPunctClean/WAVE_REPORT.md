# Báo cáo Huấn luyện Sâu `Wave17_AllReal_FigSepPunctClean` — Toàn bộ `real` đến `real11` (6 Mô hình Hợp nhất ~79.37M tham số)

- **Bộ dữ liệu khai thác (11 tập độc lập)**: `real, real1, real3, real4, real5, real6, real7, real8, real9, real10, real11` (tách chặt `train / val / test`, chống rò rỉ dữ liệu).
- **Tổng thời gian huấn luyện Wave 17 (6 mô hình)**: ~195 phút trên `cpu` (chặng cuối Model #6: 40.1 phút; 100% thuần PyTorch, tuyệt đối không dùng thư viện hay mô hình ngoài).
- **Đột phá Wave 17**: (1) Tách bạch 100% ảnh minh họa khỏi mọi dòng chữ/khổ thơ (chặn khổ thơ vào `compute_figure_protection_mask`, lọc text trước khi gộp `fig_group`, bóc tối đa 12 dòng + bộ cắt khe trắng thị giác, kèm huấn luyện mẫu âm khổ thơ in nghiêng cho Model #2); (2) Cải thiện bản làm sạch toàn diện (tắt cắt biên thô trước U-Net, quét sạch mép xấp giấy đáy bị tách rời sau dewarp & gai đen rìa trái, bảo toàn mượt sắc độ bán sắc khuôn mặt/phong cảnh trong ảnh minh họa, giảm bết nét chữ nghiêng); (3) Nâng cao độ chính xác dấu câu `!`, `..!`, `-`, `—`, `...` và dấu thanh tiếng Việt trên chữ in nghiêng cho Model #6 (`VietOCR_CameraSpecialist`), triệt tiêu chèn ký hiệu rác `@` và nhầm `!` → `-`/`/`/`)`.

| # | Mô hình | Tham số | Val Trước Train | Val Sau Train | Đánh giá Tập Test (độc lập) | Cập nhật checkpoint |
|---|---|---:|---|---|---|---|
| 1 | `1_DocumentRestorationUNet` | 18.22M | PSNR=22.31dB, SSIM=95.52% | **PSNR=22.31dB, SSIM=95.52%, Bg=99.2%** | **PSNR=23.81dB, SSIM=95.84%, Bg=98.9%** | Giữ bản tốt nhất |
| 2 | `2_UnifiedVisualAssetNet` | 11.79M | 98.16% (val_loss=0.0782) | **98.68% (val_loss=0.0524)** | **99.21%** | Có (cải thiện ở lượt 1) |
| 3 | `3_UnifiedTableStructureNet` | 5.04M | F1=69.83%, Dense=100.0%, Split=100.0% | **F1=69.92%, Dense=100.0%, Split=100.0%, Cell=99.9%** | **Grid=100.0%, Dense=100.0%, Split=100.0%, FP=0.0%, Cell=99.8%** | Có (cải thiện) |
| 4 | `4_UnifiedTypographyNet` | 12.51M | B=98.8%, I=98.5%, U=99.4%, S=99.0% | **B=98.8%, I=98.5%, U=99.4%, S=99.0%** | **B=97.9%, I=99.3%, U=99.1%, S=98.5%** | Giữ bản tốt nhất |
| 5 | `5_UnifiedDocumentLayoutNet` | 9.44M | OrientPage=100.0% | **OrientPage=100.0%, Grp=100.0%, Ind=100.0% (0.44pt)** | **OrientPage=95.8%, Grp=100.0%, Ind=100.0% (0.45pt)** | Có (cải thiện) |
| 6 | `6_VietOCR_CameraSpecialist` | 22.37M | CharAcc=96.09%, Punct=58.1%, DER=1.01%, SymH=0.00% | **CharAcc=97.18%, Punct=91.9%, DER=0.69%, SymH=0.00%** | **CharAcc=97.03%, Punct=95.4%, SymH=0.00%** | Có (cải thiện vượt bậc) |
