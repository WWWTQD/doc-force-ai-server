# Báo cáo Huấn luyện Sâu `Wave18_AllReal_DebrisPhotoGroupingPunct` — Toàn bộ `real` đến `real11` (6 Mô hình Hợp nhất ~79.37M tham số)

- **Bộ dữ liệu khai thác (11 tập độc lập)**: `real, real1, real3, real4, real5, real6, real7, real8, real9, real10, real11` (tách chặt `train / val / test`, chống rò rỉ dữ liệu).
- **Thời gian huấn luyện**: 104.5 phút tổng cộng cho cả 6 mô hình (Model #1–#2: 39.3p, #3: 15.2p, #4: 6.8p, #5: 6.2p, #6: 37.0p) trên `cpu` (100% thuần PyTorch, tuyệt đối không dùng thư viện hay mô hình ngoài).
- **Đột phá Wave 18**: (1) Tẩy sạch cặn bụi, chấm li ti & quầng xám bám sát quanh chữ (mở rộng `shadow_txt_zone` lên `bg < 188`, chống U-Net làm xám lại nền quanh chữ + bộ khử cặn 2 tầng 9px/14px) NHƯNG bảo toàn 100% độ nét ảnh chụp liên tục bằng Kênh B `compute_figure_protection_mask` (cho phép ảnh rộng tới 96.5% trang, khôi phục sắc nét 100% ảnh lịch tối s4/s5/s1/s6 để `UnifiedVisualAssetNet` bắt chuẩn 100%); (2) Sửa triệt để lỗi tách 1 câu/đoạn thụt đầu dòng thành 2 đoạn + câu hỏi đánh số `1./2./3.`, chuẩn hóa thụt lề đều bằng đường cơ sở tuyến tính `left_margin_at(y)` (bù nghiêng phối cảnh Theil-Sen), xóa sạch nhiễu `*italic*`/`**bold**` giữa câu và huấn luyện thêm 8,000 cặp gộp khó cho Model #5; (3) Huấn luyện đối chiếu cân bằng cả 9 dấu câu (`...`, `;`, `,`, `!`, `-`, `—`, `?`, `:`, `"`) và số đầu dòng `01..11.` cho Model #6.

| # | Mô hình | Tham số | Val Trước Train | Val Sau Train | Đánh giá Tập Test (độc lập) | Cập nhật checkpoint |
|---|---|---:|---|---|---|---|
| 1 | `1_DocumentRestorationUNet` | 18.22M | PSNR=20.94dB, SSIM=92.97% | **PSNR=21.11dB, SSIM=93.44%, Bg=99.3%** | **PSNR=20.38dB, SSIM=93.36%, Bg=99.0%** | Có (cải thiện) |
| 2 | `2_UnifiedVisualAssetNet` | 11.79M | 99.47% | **99.47%** | **98.16%** | Có (cải thiện) |
| 3 | `3_UnifiedTableStructureNet` | 5.04M | F1=69.92%, Dense=100.0%, Split=100.0% | **F1=70.04%, Dense=100.0%, Split=100.0%, Cell=99.9%** | **Grid=100.0%, Dense=100.0%, Split=100.0%, FP=0.0%, Cell=99.8%** | Có (cải thiện) |
| 4 | `4_UnifiedTypographyNet` | 12.51M | B=98.8%, I=98.5%, U=99.4%, S=99.0% | **B=98.8%, I=98.5%, U=99.4%, S=99.0%** | **B=97.9%, I=99.3%, U=99.1%, S=98.5%** | Giữ bản tốt nhất |
| 5 | `5_UnifiedDocumentLayoutNet` | 9.44M | OrientPage=100.0% | **OrientPage=100.0%, Grp=100.0%, Ind=100.0% (0.46pt)** | **OrientPage=94.8%, Grp=100.0%, Ind=100.0% (0.46pt)** | Có (cải thiện) |
| 6 | `6_VietOCR_CameraSpecialist` | 22.37M | CharAcc=96.96%, PunctF1=94.4%, SymH=0.84% | **CharAcc=97.30%, PunctF1=96.5%, DER=1.13%** | **CharAcc=97.18%, PunctF1=97.9%, SymH=0.00%** | Có (cải thiện) |
