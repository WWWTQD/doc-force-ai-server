# Báo cáo Huấn luyện Sâu `Wave16_AllReal_BrightenFirstClean` — Toàn bộ `real` đến `real11` (6 Mô hình Hợp nhất ~79.37M tham số)

- **Bộ dữ liệu khai thác (11 tập độc lập)**: `real, real1, real3, real4, real5, real6, real7, real8, real9, real10, real11` (tách chặt `train / val / test`, chống rò rỉ dữ liệu).
- **Tổng thời gian huấn luyện Wave 16 (6 mô hình)**: ~263 phút trên `cpu` (chặng cuối xác thực nền giấy trắng Model #6: 43.1 phút; 100% thuần PyTorch, tuyệt đối không dùng thư viện hay mô hình ngoài).
- **Đột phá Wave 16**: (1) Kiến trúc 3 bước Làm sáng vùng tối trước → Nhận diện chữ đọc được trong vùng tối (ngưỡng tách nhiễu ISP mặt bàn `drop_dn <= 17` vs chữ vùng tối `drop_dn = 25..132`) → Tẩy sạch 100% bàn tay, vết bẩn, mép xấp giấy cong ngoài vùng chữ; (2) Tách riêng 100% tiêu đề & chú thích ảnh khỏi khung ảnh (`CỐ TÌM QUÊN`, `Ảnh thiết bị...`, `Hình 3.3:...`) kèm mẫu âm khó cho Model #2; (3) Sửa triệt để lỗi `TableLineNet` + huấn luyện bảng lịch dày `6..10 cột x 7..11 hàng` + đọc bù trực tiếp từng ô có mực; (4) Chống in đậm ảo trên đoạn văn đều chữ; (5) Bố cục & căn lề 4 hướng; (6) Triệt tiêu chèn ký hiệu rác vào văn xuôi + nâng chính xác chữ vùng tối & ô bảng.

| # | Mô hình | Tham số | Val Trước Train | Val Sau Train | Đánh giá Tập Test (độc lập) | Cập nhật checkpoint |
|---|---|---:|---|---|---|---|
| 1 | `1_DocumentRestorationUNet` | 18.22M | PSNR=22.74dB, SSIM=95.46% | **PSNR=23.11dB, SSIM=95.80%, Bg=99.2%** | **PSNR=23.68dB, SSIM=95.63%, Bg=98.9%** | Có (cải thiện) |
| 2 | `2_UnifiedVisualAssetNet` | 11.79M | 93.43% | **98.86%** | **97.14%** | Có (cải thiện) |
| 3 | `3_UnifiedTableStructureNet` | 5.04M | F1=64.71%, Dense=100.0%, Split=100.0% | **F1=69.83%, Dense=100.0%, Split=100.0%, Cell=99.8%** | **Grid=100.0%, Dense=100.0%, Split=100.0%, FP=0.0%, Cell=99.8%** | Có (cải thiện) |
| 4 | `4_UnifiedTypographyNet` | 12.51M | B=97.4%, I=98.5%, U=99.1%, S=98.7% | **B=98.8%, I=98.5%, U=99.4%, S=99.0%** | **B=97.9%, I=99.3%, U=99.1%, S=98.5%** | Có (cải thiện) |
| 5 | `5_UnifiedDocumentLayoutNet` | 9.44M | OrientPage=100.0% | **OrientPage=100.0%, Grp=100.0%, Ind=100.0% (0.86pt)** | **OrientPage=95.8%, Grp=100.0%, Ind=100.0% (0.86pt)** | Có (cải thiện) |
| 6 | `6_VietOCR_CameraSpecialist` | 22.37M | SymH=1.60% (trước Wave 16) → Val sạch: CharAcc=97.48%, SymH=0.00% | **CharAcc=97.48%, SymH=0.00%, DER=0.82%** | **CharAcc=97.00%, SymH=0.00%, DER=0.62%, Upper=91.76%** | Có (cải thiện ở lượt 1: SymH 1.60%→0.00%; lượt 2 giữ bản tốt nhất) |
