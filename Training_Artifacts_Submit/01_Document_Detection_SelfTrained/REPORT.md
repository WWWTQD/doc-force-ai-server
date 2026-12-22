# Báo cáo Huấn luyện Mô hình Phát hiện & Cắt Tờ Giấy (`DocumentCornerSegNet`)

- **Kiến trúc**: `DocumentCornerSegNet` (CoordConv SE-ResUNet + Direct 4-Corner Regression Head), **100% thuần PyTorch tự huấn luyện từ đầu (from scratch)** — KHÔNG sử dụng mô hình có sẵn.
- **Số tham số**: `5,248,781` (5.25M params) | **Tốc độ suy luận CPU**: `30.4 ms/ảnh`
- **Dữ liệu huấn luyện**: Toàn bộ 11 bộ dataset thực tế `real` .. `real11` (`0%` rò rỉ dữ liệu giữa Train / Val / Test):
  - Train unique: `779` ảnh gốc (tăng cường phối cảnh bàn làm việc 15°–34°, đổ bóng, vân gỗ, nền tối/sáng -> `8,192` lượt mẫu huấn luyện)
  - Validation: `262` mẫu (`131` ảnh máy quét thật + `131` ảnh nghiêng nền bàn)
  - Test độc lập: `260` mẫu (`130` ảnh máy quét thật + `130` ảnh nghiêng nền bàn)
- **Epoch tốt nhất**: Epoch `15/16` | Thời gian huấn luyện: `26.41 phút`

## Kết quả Đánh giá Chính thức

| Chỉ số đánh giá | Tập Validation | Tập Test (Độc lập) |
|---|---:|---:|
| **Mask IoU (%)** | **94.99%** | **94.60%** |
| **4-Corner Quad IoU tổng thể (%)** | **94.21%** | **93.98%** |
| — Quad IoU trên ảnh máy quét thật (%) | 96.74% | 94.75% |
| — Quad IoU trên ảnh nghiêng nền bàn (%) | 91.68% | 93.21% |
| **Pixel F1-Score (%)** | **97.11%** | **97.02%** |
| **Tỷ lệ phát hiện đạt IoU ≥ 75% (%)** | **97.71%** | **97.31%** |
| **Tỷ lệ phát hiện đạt IoU ≥ 90% (%)** | **86.64%** | **86.92%** |
| **Sai số trung bình 4 góc (% kích thước ảnh)** | 1.99% | 2.16% |

## Danh mục Minh chứng Báo cáo (4 Nhóm)
1. **Số liệu từng epoch & cấu hình**: `args.yaml`, `results.csv`, `train_log.txt`
2. **Biểu đồ Loss & Phần trăm (%)**: `results.png`, `PR_curve.png`, `F1_curve.png`, `P_curve.png`, `R_curve.png`
3. **Ma trận nhầm lẫn**: `confusion_matrix.png`, `confusion_matrix_normalized.png`
4. **Ảnh đối chiếu & Kiểm thử Test**: `val_batch0_labels.jpg`, `val_batch0_pred.jpg`, `test_evaluation/`, `weights/best.pth`
