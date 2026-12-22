# Doc Forge — Thư mục Trọng số Mô hình AI (`models/`)

Thư mục này chứa duy nhất **7 mô hình cốt lõi** đang hoạt động trực tiếp trong hệ thống AI Worker (100% tự huấn luyện / tinh chỉnh trên 11 bộ dataset thực tế `real` .. `real11` của máy quét Doc Forge):

| # | Tên file trọng số | Kiến trúc | Tham số | Nhiệm vụ chính |
|---:|---|---|---:|---|
| 1 | `document_detector_net.pth` | `DocumentCornerSegNet` (CoordConv SE-ResUNet + 4-Corner Head, thuần PyTorch tự train từ đầu) | 5.25M | Phát hiện 4 góc & phân đoạn vùng tờ giấy để cắt và nắn phẳng phối cảnh |
| 2 | `restoration_best.pth` | `DocumentRestorationUNet v6` (thuần PyTorch tự train) | 18.23M | Làm sáng vùng tối, khử bóng đổ, xóa vết bẩn/gáy sách, bảo toàn nét chữ & ảnh minh họa |
| 3 | `unified_visual_asset_net.pth` | `UnifiedVisualAssetNet` (Wide SE-ResNet, thuần PyTorch tự train) | 12.02M | Phân loại & tách vùng Logo/Con dấu, Hình ảnh minh họa, Biểu đồ/Sơ đồ, Chữ ký |
| 4 | `unified_table_net.pth` | `UnifiedTableStructureNet` (Multi-head CNN + ResGatedMLP, thuần PyTorch tự train) | 5.20M | Nhận diện lưới đường kẻ bảng (có kẻ/không kẻ) & tách xuống dòng trong từng ô |
| 5 | `unified_typography_net.pth` | `UnifiedTypographyNet` (Wide SE-ResNet Multi-Task, thuần PyTorch tự train) | 12.66M | Nhận diện chữ in đậm, in nghiêng, gạch chân, họ font Serif/Sans và cỡ chữ (pt) |
| 6 | `unified_layout_net.pth` | `UnifiedDocumentLayoutNet` (SE-ResNet + ResGatedMLP, thuần PyTorch tự train) | 9.24M | Định hướng xoay 4 chiều (0°/90°/180°/270°), gộp đoạn/tiêu đề, thụt lề & căn chỉnh 4 hướng |
| 7 | `vietocr_camera_ft.pth` + `vietocr_vgg_seq2seq_cfg.yml` | `VietOCR Camera v4` (VGG-Seq2Seq fine-tuned trên dữ liệu camera thực tế) | 22.40M | Nhận dạng chuỗi văn bản tiếng Việt đầy đủ dấu thanh & ký tự đặc biệt |

Kết hợp cùng **PaddleOCR** cho bước phát hiện vị trí đa giác dòng chữ (`text detection`). Toàn bộ minh chứng huấn luyện 4 nhóm được lưu tại `Training_Artifacts_Submit/`.
