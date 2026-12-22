# Tổng hợp 12 Bộ Dataset Đa Tác Vụ Chuẩn Hóa (`real` → `real11`)

![All Datasets Overview](datasets_7sets_overview.png)

## 1. Bảng thống kê 12 bộ dataset (Sẵn sàng huấn luyện từng đợt & trình bày báo cáo)

| Bộ Dataset | Ảnh gốc | Train / Val / Test | Augment Train | Tổng trang | Layout Boxes (8 lớp) | Bảng TSR (HTML/JSON) | Dòng OCR UTF-8 | Kiểm định trùng nguồn |
|---|---:|---|---:|---:|---:|---:|---:|---|
| [`real`](real/README.md) | 30 | 22 / 4 / 4 | +44 | **74** | 533 | 0 | 270 | Sạch (0% trùng) |
| [`real1`](real1/README.md) | 52 | 39 / 6 / 7 | +78 | **130** | 712 | 2 | 467 | Sạch (0% trùng) |
| [`real2`](real2/README.md) | 52 | 39 / 6 / 7 | +78 | **130** | 712 | 2 | 467 | Trùng nguồn `real1` |
| [`real3`](real3/README.md) | 45 | 34 / 6 / 5 | +68 | **113** | 519 | 0 | 450 | Sạch (0% trùng) |
| [`real4`](real4/README.md) | 45 | 34 / 6 / 5 | +68 | **113** | 579 | 1 | 446 | Sạch (0% trùng) |
| [`real5`](real5/README.md) | 45 | 34 / 6 / 5 | +68 | **113** | 870 | 0 | 450 | Sạch (0% trùng) |
| [`real6`](real6/README.md) | 70 | 52 / 9 / 9 | +104 | **174** | 1454 | 10 | 695 | Sạch (0% trùng) |
| [`real7`](real7/README.md) | 100 | 75 / 12 / 13 | +150 | **250** | 674 | 0 | 591 | Sạch (0% trùng) |
| [`real8`](real8/README.md) | 100 | 75 / 12 / 13 | +150 | **250** | 629 | 4 | 590 | Sạch (0% trùng) |
| [`real9`](real9/README.md) | 110 | 82 / 14 / 14 | +164 | **274** | 846 | 0 | 658 | Sạch (0% trùng) |
| [`real10`](real10/README.md) | 150 | 112 / 19 / 19 | +224 | **374** | 1291 | 2 | 888 | Sạch (0% trùng) |
| [`real11`](real11/README.md) | 293 | 220 / 37 / 36 | +440 | **733** | 4281 | 42 | 1684 | Sạch (0% trùng) |
| **TỔNG 12 BỘ** | **1092** (1040 duy nhất) | — | **+1636** | **2728** | **13100** | **63** | **7656** | Đã kiểm định SHA-256 |

## 2. Phân bố 8 lớp Bố cục cộng dồn trên cả 12 bộ dataset
| Lớp Layout | Tổng số nhãn |
|---|---:|
| `Title` | 4635 |
| `Paragraph` | 5654 |
| `Table` | 63 |
| `Image` | 207 |
| `Header` | 1219 |
| `Footer` | 579 |
| `List` | 105 |
| `Caption` | 638 |
