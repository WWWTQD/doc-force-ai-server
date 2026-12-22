# Báo cáo Huấn luyện Wave 19 — Đọc chữ Vùng tối, Dấu gạch ngang, Bảng (Thụt dòng ô), Xuống dòng/Thụt lề & Typography

- **Thời gian hoàn tất**: `53.98 phút` | **Tập dữ liệu**: `11` bộ dataset thực tế (`real` .. `real11`, 0% data leakage)
- **Kiến trúc**: 100% thuần PyTorch tự huấn luyện, không dùng thư viện ngoài.

| Mô hình | Tham số | Val Trước | Val Sau Wave 19 | Kết quả Test Độc lập |
|---|---:|---|---|---|
| `3_UnifiedTableStructureNet` | 5.04M | F1=64.61%, Grid=68.2%, Dense=81.2% | F1=70.64%, Grid=100.0%, Dense=100.0%, Cell=100.00% | Grid=100.0%, Dense=100.0%, Split=100.0%, Div=91.7%, FP=0.0%, Cell=99.90% |
| `4_UnifiedTypographyNet` | 12.51M | B=93.8%, I=98.5%, U=99.2% | B=95.3%, I=99.6%, U=99.2% | B=96.5%, I=99.3%, U=98.8%, S=99.3%, MAE=1.60pt |
| `5_UnifiedDocumentLayoutNet` | 9.44M | OrientPage=100.0% | OrientPage=100.0%, Grp=100.0%, Ind=100.0% | OrientPage=94.8%, Grp=100.0%, Ind=100.0% (0.51pt) |
| `6_VietOCR_CameraSpecialist` | 22.37M | CharAcc=84.82%, Dark=72.30%, DashF1=92.0% | CharAcc=97.38%, Dark=97.28%, DashF1=98.3% | CharAcc=95.09%, Dark=93.23%, DashF1=96.6%, PunctF1=93.9% |
