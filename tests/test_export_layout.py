import io
import docx

from worker.export_layout import (
    classify_row_columns,
    generate_docx_from_snapshot,
    generate_pdf_from_snapshot,
    group_blocks_into_rows,
    is_right_half_signature_block,
)


def _sample_certificate_blocks():
    return [
        {
            "id": "b-1",
            "type": "heading",
            "order": 1,
            "bbox": [310, 140, 820, 185],
            "text": "ĐẠI HỌC ĐÀ NẴNG",
            "confidence": 0.98,
            "style": {"bold": True, "fontSizePt": 13.0, "textAlign": "center"},
        },
        {
            "id": "b-2",
            "type": "heading",
            "order": 2,
            "bbox": [1120, 138, 2240, 184],
            "text": "CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM",
            "confidence": 0.99,
            "style": {"bold": True, "fontSizePt": 13.0, "textAlign": "center"},
        },
        {
            "id": "b-3",
            "type": "heading",
            "order": 3,
            "bbox": [240, 195, 910, 240],
            "text": "TRƯỜNG ĐẠI HỌC BÁCH KHOA",
            "confidence": 0.98,
            "style": {"bold": True, "underline": True, "fontSizePt": 13.0, "textAlign": "center"},
        },
        {
            "id": "b-4",
            "type": "heading",
            "order": 4,
            "bbox": [1260, 196, 2090, 242],
            "text": "Độc lập - Tự do - Hạnh phúc",
            "confidence": 0.98,
            "style": {"bold": True, "underline": True, "fontSizePt": 13.0, "textAlign": "center"},
        },
        {
            "id": "b-5",
            "type": "heading",
            "order": 5,
            "bbox": [460, 390, 2120, 445],
            "text": "TRƯỜNG ĐẠI HỌC BÁCH KHOA - ĐẠI HỌC ĐÀ NẴNG",
            "confidence": 0.98,
            "style": {"bold": True, "fontSizePt": 16.0, "textAlign": "center"},
        },
        {
            "id": "b-6",
            "type": "heading",
            "order": 6,
            "bbox": [1100, 465, 1480, 520],
            "text": "XÁC NHẬN",
            "confidence": 0.99,
            "style": {"bold": True, "fontSizePt": 15.5, "textAlign": "center"},
        },
        {
            "id": "b-7",
            "type": "paragraph",
            "order": 7,
            "bbox": [240, 620, 880, 665],
            "text": "Ông/bà: Nguyễn Văn A",
            "confidence": 0.97,
            "style": {"fontSizePt": 13.0, "textAlign": "left"},
        },
        {
            "id": "b-8",
            "type": "paragraph",
            "order": 8,
            "bbox": [1050, 619, 1590, 664],
            "text": "Sinh ngày: 01/01/2006",
            "confidence": 0.97,
            "style": {"fontSizePt": 13.0, "textAlign": "left"},
        },
        {
            "id": "b-9",
            "type": "paragraph",
            "order": 9,
            "bbox": [1820, 621, 2240, 665],
            "text": "Giới tính: Nam",
            "confidence": 0.97,
            "style": {"fontSizePt": 13.0, "textAlign": "left"},
        },
        {
            "id": "b-10",
            "type": "paragraph",
            "order": 10,
            "bbox": [240, 740, 2290, 860],
            "text": "Đã trúng tuyển và nhập học tại Trường Đại học Bách khoa năm 2024 với thông tin chi tiết như sau:",
            "confidence": 0.96,
            "style": {"fontSizePt": 13.0, "textAlign": "justify", "isIndented": False},
        },
        {
            "id": "b-11",
            "type": "paragraph",
            "order": 11,
            "bbox": [240, 890, 760, 936],
            "text": "- Lớp: 24T_DT1",
            "confidence": 0.95,
            "style": {"fontSizePt": 13.0, "textAlign": "left"},
        },
        {
            "id": "b-12",
            "type": "paragraph",
            "order": 12,
            "bbox": [1120, 891, 2200, 936],
            "text": "thuộc khoa: Công nghệ thông tin",
            "confidence": 0.95,
            "style": {"fontSizePt": 13.0, "textAlign": "left"},
        },
        {
            "id": "b-13",
            "type": "paragraph",
            "order": 13,
            "bbox": [240, 960, 950, 1005],
            "text": "- Khóa học: 2024 - 2028",
            "confidence": 0.96,
            "style": {"fontSizePt": 13.0, "textAlign": "left"},
        },
        {
            "id": "b-14",
            "type": "paragraph",
            "order": 14,
            "bbox": [340, 1040, 2290, 1140],
            "text": "Đoạn văn bản thụt đầu dòng bình thường kéo dài hết chiều ngang cột chữ.",
            "confidence": 0.97,
            "style": {"fontSizePt": 13.0, "textAlign": "justify", "isIndented": True},
        },
        {
            "id": "b-15",
            "type": "paragraph",
            "order": 15,
            "bbox": [1320, 1800, 2190, 1848],
            "text": "Đà Nẵng, ngày 27 tháng 8 năm 2024",
            "confidence": 0.97,
            "style": {"fontSizePt": 13.0, "italic": True, "textAlign": "right"},
        },
        {
            "id": "b-16",
            "type": "paragraph",
            "order": 16,
            "bbox": [1460, 1865, 2040, 1910],
            "text": "TL. HIỆU TRƯỞNG",
            "confidence": 0.98,
            "style": {"fontSizePt": 13.0, "bold": True, "textAlign": "right"},
        },
        {
            "id": "b-17",
            "type": "paragraph",
            "order": 17,
            "bbox": [1470, 2190, 2030, 2240],
            "text": "TS. Huỳnh Hữu Hưng",
            "confidence": 0.98,
            "style": {"fontSizePt": 13.0, "bold": True, "textAlign": "right"},
        },
    ]


def test_group_and_classify_horizontal_rows():
    blocks = _sample_certificate_blocks()
    metrics, rows = group_blocks_into_rows(blocks, 2576, 3632)

    assert len(rows[0]) == 2
    assert rows[0][0]["text"] == "ĐẠI HỌC ĐÀ NẴNG"
    assert rows[0][1]["text"] == "CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM"
    mode0, specs0 = classify_row_columns(rows[0], metrics)
    assert mode0 == "center_pair"
    assert abs(sum(w for w, _ in specs0) - 1.0) < 1e-6

    # Row with 3 form fields
    form_rows = [r for r in rows if len(r) == 3]
    assert len(form_rows) == 1
    assert [b["text"].split(":")[0] for b in form_rows[0]] == ["Ông/bà", "Sinh ngày", "Giới tính"]
    mode_f, specs_f = classify_row_columns(form_rows[0], metrics)
    assert mode_f == "form_grid"
    assert [a for _, a in specs_f] == ["left", "left", "left"]

    # Standalone signature detection
    assert is_right_half_signature_block(blocks[-1], metrics) is True
    assert is_right_half_signature_block(blocks[4], metrics) is False


def test_generate_docx_and_pdf_preserve_multicolumn_and_signature():
    blocks = _sample_certificate_blocks()
    snapshot = {
        "documentId": "test-doc",
        "title": "Giay_xac_nhan",
        "pages": [
            {
                "pageNumber": 1,
                "layout": {
                    "schemaVersion": 1,
                    "pageNumber": 1,
                    "width": 2576,
                    "height": 3632,
                    "blocks": blocks,
                },
            }
        ],
    }

    docx_bytes = generate_docx_from_snapshot(snapshot)
    assert len(docx_bytes) > 2000
    parsed = docx.Document(io.BytesIO(docx_bytes))
    # 1) Quốc hiệu table (2x2), 2) Ông/bà table (1x3), 3) - Lớp | thuộc khoa table (1x2)
    assert len(parsed.tables) == 3
    assert parsed.tables[0].rows[0].cells[0].text.strip() == "ĐẠI HỌC ĐÀ NẴNG"
    assert parsed.tables[0].rows[0].cells[1].text.strip() == "CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM"
    assert len(parsed.tables[1].columns) == 3
    assert parsed.tables[2].rows[0].cells[1].text.strip() == "thuộc khoa: Công nghệ thông tin"

    sig_paras = [p for p in parsed.paragraphs if "Huỳnh Hữu Hưng" in p.text]
    assert len(sig_paras) == 1
    assert sig_paras[0].paragraph_format.left_indent is not None
    assert sig_paras[0].paragraph_format.space_before.pt >= 30

    bullet_paras = [p for p in parsed.paragraphs if "Khóa học" in p.text]
    assert len(bullet_paras) == 1
    assert bullet_paras[0].paragraph_format.first_line_indent is None

    indented_paras = [p for p in parsed.paragraphs if "thụt đầu dòng" in p.text]
    assert len(indented_paras) == 1
    assert indented_paras[0].paragraph_format.first_line_indent.pt == 28

    pdf_bytes = generate_pdf_from_snapshot(snapshot)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 5000


def test_generate_docx_and_pdf_embed_logo_block():
    import base64
    from PIL import Image, ImageDraw

    # Create a synthetic 120x120 circular emblem logo PNG data URL
    img = Image.new("RGB", (120, 120), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.ellipse((12, 12, 108, 108), outline=(20, 60, 160), width=5)
    draw.ellipse((32, 32, 88, 88), outline=(200, 30, 30), width=3)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    blocks = [
        {
            "id": "logo-1",
            "type": "figure",
            "order": 1,
            "bbox": [240, 100, 380, 240],
            "text": "[Logo tài liệu]",
            "confidence": 0.99,
            "imageDataUrl": data_url,
            "style": {"textAlign": "center", "imageDataUrl": data_url},
        },
        *_sample_certificate_blocks(),
    ]
    snapshot = {
        "documentId": "test-doc-logo",
        "title": "Tai_lieu_co_logo",
        "pages": [
            {
                "pageNumber": 1,
                "layout": {
                    "schemaVersion": 1,
                    "pageNumber": 1,
                    "width": 2576,
                    "height": 3632,
                    "blocks": blocks,
                },
            }
        ],
    }

    docx_bytes = generate_docx_from_snapshot(snapshot)
    parsed = docx.Document(io.BytesIO(docx_bytes))
    assert len(parsed.inline_shapes) >= 1

    pdf_bytes = generate_pdf_from_snapshot(snapshot)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 5000


def test_generate_docx_and_pdf_letterhead_two_columns_and_custom_indent():
    import base64
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (200, 70), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle((6, 6, 64, 64), outline=(10, 10, 10), width=4)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    blocks = [
        {
            "id": "lh-logo",
            "type": "figure",
            "order": 1,
            "bbox": [460, 420, 840, 510],
            "text": "[Logo tài liệu]",
            "confidence": 0.99,
            "imageDataUrl": data_url,
            "style": {"textAlign": "left", "isIndented": False, "layoutZone": "header_logo", "imageDataUrl": data_url},
        },
        {
            "id": "lh-r1",
            "type": "paragraph",
            "order": 2,
            "bbox": [940, 350, 1720, 400],
            "text": "CÔNG TY TNHH ANH KHOA CAMERA RENTAL",
            "confidence": 0.98,
            "style": {"bold": True, "fontSizePt": 12.0, "textAlign": "left", "isIndented": False, "layoutZone": "header_right"},
        },
        {
            "id": "lh-r2",
            "type": "paragraph",
            "order": 3,
            "bbox": [948, 420, 1700, 460],
            "text": "19 Nguyễn Đức Trung, Phường Thanh Khê, Thành phố",
            "confidence": 0.97,
            "style": {"fontSizePt": 11.5, "textAlign": "left", "isIndented": False, "layoutZone": "header_right"},
        },
        {
            "id": "div-1",
            "type": "paragraph",
            "order": 4,
            "bbox": [400, 620, 1720, 625],
            "text": "────────────────────────────────────────────────────────",
            "confidence": 0.99,
            "style": {"textAlign": "center", "isIndented": False, "layoutZone": "divider"},
        },
        {
            "id": "p-ind",
            "type": "paragraph",
            "order": 5,
            "bbox": [450, 900, 1720, 1020],
            "text": "Đoạn văn bản thụt đầu dòng 34pt chuẩn xác theo mô hình IndentAlignmentNet.",
            "confidence": 0.98,
            "style": {"fontSizePt": 13.0, "textAlign": "justify", "isIndented": True, "indentPt": 34.0},
        },
    ]
    snapshot = {
        "documentId": "test-lh",
        "title": "Bien_ban_letterhead",
        "pages": [{"pageNumber": 1, "layout": {"schemaVersion": 1, "pageNumber": 1, "width": 1944, "height": 2592, "blocks": blocks}}],
    }

    docx_bytes = generate_docx_from_snapshot(snapshot)
    parsed = docx.Document(io.BytesIO(docx_bytes))
    assert len(parsed.tables) == 1
    assert len(parsed.tables[0].columns) == 2
    assert len(parsed.inline_shapes) >= 1
    assert "ANH KHOA CAMERA RENTAL" in parsed.tables[0].rows[0].cells[1].text
    ind_paras = [p for p in parsed.paragraphs if "34pt" in p.text]
    assert len(ind_paras) == 1
    assert abs(ind_paras[0].paragraph_format.first_line_indent.pt - 34.0) < 0.5

    pdf_bytes = generate_pdf_from_snapshot(snapshot)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 5000


def test_generate_docx_and_pdf_nested_inline_bold_italic_underline():
    blocks = [
        {
            "id": "mix-1",
            "type": "paragraph",
            "order": 1,
            "bbox": [300, 400, 1700, 620],
            "text": (
                "Đoạn thường mở đầu. "
                "<u>***Mâu thuẫn kinh tế cơ bản đậm nghiêng gạch chân***</u> "
                "tiếp tục bằng *con đường bạo lực* và <u>**nhấn mạnh đậm gạch chân**</u>."
            ),
            "confidence": 0.96,
            "style": {"fontSizePt": 13.0, "textAlign": "justify", "isIndented": True, "indentPt": 28.0},
        }
    ]
    snapshot = {
        "documentId": "test-inline-nested",
        "title": "Nested_Inline_Formatting",
        "pages": [{"pageNumber": 1, "layout": {"schemaVersion": 1, "pageNumber": 1, "width": 1944, "height": 2592, "blocks": blocks}}],
    }

    docx_bytes = generate_docx_from_snapshot(snapshot)
    parsed = docx.Document(io.BytesIO(docx_bytes))
    p = next(p for p in parsed.paragraphs if "Mâu thuẫn" in p.text)
    biu_runs = [r for r in p.runs if "Mâu thuẫn" in r.text]
    assert len(biu_runs) == 1
    assert biu_runs[0].bold is True
    assert biu_runs[0].italic is True
    assert biu_runs[0].underline is True
    it_runs = [r for r in p.runs if "con đường bạo lực" in r.text]
    assert len(it_runs) == 1 and it_runs[0].italic is True and not it_runs[0].bold
    bu_runs = [r for r in p.runs if "nhấn mạnh đậm" in r.text]
    assert len(bu_runs) == 1 and bu_runs[0].bold is True and bu_runs[0].underline is True

    pdf_bytes = generate_pdf_from_snapshot(snapshot)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 5000


def test_generate_docx_and_pdf_table_multiline_cells_and_col_widths():
    blocks = [
        {
            "id": "tbl-ml-1",
            "type": "table",
            "order": 1,
            "bbox": [180, 700, 1740, 2100],
            "text": "STT | YÊU CẦU | NỘI DUNG | DEADLINE",
            "confidence": 0.98,
            "style": {"fontFamily": "Times New Roman", "fontSizePt": 12.0, "textAlign": "left", "bold": False, "isIndented": False},
            "tableData": {
                "headers": ["STT", "YÊU CẦU", "NỘI DUNG", "DEADLINE"],
                "colWidths": [0.08, 0.17, 0.53, 0.22],
                "rows": [
                    [
                        "1",
                        "Đặt tên team, slogan.",
                        "- Tên đội ngắn gọn, dễ nhớ.\n- Không sử dụng từ ngữ vi phạm.\n- Gửi về mail BTC:",
                        "07h00p\n10/08/2025",
                    ],
                    ["", "", "", ""],
                ],
            },
        }
    ]
    snapshot = {
        "documentId": "test-tbl-ml",
        "title": "Bang_nhieu_dong_trong_o",
        "pages": [{"pageNumber": 1, "layout": {"schemaVersion": 1, "pageNumber": 1, "width": 1944, "height": 2592, "blocks": blocks}}],
    }

    docx_bytes = generate_docx_from_snapshot(snapshot)
    parsed = docx.Document(io.BytesIO(docx_bytes))
    assert len(parsed.tables) == 1
    tbl = parsed.tables[0]
    assert len(tbl.rows) == 3 and len(tbl.columns) == 4
    # Ô NỘI DUNG phải có đúng 3 đoạn tách dòng riêng biệt
    content_cell = tbl.rows[1].cells[2]
    assert len(content_cell.paragraphs) == 3
    assert content_cell.paragraphs[0].text.startswith("- Tên đội")
    assert content_cell.paragraphs[1].text.startswith("- Không sử dụng")
    assert content_cell.paragraphs[2].text.startswith("- Gửi về mail")
    # Ô DEADLINE phải có đúng 2 dòng (07h00p và 10/08/2025)
    dl_cell = tbl.rows[1].cells[3]
    assert len(dl_cell.paragraphs) == 2
    assert dl_cell.paragraphs[0].text == "07h00p"
    assert dl_cell.paragraphs[1].text == "10/08/2025"
    # Cột NỘI DUNG rộng hơn hẳn cột STT
    assert tbl.rows[0].cells[2].width > tbl.rows[0].cells[0].width * 3

    pdf_bytes = generate_pdf_from_snapshot(snapshot)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 5000


def test_table_cell_indentation_preserved_in_docx_and_pdf():
    blocks = [
        {
            "id": "b-tbl-ind",
            "type": "table",
            "order": 1,
            "bbox": [120, 400, 1780, 1400],
            "text": "Hạng mục | Chi tiết",
            "confidence": 0.99,
            "style": {"fontFamily": "Times New Roman", "fontSizePt": 12.0, "textAlign": "left", "bold": False},
            "tableData": {
                "headers": ["Hạng mục", "Chi tiết"],
                "colWidths": [0.28, 0.72],
                "rows": [
                    [
                        "1. Khôi phục ảnh",
                        "Mục chính:\n    - Đọc chữ vùng tối\n        + Bảo toàn dấu tiếng Việt",
                    ],
                    [
                        "2. Đoạn văn ô",
                        "    Đoạn văn có thụt đầu dòng bên trong ô bảng.\nDòng tiếp theo quay về lề trái của ô.",
                    ],
                ],
            },
        }
    ]
    snapshot = {
        "documentId": "test-tbl-ind",
        "title": "Bang_thut_dong_trong_o",
        "pages": [{"pageNumber": 1, "layout": {"schemaVersion": 1, "pageNumber": 1, "width": 1944, "height": 2592, "blocks": blocks}}],
    }
    docx_bytes = generate_docx_from_snapshot(snapshot)
    parsed = docx.Document(io.BytesIO(docx_bytes))
    tbl = parsed.tables[0]
    c_sub = tbl.rows[1].cells[1]
    assert len(c_sub.paragraphs) == 3
    assert c_sub.paragraphs[0].text == "Mục chính:"
    assert c_sub.paragraphs[1].text == "- Đọc chữ vùng tối"
    assert c_sub.paragraphs[1].paragraph_format.left_indent is not None
    assert c_sub.paragraphs[2].paragraph_format.left_indent > c_sub.paragraphs[1].paragraph_format.left_indent

    c_first = tbl.rows[2].cells[1]
    assert len(c_first.paragraphs) == 2
    assert c_first.paragraphs[0].paragraph_format.first_line_indent is not None
    assert c_first.paragraphs[1].paragraph_format.left_indent is None

    pdf_bytes = generate_pdf_from_snapshot(snapshot)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 5000



