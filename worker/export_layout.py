"""
Tiện ích dùng chung cho tái tạo bố cục Word (.docx) & PDF (.pdf) giữ đúng cấu trúc
hàng ngang nhiều cột (Quốc hiệu 2 bên, nhiều trường biểu mẫu trên 1 dòng),
khối ngày tháng & chữ ký ở nửa phải trang, thụt đầu dòng và bảng biểu.
"""

from __future__ import annotations

import base64
import io
import os
import re
from typing import Any


def _is_horizontal_divider_block(block: dict[str, Any]) -> bool:
    """Kiểm tra block có phải là đường kẻ ngang phân cách trang (Horizontal Divider Line) hay không."""
    if not isinstance(block, dict):
        return False
    t = (block.get("text") or "").strip()
    if not t:
        return False
    return len(t) >= 12 and all(ch in "─━—_-" for ch in t)


def _add_docx_bottom_border(p) -> None:
    """Vẽ đường kẻ ngang phân cách trang chuẩn Word (<w:pBdr><w:bottom .../>) cho paragraph."""
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls

    p_pr = p._p.get_or_add_pPr()
    p_pr.append(
        parse_xml(
            f'<w:pBdr {nsdecls("w")}>'
            '<w:bottom w:val="single" w:sz="6" w:space="1" w:color="4A4D57"/>'
            "</w:pBdr>"
        )
    )


def _decode_block_image_bytes(block: dict[str, Any]) -> bytes | None:
    """Giải mã ảnh Logo / Figure từ trường imageDataUrl (data:image/png;base64,...) của block."""
    if not isinstance(block, dict):
        return None
    data_url = block.get("imageDataUrl") or (block.get("style") or {}).get("imageDataUrl")
    if not isinstance(data_url, str) or not data_url.startswith("data:image/"):
        return None
    if ";base64," not in data_url:
        return None
    try:
        b64_part = data_url.split(";base64,", 1)[1].strip()
        return base64.b64decode(b64_part)
    except Exception:
        return None


def strip_markdown_tokens(text: str) -> str:
    """Loại bỏ các cặp ký hiệu markdown bọc chữ (***bi***, **bold**, *italic*, <u>underline</u>) nhưng GIỮ NGUYÊN chuỗi ký tự đặc biệt như !@#$%^&&**(."""
    s = re.sub(r"<u>(.*?)</u>", r"\1", text)
    s = re.sub(r"\*\*\*(?=[A-Za-zÀ-ỹ0-9\"“‘(])([^*]*?[A-Za-zÀ-ỹ0-9.,;:!?\"”’)])\*\*\*", r"\1", s)
    s = re.sub(r"\*\*(?=[A-Za-zÀ-ỹ0-9\"“‘(])([^*]*?[A-Za-zÀ-ỹ0-9.,;:!?\"”’)])\*\*", r"\1", s)
    s = re.sub(r"\*(?=[A-Za-zÀ-ỹ0-9\"“‘(])([^*]*?[A-Za-zÀ-ỹ0-9.,;:!?\"”’)])\*", r"\1", s)
    s = re.sub(r"__(?=[A-Za-zÀ-ỹ0-9])([^_]*?[A-Za-zÀ-ỹ0-9.,;:!?])__", r"\1", s)
    return s.strip()


def parse_inline_styled_spans(
    text: str,
    block_bold: bool = False,
    block_italic: bool = False,
    block_underline: bool = False,
) -> list[tuple[str, bool, bool, bool]]:
    """
    Phân tách chuỗi chứa định dạng lồng nhau (`<u>***text***</u>`, `<u>**text**</u>`, `<u>*text*</u>`,
    `***text***`, `**text**`, `*text*`, `<u>text</u>`, `__text__`) thành danh sách `(clean_text, bold, italic, underline)`.
    """
    if not text:
        return []
    spans: list[tuple[str, bool, bool, bool]] = []
    outer_tokens = re.split(r"(<u>.*?</u>|__[^_]+__)", text)
    for outer in outer_tokens:
        if not outer:
            continue
        outer_u = block_underline
        inner_str = outer
        if outer.startswith("<u>") and outer.endswith("</u>") and len(outer) >= 7:
            outer_u = True
            inner_str = outer[3:-4]
        elif outer.startswith("__") and outer.endswith("__") and len(outer) >= 4:
            outer_u = True
            inner_str = outer[2:-2]

        sub_tokens = re.split(
            r"(\*\*\*(?=[A-Za-zÀ-ỹ0-9\"“‘(])[^*]*?[A-Za-zÀ-ỹ0-9.,;:!?\"”’)]\*\*\*|\*\*(?=[A-Za-zÀ-ỹ0-9\"“‘(])[^*]*?[A-Za-zÀ-ỹ0-9.,;:!?\"”’)]\*\*|\*(?=[A-Za-zÀ-ỹ0-9\"“‘(])[^*]*?[A-Za-zÀ-ỹ0-9.,;:!?\"”’)]\*)",
            inner_str,
        )
        for tok in sub_tokens:
            if not tok:
                continue
            is_b = block_bold
            is_i = block_italic
            clean = tok
            if tok.startswith("***") and tok.endswith("***") and len(tok) >= 6:
                is_b = True
                is_i = True
                clean = tok[3:-3]
            elif tok.startswith("**") and tok.endswith("**") and len(tok) >= 4:
                is_b = True
                clean = tok[2:-2]
            elif tok.startswith("*") and tok.endswith("*") and len(tok) >= 2:
                is_i = True
                clean = tok[1:-1]
            if clean:
                spans.append((clean, is_b, is_i, outer_u))
    return spans


def resolve_ttf_font(
    filename: str,
    fallback_names: list[str],
    extra_roots: list[str] | None = None,
) -> str | None:
    """Tìm đường dẫn file font TrueType hỗ trợ đầy đủ tiếng Việt Unicode."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    proj_dir = os.path.dirname(base_dir)
    roots = list(extra_roots or []) + [proj_dir, base_dir, "/app"]
    candidates = [os.path.join(r, "models", "fonts", filename) for r in roots]
    candidates.append(os.path.join(r"C:\Windows\Fonts", filename))
    for fn in fallback_names:
        candidates.append(os.path.join("/usr/share/fonts/truetype/dejavu", fn))
        candidates.append(os.path.join("/usr/share/fonts/truetype/liberation", fn))
        candidates.append(os.path.join(r"C:\Windows\Fonts", fn))
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def compute_page_metrics(blocks: list[dict[str, Any]], page_width: int, page_height: int) -> dict[str, float]:
    """Tính toán vùng lề trái/phải chuẩn và chiều cao dòng trung vị trên trang từ các khối bbox hợp lệ."""
    pw = max(1, int(page_width or 800))
    ph = max(1, int(page_height or 1130))
    text_blocks = [
        b for b in blocks
        if str(b.get("type", "")).lower() != "table"
        and "tableData" not in b
        and isinstance(b.get("bbox"), (list, tuple))
        and len(b["bbox"]) == 4
        and (b.get("text") or "").strip()
    ]
    substantial = [b for b in text_blocks if (b["bbox"][2] - b["bbox"][0]) > pw * 0.32 and b["bbox"][0] > pw * 0.04]
    if not substantial:
        substantial = [b for b in text_blocks if (b["bbox"][2] - b["bbox"][0]) > pw * 0.25]
    if substantial:
        lefts = sorted(float(b["bbox"][0]) for b in substantial)
        rights = sorted(float(b["bbox"][2]) for b in substantial)
        dom_left = lefts[int(len(lefts) * 0.15)]
        dom_right = rights[int(len(rights) * 0.88)]
    else:
        dom_left = pw * 0.15
        dom_right = pw * 0.85

    col_w = max(80.0, dom_right - dom_left)
    col_center = 0.5 * (dom_left + dom_right)

    line_heights: list[float] = []
    for b in text_blocks:
        txt = (b.get("text") or "").strip()
        n_lines = max(1, len([ln for ln in txt.splitlines() if ln.strip()]))
        lh = (float(b["bbox"][3]) - float(b["bbox"][1])) / float(n_lines)
        if 8.0 <= lh <= ph * 0.08:
            line_heights.append(lh)
    line_heights.sort()
    median_lh = line_heights[len(line_heights) // 2] if line_heights else max(14.0, ph * 0.022)

    return {
        "page_width": float(pw),
        "page_height": float(ph),
        "dominant_left": float(dom_left),
        "dominant_right": float(dom_right),
        "col_width": float(col_w),
        "col_center": float(col_center),
        "median_lh": float(median_lh),
    }


def _same_horizontal_row(row_blocks: list[dict[str, Any]], candidate: dict[str, Any]) -> bool:
    """Kiểm tra `candidate` có nằm trên cùng 1 hàng ngang với `row_blocks` (không đè X và khớp dải Y)."""
    if not row_blocks:
        return False
    c_bb = candidate.get("bbox")
    if not isinstance(c_bb, (list, tuple)) or len(c_bb) != 4:
        return False
    if "tableData" in candidate or str(candidate.get("type", "")).lower() == "table":
        return False
    last_bb = row_blocks[-1].get("bbox")
    if not isinstance(last_bb, (list, tuple)) or len(last_bb) != 4:
        return False
    if "tableData" in row_blocks[-1] or str(row_blocks[-1].get("type", "")).lower() == "table":
        return False

    r_y1 = sum(float(b["bbox"][1]) for b in row_blocks) / len(row_blocks)
    r_y2 = sum(float(b["bbox"][3]) for b in row_blocks) / len(row_blocks)
    r_h = max(6.0, r_y2 - r_y1)
    r_yc = 0.5 * (r_y1 + r_y2)

    c_x1, c_y1, c_x2, c_y2 = (float(v) for v in c_bb)
    c_h = max(6.0, c_y2 - c_y1)
    c_yc = 0.5 * (c_y1 + c_y2)

    y_ov = min(r_y2, c_y2) - max(r_y1, c_y1)
    min_h = min(r_h, c_h)
    has_logo_in_row = any(_decode_block_image_bytes(b) is not None for b in row_blocks) or (_decode_block_image_bytes(candidate) is not None)
    same_y = (
        (y_ov >= 0.45 * min_h)
        or (abs(c_yc - r_yc) < 0.55 * min_h)
        or (has_logo_in_row and y_ov > 0)
    )
    if not same_y:
        return False

    # Không chồng lấp ngang giữa các cột
    for rb in row_blocks:
        rx1, _, rx2, _ = (float(v) for v in rb["bbox"])
        x_ov = min(rx2, c_x2) - max(rx1, c_x1)
        min_w = max(1.0, min(rx2 - rx1, c_x2 - c_x1))
        if x_ov > min(15.0, 0.20 * min_w):
            return False
    return True


def group_blocks_into_rows(
    blocks: list[dict[str, Any]],
    page_width: int,
    page_height: int,
) -> tuple[dict[str, float], list[list[dict[str, Any]]]]:
    """Nhóm các khối văn bản có cùng hàng ngang (Y tương đương, X tách biệt) thành từng row đã sắp trái→phải."""
    valid = [b for b in blocks if (b.get("text") or "").strip() or b.get("tableData")]
    valid.sort(key=lambda b: (b.get("order", 0)))
    metrics = compute_page_metrics(valid, page_width, page_height)

    rows: list[list[dict[str, Any]]] = []
    for blk in valid:
        if rows and _same_horizontal_row(rows[-1], blk):
            rows[-1].append(blk)
        else:
            rows.append([blk])

    for row in rows:
        if len(row) > 1:
            row.sort(key=lambda b: float(b["bbox"][0]))
    return metrics, rows


def classify_row_columns(
    row: list[dict[str, Any]],
    metrics: dict[str, float],
) -> tuple[str, list[tuple[float, str]]]:
    """
    Với hàng nhiều cột (`len(row) >= 2`), trả về `(mode, [(width_frac, align), ...])`:
    - `mode == "center_pair"`: hàng Quốc hiệu / cặp tiêu đề 2 cột căn giữa từng cột.
    - `mode == "form_grid"`: hàng chứa nhiều trường thông tin (`Ông/bà | Sinh ngày | Giới tính` hoặc `- Lớp | thuộc khoa`).
    """
    n = len(row)
    dom_left = metrics["dominant_left"]
    dom_right = metrics["dominant_right"]
    col_w = metrics["col_width"]
    page_h = metrics["page_height"]

    aligns = [str((b.get("style") or {}).get("textAlign") or "left").lower() for b in row]
    y_avg = sum(float(b["bbox"][1]) for b in row) / n
    is_center_pair = (
        n == 2
        and (
            all(a == "center" for a in aligns)
            or (y_avg < page_h * 0.25 and any(a == "center" for a in aligns))
        )
    )
    if is_center_pair:
        # Cân đối tỷ lệ cột theo độ dài chữ (nhưng giữ quanh 42%-58% để vế "CỘNG HÒA..." không bị ngắt dòng xấu)
        l0 = max(8, len(strip_markdown_tokens(row[0].get("text") or "")))
        l1 = max(8, len(strip_markdown_tokens(row[1].get("text") or "")))
        if l1 > l0 * 1.25:
            frac0, frac1 = 0.43, 0.57
        elif l0 > l1 * 1.25:
            frac0, frac1 = 0.57, 0.43
        else:
            frac0, frac1 = 0.46, 0.54
        return "center_pair", [(frac0, "center"), (frac1, "center")]

    # Hàng biểu mẫu nhiều cột: ánh xạ theo vị trí x1 thực tế trên vùng cột [dom_left .. dom_right]
    xs = [float(b["bbox"][0]) for b in row]
    span_start = min(dom_left, xs[0])
    span_end = max(dom_right, float(row[-1]["bbox"][2]))
    span_w = max(80.0, span_end - span_start)

    fracs: list[float] = []
    for idx in range(n):
        cur_start = span_start if idx == 0 else xs[idx]
        cur_end = xs[idx + 1] if idx + 1 < n else span_end
        fracs.append(max(0.14, (cur_end - cur_start) / span_w))
    total_f = sum(fracs)
    norm_fracs = [f / total_f for f in fracs]
    col_specs = [(norm_fracs[i], aligns[i] if aligns[i] in ("left", "center", "right") else "left") for i in range(n)]
    return "form_grid", col_specs


def is_right_half_signature_block(block: dict[str, Any], metrics: dict[str, float]) -> bool:
    """Kiểm tra khối đơn nằm hoàn toàn ở nửa bên phải trang (ngày tháng năm / chức danh / chữ ký)."""
    bb = block.get("bbox")
    if not isinstance(bb, (list, tuple)) or len(bb) != 4:
        return False
    align = str((block.get("style") or {}).get("textAlign") or "").lower()
    if align != "right":
        return False
    bx1, _, bx2, _ = (float(v) for v in bb)
    b_center = 0.5 * (bx1 + bx2)
    return (
        bx1 > metrics["dominant_left"] + 0.35 * metrics["col_width"]
        and b_center > metrics["col_center"] + 0.08 * metrics["col_width"]
    )


def append_formatted_runs(p, text: str, style_meta: dict) -> None:
    """Phân tách chuỗi markdown (**bold**, *italic*, <u>underline</u>) thành các runs trong python-docx."""
    from docx.shared import Pt, RGBColor

    block_bold = bool(style_meta.get("bold", False))
    block_italic = bool(style_meta.get("italic", False))
    block_underline = bool(style_meta.get("underline", False))
    font_family = str(style_meta.get("fontFamily") or "Times New Roman")
    font_size_pt = float(style_meta.get("fontSizePt") or 13.0)
    font_size_pt = max(10.0, min(20.0, font_size_pt))

    for clean_text, is_b, is_i, is_u in parse_inline_styled_spans(text, block_bold, block_italic, block_underline):
        run = p.add_run(clean_text)
        run.font.name = font_family
        run.font.size = Pt(font_size_pt)
        run.font.color.rgb = RGBColor(15, 16, 20)
        if is_b:
            run.bold = True
        if is_i:
            run.italic = True
        if is_u:
            run.underline = True


def _make_borderless_docx_table(doc, n_rows: int, n_cols: int, col_widths_in: list[float]):
    """Tạo bảng Word không viền cố định độ rộng cột dùng cho Quốc hiệu 2 cột & hàng nhiều trường."""
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls, qn
    from docx.shared import Inches

    tbl = doc.add_table(rows=n_rows, cols=n_cols)
    tbl.autofit = False
    tbl_pr = tbl._tbl.tblPr
    for tag in ("w:tblBorders", "w:tblLayout", "w:tblCellMar"):
        for old_el in tbl_pr.findall(qn(tag)):
            tbl_pr.remove(old_el)

    tbl_pr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
            '<w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
            '<w:bottom w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
            '<w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
            '<w:insideH w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
            '<w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
            "</w:tblBorders>"
        )
    )
    tbl_pr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))
    tbl_pr.append(
        parse_xml(
            f'<w:tblCellMar {nsdecls("w")}>'
            '<w:top w:w="15" w:type="dxa"/>'
            '<w:left w:w="30" w:type="dxa"/>'
            '<w:bottom w:w="15" w:type="dxa"/>'
            '<w:right w:w="30" w:type="dxa"/>'
            "</w:tblCellMar>"
        )
    )

    for c_i, w_in in enumerate(col_widths_in):
        w_emu = Inches(w_in)
        tbl.columns[c_i].width = w_emu
        for r_i in range(n_rows):
            tbl.rows[r_i].cells[c_i].width = w_emu
    return tbl


def _apply_align_to_docx_para(p, align_str: str) -> None:
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    a = (align_str or "left").lower()
    if a == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif a == "right":
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    elif a == "justify":
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    else:
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT


def extract_letterhead_group(
    blocks: list[dict[str, Any]],
    page_width: int,
    page_height: int,
) -> tuple[tuple[dict[str, Any], list[dict[str, Any]]] | None, list[dict[str, Any]]]:
    """
    Nhận diện bố cục Header 2 cột chuẩn doanh nghiệp/cơ quan:
    Logo nằm bên trái (`imageDataUrl`, y1 < 28% trang) + cụm 2..8 dòng thông tin bên phải
    (`layoutZone == 'header_right'` hoặc x1 > logo_x2 - 20 và y1 < 28% trang).
    Trả về `((logo_block, right_blocks), remaining_blocks)` để render 2 cột thẳng hàng trong Word/PDF.
    """
    ordered = sorted(
        [b for b in blocks if (b.get("text") or "").strip() or b.get("tableData") or _decode_block_image_bytes(b)],
        key=lambda b: b.get("order", 0),
    )
    ph = max(1.0, float(page_height or 2339))
    pw = max(1.0, float(page_width or 1654))
    logo_blk = None
    for b in ordered:
        if _decode_block_image_bytes(b) is not None and isinstance(b.get("bbox"), (list, tuple)) and len(b["bbox"]) == 4:
            lx1, ly1, lx2, ly2 = [float(v) for v in b["bbox"]]
            if ly1 < ph * 0.28 and 0.5 * (lx1 + lx2) < pw * 0.56:
                logo_blk = b
                break
    if logo_blk is None:
        return None, ordered

    lx1, ly1, lx2, ly2 = [float(v) for v in logo_blk["bbox"]]
    right_blks: list[dict[str, Any]] = []
    for b in ordered:
        if b is logo_blk or _is_horizontal_divider_block(b) or _decode_block_image_bytes(b) is not None:
            continue
        if "tableData" in b or str(b.get("type", "")).lower() in ("table", "heading"):
            continue
        bb = b.get("bbox")
        if not isinstance(bb, (list, tuple)) or len(bb) != 4:
            continue
        bx1, by1, bx2, by2 = [float(v) for v in bb]
        zone = str((b.get("style") or {}).get("layoutZone") or "")
        if zone == "header_right" or (by1 < ph * 0.27 and bx1 >= lx2 - 20.0):
            right_blks.append(b)

    if len(right_blks) < 2:
        return None, ordered

    used_ids = {id(logo_blk)} | {id(b) for b in right_blks}
    remaining = [b for b in ordered if id(b) not in used_ids]
    right_blks.sort(key=lambda b: (float(b["bbox"][1]), float(b["bbox"][0])))
    return (logo_blk, right_blks), remaining


def _set_docx_cell_valign_center(cell) -> None:
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls

    tc_pr = cell._tc.get_or_add_tcPr()
    tc_pr.append(parse_xml(f'<w:vAlign {nsdecls("w")} w:val="center"/>'))


def _row_vertical_bounds(row: list[dict[str, Any]]) -> tuple[float | None, float | None]:
    """Lấy toạ độ (top, bottom) của một hàng từ các bbox hợp lệ."""
    bbs = [b["bbox"] for b in row if isinstance(b.get("bbox"), (list, tuple)) and len(b["bbox"]) == 4]
    if not bbs:
        return None, None
    return min(float(bb[1]) for bb in bbs), max(float(bb[3]) for bb in bbs)


def generate_docx_from_snapshot(snapshot: dict) -> bytes:
    """Tái tạo file Word (.docx) từ snapshot JSON, giữ chuẩn hàng ngang nhiều cột & chữ ký nửa phải."""
    import docx
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt, RGBColor

    doc = docx.Document()
    left_in, right_in = 1.10, 0.79
    content_w_in = 8.27 - left_in - right_in  # ~6.38 inches

    for section in doc.sections:
        section.page_width = Inches(8.27)
        section.page_height = Inches(11.69)
        section.top_margin = Inches(0.79)
        section.bottom_margin = Inches(0.79)
        section.left_margin = Inches(left_in)
        section.right_margin = Inches(right_in)

    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(13)
    style.font.color.rgb = RGBColor(15, 16, 20)

    pages = snapshot.get("pages", [])
    for p_idx, page in enumerate(pages):
        if p_idx > 0:
            doc.add_page_break()

        layout = page.get("layout", {}) or {}
        raw_blocks = list(layout.get("blocks", []) or [])
        pw_page = int(layout.get("width") or 1654)
        ph_page = int(layout.get("height") or 2339)

        letterhead, body_blocks = extract_letterhead_group(raw_blocks, pw_page, ph_page)
        if letterhead is not None:
            lh_logo, lh_rights = letterhead
            lh_tbl = _make_borderless_docx_table(doc, 1, 2, [content_w_in * 0.42, content_w_in * 0.58])
            c_left = lh_tbl.rows[0].cells[0]
            c_right = lh_tbl.rows[0].cells[1]
            _set_docx_cell_valign_center(c_left)
            p_logo = c_left.paragraphs[0]
            p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_logo.paragraph_format.space_before = Pt(0)
            p_logo.paragraph_format.space_after = Pt(0)
            lb_bytes = _decode_block_image_bytes(lh_logo)
            if lb_bytes:
                try:
                    p_logo.add_run().add_picture(io.BytesIO(lb_bytes), width=Inches(min(2.15, content_w_in * 0.36)))
                except Exception:
                    pass
            for idx_r, r_blk in enumerate(lh_rights):
                p_r = c_right.paragraphs[0] if idx_r == 0 else c_right.add_paragraph()
                p_r.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p_r.paragraph_format.space_before = Pt(0)
                p_r.paragraph_format.space_after = Pt(2)
                p_r.paragraph_format.line_spacing = 1.15
                r_st = dict(r_blk.get("style") or {})
                r_st["fontSizePt"] = min(12.5, float(r_st.get("fontSizePt", 11.5)))
                append_formatted_runs(p_r, (r_blk.get("text") or "").strip(), r_st)

        metrics, rows = group_blocks_into_rows(
            body_blocks,
            pw_page,
            ph_page,
        )

        # Gộp các hàng Quốc hiệu 2 cột liên tiếp thành 1 bảng 2 cột không viền để hai hàng thẳng tâm nhau
        row_idx = 0
        prev_row_bottom = None
        while row_idx < len(rows):
            row = rows[row_idx]
            row_top, row_bottom = _row_vertical_bounds(row)

            if len(row) >= 2:
                mode, col_specs = classify_row_columns(row, metrics)
                if mode == "center_pair":
                    pair_rows = [row]
                    j = row_idx + 1
                    while j < len(rows) and len(rows[j]) == 2:
                        m_j, _ = classify_row_columns(rows[j], metrics)
                        if m_j != "center_pair":
                            break
                        pair_rows.append(rows[j])
                        j += 1
                    col_widths_in = [
                        content_w_in * max(classify_row_columns(pr, metrics)[1][c][0] for pr in pair_rows)
                        for c in range(2)
                    ]
                    tot_w = sum(col_widths_in)
                    col_widths_in = [w * content_w_in / tot_w for w in col_widths_in]
                    tbl = _make_borderless_docx_table(doc, len(pair_rows), 2, col_widths_in)
                    for r_i, pr in enumerate(pair_rows):
                        for c_i, cell_blk in enumerate(pr):
                            cell_p = tbl.rows[r_i].cells[c_i].paragraphs[0]
                            cell_p.paragraph_format.space_before = Pt(0)
                            cell_p.paragraph_format.space_after = Pt(1)
                            cell_p.paragraph_format.line_spacing = 1.15
                            cell_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                            c_style = dict(cell_blk.get("style") or {})
                            c_style["fontSizePt"] = min(13.0, float(c_style.get("fontSizePt", 12.5)))
                            append_formatted_runs(cell_p, (cell_blk.get("text") or "").strip(), c_style)
                    row_idx = j
                    _, prev_row_bottom = _row_vertical_bounds(pair_rows[-1])
                    continue

                # Hàng chứa nhiều trường thông tin (`Ông/bà... | Sinh ngày... | Giới tính...` hoặc `- Lớp:... | thuộc khoa:...`)
                col_widths_in = [content_w_in * sp[0] for sp in col_specs]
                tbl = _make_borderless_docx_table(doc, 1, len(row), col_widths_in)
                for c_i, cell_blk in enumerate(row):
                    cell_p = tbl.rows[0].cells[c_i].paragraphs[0]
                    cell_p.paragraph_format.space_before = Pt(1)
                    cell_p.paragraph_format.space_after = Pt(2)
                    cell_p.paragraph_format.line_spacing = 1.15
                    _apply_align_to_docx_para(cell_p, col_specs[c_i][1])
                    logo_bytes_cell = _decode_block_image_bytes(cell_blk)
                    if logo_bytes_cell:
                        try:
                            cell_p.add_run().add_picture(io.BytesIO(logo_bytes_cell), width=Inches(min(1.25, col_widths_in[c_i] * 0.85)))
                            continue
                        except Exception:
                            pass
                    append_formatted_runs(cell_p, (cell_blk.get("text") or "").strip(), dict(cell_blk.get("style") or {}))
                row_idx += 1
                prev_row_bottom = row_bottom
                continue

            # Hàng đơn 1 block
            block = row[0]
            b_type = str(block.get("type", "paragraph")).lower()
            text = (block.get("text") or "").strip()
            style_meta = dict(block.get("style") or {})
            logo_bytes = _decode_block_image_bytes(block)

            if _is_horizontal_divider_block(block):
                p = doc.add_paragraph()
                p.paragraph_format.space_before = Pt(4)
                p.paragraph_format.space_after = Pt(6)
                _add_docx_bottom_border(p)
            elif logo_bytes:
                p = doc.add_paragraph()
                _apply_align_to_docx_para(p, str(style_meta.get("textAlign", "center")))
                p.paragraph_format.space_before = Pt(3)
                p.paragraph_format.space_after = Pt(4)
                bb = block.get("bbox") or [0, 0, 160, 160]
                page_w_ref = max(400.0, float(layout.get("width") or 1654))
                is_body_fig = str(style_meta.get("layoutZone") or "") == "body_figure"
                max_w_cap = 0.80 if is_body_fig else 0.28
                max_in_cap = 4.95 if is_body_fig else 1.75
                w_ratio = max(0.08, min(max_w_cap, float(bb[2] - bb[0]) / page_w_ref))
                logo_w_in = max(0.65, min(max_in_cap, content_w_in * w_ratio))
                try:
                    p.add_run().add_picture(io.BytesIO(logo_bytes), width=Inches(logo_w_in))
                except Exception:
                    append_formatted_runs(p, text or "[Logo]", style_meta)
            elif "table" in b_type:
                table_data = block.get("tableData")
                if isinstance(table_data, dict) and table_data.get("headers"):
                    headers = table_data.get("headers", [])
                    t_rows = table_data.get("rows", [])
                    n_cols = max(1, len(headers))
                    raw_cw = table_data.get("colWidths")
                    if isinstance(raw_cw, list) and len(raw_cw) == n_cols and sum(float(v) for v in raw_cw) > 0:
                        s_cw = float(sum(float(v) for v in raw_cw))
                        col_ratios = [max(0.05, float(v) / s_cw) for v in raw_cw]
                        s_cw2 = sum(col_ratios)
                        col_ratios = [v / s_cw2 for v in col_ratios]
                    else:
                        col_ratios = [1.0 / n_cols] * n_cols
                    col_widths_in = [content_w_in * r for r in col_ratios]

                    tbl = doc.add_table(rows=1 + len(t_rows), cols=n_cols)
                    tbl.autofit = False
                    try:
                        tbl.style = "Table Grid"
                    except Exception:
                        pass
                    tbl_font_name = style_meta.get("fontFamily", "Times New Roman")
                    tbl_font_pt = float(style_meta.get("fontSizePt", 12.0))
                    for c_i, h_text in enumerate(headers):
                        cell_h = tbl.rows[0].cells[c_i]
                        cell_h.width = Inches(col_widths_in[c_i])
                        _set_docx_cell_valign_center(cell_h)
                        h_lines = [ln.strip() for ln in str(h_text).split("\n") if ln.strip()] or [""]
                        for l_idx, h_ln in enumerate(h_lines):
                            cell_p = cell_h.paragraphs[0] if l_idx == 0 else cell_h.add_paragraph()
                            cell_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                            cell_p.paragraph_format.space_before = Pt(1)
                            cell_p.paragraph_format.space_after = Pt(1)
                            cell_p.paragraph_format.line_spacing = 1.15
                            run = cell_p.add_run(strip_markdown_tokens(h_ln))
                            run.bold = True
                            run.font.name = tbl_font_name
                            run.font.size = Pt(tbl_font_pt)

                    for r_i, row_cells in enumerate(t_rows):
                        is_empty_row = all(not str(v or "").strip() for v in row_cells[:n_cols])
                        if is_empty_row:
                            tbl.rows[r_i + 1].height = Pt(24)
                        for c_i in range(n_cols):
                            cell_val = str(row_cells[c_i] if c_i < len(row_cells) else "")
                            cell_d = tbl.rows[r_i + 1].cells[c_i]
                            cell_d.width = Inches(col_widths_in[c_i])
                            c_lines = cell_val.split("\n") if cell_val else [""]
                            hdr_up = str(headers[c_i]).strip().upper()
                            is_center_col = (
                                hdr_up in ("STT", "TT", "DEADLINE", "GIỚI TÍNH", "NĂM SINH")
                                or col_ratios[c_i] <= 0.11
                                or (len(c_lines) <= 2 and all(len(ln.strip()) <= 14 for ln in c_lines if ln.strip()) and any(ch.isdigit() for ch in cell_val))
                            )
                            for l_idx, c_ln in enumerate(c_lines):
                                cell_p = cell_d.paragraphs[0] if l_idx == 0 else cell_d.add_paragraph()
                                cell_p.alignment = WD_ALIGN_PARAGRAPH.CENTER if is_center_col else WD_ALIGN_PARAGRAPH.LEFT
                                cell_p.paragraph_format.space_before = Pt(1)
                                cell_p.paragraph_format.space_after = Pt(2)
                                cell_p.paragraph_format.line_spacing = 1.15
                                # Wave 19: Bảo toàn thụt dòng (first-line / hanging / sub-item indent) bên trong từng ô bảng
                                lead_sp = len(c_ln) - len(c_ln.lstrip(" "))
                                if not is_center_col and lead_sp >= 2:
                                    indent_pt_cell = min(42.0, float(lead_sp) * 3.5)
                                    if l_idx == 0 and len(c_lines) >= 2 and (len(c_lines[1]) - len(c_lines[1].lstrip(" "))) < 2:
                                        cell_p.paragraph_format.first_line_indent = Pt(indent_pt_cell)
                                    else:
                                        cell_p.paragraph_format.left_indent = Pt(indent_pt_cell)
                                append_formatted_runs(
                                    cell_p,
                                    c_ln.lstrip(" ") if lead_sp >= 2 else c_ln,
                                    {"fontFamily": tbl_font_name, "fontSizePt": tbl_font_pt, "bold": False},
                                )
                else:
                    p = doc.add_paragraph()
                    run = p.add_run(f"[BẢNG]: {text}")
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(12)
                    run.bold = True
                    p.paragraph_format.space_after = Pt(6)
            elif "heading" in b_type or b_type == "title":
                p = doc.add_paragraph()
                _apply_align_to_docx_para(p, str(style_meta.get("textAlign", "center")))
                p.paragraph_format.space_before = Pt(6)
                p.paragraph_format.space_after = Pt(4)
                p.paragraph_format.line_spacing = 1.2
                style_meta["bold"] = True
                style_meta["fontSizePt"] = style_meta.get("fontSizePt", 14.5)
                append_formatted_runs(p, text, style_meta)
            elif "list" in b_type:
                doc.add_paragraph(strip_markdown_tokens(text), style="List Bullet")
            else:
                p = doc.add_paragraph()
                ls_ratio = float(style_meta.get("lineSpacingRatio") or 1.20)
                p.paragraph_format.line_spacing = max(1.05, min(2.15, ls_ratio))
                align_str = str(style_meta.get("textAlign", "left")).lower()
                is_sig_right = is_right_half_signature_block(block, metrics)

                extra_space_pt = float(style_meta.get("spaceBeforePt") or 0.0)
                base_before_pt = Pt(max(1.0, min(78.0, extra_space_pt))) if extra_space_pt > 0 else None

                if is_sig_right:
                    # Đẩy sang nửa phải trang và căn giữa cột ký tên đúng Nghị định 30/2020/NĐ-CP
                    p.paragraph_format.left_indent = Inches(content_w_in * 0.44)
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    # Chừa khoảng trống đóng dấu/ký tên nếu ảnh gốc có khoảng hở lớn phía trên tên người ký
                    if (
                        prev_row_bottom is not None
                        and row_top is not None
                        and (row_top - prev_row_bottom) > metrics["median_lh"] * 2.2
                    ):
                        p.paragraph_format.space_before = Pt(36)
                    else:
                        p.paragraph_format.space_before = base_before_pt or Pt(2)
                    p.paragraph_format.space_after = Pt(2)
                elif align_str == "center":
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.space_before = base_before_pt or Pt(2)
                    p.paragraph_format.space_after = Pt(3)
                elif align_str == "right" or ("NHÀ XUẤT BẢN" in text.upper() and len(text.strip()) <= 45 and align_str != "left"):
                    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                    p.paragraph_format.space_before = base_before_pt or Pt(1)
                    p.paragraph_format.space_after = Pt(3)
                else:
                    p.paragraph_format.space_before = base_before_pt or Pt(1)
                    p.paragraph_format.space_after = Pt(3)
                    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if align_str == "justify" else WD_ALIGN_PARAGRAPH.LEFT
                    is_bullet = bool(re.match(r"^(?:\*+)?[-–—+*•]", text))
                    left_ind_pt = float(style_meta.get("leftIndentPt") or 0.0)
                    if left_ind_pt >= 10.0 and not is_bullet:
                        p.paragraph_format.left_indent = Pt(min(260.0, left_ind_pt))
                    elif bool(style_meta.get("isIndented", False)) and not is_bullet:
                        ind_pt_val = float(style_meta.get("indentPt") or 28.0)
                        p.paragraph_format.first_line_indent = Pt(max(16.0, min(48.0, ind_pt_val)))

                append_formatted_runs(p, text, style_meta)

            row_idx += 1
            prev_row_bottom = row_bottom

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def generate_pdf_from_snapshot(snapshot: dict) -> bytes:
    """Tái tạo file PDF (.pdf) A4 @ 200 DPI giữ đúng hàng nhiều cột và khối chữ ký góc phải."""
    from PIL import Image, ImageDraw, ImageFont

    a4_w, a4_h = 1654, 2339
    margin_left = 195
    margin_right = 140
    margin_top = 150
    margin_bottom = 150
    content_w = a4_w - margin_left - margin_right

    serif_fonts = {
        (False, False): resolve_ttf_font("times.ttf", ["DejaVuSerif.ttf", "LiberationSerif-Regular.ttf"]),
        (True, False): resolve_ttf_font("timesbd.ttf", ["DejaVuSerif-Bold.ttf", "LiberationSerif-Bold.ttf"]),
        (False, True): resolve_ttf_font("timesi.ttf", ["DejaVuSerif-Italic.ttf", "LiberationSerif-Italic.ttf"]),
        (True, True): resolve_ttf_font("timesbi.ttf", ["DejaVuSerif-BoldItalic.ttf", "LiberationSerif-BoldItalic.ttf"]),
    }
    sans_fonts = {
        (False, False): resolve_ttf_font("arial.ttf", ["LiberationSans-Regular.ttf", "DejaVuSans.ttf"]),
        (True, False): resolve_ttf_font("arialbd.ttf", ["LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf"]),
        (False, True): resolve_ttf_font("ariali.ttf", ["LiberationSans-Italic.ttf", "DejaVuSans-Oblique.ttf"]),
        (True, True): resolve_ttf_font("arialbi.ttf", ["LiberationSans-BoldItalic.ttf", "DejaVuSans-BoldOblique.ttf"]),
    }

    def _get_font(family: str, is_b: bool, is_i: bool, size_px: int):
        tbl_f = sans_fonts if "arial" in (family or "").lower() else serif_fonts
        path = tbl_f.get((is_b, is_i)) or serif_fonts.get((is_b, is_i))
        if path:
            try:
                return ImageFont.truetype(path, size_px)
            except Exception:
                pass
        return ImageFont.load_default()

    def _wrap_block(draw_obj, clean_text: str, fnt, slot_w: int, first_indent: int):
        words = clean_text.split()
        if not words:
            return []
        wrapped: list[tuple[list[str], int, bool]] = []
        curr_words: list[str] = []
        first_line = True
        for w in words:
            ind_off = first_indent if first_line else 0
            avail_w = max(40, slot_w - ind_off)
            test_str = " ".join(curr_words + [w])
            tb = draw_obj.textbbox((0, 0), test_str, font=fnt)
            tw = tb[2] - tb[0]
            if tw <= avail_w or not curr_words:
                curr_words.append(w)
            else:
                wrapped.append((curr_words, ind_off, False))
                curr_words = [w]
                first_line = False
        if curr_words:
            wrapped.append((curr_words, first_indent if first_line else 0, True))
        return wrapped

    def _draw_wrapped_in_slot(
        draw_obj,
        wrapped_lines: list[tuple[list[str], int, bool]],
        fnt,
        size_px: int,
        slot_x0: int,
        slot_w: int,
        start_y: int,
        align: str,
        is_underline: bool,
    ) -> int:
        y = start_y
        line_step = int(round(size_px * 1.38))
        for line_words, indent_px, is_last_line in wrapped_lines:
            line_str = " ".join(line_words)
            tb = draw_obj.textbbox((0, 0), line_str, font=fnt)
            tw = tb[2] - tb[0]
            th = max(size_px, tb[3] - tb[1])

            if align == "center":
                draw_x = slot_x0 + max(0, (slot_w - tw) // 2)
                draw_obj.text((draw_x, y), line_str, fill=(15, 16, 20), font=fnt)
                if is_underline:
                    draw_obj.line([(draw_x, y + th + 3), (draw_x + tw, y + th + 3)], fill=(15, 16, 20), width=2)
            elif align == "right":
                draw_x = slot_x0 + max(0, slot_w - tw)
                draw_obj.text((draw_x, y), line_str, fill=(15, 16, 20), font=fnt)
                if is_underline:
                    draw_obj.line([(draw_x, y + th + 3), (draw_x + tw, y + th + 3)], fill=(15, 16, 20), width=2)
            elif align == "justify" and not is_last_line and len(line_words) > 2 and tw >= (slot_w - indent_px) * 0.72:
                word_widths = [draw_obj.textbbox((0, 0), wi, font=fnt)[2] - draw_obj.textbbox((0, 0), wi, font=fnt)[0] for wi in line_words]
                gap = (slot_w - indent_px - sum(word_widths)) / float(len(line_words) - 1)
                cur_x = float(slot_x0 + indent_px)
                for wi, ww in zip(line_words, word_widths):
                    draw_obj.text((int(round(cur_x)), y), wi, fill=(15, 16, 20), font=fnt)
                    cur_x += ww + gap
            else:
                draw_x = slot_x0 + indent_px
                draw_obj.text((draw_x, y), line_str, fill=(15, 16, 20), font=fnt)
                if is_underline:
                    draw_obj.line([(draw_x, y + th + 3), (draw_x + tw, y + th + 3)], fill=(15, 16, 20), width=2)
            y += line_step
        return y

    pdf_pages: list[Image.Image] = []
    raw_pages = snapshot.get("pages", []) or [{"layout": {"blocks": []}}]

    for page in raw_pages:
        canvas = Image.new("RGB", (a4_w, a4_h), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        curr_y = margin_top

        layout = page.get("layout", {}) or {}
        raw_blocks = list(layout.get("blocks", []) or [])
        pw_page = int(layout.get("width") or 1654)
        ph_page = int(layout.get("height") or 2339)

        letterhead, body_blocks = extract_letterhead_group(raw_blocks, pw_page, ph_page)
        if letterhead is not None:
            lh_logo, lh_rights = letterhead
            left_slot_w = int(content_w * 0.42)
            right_slot_x0 = margin_left + left_slot_w + 18
            right_slot_w = content_w - left_slot_w - 18

            r_y = curr_y
            for r_blk in lh_rights:
                r_st = r_blk.get("style") or {}
                r_txt = strip_markdown_tokens((r_blk.get("text") or "").strip())
                r_b = bool(r_st.get("bold", False))
                r_i = bool(r_st.get("italic", False))
                r_pt = min(12.5, float(r_st.get("fontSizePt", 11.5)))
                r_px = int(round(max(10.0, r_pt) * (200.0 / 72.0)))
                r_fnt = _get_font(str(r_st.get("fontFamily") or ""), r_b, r_i, r_px)
                r_wrap = _wrap_block(draw, r_txt, r_fnt, right_slot_w, 0)
                r_y = _draw_wrapped_in_slot(draw, r_wrap, r_fnt, r_px, right_slot_x0, right_slot_w, r_y, "left", False)
                r_y += 4
            right_h = max(80, r_y - curr_y)

            lb_bytes = _decode_block_image_bytes(lh_logo)
            logo_h_used = 0
            if lb_bytes:
                try:
                    logo_im = Image.open(io.BytesIO(lb_bytes)).convert("RGB")
                    max_lw = int(left_slot_w * 0.88)
                    max_lh = max(110, int(right_h * 0.85))
                    sc_l = min(max_lw / float(max(1, logo_im.width)), max_lh / float(max(1, logo_im.height)))
                    tw_l = max(90, int(round(logo_im.width * sc_l)))
                    th_l = max(48, int(round(logo_im.height * sc_l)))
                    logo_im = logo_im.resize((tw_l, th_l), Image.Resampling.LANCZOS)
                    lx = margin_left + max(0, (left_slot_w - tw_l) // 2)
                    ly = curr_y + max(0, (right_h - th_l) // 2)
                    canvas.paste(logo_im, (lx, ly))
                    logo_h_used = th_l
                except Exception:
                    pass
            curr_y += max(right_h, logo_h_used) + 8

        metrics, rows = group_blocks_into_rows(
            body_blocks,
            pw_page,
            ph_page,
        )

        prev_row_bottom = None
        for row in rows:
            row_top, row_bottom = _row_vertical_bounds(row)

            if len(row) >= 2:
                mode, col_specs = classify_row_columns(row, metrics)
                prepared: list[tuple[int, int, Any, int, list, str, bool]] = []
                cur_slot_x = margin_left
                max_row_h = 0
                for c_i, blk in enumerate(row):
                    frac, cell_align = col_specs[c_i]
                    slot_w = max(80, int(round(content_w * frac)))
                    s_meta = blk.get("style") or {}
                    raw_txt = (blk.get("text") or "").strip()
                    is_h = "heading" in str(blk.get("type", "")).lower()
                    is_b = bool(s_meta.get("bold", False) or is_h or ("**" in raw_txt))
                    is_i = bool(s_meta.get("italic", False) or (raw_txt.startswith("*") and raw_txt.endswith("*")))
                    is_u = bool(s_meta.get("underline", False) or ("<u>" in raw_txt) or ("__" in raw_txt))
                    clean_txt = strip_markdown_tokens(raw_txt)
                    if is_h and clean_txt.isupper():
                        clean_txt = clean_txt.upper()
                    pt_val = float(s_meta.get("fontSizePt", 13.0))
                    if mode == "center_pair":
                        pt_val = min(13.0, pt_val)
                    sz_px = int(round(max(11.0, min(20.0, pt_val)) * (200.0 / 72.0)))
                    fnt = _get_font(str(s_meta.get("fontFamily") or ""), is_b, is_i, sz_px)
                    wrapped = _wrap_block(draw, clean_txt, fnt, slot_w - 8, 0)
                    blk_h = max(1, len(wrapped)) * int(round(sz_px * 1.38))
                    max_row_h = max(max_row_h, blk_h)
                    prepared.append((cur_slot_x, slot_w, fnt, sz_px, wrapped, cell_align, is_u))
                    cur_slot_x += slot_w

                if curr_y + max_row_h > a4_h - margin_bottom:
                    pdf_pages.append(canvas)
                    canvas = Image.new("RGB", (a4_w, a4_h), (255, 255, 255))
                    draw = ImageDraw.Draw(canvas)
                    curr_y = margin_top

                for s_x0, s_w, fnt, sz_px, wrapped, c_align, is_u in prepared:
                    _draw_wrapped_in_slot(draw, wrapped, fnt, sz_px, s_x0, s_w, curr_y, c_align, is_u)

                curr_y += max_row_h + (2 if mode == "center_pair" else 8)
                prev_row_bottom = row_bottom
                continue

            # Hàng đơn 1 block
            block = row[0]
            b_type = str(block.get("type", "paragraph")).lower()
            raw_text = (block.get("text") or "").strip()
            logo_bytes_pdf = _decode_block_image_bytes(block)
            if not raw_text and not block.get("tableData") and not logo_bytes_pdf:
                continue

            style_meta = block.get("style", {}) or {}
            if _is_horizontal_divider_block(block):
                curr_y += 10
                draw.line([(margin_left, curr_y), (margin_left + content_w, curr_y)], fill=(75, 78, 88), width=2)
                curr_y += 16
                prev_row_bottom = row_bottom
                continue
            if logo_bytes_pdf:
                try:
                    logo_im = Image.open(io.BytesIO(logo_bytes_pdf)).convert("RGB")
                    bb = block.get("bbox") or [0, 0, 160, 160]
                    page_w_ref = max(400.0, float(layout.get("width") or 1654))
                    w_ratio = max(0.08, min(0.28, float(bb[2] - bb[0]) / page_w_ref))
                    target_w = max(110, min(320, int(round(content_w * w_ratio))))
                    sc_l = target_w / float(max(1, logo_im.width))
                    target_h = max(60, min(320, int(round(logo_im.height * sc_l))))
                    logo_im = logo_im.resize((target_w, target_h), Image.Resampling.LANCZOS)
                    if curr_y + target_h > a4_h - margin_bottom:
                        pdf_pages.append(canvas)
                        canvas = Image.new("RGB", (a4_w, a4_h), (255, 255, 255))
                        draw = ImageDraw.Draw(canvas)
                        curr_y = margin_top
                    l_align = str(style_meta.get("textAlign", "center")).lower()
                    if l_align == "left":
                        lx = margin_left
                    elif l_align == "right":
                        lx = margin_left + max(0, content_w - target_w)
                    else:
                        lx = margin_left + max(0, (content_w - target_w) // 2)
                    canvas.paste(logo_im, (lx, curr_y))
                    curr_y += target_h + 12
                    prev_row_bottom = row_bottom
                    continue
                except Exception:
                    pass
            is_heading = "heading" in b_type or b_type == "title"
            has_inline_markup = ("*" in raw_text) or ("<u>" in raw_text) or ("__" in raw_text)
            is_bold = bool(style_meta.get("bold", False) or is_heading)
            is_italic = bool(style_meta.get("italic", False))
            is_underline = bool(style_meta.get("underline", False))
            clean_text = strip_markdown_tokens(raw_text)
            if is_heading and clean_text.isupper():
                clean_text = clean_text.upper()

            size_pt = float(style_meta.get("fontSizePt", 14.0 if is_heading else 13.0))
            size_px = int(round(max(10.0, min(20.0, size_pt)) * (200.0 / 72.0)))
            fam_str = str(style_meta.get("fontFamily") or "")
            fnt = _get_font(fam_str, is_bold, is_italic, size_px)

            # Vẽ bảng có khung viền rõ nét, đúng tỉ lệ cột thực tế và giữ trọn xuống dòng (\n) trong từng ô
            table_data = block.get("tableData") if "table" in b_type else None
            if isinstance(table_data, dict) and table_data.get("headers"):
                headers = table_data.get("headers", [])
                t_rows = table_data.get("rows", [])
                n_cols = max(1, len(headers))
                raw_cw_p = table_data.get("colWidths")
                if isinstance(raw_cw_p, list) and len(raw_cw_p) == n_cols and sum(float(v) for v in raw_cw_p) > 0:
                    s_cwp = float(sum(float(v) for v in raw_cw_p))
                    col_ratios_p = [max(0.05, float(v) / s_cwp) for v in raw_cw_p]
                    s_cwp2 = sum(col_ratios_p)
                    col_ratios_p = [v / s_cwp2 for v in col_ratios_p]
                else:
                    col_ratios_p = [1.0 / n_cols] * n_cols
                col_ws_px = [max(42, int(round(content_w * r))) for r in col_ratios_p]
                if col_ws_px:
                    col_ws_px[-1] = max(42, content_w - sum(col_ws_px[:-1]))

                f_tbl = _get_font(fam_str, False, False, int(round(12.0 * 200.0 / 72.0)))
                f_hdr = _get_font(fam_str, True, False, int(round(12.0 * 200.0 / 72.0)))
                all_tbl_rows = [(headers, f_hdr, True)] + [(r, f_tbl, False) for r in t_rows]
                for r_vals, r_fnt, is_hdr_r in all_tbl_rows:
                    max_lines = 1
                    cell_wraps = []
                    cell_aligns = []
                    for c_i in range(n_cols):
                        raw_val = str(r_vals[c_i] if c_i < len(r_vals) else "")
                        val_clean = strip_markdown_tokens(raw_val)
                        # Tách trước theo ký tự xuống dòng (\n) để giữ 100% các gạch đầu dòng / mục xuống hàng trong ô!
                        sub_paras = val_clean.split("\n") if val_clean else [""]
                        wr_all = []
                        for sp_line in sub_paras:
                            lead_sp_pdf = len(sp_line) - len(sp_line.lstrip(" "))
                            sp_s = sp_line.strip()
                            if not sp_s:
                                wr_all.append(([], 0, True))
                            else:
                                cell_ind_px = min(max(0, col_ws_px[c_i] // 3), int(lead_sp_pdf * 7)) if lead_sp_pdf >= 2 else 0
                                wr_all.extend(_wrap_block(draw, sp_s, r_fnt, max(24, col_ws_px[c_i] - 16), cell_ind_px))
                        cell_wraps.append(wr_all)
                        max_lines = max(max_lines, len(wr_all))
                        if is_hdr_r:
                            cell_aligns.append("center")
                        else:
                            hdr_up = str(headers[c_i]).strip().upper()
                            is_c_col = (
                                hdr_up in ("STT", "TT", "DEADLINE", "GIỚI TÍNH", "NĂM SINH")
                                or col_ratios_p[c_i] <= 0.11
                                or (len(sub_paras) <= 2 and all(len(s.strip()) <= 14 for s in sub_paras if s.strip()) and any(ch.isdigit() for ch in val_clean))
                            )
                            cell_aligns.append("center" if is_c_col else "left")
                    row_px_h = max(52, max_lines * 42 + 16)
                    if curr_y + row_px_h > a4_h - margin_bottom:
                        pdf_pages.append(canvas)
                        canvas = Image.new("RGB", (a4_w, a4_h), (255, 255, 255))
                        draw = ImageDraw.Draw(canvas)
                        curr_y = margin_top
                    cx_run = margin_left
                    for c_i, (wr, c_al) in enumerate(zip(cell_wraps, cell_aligns)):
                        cw_i = col_ws_px[c_i]
                        draw.rectangle([cx_run, curr_y, cx_run + cw_i, curr_y + row_px_h], outline=(40, 40, 40), width=2)
                        _draw_wrapped_in_slot(draw, wr, r_fnt, 32, cx_run + 8, max(20, cw_i - 16), curr_y + 8, c_al, False)
                        cx_run += cw_i
                    curr_y += row_px_h
                curr_y += 12
                prev_row_bottom = row_bottom
                continue

            align = str(style_meta.get("textAlign", "center" if is_heading else "left")).lower()
            if "nhà xuất bản" in clean_text.lower() and len(clean_text.strip()) <= 45 and align != "left":
                align = "right"
            is_sig_right = is_right_half_signature_block(block, metrics)
            is_bullet = bool(re.match(r"^(?:\*+)?[-–—+*•]", raw_text))
            left_ind_pt_pdf = float(style_meta.get("leftIndentPt") or 0.0) if (not is_bullet and align not in ("center", "right")) else 0.0
            is_indented = bool(style_meta.get("isIndented", False)) and left_ind_pt_pdf < 10.0 and not is_bullet and align not in ("center", "right")

            if is_heading:
                curr_y += 10
            elif is_sig_right and prev_row_bottom is not None and row_top is not None:
                if (row_top - prev_row_bottom) > metrics["median_lh"] * 2.2:
                    curr_y += 72

            if is_sig_right:
                sig_slot_x0 = margin_left + int(content_w * 0.44)
                sig_slot_w = content_w - int(content_w * 0.44)
                wrapped = _wrap_block(draw, clean_text, fnt, sig_slot_w, 0)
                blk_h = max(1, len(wrapped)) * int(round(size_px * 1.38))
                if curr_y + blk_h > a4_h - margin_bottom:
                    pdf_pages.append(canvas)
                    canvas = Image.new("RGB", (a4_w, a4_h), (255, 255, 255))
                    draw = ImageDraw.Draw(canvas)
                    curr_y = margin_top
                curr_y = _draw_wrapped_in_slot(draw, wrapped, fnt, size_px, sig_slot_x0, sig_slot_w, curr_y, "center", is_underline)
                curr_y += 4
            else:
                left_ind_px = int(round(min(260.0, left_ind_pt_pdf) * (200.0 / 72.0))) if left_ind_pt_pdf >= 10.0 else 0
                eff_margin_left = margin_left + left_ind_px
                eff_content_w = max(240, content_w - left_ind_px)
                ind_pt_pdf = float(style_meta.get("indentPt") or 28.0) if is_indented else 0.0
                indent_px = int(round(max(16.0, min(48.0, ind_pt_pdf)) * (200.0 / 72.0))) if is_indented else 0
                if has_inline_markup:
                    # Vẽ từng từ theo đúng kiểu Bold / Italic / Bold-Italic / Underline nội tuyến trên trang PDF
                    styled_words: list[tuple[str, bool, bool, bool]] = []
                    for sp_txt, sp_b, sp_i, sp_u in parse_inline_styled_spans(raw_text, is_bold, is_italic, is_underline):
                        for w_tok in sp_txt.split():
                            styled_words.append((w_tok, sp_b, sp_i, sp_u))
                    rich_lines: list[tuple[list[tuple[str, bool, bool, bool]], int, bool]] = []
                    cur_line_sw: list[tuple[str, bool, bool, bool]] = []
                    cur_ind_r = indent_px
                    cur_w_r = 0
                    sp_w_px = int(draw.textlength(" ", font=fnt))
                    for sw_item in styled_words:
                        wt_s, wb_s, wi_s, wu_s = sw_item
                        f_w = _get_font(fam_str, wb_s, wi_s, size_px)
                        w_len = int(draw.textlength(wt_s, font=f_w))
                        max_line_w = eff_content_w - cur_ind_r
                        if cur_line_sw and (cur_w_r + sp_w_px + w_len) > max_line_w:
                            rich_lines.append((cur_line_sw, cur_ind_r, False))
                            cur_line_sw = [sw_item]
                            cur_ind_r = 0
                            cur_w_r = w_len
                        else:
                            cur_w_r = w_len if not cur_line_sw else (cur_w_r + sp_w_px + w_len)
                            cur_line_sw.append(sw_item)
                    if cur_line_sw:
                        rich_lines.append((cur_line_sw, cur_ind_r, True))

                    th_line = int(round(size_px * 1.38))
                    for r_words, r_ind, r_is_last in rich_lines:
                        if curr_y + th_line > a4_h - margin_bottom:
                            pdf_pages.append(canvas)
                            canvas = Image.new("RGB", (a4_w, a4_h), (255, 255, 255))
                            draw = ImageDraw.Draw(canvas)
                            curr_y = margin_top
                        w_widths = [int(draw.textlength(wt, font=_get_font(fam_str, wb, wi, size_px))) for wt, wb, wi, _ in r_words]
                        n_rw = len(r_words)
                        tot_w_words = sum(w_widths) + sp_w_px * max(0, n_rw - 1)
                        avail_w = eff_content_w - r_ind
                        if align == "center":
                            rx = eff_margin_left + max(0, (eff_content_w - tot_w_words) // 2)
                            gap_px = float(sp_w_px)
                        elif align == "right":
                            rx = eff_margin_left + max(0, eff_content_w - tot_w_words)
                            gap_px = float(sp_w_px)
                        elif align == "justify" and not r_is_last and n_rw > 1 and tot_w_words < avail_w:
                            rx = eff_margin_left + r_ind
                            gap_px = float(sp_w_px) + float(avail_w - tot_w_words) / float(n_rw - 1)
                            gap_px = min(gap_px, float(sp_w_px) * 3.0)
                        else:
                            rx = eff_margin_left + r_ind
                            gap_px = float(sp_w_px)
                        cur_x_f = float(rx)
                        for idx_rw, ((wt, wb, wi, wu), wl_px) in enumerate(zip(r_words, w_widths)):
                            f_w = _get_font(fam_str, wb, wi, size_px)
                            draw.text((int(round(cur_x_f)), curr_y), wt, fill=(15, 16, 20), font=f_w)
                            if wu:
                                ul_y_r = curr_y + int(round(size_px * 1.12))
                                next_u = (idx_rw + 1 < n_rw) and r_words[idx_rw + 1][3]
                                ul_end = int(round(cur_x_f + wl_px + (gap_px if next_u else 0.0)))
                                draw.line([(int(round(cur_x_f)), ul_y_r), (ul_end, ul_y_r)], fill=(15, 16, 20), width=max(1, size_px // 20))
                            cur_x_f += wl_px + gap_px
                        curr_y += th_line
                    curr_y += 6
                else:
                    wrapped = _wrap_block(draw, clean_text, fnt, eff_content_w, indent_px)
                    for l_words, l_ind, is_last in wrapped:
                        th_line = int(round(size_px * 1.38))
                        if curr_y + th_line > a4_h - margin_bottom:
                            pdf_pages.append(canvas)
                            canvas = Image.new("RGB", (a4_w, a4_h), (255, 255, 255))
                            draw = ImageDraw.Draw(canvas)
                            curr_y = margin_top
                        _draw_wrapped_in_slot(draw, [(l_words, l_ind, is_last)], fnt, size_px, eff_margin_left, eff_content_w, curr_y, align, is_underline)
                        curr_y += th_line
                    curr_y += 6

            prev_row_bottom = row_bottom

        pdf_pages.append(canvas)

    buf = io.BytesIO()
    pdf_pages[0].save(
        buf,
        format="PDF",
        resolution=200.0,
        save_all=True,
        append_images=pdf_pages[1:],
    )
    return buf.getvalue()
