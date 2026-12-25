import pytest

from worker.vietnamese_normalizer import normalize_vietnamese_text


@pytest.mark.parametrize(
    "sample",
    [
        "Số: 123/QĐ-UBND ngày 13-08-1945",
        "14/2024/HĐ-DOCFORCE",
        "a@doc-forge.vn",
        "https://doc-forge.vn:8080/tai-lieu/2024-01",
    ],
)
def test_preserves_protected_tokens_and_internal_hyphens(monkeypatch, sample: str):
    monkeypatch.delenv("LEGACY_DOMAIN_RULES", raising=False)
    out = normalize_vietnamese_text(sample)
    assert out == sample
    assert normalize_vietnamese_text(out) == out


def test_bullet_hyphen_normalized_only_at_line_start(monkeypatch):
    monkeypatch.delenv("LEGACY_DOMAIN_RULES", raising=False)
    assert normalize_vietnamese_text("-abc") == "- abc"
    assert normalize_vietnamese_text("-   abc") == "- abc"
    assert normalize_vietnamese_text("-13-08-1945") == "- 13-08-1945"
    assert normalize_vietnamese_text("–Nội dung en-dash") == "– Nội dung en-dash"
    assert normalize_vietnamese_text("—Trích dẫn em-dash") == "— Trích dẫn em-dash"
    assert normalize_vietnamese_text("Giai đoạn 1945–1975") == "Giai đoạn 1945 – 1975"
    assert normalize_vietnamese_text("--------") == "--------"


def test_legacy_domain_rules_gated_at_call_time(monkeypatch):
    sample = "sán xuất và giai cáp theo Mác~Lênin"
    monkeypatch.delenv("LEGACY_DOMAIN_RULES", raising=False)
    assert normalize_vietnamese_text(sample) == sample

    monkeypatch.setenv("LEGACY_DOMAIN_RULES", "false")
    assert normalize_vietnamese_text(sample) == sample

    monkeypatch.setenv("LEGACY_DOMAIN_RULES", "true")
    assert normalize_vietnamese_text(sample) == "sản xuất và giai cấp theo Mác - Lênin"
    assert normalize_vietnamese_text("INTERMANIANCES") == ""

    monkeypatch.setenv("LEGACY_DOMAIN_RULES", "false")
    assert normalize_vietnamese_text("INTERMANIANCES") == "INTERMANIANCES"


@pytest.mark.parametrize(
    "sample",
    [
        "Số: 123/QĐ-UBND ngày 13-08-1945",
        "14/2024/HĐ-DOCFORCE",
        "a@doc-forge.vn",
        "-abc",
        "1.2.Nội dung ( thử ) , kiểm tra .",
        "1, Mục đầu tiên",
        "",
        "   ",
    ],
)
def test_normalize_is_idempotent(monkeypatch, sample: str):
    monkeypatch.delenv("LEGACY_DOMAIN_RULES", raising=False)
    once = normalize_vietnamese_text(sample)
    twice = normalize_vietnamese_text(once)
    assert twice == once


def test_punctuation_list_markers_and_quotes():
    from worker.vietnamese_normalizer import sanitize_punctuation_and_symbols, finalize_paragraph_punctuation

    assert sanitize_punctuation_and_symbols("a! Ngành, nghề kinh doanh;") == "a) Ngành, nghề kinh doanh;"
    assert sanitize_punctuation_and_symbols("b! Cổ đông sáng lập") == "b) Cổ đông sáng lập"
    assert sanitize_punctuation_and_symbols("1.!! Doanh nghiệp phải thông báo") == "1. Doanh nghiệp phải thông báo"
    assert sanitize_punctuation_and_symbols('Cuộc đời! Không? -! Có" đổi thay..!') == 'Cuộc đời "Không" - "Có" đổi thay..!'
    assert sanitize_punctuation_and_symbols('Cuộc đời! Không" - "Có" đổi thay..!') == 'Cuộc đời "Không" - "Có" đổi thay..!'
    assert (
        finalize_paragraph_punctuation(
            'Câu 5. Giải thích nhận định "Tiêu chuẩn ghi nhận doanh thu, chi phí gắn liền với tiêu chuẩn ghi nhận tài sản hoặc tiêu chuẩn ghi nhận nợ phải trả?'
        )
        == 'Câu 5. Giải thích nhận định "Tiêu chuẩn ghi nhận doanh thu, chi phí gắn liền với tiêu chuẩn ghi nhận tài sản hoặc tiêu chuẩn ghi nhận nợ phải trả"'
    )
    assert (
        finalize_paragraph_punctuation(
            'Câu 9. Giải thích nhận định? Mỗi nghiệp vụ kinh tế phát sinh đều ảnh hưởng đến ít nhất hai đối tượng trong cân bằng kế toán?'
        )
        == 'Câu 9. Giải thích nhận định "Mỗi nghiệp vụ kinh tế phát sinh đều ảnh hưởng đến ít nhất hai đối tượng trong cân bằng kế toán"'
    )
    assert (
        finalize_paragraph_punctuation(
            'Câu 10. Giải thích nhận định? Mỗi nghiệp vụ kinh tế phát sinh không bao giờ phá vỡ được tính cân bằng đã được xác lập".'
        )
        == 'Câu 10. Giải thích nhận định "Mỗi nghiệp vụ kinh tế phát sinh không bao giờ phá vỡ được tính cân bằng đã được xác lập".'
    )
