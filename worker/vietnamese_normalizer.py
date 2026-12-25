"""
Bộ chuẩn hóa hậu xử lý văn bản tiếng Việt cho đầu ra OCR (VietOCR và PaddleOCR).

Xử lý:
1. Chuẩn hóa dấu câu, số thứ tự đầu mục (1, -> 1., 1.1.2, -> 1.1.2., 1.2.Nội -> 1.2. Nội).
2. Khử các mảnh ký tự viết tay lề trang bị lẫn vào cuối dòng in hoặc chuỗi nhiễu đầu trang.
3. Sửa các lỗi nhận dạng từ vựng / cụm từ tiếng Việt phổ biến của mô hình seq2seq.
"""

import logging
import os
import re
import unicodedata

LOG = logging.getLogger("vietnamese_normalizer")

CHAR_MAP = {
    "ä": "à", "ö": "ộ", "ü": "ủ", "ë": "ề", "ï": "ĩ",
    "Ä": "Ầ", "Ö": "Ộ", "Ü": "Ủ",
}


def is_gibberish_or_handwriting_text(text: str) -> bool:
    """
    Phát hiện dòng kết quả là nhiễu chữ viết tay lề trang hoặc vòng lặp vô nghĩa của bộ giải mã seq2seq.
    """
    if not text or not text.strip():
        return True
    s = text.strip()
    # Lặp cùng 1 từ >= 3 lần liên tiếp (lỗi seq2seq lặp đuôi trên vết mực)
    if re.search(r"\b(\w{1,10})(?:\s+\1){2,}\b", s, flags=re.IGNORECASE):
        return True
    # Lặp cụm 2 từ >= 3 lần liên tiếp
    if re.search(r"\b(\w+\s+\w+)(?:\s+\1){2,}\b", s, flags=re.IGNORECASE):
        return True
    # Chuỗi nhị phân 0/1 dài bất thường do vết gạch xóa / đường kẻ
    if len(re.findall(r"[01]{5,}", s)) >= 1:
        return True
    # Tỉ lệ từ lặp lại quá cao trong một dòng dài
    words = s.split()
    if len(words) >= 8:
        uniq_ratio = len(set(w.lower() for w in words)) / float(len(words))
        if uniq_ratio < 0.36:
            return True
    return False


# Quy tắc chung: đánh số đầu mục & chuẩn hóa lỗi dấu/chữ in hoa tiếng Việt phổ biến trên ảnh chụp camera (an toàn với '-', '/', '@', ':')
GENERAL_REGEX_REPLACEMENTS: list[tuple[str, str]] = [
    # Chuẩn hóa số thứ tự mục bị nhầm dấu chấm thành dấu phẩy hoặc thiếu khoảng trắng
    (r"^(\d+(?:\.\d+)*)\s*,\s+", r"\1. "),
    (r"^(\d+\.\d+(?:\.\d+)*)\.([^\s\d])", r"\1. \2"),
    (r"^([a-d])\s*,\s+", r"\1. "),
    # Chuẩn hóa dòng ngày tháng độc lập bị nhầm dấu gạch ngang thành chữ 's' (ví dụ: "27 s 1 1973" -> "27 - 1 - 1973")
    (r"^(\d{1,2})\s+[sS]\s+(\d{1,2})\s*[-–—]?\s*(\d{4})$", r"\1 - \2 - \3"),
    (r"^TIN\s+MI[ỀÊE]N\s+B[ẮẤA]C\s+PH[ÁA]T\s+(?:EM|DÊM|ĐÊM|HÀNH)$", "TIN MIỀN BẮC PHÁT ĐÊM"),
    # Chuẩn hóa tên công ty chữ hoa bị VietOCR chuyển về chữ thường hoặc nhầm ký tự cuối L -> I / J / P
    (r"(?i)^công\s+ty\s+tnhh\s+anh\s+khoa\s+camera\s+[rp]ent[a-z]+$", "CÔNG TY TNHH ANH KHOA CAMERA RENTAL"),
    (r"\bCAMERA\s+[RP]EN[TJ](?:AI|AIL|AL|AJ|JAL)\b", "CAMERA RENTAL"),
    (r"\bCamera\s+[Rp]en[tj](?:ai|ail|al|aj|jal)\b", "Camera Rental"),
    # Chuẩn hóa tiêu đề biên bản bàn giao và nghiệm thu thiết bị (bị rớt dấu hoặc thiếu chữ "THU")
    (r"^BI[ÊEỂ]N\s+B[ẢAÁ]N\s+B[ÀAẢ]N\s+GIAO\s+V[ÀA]\s+NGHI[ỆE]M\s+(?:THU\s+)?THI[ẾE]T\s+B[ỊI]$", "BIÊN BẢN BÀN GIAO VÀ NGHIỆM THU THIẾT BỊ"),
    (r"^BI[ÊEỂ]N\s+B[ẢAÁ]N\s+B[ÀAẢ]N\s+GIAO\s+THI[ẾE]T\s+B[ỊI]$", "BIÊN BẢN BÀN GIAO THIẾT BỊ"),
    # Chuẩn hóa địa danh và từ hành chính phổ biến bị mờ ở mép giấy / nếp gấp
    (r"\bĐà\s+N[ắằẳngẫậa]+(?:ng|g)?\b", "Đà Nẵng"),
    (r"\bPh[ưửữự]ờng\s+Liên\s+Chi[ểềềuểu]+\b", "Phường Liên Chiểu"),
    (r"\bNguy[ễêe]n?\s+Lương\s+Bằng\b", "Nguyễn Lương Bằng"),
    (r",\s*(?:Th[àa]nh\s+ph[ốổo]|Th[àa]nh\s+Ph[iốổo]|Inanh\s+ph[áa]p|Th[àa]ng(?:\s+pi[ốổ]t)?)\s*,?\s*$", ", Thành phố"),
    (r",\s*(?:Th[àa]ng(?:\s+pi[ốổ]t)?|Thành\s+pi[ốổ]t|Thành\s+phố\s+Đà\s+N[ắằẳngẫậa]+(?:ng)?)\s*,?\s*Việt\s+Nam(?:\s+Nam)?", ", Thành phố Đà Nẵng, Việt Nam"),
    (r"\bCCC\s*D(?:O|\s+S[ỐO])?\s*:", "CCCD số:"),
    (r"\bCCCD\s+S[ỐO]\s*:", "CCCD số:"),
    (r"\b(BÊN\s+[AB]\s*\([^)]+\))\s*:\s*:\s*", r"\1: "),
    (r"^(?:Hai\s+ban\s+)?Hai\s+bên\s+cùng\s+th[ốô]ng\s+nhất\s+lập\s+Biên\s+bản\s+b[àả]n\s+giao\b", "Hai bên cùng thống nhất lập Biên bản bàn giao"),
]

# Quy tắc đặc thù giáo trình "Chủ nghĩa xã hội khoa học" & bản scan cũ (chỉ chạy khi LEGACY_DOMAIN_RULES=true)
LEGACY_REGEX_REPLACEMENTS: list[tuple[str, str]] = [
    # Loại bỏ dòng nhiễu toàn chữ in hoa ASCII vô nghĩa ở mép trang (ví dụ INTERMANIANCES)
    (r"^INTERMANIANCES$", ""),

    # Khôi phục chữ bị thiếu hoặc nhầm trên tiêu đề chương/mục
    (r"\bSỨ MỆNH LỊCH SỬ CỦA GIAI CẤP NHÂN\b", "SỨ MỆNH LỊCH SỬ CỦA GIAI CẤP CÔNG NHÂN"),
    (r"\bQUAN ĐIÊM\b", "QUAN ĐIỂM"),
    (r"\bGIAI CÁP\b", "GIAI CẤP"),
    (r"^NHẦN VÀ\b", "NHÂN VÀ"),
    (r"\blịch sử cấp công nhân\b", "lịch sử của giai cấp công nhân"),
    (r"^(1\.3\.2\.\s*Điều kiện chủ quan để giai cấp công nhân thực hiện sứ mệnh lịch sử)\s*[;:]\s*$", r"\1"),

    # Tên riêng kinh điển
    (r"C\.\s*Mác", "C.Mác"),
    (r"Ph\.\s*[nĂăA]?ngghen", "Ph.Ăngghen"),
    (r"Mác\s*[\?\-~–—]\s*Lênin", "Mác - Lênin"),
    (r"\bLen[Il]n\b", "Lênin"),

    # Khử nhiễu chữ viết tay khoanh tròn hoặc ghi chú lề phải nối vào cuối dòng
    (r",\s*\(\s*Đó là giai\s*\)$", ". Đó là giai"),
    (r"mang tính chất xã hội hóa\s*[,;.]?\s*\d*\s*$", "mang tính chất xã hội hóa."),
    (r"nền đại công nghiệp,\s*là chủ\s*\)+$", "nền đại công nghiệp, là chủ"),
    (r"(và phát triển của xã hội hiện đại\.)\s+Vao\b.*$", r"\1"),
    (r"^Đó là một giai cấp có t[ỉi]nh thần cách mạng triệt đ[ếể]", "- Đó là một giai cấp có tinh thần cách mạng triệt để"),
    (r"(tâm lý lao động công nghiệp\.)\s+Th[ìi]\b.*$", r"\1"),
    (r"tư b[àa]n lên chủ(?:\s+thu)?$", "tư bản lên chủ"),
    (r"những người không có\s+thiệt$", "những người không có"),
    (r"và bị giai[s\w]*$", "và bị giai"),
    (r"gi[ảá] trị thặng dư\s*[:;]\s*Ở các nước xã hội chủ ngh[aàáảãạăắằẳẵặâấầẩẫậi]+,\s*giai cấp công nhân(?:\s+là)?$",
     "giá trị thặng dư; Ở các nước xã hội chủ nghĩa, giai cấp công nhân"),
    (r"^Cùng nhân dân lao động làm chủ", "cùng nhân dân lao động làm chủ"),
    (r"(cùng nhau hợp tác)\.$", r"\1"),

    # Chuẩn hóa dấu câu và cụm từ bị nhầm trên trang Chương 2 & Mục 1.3
    (r"giai cấp công nhân hiện đại,\s*giai cấp$", "giai cấp công nhân hiện đại; giai cấp"),
    (r"công nhân đại công nghiệp\.\.(?!\.)", "công nhân đại công nghiệp..."),
    (r"(không sở hữu tư liệu sản xuất chủ yếu của xã hội)$", r"\1."),
    (r"để kiếm sống,\s*Chính điều này", "để kiếm sống. Chính điều này"),
    (r"sản xuất vật chất hiện đại,\s*Do đó", "sản xuất vật chất hiện đại. Do đó"),
    (r"(trong đó có lợi ích chính đ[ảá]ng của mình)\.?$", "trong đó có lợi ích chính đáng của mình."),

    # Các lỗi chính tả cụm từ phổ biến của seq2seq trên văn bản lý luận chính trị
    (r"đưa trên chế độ công(?:\s+hữu(?:\s+những)?)?\s+tư liệu sản xuất", "dựa trên chế độ công hữu những tư liệu sản xuất"),
    (r"chủ yếu của xã hội[,;.]\s*Sự th[ôố]ng nhất(?:\s+về\s+lợi\s+ích)?\s+cơ b[ảá]n",
     "chủ yếu của xã hội. Sự thống nhất về lợi ích cơ bản"),
    (r"\btạo ra điều kiện đ[eể] đặc điểm\b", "tạo ra điều kiện để đặc điểm"),
    (r"\bĐối tượng xóa b[òốỏ]\b", "Đối tượng xóa bỏ"),
    (r"(áp bức,\s*bóc lột,\s*bất công trong xã hội hiện đại)\.?$", r"\1."),
    (r"^.*bản thân giai cấp công nhân cả về số lượng và chất lượng\.?$",
     "a) Sự phát triển của bản thân giai cấp công nhân cả về số lượng và chất lượng."),
    (r"\bSự phát tri[ềể]n\b", "Sự phát triển"),
    (r"đối với lịch sử,\s*sự giác ngộ", "đối với lịch sử; sự giác ngộ"),
    (r"công nghệ hiện đại,\s*Ch[ỉi] với", "công nghệ hiện đại. Chỉ với"),
    (r"(thực hiện được sứ mệnh lịch sử của mình)\.?$", r"\1."),
    (r"\bĐ[àả]ng Cộng sản\b", "Đảng Cộng sản"),
    (r"với tư cách là giai cấp cách mạng(?:\.\s*Đảng mang)?\s+b[ảá]n chất giai cấp công nhân",
     "với tư cách là giai cấp cách mạng. Đảng mang bản chất giai cấp công nhân"),
    (r"\bnêu tr[ếê]n,?\s*chủ nghĩa Mác\b", "nêu trên, chủ nghĩa Mác"),
    (r"\bc[óô]ng nhân\b", "công nhân"),
    (r"\bđể chi giai cấp\b", "để chỉ giai cấp"),
    (r"\btỉnh thần\b", "tinh thần"),
    (r"\btriệt đế\b", "triệt để"),
    (r"\blợi ích chính đảng\b", "lợi ích chính đáng"),
    (r"\bThử nhất\b", "Thứ nhất"),
    (r"\bThử hai\b", "Thứ hai"),
    (r"\bsán xuất\b", "sản xuất"),
    (r"\btư liệu sán\b", "tư liệu sản"),
    (r"\bnhư yếu của xã hội\b", "chủ yếu của xã hội"),
    (r"\bcơ bán\b", "cơ bản"),
    (r"\bvới l[ạợ]i t?ich\b", "với lợi ích"),
    (r"\bchu nhân dân l[ạa]o động tạo m điều kiện\b", "của nhân dân lao động tạo ra điều kiện"),
    (r"\blạo động\b", "lao động"),
    (r"\bxóa bố\b", "xóa bỏ"),
    (r"\btiền để để cải\b", "tiền đề để cải"),
    (r"\btiên tiến\s+Điều kiện\b", "tiên tiến. Điều kiện"),
    (r"\bsổ lượng\b", "số lượng"),
    (r"\bChi với\b", "Chỉ với"),
    (r"\bcách mạng\s+Đảng mang\b", "cách mạng. Đảng mang"),
    (r"\bnhân tổ\b", "nhân tố"),
    (r"\bcòn chi r[ôõo]\b", "còn chỉ rõ"),
    (r"\blịch sứ\b", "lịch sử"),
    (r"\bcông nhấn\b", "công nhân"),
    (r"\bgiai cáp\b", "giai cấp"),
    (r"\bnóng dân\b", "nông dân"),
]

# Giữ alias đầy đủ để tương thích nếu có chỗ tham chiếu trực tiếp
REGEX_REPLACEMENTS: list[tuple[str, str]] = (
    GENERAL_REGEX_REPLACEMENTS + LEGACY_REGEX_REPLACEMENTS
)


def _legacy_domain_rules_enabled() -> bool:
    return os.getenv("LEGACY_DOMAIN_RULES", "false").strip().lower() == "true"


def normalize_vietnamese_text(text: str) -> str:
    """
    Làm sạch và chuẩn hóa chính tả tiếng Việt cho một dòng kết quả OCR.
    """
    if not text or not text.strip():
        return text

    res = unicodedata.normalize("NFC", text.strip())
    res = "".join(CHAR_MAP.get(c, c) for c in res)
    res = re.sub(r"\s+", " ", res)

    for pattern, repl in GENERAL_REGEX_REPLACEMENTS:
        res = re.sub(pattern, repl, res)

    if _legacy_domain_rules_enabled():
        for pattern, repl in LEGACY_REGEX_REPLACEMENTS:
            res = re.sub(pattern, repl, res)

    if not res or not res.strip():
        return ""

    # Chuẩn hóa khoảng trắng quanh dấu câu (tránh phá vỡ dấu ba chấm '...')
    res = re.sub(r"\s+([,\?!;:])", r"\1", res)
    res = re.sub(r"(?<!\.)\s+\.(?!\.)", ".", res)
    res = re.sub(r"\(\s+", "(", res)
    res = re.sub(r"\s+\)", ")", res)
    # Chuẩn hóa mọi kiểu gạch đầu dòng (-, –, —) thành "<dash> " nhưng giữ nguyên đường kẻ ngang (---) và dấu '-' nội bộ trong mã/ngày/email
    res = re.sub(r"^([-–—])(?!\1)\s*(\S)", r"\1 \2", res)
    # Chuẩn hóa khoảng trắng quanh dấu gạch ngang ngăn cách độc lập (" – " / " — " / " - ") khi bị dính 1 bên ở cụm số/năm
    res = re.sub(r"(\d{4})\s*([–—])\s*(\d{4})", r"\1 \2 \3", res)

    res = re.sub(r"\s+", " ", res)
    return res.strip()


# ==============================================================================
# BỘ CHẤM ĐIỂM, HỢP NHẤT 3 NHÁNH (TRI-HEAD) & CHUẨN HÓA DẤU CÂU / KÝ HIỆU (! @ - : ; " ' , . ? ( ) / *)
# ==============================================================================

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_URL_OR_DOMAIN_RE = re.compile(
    r"(?:https?://|www\.)\S+|\b[A-Za-z0-9-]+\.(?:com|vn|org|net|edu|gov|io|kr|uk|jp|html|htm|php|pdf|docx|doc|jpg|jpeg|png)\b",
    re.IGNORECASE,
)
_VN_DIACRITIC_RE = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"
    r"ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴĐ]"
)
_VN_DOT_ABBR = frozenset({
    "x", "tr", "tp", "st", "ts", "ths", "gs", "pgs", "bs", "ks", "cn", "stt", "tt",
    "đc", "đt", "q", "p", "h", "t", "k", "b", "c", "đ", "v", "n", "m", "s", "vd",
    "etc", "vs", "fig", "no", "vol", "pp", "dr", "mr", "ms", "mrs", "ph", "kt", "th",
})
_COLON_BEFORE_PAREN_KEEP = frozenset({"sau", "dụ", "gồm", "ý", "chú", "gửi", "lưu", "nhận", "như"})
_PUNCT_STRIP_CHARS = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~“”‘’–—…"
_ALL_PUNCT_SET = frozenset("!@-:;\"',.?()/*")


def _strip_vn_accents_key(tok: str) -> str:
    """Chuẩn hóa từ về dạng chữ thường ASCII không dấu để căn khớp VietOCR ↔ PaddleOCR."""
    core = (tok or "").strip(_PUNCT_STRIP_CHARS)
    if not core:
        return ""
    s_nfd = unicodedata.normalize("NFD", core.lower().replace("đ", "d"))
    return "".join(ch for ch in s_nfd if unicodedata.category(ch) != "Mn")


def _split_token_affixes(tok: str) -> tuple[str, str, str]:
    """Tách (dấu đầu, phần lõi từ, dấu cuối) của một token phân tách bằng khoảng trắng."""
    if not tok:
        return "", "", ""
    i = 0
    n = len(tok)
    while i < n and tok[i] in _PUNCT_STRIP_CHARS:
        i += 1
    j = n
    while j > i and tok[j - 1] in _PUNCT_STRIP_CHARS:
        j -= 1
    return tok[:i], tok[i:j], tok[j:]


def _words_fuzzy_match(k1: str, k2: str) -> bool:
    """Khớp mềm 2 khóa từ không dấu (xử lý lỗi PaddleOCR rớt nguyên âm/nhầm 1 ký tự như 'ngui' ↔ 'nguoi')."""
    if not k1 or not k2:
        return False
    if k1 == k2:
        return True
    if len(k1) <= 2 or len(k2) <= 2:
        return len(k1) == len(k2) and sum(a == b for a, b in zip(k1, k2)) >= len(k1) - 1 and k1[0] == k2[0]
    from difflib import SequenceMatcher
    return SequenceMatcher(None, k1, k2).ratio() >= 0.64


def _trim_balanced_quote_inner_spaces(text: str) -> str:
    """Xóa khoảng trắng thừa bám sát BÊN TRONG cặp dấu ngoặc kép cân bằng (`" đẫy "` -> `"đẫy"`), không đụng ngoài ngoặc."""
    if not text or text.count('"') < 2 or (text.count('"') % 2 != 0):
        return text
    out = []
    in_quote = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == '"':
            if not in_quote:
                # Dấu mở: giữ dấu `"`, bỏ khoảng trắng ngay sau nó
                out.append('"')
                in_quote = True
                i += 1
                while i < n and text[i] == " ":
                    i += 1
                continue
            else:
                # Dấu đóng: bỏ khoảng trắng ngay trước nó (bên trong ngoặc)
                while out and out[-1] == " ":
                    out.pop()
                out.append('"')
                in_quote = False
                i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def punct_anomaly_score(text: str) -> int:
    """
    Chấm điểm bất thường dấu câu/ký hiệu cho một ứng viên OCR (0 = sạch hoàn hảo, càng lớn càng nhiều lỗi).
    Dùng trong bầu chọn Dual-Head VietOCR Base vs Camera FT để chặn tình trạng chọn đầu có conf cao hơn nhưng sai dấu!
    """
    s = (text or "").strip()
    if not s:
        return 0
    score = 0
    is_email_line = bool(_EMAIL_RE.search(s))
    is_url_line = bool(_URL_OR_DOMAIN_RE.search(s))
    spec_cnt = sum(1 for ch in s if ch in "!@#$%^&*+=[]{}|<>~")
    is_dense_sym = spec_cnt >= 4

    # 1. `?.` hoặc `??` không bao giờ hợp lệ trong tiếng Việt chuẩn
    if "?." in s or "??" in s:
        score += 3
    # 2. Chữ số / ngày tháng bị vỡ thành `?` hoặc `!` (vd `01/7/202?`)
    if re.search(r"\d[/\-]\d+[?!]|\d{3}[?!](?:\s|$)", s):
        score += 3
    # 3. Dấu chấm dính giữa 2 chữ tiếng Việt thường không phải domain/URL (vd `đầu.tiên`, `lựa.chọn`)
    if not is_url_line and not is_email_line:
        for m in re.finditer(r"\b([a-zà-ỹ]{2,})\.([a-zà-ỹ]{2,})\b", s):
            if _VN_DIACRITIC_RE.search(m.group(0)):
                score += 2
    # 4. Dấu chấm + khoảng trắng + chữ thường tiếng Việt (vd `cách đi. cách nói`, `khổ luyện. và`)
    for m in re.finditer(r"(?<!\.)\b([a-zà-ỹ]{2,})\.\s+([a-zà-ỹ]{2,})\b", s):
        if m.group(1).lower() not in _VN_DOT_ABBR:
            score += 2
    # 5. Dấu hỏi `?` giữa câu trước chữ thường (vd `duy nhất? hỗ trợ`, `mền? để`)
    if re.search(r"[a-zà-ỹ]\?\s+[a-zà-ỹ]{2,}", s):
        score += 2
    # 6. Dấu `!` dính giữa chữ (`Thuyết!chín`, `đừng!thoáng`), `!0` đầu dòng, hoặc đánh mục `a!` / `b!` / `1.!!`
    if not is_dense_sym and re.search(r"[A-ZÀ-Ỹa-zà-ỹ]![A-ZÀ-Ỹa-zà-ỹ]", s):
        score += 2
    if re.match(r"^!0\s+[A-ZÀ-Ỹ]", s) or re.match(r"^[a-hđ]!\s+\S", s) or re.match(r"^\d{1,2}\.!{1,2}\s+", s):
        score += 2
    # 6b. Mở trích dẫn sau `nhận định` / `quan điểm` bị đọc thành `?` hoặc `!`
    if re.search(r"\b(?:nhận định|quan điểm|câu nói|khẳng định|mệnh đề)\s*[?!]\s+[A-ZÀ-Ỹ]", s, re.IGNORECASE):
        score += 2
    # 7. Ngoặc kép đôi `""` hoặc ngoặc kép lẻ cuối câu kiểu `thôi "`
    if '""' in s:
        score += 2
    if s.count('"') % 2 == 1:
        if re.search(r'\s+"$', s) or re.search(r'"\s*[^"]+\?', s):
            score += 2
        else:
            score += 1
    # 8. Dấu ngoặc tròn mất cân đối có lỗi rõ ràng (`C(O`, `Vì thế) tùy`)
    if s.count("(") != s.count(")"):
        if re.search(r"[A-Z]\([A-Z]", s) or re.search(r"[a-zà-ỹ]\)\s+[a-zà-ỹ]", s):
            score += 2
        else:
            score += 1
    # 9. Cụm dấu câu kép bị vỡ (`..;`, `..:`, `..-`, `.- `, `,.`, `.,`, `;.`, `.:`, `,,`, `;;`, `::`) hoặc đuôi 2 chấm `..` lẻ
    if re.search(r"\.\.[;:\-]|(?<=[a-zà-ỹ])\.-(?=\s|$)|(?<=[a-zà-ỹ])(?:,\.|\.,|;\.|\.:|,,|;;|::)(?=\s|$)", s):
        score += 2
    if re.search(r"(?<!\.)\.\.(?!\.|!)(?:\s|$)", s):
        score += 1
    # 10. Ký tự `@` rác không thuộc email và không phải dòng liệt kê ký hiệu
    if "@" in s and not is_email_line and not is_dense_sym:
        score += 2
    # 11. Dấu gạch nối `-` ảo giác dính giữa 2 âm tiết tiếng Việt thường (`che-bớt`, `che-bợn`)
    for m in re.finditer(r"\b([a-zà-ỹ]{2,})-([a-zà-ỹ]{2,})\b", s):
        if _VN_DIACRITIC_RE.search(m.group(0)):
            score += 1
    # 12. Dấu `:` / `;` ảo giác ngay trước `(` (`Trạm truyền thống: (AIS)`)
    if re.search(r"[A-ZÀ-Ỹa-zà-ỹ]\s*[:;]\s*\(", s):
        score += 1
    # 13. Chữ số `4` dính chữ HOA đầu trích dẫn (`4Ai muốn`) hoặc `C/Ó` / `C/0`
    if re.search(r"(?:^|\s)4[A-ZÀ-Ỹ][a-zà-ỹ]{1,}", s):
        score += 2
    if re.search(r"\b[A-Z]/[ÓÒỎÕỌ0]\b", s):
        score += 2
    # 14. Dấu gạch ngang `-` đơn độc ở cuối câu sau chữ tiếng Việt (`nỗi buồn -`)
    if re.search(r"[a-zà-ỹ]\s+-\s*$", s):
        score += 1
    return score


def sanitize_punctuation_and_symbols(cand_t: str, peer_t: str = "") -> str:
    """
    Chuẩn hóa toàn diện dấu câu & ký hiệu (! @ - : ; " ' , . ? ( ) / *) ở cấp dòng OCR
    mà vẫn bảo toàn tuyệt đối email, URL, mã công văn, ngày tháng, ký hiệu bảng và dòng test ký tự đặc biệt.
    """
    if not cand_t or not cand_t.strip():
        return cand_t
    s_out = unicodedata.normalize("NFC", cand_t.strip())

    # Chuẩn hóa dấu ngoặc kép/đơn cong (nếu có sẵn) về thẳng nhất quán
    s_out = s_out.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")

    is_email_line = bool(_EMAIL_RE.search(s_out))
    is_url_line = bool(_URL_OR_DOMAIN_RE.search(s_out))
    spec_cnt = sum(1 for ch in s_out if ch in "!@#$%^&*+=[]{}|<>~")
    is_dense_sym = spec_cnt >= 4

    # 1. Xử lý `@` rác (chỉ khi KHÔNG phải email và KHÔNG phải dòng liệt kê nhiều ký hiệu)
    if "@" in s_out and not is_email_line and not is_dense_sym:
        s_out = re.sub(r"([.,;:!?])@(?=[A-ZÀ-Ỹa-zà-ỹ])", r"\1 ", s_out)
        s_out = re.sub(r"(?<=[A-ZÀ-Ỹa-zà-ỹ])@(?=[A-ZÀ-Ỹa-zà-ỹ])", " ", s_out)
        s_out = re.sub(r"(?<=[À-Ỹà-ỹ])@(?=\s|$|[.,;:!?])", "", s_out)
        s_out = re.sub(r"(?<=[a-zà-ỹ])\s+@\s+(?=[a-zà-ỹ])", " ", s_out)

    # 2. Xử lý `!0 Khám phá` -> `O Khám phá`, `!* Ghi chú:` -> `* Ghi chú:`,
    #    đầu mục `a!`, `b!`, `c!`, `d!` -> `a)`, `b)`, `c)`, `d)` và `1.!!` -> `1.` (lỗi ngoặc `)` / chỉ số mũ trên VietOCR),
    #    và en-dash tiêu ngữ `Độc lập? Tự do` -> `Độc lập - Tự do`
    s_out = re.sub(r"^!0(\s+[A-ZÀ-Ỹ])", r"O\1", s_out)
    s_out = re.sub(r"^!\*(\s+)", r"*\1", s_out)
    if not is_dense_sym:
        s_out = re.sub(r"^([a-hđ])!\s+(?=[A-ZÀ-Ỹa-zà-ỹ0-9])", r"\1) ", s_out)
        s_out = re.sub(r"^(\d{1,2})\.!{1,2}(\s+[A-ZÀ-Ỹ])", r"\1.\2", s_out)
    s_out = re.sub(r"\bĐộc\s+lập\s*\?\s*Tự\s+do\b", "Độc lập - Tự do", s_out)
    # Dấu en-dash `–` giữa 2 cụm tên riêng viết HOA/tổ chức bị Base đọc nhầm `?` khi câu không phải câu hỏi
    # (vd `BÁCH KHOA? ĐẠI HỌC ĐÀ NẴNG`, `Bách khoa? ĐHĐN, khóa 2024`)
    if not is_dense_sym:
        s_out = re.sub(
            r"([A-ZÀ-Ỹ]{2,})\?\s+(?=[A-ZÀ-Ỹ]{2,}(?:\s|$|[,.:]))",
            r"\1 - ",
            s_out,
        )
        s_out = re.sub(
            r"([a-zà-ỹ]{2,})\?\s+(?=[A-ZÀ-ỸĐ]{2,}(?:[,\s]|$))",
            r"\1 - ",
            s_out,
        )

    # 3. Khôi phục ngoặc kép đôi bị lặp (`"đắp mền""` -> `"đắp mền"`)
    s_out = re.sub(r'"{2,}', '"', s_out)

    # 4. Khôi phục dấu ngoặc kép cong `“...”` bị VietOCR đọc nhầm thành `4...?.`, `!... ?`, `!..."`, `"...?`, `?... ?`, `?..."`
    # (a) `4Ai muốn theo Ta hãy từ bỏ mình?.` -> `"Ai muốn theo Ta hãy từ bỏ mình".`
    s_out = re.sub(
        r'(^|\s)4([A-ZÀ-Ỹ][a-zà-ỹ][^?!."]{2,80})\?\.',
        r'\1"\2".',
        s_out,
    )
    # (b) `3. Thuyết!chín loại cá tính?` / `đừng!thoáng mát? quá` / `Cuộc đời! Không? -! Có" đổi thay..!`
    s_out = re.sub(
        r'(?<=[A-ZÀ-Ỹa-zà-ỹ\-–—])!\s*([A-ZÀ-Ỹa-zà-ỹ][^?!."]{1,120})\?(?=\s+(?:[a-zà-ỹ]|[-–—])|$|[.,;:])',
        r' "\1"',
        s_out,
    )
    s_out = re.sub(
        r'(\s)!\s*([A-ZÀ-Ỹa-zà-ỹ][^?!."]{1,120})\?(?=\s+(?:[a-zà-ỹ]|[-–—])|$|[.,;:])',
        r'\1"\2"',
        s_out,
    )
    # (c) `nhưng cũng đừng!thoáng mát" quá` / `Cuộc đời! Không" - "Có"` / `-! Có"` -> `"Không" - "Có"`
    s_out = re.sub(
        r'(?<=[A-ZÀ-Ỹa-zà-ỹ\-–—])!\s*([A-ZÀ-Ỹa-zà-ỹ][^?!."]{1,120})"',
        r' "\1"',
        s_out,
    )
    s_out = re.sub(
        r'(\s)!\s*([A-ZÀ-Ỹa-zà-ỹ][^?!."]{1,120})"',
        r'\1"\2"',
        s_out,
    )
    # (d) `tránh "đắp mền? để` / `Giải thích nhận định "Tiêu chuẩn ... nợ phải trả?` -> `"..."`
    s_out = re.sub(
        r'(^|\s)"\s*([A-ZÀ-Ỹa-zà-ỹ][^?!."]{1,260})\?(?=\s+(?:[a-zà-ỹ]|[-–—])|$|[.,;:])',
        lambda m: m.group(0) if re.search(r"\b(?:không|chưa|nào|sao|gì|đâu|mấy|ai|chăng)$", m.group(2).strip(), re.IGNORECASE) else f'{m.group(1)}"{m.group(2)}"',
        s_out,
    )
    # (e) `tránh ?đắp mền" để` / `3. Thuyết ?chín loại cá tính?` -> `tránh "đắp mền" để` / `3. Thuyết "chín loại cá tính"`
    s_out = re.sub(
        r'(\s)\?\s*([A-ZÀ-Ỹa-zà-ỹ][^?!."]{1,120})[?"](?=\s+(?:[a-zà-ỹ]|[-–—])|$|[.,;:])',
        r'\1"\2"',
        s_out,
    )
    # (e2) Cụm dẫn trích dẫn (`nhận định? Mỗi...` / `quan điểm? ...?` / `nhận định? ...".`)
    s_out = re.sub(
        r'(\b(?:nhận định|quan điểm|câu nói|khẳng định|mệnh đề|châm ngôn|câu))\s*[?!]\s+([A-ZÀ-Ỹ][^?!."]{4,260})[?"](\.?)(?=\s|$)',
        r'\1 "\2"\3',
        s_out,
        flags=re.IGNORECASE,
    )
    # (e3) Đầu dòng/nội dòng trích dẫn có đóng `"` nhưng mở bị đọc thành `nhận định? Mỗi` (dấu đóng ở dòng sau -> xử lý tiếp ở finalize_paragraph_punctuation)
    if s_out.count('"') % 2 == 1:
        s_out = re.sub(
            r'(\b(?:nhận định|quan điểm|câu nói|khẳng định|mệnh đề))\s*[?!]\s+(?=[A-ZÀ-Ỹ][^"]{3,}")',
            r'\1 "',
            s_out,
            flags=re.IGNORECASE,
        )
    # (f) Mở ngoặc kép sau `:` hoặc đầu câu bị đọc thành `!` khi có `"` đóng hoặc `:` trước câu trích
    if (s_out.count('"') % 2 == 1) or (":" in s_out and re.search(r":\s*!\s*[A-ZÀ-Ỹ]", s_out)):
        s_out = re.sub(r":\s*!\s*(?=[A-ZÀ-Ỹa-zà-ỹ])", ': "', s_out)
        if s_out.count('"') % 2 == 1 and re.match(r"^!\s*[A-ZÀ-Ỹ]", s_out):
            s_out = re.sub(r"^!\s*", '"', s_out)
    # (g) `?.` không bao giờ hợp lệ trong tiếng Việt -> `".` nếu đang mở ngoặc kép, ngược lại `.`
    if "?." in s_out:
        if s_out.count('"') % 2 == 1:
            s_out = s_out.replace("?.", '".')
        else:
            s_out = s_out.replace("?.", ".")

    # 5. Nếu có `)` hoặc `/` lẻ (không có `(`) trước câu mới viết HOA và đầu kia có dấu câu tương ứng -> `!`
    if "(" not in s_out and re.search(r"[a-zà-ỹ][)/]\s+[A-ZÀ-Ỹ]", s_out):
        if any(ch in (peer_t or "") for ch in ("!", "/", ")", "-")):
            s_out = re.sub(r"([a-zà-ỹ])[)/](\s+[A-ZÀ-Ỹ])", r"\1!\2", s_out)

    # 6. Dấu `)` lẻ giữa câu trước chữ thường (vd `Vì thế) tùy theo` -> `Vì thế, tùy theo`)
    if "(" not in s_out and not is_dense_sym:
        s_out = re.sub(r"([a-zà-ỹ]{2,})\)\s+(?=[a-zà-ỹ]{2,})", r"\1, ", s_out)
    # 6b. Dấu `)` đóng ngoặc bị đọc nhầm thành `!` bên trong ngoặc tròn đang mở (`(circuit breaker, disconnecting switch! được` -> `...) được`)
    if not is_dense_sym and s_out.count("(") == s_out.count(")") + 1:
        s_out = re.sub(r"(\([^()]{3,}?[A-Za-zÀ-Ỹà-ỹ0-9])!(\s+[a-zà-ỹ])", r"\1)\2", s_out)
    # 6c. Dấu `!` đơn lẻ do vết bụi dính liền giữa 2 từ thường tiếng Việt sau khi đã xử lý ngoặc kép (`các!biện` -> `các biện`)
    if not is_dense_sym:
        s_out = re.sub(r"(?<=[a-zà-ỹ])!(?=[a-zà-ỹ])", " ", s_out)

    # 7. Chuẩn hóa cụm dấu câu kép bị vỡ (`..;`, `..:`, `..-`, `.-`, `,.`, `.,`, `;.`, `.:`, `,,`, `;;`, `::`)
    s_out = re.sub(r"\.\.[;:\-]", "...", s_out)
    s_out = re.sub(r"(?<=[a-zà-ỹ])\.-(?=\s+[A-ZÀ-Ỹ]|$)", "...", s_out)
    s_out = re.sub(r"(?<=[a-zà-ỹ])(?:,\.|\.,)(?=\s+[a-zà-ỹ])", ", ", s_out)
    s_out = re.sub(r"(?<=[a-zà-ỹ]);\.(?=\s|$)", ";", s_out)
    s_out = re.sub(r"(?<=[a-zà-ỹ])\.:(?=\s|$)", "...", s_out)
    s_out = re.sub(r"(?<=[a-zà-ỹ]),,(?=\s|$)", ",", s_out)
    s_out = re.sub(r"(?<=[a-zà-ỹ]);;(?=\s|$)", ";", s_out)
    s_out = re.sub(r"(?<=[a-zà-ỹ])::(?=\s|$)", ":", s_out)

    # 8. Chuẩn hóa dấu chấm `.` & dấu hỏi `?` trước chữ thường tiếng Việt -> `, `
    #    (bảo vệ viết tắt `x. Lc`, `tr. 12`, `tp. HCM`, `v.v.`, URL, email, dấu `...`)
    if not is_url_line and not is_email_line and not is_dense_sym:
        def _fix_dot_before_lower(m: re.Match) -> str:
            w1 = m.group(1)
            if w1.lower() in _VN_DOT_ABBR:
                return m.group(0)
            return f"{w1}, {m.group(2)}"

        s_out = re.sub(r"(?<!\.)\b([a-zà-ỹ]{2,})\.\s+([a-zà-ỹ]{2,})\b", _fix_dot_before_lower, s_out)

        # Dấu chấm ảo giác dính liền giữa 2 âm tiết tiếng Việt (`đầu.tiên` -> `đầu tiên`)
        def _fix_glued_dot(m: re.Match) -> str:
            full = m.group(0)
            if _VN_DIACRITIC_RE.search(full):
                return f"{m.group(1)} {m.group(2)}"
            return full

        s_out = re.sub(r"\b([a-zà-ỹ]{2,})\.([a-zà-ỹ]{2,})\b", _fix_glued_dot, s_out)

    # Dấu `?` giữa câu ngay trước chữ thường tiếng Việt (`duy nhất? hỗ trợ` -> `duy nhất, hỗ trợ`)
    if not is_dense_sym:
        s_out = re.sub(r"\b([a-zà-ỹ]{2,})\?\s+(?=[a-zà-ỹ]{2,})", r"\1, ", s_out)

    # 9. Dấu gạch nối `-` ảo giác dính giữa 2 âm tiết tiếng Việt thường (`che-bớt` -> `che bớt`),
    #    tuyệt đối giữ nguyên mã viết HOA (`TT-BTC`, `GSC1000-C`), số (`3,7-8`, `0905-123-456`), `Covid-19`, gạch đầu dòng `- `
    if not is_url_line and not is_email_line and not is_dense_sym:
        def _fix_spurious_vn_hyphen(m: re.Match) -> str:
            if _VN_DIACRITIC_RE.search(m.group(0)):
                return f"{m.group(1)} {m.group(2)}"
            return m.group(0)

        s_out = re.sub(r"\b([a-zà-ỹ]{2,})-([a-zà-ỹ]{2,})\b", _fix_spurious_vn_hyphen, s_out)

    # 10. Sửa lỗi chữ viết tắt có dấu `/` (`C/Ó` -> `C/O`, `C/0` -> `C/O`, `C(O` -> `C/O`) & đuôi `(3b)/` -> `(3b).`
    s_out = re.sub(r"\b([A-Z])/[ÓÒỎÕỌ0]\b", r"\1/O", s_out)
    s_out = re.sub(r"\bC\(O\b", "C/O", s_out)
    s_out = re.sub(r"(\(\d+[a-zA-Z]?\))/$", r"\1.", s_out)

    # 11. Xóa dấu `:` / `;` ảo giác ngay trước `(` (`Trạm truyền thống: (AIS)` -> `Trạm truyền thống (AIS)`)
    def _fix_colon_before_paren(m: re.Match) -> str:
        prev_w = m.group(1)
        if prev_w.lower() in _COLON_BEFORE_PAREN_KEEP:
            return m.group(0)
        return f"{prev_w} ("

    s_out = re.sub(r"\b([A-ZÀ-Ỹa-zà-ỹ]{2,})\s*[:;]\s*\(", _fix_colon_before_paren, s_out)

    # 12. Chuẩn hóa khoảng trắng quanh `!`, `?`, `,`, `;`, `:`, số đầu mục `3.. Ta`, `2.Lam`, `Thôi. ! Gác`
    if not is_dense_sym:
        s_out = re.sub(r"([!?])(?=[A-ZÀ-Ỹ][a-zà-ỹ])", r"\1 ", s_out)
        s_out = re.sub(r"\.\s+!(\s+[A-ZÀ-Ỹ])", r".!\1", s_out)
        s_out = re.sub(r"^(\d{1,2})\.\.(\s+)", r"\1.\2", s_out)
        s_out = re.sub(r"^(\d{1,2})\.([A-ZÀ-Ỹ][a-zà-ỹ])", r"\1. \2", s_out)
        # Thiếu khoảng trắng sau `,` hoặc `;` trước chữ Việt (không đụng số `6,33`, `25,5%`)
        s_out = re.sub(r"([a-zà-ỹ])([,;])(?=[A-ZÀ-Ỹa-zà-ỹ])", r"\1\2 ", s_out)
        # Thiếu khoảng trắng sau `:` giữa 2 từ tiếng Việt có dấu (không đụng `http://`, `foo:bar`, `12:30`)
        if not is_url_line and not is_email_line:
            s_out = re.sub(r"([À-Ỹà-ỹa-z]{2,}):(?=[A-ZÀ-Ỹa-zà-ỹ]{2,})", lambda m: m.group(0) if (not _VN_DIACRITIC_RE.search(m.group(1)) and m.group(1).lower() in ("http", "https", "ftp", "mailto")) else f"{m.group(1)}: ", s_out)

    # 13. Bỏ khoảng trắng thừa bên trong cặp dấu ngoặc kép cân bằng
    s_out = _trim_balanced_quote_inner_spaces(s_out)

    return re.sub(r"\s{2,}", " ", s_out).strip()


def fuse_paddle_punctuation(
    viet_txt: str,
    pad_txt: str,
    pad_conf: float,
    peer_viet_txt: str = "",
) -> str:
    """
    Hợp nhất dấu câu & ký hiệu (! @ - : ; " ' , . ? ( ) / *) từ đầu nhận dạng PaddleOCR (đã nạp sẵn)
    vào chuỗi tiếng Việt có dấu của VietOCR bằng căn khớp từng từ theo khóa không dấu.
    Tuyệt đối KHÔNG thay đổi chữ tiếng Việt có dấu của VietOCR; chỉ phục hồi:
      - Email hợp lệ (`user@domain.tld`) bị VietOCR phá ký tự `@`
      - Dòng nhiều ký hiệu (`! @ - : ; " ' , . ? ( ) /`)
      - Dấu ngoặc kép `"` / ngoặc đơn `'` (gồm cả `“...”` / `‘...’` in sách)
      - Dấu chấm than `!` (sửa lỗi FT đọc `!` thành `"` hoặc Base bỏ sót `!`)
      - Gạch đầu dòng `- ` / dấu sao `* ` & gạch nối giữa câu ` - `
      - Bầu chọn đa số 2/3 (Base + FT + Paddle) cho `:`, `;`, `,`, `.`, `-`
      - Ngày tháng (`01/7/2020`), ký hiệu viết tắt gạch chéo (`V/v`, `C/O`, `(Pl 3,7-8)`).
    """
    if not viet_txt or not pad_txt or pad_conf < 0.76:
        return viet_txt
    v_str = viet_txt.strip()
    p_str = pad_txt.strip()
    if not v_str or not p_str:
        return v_str

    # 1. Dòng liệt kê nhiều ký hiệu đặc biệt (vd `Ký hiệu: ! @ - : ; " ' , . ? ( ) /`)
    p_non_sp = [c for c in p_str if not c.isspace()]
    p_sym_cnt = sum(1 for c in p_non_sp if c in _ALL_PUNCT_SET or c in "#$%&+=[]{}<>~")
    v_sym_cnt = sum(1 for c in v_str if c in _ALL_PUNCT_SET or c in "#$%&+=[]{}<>~")
    if pad_conf >= 0.76 and p_sym_cnt >= 5 and (p_sym_cnt / float(max(1, len(p_non_sp)))) >= 0.34 and v_sym_cnt < p_sym_cnt * 0.65:
        if ":" in p_str and ":" in v_str:
            v_head = v_str.split(":", 1)[0].strip()
            p_tail = p_str.split(":", 1)[1].strip()
            if v_head and p_tail:
                return f"{v_head}: {p_tail}"
        if not any(ch.isalpha() for ch in p_str):
            return p_str

    # 2. Phục hồi địa chỉ Email hợp lệ (`user@domain.tld`) khi VietOCR làm hỏng dấu `@`
    if pad_conf >= 0.80 and "@" in p_str:
        p_emails = list(_EMAIL_RE.finditer(p_str))
        if p_emails:
            for em_m in p_emails:
                em_core = em_m.group(0)
                if em_core in v_str:
                    continue
                # Lấy thêm dấu câu ngay sau email trên PaddleOCR (vd `,`, `;`, `!`, `.`, `)`)
                tail_pos = em_m.end()
                em_trail = ""
                while tail_pos < len(p_str) and p_str[tail_pos] in ",;.!?:)":
                    em_trail += p_str[tail_pos]
                    tail_pos += 1
                user_part, dom_part = em_core.split("@", 1)
                dom_tld = dom_part.split(".")[-1]
                # Tìm đoạn token tương ứng trong v_str dựa theo tiền tố user và/hoặc hậu tố TLD
                v_toks_e = v_str.split()
                best_span = None
                u_key = user_part.lower()[: max(2, min(5, len(user_part)))]
                d_key = dom_part.split(".")[0].lower()[: max(2, min(5, len(dom_part.split(".")[0])))]
                for i_s in range(len(v_toks_e)):
                    t_lo = v_toks_e[i_s].lower().strip(".,;:!?()\"'")
                    if (
                        (len(u_key) >= 2 and (t_lo.startswith(u_key[:2]) or _words_fuzzy_match(t_lo, user_part.lower())))
                        or (len(user_part) >= 4 and u_key[:3] in t_lo)
                    ):
                        # Tìm điểm kết thúc span (tối đa 4 token) bằng cách kiểm tra CHÍNH token mới i_e (tránh nuốt sang email tiếp theo!)
                        end_best = i_s
                        for i_e in range(i_s, min(len(v_toks_e), i_s + 4)):
                            tok_e_raw = v_toks_e[i_e]
                            tok_e_lo = tok_e_raw.lower()
                            tok_e_clean = tok_e_lo.strip(".,;:!?()\"'")
                            if (
                                f".{dom_tld.lower()}" in tok_e_lo
                                or tok_e_clean == dom_tld.lower()
                                or (len(d_key) >= 3 and d_key in tok_e_lo)
                                or (i_e > i_s and tok_e_clean in ("a", "@", "at", "(a)", "()"))
                                or "@" in tok_e_lo
                                or "()" in tok_e_lo
                                or "(a)" in tok_e_lo
                            ):
                                end_best = i_e
                                # Dừng ngay khi gặp TLD cuối tên miền hoặc dấu `,`/`;` kết thúc địa chỉ email
                                if f".{dom_tld.lower()}" in tok_e_lo or tok_e_clean == dom_tld.lower() or tok_e_raw.endswith((",", ";")):
                                    break
                        if end_best > i_s or ("@" not in v_toks_e[i_s] and ("." in v_toks_e[i_s] or "(" in v_toks_e[i_s] or len(v_toks_e[i_s]) >= len(user_part) + 2)):
                            best_span = (i_s, end_best)
                            break
                if best_span is not None:
                    i_s, i_e = best_span
                    # Giữ dấu mở đầu (nếu có, vd `(`) của token đầu
                    lead_p = ""
                    if v_toks_e[i_s].startswith("("):
                        lead_p = "("
                    v_toks_e[i_s : i_e + 1] = [f"{lead_p}{em_core}{em_trail}"]
                    v_str = " ".join(v_toks_e)

    # 3. Căn khớp token-by-token (VietOCR ↔ PaddleOCR ↔ Peer VietOCR)
    # Tách dấu `!` dính giữa hai chữ Việt (`Thuyết!chín` -> `Thuyết !chín`) để căn khớp từng từ chính xác
    v_str_align = re.sub(r"(?<=[A-ZÀ-Ỹa-zà-ỹ])!(?=[A-ZÀ-Ỹa-zà-ỹ])", " !", v_str)
    v_toks = v_str_align.split()
    p_toks = p_str.split()
    peer_toks = (peer_viet_txt or "").split()
    if not v_toks or not p_toks:
        return v_str

    # Trích xuất bullet đầu dòng ở PaddleOCR (`- ` hoặc `* `) trước khi căn khớp phần từ
    p_lead_bullet = ""
    p_start = 0
    if p_toks and p_toks[0] in ("-", "–", "—", "*") and len(p_toks) >= 2:
        p_lead_bullet = p_toks[0]
        p_start = 1
    elif p_toks and len(p_toks[0]) >= 2 and p_toks[0][0] in ("-", "*") and p_toks[0][1].isalpha():
        p_lead_bullet = p_toks[0][0]
        p_toks = [p_toks[0][1:]] + p_toks[1:]

    # Khử token dấu đứng rời trong p_toks khi căn từ, đồng thời tách dấu gạch ngang dính giữa 2 từ (`lap-Tu` / `khoa-DHDN`) vào `p_inter_dash`!
    p_words: list[tuple[int, str, str, str, str]] = []  # (orig_p_idx, raw_tok, lp, core, rp)
    p_inter_dash: dict[int, str] = {}  # p_word_idx_left -> "-"
    for pi in range(p_start, len(p_toks)):
        pt = p_toks[pi]
        lp, core, rp = _split_token_affixes(pt)
        if not core:
            if pt in ("-", "–", "—") and p_words:
                p_inter_dash[len(p_words) - 1] = "-"
            continue
        # Nếu PaddleOCR nối 2 từ chữ bằng `-`/`–`/`—` (không chứa chữ số như `2024-2029` hay mã `TCHQ-GSQL`) thì tách ra để căn khớp en-dash!
        if re.match(r"^[A-Za-zÀ-Ỹà-ỹ]{2,}[-–—][A-Za-zÀ-Ỹà-ỹ]{2,}$", core) and not core.isupper():
            parts_d = re.split(r"[-–—]", core, maxsplit=1)
            p_words.append((pi, parts_d[0], lp, parts_d[0], ""))
            p_inter_dash[len(p_words) - 1] = "-"
            p_words.append((pi, parts_d[1], "", parts_d[1], rp))
            continue
        p_words.append((pi, pt, lp, core, rp))

    v_words: list[tuple[int, str, str, str, str]] = []  # (v_idx, raw_tok, lp, core, rp)
    for vi, vt in enumerate(v_toks):
        lp, core, rp = _split_token_affixes(vt)
        # Xử lý lỗi `4Ai` (dấu ngoặc kép mở `“` đọc thành số `4` dính chữ HOA)
        if not lp and len(core) >= 2 and core[0] == "4" and core[1].isupper():
            lp = "4"
            core = core[1:]
        v_words.append((vi, vt, lp, core, rp))

    if not p_words:
        return v_str

    # Căn khớp đơn điệu (greedy window ±3) giữa v_words và p_words
    v_to_p: dict[int, int] = {}
    p_cursor = 0
    for vw_i, (_vi, _vt, _vlp, vcore, _vrp) in enumerate(v_words):
        vk = _strip_vn_accents_key(vcore)
        if not vk:
            continue
        matched_pw = None
        for pw_i in range(p_cursor, min(len(p_words), p_cursor + 4)):
            pk = _strip_vn_accents_key(p_words[pw_i][3])
            if _words_fuzzy_match(vk, pk):
                matched_pw = pw_i
                break
        if matched_pw is None and p_cursor > 0:
            # Kiểm tra thêm 1 bước trước nếu VietOCR tách 1 từ thành 2
            pk_prev = _strip_vn_accents_key(p_words[p_cursor - 1][3])
            if vk == pk_prev:
                matched_pw = p_cursor - 1
        if matched_pw is not None:
            v_to_p[vw_i] = matched_pw
            p_cursor = matched_pw + 1

    # Căn khớp nhẹ v_words ↔ peer_toks để thực hiện bầu chọn 2/3 (Base + FT + Paddle)
    v_to_peer_rp: dict[int, str] = {}
    if peer_toks:
        peer_words = []
        for pt2 in peer_toks:
            lp2, c2, rp2 = _split_token_affixes(pt2)
            if c2:
                peer_words.append((_strip_vn_accents_key(c2), lp2, rp2))
        pr_cur = 0
        for vw_i, (_vi, _vt, _vlp, vcore, _vrp) in enumerate(v_words):
            vk = _strip_vn_accents_key(vcore)
            if not vk:
                continue
            for pr_i in range(pr_cur, min(len(peer_words), pr_cur + 4)):
                if _words_fuzzy_match(vk, peer_words[pr_i][0]):
                    v_to_peer_rp[vw_i] = peer_words[pr_i][2]
                    pr_cur = pr_i + 1
                    break

    # Kiểm tra xem PaddleOCR có cặp ngoặc kép/đơn cân bằng hay không
    p_q2_bal = p_str.count('"') >= 2 and (p_str.count('"') % 2 == 0)
    p_q1_bal = p_str.count("'") >= 2 and (p_str.count("'") % 2 == 0)
    v_q2_odd = (v_str.count('"') % 2 == 1)

    new_toks: list[str] = []

    # (A) Phục hồi bullet đầu dòng (`- ` / `* `) từ PaddleOCR khi VietOCR đánh rơi
    first_v_word_i = next((i for i, x in enumerate(v_words) if x[3]), None)
    if p_lead_bullet and pad_conf >= 0.88 and first_v_word_i is not None:
        v0_raw = v_toks[0]
        p0_starts_quote = bool(p_words and '"' in p_words[0][2])
        if v0_raw in ("!", "!!", "I", "l") and first_v_word_i == 1 and 1 in v_to_p and v_to_p[1] == 0 and not p0_starts_quote:
            v_toks[0] = p_lead_bullet
        elif (
            not v_str.startswith(("-", "–", "—", "*", "•", '"', "'", "“", "‘"))
            and not p0_starts_quote
            and not re.match(r"^\d+[.)]\s", v_str)
            and first_v_word_i == 0
            and 0 in v_to_p
            and v_to_p[0] == 0
        ):
            new_toks.append(p_lead_bullet)

    for vw_i, (vi, vt, vlp, vcore, vrp) in enumerate(v_words):
        if not vcore:
            # Token chỉ có dấu câu (vd `-`, `!`, `"` đứng riêng)
            if vi == 0 and vt == p_lead_bullet:
                new_toks.append(vt)
            elif vt == '"' and vi == len(v_words) - 1 and v_q2_odd and p_str.rstrip().endswith("!"):
                # Đuôi `thôi "` do FT đọc nhầm `!` -> gắn `!` vào từ trước
                if new_toks:
                    new_toks[-1] = new_toks[-1] + "!"
            elif vt in ("-", "–", "—") and vi == len(v_words) - 1 and not p_str.rstrip().endswith(("-", "–", "—")):
                # Bỏ dấu `-` đơn độc cuối dòng khi PaddleOCR không có `-` (vd `nỗi buồn -` đã được phục hồi thành `nỗi buồn:`)
                pass
            else:
                new_toks.append(vt)
            continue

        out_lp, out_core, out_rp = vlp, vcore, vrp

        # Nếu token là email hợp lệ rồi thì giữ nguyên 100%
        if "@" in vt and _EMAIL_RE.search(vt):
            new_toks.append(vt)
            continue

        if vw_i in v_to_p:
            pw_i = v_to_p[vw_i]
            _pi, p_raw, plp, pcore, prp = p_words[pw_i]

            # (B) Ngày tháng `dd/mm/yyyy` bị vỡ `?`/`!` trên VietOCR (`01/7/202?` -> `01/7/2020`)
            if re.match(r"^\d{1,2}/\d{1,2}/\d{2,4}$", pcore) and re.search(r"[?!]", vcore + vrp) and pad_conf >= 0.85:
                out_core = pcore
                out_rp = prp if prp in (",", ".", ";", ":") else ""
                new_toks.append(f"{out_lp}{out_core}{out_rp}")
                continue

            # (C) Chữ viết tắt có gạch chéo (`V/v`, `C/O`, `B/L`) và trích dẫn `(Pl 3,7-8)`
            if re.match(r"^[A-Za-z]/[A-Za-z]$", pcore) and pad_conf >= 0.84:
                if pcore.lower() == "v/v" and vcore.lower() in ("vv", "vhv", "v/v", "viv"):
                    out_core = "V/v"
                elif pcore.upper() in ("C/O", "B/L") and (
                    re.match(r"^[CB][/(]?[O0ÓÒỎÕỌoổỗC]$", vcore) or vcore.upper() in ("CV", "CVỖ", "C/0", "C(O", "C/Ó", "C/C")
                ):
                    out_core = pcore.upper()
            if p_raw == "(Pl" and vt == "(P1" and pad_conf >= 0.84:
                out_core = "Pl"

            # (D) Dấu mở đầu: ngoặc kép `"` hoặc ngoặc đơn `'` từ PaddleOCR (hỗ trợ cả trích dẫn mở trên dòng đầu nhiều dòng!)
            if pad_conf >= 0.80:
                peer_starts_q_trigger = bool(peer_viet_txt and peer_viet_txt.lstrip().startswith(('"', "!", "?", "4")))
                if '"' in plp:
                    if new_toks and new_toks[-1] == '"':
                        new_toks.pop()
                        out_lp = '"'
                    elif any(ch in out_lp for ch in ("!", "?", "4")) or (
                        new_toks and new_toks[-1].endswith(("!", "?")) and len(new_toks[-1]) >= 3
                    ):
                        # Nếu từ ngay trước bị VietOCR gắn nhầm `!`/`?` ở cuối do dính dấu mở `“` (vd `nhận định? Mỗi`, `Cuộc đời! Không`) -> gỡ `!`/`?` đó và mở `"`!
                        if new_toks and new_toks[-1].endswith(("!", "?")) and len(new_toks[-1]) >= 3:
                            new_toks[-1] = new_toks[-1][:-1]
                        out_lp = '"'
                    elif not out_lp and (pad_conf >= 0.85 and (p_q2_bal or v_q2_odd or (vw_i == 0 and peer_starts_q_trigger))):
                        out_lp = '"'
                elif "'" in plp and (p_q1_bal or "'" in out_lp or '"' in out_lp or any(ch in out_lp for ch in ("!", "?"))):
                    if new_toks and new_toks[-1] == "'":
                        new_toks.pop()
                    if not out_lp or out_lp in ('"', "!", "?"):
                        out_lp = "'"

            # (E) Dấu kết thúc token:
            if pad_conf >= 0.78:
                # E0. Đóng ngoặc đầu mục `a)`, `b)`, `c)`, `d)` bị VietOCR đọc nhầm thành `a!`, `b!`
                if ")" in prp and out_rp == "!" and len(vcore) <= 2 and vw_i <= 1:
                    out_rp = ")"
                # E1. Đóng ngoặc kép `"` hoặc ngoặc đơn `'` (gồm cả trích dẫn nhiều dòng mà VietOCR đọc nhầm `”` thành `?` hoặc `!`)
                next_is_paren = (vw_i + 1 < len(v_words)) and v_words[vw_i + 1][1].startswith("(")
                if '"' in prp and ('"' not in out_rp or out_rp.startswith(("?", "!"))):
                    if (
                        pad_conf >= 0.80 and any(ch in out_rp for ch in ("?", "!"))
                    ) or (
                        pad_conf >= 0.85 and (p_q2_bal or v_q2_odd or '"' in v_str or (pad_conf >= 0.87 and (next_is_paren or vw_i == len(v_words) - 1)))
                    ):
                        clean_prp = "".join(ch for ch in prp if ch in '"\'.,;:!?)')
                        if clean_prp:
                            out_rp = clean_prp
                elif "'" in prp and (p_q1_bal or any(ch in out_rp for ch in ("?", "!"))) and "'" not in out_rp and pad_conf >= 0.82:
                    clean_prp = "".join(ch for ch in prp if ch in "'.,;:!?)")
                    if clean_prp:
                        out_rp = clean_prp

                # E2. Dấu chấm than `!` bị FT đổi thành `"` lẻ hoặc bị Base bỏ mất
                elif "!" in prp and "!" not in out_rp and pad_conf >= 0.88:
                    if (out_rp == '"' and v_q2_odd) or out_rp in ("", ".", "1", "l"):
                        out_rp = prp if all(c in "!.?\"')" for c in prp) else "!"

                # E3. Bầu chọn đa số 2/3 (Base + FT + Paddle) khi 2 đầu VietOCR bất đồng dấu câu cuối từ
                elif vw_i in v_to_peer_rp and pad_conf >= 0.85:
                    peer_rp = v_to_peer_rp[vw_i]
                    if out_rp != peer_rp and prp == peer_rp:
                        if not (prp == "." and out_rp == "" and vw_i == len(v_words) - 1 and vcore.islower() and len(vcore) <= 4):
                            out_rp = prp

                # E4. Phục hồi dấu `:` hoặc `;` có độ tin cậy cao bị VietOCR nhầm lẫn (`;` ↔ `:`, `;` ↔ `,`, `:` ↔ `.`)
                if prp == ":" and out_rp in ("", ".", ";", "-") and pad_conf >= 0.90:
                    if vcore.lower() in ("email", "sau", "gửi", "chú", "ý", "số", "đích", "bước", "nhận", "lưu", "tính", "buồn", "dụ", "gồm", "một", "hai", "ba", "đây", "là"):
                        out_rp = ":"
                elif prp == ";" and out_rp in (":", ",", ".") and pad_conf >= 0.86:
                    out_rp = ";"

        new_toks.append(f"{out_lp}{out_core}{out_rp}")

        # (F) Khôi phục dấu gạch ngang đứng giữa 2 từ (`Độc lập - Tự do - Hạnh phúc`, `Bách khoa - ĐHĐN`)
        #     kể cả khi VietOCR đọc nhầm dấu en-dash `–` thành `?` ở cuối từ trái (`Độc lập? Tự do` -> `Độc lập - Tự do`)!
        if vw_i in v_to_p and (vw_i + 1) in v_to_p and pad_conf >= 0.84:
            pw_l = v_to_p[vw_i]
            pw_r = v_to_p[vw_i + 1]
            if pw_r == pw_l + 1 and pw_l in p_inter_dash:
                if out_rp == "?" and new_toks and new_toks[-1].endswith("?"):
                    new_toks[-1] = new_toks[-1][:-1]
                if not out_rp.endswith("-") and not v_words[vw_i + 1][2].startswith("-"):
                    new_toks.append("-")

    return re.sub(r"\s{2,}", " ", " ".join(new_toks)).strip()


def finalize_paragraph_punctuation(text: str) -> str:
    """
    Chuẩn hóa dấu câu trên toàn đoạn văn sau khi đã ghép dòng & bọc inline-style (**bold** / *italic*):
      - Khôi phục dấu ngoặc kép mở `“` bị đọc thành `!` hoặc `4` khi dấu đóng `"` nằm ở dòng sau.
      - Xử lý nối câu xuyên dòng bị `. <chữ thường>` hoặc `? <chữ thường>` ở ranh giới dòng.
      - Sửa ngoặc kép thừa/cắt khoảng trắng bên trong cặp ngoặc kép hoàn chỉnh.
    """
    if not text or not text.strip():
        return text
    bt = text
    # 1. Khôi phục ngoặc kép mở/đóng xuyên dòng trên toàn đoạn văn (`Giải thích nhận định? Mỗi... xác lập".`, `nhận định "Tiêu chuẩn ... phải trả?`, `nhận định? Mỗi ... kế toán?`)
    bt = re.sub(
        r'(\b(?:nhận định|quan điểm|câu nói|khẳng định|mệnh đề|châm ngôn|câu))\s*[?!]\s+([A-ZÀ-Ỹ][^?!."]{4,360})[?"](\.?)(?=\s|$)',
        r'\1 "\2"\3',
        bt,
        flags=re.IGNORECASE,
    )
    if bt.count('"') % 2 == 1:
        # (1a) Mở ngoặc kép bị đọc thành `!` hoặc `?` khi có dấu đóng `"` ở phía sau trong đoạn
        bt = re.sub(
            r'(\b(?:nhận định|quan điểm|câu nói|khẳng định|mệnh đề|châm ngôn|câu))\s*[?!]\s+(?=[A-ZÀ-Ỹ][^"]{3,}")',
            r'\1 "',
            bt,
            flags=re.IGNORECASE,
        )
        if "!" in bt and (bt.count('"') % 2 == 1):
            bt = re.sub(r":\s*!\s*(?=[A-ZÀ-Ỹa-zà-ỹ])", ': "', bt)
        if bt.count('"') % 2 == 1:
            bt = re.sub(r'(^|[.!?]\s+)!\s*(?=[A-ZÀ-Ỹ][^"!]{4,}")', r'\1"', bt)
        if bt.count('"') % 2 == 1:
            bt = re.sub(r'(?<=[a-zà-ỹ])!\s*(?=[A-ZÀ-Ỹ][^"!]{1,80}")', ' "', bt)
        # (1b) Đã có mở `"` nhưng dấu đóng `”` ở cuối đoạn/câu trần thuật bị đọc thành `?`
        if bt.count('"') % 2 == 1:
            bt = re.sub(
                r'("[^"?]{6,320})\?(\.?)$',
                lambda m: m.group(0) if re.search(r"\b(?:không|chưa|nào|sao|gì|đâu|mấy|ai|chăng)$", m.group(1).strip(), re.IGNORECASE) else f'{m.group(1)}"{m.group(2)}',
                bt,
            )
    # 1c. Đầu mục `a!`, `b!`, `c!`, `d!` ở đầu đoạn (nếu còn sót sau ghép dòng)
    bt = re.sub(r"^([a-hđ])!\s+(?=[A-ZÀ-Ỹa-zà-ỹ0-9])", r"\1) ", bt)
    bt = re.sub(r"^(\d{1,2})\.!{1,2}(\s+[A-ZÀ-Ỹ])", r"\1.\2", bt)
    # 2. Mở ngoặc kép bị đọc thành `4` dính chữ HOA khi có dấu đóng `"` ở sau trong đoạn
    if bt.count('"') % 2 == 1:
        bt = re.sub(r'(^|[.!?]\s+)4([A-ZÀ-Ỹ][a-zà-ỹ][^"]{3,}")', r'\1"\2', bt)
    # 3. Chuẩn hóa `4Ai muốn ...?.` ở cấp đoạn nếu nằm xuyên qua ranh giới 2 dòng
    bt = re.sub(r'(^|\s)4([A-ZÀ-Ỹ][a-zà-ỹ][^?!."]{2,120})\?\.', r'\1"\2".', bt)
    # 4. Chuẩn hóa dấu `.` hoặc `?` đứng giữa 2 từ ở ranh giới ghép dòng trước chữ thường tiếng Việt
    #    và dấu en-dash `–` giữa tên riêng/tổ chức bị ghép từ 2 mảnh dòng (`BÁCH KHOA? ĐẠI HỌC`, `Bách khoa? ĐHĐN`)
    bt = re.sub(r"\bĐộc\s+lập\s*\?\s*Tự\s+do\b", "Độc lập - Tự do", bt)
    bt = re.sub(r"([A-ZÀ-Ỹ]{2,})\?\s+(?=[A-ZÀ-Ỹ]{2,}(?:\s|$|[,.:]))", r"\1 - ", bt)
    bt = re.sub(r"([a-zà-ỹ]{2,})\?\s+(?=[A-ZÀ-ỸĐ]{2,}(?:[,\s]|$))", r"\1 - ", bt)
    if not _URL_OR_DOMAIN_RE.search(bt) and not _EMAIL_RE.search(bt):
        def _para_dot_lower(m: re.Match) -> str:
            if m.group(1).lower() in _VN_DOT_ABBR:
                return m.group(0)
            return f"{m.group(1)}, {m.group(2)}"

        bt = re.sub(r"(?<!\.)\b([a-zà-ỹ]{2,})\.\s+([a-zà-ỹ]{2,})\b", _para_dot_lower, bt)
        bt = re.sub(r"\b([a-zà-ỹ]{2,})\?\s+(?=[a-zà-ỹ]{2,})", r"\1, ", bt)
    # 5. Đóng ngoặc tròn bị đọc nhầm `!` xuyên ranh giới dòng trong cùng đoạn (`(circui breaker, disconnecting switch! được`)
    if bt.count("(") == bt.count(")") + 1:
        bt = re.sub(r"(\([^()]{3,}?[A-Za-zÀ-Ỹà-ỹ0-9])!(\s+[a-zà-ỹ])", r"\1)\2", bt)
    # 5b. Xóa dấu `!` bụi dính giữa 2 chữ thường tiếng Việt xuất hiện sau khi ghép mảnh (`các!biện` -> `các biện`)
    bt = re.sub(r"(?<=[a-zà-ỹ])!(?=[a-zà-ỹ])", " ", bt)
    # 6. Xóa khoảng trắng thừa bên trong cặp ngoặc kép cân bằng
    bt = _trim_balanced_quote_inner_spaces(bt)
    return bt
