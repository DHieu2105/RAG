"""Generic Vietnamese query understanding for retrieval and generation."""

from dataclasses import dataclass
from enum import Enum
import re
import unicodedata


class QueryIntent(str, Enum):
    """Question shapes that affect retrieval and answer construction."""

    FACTUAL_LOOKUP = "factual_lookup"
    ENUMERATION = "enumeration"
    CONDITIONS = "conditions"
    COMPARISON = "comparison"
    PROCEDURE = "procedure"
    NUMERIC_THRESHOLD = "numeric_threshold"
    SCENARIO_ELIGIBILITY = "scenario_eligibility"


@dataclass(frozen=True)
class QueryAnalysis:
    """A topic-independent description of a user question."""

    normalized_question: str
    intents: tuple[QueryIntent, ...]
    focus_terms: tuple[str, ...]
    requires_complete_coverage: bool

    def has_intent(self, intent: QueryIntent) -> bool:
        return intent in self.intents


_INTENT_MARKERS = {
    QueryIntent.ENUMERATION: (
        "liệt kê", "đầy đủ", "tất cả", "toàn bộ", "đối tượng nào",
        "những đối tượng", "các đối tượng", "trường hợp nào",
        "những trường hợp", "các trường hợp", "ai được", "ai sẽ được",
        "những ai", "gồm những ai", "bao gồm những ai", "những nhóm nào",
        "có những gì",
    ),
    QueryIntent.CONDITIONS: (
        "điều kiện", "khi nào", "trường hợp nào", "có được", "có bị",
        "đủ điều kiện", "cần đáp ứng", "cần những gì",
    ),
    QueryIntent.COMPARISON: (
        "so sánh", "khác nhau", "phân biệt", "khác gì", "hay là",
        " so với ", " vs ",
    ),
    QueryIntent.PROCEDURE: (
        "quy trình", "thủ tục", "các bước", "làm thế nào", "như thế nào",
        "cách thực hiện", "hướng dẫn",
    ),
    QueryIntent.NUMERIC_THRESHOLD: (
        "bao nhiêu", "mấy ", "tối thiểu", "tối đa", "ngưỡng", "mức ",
        "dưới ", "trên ", "ít nhất", "nhiều nhất", "%",
    ),
}
_SCENARIO_PRONOUNS = ("em ", "tôi ", "mình ", "trường hợp của em")
_SCENARIO_DECISIONS = (
    "có được", "được không", "có bị", "có phải", "đủ điều kiện",
    "thuộc diện",
)
_FOCUS_STOP_WORDS = {
    "à", "ạ", "ad", "ai", "anh", "ấy", "bạn", "bao", "bảo", "bị", "biết", "bn", "bước",
    "các", "cách", "cần", "càng", "cậu", "chắc", "chỉ", "chị", "chính", "cho", "chưa",
    "chứ", "có", "còn", "cỡ", "của", "cũng", "cuốn", "cứu", "cx", "dẫn", "dc", "dụ",
    "đa", "đag", "đang", "đầu", "đâu", "đây", "đấy", "đc", "để", "đi", "điều", "định",
    "đk", "đó", "được", "e", "em", "gì", "giùm", "giúp", "hả", "hay", "hen", "hết",
    "hiện", "hình", "hộ", "hỏi", "học", "hướng", "ít", "j", "k", "kéo", "kh", "khg",
    "khi", "khoảng", "không", "kia", "kiểu", "ko", "kỳ", "là", "làm", "lâu", "lên",
    "liệu", "lòng", "luôn", "mà", "mắc", "mày", "mấy", "mình", "mọi", "mỗi", "mới",
    "muốn", "nao", "nào", "này", "nghen", "nghĩa", "người", "nha", "nhà", "nhất", "nhé",
    "nhỉ", "nhiêu", "nhở", "nhớ", "nhu", "như", "nhưng", "những", "nói", "nữa", "ơi",
    "ôm", "phải", "phẩy", "quá", "quy", "ra", "rồi", "sao", "sinh", "sổ", "tài", "tầm", "tao", "tay",
    "thắc", "the", "thế", "thêm", "thì", "thiểu", "thôi", "thử", "thủ", "thức", "thực",
    "tớ", "tôi", "tối", "tốt", "theo", "trình", "trong", "trường", "từ", "tự", "tục", "tương", "ứng",
    "v", "vậy", "về", "ví", "viên", "và", "với", "vs", "vừa", "vui", "xác", "xem",
    "xin", "xíu", "xong", "xuống", "ý", "chấm", "cơ", "liệu",
}
_GRADE_LETTER_TOKENS = {"a", "b", "c", "d", "f", "i", "x", "r"}


def normalize_query(query: str) -> str:
    normalized = unicodedata.normalize("NFC", query)
    return " ".join(normalized.split())


def has_personal_reference(question: str) -> bool:
    stripped = re.sub(
        r"^\s*(?:cho\s+(?:em|mình|tôi|e)\s+hỏi|em\s+hỏi|ad\s+cho\s+hỏi|anh\s+chị\s+ơi|xin\s+hỏi|bạn\s+ơi)\b[,:;\s-]*",
        "",
        unicodedata.normalize("NFC", question),
        flags=re.IGNORECASE,
    )
    original = stripped.casefold()
    if re.search(r"\b(tôi|mình|em|của bản thân|cá nhân)\b", original):
        return True
    folded = unicodedata.normalize("NFD", stripped.casefold().replace("đ", "d"))
    text = "".join(c for c in folded if not unicodedata.combining(c))
    return bool(re.search(
        r"\b(?:toi(?! (?:thieu|da)\b)|minh|em|ca nhan|toi da (?:dong|nop|hoc|dat|hoan))\b", text,
    ))


def calendar_record_intents(question: str) -> tuple[str, ...]:
    """Recognize event questions without treating study advice as a timetable."""
    folded = unicodedata.normalize("NFD", question.casefold().replace("đ", "d"))
    text = "".join(c for c in folded if not unicodedata.combining(c))
    result = []
    if re.search(r"lich hoc|thoi khoa bieu|phong hoc|gio hoc", text):
        result.append("schedule")
    if re.search(r"lich thi|phong thi|gio thi|ngay thi|thi mon", text):
        result.append("exams")
    temporal = bool(re.search(r"\b(?:hom|ngay|tuan|thang|mai|mot|buoi|sang|chieu)\b|\bthu\s+(?:hai|ba|tu|nam|sau|bay|[2-7])\b|chu nhat", text))
    temporal = temporal or bool(re.search(r"\btối\s+(?:nay|mai|mốt|ngày|hôm|thứ)\b", question, re.I))
    advice = bool(re.search(r"nen hoc|can hoc|de tot nghiep|ke hoach hoc|chuong trinh|dang ky hoc", text))
    if temporal and not advice:
        if re.search(r"\bhoc\s+(?:gi|(?:nhung |cac )?mon (?:gi|nao))\b|\bco\s+(?:hoc|tiet|lop)(?:\s+\w+){0,3}\s+(?:khong|nao)\b|\blen giang duong (?:luc nao|may gio)\b", text):
            result.append("schedule")
        if re.search(r"\bthi\s+(?:gi|(?:nhung |cac )?mon (?:gi|nao))\b|\bco\s+thi\s+khong\b", text):
            result.append("exams")
    return tuple(dict.fromkeys(result))


def is_personal_record_lookup(question: str) -> bool:
    """A handbook cannot establish the current contents of a student's record."""
    if not has_personal_reference(question):
        return False
    folded = unicodedata.normalize("NFD", question.casefold().replace("đ", "d"))
    text = "".join(c for c in folded if not unicodedata.combining(c))
    if re.search(
        r"quy dinh|quy che|dieu kien|cach (?:tinh|xet)|nhu the nao|nen |co (?:duoc|the)|duoc (?:khong|chua)|thuoc (?:dien|doi tuong)|"
        r"\bgpa\s*\d[.,]\d|con\s+\d+\s+tin\b|\b(?:cuu|keo|len)\s+(?:duoc\s+)?\d[.,]\d",
        text,
    ):
        return False
    if calendar_record_intents(question):
        return True
    return bool(re.search(
        r"\bgpa\b|bang diem|diem trung binh|no (?:mon|hoc phan)|lich hoc|lich thi|thoi khoa bieu|"
        r"hoc phi|cong no|diem ren luyen|ho so|ma sinh vien|mssv|ngay sinh|lop sinh (?:hoat|vien)|"
        r"email|so dien thoai|dia chi|cccd|can cuoc|tai khoan ngan hang|co van|"
        r"quyet dinh|chung chi|da (?:chon|dang ky)|nguyen vong|"
        r"(?:tung|da) (?:nhan|bi).*canh bao|(?:tung|da) nhan.*hoc bong|"
        r"diem (?:mon|hoc phan|cuoi ky|giua ky|chuyen can)", text,
    ))


def lexical_terms(text: str) -> tuple[str, ...]:
    """Return stable Unicode word tokens for scope and evidence checks."""
    return tuple(re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE))


def _contains_any(text: str, markers: tuple[str, ...]) -> bool:
    folded = f" {text.casefold()} "
    return any(marker.casefold() in folded for marker in markers)


def _focus_terms(question: str) -> tuple[str, ...]:
    cleaned_question = re.sub(r"(?<!\w)giả\s+sử(?!\w)", " ", question, flags=re.IGNORECASE)
    ordered: list[str] = []
    terms = lexical_terms(cleaned_question)
    has_grade_context = any(t in {"điểm", "diem", "chữ", "chu", "hạng", "hang", "loại", "loai", "mức", "muc"} for t in terms)
    for idx, term in enumerate(terms):
        is_grade_letter = term in _GRADE_LETTER_TOKENS and has_grade_context
        if (len(term) <= 1 and not is_grade_letter) or term in _FOCUS_STOP_WORDS or re.fullmatch(r"\d+(?:[.,]\d+)?", term):
            continue
        if term not in ordered:
            ordered.append(term)
    return tuple(ordered)


def analyze_query(question: str) -> QueryAnalysis:
    """Infer generic answer shape and evidence scope from a question."""
    normalized = normalize_query(question)
    intents: list[QueryIntent] = [QueryIntent.FACTUAL_LOOKUP]
    for intent, markers in _INTENT_MARKERS.items():
        if _contains_any(normalized, markers):
            intents.append(intent)

    folded = f" {normalized.casefold()} "
    if any(pronoun in folded for pronoun in _SCENARIO_PRONOUNS) and any(
        decision in folded for decision in _SCENARIO_DECISIONS
    ):
        intents.append(QueryIntent.SCENARIO_ELIGIBILITY)

    complete = any(
        intent in intents
        for intent in (
            QueryIntent.ENUMERATION,
            QueryIntent.CONDITIONS,
            QueryIntent.PROCEDURE,
        )
    )
    return QueryAnalysis(
        normalized_question=normalized,
        intents=tuple(intents),
        focus_terms=_focus_terms(normalized),
        requires_complete_coverage=complete,
    )


def generation_requirements(analysis: QueryAnalysis) -> list[str]:
    """Build intent-level instructions without embedding handbook answers."""
    requirements: list[str] = []
    if analysis.has_intent(QueryIntent.ENUMERATION):
        requirements.append(
            "Liệt kê đủ từng đơn vị trong checklist coverage trích từ context; "
            "không thêm mục ngoài phạm vi câu hỏi."
        )
    if analysis.has_intent(QueryIntent.CONDITIONS):
        requirements.append(
            "Giữ đủ điều kiện, quan hệ và/hoặc, ngưỡng và ngoại lệ trực tiếp "
            "quyết định kết luận được hỏi."
        )
    if analysis.has_intent(QueryIntent.COMPARISON):
        requirements.append(
            "So sánh đúng các khái niệm được hỏi bằng căn cứ riêng; không đồng "
            "nhất các chế độ gần nhau."
        )
    if analysis.has_intent(QueryIntent.PROCEDURE):
        requirements.append(
            "Trình bày đúng thứ tự các bước trong context; chỉ thêm điều kiện "
            "hoặc ngoại lệ gắn trực tiếp với quy trình."
        )
    if analysis.has_intent(QueryIntent.NUMERIC_THRESHOLD):
        requirements.append(
            "Giữ nguyên con số, đơn vị, dấu so sánh và ngoại lệ đi kèm."
        )
    if analysis.has_intent(QueryIntent.SCENARIO_ELIGIBILITY):
        requirements.append(
            "Chỉ kết luận đủ/không đủ điều kiện khi tình huống khớp đủ quy "
            "định; nếu thiếu dữ kiện phải nêu dữ kiện còn thiếu."
        )
    return requirements or ["Trả lời trực tiếp, ngắn gọn, đúng phạm vi câu hỏi."]
