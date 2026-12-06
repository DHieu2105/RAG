"""Bounded analytical requests; numbers are parameters, never model calculations."""

from dataclasses import dataclass
from decimal import Decimal
import re
import unicodedata

from app.agent.understanding import rewrite
from app.schemas.agent import ComparisonContext


def fold(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return "".join(c for c in text if not unicodedata.combining(c))


@dataclass(frozen=True)
class Target:
    course: str
    score: Decimal
    previous: Decimal | None = None


@dataclass(frozen=True)
class AnalysisRequest:
    operation: str
    comparison: ComparisonContext | None = None
    targets: tuple[Target, ...] = ()
    combined: bool = False
    clarification: str | None = None
    new_credits: int | None = None
    grade_letter: str | None = None


WORDS = {"nhat": 1, "mot": 1, "hai": 2, "ba": 3, "tu": 4, "bon": 4,
         "nam": 5, "sau": 6, "bay": 7, "tam": 8, "chin": 9, "muoi": 10}
NUM = r"(?:[1-9]\d?|nhat|mot|hai|ba|tu|bon|nam|sau|bay|tam|chin|muoi)(?![a-z0-9])"
COMPARE = r"so sanh|doi chieu|chenh lech|khac (?:nhau|biet)|so voi|\bvs\b"
METRICS = {"gpa": r"\bgpa\b|diem trung binh|ket qua hoc tap|bang diem|hoc luc",
           "training": r"ren luyen|\bdrl\b", "tuition": r"hoc phi|cong no"}


def parse_analysis(question: str, previous: ComparisonContext | None = None) -> AnalysisRequest | None:
    question = rewrite(question)
    text = fold(question)
    if re.search(r"\b(?:keo|lam giam)\b.{0,30}\b(?:gpa|diem trung binh)\b", text) or re.search(
        r"\b(?:gpa|diem trung binh)\b.{0,20}\bxuong\b", text
    ):
        return AnalysisRequest("gpa_impact")

    credit_match = re.search(
        r"\b(?:hoc them|dang ky them|them)\s+(\d{1,3})\s+tin chi\b", text,
    )
    if credit_match and re.search(r"\b(?:gpa|diem trung binh)\b", text) and re.search(r"\b(?:neu|gia su|gia dinh|dat|len)\b", text):
        credits = int(credit_match[1])
        letter_match = re.search(r"\b(?:dat|len|muc)\s+([abcdf]\+?)(?![a-z0-9+])", text)
        if not letter_match:
            return AnalysisRequest(
                "project_credits",
                clarification="Hãy nêu rõ mức điểm chữ giả định cho các tín chỉ mới, ví dụ: ‘Nếu học thêm 15 tín chỉ đạt B+ thì GPA bao nhiêu?’.",
            )
        if not 1 <= credits <= 180:
            return AnalysisRequest("project_credits", clarification="Số tín chỉ dự kiến phải từ 1 đến 180.")
        return AnalysisRequest("project_credits", new_credits=credits, grade_letter=letter_match[1].upper())

    # What-if requests take precedence over period parsing: 6 and 8 are scores.
    scenario = bool(re.search(r"\bgpa\b|diem trung binh", text) and re.search(
        r"\bneu\b|gia su|gia dinh|phuong an|cai thien|hoc lai|tang bao nhieu|tang nhieu hon", text)
        and re.search(r"\blen\b|\bdat\b", text))
    if scenario:
        pattern = re.compile(r"(?P<course>[^,;?!]+?)\s+(?:tu\s+(?P<old>\d+(?:[.,]\d+)?)\s+)?"
                             r"(?:len|dat)\s+(?P<new>\d+(?:[.,]\d+)?)(?![\da-z]|[.,]\d)")
        targets = []
        for match in pattern.finditer(text):
            mention = re.split(r"\b(?:neu|dong thoi|cai thien|hoc lai)\b", match['course'])[-1].strip()
            mention = re.sub(r"^(?:(?:toi|minh|em|hay|hoac|voi|va|mon|hoc phan)\s+)+", "", mention)
            if not mention:
                continue
            targets.append(Target(mention, Decimal(match['new'].replace(',', '.')),
                                  Decimal(match['old'].replace(',', '.')) if match['old'] else None))
        error = None
        if not targets:
            error = "Hãy nêu mã hoặc tên môn và điểm mục tiêu, ví dụ: ‘Nếu cải thiện EN101 lên 8 thì GPA tăng bao nhiêu?’."
        elif len(targets) > 6:
            error = "Mỗi lần mô phỏng hỗ trợ tối đa 6 học phần."
        elif any(t.score < 0 or t.score > 10 or t.score.as_tuple().exponent < -1 for t in targets):
            error = "Điểm mục tiêu phải từ 0 đến 10 và có tối đa một chữ số thập phân."
        alternative = bool(re.search(r"\bhay\b|\bhoac\b|phuong an|so sanh|doi chieu", text))
        explicit_combined = bool(re.search(r"dong thoi|ca hai", text))
        if explicit_combined and re.search(r"\bhay\b|\bhoac\b", text):
            error = "Hãy tách mỗi phương án thành một câu hỏi, hoặc nêu rõ các môn sẽ cải thiện đồng thời trong một phương án."
        combined = len(targets) > 1 and (explicit_combined or not alternative)
        return AnalysisRequest("scenario", targets=tuple(targets[:6]), combined=combined, clarification=error)

    metrics = tuple(k for k, p in METRICS.items() if re.search(p, text))
    # A follow-up retains filters only, never prior grades or calculations.
    if previous and metrics and re.search(r"^(?:con|the|vay)\b", text) and not re.search(r"\b(?:ky|ki|hk|nam)\b", text):
        return AnalysisRequest("compare", comparison=previous.model_copy(update={"metrics": list(metrics)}))
    # Existing all-semesters view already handles this time series.
    if re.search(r"(?:qua|theo) (?:tat ca |cac )?(?:hoc )?ky", text):
        return None
    numbered = re.sub(r"(?<=[a-z])(?=\d)", " ", text)
    academic_years = re.findall(r"(?:nam hoc|nh)\s*((?:19|20)\d{2})\s*[-–—/]\s*((?:19|20)\d{2})", numbered)
    stripped = re.sub(r"(?:nam hoc|nh)\s*(?:19|20)\d{2}\s*[-–—/]\s*(?:19|20)\d{2}", " ", numbered)
    found = {}
    for kind, prefix in (("terms", r"(?:hoc\s*k[yi]|hk|k[yi])"), ("years", r"nam(?:\s+thu)?")):
        tokens = []
        cursor = 0
        for match in re.finditer(rf"\b{prefix}\s*(?:thu\s*)?({NUM}|nay|hien tai|dang xem|truoc)", stripped):
            if match.start() < cursor:
                continue
            def value(token):
                return {"nay": "current", "hien tai": "current", "dang xem": "current", "truoc": "previous"}.get(token) or str(WORDS.get(token, token))
            tokens.append(value(match[1]))
            cursor = match.end()
            while follow := re.match(rf"\s*(?:,|/|va|voi|vs|so voi)\s*(?:{prefix}\s*)?({NUM})(?!\s*(?:diem|tin chi))", stripped[cursor:]):
                # 'năm 2' is a new year reference, not the word for five.
                if follow[1] == "nam" and re.match(r"\s*\d", stripped[cursor + follow.end():]):
                    break
                tokens.append(value(follow[1]))
                cursor += follow.end()
        if tokens:
            found[kind] = list(dict.fromkeys(tokens))
    implicit = bool(found and any(len(v) >= 2 for v in found.values()) and re.search(r"\bvoi\b", text))
    if not (re.search(COMPARE, text) or implicit):
        return None
    if not found and not metrics:
        return None
    if not found and re.search(r"hoc bong|quy dinh|quy che|tot nghiep|xep loai", text):
        return None  # Criteria comparisons belong to the handbook pipeline.
    if not metrics:
        metrics = ("gpa",)
    error = None
    if len(found) > 1:
        error = "Hãy chọn cùng một đơn vị để đối chiếu: học kỳ hoặc năm đào tạo."
    kind, periods = next(iter(found.items()), ("terms", []))
    if len(periods) < 2:
        error = "Bạn muốn so sánh những kỳ hoặc năm nào? Ví dụ: ‘So sánh GPA học kỳ 3 và học kỳ 4’."
    if len(periods) > 8:
        error = "Mỗi lần hỗ trợ so sánh tối đa 8 mốc."
    if any(p.isdigit() and int(p) > (40 if kind == "terms" else 20) for p in periods):
        error = "Mốc học kỳ hoặc năm đào tạo vượt phạm vi được hỗ trợ."
    if len(academic_years) > 1 or (academic_years and (kind != "terms" or any(p not in ('1', '2') for p in periods))):
        error = "Khi nêu năm học, hãy chọn HK1 và HK2 của cùng năm học; hoặc dùng số kỳ toàn khóa."
    year = '-'.join(academic_years[0]) if academic_years else None
    if academic_years and int(academic_years[0][1]) != int(academic_years[0][0]) + 1:
        error = "Năm học cần gồm hai năm liên tiếp, ví dụ 2025–2026."
    safe_periods = [p for p in periods[:8] if p in ("current", "previous") or 1 <= int(p) <= 40]
    return AnalysisRequest("compare", comparison=ComparisonContext(kind=kind, periods=safe_periods, metrics=list(metrics), academic_year=year), clarification=error)
