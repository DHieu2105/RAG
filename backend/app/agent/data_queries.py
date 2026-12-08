"""Plan bounded field lookups over the published student data catalogue."""

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import re

from pydantic import ValidationError

from app.agent.analysis_requests import WORDS, fold
from app.agent.data_catalog import DEFAULTS, FIELDS, NUMERIC
from app.agent.understanding import rewrite
from app.rag.from_scratch.query_understanding import calendar_record_intents
from app.schemas.agent import LiveTool as T, LookupContext, LookupFilter


@dataclass(frozen=True)
class DataQuery:
    tool: T
    fields: tuple[str, ...]
    question: str = ""
    term: int | str | None = None
    date_from: date | None = None
    date_to: date | None = None
    course_codes: tuple[str, ...] = ()
    filters: tuple[tuple[str, str, str], ...] = ()
    operation: str = "list"
    measure: str | None = None
    order_by: str | None = None
    descending: bool = False
    limit: int = 30
    history: bool = False
    view: str = "records"
    clarification: str | None = None
    academic_year: str | None = None
    study_year: int | None = None
    weekday: int | None = None
    daypart: str | None = None

    def context(self, resolved_term: int | None = None) -> LookupContext:
        safe_filters = []
        needs_repeat = bool((self.academic_year or self.study_year) and not resolved_term)
        for field_name, op, value in self.filters:
            try:
                safe_filters.append(LookupFilter(field=field_name, op=op, value=value))
            except ValidationError:
                needs_repeat = True
        # Named record/topic selectors are useful for this turn, but their
        # values are never copied into session storage as conversation state.
        if re.search(r"(?:QĐ|QD)[-–][\w\-/]+", self.question, re.I) or re.search(r"thong bao\s+(?:ve|lien quan den)\b", fold(self.question)):
            needs_repeat = True
        if self.tool == T.CERTIFICATES and re.search(r"tin hoc|ngoai ngu|quoc phong|the chat|ielts|toeic", fold(self.question)):
            needs_repeat = True
        return LookupContext(tool=self.tool, term=resolved_term or (self.term if isinstance(self.term, int) else None),
                             date_from=self.date_from, date_to=self.date_to,
                             course_code=self.course_codes[0] if len(self.course_codes) == 1 else None,
                             filters=safe_filters, history=self.history, view=self.view, requires_repeat=needs_repeat,
                             weekday=self.weekday, daypart=self.daypart)


@dataclass(frozen=True)
class LookupRequest:
    queries: tuple[DataQuery, ...]
    clarification: str | None = None


def _contains(text: str, phrase: str) -> bool:
    return bool(re.search(rf"(?<!\w){phrase}(?!\w)", text))


def matched_fields(tool: T, text: str) -> tuple[str, ...]:
    if tool == T.GRADES:
        text = re.sub(r"\bdiem ren luyen\b", lambda m: ' ' * len(m[0]), text)
    matches = []
    for field, (_, alternatives) in FIELDS[tool].items():
        for alias in alternatives.split('|'):
            for match in re.finditer(rf"(?<!\w)(?:{alias})(?!\w)", text):
                matches.append((match.start(), match.end(), field))
        for match in re.finditer(rf"(?<!\w){re.escape(field)}(?!\w)", text):
            matches.append((match.start(), match.end(), field))
    # Nested generic phrases ("ngày", "GPA", "tín chỉ") cannot erase a
    # more specific requested field such as "ngày cấp" or "GPA cuối kỳ".
    selected = [m for m in matches if not any(a <= m[0] and b >= m[1] and b-a > m[1]-m[0]
                                            for a, b, _ in matches)]
    return tuple(dict.fromkeys(m[2] for m in sorted(selected)))


def _date_bound(prefix: str, first: date, last: date):
    """Apply a spoken date operator without losing optional 'ngày/năm'."""
    prefix = re.sub(r"(?:ngay|nam|thang)\s*$", "", prefix).rstrip()
    if re.search(r"\b(?:sau|tu sau)\s*$", prefix):
        return last + timedelta(days=1), None, None
    if re.search(r"\btruoc\s*$", prefix):
        return None, first - timedelta(days=1), None
    if re.search(r"\b(?:tu|ke tu)\s*$", prefix):
        return first, None, None
    if re.search(r"\b(?:den|toi)\s*$", prefix):
        return None, last, None
    return first, last, None


def _dates(text: str):
    today = datetime.now(timezone(timedelta(hours=7))).date()
    relative = []
    number = r"-?\d+|khong|mot|hai|ba|bon|tu|nam|sau|bay|tam|chin|muoi"
    # Consume complete numeric phrases first: the folded word 'mot' can
    # mean either 'mốt' or the count 'một'. A count must never become +2.
    quantity_patterns = (
        rf"\b(?P<direction>sau|cach day)\s+(?P<count>{number})\s+ngay\b",
        rf"(?<![\w.,])(?P<count>{number})\s+ngay\s+(?P<direction>nua|sau|truoc)\b",
    )
    if re.search(r"\b(?:sau|cach day)\s+-?\d+[.,]\d+\s+ngay\b|(?<!\w)-?\d+[.,]\d+\s+ngay\s+(?:nua|sau|truoc)\b", text):
        return None, None, "Số ngày tương đối phải là số nguyên từ 0 đến 366."
    for pattern in quantity_patterns:
        for match in re.finditer(pattern, text):
            if any(first < match.end() and match.start() < last for first, last, *_ in relative):
                continue
            if re.search(r"\b(?:khong|mot|hai|ba|bon|tu|nam|sau|bay|tam|chin|muoi)\s+$", text[:match.start()]):
                return None, None, "Hãy viết số ngày tương đối bằng chữ số nguyên từ 0 đến 366."
            raw = match['count']
            count = (int(raw) if len(raw) <= 4 else 367) if re.fullmatch(r"-?\d+", raw) else WORDS.get(raw, 0)
            if not 0 <= count <= 366:
                return None, None, "Số ngày tương đối phải là số nguyên từ 0 đến 366."
            offset = -count if match['direction'] in ('cach day', 'truoc') else count
            value = today + timedelta(days=offset)
            relative.append((match.start(), match.end(), value, value, False))
    aliases = re.compile(r"\b(?:hom kia|hom qua|hom nay|ngay kia|ngay mot|hom mot|ngay mai|sang nay|chieu nay|toi nay|mai|mot)\b")
    for match in aliases.finditer(text):
        if any(first < match.end() and match.start() < last for first, last, *_ in relative):
            continue
        alias = match[0]
        # Bare 'mốt' is accepted in calendar positions. Ordinary noun
        # phrases such as 'một chứng chỉ' remain ordinary record queries.
        if alias == 'mot':
            rest = text[match.end():]
            if (re.match(r"\s+(?:hoc (?:phan|ky)|co van|thi sinh)\b", rest)
                    or not re.match(r"\s*(?:(?:toi|minh|em|hoc|thi|co|sang|chieu)\b|[?.!,;)]|$)", rest)):
                continue
        offset = (-2 if alias == 'hom kia' else -1 if alias == 'hom qua' else
                  0 if alias in ('hom nay', 'sang nay', 'chieu nay', 'toi nay') else
                  1 if alias in ('ngay mai', 'mai') else 2)
        value = today + timedelta(days=offset)
        relative.append((match.start(), match.end(), value, value, True))
    for match in re.finditer(r"\b(nam|thang|tuan)\s+(nay|truoc|sau|toi)\b", text):
        unit, direction = match[1], match[2]
        offset = 1 if direction in ('sau', 'toi') else -1 if direction == 'truoc' else 0
        if unit == 'nam':
            first, last = date(today.year + offset, 1, 1), date(today.year + offset, 12, 31)
        elif unit == 'thang':
            month = today.year * 12 + today.month - 1 + offset
            first = date(month // 12, month % 12 + 1, 1)
            last = date((month + 1) // 12, (month + 1) % 12 + 1, 1) - timedelta(days=1)
        else:
            first = today - timedelta(days=today.weekday()) + timedelta(days=7 * offset)
            last = first + timedelta(days=6)
        relative.append((match.start(), match.end(), first, last, True))
    relative.sort()
    relative_start = relative_end = None
    if relative:
        # Two spoken dates form a range only when the range is explicit.
        # 'Hôm nay và ngày mai' must not silently select just hôm nay.
        is_range = (len(relative) == 2 and all(first == last for _, _, first, last, _ in relative)
                    and re.fullmatch(r"\s*(?:den|toi|[–—-])\s*", text[relative[0][1]:relative[1][0]]))
        if is_range:
            relative_start, relative_end = relative[0][2], relative[1][3]
        else:
            bounds = [_date_bound(text[max(0, first-35):first], low, high)[:2] if apply_bound else (low, high)
                      for first, _, low, high, apply_bound in relative]
            starts = [low for low, _ in bounds if low is not None]
            ends = [high for _, high in bounds if high is not None]
            relative_start = max(starts) if starts else None
            relative_end = min(ends) if ends else None
            if len(set(bounds)) > 1 and re.search(r"\b(?:va|hoac|hay)\b", text[relative[0][1]:relative[-1][0]]):
                return None, None, "Có nhiều mốc thời gian khác nhau; hãy hỏi một ngày hoặc nêu rõ khoảng từ ngày A đến ngày B."
        if relative_start and relative_end and relative_start > relative_end:
            return None, None, "Các mốc thời gian mâu thuẫn; hãy hỏi một ngày hoặc nêu rõ khoảng từ ngày A đến ngày B."

    def with_relative(start, end, error=None):
        if error or not relative:
            return start, end, error
        starts = [value for value in (start, relative_start) if value is not None]
        ends = [value for value in (end, relative_end) if value is not None]
        first, last = max(starts) if starts else None, min(ends) if ends else None
        if first and last and first > last:
            return None, None, "Ngày cụ thể và mốc tương đối mâu thuẫn; hãy nêu một ngày hoặc một khoảng ngày rõ ràng."
        return first, last, None

    matches = list(re.finditer(r"\b(?:(\d{4})-(\d{1,2})-(\d{1,2})|(\d{1,2})[/.](\d{1,2})[/.](\d{4}))\b", text))
    try:
        values = [date(int(m[1] or m[6]), int(m[2] or m[5]), int(m[3] or m[4])) for m in matches]
    except ValueError:
        return None, None, "Ngày tra cứu không hợp lệ; hãy dùng ngày/tháng/năm hoặc YYYY-MM-DD."
    if len(values) > 2:
        return None, None, "Mỗi lần tra cứu hỗ trợ một ngày hoặc một khoảng ngày."
    if len(values) == 2:
        start, end = values
        first_prefix = text[max(0, matches[0].start()-35):matches[0].start()]
        end_prefix = text[max(matches[0].end(), matches[1].start()-35):matches[1].start()]
        if re.search(r"\bsau\s+(?:ngay\s+)?$", first_prefix):
            start += timedelta(days=1)
        if re.search(r"\btruoc\s+(?:ngay\s+)?$", end_prefix):
            end -= timedelta(days=1)
        if re.search(r"\bhoac\b", text[matches[0].end():matches[1].start()]):
            return None, None, "Hãy nêu một khoảng ngày liên tục; phép hoặc giữa các ngày chưa được hỗ trợ."
        return with_relative(start, end) if start <= end else (None, None, "Ngày bắt đầu phải trước hoặc bằng ngày kết thúc.")
    if values:
        return with_relative(*_date_bound(text[max(0, matches[0].start()-35):matches[0].start()], values[0], values[0]))
    year_range = re.search(r"\btu\s+(?:nam\s+)?((?:19|20)\d{2})\s+(?:den|toi)\s+(?:nam\s+)?((?:19|20)\d{2})\b", text)
    if year_range:
        first, last = int(year_range[1]), int(year_range[2])
        return (with_relative(date(first, 1, 1), date(last, 12, 31)) if first <= last else
                (None, None, "Năm bắt đầu phải trước hoặc bằng năm kết thúc."))
    year = re.search(r"\bnam\s+((?:19|20)\d{2})\b", text)
    month = re.search(r"\bthang\s+(\d{1,2})(?:/|\s+(?:nam\s+)?)(20\d{2})\b", text)
    if month:
        try:
            first = date(int(month[2]), int(month[1]), 1)
            last = date(first.year + int(first.month == 12), first.month % 12 + 1, 1) - timedelta(days=1)
            return with_relative(*_date_bound(text[max(0, month.start()-35):month.start()], first, last))
        except ValueError:
            return None, None, "Tháng tra cứu không hợp lệ."
    if year:
        if len(re.findall(r"\bnam\s+(?:19|20)\d{2}\b", text)) > 1:
            return None, None, "Hãy nêu khoảng năm theo dạng từ năm A đến năm B."
        return with_relative(*_date_bound(text[max(0, year.start()-35):year.start()], date(int(year[1]), 1, 1), date(int(year[1]), 12, 31)))
    if re.search(r"\b(?:ngay|thang)\s+\d", text):
        return None, None, "Hãy nêu đầy đủ ngày/tháng/năm để lọc chính xác."
    if relative:
        return relative_start, relative_end, None
    if re.search(rf"(?<![\w.,])(?:{number})\s+ngay\s+(?:toi|tiep theo)\b", text):
        return None, None, "Hãy nêu rõ ngày cần tra cứu hoặc khoảng từ ngày A đến ngày B."
    return None, None, None


def _numeric_filters(tool: T, text: str):
    """Bind each numeric predicate to its nearest named numeric field."""
    if re.search(r"\b(?:khac|khong (?:bang|tren|duoi|lon hon|nho hon)|ngoai khoang)\s*\d", text):
        return [], "Phép so sánh phủ định này chưa được hỗ trợ; hãy nêu khoảng số cần lấy."
    markers = []
    for field_name, (_, aliases) in FIELDS[tool].items():
        if field_name not in NUMERIC:
            continue
        for alias in aliases.split('|'):
            for match in re.finditer(rf"(?<!\w)(?:{alias})(?!\w)", text):
                markers.append((match.start(), match.end(), field_name))
    if not markers:
        return [], None

    def target(position):
        preceding = [m for m in markers if m[1] <= position and position-m[1] <= 100]
        if preceding:
            return max(preceding, key=lambda m: (m[1], m[1]-m[0]))[2]
        unique = {m[2] for m in markers}
        return next(iter(unique)) if len(unique) == 1 else None

    number = r"\d+(?:[.,]\d+)*"
    unit = r"nghin|ngan|trieu|ti|ty|k|vnd|dong"
    money_fields = {'amount_vnd', 'charge_vnd', 'paid_vnd', 'balance_vnd'}

    def numeric_value(raw, currency_unit, field_name):
        if field_name in money_fields and re.fullmatch(r"\d{1,3}([.,])\d{3}(?:\1\d{3})*", raw):
            raw = re.sub(r"[.,]", '', raw)
        elif raw.count('.') + raw.count(',') > 1:
            return None
        value = Decimal(raw.replace(',', '.'))
        factor = {'nghin': 1000, 'ngan': 1000, 'k': 1000, 'trieu': 1_000_000, 'ti': 1_000_000_000, 'ty': 1_000_000_000}.get(currency_unit, 1)
        if factor != 1 and field_name not in money_fields:
            return None
        return format(value * factor, 'f')

    ranges = list(re.finditer(rf"\b(?:tu|trong khoang|khoang|giua)\s*({number})(?:\s*({unit}))?\s*(?:den|toi|va|[-–])\s*({number})(?:\s*({unit}))?(?![\w/])", text))
    filters = []
    for match in ranges:
        # Calendar year ranges belong to the date parser, not a money field.
        if re.search(r"\b(?:nam|thang)\s*$", text[max(0, match.start()-10):match.start()]):
            continue
        field_name = target(match.start())
        if not field_name:
            return [], "Hãy nêu rõ chỉ tiêu số của khoảng cần lọc."
        low = numeric_value(match[1], match[2] or match[4], field_name)
        high = numeric_value(match[3], match[4] or match[2], field_name)
        if low is None or high is None:
            return [], "Định dạng hoặc đơn vị số chưa rõ; hãy dùng số thập phân và nêu đơn vị tiền nếu có."
        if Decimal(low) > Decimal(high):
            return [], "Giới hạn dưới phải nhỏ hơn hoặc bằng giới hạn trên."
        filters.extend(((field_name, 'ge', low), (field_name, 'le', high)))
    operators = {'tren': 'gt', 'lon hon': 'gt', '>': 'gt', 'duoi': 'lt', 'nho hon': 'lt', '<': 'lt',
                 'tu': 'ge', 'it nhat': 'ge', 'toi thieu': 'ge', '>=': 'ge', 'toi da': 'le', '<=': 'le',
                 'bang': 'eq', '=': 'eq'}
    comparison = rf"(>=|<=|>|<|=|\b(?:tren|duoi|tu|it nhat|toi thieu|toi da|lon hon|nho hon|bang)\b)\s*({number})(?:\s*({unit}))?(?![\w/])"
    for match in re.finditer(comparison, text):
        if any(r.start() <= match.start() < r.end() for r in ranges):
            continue
        if re.search(r"(?:nam|thang)\s*$", text[max(0, match.start()-12):match.start()]):
            continue
        field_name = target(match.start())
        if field_name:
            value = numeric_value(match[2], match[3], field_name)
            if value is None:
                return [], "Định dạng hoặc đơn vị số chưa rõ; hãy dùng số thập phân và nêu đơn vị tiền nếu có."
            filters.append((field_name, operators[match[1]], value))
    return filters, None


def parse_lookup(question: str, previous: LookupContext | None = None, *, calendar_tools: tuple[T, ...] = ()) -> LookupRequest | None:
    question = rewrite(question)
    text = fold(question)
    followup = bool(previous and re.search(r"^(?:con|the|vay)\b", text))
    codes = tuple(dict.fromkeys(code.upper() for code in re.findall(r"\b[a-z]{1,8}\d{1,8}\b", text)
                                if not re.fullmatch(r"(?:hk|k|nam|nh)\d+", code)))
    policy = bool(re.search(r"quy dinh|quy che|dieu kien|tieu chuan|doi tuong|thu tuc|de xet|du dieu kien|co duoc|duoc khong|duoc chua|nen |uu tien|kha nang", text))
    # Folding 'tôi đã' produces the same characters as 'tối đa'. Preserve
    # the original accents rather than routing every past-tense self query
    # into the policy branch.
    threshold_policy = bool(re.search(r"toi thieu", text) or re.search(r"tối\s+đa", question, re.I))
    if threshold_policy and not re.search(r"(?:toi thieu|toi da)\s*\d", text):
        policy = True
    record = bool(re.search(r"\b(?:toi|minh|em)\b|da nhan|tung nhan|tung duoc|da duoc cap|lich su|trong ho so|da dang ky|da chon|tung bi|da bi|quyet dinh|chung chi", text))
    tools = []
    if re.search(r"quyet dinh", text):
        tools.append(T.DECISIONS)
    if re.search(r"chung chi|chung nhan|van bang", text) and not policy:
        tools.append(T.CERTIFICATES)
    if re.search(r"(?:chuyen nganh|dinh huong|nguyen vong|ket qua dang ky)|(?:da |lua )chon", text) and not policy:
        tools.append(T.REGISTRATION)
    if re.search(r"hoc bong|khen thuong|danh hieu", text) and record and not policy and T.DECISIONS not in tools:
        tools.append(T.AWARDS)
    if re.search(r"canh bao", text) and record and not re.search(r"dieu kien|khi nao|quy dinh|co bi|co the bi", text) and T.DECISIONS not in tools:
        tools.append(T.WARNINGS)
    profile_fields = matched_fields(T.PROFILE, text)
    generic_profile = bool(re.search(r"ho so|thong tin ca nhan", text)) and not (tools and 'trong ho so' in text)
    if (profile_fields and set(profile_fields) - {"status", "year", "academic_year", "current_term"}) or generic_profile:
        # 'ngành học' in general rules does not request an individual's profile.
        if (not policy or re.search(r"ngay sinh|email|so dien thoai|\bsdt\b|dien thoai (?:cua|lien he)|cccd|ngan hang|co van|lop sinh hoat", text)) and not re.search(r"khi thi|phong thi|cam dien thoai|mang dien thoai|tra mang", text):
            tools.append(T.PROFILE)
    if re.search(r"thong bao|tin tuc", text):
        tools.append(T.ANNOUNCEMENTS)
    if re.search(r"hoc phi|cong no|han nop|han dong", text) and not policy:
        tools.append(T.TUITION)
    if re.search(r"ren luyen|\bdrl\b", text) and not policy:
        tools.append(T.TRAINING)
    calendar = calendar_record_intents(question)
    if "exams" in calendar:
        tools.append(T.EXAMS)
    if "schedule" in calendar:
        tools.append(T.SCHEDULE)
    # Gemini may resolve a less common event phrasing. Its tool selection
    # still goes through these same date and field constraints.
    tools.extend(tool for tool in calendar_tools if tool in (T.SCHEDULE, T.EXAMS))
    curriculum = bool(re.search(r"tien quyet|chuong trinh dao tao|mon bat buoc|mon tu chon|mon chua hoc|mon chua dang ky|ke hoach hoc|tinh trang mon", text))
    if curriculum and not policy:
        tools.append(T.CURRICULUM)
    missing_required = bool(re.search(r"(?:mon|hoc phan)\s+bat buoc\s+(?:con\s+)?(?:thieu|chua dat)|(?:con|thieu)\s+nhung\s+(?:mon|hoc phan).*tot nghiep|danh sach.*(?:mon|hoc phan).*con thieu", text))
    if (missing_required or re.search(r"chuan dau ra|chuan ngoai ngu|chuan tin hoc|tin chi con thieu|gpa can dat|gpa phan con lai", text)) and not re.search(r"quy dinh|quy che|tieu chuan|dieu kien", text):
        tools.append(T.GRADUATION)
        if missing_required and T.CURRICULUM in tools:
            tools.remove(T.CURRICULUM)
    grade_fields = matched_fields(T.GRADES, text)
    grade_explicit = bool(re.search(r"\bgpa\b|bang diem|diem trung binh|ket qua hoc tap|diem chinh thuc|no (?:nhung |cac )?(?:mon|hoc phan)|tung (?:truot|rot)|hoc lai|hoc cai thien", text))
    grade_values = {'score', 'grade_point', 'letter', 'attendance', 'midterm', 'final', 'passed', 'attempt_type'}
    grade_course = bool(set(grade_fields) & grade_values and (codes or re.search(r"\bdiem\b.*\b(?:mon|hoc phan)\b|\b(?:mon|hoc phan)\b.*\bdiem\b", text)))
    semester_metadata = bool(set(grade_fields) & {'starts_on', 'number', 'label', 'status', 'semester_in_year', 'cumulative_gpa', 'cumulative_credits', 'attempted_credits'}) or bool(re.search(r"(?:hoc ky|\bky\b).*?(?:bat dau|trang thai|tinh trang)", text))
    # A named second resource cannot erase an explicit request for grades.
    # Generic 'điểm' remains contextual when it refers to rèn luyện/exams.
    if not policy and (grade_explicit or semester_metadata or
                       (grade_course and (codes or not curriculum) and
                        not (T.TRAINING in tools and not re.search(r"diem (?:mon|hoc phan)|bang diem", text)))):
        tools.append(T.GRADES)
    tools = list(dict.fromkeys(tools))
    if not tools and followup:
        tools = [previous.tool]
    if not tools:
        return None
    if len(tools) > 4:
        return LookupRequest((), "Câu hỏi cần hơn 4 nhóm dữ liệu. Hãy chia thành hai lượt để đối chiếu đủ nguồn; chưa nhóm nào được đọc trong lượt này.")
    # A generic policy or personal eligibility question uses the existing hybrid
    # route. A named decision/certificate is a record, never a policy inference.
    if policy and not any(t in tools for t in (T.PROFILE, T.DECISIONS, T.CERTIFICATES)):
        return None
    terms = [m[1] for m in re.finditer(r"\b(?:hoc\s*k[yi]|k[yi]|hk)\s*(?:thu\s*)?(\d+|nhat|mot|hai|ba|bon|tu|nam|sau|bay|tam|chin|muoi|nay|hien tai|truoc|dang xem)\b", text)
             if not (m[1] == 'tu' and re.match(r'\s*\d', text[m.end():]))]
    term = None
    error = None
    academic_year = None
    study_year = None
    academic_match = re.search(r"\bnam hoc\s+((?:19|20)\d{2})\s*[-–—/]\s*((?:19|20)\d{2})\b", text)
    # The self pronoun "tôi" folds to the same letters as the upper-bound
    # operator "tới". It cannot turn a single-day question into "until".
    date_text = fold(re.sub(r"\btôi\b", "   ", question, flags=re.I))
    if academic_match:
        if int(academic_match[2]) != int(academic_match[1]) + 1:
            error = "Năm học phải gồm hai năm liên tiếp, ví dụ 2025–2026."
        academic_year = f'{academic_match[1]}-{academic_match[2]}'
        date_text = date_text[:academic_match.start()] + ' ' + date_text[academic_match.end():]
    elif re.search(r"\bnam hoc\s+(?:19|20)\d{2}", text):
        error = "Hãy nêu đầy đủ năm học, ví dụ 2025–2026."
        date_text = re.sub(r"\bnam hoc\s+(?:19|20)\d{2}", '', date_text)
    study = re.search(r"\bnam\s+(?:(?:dao tao|hoc)\s+)?(?:thu\s+)?(\d{1,2}|nhat|mot|hai|ba|bon|tu|nam|sau|bay|tam|chin|muoi)\b(?!\d)", date_text)
    if study:
        # Accent folding makes 'sáu' and the relative 'sau' identical.
        # Bare 'năm sau' retains its ordinary calendar meaning.
        if study[1] != 'sau' or re.search(r"thu|dao tao", study[0]) or re.search(r"năm\s+sáu\b", question, re.I):
            study_year = WORDS.get(study[1], int(study[1]) if study[1].isdigit() else None)
            if study_year is None or not 1 <= study_year <= 20:
                error = "Năm đào tạo phải nằm trong khoảng 1–20."
            date_text = date_text[:study.start()] + ' ' + date_text[study.end():]
    if academic_year and study_year:
        error = "Hãy chọn năm học hoặc năm đào tạo cho mỗi lần tra cứu."
    if (academic_year or study_year) and 'toan khoa' in text:
        error = "Hãy nêu kỳ trong năm học khi lọc theo năm, hoặc bỏ năm để tra kỳ toàn khóa."
    if len(set(terms)) > 1:
        error = "Hãy nêu một học kỳ cho lần tra cứu này, hoặc dùng ‘so sánh’ để đối chiếu nhiều kỳ."
    if terms:
        raw = terms[0]
        term = "current" if raw in ("nay", "hien tai", "dang xem") else "previous" if raw == "truoc" else WORDS.get(raw, int(raw) if raw.isdigit() else None)
        if isinstance(term, int) and not 1 <= term <= 40:
            error = "Số học kỳ phải nằm trong khoảng 1–40."
    elif followup:
        term = previous.term
    start, end, date_error = _dates(date_text)
    error = error or date_error
    if followup and start is None and end is None:
        start, end = previous.date_from, previous.date_to
    if not codes and followup and previous.course_code:
        codes = (previous.course_code,)
    weekday = None
    weekday_match = re.search(r"\bthu\s+(hai|ba|tu|nam|sau|bay|[2-7])\b|\b(chu nhat|cn)\b", text)
    if weekday_match and not re.search(r"(?:ky|nam)\s*$", text[max(0, weekday_match.start()-10):weekday_match.start()]):
        weekday = 6 if weekday_match[2] else {'hai': 0, 'ba': 1, 'tu': 2, 'nam': 3, 'sau': 4, 'bay': 5}.get(weekday_match[1], int(weekday_match[1])-2 if weekday_match[1].isdigit() else None)
    if weekday is None and followup:
        weekday = previous.weekday
    part = re.search(r'\b(?:buoi|tiet) (sang|chieu|toi)\b|^(?:con )?(sang|chieu|toi) thi sao|\b(sang|chieu)\s+(?:nay|mai|mot|hom|ngay|thu)\b', text)
    evening = re.search(r'\btối\s+(?:nay|mai|mốt|hôm|ngày|thứ)\b', question, re.I)
    daypart = next((value for value in part.groups() if value), None) if part else 'toi' if evening else previous.daypart if followup else None
    queries = []
    for tool in tools:
        fields = matched_fields(tool, text)
        if tool == T.GRADES and semester_metadata and not codes and not re.search(r"\b(?:mon|hoc phan)\b", text):
            if re.search(r"bat dau", text) and 'starts_on' not in fields:
                fields = (*fields, 'starts_on')
            if re.search(r"trang thai|tinh trang", text) and 'status' not in fields:
                fields = (*fields, 'status')
        if tool == T.PROFILE and _contains(text, 'lop') and 'group' not in fields:
            fields = (*fields, 'group')
        view = 'records'
        if tool == T.REGISTRATION and re.search(r"lua chon nao|co nhung|co cac|danh sach|cac chuyen nganh|cac dinh huong", text):
            view = 'options'
        elif tool == T.GRADUATION and missing_required:
            view = 'missing_required'
            fields = DEFAULTS[T.CURRICULUM] if not fields or set(fields) <= {'kind', 'course', 'code'} else fields
        elif tool == T.GRADUATION and re.search(r"chuan |the chat|quoc phong", text):
            view = 'standards'
        elif tool == T.GRADES and not codes and not re.search(r"\b(?:mon|hoc phan)\b", text) and (
            semester_metadata or (term is not None and bool(set(fields) & {'gpa', 'cumulative_gpa', 'cumulative_credits', 'attempted_credits'}))
        ):
            view = 'semesters'
        if followup and tool == previous.tool and view == 'records' and not re.search(r"chuan |danh sach|lua chon|mon bat buoc|hoc phan bat buoc", text):
            view = previous.view
        # Identity and contextual period fields accompany requested values.
        if fields and tool not in (T.PROFILE, T.GRADUATION) and not set(fields) <= {"gpa", "earned_credits", "current_term", "semester_gpa", "latest_completed_term", "program", "required_credits"}:
            identifying = {T.GRADES: ("number", "label") if view == 'semesters' else ("term_number", "code", "course"), T.TUITION: ("term_number", "term"),
                           T.TRAINING: ("term_number", "term"), T.CURRICULUM: ("code", "course"),
                           T.ANNOUNCEMENTS: ("title",), T.DECISIONS: ("decision_no", "title"),
                           T.CERTIFICATES: ("name",), T.REGISTRATION: ("plan", "code", "name"),
                           T.WARNINGS: ("term_number", "title"), T.AWARDS: ("term_number", "title")}.get(tool, DEFAULTS[tool])
            fields = tuple(dict.fromkeys((*identifying, *fields)))
            if set(fields) <= set(identifying):
                fields = DEFAULTS[tool]
        fields = fields or DEFAULTS[tool]
        if view == 'missing_required':
            fields = tuple(dict.fromkeys(('code', 'course', *fields)))
        if tool in (T.WARNINGS, T.DECISIONS, T.CERTIFICATES, T.REGISTRATION) and not re.search(r"so quyet dinh|ngay cap|ngay quyet dinh", text):
            fields = DEFAULTS[tool]
        operation, measure = "list", None
        if re.search(r"bao nhieu (?:mon|hoc phan|lan|luot|khoan|hoc bong|thong bao|quyet dinh|chung chi|canh bao)|co may (?:mon|lan|thong bao)|dem\b|so luong|tong so (?:mon|lan|thong bao|quyet dinh|chung chi)", text):
            operation = "count"
        if re.search(r"tong (?:cong |so )?(?:tien|hoc bong)|tong tin chi (?:cac|nhung) mon", text):
            operation = "sum"
            measure = next((f for f in ("amount_vnd", "paid_vnd", "charge_vnd", "balance_vnd", "credits") if f in fields), None)
            if tool == T.AWARDS:
                measure = "amount_vnd"
        if re.search(r"trung binh", text) and tool == T.TRAINING:
            operation, measure = "average", "score"
        order, desc, limit = None, False, 30
        if re.search(r"cao nhat|thap nhat|nhieu nhat|it nhat|lon nhat|nho nhat", text):
            order = next((f for f in fields if f in NUMERIC), None)
            desc = not bool(re.search(r"thap nhat|it nhat|nho nhat", text))
            limit = 1
            top = re.search(r"(?:top\s*)?(\d+)\s*(?:mon|hoc phan|lan|thong bao|quyet dinh)", text)
            if top:
                limit = min(int(top[1]), 30)
        if re.search(r"gan nhat|moi nhat|som nhat|sap toi nhat", text):
            order = 'starts_on' if tool == T.GRADES and view == 'semesters' and 'starts_on' in fields else "issued_date" if tool == T.CERTIFICATES else "date" if tool in (T.DECISIONS, T.ANNOUNCEMENTS, T.EXAMS, T.SCHEDULE, T.REGISTRATION) else "term_number"
            desc = not bool(re.search(r"som nhat|sap toi nhat", text))
            limit = 1
        filters = []
        category_union = False
        if tool == T.ANNOUNCEMENTS:
            categories = [category for phrase, category in (("hoc vu", "academic"), ("nha truong", "school"), ("sinh vien", "student")) if _contains(text, phrase)]
            if len(categories) > 1:
                category_union = True
                filters.append(('category', 'oneof', '|'.join(categories)))
            elif categories:
                filters.append(('category', 'eq', categories[0]))
        if tool == T.REGISTRATION:
            for phrase, plan in (("chuyen nganh", "major"), ("dinh huong", "orientation"), ("nguyen vong", "preference")):
                if phrase in text:
                    filters.append(("plan", "eq", plan))
        if tool == T.CURRICULUM:
            if "bat buoc" in text:
                filters.append(("kind", "eq", "required"))
            elif "tu chon" in text:
                filters.append(("kind", "eq", "elective"))
            for phrase, progress in (("chua dang ky", "not_registered"), ("chua hoc", "not_registered"), ("dang hoc", "in_progress"), ("chua dat", "failed"), ("da dat", "passed")):
                if phrase in text and "tien quyet" not in text:
                    filters.append(("progress", "eq", progress))
        if tool == T.GRADES:
            if re.search(r"chua dat|chua qua|truot|bi rot|no (?:nhung |cac )?(?:mon|hoc phan)", text):
                filters.append(("passed", "eq", "false"))
            elif re.search(r"da dat|da qua", text):
                filters.append(("passed", "eq", "true"))
            if "hoc lai" in text:
                filters.append(("attempt_type", "eq", "retake"))
            elif "hoc cai thien" in text:
                filters.append(("attempt_type", "eq", "improvement"))
        if tool in (T.WARNINGS, T.DECISIONS, T.CERTIFICATES):
            status = re.search(r"\b(da khac phuc|chua khac phuc|da xac thuc|chua xac thuc|da xac minh|chua xac minh|da chi tra|het hieu luc|con hieu luc)\b", text)
            asking_status = bool(status and re.match(r"\s*(?:hay\s+)?chua\s*[?.!]*$", text[status.end():]))
            if status and not asking_status:
                filters.append(("status", "contains", status[1]))
            if re.search(r"\b(?:dang co|dang|con) hieu luc\b", text) and not asking_status:
                filters = [f for f in filters if f[0] != 'status']
                filters.append(('status', 'oneof', 'hieu luc|con hieu luc|dang co hieu luc|dang hieu luc'))
        if tool == T.CERTIFICATES:
            provider = re.search(r"\bdo\s+([^,?.!]+?)\s+cap\b", text)
            if provider and not re.search(r"\b(?:ai|dau|nao|gi)\b", provider[1]):
                filters.append(("provider", "contains", provider[1]))
        if tool == T.DECISIONS:
            if "hoc bong" in text:
                filters.append(("category", "contains", "hoc bong"))
            elif "canh bao" in text:
                filters.append(("title", "contains", "canh bao"))
        numeric_filters, numeric_error = _numeric_filters(tool, text)
        # A calendar range must not accidentally become a monetary range.
        if (start or end) and tool == T.TUITION:
            numeric_filters = [f for f in numeric_filters if not (f[2].isdigit() and 1900 <= int(f[2]) <= 2100)]
        filters.extend(numeric_filters)
        historical = bool(re.search(r"lich su|tung|moi lan|cac lan|tat ca.*lan|cac ky|moi ky|theo cac ky|(?:bao nhieu|so|cac|tong)\s+(?:lan|luot)\s+hoc", text))
        if tool in (T.TRAINING, T.TUITION) and (numeric_filters or academic_year or study_year):
            historical = True
        if followup and tool == previous.tool:
            replaced = {f[0] for f in filters}
            inherited = [(f.field, f.op, f.value) for f in previous.filters if f.field not in replaced]
            filters = inherited + filters
            historical = historical or previous.history
        query_error = error or numeric_error
        if tool in (T.WARNINGS, T.DECISIONS, T.CERTIFICATES) and re.search(
            r'\bkhong\s+(?:(?:con|dang co|dang|da|duoc)\s+)?(?:hieu luc|khac phuc|xac thuc|xac minh|chi tra)\b', text
        ):
            query_error = "Chưa thể suy trạng thái phủ định từ nhãn trong hồ sơ. Hãy nêu trạng thái được ghi cụ thể, chẳng hạn ‘Hết hiệu lực’ hoặc ‘Chưa xác thực’."
        if len(tools) > 1 and re.search(r"(?:\b(?:tren|duoi|it nhat|toi thieu|toi da|lon hon|nho hon|giua|khoang)\b|>=|<=|>|<)\s*\d", text):
            query_error = "Hãy tách điều kiện số theo từng nhóm dữ liệu để không áp dụng nhầm ngưỡng cho nguồn khác."
        if operation in ("sum", "average") and not measure:
            query_error = "Hãy nêu rõ chỉ tiêu cần tính tổng hoặc trung bình."
        if order is None and re.search(r"cao nhat|thap nhat|nhieu nhat|it nhat", text):
            query_error = "Hãy nêu chỉ tiêu số cần xếp hạng."
        if term is not None and tool in (T.PROFILE, T.DECISIONS, T.CERTIFICATES, T.REGISTRATION, T.ANNOUNCEMENTS):
            query_error = "Nguồn này chưa có mã học kỳ để lọc chắc chắn. Hãy dùng ngày hoặc khoảng ngày được ghi trong hồ sơ."
        if (start or end) and tool in (T.GRADES, T.CURRICULUM, T.TRAINING, T.WARNINGS, T.AWARDS) and not (tool == T.GRADES and view == 'semesters' and 'starts_on' in fields):
            query_error = "Nguồn này chỉ ghi học kỳ, chưa có ngày phát sinh để lọc theo ngày/năm dương lịch. Hãy nêu số học kỳ."
        if (academic_year or study_year) and tool in (T.PROFILE, T.DECISIONS, T.CERTIFICATES, T.REGISTRATION, T.ANNOUNCEMENTS):
            query_error = "Nguồn này chưa liên kết bản ghi với năm học/năm đào tạo; hãy lọc theo ngày được ghi trong hồ sơ."
        if weekday is not None and tool not in (T.EXAMS, T.SCHEDULE):
            query_error = "Bộ lọc thứ trong tuần hiện áp dụng cho lịch học và lịch thi."
        safe_category_or = category_union
        if category_union:
            category_pattern = r'(?:hoc vu|nha truong|sinh vien)'
            for connector in re.finditer(r'\bhoac\b', text):
                before, after = text[:connector.start()], text[connector.end():]
                if not (re.search(rf'{category_pattern}\s*$', before) and re.match(rf'\s*{category_pattern}\b', after)):
                    safe_category_or = False
        if re.search(r"\bhoac\b", text) and not safe_category_or:
            query_error = "Phép hoặc giữa các điều kiện này chưa được hỗ trợ; hãy chia thành hai lần tra cứu hoặc nêu một khoảng liên tục."
        if tool == T.CERTIFICATES and re.search(r"het han|con han|hieu luc|hieu han|gia tri su dung", text):
            query_error = "Dữ liệu chứng chỉ chưa có ngày hết hạn hoặc thời hạn hiệu lực; chưa thể lọc theo điều kiện này."
        if tool == T.CERTIFICATES and re.search(r"(?:tren|duoi|>=|<=|>|<)\s*\d", text) and re.search(r"\bdiem\b", text):
            query_error = "Điểm hoặc trình độ chứng chỉ được lưu dưới dạng mô tả; chưa có trường số thống nhất để so sánh chắc chắn."
        queries.append(DataQuery(
            tool=tool, fields=fields, question=question, term=term, date_from=start, date_to=end,
            course_codes=codes if tool in (T.GRADES, T.CURRICULUM, T.EXAMS, T.SCHEDULE) or view == 'missing_required' else (),
            filters=tuple(filters), operation=operation, measure=measure, order_by=order,
            descending=desc, limit=limit, history=historical, view=view, clarification=query_error,
            academic_year=academic_year, study_year=study_year, weekday=weekday,
            daypart=daypart if tool in (T.SCHEDULE, T.EXAMS) else None,
        ))
    return LookupRequest(tuple(queries))
