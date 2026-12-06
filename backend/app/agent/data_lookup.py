"""Execute allowlisted filters and aggregations on validated, fresh records.

No generated prose or arbitrary expressions are used to establish student facts.
"""

from dataclasses import dataclass, field
from datetime import date, datetime, timezone, timedelta
from decimal import Decimal
import re

from app.agent.analysis_requests import fold
from app.agent.data_catalog import DEFAULTS, FIELDS, NAMES, NUMERIC, SUMMARY_FIELDS
from app.agent.data_queries import DataQuery
from app.schemas.agent import DataTable, LiveTool as T, LookupContext


@dataclass
class LookupOutcome:
    answer: str
    tables: list[DataTable] = field(default_factory=list)
    status: str = "ok"
    context: LookupContext | None = None


def _missing(message):
    return LookupOutcome(message, status="insufficient_data")


def _normalized(value):
    return re.sub(r"\s+", " ", fold(str(value))).strip()


def _unresolved_named_course(question, names):
    """An explicit course name must never widen into the entire transcript."""
    known = {_normalized(name) for name in names.values() if name}
    generic = (r'(?:nao|gi|co|da|chua|dang|tung|duoc|toi|minh|em|cua|trong|ky|'
               r'hoc ky|bat buoc|tu chon|tien quyet|con|bi|diem|tin chi|thi|can|'
               r'nay|ay|do|tren|duoi|it|nhieu|hoc lai|hoc cai thien)\b')
    for match in re.finditer(r'\b(?:mon(?: hoc)?|hoc phan)\s+([^?!;]+)', _normalized(question)):
        tail = match[1].strip()
        if re.match(generic, tail):
            continue
        tail = re.split(r'\s+(?:cua|co|da|chua|dang|duoc|trong|tai|vao|ngay|hoc ky|ky|nam (?:hoc|(?:thu )?(?:nhat|hai|ba|tu|nam|sau|\d+))|bao nhieu|diem)\b', tail)[0].strip(' ,:')
        if tail in known:
            continue
        parts = re.split(r'\s+(?:va|voi|cung)\s+|,\s*', tail)
        if any(part.strip() not in known and not re.match(generic, part.strip()) for part in parts if part.strip()):
            return True
    return False


def _academic_year(value):
    return re.sub(r'[–—/\s]+', '-', str(value)).strip('-')


def _semester_courses(data):
    rows = {}
    def identity(row, term, position):
        if row.get('id'):
            return ('id', row['id'])
        return ('course', row.get('code'), term) if term is not None else ('legacy', position)
    for position, row in enumerate(data.get('courses', [])):
        rows[identity(row, row.get('term_number'), position)] = dict(row)
    for semester in data.get('semesters', []):
        for position, row in enumerate(semester.get('courses', [])):
            term = row.get('term_number') or semester['number']
            key = identity(row, term, position)
            rows[key] = {**rows.get(key, {}), **row, 'term_number': term,
                         'term': row.get('term', semester.get('label')),
                         'academic_year': row.get('academic_year', semester.get('academic_year'))}
    return [{**row, **(row.get('components') or {})} for row in rows.values()]


def _best(rows):
    selected = {}
    for row in rows:
        code = row.get('code')
        old = selected.get(code)
        if old is None or (row.get('score') is not None and (old.get('score') is None or row['score'] > old['score'])):
            selected[code] = row
    return list(selected.values())


def _use_best(query, term):
    return not query.history and term is None and (
        query.course_codes or query.operation in ('count', 'sum', 'average') or query.order_by or
        any(op in ('gt', 'ge', 'lt', 'le') for _, op, _ in query.filters) or re.search(
            r"chinh thuc|hien tai|con no|no (?:nhung |cac )?(?:mon|hoc phan)|chua qua|chua dat|bao nhieu mon",
            fold(query.question),
        )
    )


def _records(query, data, term):
    """Return rows and whether the collection was supplied by the adapter."""
    tool, text = query.tool, fold(query.question)
    fields = set(query.fields)
    if tool == T.PROFILE:
        return [data], True
    if tool == T.GRADES:
        summary = SUMMARY_FIELDS[tool]
        if query.view == 'semesters' or (term is not None and fields & {
            'gpa', 'cumulative_gpa', 'cumulative_credits', 'attempted_credits', 'starts_on',
            'status', 'semester_in_year', 'label', 'number'
        } and not query.course_codes):
            semesters = [s for s in data.get('semesters', []) if term is None or s['number'] == term]
            return [{**s, 'term_number': s['number'], 'term': s.get('label')} for s in semesters], 'semesters' in data
        if fields <= summary:
            return [data], True
        rows = _semester_courses(data)
        if _use_best(query, term) and not (query.academic_year or query.study_year):
            rows = _best(rows)
        top = {key: data[key] for key in summary if key in data}
        return [{**top, **row} for row in rows], 'courses' in data or 'semesters' in data
    if tool in (T.SCHEDULE, T.EXAMS):
        return list(data.get('history', [])) + list(data.get('entries', [])), 'entries' in data
    if tool == T.TUITION:
        if fields <= {'current_term'}:
            return [data], True
        if term is None and not query.date_from and not query.date_to and not query.history and fields <= {'term', 'term_number', 'balance_vnd'}:
            return [{'term': 'Tổng công nợ các kỳ theo API', 'balance_vnd': data.get('balance_vnd')}], True
        top = {'current_term': data['current_term']} if 'current_term' in data else {}
        return [{**top, **row} for row in data.get('history', [])], 'history' in data
    if tool == T.TRAINING:
        if term is None and not query.history and query.operation == 'list' and not query.order_by:
            return [data], True
        return data.get('history', []), 'history' in data
    if tool == T.CURRICULUM:
        if fields <= SUMMARY_FIELDS[tool]:
            return [data], True
        return data.get('courses', []), 'courses' in data
    if tool == T.GRADUATION:
        if query.view == 'standards':
            return data.get('standards', []), 'standards' in data
        if query.view == 'missing_required' or fields & {'code', 'course', 'credits', 'prerequisites',
                'unmet_prerequisites', 'planned_term', 'kind', 'progress', 'official_score'}:
            summary = {**data, **(data.get('assessment') or {})}
            top = {key: summary[key] for key in SUMMARY_FIELDS[tool] if key in summary}
            return [{**top, **row} for row in data.get('missing_required', [])], 'missing_required' in data
        if fields <= SUMMARY_FIELDS[tool]:
            return [{**data, **(data.get('assessment') or {})}], True
        return [{'requirement': r} for r in data.get('requirements', [])], 'requirements' in data
    if tool == T.ANNOUNCEMENTS:
        if data.get('items'):
            return data['items'], True
        return [{'title': t} for t in data.get('titles', [])], 'items' in data or 'titles' in data
    if tool in (T.AWARDS, T.WARNINGS, T.DECISIONS, T.CERTIFICATES):
        return data.get('items', []), 'items' in data
    if tool == T.REGISTRATION:
        rows = []
        for plan, options in data.get('plans', {}).items():
            if query.view == 'options':
                rows.extend({'plan': plan, 'code': code, 'name': name} for code, name in options)
                continue
            selection = data.get('selections', {}).get(plan)
            code = selection.get('code') if selection else None
            name = next((name for option, name in options if option == code), None)
            rows.append({'plan': plan, 'code': code, 'name': name, 'date': selection.get('date') if selection else None,
                         'selected': bool(selection) if 'selections' in data else None})
        return rows, 'plans' in data and (query.view == 'options' or 'selections' in data)
    return [], False


def _cell(value, field):
    if value is None:
        return 'Chưa có dữ liệu / chưa công bố'
    if isinstance(value, bool):
        if field == 'completed':
            return 'Đã hoàn thành' if value else 'Chưa hoàn thành'
        if field == 'selected':
            return 'Đã lựa chọn' if value else 'Chưa lựa chọn'
        return 'Có / Đã đạt' if value else 'Không / Chưa đạt'
    if isinstance(value, list):
        return ', '.join(str(v) for v in value) if value else 'Không có'
    if isinstance(value, (int, float)):
        return f'{value:.2f}/4' if field in ('gpa', 'semester_gpa', 'cumulative_gpa', 'official_gpa') else value
    return NAMES.get(str(value), str(value)) if field in (
        'attempt_type', 'kind', 'progress', 'category', 'plan', 'status'
    ) else str(value)


def _filter(rows, field, op, expected):
    def match(row):
        value = row[field]
        if op == 'eq':
            if isinstance(value, bool):
                return value == (expected == 'true')
            return _normalized(value) == _normalized(expected)
        if op == 'contains':
            return _normalized(expected) in _normalized(value)
        if op == 'oneof':
            return _normalized(value) in {_normalized(item) for item in expected.split('|')}
        left, right = Decimal(str(value)), Decimal(expected)
        return {'gt': left > right, 'ge': left >= right, 'lt': left < right, 'le': left <= right}[op]
    return [row for row in rows if match(row)]


def execute_lookup(query: DataQuery, live, page_term=None) -> LookupOutcome:
    if query.clarification:
        return _missing(query.clarification)
    source = next((r for r in live if r.source.tool == query.tool), None)
    if source is None or source.source.status != 'ok' or source.payload is None:
        return _missing('Chưa lấy được nguồn dữ liệu được cấp quyền; chưa thể xác nhận có hay không có bản ghi.')
    data = source.payload.model_dump(mode='json', exclude_unset=True)
    anchor = page_term or next((r.payload.current_term for r in live if r.source.status == 'ok' and r.payload is not None
                               and getattr(r.payload, 'current_term', None)), None)
    term = query.term
    if term in ('current', 'previous'):
        if not anchor:
            return _missing('API chưa cung cấp kỳ hiện tại để xác định kỳ cần tra cứu; hãy nêu số học kỳ.')
        term = anchor - int(term == 'previous')
    if term is not None and not 1 <= term <= 40:
        return _missing('Học kỳ được hỏi nằm ngoài phạm vi dữ liệu của chương trình.')
    academic_year = getattr(query, 'academic_year', None)
    study_year = getattr(query, 'study_year', None)
    year_terms = None
    if academic_year or study_year:
        transcript = data if query.tool == T.GRADES else next((
            r.payload.model_dump(mode='json', exclude_unset=True) for r in live
            if r.source.tool == T.GRADES and r.source.status == 'ok' and r.payload is not None
        ), {})
        semesters = transcript.get('semesters')
        if not semesters:
            return _missing('Chưa có danh sách học kỳ từ bảng điểm để đối chiếu năm học và số kỳ một cách chắc chắn.')
        selected = [s for s in semesters if
                    (not academic_year or _academic_year(s.get('academic_year', '')) == _academic_year(academic_year)) and
                    (not study_year or s.get('year') == study_year)]
        if not selected:
            return _missing('Bảng điểm được cấp quyền chưa cung cấp học kỳ thuộc năm được hỏi; chưa thể kết luận có hay không có bản ghi.')
        if isinstance(query.term, int):
            selected = [s for s in selected if s.get('semester_in_year') == query.term]
            if len(selected) != 1:
                return _missing('Chưa xác định được duy nhất học kỳ trong năm được hỏi; hãy nêu số kỳ toàn khóa.')
            term = selected[0]['number']
        year_terms = {s['number'] for s in selected}
    rows, supplied = _records(query, data, term)
    if not supplied:
        return _missing('Nguồn API chưa cung cấp lịch sử hoặc trường dữ liệu cần tra cứu; chưa thể kết luận không có.')
    rows = [dict(row) for row in rows]
    all_rows = rows
    text = fold(query.question)
    filters_note = []
    resolved_codes = query.course_codes
    runtime_filter = False
    if year_terms is not None:
        if rows and any(row.get('term_number') is None for row in rows):
            return _missing('Có bản ghi thiếu số học kỳ nên chưa thể đối chiếu với năm học được yêu cầu.')
        rows = [row for row in rows if row.get('term_number') in year_terms]
        if query.tool == T.GRADES and _use_best(query, term):
            # A later retake outside the requested year must not replace the
            # attempt that actually occurred within this period.
            rows = _best(rows)
        filters_note.append('năm học ' + academic_year if academic_year else f'năm đào tạo {study_year}')
    if term is not None:
        if rows and any(row.get('term_number') is None for row in rows):
            return _missing('Có bản ghi thiếu số học kỳ nên chưa thể lọc chắc chắn theo kỳ được yêu cầu.')
        rows = [row for row in rows if row.get('term_number') == term]
        filters_note.append(f'học kỳ {term}')
    if query.tool in (T.GRADES, T.CURRICULUM, T.EXAMS, T.SCHEDULE) or (
        query.tool == T.GRADUATION and query.view == 'missing_required'
    ):
        names = {row.get('code'): row.get('course', '') for row in all_rows}
        course_codes = query.course_codes
        if not course_codes:
            named = [code for code, name in names.items() if name and re.search(rf'(?<!\w){re.escape(_normalized(name))}(?!\w)', _normalized(query.question))]
            course_codes = tuple(named)
            if _unresolved_named_course(query.question, names):
                return _missing('Chưa xác định được đầy đủ tên học phần trong nguồn được cấp quyền. Hãy nêu mã môn hoặc tên đầy đủ để tra đúng môn.')
        if course_codes:
            missing = [code for code in course_codes if code not in names]
            if missing:
                return _missing('Không tìm thấy học phần ' + ', '.join(missing) + ' trong nguồn được cấp quyền. Hãy kiểm tra mã môn.')
            rows = [row for row in rows if row.get('code') in course_codes]
            resolved_codes = course_codes
            filters_note.append('mã môn ' + ', '.join(course_codes))
            if query.tool == T.GRADES and not query.history and term is None:
                rows = _best(rows)
        if query.tool in (T.CURRICULUM, T.GRADUATION):
            for row in rows:
                for key in ('prerequisites', 'unmet_prerequisites'):
                    if isinstance(row.get(key), list):
                        row[key] = [f'{code} – {names[code]}' if names.get(code) else code for code in row[key]]
    if query.tool == T.GRADUATION and query.view == 'standards':
        standards = [('ngoai ngu', 'ngoai ngu'), ('tin hoc', 'tin hoc'), ('the chat', 'the chat'), ('quoc phong', 'quoc phong')]
        chosen = [part for phrase, part in standards if phrase in text]
        if chosen:
            rows = [r for r in rows if any(p in fold(r.get('label', '')) for p in chosen)]
        if 'chua hoan thanh' in text:
            rows = [r for r in rows if r.get('completed') is False]
        elif 'da hoan thanh' in text and not re.search(r'\bchua\b', text):
            rows = [r for r in rows if r.get('completed') is True]
    pending_note = ''
    published_partial = False
    if query.tool == T.GRADES and (query.order_by in NUMERIC or any(
        field_name == 'passed' or (field_name in NUMERIC and op in ('gt', 'ge', 'lt', 'le'))
        for field_name, op, _ in query.filters
    )):
        pending = sum(r.get('score') is None for r in rows)
        if pending:
            rows = [r for r in rows if r.get('score') is not None]
            pending_note = (f'Chỉ đối chiếu các lượt học đã có điểm tổng kết; loại {pending} lượt chưa có điểm. '
                            'Kết quả không kết luận điểm hoặc thứ hạng của các lượt chưa công bố.\n\n')
            published_partial = not any(field_name == 'passed' for field_name, _, _ in query.filters) and not re.search(
                r'da co diem|da cong bo|da cham|chi.*co diem', text)
    if query.tool == T.DECISIONS:
        # Numbers are data values, never interpreted as endpoint selectors.
        number = re.search(r'(?:QĐ|QD)[-–][\w\-/]+', query.question, re.I)
        if number:
            runtime_filter = True
            rows = [r for r in rows if _normalized(r.get('decision_no', '')) == _normalized(number[0])]
            filters_note.append('số quyết định ' + number[0])
    if query.tool == T.CERTIFICATES:
        subject_text = re.sub(r'\bdo\s+[^,?.!]+?\s+cap\b', ' ', text)
        for phrase, alternatives in (('tin hoc', ('tin hoc', 'cntt')), ('ngoai ngu', ('ngoai ngu', 'ielts', 'toeic')),
                                      ('quoc phong', ('quoc phong', 'gdqp')), ('the chat', ('the chat',)),
                                      ('ielts', ('ielts',)), ('toeic', ('toeic',))):
            if re.search(rf'(?<!\w){re.escape(phrase)}(?!\w)', subject_text):
                # The certificate's subject and its provider are independent
                # predicates. An issuer's name never establishes the subject.
                rows = [r for r in rows if any(re.search(rf'(?<!\w){re.escape(v)}(?!\w)', fold(r.get('name', ''))) for v in alternatives)]
                filters_note.append('chứng chỉ: ' + phrase)
    if query.tool == T.ANNOUNCEMENTS:
        topic = re.search(r'thong bao\s+(?:ve|lien quan den)\s+(.+?)(?:\s+(?:co nhung|nao|trong ngay|ngay|cua toi)|[?.!]|$)', text)
        if topic:
            runtime_filter = True
            rows = [r for r in rows if topic[1].strip() in fold(r.get('title', ''))]
            filters_note.append('nội dung: ' + topic[1].strip())
    date_field = ('issued_date' if query.tool == T.CERTIFICATES else 'due_date' if query.tool == T.TUITION
                  else 'starts_on' if query.tool == T.GRADES and query.view == 'semesters' else 'date')
    start, end = query.date_from, query.date_to
    if query.tool in (T.SCHEDULE, T.EXAMS) and not (start or end or term is not None or query.history):
        start = datetime.now(timezone(timedelta(hours=7))).date()
    if start or end:
        if rows and any(not row.get(date_field) for row in rows):
            return _missing('Có bản ghi thiếu ngày nên chưa thể áp dụng bộ lọc ngày; không coi bản ghi thiếu ngày là không tồn tại.')
        rows = [r for r in rows if (not start or date.fromisoformat(r[date_field]) >= start)
                and (not end or date.fromisoformat(r[date_field]) <= end)]
        filters_note.append('ngày ' + (start.isoformat() if start else 'từ đầu dữ liệu') + ' đến ' + (end.isoformat() if end else 'cuối dữ liệu'))
    weekday = getattr(query, 'weekday', None)
    if query.daypart:
        if query.tool not in (T.SCHEDULE, T.EXAMS):
            return _missing('Bộ lọc buổi chỉ áp dụng cho lịch học và lịch thi.')
        low, high = {'sang': (0, 12), 'chieu': (12, 18), 'toi': (18, 24)}[query.daypart]
        if rows and any(not r.get('start') for r in rows):
            return _missing('Có bản ghi thiếu giờ bắt đầu nên chưa thể lọc theo buổi.')
        rows = [r for r in rows if low <= int(r['start'].split(':')[0]) < high]
        filters_note.append({'sang': 'buổi sáng', 'chieu': 'buổi chiều', 'toi': 'buổi tối'}[query.daypart])
    if weekday is not None:
        if query.tool not in (T.SCHEDULE, T.EXAMS) or not isinstance(weekday, int) or not 0 <= weekday <= 6:
            return _missing('Bộ lọc thứ chỉ áp dụng cho lịch học hoặc lịch thi và phải nằm trong tuần hợp lệ.')
        if rows and any(not row.get('date') for row in rows):
            return _missing('Có bản ghi thiếu ngày nên chưa thể xác định thứ trong tuần.')
        rows = [row for row in rows if date.fromisoformat(row['date']).weekday() == weekday]
        filters_note.append('chủ nhật' if weekday == 6 else f'thứ {weekday+2}')
    for field_name, op, value in query.filters:
        if field_name not in FIELDS[query.tool] or op not in ('eq', 'contains', 'oneof', 'gt', 'ge', 'lt', 'le'):
            return _missing('Bộ lọc yêu cầu chưa được hỗ trợ cho nguồn này.')
        if op == 'oneof' and not (
            (field_name == 'category' and query.tool == T.ANNOUNCEMENTS)
            or (field_name == 'status' and query.tool in (T.WARNINGS, T.DECISIONS, T.CERTIFICATES))
        ):
            return _missing('Bộ lọc một trong nhiều giá trị chưa được hỗ trợ cho trường này.')
        if rows and any(row.get(field_name) is None for row in rows):
            return _missing(f'Một số bản ghi thiếu {FIELDS[query.tool][field_name][0].lower()}; chưa thể lọc chắc chắn.')
        if op in ('gt', 'ge', 'lt', 'le') and (field_name not in NUMERIC or any(not isinstance(r[field_name], (int, float)) for r in rows)):
            return _missing('Chỉ tiêu cần so sánh chưa có dữ liệu số hợp lệ.')
        rows = _filter(rows, field_name, op, value)
        filters_note.append(f'{FIELDS[query.tool][field_name][0]} {op}: {NAMES.get(value, value)}')
    note = pending_note + (('Phạm vi: ' + '; '.join(filters_note) + '.\n\n') if filters_note else '')
    context = query.context(term if isinstance(term, int) else None)
    if len(resolved_codes) == 1 and re.fullmatch(r'[A-Z]{1,8}[0-9]{1,8}', resolved_codes[0]):
        context.course_code = resolved_codes[0]
    elif resolved_codes:
        context.requires_repeat = True
    if runtime_filter:
        context.requires_repeat = True
    label = source.source.label
    if query.operation in ('count', 'sum', 'average'):
        if query.operation == 'count':
            result = len(rows)
            label_value = 'Số bản ghi' if query.tool != T.GRADES else 'Số lượt học' if query.history else 'Số học phần'
        else:
            measure = query.measure
            if measure not in FIELDS[query.tool] or measure not in NUMERIC:
                return _missing('Chỉ tiêu cần tổng hợp chưa nằm trong danh mục số được hỗ trợ.')
            if any(not isinstance(r.get(measure), (int, float)) for r in rows):
                return _missing('Dữ liệu số chưa đầy đủ để tổng hợp; chưa thể tính tổng hoặc trung bình chính xác.')
            if query.operation == 'average' and not rows:
                return _missing('Không có bản ghi phù hợp để tính trung bình; không quy thành 0.')
            value = sum((Decimal(str(r[measure])) for r in rows), Decimal(0))
            if query.operation == 'average':
                value /= len(rows)
            result = int(value) if value == value.to_integral() else float(value.quantize(Decimal('.0001')))
            label_value = ('Tổng ' if query.operation == 'sum' else 'Trung bình ') + FIELDS[query.tool][measure][0].lower()
        return LookupOutcome(note + f'{label}: **{label_value}: {result}**. Tổng hợp trên toàn bộ {len(rows)} bản ghi phù hợp trước giới hạn hiển thị.',
                             [DataTable(tool=query.tool, title=label, columns=[label_value], rows=[[result]])],
                             'partial' if published_partial else 'ok', context=context)
    if query.order_by:
        if query.order_by not in FIELDS[query.tool] or any(r.get(query.order_by) is None for r in rows):
            return _missing('Chưa đủ giá trị để xác định thứ tự hoặc bản ghi gần nhất một cách chắc chắn.')
        rows = sorted(rows, key=lambda r: r[query.order_by], reverse=query.descending)
    if not rows:
        return LookupOutcome(note + f'Không ghi nhận bản ghi {label.lower()} phù hợp trong dữ liệu API hiện có. Đây là kết quả tra cứu trong phạm vi đã nêu.',
                             status='partial' if published_partial else 'ok', context=context)
    fields = tuple(f for f in query.fields if f in FIELDS[query.tool])
    if query.tool == T.GRADUATION and query.view == 'standards':
        fields = ('label', 'completed')
    if query.tool == T.GRADUATION and query.view == 'missing_required' and fields == ('requirement',):
        fields = tuple(f for f in DEFAULTS[T.CURRICULUM] if f in FIELDS[T.GRADUATION])
    semester_view = query.tool == T.GRADES and (query.view == 'semesters' or (
        term is not None and not query.course_codes and any('number' in row for row in rows)))
    if semester_view:
        # Course identity columns added by an older planner do not apply to a semester row.
        fields = tuple(f for f in fields if f not in ('code', 'course', 'id', 'attempt_type'))
    def field_label(field_name):
        if semester_view:
            if field_name == 'gpa':
                return 'GPA học kỳ'
            if field_name == 'earned_credits':
                return 'Tín chỉ tích lũy thêm trong kỳ'
        return FIELDS[query.tool][field_name][0]
    # Keep absent optional fields visible when explicitly requested.
    missing_fields = [f for f in fields if any(r.get(f) is None for r in rows)]
    values = [[_cell(r.get(f), f) for f in fields] for r in rows[:query.limit]]
    # A null registration is a known absence of selection, not a missing name.
    if query.tool == T.REGISTRATION and query.view != 'options':
        for record, cells in zip(rows, values):
            if record.get('selected') is False:
                for i, f in enumerate(fields):
                    if f in ('code', 'name', 'date'):
                        cells[i] = 'Chưa ghi nhận đăng ký / lựa chọn'
        missing_fields = [f for f in missing_fields if any(r.get('selected') is not False and r.get(f) is None for r in rows)]
    answer = note + f'{label}: **{len(rows)} bản ghi** phù hợp.'
    if query.tool == T.REGISTRATION and query.view != 'options' and all(r.get('selected') is False for r in rows):
        answer += '\n\nChưa ghi nhận đăng ký hoặc lựa chọn cho mục được hỏi.'
    if query.tool == T.PROFILE or (len(rows) == 1 and len(fields) <= 4):
        answer += '\n\n' + '\n'.join(f'- {field_label(f)}: **{_cell(rows[0].get(f), f)}**.' for f in fields)
    if len(rows) > query.limit:
        answer += f' Hiển thị {query.limit} dòng; còn {len(rows)-query.limit} dòng chưa hiển thị. Có thể lọc thêm để xem đầy đủ.'
    if missing_fields:
        answer += '\n\nChưa có dữ liệu hoặc chưa công bố cho: ' + ', '.join(field_label(f) for f in missing_fields) + '. Không suy thành 0 hoặc đã hoàn thành.'
        if query.tool == T.GRADES and 'gpa' in missing_fields and not semester_view:
            answer += ' Chưa có GPA tích lũy chính thức.'
    if query.tool == T.GRADUATION:
        answer += '\n\nĐây là trạng thái do cổng cung cấp; chưa phải quyết định công nhận tốt nghiệp.'
    if query.tool == T.WARNINGS:
        answer += '\n\nĐây là lịch sử cảnh báo đã ghi nhận, khác với điều kiện cảnh báo chung trong sổ tay.'
    table = DataTable(tool=query.tool, title='Bảng điểm' if query.tool == T.GRADES and not semester_view else label, columns=[field_label(f) for f in fields], rows=values,
                      truncated=len(rows) > query.limit)
    return LookupOutcome(answer, [table], 'partial' if missing_fields or published_partial else 'ok', context)
