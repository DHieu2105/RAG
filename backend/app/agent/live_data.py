"""Validate and project portal responses before display or optional synthesis."""

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from decimal import Decimal, ROUND_HALF_UP
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.agent.routing import ACADEMIC_TZ, Plan
from app.agent.student_api import RESOURCES, PortalError, StudentAPI
from app.schemas.agent import DataTable, LiveSource, LiveTool


Title = Annotated[str, Field(min_length=1, max_length=180)]
Code = Annotated[str, Field(min_length=1, max_length=32)]
Points = Annotated[float, Field(ge=0, le=10)]
Count = Annotated[int, Field(ge=0, le=9999)]
Money = Annotated[int, Field(ge=0, le=1_000_000_000_000)]
MAX_ROWS = 30


class PortalData(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)


class Profile(PortalData):
    display_name: Title
    program: Title
    cohort: Code
    admission_year: int | None = None
    year: int | None = None
    academic_year: Code | None = None
    current_term: int | None = None
    semester_in_year: int | None = None
    status: Title | None = None


class Grade(PortalData):
    code: Code
    course: Title
    credits: Count
    score: Points
    passed: bool
    term_number: int | None = None
    grade_point: Annotated[float, Field(ge=0, le=4)] | None = None
    letter: str | None = None
    included_in_gpa: bool | None = None
    attempt_type: Literal["first", "retake", "improvement"] | None = None


class GradeComponents(PortalData):
    attendance: Points | None = None
    midterm: Points | None = None
    final: Points | None = None


class SemesterCourse(PortalData):
    code: Code
    course: Title
    credits: Count
    score: Points | None = None
    components: GradeComponents | None = None
    attempt_type: Literal["first", "retake", "improvement"] | None = None


class Semester(PortalData):
    number: Annotated[int, Field(ge=1, le=40)]
    label: Title
    gpa: Annotated[float, Field(ge=0, le=4)] | None = None
    earned_credits: Count = 0
    cumulative_credits: Count | None = None
    cumulative_gpa: Annotated[float, Field(ge=0, le=4)] | None = None
    courses: list[SemesterCourse] = Field(default_factory=list)
    academic_year: str | None = None
    semester_in_year: int | None = None
    status: str | None = None


class Grades(PortalData):
    gpa: Annotated[float, Field(ge=0, le=4)] | None
    earned_credits: Count
    current_term: int | None = None
    gpa_credits: Count | None = None
    gpa_weighted_points: Annotated[float, Field(ge=0, le=40_000)] | None = None
    courses: list[Grade] = Field(default_factory=list)
    semesters: list[Semester] = Field(default_factory=list, max_length=40)


class CalendarEntry(PortalData):
    date: date
    start: time
    end: time
    code: Code
    course: Title
    room: Code


class Calendar(PortalData):
    entries: list[CalendarEntry]


class Tuition(PortalData):
    term: Title
    balance_vnd: Money


class Training(PortalData):
    term: Title | None = None
    score: Annotated[int, Field(ge=0, le=100)] | None = None
    term_number: int | None = None
    current_term: int | None = None
    history: list["TrainingTerm"] = Field(default_factory=list, max_length=40)


class TrainingTerm(PortalData):
    term: Title
    term_number: int
    score: Annotated[int, Field(ge=0, le=100)]


class Curriculum(PortalData):
    program: Title
    required_credits: Count
    current_term: int | None = None
    courses: list["CurriculumCourse"] = Field(default_factory=list, max_length=180)


class CurriculumCourse(PortalData):
    code: Code
    course: Title
    term_number: int
    planned_term: int | None = None
    credits: Count
    prerequisites: list[Code] = Field(default_factory=list)
    unmet_prerequisites: list[Code] = Field(default_factory=list)
    progress: str | None = None
    kind: str | None = None
    classification: str | None = None


class GraduationAssessment(PortalData):
    target_gpa: Annotated[float, Field(ge=0, le=4)]
    remaining_gpa_required: Annotated[float, Field(ge=0)] | None = None


class Graduation(PortalData):
    earned_credits: Count
    required_credits: Count
    requirements: list[Title] = Field(default_factory=list)
    current_term: int | None = None
    standard_terms: int | None = None
    expected_credits: Count | None = None
    overdue_required: list[Title] = Field(default_factory=list)
    official_gpa: Annotated[float, Field(ge=0, le=4)] | None = None
    assessment: GraduationAssessment | None = None


class Announcements(PortalData):
    titles: list[Title]


MODELS = {
    LiveTool.PROFILE: Profile,
    LiveTool.GRADES: Grades,
    LiveTool.SCHEDULE: Calendar,
    LiveTool.EXAMS: Calendar,
    LiveTool.TUITION: Tuition,
    LiveTool.TRAINING: Training,
    LiveTool.CURRICULUM: Curriculum,
    LiveTool.GRADUATION: Graduation,
    LiveTool.ANNOUNCEMENTS: Announcements,
}


CalendarRows = list[CalendarEntry]


@dataclass
class LiveResult:
    source: LiveSource
    summary: str = ""
    table: DataTable | None = None
    analysis_fields: dict[str, Any] = field(default_factory=dict)
    grades_by_code: dict[str, Grade] = field(default_factory=dict)
    exam_entries: CalendarRows = field(default_factory=list)
    term_grades: list[Grade] = field(default_factory=list)
    selected_term: int | None = None
    referenced_course: str | None = None
    record: PortalData | None = None
    calendar_entries: CalendarRows = field(default_factory=list)
    selected_courses: list[SemesterCourse] = field(default_factory=list)


def _table(tool: LiveTool, title: str, columns: list[str], rows: list) -> DataTable:
    return DataTable(tool=tool, title=title, columns=columns, rows=rows[:MAX_ROWS], truncated=len(rows) > MAX_ROWS)


def _selected_entries(entries: CalendarRows, plan: Plan, tool: LiveTool) -> CalendarRows:
    today = datetime.now(ACADEMIC_TZ).date()
    if plan.day:
        entries = [entry for entry in entries if entry.date == plan.day]
    elif plan.week_start:
        entries = [entry for entry in entries if plan.week_start <= entry.date < plan.week_start + timedelta(days=7)]
    else:
        entries = [entry for entry in entries if entry.date >= today]
    if tool == LiveTool.SCHEDULE and plan.period:
        start, end = {"sang": (0, 12), "chieu": (12, 18), "toi": (18, 24)}[plan.period]
        entries = [entry for entry in entries if start <= entry.start.hour < end]
    return sorted(entries, key=lambda entry: (entry.date, entry.start))


def _gpa(rows: list[Grade]) -> Decimal | None:
    credits = sum(row.credits for row in rows)
    if not credits or any(row.grade_point is None for row in rows):
        return None
    return (sum(Decimal(str(row.grade_point)) * row.credits for row in rows)
            / credits).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _semester_result(data: Grades, term: int, compare: bool, result: LiveResult) -> None:
    result.selected_term = term
    periods = [term - 1, term] if compare else [term]
    rows = []
    for number in periods:
        info = next((row for row in data.semesters if row.number == number), None)
        attempts = [grade for grade in data.courses if grade.term_number == number]
        if number == term:
            result.term_grades = attempts
        if info is None or not attempts:
            rows.append([number, "Chưa có bảng điểm kỳ này", "—", "—"])
            continue
        official = []
        for attempt in attempts:
            candidates = [grade for grade in data.courses if grade.code == attempt.code
                          and grade.term_number is not None and grade.term_number <= number]
            official.append(max(candidates, key=lambda grade: grade.score))
        gpa = _gpa(official)
        checked = gpa is not None and info.gpa is not None and gpa == Decimal(str(info.gpa))
        rows.append([number, info.label, f"{gpa:.2f}/4" if checked else "Chưa xác minh", info.earned_credits])
    result.table = _table(LiveTool.GRADES, "Kết quả học kỳ từ API mới nhất",
                          ["Kỳ", "Năm học", "GPA kỳ", "Tín chỉ mới đạt"], rows)
    selected = rows[-1]
    if selected[2] in ("—", "Chưa xác minh"):
        result.summary = f"Học kỳ {term} chưa có GPA đủ dữ kiện để xác minh."
    else:
        result.summary = f"Học kỳ {term}: GPA **{selected[2]}**, **{selected[3]} tín chỉ** mới đạt."
        if result.term_grades:
            count = sum(grade.passed for grade in result.term_grades)
            result.summary += f" Có {count}/{len(result.term_grades)} lần học đạt."
        if compare and rows[0][2] not in ("—", "Chưa xác minh"):
            delta = Decimal(selected[2].split("/")[0]) - Decimal(rows[0][2].split("/")[0])
            trend = "tăng" if delta > 0 else "giảm" if delta < 0 else "không đổi"
            result.summary += f" So với học kỳ {term - 1}, GPA {trend}"
            result.summary += f" {abs(delta):.2f} điểm." if delta else "."


def _historical_grades(data: Grades, plan: Plan, result: LiveResult) -> None:
    if data.current_term is None:
        result.summary = "API chưa cung cấp học kỳ hiện tại để xác định giai đoạn học tập."
        return
    if plan.academic_view == "previous":
        if data.current_term == 1:
            result.summary = "Bạn đang ở kỳ 1 và chưa có dữ liệu học kỳ trước."
            return
        terms = [data.current_term - 1]
    else:
        terms = [number for year in plan.academic_years for number in (2 * year - 1, 2 * year)]
    if plan.academic_view == "year_grades":
        values = []
        for year in plan.academic_years:
            first, second = year * 2 - 1, year * 2
            attempts = [row for row in data.courses if row.term_number in (first, second)]
            official: dict[str, Grade] = {}
            for attempt in attempts:
                candidates = [row for row in data.courses if row.code == attempt.code and row.term_number is not None
                              and row.term_number <= second]
                official[attempt.code] = max(candidates, key=lambda row: row.score)
            gpa = _gpa(list(official.values()))
            values.append((year, gpa))
        result.table = _table(LiveTool.GRADES, "Kết quả từ API theo năm đào tạo",
                              ["Năm đào tạo", "GPA trên các kỳ đã công bố"],
                              [[year, f"{gpa:.2f}/4" if gpa is not None else "Chưa có GPA"] for year, gpa in values])
        result.summary = "; ".join(
            f"Năm {year}: GPA **{gpa:.2f}/4**" if gpa is not None else f"Năm {year}: chưa có GPA chính thức"
            for year, gpa in values
        ) + "."
        if len(values) == 2 and all(gpa is not None for _, gpa in values):
            delta = values[1][1] - values[0][1]
            result.summary += (f" Chênh lệch năm {values[1][0]} so với năm {values[0][0]}: **{delta:+.2f}**."
                               if delta else " GPA hai năm bằng nhau.")
        return
    attempts = [row for row in data.courses if row.term_number in terms]
    period = f"kỳ trước (kỳ {terms[0]})" if plan.academic_view == "previous" else "năm " + ", ".join(map(str, plan.academic_years))
    if not attempts:
        result.summary = f"Chưa có học phần đã công bố kết quả cho {period}."
        return
    result.summary = f"Bảng điểm ghi nhận {len(attempts)} lượt học ở {period}."
    result.table = _table(LiveTool.GRADES, f"Học phần ở {period}", ["Kỳ", "Mã", "Học phần", "TC", "Điểm / 10"],
                          [[g.term_number, g.code, g.course, g.credits, g.score] for g in attempts])


def _term_grade_details(data: Grades, *, previous: bool, result: LiveResult) -> None:
    current = data.current_term
    if current is None or current < 1:
        result.summary = "API chưa cung cấp học kỳ hiện tại để xác định kỳ cần tra cứu."
        return

    term = current - 1 if previous else current
    result.selected_term = term
    if term == 0:
        result.summary = "Bạn đang ở kỳ 1 và chưa có dữ liệu học kỳ trước."
        return

    label = "Kỳ trước" if previous else "Kỳ hiện tại"
    semester = next((item for item in data.semesters if item.number == term), None)
    courses = semester.courses if semester else []
    if not courses:
        courses = [
            SemesterCourse(code=grade.code, course=grade.course, credits=grade.credits, score=grade.score)
            for grade in data.courses if grade.term_number == term
        ]
    if not courses:
        result.summary = f"{label} (kỳ {term}) chưa có dữ liệu bảng điểm."
        return

    if semester and semester.gpa is not None:
        _semester_result(data, term, False, result)
    elif all(course.score is None for course in courses):
        result.summary = f"{label} (kỳ {term}) chưa có điểm tổng kết và GPA chính thức."
    else:
        result.summary = f"{label} (kỳ {term}) chưa có GPA chính thức."

    def cell(mark: float | None) -> float | str:
        return "—" if mark is None else mark

    rows = []
    for course in courses:
        marks = course.components or GradeComponents()
        rows.append([
            course.code, course.course, course.credits,
            cell(marks.attendance), cell(marks.midterm), cell(marks.final), cell(course.score),
        ])
    title = semester.label if semester else f"Kỳ {term}"
    result.table = _table(
        LiveTool.GRADES, f"Bảng điểm · {title}",
        ["Mã HP", "Học phần", "TC", "Chuyên cần", "Giữa kỳ", "Cuối kỳ", "Tổng kết / 10"], rows,
    )


def _semester_comparison(data: Grades, result: LiveResult) -> None:
    published = sorted((term for term in data.semesters if term.gpa is not None), key=lambda term: term.number)
    if not published:
        result.summary = "Chưa có GPA học kỳ chính thức để so sánh."
        return
    result.table = _table(LiveTool.GRADES, "GPA theo học kỳ đã công bố", ["Kỳ", "Năm học", "GPA kỳ"],
                          [[term.number, term.label, f"{term.gpa:.2f}/4"] for term in published])
    first, last = published[0], published[-1]
    if len(published) == 1:
        result.summary = f"Mới có GPA kỳ {first.number} (**{first.gpa:.2f}/4**). Cần thêm kết quả để so sánh."
    else:
        delta = Decimal(str(last.gpa)) - Decimal(str(first.gpa))
        trend = f"tăng {delta:.2f} điểm" if delta > 0 else f"giảm {-delta:.2f} điểm" if delta < 0 else "không đổi"
        result.summary = (f"GPA {trend} từ kỳ {first.number} (**{first.gpa:.2f}/4**) "
                          f"đến kỳ {last.number} (**{last.gpa:.2f}/4**).")


def _resolve_term(plan: Plan, current_term: int | None) -> int | None:
    if plan.term is not None:
        return plan.term
    offset = {"previous": -1, "current": 0, "next": 1}.get(plan.term_reference)
    return current_term + offset if current_term is not None and offset is not None else None


def grade_term(plan: Plan, data: Grades) -> int | None:
    if plan.academic_year and plan.semester_in_year:
        return next((row.number for row in data.semesters
                     if (row.academic_year or "").replace("–", "-") == plan.academic_year
                     and row.semester_in_year == plan.semester_in_year), None)
    return _resolve_term(plan, data.current_term)


def _term_courses(data: Grades, plan: Plan, result: LiveResult) -> None:
    term = grade_term(plan, data)
    result.selected_term = term
    if plan.intent == "course_review" and plan.course_code:
        grade = next((row for row in data.courses if row.code == plan.course_code and row.term_number == term), None) if term is not None else (
            result.grades_by_code.get(plan.course_code)
        )
        result.referenced_course = plan.course_code
        result.summary = (f"**{grade.course}** có điểm **{grade.score:g}/10** và {'đã đạt' if grade.passed else 'chưa đạt'}."
                          if grade else "Cổng chưa có kết quả chính thức của học phần này trong phạm vi được hỏi.")
        return
    if term == 0:
        result.summary = "Bạn đang ở kỳ 1 và chưa có dữ liệu học kỳ trước."
        return
    if term is None and (plan.intent != "course_review" or plan.term_reference or plan.academic_year):
        result.summary = "Bạn muốn xem các môn ở học kỳ nào?"
        return
    semester = next((item for item in data.semesters if item.number == term), None)
    courses = semester.courses if semester else []
    if term is None:
        courses = list(result.grades_by_code.values())
    elif not courses:
        courses = [SemesterCourse(code=g.code, course=g.course, credits=g.credits, score=g.score)
                   for g in data.courses if g.term_number == term]
    if not courses:
        result.summary = (f"Cổng sinh viên chưa có danh sách học phần của kỳ {term}." if term
                          else "Bảng điểm chưa có điểm chính thức để so sánh các môn.")
        return
    if plan.intent == "course_review":
        scored = [g for g in courses if g.score is not None]
        if not scored:
            result.summary = (f"Kỳ {term} chưa công bố điểm để so sánh các môn." if term
                              else "Bảng điểm chưa có điểm chính thức để so sánh các môn.")
            return
        lowest = min(scored, key=lambda g: g.score)
        scope = f"Trong kỳ {term}" if term else "Trong các điểm chính thức trên bảng điểm"
        result.summary = (f"{scope}, **{lowest.course}** có điểm thấp nhất đã công bố "
                          f"({lowest.score:g}/10). Điểm này cho thấy môn đáng xem lại, nhưng chưa xác định được độ khó của môn.")
        result.referenced_course = lowest.code
        return
    period = f"kỳ trước (kỳ {term})" if plan.term_reference == "previous" else f"kỳ {term}"
    result.selected_courses = courses
    result.summary = f"Cổng sinh viên ghi nhận **{len(courses)} học phần** ở {period}."
    pending = sum(g.score is None for g in courses)
    result.analysis_fields = {"term": term, "courses": len(courses), "unpublished": pending}
    if pending:
        result.summary += f" Có {pending} môn chưa công bố điểm tổng kết."
    result.table = _table(LiveTool.GRADES, f"Học phần ở {period}", ["Mã", "Học phần", "Tín chỉ", "Điểm / 10"],
                          [[g.code, g.course, g.credits, g.score if g.score is not None else "Chưa công bố"]
                           for g in courses])


def _project(tool: LiveTool, data: BaseModel, plan: Plan, result: LiveResult) -> None:
    if isinstance(data, Profile):
        if data.current_term and data.year and data.academic_year:
            result.summary = (
                f"Khóa **{data.admission_year or data.cohort}**, năm đào tạo **{data.year}**, "
                f"**kỳ {data.current_term}** toàn chương trình (HK{data.semester_in_year} năm học {data.academic_year})."
            )
            if data.status:
                result.summary += f" Trạng thái: {data.status}."
        if plan.academic_view != "position" or not result.summary:
            result.table = _table(tool, "Hồ sơ", ["Họ tên", "Ngành", "Khóa"],
                                  [[data.display_name, data.program, data.cohort]])
        result.analysis_fields = {"year": data.year, "term": data.current_term}
    elif isinstance(data, Grades):
        courses = [grade for grade in data.courses if not plan.failed_only or not grade.passed]
        gpa_label = f"GPA tích lũy **{data.gpa:.2f}/4**" if data.gpa is not None else "Chưa có GPA tích lũy chính thức"
        result.summary = f"{gpa_label} · **{data.earned_credits} tín chỉ** tích lũy."
        if plan.failed_only:
            result.summary += f" Bảng điểm ghi nhận **{len(courses)} học phần chưa đạt**."
        result.analysis_fields = {
            "gpa": data.gpa, "earned_credits": data.earned_credits,
            "failed_courses": sum(not grade.passed for grade in data.courses),
        }
        for grade in data.courses:
            current = result.grades_by_code.get(grade.code)
            if current is None or grade.score > current.score:
                result.grades_by_code[grade.code] = grade
        if plan.intent in ("term_courses", "course_review"):
            _term_courses(data, plan, result)
        elif plan.academic_view == "semester_grades":
            _semester_comparison(data, result)
        elif plan.intent == "term_grades" and (plan.term is not None or plan.academic_year):
            selected = grade_term(plan, data)
            if selected is None:
                result.summary = "Cổng chưa có dữ liệu điểm cho học kỳ và năm học đã chọn."
            else:
                _semester_result(data, selected, plan.compare_previous, result)
        elif plan.academic_view in ("current_grades", "previous_grades"):
            _term_grade_details(data, previous=plan.academic_view == "previous_grades", result=result)
        elif plan.academic_view in ("previous", "year_courses", "year_grades"):
            _historical_grades(data, plan, result)
        elif plan.term:
            _semester_result(data, plan.term, plan.compare_previous, result)
        elif plan.page and data.semesters:
            result.summary += " Chọn một học kỳ cụ thể để nhận xét hoặc so sánh."
        elif plan.grade_summary_only:
            if not plan.handbook:
                result.summary = gpa_label + "."
                gpa_value = f"{data.gpa:.2f}/4" if data.gpa is not None else "Chưa công bố"
                result.table = _table(tool, "Bảng điểm", ["GPA tích lũy"], [[gpa_value]])
        else:
            result.table = _table(
                tool, "Bảng điểm", ["Mã", "Học phần", "Tín chỉ", "Điểm / 10", "Kết quả"],
                [[g.code, g.course, g.credits, g.score, "Đạt" if g.passed else "Chưa đạt"] for g in courses],
            )
    elif isinstance(data, Calendar):
        entries = _selected_entries(data.entries, plan, tool)
        result.calendar_entries = entries
        label = RESOURCES[tool].label
        selected_date = f" ngày {plan.day:%d/%m/%Y}" if plan.day else ""
        if plan.week_start:
            selected_date = f" từ {plan.week_start:%d/%m} đến {plan.week_start + timedelta(days=6):%d/%m/%Y}"
        period = {"sang": "buổi sáng", "chieu": "buổi chiều", "toi": "buổi tối"}.get(plan.period, "")
        if tool == LiveTool.SCHEDULE and period:
            selected_date += f" ({period})"
        result.summary = (f"{label}{selected_date} · **{len(entries)} mục**." if entries
                          else f"Cổng chưa ghi nhận {label.lower()}{selected_date}.")
        if entries:
            result.table = _table(
                tool, f"{label}{selected_date}", ["Ngày", "Giờ", "Học phần", "Phòng"],
                [[f"{item.date:%d/%m/%Y}", f"{item.start:%H:%M}–{item.end:%H:%M}", item.course, item.room]
                 for item in entries],
            )
        result.analysis_fields = {"entries": len(entries)}
        if tool == LiveTool.EXAMS:
            result.exam_entries = entries
    elif isinstance(data, Tuition):
        formatted = f"{data.balance_vnd:,}".replace(",", ".")
        result.summary = f"Học phí còn phải nộp **{formatted} ₫**."
        result.table = _table(tool, "Học phí", ["Kỳ", "Còn phải nộp (VND)"], [[data.term, data.balance_vnd]])
        result.analysis_fields = {"balance_vnd": data.balance_vnd}
    elif isinstance(data, Training):
        term = _resolve_term(plan, data.current_term)
        if plan.academic_year and plan.semester_in_year:
            term = next((item.term_number for item in data.history
                         if plan.academic_year in item.term.replace("–", "-")
                         and re.search(rf"\bHK\s*{plan.semester_in_year}\b", item.term, re.I)), None)
        result.selected_term = term
        if term is None and (plan.term_reference or plan.academic_year):
            result.summary = "Cổng chưa có dữ liệu để đối chiếu điểm rèn luyện của học kỳ bạn hỏi."
            return
        period = next((item for item in data.history if item.term_number == term), None) if term else data
        if period is None or period.score is None:
            result.summary = f"Chưa có điểm rèn luyện cho học kỳ {term}." if term else "Chưa có điểm rèn luyện đã công bố."
            return
        term_label = f" kỳ {period.term_number}" if period.term_number else ""
        result.summary = f"Điểm rèn luyện{term_label} **{period.score}/100**."
        result.analysis_fields = {"score": period.score, "term_number": period.term_number}
        result.table = _table(tool, "Điểm rèn luyện", ["Kỳ", "Điểm / 100"], [[period.term, period.score]])
    elif isinstance(data, Graduation):
        remaining = max(data.required_credits - data.earned_credits, 0)
        result.summary = f"Đã tích lũy **{data.earned_credits}/{data.required_credits} tín chỉ**, còn **{remaining} tín chỉ** theo dữ liệu cổng."
        result.analysis_fields = {
            "earned_credits": data.earned_credits, "required_credits": data.required_credits,
            "remaining_credits": remaining,
        }
        result.table = _table(tool, "Mục cần hoàn thành theo cổng sinh viên", ["Điều kiện"],
                              [[requirement] for requirement in data.requirements])
        if plan.academic_view in ("progress", "advice") and data.current_term and data.standard_terms:
            after = data.standard_terms - data.current_term
            if after < 0:
                result.summary += " Bạn đã qua tiến độ chuẩn của chương trình và còn điều kiện chưa hoàn thành." if data.requirements else " Bạn đã qua tiến độ chuẩn của chương trình."
            else:
                result.summary += f" Theo kế hoạch chuẩn, còn {after} kỳ sau kỳ hiện tại. Đây là mốc kế hoạch, chưa phải ngày tốt nghiệp dự kiến."
            if data.expected_credits is not None:
                deficit = max(data.expected_credits - data.earned_credits, 0)
                result.summary += (f" Thiếu {deficit} tín chỉ so với kế hoạch đến hết kỳ trước."
                                   if deficit else " Tín chỉ tích lũy đạt mốc của kế hoạch đến hết kỳ trước.")
            if data.overdue_required:
                result.summary += " Ưu tiên xử lý học phần bắt buộc đã qua kỳ kế hoạch: " + ", ".join(data.overdue_required[:6]) + "."
            elif data.official_gpa is None:
                result.summary += " Ưu tiên hoàn thành các môn đang học và theo dõi kết quả kỳ đầu."
            elif after <= 1:
                result.summary += " Kiểm tra minh chứng chuẩn đầu ra, thực tập và đồ án trước đợt xét."
            else:
                result.summary += " Đối chiếu môn tiên quyết và chuẩn đầu ra khi lập kế hoạch kỳ tới."
    elif isinstance(data, Curriculum):
        result.summary = f"Chương trình yêu cầu **{data.required_credits} tín chỉ**."
        result.analysis_fields = {"required_credits": data.required_credits}
        result.table = _table(tool, "Chương trình đào tạo", ["Ngành", "Tín chỉ yêu cầu"],
                              [[data.program, data.required_credits]])
        if plan.academic_view == "future":
            result.table = None
            if data.current_term is None:
                result.summary = "API chưa cung cấp học kỳ hiện tại để xác định năm sau."
            else:
                next_year = (data.current_term + 1) // 2 + 1
                courses = [row for row in data.courses if ((row.planned_term or row.term_number) + 1) // 2 == next_year
                           and row.progress != "passed"]
                result.summary = (f"Kế hoạch chuẩn năm {next_year} có {len(courses)} học phần chưa đạt; "
                                  "đăng ký còn tùy môn tiên quyết và lịch mở lớp." if courses else
                                  f"Chương trình chuẩn chưa ghi nhận môn mới cho năm {next_year}. Học phần còn nợ cần xem riêng.")
                if courses:
                    result.table = _table(tool, f"Dự kiến năm {next_year}",
                        ["Kỳ", "Mã", "Học phần", "TC", "Tiên quyết chưa đạt"],
                        [[row.planned_term or row.term_number, row.code, row.course, row.credits,
                          ", ".join(row.unmet_prerequisites) or "—"] for row in courses])
    elif isinstance(data, Announcements):
        result.table = _table(tool, "Thông báo", ["Tiêu đề"], [[title] for title in data.titles])


def read_live(api: StudentAPI, tool: LiveTool, plan: Plan) -> LiveResult:
    source = LiveSource(tool=tool, label=RESOURCES[tool].label, status="ok")
    result = LiveResult(source)
    try:
        raw, source.retrieved_at = api.read(tool)
        if raw:
            result.record = MODELS[tool].model_validate(raw)
            if not plan.analysis:
                _project(tool, result.record, plan, result)
        else:
            source.status = "empty"
    except PortalError as exc:
        source.status = exc.status
    except ValidationError:
        source.status = "invalid_data"
    return result


def reproject_live(previous: LiveResult, plan: Plan) -> LiveResult:
    result = LiveResult(previous.source, record=previous.record)
    if result.record is not None and not plan.analysis:
        _project(result.source.tool, result.record, plan, result)
    return result
