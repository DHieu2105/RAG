"""Compose local answers from academic results and verified K67 excerpts."""

from dataclasses import dataclass, field
from decimal import Decimal
import re
from typing import TypeVar

from app.agent.academic_reasoning import (
    GRADE_POINTS, IMPROVABLE_GRADES, CourseHistory, academic_letter, course_history, cumulative_basis, exam_priorities, gpa_impact,
    graduation_projection, improvement_plan, official_courses, planning_courses, project_improvement, project_new_courses,
    published_semesters, retake_credit_share, round_gpa, scholarship_evidence,
)
from app.agent.live_data import Curriculum, Grades, Graduation, LiveResult, PortalData, Training, Tuition, grade_term
from app.agent.routing import Plan, fold
from app.rag.from_scratch.pipeline import _prepare_chat_context
from app.rag.from_scratch.policy_sections import Scope, policy_scope, scope_excerpt
from app.routes.chat import get_rag_index
from app.schemas.agent import HandbookTopic, LiveTool
from app.schemas.chat import ChatSource


DATA = TypeVar("DATA", bound=PortalData)
GPA_BASIS = Scope("2.1", 10, frozenset({1}))
GRADE_SCALE = Scope("2.1", 10, frozenset({2}))
RETAKE = Scope("2.1", 9, frozenset({5}))
GRADUATION = Scope("2.1", 15, frozenset({1}))
DIPLOMA = Scope("2.1", 15, frozenset({2}))
HONORS = Scope("2.1", 15, frozenset({3}))
GPA_CLASS = Scope("2.1", 10, frozenset({4}))
SCHOLARSHIP = Scope("2.5", None, frozenset({1}))
TRAINING_CLASS = Scope("2.3", None, frozenset({1}))
WARNING = Scope("2.1", 11, frozenset({1}))
CREDIT_LOAD = Scope("2.1", 7, frozenset({5}))
WARNING_GPA = re.compile(r"duoi ([\d,]+) doi voi hoc ky dau.+?duoi ([\d,]+) doi voi cac hoc ky tiep theo")


@dataclass(frozen=True)
class AcademicAnswer:
    text: str
    sources: list[ChatSource] = field(default_factory=list)
    course_code: str | None = None
    term: int | None = None
    calculated: bool = True
    assumptions: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    next_steps: tuple[str, ...] = ()
    metrics: tuple[tuple[str, float | int | bool | None], ...] = ()


def _record(live: list[LiveResult], tool: LiveTool, model: type[DATA]) -> DATA | None:
    return next((item.payload for item in live if item.source.tool == tool
                 and item.source.status == "ok" and isinstance(item.payload, model)), None)


def _number(value: Decimal | float | int, places: int = 2) -> str:
    return f"{value:.{places}f}".replace(".", ",")


def _name(value: str) -> str:
    return re.sub(r"[*\[\]\x60<>]", "", " ".join(value.split()))


def _priority_steps(curriculum: Curriculum, grades: Grades, term: int, *, on_time: bool = False) -> tuple[str, ...]:
    courses = planning_courses(curriculum, term, grades)
    names = {row.code: _name(row.course) for row in curriculum.courses}
    active = {row.code for semester in grades.semesters if semester.number == grades.current_term for row in semester.courses}
    failed = {row.code for row in course_history(grades).failed}
    blockers = {code for course in courses for code in course.unmet_prerequisites}
    steps = []
    if retry := [row for row in courses if row.code in failed and row.code not in active]:
        retry.sort(key=lambda row: row.code not in blockers)
        steps.append("Kiểm tra lịch mở lớp để học lại " + ", ".join(_name(row.course) for row in retry) + ".")
    if in_progress := [names[code] for code in sorted(blockers & active) if code in names]:
        steps.append("Dồn sức hoàn thành các môn tiên quyết đang học " + ", ".join(in_progress) + ".")
    if on_time and (mandatory := [row.course for row in courses if row.code in active - blockers and row.kind == "required"]):
        steps.append("Hoàn thành các học phần bắt buộc đang học " + ", ".join(map(_name, mandatory)) + ".")
    if blocked := [row for row in courses if row.unmet_prerequisites and row.code not in active]:
        steps.append("Kiểm tra các học phần đang vướng tiên quyết " + "; ".join(
            f"{_name(row.course)} (cần {', '.join(names.get(code, code) for code in row.unmet_prerequisites)})"
            for row in blocked) + ".")
    if ready := [row for row in courses if not row.unmet_prerequisites and row.code not in active and row.code not in failed]:
        ready.sort(key=lambda row: row.kind != "required")
        steps.append(f"Đối chiếu đợt đăng ký kỳ {term} để xếp các môn đến hạn như " + ", ".join(
            f"{_name(row.course)} ({row.credits} tín chỉ)" for row in ready[:5]) + ".")
    return tuple(steps)


def _reference(scope: Scope, contains: str = "") -> list[ChatSource]:
    try:
        chunks, _, _ = get_rag_index()
    except (OSError, ValueError):
        return []
    candidates = [chunk for chunk in chunks if scope.matches(chunk)
                  and (not contains or contains in fold(chunk["text"]))]
    prepared = _prepare_chat_context(candidates, chunks)
    sources = []
    for chunk in prepared:
        excerpt = scope_excerpt(chunk, scope)
        if excerpt:
            sources.append(ChatSource(
                part=scope.part, chapter=chunk.get("chapter"), article=scope.article,
                part_title=chunk.get("part_title"), chapter_title=chunk.get("chapter_title"),
                article_title=chunk.get("article_title"),
                clauses=sorted(scope.clauses.intersection(chunk["clauses"])),
                page_start=chunk.get("page_start"), page_end=chunk.get("page_end"),
                evidence=[excerpt],
            ))
    return sources


def _evidence(sources: list[ChatSource]) -> str:
    return fold(" ".join(text for source in sources for text in source.evidence))


def grade_scale_reference(letter: str) -> list[ChatSource]:
    sources = _reference(GRADE_SCALE)
    match = re.search(rf"(?<!\w){re.escape(letter.lower())}\s+quy doi thanh\s+(\d(?:[,.]\d)?)",
                      _evidence(sources))
    return sources if match and Decimal(match[1].replace(",", ".")) == GRADE_POINTS[letter] else []


def diploma_reference() -> list[ChatSource]:
    sources = _reference(DIPLOMA)
    return sources if re.search(r"\b0?3 thang\b", _evidence(sources)) else []


def graduation_class_reference() -> list[ChatSource]:
    return _reference(GPA_CLASS)


def _honors_credit_assessment(grades: Grades, curriculum: Curriculum | None) -> AcademicAnswer | None:
    sources = _reference(HONORS)
    if not sources or not (threshold := re.search(r"vuot qua (\d+)\s*%", _evidence(sources))):
        return None
    cutoff = int(threshold[1])
    policy = (f"Điều 15 khoản 3 giảm một mức đối với hạng Giỏi hoặc Xuất sắc khi khối lượng phải học lại vượt {cutoff}% "
              "tổng tín chỉ chương trình hoặc khi sinh viên từng bị kỷ luật từ mức Cảnh cáo.")
    if not curriculum or not (share := retake_credit_share(grades, curriculum.required_credits)):
        return AcademicAnswer(policy, sources, calculated=False,
                              missing=("Cần tổng số tín chỉ chương trình để đối chiếu tỷ lệ học lại của bạn.",))
    count, credits, percentage = share
    relation = "vượt" if percentage > cutoff else "không vượt"
    conclusion = ("Nếu đạt hạng Giỏi hoặc Xuất sắc, bạn thuộc diện giảm một mức theo tiêu chí tín chỉ học lại. " if percentage > cutoff else
                  "Tỷ lệ tín chỉ học lại của bạn chưa chạm điều kiện giảm hạng theo tiêu chí này. ")
    text = (conclusion + f"Bảng điểm ghi nhận **{count} học phần từng phải học lại**, tổng cộng **{credits}/{curriculum.required_credits} tín chỉ** "
            f"(**{_number(percentage)}%**), {relation} ngưỡng {cutoff}% kể cả các môn đã trả nợ. " + policy)
    return AcademicAnswer(text, sources, metrics=(("retake_credits", credits), ("program_credits", curriculum.required_credits),
                                                  ("retake_percent", float(percentage))))


def _gpa_trend(plan: Plan, data: Grades) -> AcademicAnswer:
    terms = published_semesters(data)
    current = f"GPA tích lũy của bạn là **{_number(data.gpa)}/4**." if data.gpa is not None else "Chưa có GPA tích lũy."
    if not terms:
        return AcademicAnswer(current + " Chưa có GPA học kỳ để nhận xét xu hướng.", calculated=False)
    if len(terms) == 1:
        only = terms[0]
        return AcademicAnswer(f"{current} Hiện chỉ có GPA kỳ {only.number} là **{_number(only.gpa)}/4**.",
                              missing=("Cần thêm kết quả học kỳ để nhận xét xu hướng.",))
    first, latest = terms[0], terms[-1]
    delta = round_gpa(Decimal(str(latest.gpa)) - Decimal(str(first.gpa)))
    trend = (f"GPA học kỳ {'tăng' if delta > 0 else 'giảm'} **{_number(abs(delta))} điểm** "
             f"từ kỳ {first.number} đến kỳ {latest.number}." if delta else
             f"GPA kỳ {first.number} và kỳ {latest.number} bằng nhau.")
    prior = terms[-2]
    latest_detail = f"Kỳ gần nhất đã công bố đạt **{_number(latest.gpa)}/4**, so với {_number(prior.gpa)}/4 ở kỳ {prior.number}."
    progression = " → ".join(f"{_number(term.gpa)} (kỳ {term.number}, {term.earned_credits} tín chỉ đạt)" for term in terms)
    history = course_history(data)
    best = max(terms, key=lambda term: term.gpa)
    answer = (f"{trend} {latest_detail} {current} Bạn đã tích lũy **{data.earned_credits} tín chỉ**.\n\n"
              f"**Các kỳ đã công bố** · {progression}.\n\n"
              f"**Điểm mạnh** · Kỳ {best.number} có GPA cao nhất ({_number(best.gpa)}/4). "
              f"{_history_text(history)}\n\n**Điểm cần chú ý** · {_weakness(data).text}")
    return AcademicAnswer(answer)


def _history_text(history: CourseHistory) -> str:
    sections = []
    for rows, label in ((history.recovered, "Đã trả nợ"), (history.failed, "Vẫn chưa đạt"),
                        (history.improved, "Đã nâng điểm sau khi qua môn")):
        if rows:
            sections.append(f"**{label}** · " + ", ".join(
                f"{_name(row.course)} (kỳ {row.term_number})" if row.term_number else _name(row.course) for row in rows
            ) + ".")
    return " ".join(sections) or "Bảng điểm hiện chưa ghi nhận lần trượt hoặc lần cải thiện thành công."


def _weakness(data: Grades) -> AcademicAnswer:
    history = course_history(data)
    if history.failed:
        first = max(history.failed, key=lambda row: (row.credits, -row.score))
        return AcademicAnswer(f"Ưu tiên xử lý **{_name(first.course)}** ({first.credits} tín chỉ, {_number(first.score)}/10). "
                              "Đây là học phần chưa đạt, nên ảnh hưởng trực tiếp đến tiến độ tích lũy.",
                              course_code=first.code, calculated=False)
    basis = cumulative_basis(data)
    affected = gpa_impact(basis) if basis else []
    if affected:
        row = affected[0].grade
        return AcademicAnswer(f"**{_name(row.course)}** kéo GPA tích lũy xuống nhiều nhất theo trọng số tín chỉ "
                              f"({row.credits} tín chỉ, {_number(row.grade_point)}/4). Đây là môn nên xem xét trước nếu mục tiêu là nâng GPA.",
                              course_code=row.code, metrics=(("weighted_deficit", float(affected[0].deficit_points)),))
    return AcademicAnswer("Chưa đủ điểm chính thức để xác định học phần cần ưu tiên.", calculated=False)


def _term_components(plan: Plan, grades: Grades) -> AcademicAnswer | None:
    if not re.search(r"\b(?:diem|chuyen can|giua ky|cuoi ky|tong ket)\b", fold(plan.query)):
        return None
    term = grade_term(plan, grades)
    semester = next((row for row in grades.semesters if row.number == term), None)
    if not semester or not semester.courses:
        return None
    lines = []
    for row in semester.courses:
        components = row.components
        scores = [(label, getattr(components, key)) for key, label in
                  (("attendance", "chuyên cần"), ("midterm", "giữa kỳ"), ("final", "cuối kỳ"))] if components else []
        marks = ", ".join(f"{label} {_number(score)}" for label, score in scores if score is not None)
        total = f"tổng kết {_number(row.score)}" if row.score is not None else "tổng kết chưa công bố"
        lines.append(f"- **{_name(row.course)}** ({row.credits} tín chỉ) · {marks or 'chưa có điểm thành phần'} · {total}.")
    return AcademicAnswer(f"**Kỳ {term}** · Cổng ghi nhận {len(lines)} học phần.\n\n" + "\n".join(lines), term=term, calculated=False)


def _failure_scenario(plan: Plan, grades: Grades, curriculum: Curriculum | None) -> AcademicAnswer:
    term = grade_term(plan, grades) or grades.current_term
    semester = next((row for row in grades.semesters if row.number == term), None)
    sources = (_reference(GPA_BASIS) + _reference(RETAKE) + _reference(WARNING)
               + _reference(CREDIT_LOAD) + _reference(HONORS))
    count = plan.assumptions.failure_count if plan.assumptions else None
    if not sources:
        return AcademicAnswer("Chưa xác minh được quy chế để đánh giá tình huống này.", term=term, calculated=False)
    term_summary = ""
    if semester:
        registered = sum(row.credits for row in semester.courses)
        term_summary = f"Kỳ {term} có {registered} tín chỉ trong danh sách học phần. " if registered else ""
        if semester.gpa is None:
            term_summary += "GPA kỳ này chưa công bố. "
    baseline = f"GPA tích lũy hiện là **{_number(grades.gpa)}/4**. " if grades.gpa is not None else ""
    unresolved = course_history(grades).failed
    pending = f"Cổng đã ghi nhận {len(unresolved)} học phần chưa đạt trước giả định này. " if unresolved else ""
    impact = (
        f"Nếu trượt {count or 'các'} môn trong giả định, tín chỉ của các môn đó chưa được tích lũy. "
        "Điểm F làm giảm GPA học kỳ theo trọng số tín chỉ. GPA tích lũy theo Điều 10 tính trên các học phần đã đạt, "
        "nên việc trượt còn ảnh hưởng đến nhịp tích lũy tín chỉ và kế hoạch học lại. "
        "Nếu môn chưa đạt là bắt buộc hoặc là tiên quyết, việc học lại có thể dời các môn sau. "
        "Trường xét cảnh báo theo GPA học kỳ và quy định về khối lượng đăng ký, nên cần chờ đủ điểm để xác định kết quả xét. "
        "Với hạng Giỏi hoặc Xuất sắc, cần đối chiếu tổng tín chỉ phải học lại với ngưỡng vượt 5% chương trình."
    )
    if curriculum:
        impact += f" Chương trình của bạn yêu cầu {curriculum.required_credits} tín chỉ."
    if term and (rule := WARNING_GPA.search(_evidence(sources))):
        cutoff = rule[1] if term == 1 else rule[2]
        impact += f" Với kỳ {term}, ngưỡng để đối chiếu GPA cảnh báo là **dưới {cutoff}/4**."
    return AcademicAnswer(term_summary + baseline + pending + impact, sources, term=term,
                          missing=("Bạn cho mình tên hoặc số tín chỉ của các môn giả định trượt, cùng điểm dự kiến các môn còn lại để tính GPA học kỳ.",),
                          metrics=(("hypothetical_failed_courses", count),))


def _gpa_analysis(plan: Plan, data: Grades, curriculum: Curriculum | None = None) -> AcademicAnswer:
    if plan.intent == "grade_analysis":
        return _gpa_trend(plan, data)
    sources = _reference(GPA_BASIS)
    basis = cumulative_basis(data)
    if not basis or not sources or "trong so" not in _evidence(sources):
        return AcademicAnswer("Mình chưa đối chiếu được số tín chỉ dùng để tính GPA với điểm chính thức, nên chưa thể tính kết quả đáng tin cậy.", calculated=False)
    if plan.intent == "gpa_impact":
        affected = gpa_impact(basis)
        if not affected:
            return AcademicAnswer("Các môn được tính vào GPA chưa có môn nào thấp hơn mức GPA tích lũy hiện tại.", sources)
        first = affected[0]
        grade = first.grade
        answer = (f"**{_name(grade.course)}** ảnh hưởng nhiều nhất trong số các môn dùng để tính GPA. "
                  f"Điểm môn này là **{_number(grade.grade_point)}/4**, thấp hơn GPA tích lũy **{_number(basis.gpa)}/4**. "
                  f"Nhân mức chênh lệch với **{grade.credits} tín chỉ** cho ra {_number(first.deficit_points)} điểm có trọng số.")
        improvement_policy = _reference(RETAKE) if academic_letter(grade) in IMPROVABLE_GRADES else []
        steps = ("Nếu muốn nâng GPA, đây là môn đáng xem xét cải thiện theo quy định và lịch mở lớp.",) if improvement_policy else ()
        sources += improvement_policy
        return AcademicAnswer(answer, sources, grade.code, next_steps=steps,
                              metrics=(("course_grade_point", grade.grade_point), ("course_credits", grade.credits),
                                       ("cumulative_gpa", float(basis.gpa)), ("weighted_deficit", float(first.deficit_points))))
    assumed = plan.assumptions
    credits = assumed.new_credits if assumed else None
    letter = assumed.grade_letter if assumed else None
    scale = grade_scale_reference(letter) if letter else []
    planned_term = None
    if not credits and curriculum and data.current_term and curriculum.current_term == data.current_term:
        term = data.current_term + 1
        planned = [course for course in curriculum.courses if (course.planned_term or course.term_number) == term
                   and course.progress != "passed"]
        attempted = {row.code for row in data.courses} | {row.code for s in data.semesters for row in s.courses}
        if planned and not any(course.code in attempted for course in planned):
            credits = sum(course.credits for course in planned)
            planned_term = term
    if not credits or not letter:
        known = f" Điểm **{letter} = {_number(GRADE_POINTS[letter])}/4** theo sổ tay." if scale else ""
        missing = "số tín chỉ mới dùng để tính GPA" if letter else "điểm dự kiến và số tín chỉ của từng học phần"
        return AcademicAnswer(
            f"Cổng ghi nhận **{_number(basis.weighted_points)} điểm có trọng số trên {basis.credits} tín chỉ**.{known}",
            [*sources, *scale], calculated=False,
            missing=(f"Bạn cho mình {missing} và cho biết có môn nào là học lại hoặc cải thiện nhé.",
                     "Với môn mới đạt yêu cầu, mình cộng điểm hệ 4 nhân tín chỉ vào tổng điểm rồi chia cho tổng tín chỉ mới."),
            metrics=(("gpa_credits", basis.credits), ("weighted_points", float(basis.weighted_points))),
        )
    projection = project_new_courses(basis, credits, letter) if scale else None
    if not projection:
        return AcademicAnswer("Mình cần xác nhận các học phần giả định đều đạt và được đưa vào GPA tích lũy trước khi tính.", [*sources, *scale], calculated=False)
    assumption = (
        f"Mình dùng {credits} tín chỉ trong kế hoạch kỳ {planned_term} của cổng. Kết quả lấy GPA hiện tại làm mốc "
        "và giả định bạn đăng ký đúng kế hoạch, các môn đều học lần đầu và đều tính GPA."
        if planned_term else "Nếu có môn học lại hoặc cải thiện, cần tính theo điểm chính thức của cùng học phần."
    )
    return AcademicAnswer(
        f"Nếu **{credits} tín chỉ mới** đều đạt **{letter}** và đều được tính vào GPA, "
        f"GPA tích lũy dự kiến là **{_number(projection.gpa, 3)}/4**. "
        f"Mình lấy {_number(projection.weighted_points)} điểm có trọng số chia cho {projection.credits} tín chỉ.",
        [*sources, *scale],
        assumptions=(assumption,),
        metrics=(("new_credits", credits), ("gpa_credits", projection.credits),
                 ("weighted_points", float(projection.weighted_points)),
                 ("projected_gpa", float(f"{projection.gpa:.3f}"))),
    )


def _improvement(plan: Plan, data: Grades) -> AcademicAnswer:
    sources = _reference(RETAKE)
    if not sources:
        return AcademicAnswer("Mình chưa xác minh được quy định học lại và cải thiện trong sổ tay.", calculated=False)
    options = improvement_plan(data)
    if plan.intent == "improvement_options":
        if not options.eligible:
            return AcademicAnswer("Điểm chính thức hiện chưa có học phần đã đạt trong nhóm D, D+, C và C+.", sources)
        rows = [f"- **{_name(row.course)}** · {academic_letter(row)} · {row.credits} tín chỉ"
                for row in options.eligible]
        return AcademicAnswer("Các học phần đã đạt có điểm chính thức thuộc nhóm **D, D+, C và C+**. "
                              "Danh sách xếp theo dư địa tăng GPA nếu cùng nâng lên A. "
                              "Các môn chưa đạt xử lý theo diện học lại.\n\n" + "\n".join(rows), sources)
    official = official_courses(data)
    course_code = plan.course_code or next((row.code for row in official.values()
                                            if re.search(rf"\b{re.escape(fold(row.course))}\b", fold(plan.query))), None)
    if course_code:
        course = official.get(course_code.upper())
        if course is None:
            return AcademicAnswer(f"Mình chưa thấy điểm chính thức của **{course_code}** trên cổng.", sources, calculated=False)
        label = academic_letter(course)
        if not course.passed:
            return AcademicAnswer(
                f"**{_name(course.course)}** đang chưa đạt. Bạn cần kiểm tra phương án học lại và ngoại lệ "
                "của học phần theo Điều 9, khoản 5.", sources, course.code,
            )
        if label not in IMPROVABLE_GRADES:
            return AcademicAnswer(
                f"Điểm chính thức của **{_name(course.course)}** là **{label or _number(course.score)}**. "
                "Nhóm điểm được đăng ký cải thiện trong Điều 9 khoản 5 là D, D+, C và C+.",
                sources, course.code,
            )
        answer = (f"**{_name(course.course)}** ({label}, {course.credits} tín chỉ) thuộc nhóm "
                  "có thể đăng ký cải thiện. Điểm cao nhất của các lần học là điểm chính thức.")
        letter = plan.assumptions.grade_letter if plan.assumptions else None
        metrics = (("course_credits", course.credits), ("course_grade_point", course.grade_point))
        if letter:
            basis = cumulative_basis(data)
            scale = grade_scale_reference(letter)
            projection = project_improvement(basis, course, letter) if basis and scale else None
            if projection:
                answer += (f" Nếu đạt **{letter}**, GPA tích lũy dự kiến là **{_number(projection.gpa, 3)}/4**. "
                           f"Mẫu số giữ nguyên {projection.credits} tín chỉ vì đây là cùng học phần.")
                sources += _reference(GPA_BASIS) + scale
                metrics += (("gpa_credits", projection.credits), ("projected_gpa", float(f"{projection.gpa:.3f}")))
            else:
                answer += " Chưa đủ dữ kiện đã xác minh để tính GPA sau cải thiện."
        elif re.search(r"\b(?:neu|thi sao|gpa)\b", fold(plan.query)) and (basis := cumulative_basis(data)):
            scale = grade_scale_reference("A")
            projection = project_improvement(basis, course, "A") if scale else None
            if projection:
                answer += (f" Ví dụ nếu đạt **A**, GPA tích lũy dự kiến là **{_number(projection.gpa, 3)}/4**. "
                           f"Mẫu số vẫn là {projection.credits} tín chỉ vì đây là cùng học phần.")
                sources += _reference(GPA_BASIS) + scale
                metrics += (("gpa_credits", projection.credits), ("projected_gpa", float(f"{projection.gpa:.3f}")))
        return AcademicAnswer(answer, sources, course.code, metrics=metrics)
    lines = []
    if options.failed:
        item = options.failed[0]
        lines.append(f"Ưu tiên **{_name(item.course)}** để học lại. Môn này chưa đạt ({_number(item.score)}/10).")
    candidate = options.eligible[0] if options.eligible else None
    if candidate:
        lines.append(
            f"Cân nhắc cải thiện **{_name(candidate.course)}** ({academic_letter(candidate)}, {candidate.credits} tín chỉ). "
            "Môn này có dư địa tăng điểm có trọng số lớn nhất trong nhóm D đến C+ theo điểm chính thức hiện tại."
        )
    if not lines:
        lines.append("Bảng điểm hiện tại chưa có môn chưa đạt hoặc môn thuộc nhóm D đến C+ để đề xuất.")
    steps = ("Khi chọn môn đăng ký, hãy đối chiếu lịch mở lớp và các học phần bắt buộc trước.",) if options.failed or candidate else ()
    metrics = ()
    if candidate:
        metrics = (("course_credits", candidate.credits), ("course_grade_point", candidate.grade_point))
        if re.search(r"\b(?:gpa|diem trung binh)\b", fold(plan.query)) and (basis := cumulative_basis(data)):
            projected = []
            for letter in ("B+", "A"):
                scale = grade_scale_reference(letter)
                projection = project_improvement(basis, candidate, letter) if scale else None
                if projection:
                    projected.append(f"{letter} → **{_number(projection.gpa, 3)}/4**")
                    metrics += ((f"projected_gpa_{letter}", float(f"{projection.gpa:.3f}")),)
                    sources.extend(source for source in scale if source not in sources)
            if projected:
                sources += _reference(GPA_BASIS)
                metrics += (("gpa_credits", basis.credits),)
                lines.append("Nếu chỉ cải thiện môn này, GPA dự kiến là "
                             + " hoặc ".join(projected) + f". Mẫu số vẫn là {basis.credits} tín chỉ.")
    return AcademicAnswer(" ".join(lines), sources, candidate.code if candidate else None,
                          next_steps=steps, metrics=metrics)


def _scholarship(plan: Plan, grades: Grades, training: Training | None) -> AcademicAnswer:
    term = grade_term(plan, grades)
    implicit_term = term is None and not (plan.academic_year or plan.term_reference)
    if implicit_term:
        completed = published_semesters(grades)
        term = completed[-1].number if completed else None
    observed = scholarship_evidence(grades, training, term)
    policy = _reference(SCHOLARSHIP)
    category = _reference(GPA_CLASS)
    training_policy = _reference(TRAINING_CLASS, "ket qua ren luyen duoc phan loai")
    if not policy:
        return AcademicAnswer("Chưa có căn cứ sổ tay đã xác minh để đánh giá học bổng.", calculated=False)
    if not term or term < 1:
        known = []
        if grades.gpa is not None:
            known.append(f"GPA tích lũy **{grades.gpa:.2f}/4**")
        if training and training.score is not None:
            known.append(f"điểm rèn luyện gần nhất **{training.score}/100**")
        summary = "Cổng đang có " + " và ".join(known) + ". " if known else ""
        return AcademicAnswer(
            summary + "Bạn muốn xét học bổng ở học kỳ nào? Mình cần GPA và rèn luyện của đúng kỳ xét trước khi kết luận.", policy,
            calculated=False,
        )
    semester, score = observed.semester, observed.training_score
    labels = []
    if semester and semester.gpa is not None:
        labels.append(f"GPA học kỳ **{_number(semester.gpa)}/4**")
    if score is not None:
        labels.append(f"rèn luyện **{score}/100**")
    answer = f"**Kỳ {term}** " + ("ghi nhận " + " và ".join(labels) + "." if labels
                                else "chưa có GPA và điểm rèn luyện đã công bố.")
    if implicit_term and grades.current_term and term != grades.current_term:
        answer = (f"Mình dùng kỳ {term}, kỳ gần nhất đã công bố kết quả, để đối chiếu. "
                  f"Kỳ {grades.current_term} là kỳ hiện tại. " + answer)
    if semester and semester.gpa is not None and score is not None and category and training_policy:
        meets = semester.gpa >= 2.5 and score >= 70
        answer += (" Hai chỉ số này đạt mức Khá trở lên." if meets
                   else " Kết quả hiện tại chưa đạt mức Khá trở lên ở cả hai chỉ số.")
    if observed.first_attempt_credits is not None:
        answer += (f" Cổng ghi nhận **{observed.first_attempt_credits} tín chỉ đăng ký lần đầu**, "
                   "cần đối chiếu phần ngoại ngữ tăng cường trước khi chốt số đủ điều kiện.")
    missing = ("Chưa thể xác nhận được cấp học bổng. Trong kỳ xét, bạn cần ít nhất 15 tín chỉ lần đầu "
               "(trừ ngoại ngữ tăng cường), điểm học kỳ và rèn luyện từ Khá, đạt ít nhất 5,0 cho các học phần "
               "tính lần đầu và học phần điều kiện, không bị kỷ luật từ Khiển trách. Việc cấp còn trong phạm vi quỹ.")
    has_both = bool(semester and semester.gpa is not None and score is not None)
    return AcademicAnswer(answer, policy + (category + training_policy if has_both and category and training_policy else []),
                          term=term, missing=(missing,),
                          metrics=(("review_term", term), ("term_gpa", semester.gpa if semester else None),
                                   ("training_score", score), ("first_attempt_credits", observed.first_attempt_credits),
                                   ("eligibility_confirmed", False)))


def _graduation(plan: Plan, data: Graduation, grades: Grades | None, curriculum: Curriculum | None) -> AcademicAnswer:
    sources = diploma_reference() if plan.intent == "diploma" else _reference(GRADUATION)
    if not sources:
        return AcademicAnswer("Mình chưa xác minh được điều khoản cần áp dụng tại thời điểm này.", calculated=False)
    remaining = max(0, data.required_credits - data.earned_credits)
    if plan.intent == "diploma":
        return AcademicAnswer(
            "Sổ tay quy định cấp bằng trong **03 tháng** kể từ khi bạn đáp ứng đủ điều kiện tốt nghiệp "
            f"và hoàn thành nghĩa vụ với trường. Cổng hiện ghi còn **{remaining} tín chỉ**. "
            "Chưa có ngày đủ điều kiện hoặc quyết định xét để xác định ngày bạn nhận bằng.", sources,
        )
    official_gpa = data.official_gpa if data.official_gpa is not None else grades.gpa if grades else None
    answer = (f"Bạn đã tích lũy **{data.earned_credits}/{data.required_credits} tín chỉ**, còn **{remaining} tín chỉ**."
              + (f" GPA tích lũy đang là **{_number(official_gpa)}/4**." if official_gpa is not None else ""))
    target_class = plan.assumptions.target_class if plan.assumptions else None
    target_gpa = plan.assumptions.target_gpa if plan.assumptions else None
    goal = plan.assumptions.goal if plan.assumptions else None
    basis = cumulative_basis(grades) if grades else None
    metrics = [("earned_credits", data.earned_credits), ("required_credits", data.required_credits),
               ("remaining_credits", remaining), ("cumulative_gpa", official_gpa)]
    if target_class or target_gpa is not None:
        classification, reduction = graduation_class_reference(), _reference(HONORS)
        if target_gpa is not None or (classification and reduction):
            target = Decimal(str(target_gpa)) if target_gpa is not None else Decimal("3.2" if target_class == "good" else "3.6")
            projection = graduation_projection(data, target, basis)
            label = "Giỏi" if target_class == "good" else "Xuất sắc"
            answer += (f" Mục tiêu của bạn là **{_number(target)}/4**." if target_gpa is not None
                       else f" Mốc điểm bắt đầu của loại **{label}** là **{_number(target)}/4**.")
            metrics.append(("target_gpa", float(target)))
            if projection.required_mean is not None:
                metrics.append(("required_remaining_mean", float(f"{projection.required_mean:.3f}")))
                if projection.required_mean > 4:
                    answer += (f" Để chạm mốc chỉ bằng {remaining} tín chỉ còn lại sẽ cần "
                               f"**{_number(projection.required_mean, 3)}/4**, vượt thang 4.")
                else:
                    answer += (f" Nếu {remaining} tín chỉ còn lại đều được tính vào GPA và điểm cũ giữ nguyên, "
                               f"bạn cần trung bình khoảng **{_number(projection.required_mean, 3)}/4** trên số tín chỉ đó.")
            elif remaining:
                answer += " Chưa đối chiếu được mẫu số GPA để tính mức cần đạt ở phần còn lại."
            if reduction:
                answer += (" Hạng Giỏi hoặc Xuất sắc giảm một mức nếu tín chỉ phải học lại **vượt 5%** "
                           "chương trình hoặc đã bị kỷ luật từ Cảnh cáo.")
            sources += [*classification, *reduction]
            if basis and remaining and projection.required_mean is not None:
                scenarios = []
                for letter in ("B", "B+", "A"):
                    scale = grade_scale_reference(letter)
                    result = project_new_courses(basis, remaining, letter) if scale else None
                    if result:
                        sources.extend(source for source in scale if source not in sources)
                        metrics.append((f"projection_{letter}", float(f"{result.gpa:.3f}")))
                        scenarios.append(f"{letter} → **{_number(result.gpa, 3)}/4**")
                if scenarios:
                    answer += "\n\n**Nếu tín chỉ còn lại đều tính GPA** · " + ", ".join(scenarios) + "."
    elif remaining or data.requirements:
        answer += (" Bạn còn điều kiện cần hoàn thành. Điều 15 yêu cầu đủ học phần, tín chỉ, chuẩn đầu ra, "
                   "GPA tích lũy ít nhất 2,0/4 và kiểm tra tình trạng pháp lý, kỷ luật tại thời điểm xét.")
    else:
        answer += " Cần xác nhận chuẩn đầu ra, tình trạng pháp lý và kỷ luật tại thời điểm xét trước khi kết luận."
    if goal == "on_time" and data.standard_terms:
        answer += f" Mục tiêu là hoàn thành đúng tiến độ chương trình **{data.standard_terms} kỳ**."
        metrics.append(("standard_terms", data.standard_terms))
    names = {row.code: _name(row.course) for row in curriculum.courses} if curriculum else {}
    if data.requirements:
        extras = [item for item in data.requirements if not item.startswith("Hoàn thành " + str(remaining) + " tín chỉ")]
        if extras:
            titles = (re.sub(r"\b[A-Z]{2,8}-?\d{2,6}[A-Z]?\b", lambda match: names.get(match[0], match[0]), _name(item))
                      for item in extras[:4])
            answer += "\n\n**Việc còn lại trên cổng**\n" + "\n".join(f"- {title}" for title in titles)
    if curriculum and grades:
        options = improvement_plan(grades)
        actions = _priority_steps(curriculum, grades, (data.current_term or curriculum.current_term or 1) + 1,
                                  on_time=goal == "on_time")
        if goal == "on_time":
            actions += ("Chỉ xếp môn cải thiện vào chỗ trống sau khi đã bố trí học phần bắt buộc và các tiên quyết.",)
        elif options.eligible:
            course = options.eligible[0]
            retry = project_improvement(basis, course, "A") if basis else None
            if retry and (scale := grade_scale_reference("A")) and (retake := _reference(RETAKE)):
                sources += [source for source in [*scale, *retake] if source not in sources]
                actions += (f"Nếu có chỗ trong thời khóa biểu, cải thiện **{_name(course.course)}** lên A đưa GPA hiện tại lên "
                            f"khoảng {_number(retry.gpa, 3)}/4, tính riêng lần cải thiện.",)
                metrics.append(("standalone_improvement_projection", float(f"{retry.gpa:.3f}")))
        if actions:
            answer += "\n\n**Thứ tự ưu tiên**\n" + "\n".join(f"- {action}" for action in actions)
    return AcademicAnswer(answer, sources, metrics=tuple(metrics))


def _exam_answer(plan: Plan, live: list[LiveResult], grades: Grades | None) -> AcademicAnswer | None:
    exams = next((item for item in live if item.source.tool == LiveTool.EXAMS and item.source.status == "ok"), None)
    if exams is None:
        return None
    ranked = exam_priorities(exams.exam_entries, grades)
    if not ranked:
        return AcademicAnswer("Cổng chưa có lịch thi sắp tới để lập thứ tự ôn tập.", calculated=False)
    first = ranked[0]
    text = f"Ưu tiên **{_name(first.exam.course)}**, thi ngày **{first.exam.date:%d/%m/%Y}**."
    missing = ()
    current = next((semester for semester in grades.semesters if semester.number == grades.current_term), None) if grades else None
    component_query = "diem thanh phan" in fold(plan.query)
    if component_query:
        exam_codes = {entry.code for entry in exams.exam_entries}
        selected = current.courses if current else []
        published = [course for course in selected if course.code in exam_codes and course.components
                     and any(score is not None for score in course.components.model_dump().values())]
        text += " Lý do là lịch thi gần."
        if published:
            text += " Các môn đang có điểm thành phần trong kỳ gồm " + ", ".join(
                _name(course.course) for course in published[:6]
            ) + "."
        else:
            missing = ("Cổng chưa ghi nhận điểm thành phần của các môn sắp thi trong kỳ này.",)
    elif first.official_grade:
        text += (f" Điểm chính thức đang là {_number(first.official_grade.score)}/10. "
                 "Môn này có lịch thi gần và đã có điểm để đối chiếu khi chia thời gian ôn.")
    else:
        text += " Lý do là lịch thi gần."
        missing = ("Mình chưa thấy điểm chính thức của môn này để xác định phần nào cần ôn thêm.",)
    if len(ranked) > 1:
        text += " Tiếp theo: " + ", ".join(f"{_name(item.exam.course)} ({item.exam.date:%d/%m})" for item in ranked[1:3]) + "."
    schedule = next((item.calendar_entries for item in live if item.source.tool == LiveTool.SCHEDULE
                     and item.source.status == "ok"), [])
    if schedule:
        before = sum(row.date <= first.exam.date for row in schedule)
        text += f" Cổng ghi nhận {before} buổi học đến ngày thi đầu tiên. Hãy bố trí các khung ôn ngoài những buổi đó."
    return AcademicAnswer(text, course_code=first.exam.code, missing=missing)


def _study_plan(plan: Plan, live: list[LiveResult], grades: Grades | None) -> AcademicAnswer | None:
    curriculum = _record(live, LiveTool.CURRICULUM, Curriculum)
    if curriculum is None:
        return None
    term = grade_term(plan, grades) if grades else plan.term
    if term is None and not plan.academic_year and curriculum.current_term:
        term = curriculum.current_term + (0 if plan.term_reference == "current" else 1)
    if not term or term < 1:
        return AcademicAnswer("Bạn muốn lập kế hoạch cho học kỳ nào?", calculated=False)
    courses = planning_courses(curriculum, term, grades)
    text = f"**Kế hoạch đào tạo kỳ {term}** · Kiểm tra danh sách chính thức khi đợt đăng ký mở."
    steps = list(_priority_steps(curriculum, grades, term)) if grades else []
    if not steps:
        names = ", ".join(_name(row.course) for row in courses[:5])
        steps.append(f"Xem trước các môn theo chương trình gồm {names}." if names else
                     "Cổng chưa có đủ dữ liệu để đề xuất học phần cho kỳ này.")
    if grades and (options := improvement_plan(grades)).eligible:
        first = options.eligible[0]
        steps.append(f"Sau khi bố trí các môn cần cho tiến độ, cân nhắc cải thiện **{_name(first.course)}** "
                     f"({academic_letter(first)}, {first.credits} tín chỉ) nếu lịch mở lớp phù hợp.")
    if schedule := next((r.calendar_entries for r in live if r.source.tool == LiveTool.SCHEDULE), None):
        steps.append("Đối chiếu thời khóa biểu đang có trước khi bố trí thêm buổi học.")
    if exam := next((r.exam_entries[0] for r in live if r.source.tool == LiveTool.EXAMS and r.exam_entries), None):
        steps.insert(0, f"Trước mắt, bố trí ôn **{_name(exam.course)}** cho mốc thi ngày {exam.date:%d/%m/%Y}.")
    return AcademicAnswer(text + "\n\n" + "\n".join(f"{index}. {step}" for index, step in enumerate(steps, 1)), term=term)


def _academic_warning(plan: Plan, grades: Grades) -> AcademicAnswer | None:
    sources = _reference(WARNING) + _reference(CREDIT_LOAD)
    evidence = _evidence(sources)
    cutoffs = WARNING_GPA.search(evidence)
    minimum = re.search(r"toi thieu (\d+) tin chi", evidence)
    if not cutoffs or not minimum or "xem xet rieng" not in evidence:
        return None
    term = grade_term(plan, grades)
    if term is None and not (plan.term_reference or plan.academic_year):
        term = grades.current_term
    semester = next((row for row in grades.semesters if row.number == term), None)
    if not semester or semester.status == "not_registered":
        return AcademicAnswer("Mình chưa có kết quả của kỳ bạn hỏi để đối chiếu cảnh báo học tập.", sources, calculated=False)
    first, later = (float(value.replace(",", ".")) for value in cutoffs.groups())
    cutoff = first if term == 1 else later
    credits = sum(course.credits for course in semester.courses)
    minimum_credits = int(minimum[1])
    answer = f"Mình đối chiếu **kỳ {term}**. "
    if semester.gpa is None:
        answer += "Cổng chưa công bố GPA của kỳ này. "
    else:
        relation = "dưới" if semester.gpa < cutoff else "đạt hoặc cao hơn"
        answer += f"GPA kỳ này đang là **{_number(semester.gpa)}/4**, {relation} ngưỡng **{_number(cutoff, 1)}/4**. "
    if semester.courses:
        relation = "thấp hơn" if credits < minimum_credits else "đạt hoặc cao hơn"
        answer += f"Danh sách đăng ký trên cổng có **{credits} tín chỉ**, {relation} mức tối thiểu **{minimum_credits} tín chỉ**."
    references = (
        "Cảnh báo được xét sau kỳ chính. Trường hợp miễn học phần do công nhận tín chỉ được xem xét riêng. "
        "Nếu tiến bộ ở kỳ phụ song song hoặc kỳ hè liền kề, kết quả kỳ đó có thể được tính cùng kỳ chính."
    )
    if semester.status != "completed" or semester.gpa is None or not semester.courses:
        answer += " Chưa đủ dữ kiện để kết luận bạn bị cảnh báo."
    else:
        answer += " Đây là đối chiếu theo các chỉ số của cổng. Quyết định còn phụ thuộc kết quả xét của trường."
    return AcademicAnswer(answer.strip(), sources, term=term, assumptions=(references,),
                          metrics=(("review_term", term), ("term_gpa", semester.gpa),
                                   ("registered_credits", credits if semester.courses else None)))


def compose_academic_answer(plan: Plan, live: list[LiveResult]) -> AcademicAnswer | None:
    grades = _record(live, LiveTool.GRADES, Grades)
    scope = policy_scope(plan.query)
    if (grades and plan.handbook and scope and scope.part == HONORS.part and scope.article == HONORS.article
            and HONORS.clauses <= scope.clauses):
        if assessment := _honors_credit_assessment(grades, _record(live, LiveTool.CURRICULUM, Curriculum)):
            return assessment
    if plan.topic == HandbookTopic.TUITION_POLICY:
        tuition = _record(live, LiveTool.TUITION, Tuition)
        scope = policy_scope(plan.query)
        sources = _reference(scope) if scope else []
        if tuition and sources:
            balance = f"{tuition.balance_vnd:,}".replace(",", ".")
            return AcademicAnswer(
                f"Cổng hiện ghi bạn còn phải nộp **{balance} ₫**. Công nợ không chứng minh thuộc diện miễn hoặc giảm học phí. "
                "Để đối chiếu, cần biết bạn thuộc diện chính sách nào và có hồ sơ minh chứng tương ứng. "
                "Bạn có thể xem các nhóm và điều kiện cụ thể trong trích dẫn.", sources, calculated=False,
            )
    if plan.intent == "exam_advice":
        return _exam_answer(plan, live, grades)
    if plan.intent == "study_plan":
        return _study_plan(plan, live, grades)
    if plan.intent in {"graduation", "diploma"}:
        graduation = _record(live, LiveTool.GRADUATION, Graduation)
        return _graduation(plan, graduation, grades, _record(live, LiveTool.CURRICULUM, Curriculum)) if graduation else None
    if not grades:
        return None
    if plan.intent == "failure_scenario":
        return _failure_scenario(plan, grades, _record(live, LiveTool.CURRICULUM, Curriculum))
    if plan.intent == "course_history":
        history = course_history(grades)
        current = next((row for row in grades.semesters if row.number == grades.current_term), None)
        unresolved = {row.code for row in history.failed}
        retaking = [_name(row.course) for row in current.courses if row.code in unresolved] if current else []
        sections = [_history_text(history)]
        if history.recovered:
            attempts = {row.code: sorted({attempt.term_number for attempt in grades.courses
                                          if attempt.code == row.code and not attempt.passed and attempt.term_number})
                        for row in history.recovered}
            if any(attempts.values()):
                sections.append("**Các kỳ từng trượt** · " + ", ".join(
                    f"{_name(row.course)} (kỳ {', '.join(map(str, attempts[row.code]))})"
                    for row in history.recovered if attempts[row.code]) + ".")
        if not history.failed:
            sections.append("Bảng điểm hiện tại không còn học phần từng trượt chưa đạt.")
        if retaking:
            sections.append("Đang học lại và chờ điểm: " + ", ".join(retaking) + ".")
        return AcademicAnswer("\n\n".join(sections), calculated=False)
    if plan.intent == "grade_weakness":
        return _weakness(grades)
    if plan.intent == "term_courses":
        return _term_components(plan, grades)
    if plan.topic == HandbookTopic.WARNING and plan.handbook:
        return _academic_warning(plan, grades)
    if plan.intent == "scholarship":
        return _scholarship(plan, grades, _record(live, LiveTool.TRAINING, Training))
    if plan.intent in {"improvement", "improvement_options"}:
        return _improvement(plan, grades)
    if plan.intent in {"grade_analysis", "gpa_impact", "gpa_projection"}:
        return _gpa_analysis(plan, grades, _record(live, LiveTool.CURRICULUM, Curriculum))
    return None
