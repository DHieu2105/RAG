"""Deterministic calculations over validated, current Student Portal records."""

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP

from app.agent.live_data import CalendarEntry, Curriculum, CurriculumCourse, Grade, Grades, Graduation, Semester, Training


# K67, Part 2.1, Article 10(2), PDF page 22.
GRADE_POINTS = dict(zip(("A+", "A", "B+", "B", "C+", "C", "D+", "D", "F+", "F"),
                        map(Decimal, ("4", "3.8", "3.5", "3", "2.5", "2", "1.5", "1", "0.5", "0"))))
IMPROVABLE_GRADES = frozenset({"D", "D+", "C", "C+"})


def decimal(value: float | int) -> Decimal:
    return Decimal(str(value))


def round_gpa(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def official_courses(data: Grades, *, through_term: int | None = None) -> dict[str, Grade]:
    best: dict[str, Grade] = {}
    for attempt in data.courses:
        if through_term is not None and (attempt.term_number is None or attempt.term_number > through_term):
            continue
        key = attempt.code.upper()
        if key not in best or attempt.score > best[key].score:
            best[key] = attempt
    return best


def academic_letter(grade: Grade) -> str | None:
    if grade.letter in GRADE_POINTS:
        return grade.letter
    if grade.grade_point is None:
        return None
    return next((letter for letter, point in GRADE_POINTS.items() if point == decimal(grade.grade_point)), None)


@dataclass(frozen=True)
class GpaBasis:
    credits: int
    weighted_points: Decimal
    courses: tuple[Grade, ...]

    @property
    def gpa(self) -> Decimal:
        return self.weighted_points / self.credits


def cumulative_basis(data: Grades) -> GpaBasis | None:
    """K67 Article 10(1d) counts passed, GPA-bearing courses and their official grades."""
    courses = tuple(row for row in official_courses(data).values()
                    if row.passed and row.credits and row.included_in_gpa is not False)
    credits = sum(row.credits for row in courses)
    expected_credits = data.gpa_credits if data.gpa_credits is not None else data.earned_credits
    if not credits or credits != expected_credits or data.gpa is None or any(row.grade_point is None for row in courses):
        return None
    points = sum((decimal(row.grade_point) * row.credits for row in courses), Decimal(0))
    if data.gpa_weighted_points is not None and points != decimal(data.gpa_weighted_points):
        return None
    basis = GpaBasis(credits, points, courses)
    return basis if round_gpa(basis.gpa) == decimal(data.gpa) else None


def published_semesters(data: Grades) -> tuple[Semester, ...]:
    return tuple(sorted((row for row in data.semesters if row.gpa is not None), key=lambda row: row.number))


def weighted_gpa(courses) -> GpaBasis | None:
    rows = tuple(row for row in courses if row.credits and row.included_in_gpa is not False)
    if not rows or any(row.grade_point is None for row in rows):
        return None
    return GpaBasis(sum(row.credits for row in rows), sum(decimal(row.grade_point) * row.credits for row in rows), rows)


def gpa_as_of(data: Grades, term: int) -> tuple[Decimal, bool] | None:
    semester = next((row for row in data.semesters if row.number == term), None)
    if semester and semester.cumulative_gpa is not None:
        return decimal(semester.cumulative_gpa), False
    if data.current_term is not None and term >= data.current_term:
        return None
    dated = [row for row in data.courses if row.term_number is not None and row.term_number <= term]
    if not any(row.term_number == term for row in dated) or any(row.term_number is None for row in data.courses):
        return None
    expected = {(period.number, row.code.upper()) for period in data.semesters if period.number <= term
                for row in period.courses if row.score is not None}
    if not expected.issubset({(row.term_number, row.code.upper()) for row in dated}):
        return None
    basis = weighted_gpa(row for row in official_courses(data, through_term=term).values() if row.passed)
    if not basis or (semester and semester.cumulative_credits is not None and basis.credits != semester.cumulative_credits):
        return None
    return round_gpa(basis.gpa), True


@dataclass(frozen=True)
class PeriodPerformance:
    gpa: Decimal | None
    earned_credits: int | None
    graded_terms: int
    attempted: int
    passed: int


def period_performance(data: Grades, terms: tuple[int, ...]) -> PeriodPerformance:
    attempts = [row for row in data.courses if row.term_number in terms]
    official = official_courses(data, through_term=max(terms))
    codes = dict.fromkeys(row.code.upper() for row in attempts)
    result = weighted_gpa(official[code] for code in codes)
    observed = [row for row in published_semesters(data) if row.number in terms]
    return PeriodPerformance(round_gpa(result.gpa) if result else None,
                             sum(row.earned_credits for row in observed) if observed else None,
                             len({row.term_number for row in attempts}), len(attempts), sum(row.passed for row in attempts))


@dataclass(frozen=True)
class AttemptChange:
    initial: Grade
    official: Grade

    @property
    def gain(self) -> Decimal:
        return decimal(self.official.score) - decimal(self.initial.score)


def course_attempts(data: Grades) -> dict[str, list[Grade]]:
    attempts: dict[str, list[Grade]] = {}
    for row in data.courses:
        attempts.setdefault(row.code.upper(), []).append(row)
    return attempts


def improved_attempts(data: Grades, *, prior_failure: bool, prior_pass: bool = False) -> list[AttemptChange]:
    changes = []
    for attempts in course_attempts(data).values():
        dated = sorted((row for row in attempts if row.term_number is not None), key=lambda row: row.term_number)
        initial = next((row for row in dated if (not prior_failure or not row.passed) and (not prior_pass or row.passed)), None)
        if initial:
            later = [row for row in dated if row.term_number > initial.term_number]
            if later and (best := max(later, key=lambda row: row.score)).score > initial.score:
                changes.append(AttemptChange(initial, best))
    return changes


def group_gpa(data: Grades, categories: dict[str, str], *, terms: tuple[int, ...] = ()) -> tuple[dict[str, GpaBasis], int]:
    groups: dict[str, list[Grade]] = {}
    unclassified = 0
    in_period = {row.code.upper() for row in data.courses if row.term_number in terms}
    for code, grade in official_courses(data, through_term=max(terms) if terms else None).items():
        if terms and code not in in_period:
            continue
        if grade.included_in_gpa is False or not grade.credits or grade.grade_point is None:
            continue
        if category := categories.get(code):
            groups.setdefault(category, []).append(grade)
        else:
            unclassified += 1
    return {group: result for group, rows in groups.items() if (result := weighted_gpa(rows))}, unclassified


@dataclass(frozen=True)
class CourseImpact:
    grade: Grade
    deficit_points: Decimal


def gpa_impact(basis: GpaBasis) -> list[CourseImpact]:
    rows = [CourseImpact(row, (basis.gpa - decimal(row.grade_point)) * row.credits)
            for row in basis.courses if decimal(row.grade_point) < basis.gpa]
    return sorted(rows, key=lambda item: (-item.deficit_points, item.grade.code))


@dataclass(frozen=True)
class GpaProjection:
    weighted_points: Decimal
    credits: int

    @property
    def gpa(self) -> Decimal:
        return self.weighted_points / self.credits


def project_new_courses(basis: GpaBasis, credits: int, letter: str) -> GpaProjection | None:
    points = GRADE_POINTS.get(letter)
    if points is None or points < 1 or not 1 <= credits <= 180:
        return None
    return GpaProjection(basis.weighted_points + points * credits, basis.credits + credits)


def project_improvement(basis: GpaBasis, course: Grade, letter: str) -> GpaProjection | None:
    return project_improvements(basis, (course,), letter)


def project_improvements(basis: GpaBasis, courses: tuple[Grade, ...], letter: str) -> GpaProjection | None:
    point = GRADE_POINTS.get(letter)
    # A failed course is a retake with different evidence and credit treatment.
    wanted = {row.code for row in courses}
    selected = [row for row in basis.courses if row.code in wanted and academic_letter(row) in IMPROVABLE_GRADES]
    if not wanted or len(selected) != len(wanted) or point is None:
        return None
    delta = sum(max(Decimal(0), point - decimal(row.grade_point)) * row.credits for row in selected)
    return GpaProjection(basis.weighted_points + delta, basis.credits)


@dataclass(frozen=True)
class ImprovementPlan:
    failed: tuple[Grade, ...]
    eligible: tuple[Grade, ...]


def improvement_plan(data: Grades) -> ImprovementPlan:
    official = official_courses(data).values()
    failed = tuple(sorted((row for row in official if not row.passed), key=lambda row: (row.score, row.code)))
    eligible = tuple(sorted(
        (row for row in official if row.passed and academic_letter(row) in IMPROVABLE_GRADES),
        key=lambda row: (-(Decimal(4) - GRADE_POINTS[academic_letter(row)]) * row.credits, row.code),
    ))
    return ImprovementPlan(failed, eligible)


@dataclass(frozen=True)
class CourseHistory:
    failed: tuple[Grade, ...]
    recovered: tuple[Grade, ...]
    improved: tuple[Grade, ...]


def course_history(data: Grades) -> CourseHistory:
    failed, recovered, improved = [], [], []
    for rows in course_attempts(data).values():
        ordered = sorted((row for row in rows if row.term_number is not None), key=lambda row: row.term_number)
        failed_attempts = [row for row in rows if not row.passed]
        if failed_attempts:
            first = min(failed_attempts, key=lambda row: row.term_number or 41)
            later_pass = next((row for row in ordered if row.passed and first.term_number is not None
                               and row.term_number > first.term_number), None)
            if later_pass:
                recovered.append(later_pass)
            elif not any(row.passed for row in rows):
                failed.append(first)
        earlier_pass = None
        for row in ordered:
            if row.passed and earlier_pass and row.term_number > earlier_pass.term_number and row.score > earlier_pass.score:
                improved.append(row)
                break
            if row.passed and earlier_pass is None:
                earlier_pass = row
    return CourseHistory(tuple(failed), tuple(recovered), tuple(improved))


def retake_credit_share(data: Grades, program_credits: int) -> tuple[int, int, Decimal] | None:
    if program_credits <= 0:
        return None
    history = course_history(data)
    courses = history.failed + history.recovered
    credits = sum(course.credits for course in courses)
    return len(courses), credits, Decimal(credits * 100) / program_credits


@dataclass(frozen=True)
class ScholarshipEvidence:
    term: int | None
    semester: Semester | None
    training_score: int | None
    first_attempt_credits: int | None


def scholarship_evidence(grades: Grades, training: Training | None, term: int | None) -> ScholarshipEvidence:
    semester = next((row for row in grades.semesters if row.number == term), None)
    score = next((row.score for row in training.history if row.term_number == term), None) if training and term else None
    if score is None and training and term is not None and training.term_number == term:
        score = training.score
    courses = semester.courses if semester else []
    identifiable = bool(courses and all(row.attempt_type is not None for row in courses))
    credits = sum(row.credits for row in courses if row.attempt_type == "first") if identifiable else None
    return ScholarshipEvidence(term, semester, score, credits)


@dataclass(frozen=True)
class GraduationProjection:
    target: Decimal
    remaining: int
    required_mean: Decimal | None


def graduation_projection(data: Graduation, target: Decimal, basis: GpaBasis | None) -> GraduationProjection:
    remaining = max(data.required_credits - data.earned_credits, 0)
    required = None
    if remaining and data.assessment and decimal(data.assessment.target_gpa) == target:
        required = decimal(data.assessment.remaining_gpa_required) if data.assessment.remaining_gpa_required is not None else None
    if remaining and basis and basis.credits == data.earned_credits:
        calculated = max(Decimal(0), (target * data.required_credits - basis.weighted_points) / remaining)
        # The Portal projection is published to three decimals. Reconcile instead
        # of relying on a rounded cumulative GPA or silently accepting a conflict.
        if required is None or abs(calculated - required) <= Decimal("0.001"):
            required = calculated
        else:
            required = None
    return GraduationProjection(target, remaining, required)


@dataclass(frozen=True)
class ExamPriority:
    exam: CalendarEntry
    official_grade: Grade | None


def exam_priorities(entries: list[CalendarEntry], grades: Grades | None) -> list[ExamPriority]:
    official = official_courses(grades) if grades else {}
    if not entries:
        return []
    first = min(entry.date for entry in entries)
    ranked = [ExamPriority(entry, official.get(entry.code.upper())) for entry in entries]
    return sorted(ranked, key=lambda item: (
        (item.exam.date - first).days // 7,
        item.official_grade.score if item.official_grade else 11,
        item.exam.date, item.exam.start, item.exam.code,
    ))


def planning_courses(data: Curriculum, term: int, grades: Grades | None) -> list[CurriculumCourse]:
    official = official_courses(grades) if grades else {}
    pending = [course for course in data.courses if course.progress != "passed"
               and (course.planned_term or course.term_number) <= term]
    return sorted(pending, key=lambda course: (
        bool(course.unmet_prerequisites),
        (course.planned_term or course.term_number),
        not (course.code.upper() in official and not official[course.code.upper()].passed),
        course.code,
    ))
