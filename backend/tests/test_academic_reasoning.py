from decimal import Decimal

from app.agent.academic_reasoning import (
    cumulative_basis, gpa_as_of, gpa_impact, group_gpa, improved_attempts, official_courses,
    project_improvement, project_new_courses,
)
from app.agent.live_data import Grade, Grades, Semester
from app.agent.routing import plan_question
from app.agent.understanding import public_question
from app.rag.from_scratch.pipeline import _filter_supporting_sources
from app.schemas.agent import ConversationContext, LiveTool


def _transcript() -> Grades:
    strengths = Grade(code="AA101", course="Môn đã học lại", credits=3, score=8, passed=True, grade_point=3.5)
    earlier = Grade(code="AA101", course="Môn đã học lại", credits=3, score=2, passed=False, grade_point=0.5)
    weak = Grade(code="BB201", course="Môn có thể cải thiện", credits=2, score=4.5, passed=True, grade_point=1.5)
    return Grades(gpa=2.7, earned_credits=5, gpa_credits=5, gpa_weighted_points=13.5,
                  courses=[earlier, strengths, weak])


def test_new_credits_and_course_improvement_use_distinct_denominators():
    data = _transcript()
    basis = cumulative_basis(data)
    assert basis and basis.credits == 5 and basis.weighted_points == Decimal("13.5")
    assert [row.grade.code for row in gpa_impact(basis)] == ["BB201"]
    scenario = project_new_courses(basis, 15, "A")
    assert scenario.credits == 20 and scenario.gpa == Decimal("3.525")
    weak = official_courses(data)["BB201"]
    scenario = project_improvement(basis, weak, "A")
    assert scenario.credits == 5 and scenario.gpa == Decimal("3.62")
    assert project_improvement(basis, weak, "F").gpa == basis.gpa


def test_projection_rejects_inconsistent_portal_basis():
    assert cumulative_basis(_transcript().model_copy(update={"gpa_credits": 8})) is None
    assert cumulative_basis(_transcript().model_copy(update={"gpa_weighted_points": 12})) is None


def test_historical_gpa_uses_snapshot_or_only_points_in_effect_at_cutoff():
    data = _transcript()
    earlier, later, only_passed = (row.model_copy(update={"term_number": term})
                                  for row, term in zip(data.courses, (1, 2, 1), strict=True))
    data = data.model_copy(update={"current_term": 3, "courses": [earlier, later, only_passed]})
    assert gpa_as_of(data, 1) == (Decimal("1.50"), True)
    assert gpa_as_of(data, 2) == (Decimal("2.70"), True)
    snapshot = Semester(number=1, label="Kỳ 1", cumulative_gpa=1.6)
    assert gpa_as_of(data.model_copy(update={"semesters": [snapshot]}), 1) == (Decimal("1.6"), False)


def test_attempt_gain_and_group_gpa_use_the_requested_cutoff():
    data = _transcript()
    earlier, later, unrelated = (row.model_copy(update={"term_number": term})
                                for row, term in zip(data.courses, (1, 2, 1), strict=True))
    data = data.model_copy(update={"courses": [earlier, later, unrelated]})
    (change,) = improved_attempts(data, prior_failure=True)
    assert change.initial == earlier and change.official == later and change.gain == Decimal(6)
    groups, unmapped = group_gpa(data, {"AA101": "required"}, terms=(1,))
    assert groups["required"].gpa == Decimal("0.5") and unmapped == 1


def test_relative_and_explicit_periods_do_not_reuse_stale_term():
    first = plan_question("HK trc mình học những môn nào?", ConversationContext())
    assert first.intent == "term_courses" and first.term_reference == "previous"
    second = plan_question("Thế kỳ này thì sao?", first.context().model_copy(update={"term": 2}))
    assert second.intent == "term_courses" and second.term is None and second.term_reference == "current"
    third = plan_question("Cho mình xem GPA học kỳ 2 năm học 2025–2026", second.context())
    assert third.tools == (LiveTool.GRADES,) and third.term is None
    assert third.academic_year == "2025-2026" and third.semester_in_year == 2


def test_general_registration_and_private_queries_do_not_reach_planner(monkeypatch):
    monkeypatch.setenv("UNIGUIDE_AGENT_MODEL_ENABLED", "1")

    def unexpected(*args, **kwargs):
        raise AssertionError("Unexpected external call")

    monkeypatch.setattr("app.agent.routing._request_gemini", unexpected)
    policy = plan_question("Một kỳ được đăng ký tối đa bao nhiêu tín chỉ?", ConversationContext())
    assert policy.tools == () and policy.handbook
    personal = plan_question("Tôi muốn biết GPA và điểm của mình", ConversationContext())
    assert personal.tools == (LiveTool.GRADES,)
    assert not public_question("Quy định học bổng của Nguyễn An là gì?")
    assert not public_question("Điểm của Chi là bao nhiêu?")
    assert not public_question("GPA 2,84 của tôi có được học bổng không?")
    assert public_question("Theo Điều 10, điểm chữ quy đổi sang thang 4 như thế nào?")


def test_citation_must_preserve_every_number_and_explicit_page():
    chunks = [{"part": "2.1", "article": 7, "clauses": [5], "page_start": 16, "page_end": 16,
               "text": "Khối lượng đăng ký học kỳ chính tối thiểu 12 tín chỉ và tối đa 27 tín chỉ."}]
    assert not _filter_supporting_sources(chunks, "Tối thiểu 12 và tối đa 29 tín chỉ *(Điều 7, trang 16)*.")
    assert not _filter_supporting_sources(chunks, "Tối thiểu 12 và tối đa 27 tín chỉ *(Điều 7, trang 22)*.")
