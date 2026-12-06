"""Check multi-period intent, source-grounded math and incomplete-data behavior."""

from copy import deepcopy
from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import patch
from uuid import uuid4

import pytest

from app.agent.academic_analysis import SCENARIO_POLICY_QUERY, grade_rules
from app.agent.analysis_requests import parse_analysis
from app.agent.handbook import answer_handbook, search_student_handbook
from app.agent.service import run_turn
from app.agent.student_api import RESOURCES, PortalError
from app.routes.chat import get_bm25_index, get_rag_index
from app.schemas.agent import AgentRequest, ConversationContext, PageContext


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("UNIGUIDE_AGENT_MODEL_ENABLED", "0")
    monkeypatch.setenv("UNIGUIDE_AGENT_HANDBOOK_ONLINE", "0")
    # Other route tests replace the cached index; always use the real local corpus.
    get_rag_index.cache_clear()
    get_bm25_index.cache_clear()


class API:
    def __init__(self, **data):
        self.data = data

    def read(self, tool):
        value = self.data.get(RESOURCES[tool].path)
        if isinstance(value, Exception):
            raise value
        return deepcopy(value), datetime.now(UTC)


def ask(question, api, context=None, page=None):
    return list(run_turn(AgentRequest(question=question, conversation_id=uuid4(), context=context, page_context=page), api))[-1]


def course(code, score, gp, credits=3, term=1, passed=True, name=None):
    return {"code": code, "course": name or f"Môn {code}", "credits": credits,
            "score": score, "grade_point": gp, "passed": passed, "term_number": term}


def scenario_api(*extra, second_credits=3, gpa=2.75, earned=None):
    return API(grades={"gpa": gpa, "earned_credits": earned if earned is not None else 3 + second_credits,
                       "courses": [course("AA101", 6, 2.5), course("BB101", 7, 3, second_credits), *extra]})


def period_api():
    return API(grades={"gpa": 2.75, "earned_credits": 6, "current_term": 3,
                       "courses": [course("AA101", 6, 2.5), course("BB101", 7, 3, term=2)],
                       "semesters": [
                           {"number": 1, "label": "2025–2026 HK1", "academic_year": "2025–2026", "semester_in_year": 1, "gpa": 2.5},
                           {"number": 2, "label": "2025–2026 HK2", "academic_year": "2025–2026", "semester_in_year": 2, "gpa": 3},
                           {"number": 3, "label": "2026–2027 HK1", "gpa": None}]},
               training={"score": 90, "term_number": 3, "history": [
                   {"term_number": 1, "term": "Kỳ 1", "score": 70},
                   {"term_number": 2, "term": "Kỳ 2", "score": 85}]},
               tuition={"term": "Kỳ 3", "balance_vnd": 1000, "history": [
                   {"term_number": 1, "term": "Kỳ 1", "charge_vnd": 5000, "paid_vnd": 5000, "balance_vnd": 0},
                   {"term_number": 2, "term": "Kỳ 2", "charge_vnd": 6000, "paid_vnd": 4000, "balance_vnd": 2000}]})


@pytest.mark.parametrize("question,kind,periods", [
    ("So sánh GPA học kỳ 3 và học kỳ 4 của tôi", "terms", ["3", "4"]),
    ("So sánh GPA HK4 với HK3", "terms", ["4", "3"]),
    ("Đối chiếu GPA kỳ 1, 2, 3", "terms", ["1", "2", "3"]),
    ("So sánh kết quả học tập năm nhất và năm hai", "years", ["1", "2"]),
    ("Kỳ này với kỳ trước", "terms", ["current", "previous"]),
    ("So sánh GPA HK1 và HK2 năm học 2025–2026", "terms", ["1", "2"]),
])
def test_period_parameters_are_not_lost(question, kind, periods):
    request = parse_analysis(question)
    assert request and not request.clarification
    assert request.comparison.kind == kind and request.comparison.periods == periods


@pytest.mark.parametrize("question", [
    "So sánh GPA kỳ 99 và kỳ 1", "So sánh GPA kỳ 1 và năm 2", "So sánh GPA học kỳ",
    "So sánh GPA HK1 và HK2 năm học 2025–2027",
])
def test_ambiguous_or_out_of_range_filters_request_clarification(question):
    response = ask(question, period_api())
    assert response.status == "insufficient_data" and not response.tables


def test_arbitrary_periods_reverse_order_and_three_metrics_align():
    response = ask("So sánh GPA, điểm rèn luyện và học phí kỳ 2 và kỳ 1", period_api())
    assert response.status == "ok" and len(response.tables) == 3
    assert response.tables[0].rows == [[2, "3.00", 3], [1, "2.50", 3]]
    assert response.tables[1].rows == [["Kỳ 2", 85], ["Kỳ 1", 70]]
    assert response.tables[2].rows == [["Kỳ 2", 6000, 4000, 2000], ["Kỳ 1", 5000, 5000, 0]]
    assert "-0.50" in response.answer and "-15" in response.answer
    assert all(s.retrieved_at for s in response.live_sources)


def test_academic_year_resolves_local_hk_to_global_term():
    response = ask("So sánh GPA HK1 và HK2 năm học 2025–2026", period_api())
    assert response.status == "ok"
    assert response.tables[0].rows[1][0] == 2


def test_unpublished_period_is_not_replaced_with_latest_or_zero():
    response = ask("So sánh GPA kỳ 2 và kỳ 3", period_api())
    assert response.status == "partial"
    assert response.tables[0].rows[1][1] == "Chưa đủ điểm đã công bố"
    assert "Chênh lệch" not in response.answer and "+0.00" not in response.answer


def test_failed_resource_keeps_valid_comparison_and_reports_partial():
    api = period_api()
    api.data['training'] = PortalError("unavailable")
    response = ask("So sánh GPA và rèn luyện kỳ 1 với kỳ 2", api)
    assert response.status == "partial"
    assert response.tables[0].rows[1][1] == "3.00"
    assert response.tables[1].rows[1][1] == "Chưa có dữ liệu"


def test_followup_reuses_resolved_filters_not_values_or_new_page_anchor():
    page = PageContext(page="grades", title="Điểm", term=2, captured_at=datetime.now(UTC))
    first = ask("So sánh học kỳ đang xem với học kỳ trước", period_api(), page=page)
    assert first.context.comparison.periods == ["1", "2"]
    second = ask("Còn điểm rèn luyện?", period_api(), context=first.context)
    assert second.tables[0].rows == [["Kỳ 1", 70], ["Kỳ 2", 85]]
    assert "grade" not in first.context.model_dump_json().replace("get_student_grades", "")


def test_year_gpa_has_no_future_retake_leakage_and_no_mean_of_rounded_gpas():
    api = period_api()
    api.data['grades']['courses'].extend([course("AA101", 9.5, 4, term=3), course("CC101", 8, 3.5, term=4)])
    api.data['grades']['semesters'][2]['gpa'] = 4
    api.data['grades']['semesters'].append({"number": 4, "label": "Kỳ 4", "gpa": 3.5})
    response = ask("So sánh GPA năm nhất và năm hai", api)
    assert response.tables[0].rows == [[1, "2.75", 6], [2, "3.75", 6]]


@pytest.mark.parametrize("question,kwargs,expected", [
    ("Nếu cải thiện AA101 lên 8 thì GPA tăng bao nhiêu?", {}, ["3.25", "+0.5000", 6]),
    ("Nếu cải thiện AA101 lên 8 thì GPA tăng bao nhiêu?", {"second_credits": 4, "gpa": 2.79}, ["3.21", "+0.4286", 7]),
    ("Nếu cải thiện BB101 lên 8,5 thì GPA tăng bao nhiêu?", {"second_credits": 4, "gpa": 2.79}, ["3.24", "+0.4571", 7]),
    ("Nếu đồng thời cải thiện AA101 lên 8 và BB101 lên 8.5 thì GPA bao nhiêu?", {"second_credits": 4, "gpa": 2.79}, ["3.67", "+0.8857", 7]),
    ("Nếu cải thiện AA101 lên 6.9 thì GPA tăng bao nhiêu?", {}, ["2.75", "+0.0000", 6]),
    ("Nếu cải thiện AA101 lên 5 thì GPA tăng bao nhiêu?", {}, ["2.75", "+0.0000", 6]),
])
def test_scenario_exact_weighting_school_scale_and_combination(question, kwargs, expected):
    response = ask(question, scenario_api(**kwargs))
    assert response.status == "ok"
    assert response.tables[0].rows[0][1:4] == expected
    assert {s.article for s in response.sources} == {9, 10}


def test_retake_adds_denominator_and_can_reduce_gpa():
    api = scenario_api(course("CC101", 3, .5, passed=False))
    before = deepcopy(api.data)
    response = ask("Nếu học lại CC101 lên 6 thì GPA bao nhiêu?", api)
    assert response.tables[0].rows[0][1:4] == ["2.67", "-0.0833", 9]
    assert api.data == before


def test_alternatives_compare_exact_deltas_from_same_baseline():
    response = ask("Cải thiện AA101 lên 8 hay BB101 lên 8.5 thì GPA tăng nhiều hơn?", scenario_api(second_credits=4, gpa=2.79))
    assert response.status == "ok"
    assert [r[1:3] for r in response.tables[0].rows] == [["3.21", "+0.4286"], ["3.24", "+0.4571"]]
    assert "Phương án 2" in response.answer


def test_explicit_comparison_is_not_mistaken_for_simultaneous_changes():
    response = ask("So sánh cải thiện AA101 lên 8 và BB101 lên 8.5 tác động đến GPA", scenario_api(second_credits=4, gpa=2.79))
    assert len(response.tables[0].rows) == 2
    assert [r[1] for r in response.tables[0].rows] == ["3.21", "3.24"]


def test_course_name_with_conjunction_is_not_split():
    api = scenario_api()
    api.data['grades']['courses'][0]['course'] = "Xác suất và thống kê"
    response = ask("Nếu cải thiện Xác suất và thống kê lên 8 thì GPA bao nhiêu?", api)
    assert response.status == 'ok' and response.tables[0].rows[0][1] == '3.25'


def test_official_best_attempt_and_stated_start_must_match():
    api = scenario_api(course("AA101", 8, 3.5, term=2), gpa=3.25)
    mismatch = ask("Nếu cải thiện AA101 từ 6 lên 9 thì GPA bao nhiêu?", api)
    assert mismatch.status == "insufficient_data" and "8/10" in mismatch.answer and not mismatch.tables
    response = ask("Nếu cải thiện AA101 lên 7 thì GPA bao nhiêu?", api)
    assert response.tables[0].rows[0][1:3] == ["3.25", "+0.0000"]
    assert "chỉ nêu học cải thiện" in response.answer


def test_thesis_threshold_is_distinct_from_ordinary_course():
    api = scenario_api(course("TH401", 5, 1.5, credits=6, passed=False, name="Đồ án tốt nghiệp"))
    response = ask("Nếu học lại TH401 lên 5.5 thì GPA bao nhiêu?", api)
    assert response.status == "ok"
    assert response.tables[0].rows[0][1:4] == ["2.38", "-0.3750", 12]


@pytest.mark.parametrize("question", [
    "Nếu cải thiện AA101 lên 11 thì GPA bao nhiêu?",
    "Nếu cải thiện AA101 lên 8.55 thì GPA bao nhiêu?",
    "Nếu cải thiện UNKNOWN lên 8 thì GPA bao nhiêu?",
    "Nếu đồng thời cải thiện AA101 lên 8 và AA101 lên 9 thì GPA bao nhiêu?",
])
def test_invalid_or_ambiguous_targets_never_produce_a_simulation(question):
    response = ask(question, scenario_api())
    assert response.status == "insufficient_data" and not response.tables


@pytest.mark.parametrize("mutate", [
    lambda d: d.update(earned_credits=9),
    lambda d: d.update(gpa=3.9),
    lambda d: d['courses'][0].update(grade_point=4),
    lambda d: d['courses'][0].update(passed=False),
    lambda d: d['courses'][0].update(credits=0),
    lambda d: d['courses'].append(course('AA101', 8, 3.5, credits=4, term=2)),
])
def test_inconsistent_transcript_is_not_a_numerical_baseline(mutate):
    api = scenario_api()
    mutate(api.data['grades'])
    response = ask("Nếu cải thiện AA101 lên 8 thì GPA bao nhiêu?", api)
    assert response.status == "insufficient_data" and not response.tables


def test_missing_rules_and_outage_never_use_a_hardcoded_scale():
    with patch('app.agent.service.search_student_handbook', return_value=[]):
        response = ask("Nếu cải thiện AA101 lên 8 thì GPA bao nhiêu?", scenario_api())
    assert response.status == "partial" and not response.tables and not response.sources
    assert "Chưa truy xuất đủ" in response.answer
    with patch('app.agent.service.search_student_handbook', side_effect=OSError('index unavailable')):
        unavailable = ask("Nếu cải thiện AA101 lên 8 thì GPA bao nhiêu?", scenario_api())
    assert unavailable.status == 'partial' and not unavailable.tables
    assert 'Không thể tra cứu sổ tay lúc này' in unavailable.answer


def test_actual_scale_boundaries_and_missing_formula():
    chunks = search_student_handbook(SCENARIO_POLICY_QUERY)
    rules = grade_rules(chunks)
    assert rules.convert(Decimal('8.4')) == ('B+', Decimal('3.5'))
    assert rules.convert(Decimal('8.5')) == ('A', Decimal('3.8'))
    assert rules.convert(Decimal('9.5')) == ('A+', Decimal('4.0'))
    assert grade_rules([c for c in chunks if c.get('article') != 10]) is None


def test_scholarship_comparison_has_criteria_and_shared_conditions_from_sources():
    q = "So sánh điều kiện học bổng loại Giỏi và Xuất sắc"
    response = answer_handbook(q, search_student_handbook(q))
    assert "| Giỏi |" in response.answer and "| Xuất sắc |" in response.answer
    assert "đạt loại Tốt trở lên" in response.answer and "15 tín chỉ" in response.answer
    assert "5,0" in response.answer and "Khiển trách" in response.answer
    assert response.sources and all(s.part == '2.5' for s in response.sources)


def test_policy_gpa_comparison_does_not_become_a_personal_period_request():
    assert parse_analysis("So sánh GPA tối thiểu xét học bổng Giỏi và Xuất sắc") is None


def test_compound_comparison_preserves_policy_sources():
    response = ask("So sánh GPA kỳ 1 và kỳ 2; tôi có đủ điều kiện học bổng không?", period_api())
    assert response.query_type == "hybrid" and response.sources
    assert response.tables and "chưa xác nhận bạn đủ điều kiện" in response.answer


def test_other_student_request_is_still_forbidden_before_any_analysis():
    response = ask("So sánh GPA kỳ 1 và kỳ 2 của sinh viên khác", period_api())
    assert response.status == "forbidden" and not response.tables and not response.live_sources
