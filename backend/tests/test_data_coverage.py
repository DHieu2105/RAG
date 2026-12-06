"""Public regression cases for authenticated, field-level portal questions.

These fixtures exercise the complete portal contract without reading a real DB
or calling an LLM. Assertions concern facts and filters, not prose formatting.
"""

from copy import deepcopy
from datetime import UTC, datetime
import json
import re
from uuid import uuid4

import pytest

from app.agent.service import run_turn
from app.agent.student_api import RESOURCES, PortalError
from app.routes.chat import get_rag_index, get_bm25_index
from app.schemas.agent import AgentRequest


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("UNIGUIDE_AGENT_MODEL_ENABLED", "0")
    monkeypatch.setenv("UNIGUIDE_AGENT_HANDBOOK_ONLINE", "0")
    get_rag_index.cache_clear()
    get_bm25_index.cache_clear()


def attempt(code, course, score, term, *, gp, passed=True, kind="first"):
    return {
        "id": f"{term}-{code}", "code": code, "course": course, "credits": 3,
        "score": score, "grade_point": gp, "passed": passed, "term_number": term,
        "year": (term + 1) // 2, "term": f"Kỳ {term}",
        "academic_year": "2024–2025" if term < 3 else "2025–2026",
        "attempt_type": kind, "letter": "B" if passed else "F+",
        "components": {"attendance": score, "midterm": score, "final": score},
    }


@pytest.fixture
def portal_data():
    english_first = attempt("EN101", "Tiếng Anh 1", 5.5, 1, gp=2)
    english_better = attempt("EN101", "Tiếng Anh 1", 7.8, 4, gp=3, kind="improvement")
    failed = attempt("TE101", "Pháp luật đại cương", 3, 1, gp=.5, passed=False)
    maths = attempt("MA101", "Giải tích 1", 7, 1, gp=3)
    pending = {
        "id": "5-IT204", "code": "IT204", "course": "Khai phá dữ liệu",
        "credits": 3, "term_number": 5, "score": None, "passed": None,
        "grade_point": None, "letter": None, "attempt_type": "first",
        "components": {"attendance": 8, "midterm": 7.5, "final": None},
    }
    tuition = [
        {"term_number": 1, "term": "Kỳ 1", "charge_vnd": 8_000_000,
         "paid_vnd": 8_000_000, "balance_vnd": 0, "due_date": "2025-01-20"},
        {"term_number": 2, "term": "Kỳ 2", "charge_vnd": 8_500_000,
         "paid_vnd": 8_500_000, "balance_vnd": 0, "due_date": "2025-06-20"},
        {"term_number": 3, "term": "Kỳ 3", "charge_vnd": 8_700_000,
         "paid_vnd": 8_700_000, "balance_vnd": 0, "due_date": "2026-01-20"},
        {"term_number": 4, "term": "Kỳ 4", "charge_vnd": 9_000_000,
         "paid_vnd": 8_720_000, "balance_vnd": 280_000, "due_date": "2026-08-20"},
        {"term_number": 5, "term": "Kỳ 5", "charge_vnd": 9_400_000,
         "paid_vnd": 8_980_000, "balance_vnd": 420_000, "due_date": "2027-01-20"},
    ]
    announcements = [
        {"title": "Công bố lịch thi", "category": "academic", "date": "2026-12-06"},
        {"title": "Điều chỉnh phòng học", "category": "academic", "date": "2026-12-06"},
        {"title": "Tiếp nhận minh chứng rèn luyện", "category": "student", "date": "2026-12-06"},
        {"title": "Kế hoạch học bổng", "category": "student", "date": "2026-12-03"},
        {"title": "Đăng ký học phần", "category": "academic", "date": "2026-12-05"},
    ]
    prerequisite = {
        "code": "IT204", "course": "Khai phá dữ liệu", "credits": 3,
        "term_number": 5, "planned_term": 5, "year": 3, "kind": "required",
        "prerequisites": ["IT101", "MA101"], "unmet_prerequisites": ["IT101"],
        "progress": "in_progress", "official_score": None,
    }
    return {
        "profile": {
            "id": "SV-DEMO-01", "display_name": "Vũ Minh Khuê",
            "program": "Hệ thống thông tin", "cohort": "2024", "admission_year": 2024,
            "group": "HTTT-K65", "birth_date": "2006-09-16", "gender": "Nữ",
            "email": "khue@example.edu.vn", "phone": "0901234567",
            "address": "12 Phố Huế, Hà Nội", "citizen_id": "001206009876",
            "bank_account": "9876543210123", "advisor_name": "Nguyễn Văn An",
            "status": "Đang học", "year": 3, "academic_year": "2026–2027",
            "current_term": 5, "semester_in_year": 1, "completed_semesters": 4,
        },
        "grades": {
            "term": "Kỳ 5", "current_term": 5, "gpa": 3, "earned_credits": 6,
            "semester_gpa": 3, "latest_completed_term": "Kỳ 4",
            "courses": [english_first, failed, maths, english_better],
            "semesters": [
                {"number": 1, "label": "Kỳ 1", "year": 1,
                 "academic_year": "2024–2025", "semester_in_year": 1,
                 "status": "completed", "gpa": 1.83, "earned_credits": 6,
                 "courses": [english_first, failed, maths]},
                {"number": 4, "label": "Kỳ 4", "year": 2,
                 "academic_year": "2025–2026", "semester_in_year": 2,
                 "status": "completed", "gpa": 3, "earned_credits": 0,
                 "courses": [english_better]},
                {"number": 5, "label": "Kỳ 5", "year": 3,
                 "academic_year": "2026–2027", "semester_in_year": 1,
                 "status": "in_progress", "gpa": None, "earned_credits": 0,
                 "courses": [pending]},
            ],
        },
        "schedule": {"entries": [{"code": "IT204", "course": "Khai phá dữ liệu",
            "date": "2026-12-07", "start": "08:00", "end": "09:45",
            "room": "B211", "term_number": 5}], "history": [{
            "code": "MA101", "course": "Giải tích 1", "date": "2024-10-07",
            "start": "13:30", "end": "15:15", "room": "A101", "term_number": 1}]},
        "exams": {"entries": [{"code": "IT204", "course": "Khai phá dữ liệu",
            "date": "2026-12-18", "start": "08:00", "end": "09:30",
            "room": "C201", "term_number": 5}], "history": [{
            "code": "MA101", "course": "Giải tích 1", "date": "2025-01-10",
            "start": "08:00", "end": "09:30", "room": "A202", "term_number": 1}]},
        "tuition": {"term": "Kỳ 5", "balance_vnd": 700_000, "history": tuition},
        "training": {"term": "Kỳ 4", "term_number": 4, "score": 90, "history": [
            {"term_number": 1, "term": "Kỳ 1", "score": 65},
            {"term_number": 2, "term": "Kỳ 2", "score": 74},
            {"term_number": 3, "term": "Kỳ 3", "score": 82},
            {"term_number": 4, "term": "Kỳ 4", "score": 90}]},
        "curriculum": {"program": "Hệ thống thông tin", "required_credits": 120,
            "current_term": 5, "courses": [prerequisite, {
                "code": "TE101", "course": "Pháp luật đại cương", "credits": 3,
                "term_number": 1, "year": 1, "kind": "required", "progress": "failed",
                "official_score": 3, "prerequisites": [], "unmet_prerequisites": []}]},
        "graduation": {"earned_credits": 6, "required_credits": 120,
            "remaining_credits": 114, "current_term": 5, "standard_terms": 8,
            "requirements": ["Hoàn thành Ngoại ngữ."], "missing_required": [prerequisite],
            "standards": [{"label": "Ngoại ngữ", "completed": False},
                          {"label": "Tin học", "completed": True}],
            "official_gpa": 3, "assessment": {"target_gpa": 3.2, "remaining_gpa_required": 3.211}},
        "announcements": {"titles": [row["title"] for row in announcements], "items": announcements},
        "awards": {"items": [{"term_number": 4, "term": "Kỳ 4",
            "title": "Học bổng khuyến khích học tập loại Khá", "amount_vnd": 4_500_000}]},
        "warnings": {"items": [
            {"term_number": 1, "term": "Kỳ 1", "title": "Cảnh báo kết quả học tập mức 1",
             "status": "Đã khắc phục sau kỳ học lại"},
            {"term_number": 3, "term": "Kỳ 3", "title": "Nhắc tiến độ học tập",
             "status": "Đang theo dõi"}]},
        "decisions": {"items": [
            {"decision_no": "QĐ-1024/ĐH-CNTT", "date": "2024-08-20",
             "title": "Công nhận sinh viên trúng tuyển", "category": "Công tác sinh viên", "status": "Hiệu lực"},
            {"decision_no": "QĐ-0215/ĐH-HV", "date": "2025-01-20",
             "title": "Cảnh báo học tập kỳ 1", "category": "Học vụ", "status": "Đã khắc phục"},
            {"decision_no": "QĐ-0842/ĐH-HB", "date": "2026-07-15",
             "title": "Cấp học bổng khuyến khích học tập", "category": "Học bổng", "status": "Đã chi trả"}]},
        "certificates": {"items": [
            {"name": "Chứng nhận Kỹ năng ứng dụng CNTT cơ bản", "provider": "Trung tâm Tin học",
             "issued_date": "2025-11-18", "score_or_level": "8.5/10", "status": "Đã xác thực"},
            {"name": "Chứng chỉ Giáo dục Quốc phòng và An ninh", "provider": "Trung tâm GDQP-AN",
             "issued_date": "2025-07-10", "score_or_level": "Đạt · 8.4/10", "status": "Đã xác thực"}]},
        "registration": {"plans": {
            "orientation": [["APP", "Phát triển ứng dụng"], ["DATA", "Phân tích dữ liệu"]],
            "major": [["SE", "Kỹ thuật phần mềm"]], "preference": [["IT204", "Khai phá dữ liệu"]]},
            "selections": {"orientation": {"code": "DATA", "date": "2026-11-24"}, "preference": None}},
    }


class API:
    def __init__(self, data):
        self.data = deepcopy(data)
        self.calls = []

    def read(self, tool):
        self.calls.append(tool)
        value = self.data[RESOURCES[tool].path]
        if isinstance(value, Exception):
            raise value
        return deepcopy(value), datetime(2026, 12, 6, 9, tzinfo=UTC)


def ask(question, data, *, context=None):
    api = data if isinstance(data, API) else API(data)
    request = AgentRequest(question=question, conversation_id=uuid4(), context=context)
    return list(run_turn(request, api))[-1]


def visible(response):
    return response.answer + "\n" + json.dumps([t.model_dump() for t in response.tables], ensure_ascii=False)


def has_number(response, number):
    """Match exact numeric table cells or common human-readable grouping."""
    if any(value == number for table in response.tables for row in table.rows for value in row):
        return True
    digits = str(number)
    pattern = r"(?<!\d)" + r"[ ,.]*".join(re.escape(d) for d in digits) + r"(?!\d)"
    return bool(re.search(pattern, response.answer))


@pytest.mark.parametrize("question,expected", [
    ("Ngày sinh trong hồ sơ của tôi là ngày nào?", "2006-09-16"),
    ("Lớp sinh viên của tôi là gì?", "HTTT-K65"),
    ("Email của tôi là gì?", "khue@example.edu.vn"),
    ("Số điện thoại trong hồ sơ của tôi?", "0901234567"),
    ("Địa chỉ trong hồ sơ của tôi?", "12 Phố Huế, Hà Nội"),
    ("Cố vấn học tập của tôi là ai?", "Nguyễn Văn An"),
])
def test_specific_profile_fields_are_not_dropped(portal_data, question, expected):
    response = ask(question, portal_data)
    assert response.status == "ok" and expected in visible(response)
    assert portal_data["profile"]["citizen_id"] not in visible(response)
    assert portal_data["profile"]["bank_account"] not in visible(response)


def test_multiple_profile_fields_are_all_answered(portal_data):
    response = ask("Ngày sinh, lớp và email của tôi?", portal_data)
    assert response.status == "ok"
    assert all(value in visible(response) for value in ("2006-09-16", "HTTT-K65", "khue@example.edu.vn"))


def test_generic_profile_does_not_dump_private_identifiers(portal_data):
    response = ask("Cho tôi xem thông tin hồ sơ sinh viên của tôi", portal_data)
    assert response.status == "ok" and "Vũ Minh Khuê" in visible(response)
    assert "001206009876" not in visible(response) and "9876543210123" not in visible(response)


@pytest.mark.parametrize("question,expected", [
    ("Số căn cước công dân trong hồ sơ của tôi?", "001206009876"),
    ("Số tài khoản ngân hàng trong hồ sơ của tôi?", "9876543210123"),
])
def test_private_identifiers_require_specific_self_query(portal_data, question, expected):
    response = ask(question, portal_data)
    assert response.status == "ok" and expected in visible(response)


def test_absent_profile_field_is_not_invented_or_replaced(portal_data):
    portal_data["profile"].pop("email")
    response = ask("Email của tôi là gì?", portal_data)
    assert response.status in {"partial", "insufficient_data"}
    assert "khue@example.edu.vn" not in visible(response)
    assert re.search("chưa|không.*cung cấp|thiếu", response.answer, re.I)


def test_tuition_due_date_and_balance_use_requested_term(portal_data):
    response = ask("Hạn nộp và số tiền học phí còn nợ kỳ 4 của tôi?", portal_data)
    assert response.status == "ok" and "2026-08-20" in visible(response)
    assert has_number(response, 280_000)
    assert not has_number(response, 700_000) and "2027-01-20" not in visible(response)


def test_tuition_charge_and_paid_amount_are_both_preserved(portal_data):
    response = ask("Học phí phải nộp và đã nộp kỳ 4 của tôi bao nhiêu?", portal_data)
    assert response.status == "ok"
    assert has_number(response, 9_000_000) and has_number(response, 8_720_000)


def test_missing_tuition_period_is_not_replaced_by_current_balance(portal_data):
    response = ask("Hạn nộp học phí kỳ 9 của tôi?", portal_data)
    assert not has_number(response, 700_000) and "2027-01-20" not in visible(response)
    assert re.search("chưa|không|0", response.answer, re.I)


def test_announcements_filter_both_category_and_date(portal_data):
    response = ask("Thông báo học vụ ngày 06/12/2026 có những gì?", portal_data)
    body = visible(response)
    assert response.status == "ok" and "Công bố lịch thi" in body and "Điều chỉnh phòng học" in body
    assert "Tiếp nhận minh chứng rèn luyện" not in body and "Đăng ký học phần" not in body


def test_announcements_count_respects_both_filters(portal_data):
    response = ask("Có bao nhiêu thông báo học vụ ngày 06/12/2026?", portal_data)
    assert response.status == "ok" and has_number(response, 2)


def test_announcements_title_filter_is_not_category_substitution(portal_data):
    response = ask("Thông báo về học bổng có những gì?", portal_data)
    assert "Kế hoạch học bổng" in visible(response)
    assert "Tiếp nhận minh chứng rèn luyện" not in visible(response)


def test_warning_history_uses_personal_records_not_only_rules(portal_data):
    response = ask("Tôi từng nhận cảnh báo học tập nào và đã khắc phục chưa?", portal_data)
    body = visible(response)
    assert response.status == "ok"
    assert "Cảnh báo kết quả học tập mức 1" in body and "Đã khắc phục sau kỳ học lại" in body
    assert "Nhắc tiến độ học tập" in body and "Đang theo dõi" in body
    assert any(RESOURCES[source.tool].path == "warnings" for source in response.live_sources)


def test_general_warning_rule_does_not_claim_personal_warning(portal_data):
    response = ask("Quy định cảnh báo kết quả học tập là gì?", portal_data)
    assert response.sources
    assert not any(RESOURCES[source.tool].path == "warnings" for source in response.live_sources)


def test_decision_lookup_preserves_number_date_and_status(portal_data):
    response = ask("Quyết định QĐ-0842/ĐH-HB của tôi ngày nào, trạng thái gì?", portal_data)
    body = visible(response)
    assert response.status == "ok"
    assert "QĐ-0842/ĐH-HB" in body and "2026-07-15" in body and "Đã chi trả" in body
    assert "QĐ-1024/ĐH-CNTT" not in body


def test_decision_status_filter_does_not_return_unrelated_decisions(portal_data):
    response = ask("Quyết định nào của tôi có trạng thái đã khắc phục?", portal_data)
    assert response.status == "ok" and "QĐ-0215/ĐH-HV" in visible(response)
    assert "QĐ-0842/ĐH-HB" not in visible(response) and "QĐ-1024/ĐH-CNTT" not in visible(response)


def test_certificate_provider_date_level_and_status_survive_projection(portal_data):
    response = ask("Chứng chỉ tin học của tôi do ai cấp, ngày cấp, điểm và trạng thái?", portal_data)
    body = visible(response)
    assert response.status == "ok"
    assert all(value in body for value in ("Trung tâm Tin học", "2025-11-18", "8.5/10", "Đã xác thực"))
    assert "Trung tâm GDQP-AN" not in body


def test_certificate_provider_filter_is_applied(portal_data):
    response = ask("Liệt kê chứng chỉ do Trung tâm GDQP-AN cấp cho tôi", portal_data)
    assert response.status == "ok" and "Trung tâm GDQP-AN" in visible(response)
    assert "Trung tâm Tin học" not in visible(response)


def test_registration_resolves_selected_code_to_name_and_date(portal_data):
    response = ask("Tôi đã đăng ký định hướng nào, vào ngày nào?", portal_data)
    body = visible(response)
    assert response.status == "ok" and "Phân tích dữ liệu" in body and "2026-11-24" in body
    assert "Phát triển ứng dụng" not in body


def test_null_registration_selection_is_not_registered(portal_data):
    response = ask("Tôi đã đăng ký nguyện vọng học phần nào?", portal_data)
    assert "Khai phá dữ liệu" not in visible(response)
    assert re.search("chưa|không", visible(response), re.I)


def test_course_history_retains_both_attempts(portal_data):
    response = ask("Các lần học EN101 của tôi có điểm bao nhiêu?", portal_data)
    assert response.status == "ok" and has_number(response, 5.5) and has_number(response, 7.8)
    assert "TE101" not in visible(response) and "MA101" not in visible(response)


def test_official_course_score_uses_best_attempt(portal_data):
    response = ask("Điểm chính thức hiện tại môn EN101 của tôi?", portal_data)
    assert response.status == "ok" and has_number(response, 7.8)
    assert not has_number(response, 5.5)


def test_pending_final_score_is_not_zero_or_old_course_score(portal_data):
    response = ask("Điểm cuối kỳ IT204 học kỳ 5 của tôi bao nhiêu?", portal_data)
    assert response.status in {"ok", "partial", "insufficient_data"}
    assert re.search("chưa|không.*công bố|thiếu", visible(response), re.I)
    assert not has_number(response, 7.8)


def test_unknown_course_does_not_return_whole_transcript(portal_data):
    response = ask("Điểm môn ZZ999 của tôi bao nhiêu?", portal_data)
    assert all(code not in visible(response) for code in ("EN101", "TE101", "MA101"))
    assert re.search("chưa|không|0", response.answer, re.I)


def test_current_debt_counts_courses_not_failed_history(portal_data):
    response = ask("Tôi còn nợ những môn nào hiện tại?", portal_data)
    assert response.status == "ok" and "TE101" in visible(response)
    assert "EN101" not in visible(response)


def test_historical_exam_lookup_reads_history_and_requested_term(portal_data):
    response = ask("Lịch thi MA101 học kỳ 1 của tôi ngày nào và phòng nào?", portal_data)
    assert response.status == "ok" and "2025-01-10" in visible(response) and "A202" in visible(response)
    assert "2026-12-18" not in visible(response)


def test_curriculum_course_prerequisites_are_answered_without_whole_plan(portal_data):
    response = ask("IT204 có những môn tiên quyết nào?", portal_data)
    assert response.status == "ok" and "IT101" in visible(response) and "MA101" in visible(response)
    assert "TE101" not in visible(response)


def test_graduation_standard_uses_explicit_completed_flag(portal_data):
    response = ask("Chuẩn đầu ra ngoại ngữ của tôi đã hoàn thành chưa?", portal_data)
    body = visible(response)
    assert "Ngoại ngữ" in body
    assert re.search("chưa|không|false", body, re.I)
    assert "Trung tâm Tin học" not in body


def many_awards(data):
    data = deepcopy(data)
    data["awards"]["items"] = [
        {"term_number": i + 1, "term": f"Kỳ {i + 1}",
         "title": f"Học bổng đợt {i + 1}", "amount_vnd": 100_000}
        for i in range(35)
    ]
    return data


def test_record_count_uses_all_validated_rows_before_display_limit(portal_data):
    response = ask("Tôi đã nhận bao nhiêu khoản học bổng?", many_awards(portal_data))
    assert response.status == "ok" and has_number(response, 35)


def test_money_sum_uses_all_validated_rows_before_display_limit(portal_data):
    response = ask("Tổng số tiền học bổng tôi đã nhận là bao nhiêu?", many_awards(portal_data))
    assert response.status == "ok" and has_number(response, 3_500_000)
    assert not has_number(response, 3_000_000)


@pytest.mark.parametrize("error,expected_status", [
    ("forbidden", "forbidden"), ("unavailable", "unavailable"), ("invalid_data", "unavailable"),
])
def test_failed_record_source_does_not_become_count_zero(portal_data, error, expected_status):
    api = API(portal_data)
    api.data["awards"] = PortalError(error)
    response = ask("Tôi đã nhận bao nhiêu khoản học bổng?", api)
    assert response.status == expected_status
    assert not has_number(response, 0)
    assert any(source.status == error for source in response.live_sources)


def test_authenticated_empty_records_have_grounded_zero_count(portal_data):
    portal_data["awards"] = {"items": []}
    response = ask("Tôi đã nhận bao nhiêu khoản học bổng?", portal_data)
    assert response.status == "ok" and has_number(response, 0)
    assert all(source.status == "ok" for source in response.live_sources)


def test_lookup_followup_reuses_filters_but_persists_no_student_values(portal_data):
    first = ask("Học phí kỳ 4 của tôi đã nộp bao nhiêu?", portal_data)
    second = ask("Còn hạn nộp?", portal_data, context=first.context)
    assert "2026-08-20" in visible(second) and "2027-01-20" not in visible(second)
    persisted = first.context.model_dump_json()
    for value in ("Vũ Minh Khuê", "001206009876", "9876543210123", "8720000", "2026-08-20"):
        assert value not in persisted


def test_more_than_four_resource_groups_are_reported_not_silently_discarded(portal_data):
    response = ask("Cho tôi hồ sơ, bảng điểm, học phí, điểm rèn luyện và các chứng chỉ của tôi", portal_data)
    assert response.status in {"partial", "insufficient_data"}
    assert re.search("4|bốn|giới hạn|chia|tách|nhiều nhóm", response.answer, re.I)


def test_other_student_lookup_is_rejected_before_any_tool(portal_data):
    api = API(portal_data)
    response = ask("Ngày sinh và email của sinh viên SV-DEMO-02?", api)
    assert response.status == "forbidden" and not api.calls and not response.tables


def test_partial_multi_resource_reply_keeps_known_facts_and_reports_failure(portal_data):
    api = API(portal_data)
    api.data["certificates"] = PortalError("forbidden")
    response = ask("Email và các chứng chỉ của tôi?", api)
    assert response.status == "partial" and "khue@example.edu.vn" in visible(response)
    assert any(source.status == "forbidden" for source in response.live_sources)


def test_field_queries_do_not_mutate_authenticated_payload(portal_data):
    api = API(portal_data)
    before = deepcopy(api.data)
    response = ask("Hạn nộp và số tiền học phí còn nợ kỳ 4 của tôi?", api)
    assert response.status == "ok" and api.data == before
