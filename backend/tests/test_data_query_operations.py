"""Public questions exercise predicates, period alignment, and safe follow-ups."""

from copy import deepcopy
import re

import pytest

from app.schemas.agent import LiveTool
from tests.test_data_coverage import ask, attempt, has_number, portal_data, visible


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("UNIGUIDE_AGENT_MODEL_ENABLED", "0")
    monkeypatch.setenv("UNIGUIDE_AGENT_HANDBOOK_ONLINE", "0")


@pytest.fixture
def periods(portal_data):
    """Add the missing calendar anchors without changing the official GPA."""
    data = deepcopy(portal_data)
    course = attempt("IT202", "Mạng máy tính", 7, 3, gp=3)
    data["grades"]["courses"].append(course)
    data["grades"]["earned_credits"] = 9
    data["graduation"].update(earned_credits=9, remaining_credits=111)
    data["grades"]["semesters"].extend([
        {"number": 2, "label": "Kỳ 2", "year": 1,
         "academic_year": "2024–2025", "semester_in_year": 2,
         "status": "no_record", "gpa": None, "earned_credits": 0,
         "starts_on": "2025-01-11", "courses": []},
        {"number": 3, "label": "2025–2026 · HK1 · Kỳ 3", "year": 2,
         "academic_year": "2025–2026", "semester_in_year": 1,
         "status": "completed", "gpa": 3, "earned_credits": 3,
         "starts_on": "2025-08-24", "courses": [course]},
    ])
    data["grades"]["semesters"].sort(key=lambda row: row["number"])
    return data


def table_rows(response, tool):
    return [row for table in response.tables if table.tool == tool for row in table.rows]


def test_total_score_range_uses_both_bounds_and_official_attempt(portal_data):
    response = ask("Môn nào có điểm tổng kết từ 6 đến 8?", portal_data)
    body = visible(response)
    assert response.status in {"ok", "partial"}
    assert "EN101" in body and "MA101" in body
    assert "TE101" not in body and not has_number(response, 5.5)


def test_reversed_score_range_requests_clarification(portal_data):
    response = ask("Môn nào có điểm tổng kết từ 8 đến 6?", portal_data)
    assert response.status == "insufficient_data"
    assert not response.tables
    assert re.search("khoảng|bắt đầu|nhỏ|lớn|thấp|cao|hợp lệ", response.answer, re.I)


def test_final_score_predicate_does_not_use_total_or_all_courses(portal_data):
    response = ask("Môn nào có điểm cuối kỳ dưới 5?", portal_data)
    body = visible(response)
    assert response.status in {"ok", "partial"}
    assert "TE101" in body and "EN101" not in body and "MA101" not in body


def test_count_of_final_scores_applies_the_complete_range(portal_data):
    response = ask("Đếm số học phần có điểm cuối kỳ từ 6 đến 8", portal_data)
    assert response.status in {"ok", "partial"}
    assert table_rows(response, LiveTool.GRADES) == [[2]]


def test_credit_and_score_constraints_remain_distinct(portal_data):
    response = ask("Môn nào có tín chỉ từ 3 và điểm tổng kết trên 7?", portal_data)
    body = visible(response)
    assert response.status in {"ok", "partial"}
    assert "EN101" in body and "MA101" not in body and "TE101" not in body


def test_gpa_and_training_read_both_resources_without_score_pollution(portal_data):
    response = ask("GPA và điểm rèn luyện kỳ 4 của tôi?", portal_data)
    assert response.status == "ok"
    assert {source.tool for source in response.live_sources} == {LiveTool.GRADES, LiveTool.TRAINING}
    assert has_number(response, 90)
    grades = [table for table in response.tables if table.tool == LiveTool.GRADES]
    assert grades and "3.00/4" in str(grades[0].rows)
    assert all("Điểm tổng kết" not in column for table in grades for column in table.columns)


def test_after_named_date_is_exclusive(portal_data):
    response = ask("Quyết định của tôi sau ngày 20/01/2025?", portal_data)
    body = visible(response)
    assert response.status == "ok" and "QĐ-0842/ĐH-HB" in body
    assert "QĐ-0215/ĐH-HV" not in body and "QĐ-1024/ĐH-CNTT" not in body


def test_before_calendar_year_does_not_mean_inside_that_year(portal_data):
    response = ask("Quyết định của tôi trước năm 2026?", portal_data)
    body = visible(response)
    assert response.status == "ok"
    assert "QĐ-0215/ĐH-HV" in body and "QĐ-1024/ĐH-CNTT" in body
    assert "QĐ-0842/ĐH-HB" not in body


def test_notice_categories_join_with_or_instead_of_and(portal_data):
    school = {"title": "Đón sinh viên đầu khóa", "category": "school", "date": "2026-12-06"}
    portal_data["announcements"]["items"].append(school)
    portal_data["announcements"]["titles"].append(school["title"])
    response = ask("Thông báo học vụ hoặc nhà trường ngày 06/12/2026?", portal_data)
    body = visible(response)
    assert response.status == "ok"
    assert "Công bố lịch thi" in body and school["title"] in body
    assert "Tiếp nhận minh chứng rèn luyện" not in body


def test_notice_followup_count_keeps_date_and_category(portal_data):
    first = ask("Thông báo học vụ ngày 06/12/2026?", portal_data)
    second = ask("Còn có bao nhiêu thông báo?", portal_data, context=first.context)
    assert second.status == "ok"
    assert table_rows(second, LiveTool.ANNOUNCEMENTS) == [[2]]


def test_warning_status_question_keeps_unresolved_records(portal_data):
    response = ask("Tôi từng nhận cảnh báo nào và đã khắc phục chưa?", portal_data)
    body = visible(response)
    assert response.status == "ok"
    assert "Đã khắc phục sau kỳ học lại" in body and "Đang theo dõi" in body


def test_affirmative_warning_filter_excludes_unresolved_records(portal_data):
    response = ask("Liệt kê cảnh báo của tôi đã khắc phục", portal_data)
    body = visible(response)
    assert response.status == "ok" and "Cảnh báo kết quả học tập mức 1" in body
    assert "Nhắc tiến độ học tập" not in body


def test_active_decisions_exclude_expired_and_paid_records(portal_data):
    portal_data["decisions"]["items"].extend([
        {"decision_no": "QD-ACTIVE", "date": "2026-12-01", "title": "Quyết định đang áp dụng",
         "category": "Công tác sinh viên", "status": "Đang có hiệu lực"},
        {"decision_no": "QD-EXPIRED", "date": "2026-01-01", "title": "Quyết định đã chấm dứt",
         "category": "Công tác sinh viên", "status": "Hết hiệu lực"},
    ])
    response = ask("Quyết định nào của tôi còn hiệu lực?", portal_data)
    body = visible(response)
    assert response.status == "ok"
    assert "QĐ-1024/ĐH-CNTT" in body and "QD-ACTIVE" in body
    assert "QD-EXPIRED" not in body and "QĐ-0842/ĐH-HB" not in body


@pytest.mark.parametrize("question", [
    "Tôi có bao nhiêu quyết định không còn hiệu lực?",
    "Liệt kê cảnh báo của tôi không được khắc phục",
])
def test_unsupported_status_negation_never_returns_affirmative_records(portal_data, question):
    response = ask(question, portal_data)
    assert response.status == "insufficient_data" and not response.tables


@pytest.mark.parametrize("question", [
    "Điểm cuối kỳ môn Vật lý đại cương của tôi?",
    "Điểm cuối kỳ môn Tiếng Anh của tôi?",
    "Điểm cuối kỳ môn Tiếng Anh 1 và Vật lý đại cương của tôi?",
])
def test_unresolved_course_name_never_widens_into_the_transcript(portal_data, question):
    response = ask(question, portal_data)
    assert response.status == "insufficient_data" and not response.tables
    assert re.search("mã môn|tên đầy đủ", response.answer)


def test_personal_year_question_preserves_course_score_filter(periods):
    response = ask("Môn nào có điểm cuối kỳ dưới 5 năm nhất của tôi?", periods)
    body = visible(response)
    assert response.status == "ok" and "TE101" in body and has_number(response, 3)
    assert "EN101" not in body and "MA101" not in body


def test_personal_year_question_preserves_named_course(periods):
    response = ask("Điểm cuối kỳ môn Tiếng Anh 1 năm nhất của tôi?", periods)
    body = visible(response)
    assert response.status == "ok" and "EN101" in body and has_number(response, 5.5)
    assert "TE101" not in body and "MA101" not in body


def test_weekday_filter_applies_to_past_calendar_range(portal_data):
    portal_data["schedule"]["history"].append({
        "code": "TE101", "course": "Pháp luật đại cương", "date": "2024-10-08",
        "start": "08:00", "end": "09:45", "room": "A102", "term_number": 1,
    })
    response = ask("Lịch học thứ hai từ ngày 07/10/2024 đến ngày 13/10/2024?", portal_data)
    body = visible(response)
    assert response.status == "ok" and "MA101" in body and "2024-10-07" in body
    assert "TE101" not in body and "IT204" not in body


def test_local_semester_and_academic_year_resolve_the_global_term(periods):
    response = ask("GPA học kỳ 1 năm học 2025–2026 của tôi?", periods)
    body = visible(response)
    assert response.status == "ok" and "3.00/4" in body
    assert "1.83/4" not in body
    assert response.context.lookup and response.context.lookup.term == 3


def test_tuition_uses_the_same_local_to_global_period_mapping(periods):
    response = ask("Hạn nộp học phí học kỳ 1 năm học 2025–2026?", periods)
    body = visible(response)
    assert response.status == "ok" and "2026-01-20" in body
    assert "2025-01-20" not in body and "2026-08-20" not in body


def test_training_for_first_study_year_includes_both_terms(periods):
    response = ask("Điểm rèn luyện năm nhất của tôi?", periods)
    rows = table_rows(response, LiveTool.TRAINING)
    assert response.status == "ok" and len(rows) == 2
    assert has_number(response, 65) and has_number(response, 74)
    assert not has_number(response, 82) and not has_number(response, 90)


def test_completed_standards_filter_uses_the_boolean_flag(portal_data):
    response = ask("Các chuẩn đầu ra tôi đã hoàn thành?", portal_data)
    body = visible(response)
    assert response.status == "ok" and "Tin học" in body
    assert "Ngoại ngữ" not in body


def test_standard_status_question_does_not_filter_away_false(portal_data):
    response = ask("Chuẩn đầu ra ngoại ngữ của tôi đã hoàn thành chưa?", portal_data)
    body = visible(response)
    assert response.status == "ok" and "Ngoại ngữ" in body
    assert re.search("chưa hoàn thành|không|false", body, re.I)


@pytest.mark.parametrize("question,expected", [
    ("Ngày bắt đầu học kỳ 3 của tôi?", "2025-08-24"),
    ("Trạng thái học kỳ 3 của tôi?", "Đã có kết quả"),
    ("Nhãn học kỳ 3 của tôi?", "2025–2026 · HK1 · Kỳ 3"),
])
def test_semester_metadata_is_queryable_without_course_columns(periods, question, expected):
    response = ask(question, periods)
    assert response.status == "ok" and expected in visible(response)
    assert all("Mã học phần" not in table.columns for table in response.tables)


def test_missing_required_courses_include_credit_and_prerequisite_details(portal_data):
    response = ask("Các môn bắt buộc còn thiếu để tốt nghiệp có mã, tên, tín chỉ và tiên quyết gì?", portal_data)
    body = visible(response)
    assert response.status == "ok" and "IT204" in body
    assert "IT101" in body and "MA101" in body and "TE101" not in body
    assert has_number(response, 3)
    assert any(source.tool == LiveTool.GRADUATION for source in response.live_sources)


def test_global_gpa_and_course_component_share_one_complete_answer(portal_data):
    response = ask("GPA tích lũy và điểm cuối kỳ EN101 của tôi?", portal_data)
    body = visible(response)
    assert response.status == "ok" and "3.00/4" in body and has_number(response, 7.8)
    assert not has_number(response, 5.5) and "TE101" not in body


def test_named_course_followup_keeps_the_resolved_code(portal_data):
    first = ask("Điểm cuối kỳ môn Tiếng Anh 1 của tôi?", portal_data)
    assert first.context.lookup and first.context.lookup.course_code == "EN101"
    second = ask("Còn điểm chuyên cần?", portal_data, context=first.context)
    body = visible(second)
    assert second.status == "ok" and "EN101" in body and has_number(second, 7.8)
    assert "MA101" not in body and "TE101" not in body


def test_provider_selector_is_not_persisted_and_followup_requests_repeat(portal_data):
    first = ask("Liệt kê chứng chỉ do Trung tâm GDQP-AN cấp cho tôi", portal_data)
    assert first.status == "ok" and first.context.lookup and first.context.lookup.requires_repeat
    assert "Trung tâm GDQP-AN" not in first.context.model_dump_json()
    second = ask("Còn ngày cấp?", portal_data, context=first.context)
    assert second.status == "insufficient_data" and not second.tables
    assert re.search("nhắc lại|nêu lại|bộ lọc|lặp lại|đầy đủ", second.answer, re.I)


def test_decision_selector_is_not_persisted_and_followup_cannot_widen(portal_data):
    first = ask("Quyết định QĐ-0842/ĐH-HB của tôi ban hành ngày nào?", portal_data)
    assert first.status == "ok" and first.context.lookup and first.context.lookup.requires_repeat
    assert "QĐ-0842/ĐH-HB" not in first.context.model_dump_json()
    second = ask("Còn trạng thái?", portal_data, context=first.context)
    assert second.status == "insufficient_data" and not second.tables
    assert "QĐ-1024/ĐH-CNTT" not in visible(second)


def test_unknown_certificate_expiry_does_not_substitute_issue_date(portal_data):
    response = ask("Chứng chỉ của tôi hết hạn ngày nào?", portal_data)
    assert response.status in {"partial", "insufficient_data"}
    assert re.search("hết hạn|hiệu lực|chưa|không", response.answer, re.I)
    assert "2025-11-18" not in visible(response) and "2025-07-10" not in visible(response)


def test_unsupported_negated_numeric_filter_requests_clarification(portal_data):
    response = ask("Môn nào có điểm không trên 7?", portal_data)
    assert response.status == "insufficient_data" and not response.tables
    assert re.search("chưa.*hỗ trợ|khoảng|phủ định", response.answer, re.I)


def test_calendar_followup_keeps_date_and_filters_afternoon(portal_data):
    portal_data['schedule']['entries'].append({
        'code': 'IT212', 'course': 'Hệ quản trị cơ sở dữ liệu', 'date': '2026-12-07',
        'start': '13:30', 'end': '15:15', 'room': 'B312', 'term_number': 5,
    })
    first = ask('Lịch học ngày 07/12/2026 của tôi?', portal_data)
    second = ask('Còn buổi chiều thì sao?', portal_data, context=first.context)
    assert first.context.schedule_date.isoformat() == '2026-12-07'
    assert len(table_rows(first, LiveTool.SCHEDULE)) == 2
    assert len(table_rows(second, LiveTool.SCHEDULE)) == 1
    assert 'B312' in visible(second) and 'B211' not in visible(second)
    assert second.context.lookup.daypart == 'chieu'


@pytest.mark.parametrize('question', ['Ngày sinh của tôi?', 'Email của tôi?', 'Lớp sinh hoạt của tôi?'])
def test_public_handbook_web_redirects_personal_fields_to_authenticated_portal(question):
    from app.routes.chat import chat_endpoint
    from app.schemas.chat import ChatRequest
    response = chat_endpoint(ChatRequest(question=question))
    assert 'cổng sinh viên' in response.answer and 'đăng nhập' in response.answer
    assert not response.sources
