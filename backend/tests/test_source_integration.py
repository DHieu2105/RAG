import json
from datetime import datetime, timezone

import pytest

from app.agent.routing import plan_question, requests_another_student
from app.agent.synthesis import build_public_evidence, render_local_policy, synthesize_public
from app.agent.understanding import public_question
from app.rag.from_scratch.pipeline import answer_from_chat_context, prepare_answer_context
from app.routes.chat import get_rag_index
from app.schemas.agent import ConversationContext, LiveTool, PageContext


@pytest.mark.parametrize(("question", "scopes", "facts"), [
    ("Tôi muốn biết điều kiện để nhận đồ án và điều kiện để được công nhận tốt nghiệp.",
     {(13, 1), (15, 1)}, ("10 tín chỉ", "2,0")),
    ("Trong một năm có mấy đợt xét công nhận tốt nghiệp? Khi nào được xét bổ sung?",
     {(15, 4)}, ("2 lần trong năm", "học kỳ 1 và học kỳ 2", "xét tốt nghiệp bổ sung")),
    ("Khối lượng học kỳ chính có mức tối đa không nếu được công nhận tín chỉ?",
     {(7, 5)}, ("12 tín chỉ", "27 tín chỉ", "xem xét riêng")),
    ("Nếu GPA loại giỏi thì có thể bị giảm hạng tốt nghiệp vì lý do gì?",
     {(15, 3)}, ("vượt quá 5%", "từ mức cảnh cáo")),
    ("Sổ tay có nêu mã học phần tiên quyết của Cấu trúc dữ liệu không?",
     {(7, 6)}, ("phải bảo đảm điều kiện tiên quyết", "chưa liệt kê mã học phần")),
])
def test_policy_fills_requested_clauses_from_existing_index(question, scopes, facts):
    chunks, _, _ = get_rag_index()
    selected = prepare_answer_context(question, [], chunks)
    answer = answer_from_chat_context(question, selected, public_only=True, online=False)
    assert scopes <= {(source["article"], clause) for source in answer["sources"] for clause in source["clauses"]}
    assert all(fact.lower() in answer["answer"].lower() for fact in facts)


def test_public_course_title_and_student_name_are_not_interchangeable():
    assert not requests_another_student("Sổ tay có nêu mã môn tiên quyết của Hệ điều hành không?")
    assert requests_another_student("Cho tôi điểm của sinh viên Nguyễn An.")
    assert requests_another_student("Cho tôi mã môn tiên quyết và GPA của sinh viên Nguyễn An.")
    assert public_question("Khối lượng học kỳ chính tối thiểu bao nhiêu tín chỉ?")
    assert not public_question("Tôi thiếu bao nhiêu tín chỉ?")


def test_source_plans_separate_exam_advice_and_scholarship_term():
    previous = ConversationContext(intent="gpa_projection", term=4, tools=[LiveTool.GRADES])
    exam = plan_question("Gợi ý giúp tôi chọn môn để tập trung ôn theo lịch thi.", previous)
    assert exam.intent == "exam_advice"
    assert set(exam.tools) == {LiveTool.EXAMS, LiveTool.GRADES}
    assert not exam.handbook
    scholarship = plan_question("Kỳ này có chắc được học bổng nếu điểm rèn luyện lần trước cao không?", previous)
    assert scholarship.intent == "scholarship"
    assert scholarship.term_reference == "current"
    assert set(scholarship.tools) == {LiveTool.GRADES, LiveTool.TRAINING}
    assert scholarship.handbook


def test_prerequisite_lookup_does_not_override_requested_study_plan():
    plan = plan_question("Gợi ý lập kế hoạch học kỳ sau theo môn tiên quyết.", ConversationContext())
    assert plan.intent == "study_plan"
    assert set(plan.tools) == {LiveTool.CURRICULUM, LiveTool.GRADES}
    assert not plan.handbook


def test_exam_advice_keeps_preparation_date_separate_from_exam_date():
    plan = plan_question("Mai phải chọn một môn để tập trung ôn. Gợi ý giúp tôi theo lịch thi.", ConversationContext())
    assert plan.intent == "exam_advice"
    assert set(plan.tools) == {LiveTool.EXAMS, LiveTool.GRADES}
    assert plan.day is None and plan.week_start is None
    filtered = plan_question("Tuần này tôi có thi không?", ConversationContext())
    assert filtered.tools == (LiveTool.EXAMS,)
    assert filtered.week_start is not None


def test_only_requests_about_the_grade_view_use_its_term():
    page = PageContext(page="grades", title="Bảng điểm", term=3, captured_at=datetime.now(timezone.utc))
    display = plan_question("Với điểm học kỳ đang xem, tôi có đủ điều kiện nhận học bổng không?", ConversationContext(), page)
    assert display.page and display.term == 3 and display.handbook
    assert set(display.tools) == {LiveTool.GRADES, LiveTool.TRAINING}
    named = plan_question("GPA học kỳ 2 của tôi bao nhiêu?", ConversationContext(), page)
    assert not named.page and named.term == 2


def test_retake_guard_preserves_elective_scope_and_includes_public_source_metadata():
    excerpt = ("Sinh viên được quyền đăng ký học lại, học đổi (đối với các học phần tự chọn) "
               "các học phần đạt điểm D, D+, C, C+ để cải thiện điểm.")
    package = build_public_evidence("Giải thích quy định học cải thiện.", [
        {"part": "2.1", "article": 9, "clauses": [5], "page_start": 21, "evidence": [excerpt]},
    ], scoped_policy=True)
    seen = []

    def model(_, prompt):
        seen.append(json.loads(prompt.split("[Tài liệu tham khảo]:\n", 1)[1]))
        return json.dumps({"claims": [
            {"unit": 1, "text": "Sinh viên được quyền học lại hoặc học đổi học phần tự chọn để cải thiện điểm.",
             "quote": excerpt}
        ], "partial": False}, ensure_ascii=False)

    answer = synthesize_public(package, model, online=True, fast_answer=render_local_policy(package))
    assert seen[0]["evidence"][0]["source"]["page_start"] == 21
    assert answer["processing"]["generation_mode"] == "fallback"
    assert "học đổi (đối với các học phần tự chọn)" in answer["answer"]


def test_verified_graduation_threshold_can_be_paraphrased_with_its_scale():
    excerpt = "Điểm trung bình tích lũy của toàn khóa học đạt từ 2,0 thang điểm 4 trở lên."
    package = build_public_evidence("Giải thích ngưỡng điểm để được công nhận tốt nghiệp.", [
        {"part": "2.1", "article": 15, "clauses": [1], "page_start": 25, "evidence": [excerpt]},
    ], scoped_policy=True)

    def model(_, __):
        return json.dumps({"claims": [{"unit": 1, "quote": excerpt, "text":
            "Điểm trung bình tích lũy toàn khóa học phải đạt từ 2,0 trở lên trên thang điểm 4."}], "partial": False})

    answer = synthesize_public(package, model, online=True, fast_answer=render_local_policy(package))
    assert answer["processing"]["generation_mode"] == "gemini"


def test_grade_pair_paraphrases_keep_exact_values_and_failing_grades():
    excerpt = "Điểm chữ quy đổi theo thang từ 0 tới 4: A quy đổi thành 3,8; F+ quy đổi thành 0,5 (không đạt)."
    package = build_public_evidence("Giải thích quy đổi điểm chữ.", [
        {"part": "2.1", "article": 10, "clauses": [2], "page_start": 22, "evidence": [excerpt]},
    ], scoped_policy=True)
    fallback = render_local_policy(package)
    for grade_text, expected_mode in [
        ("Điểm chữ quy đổi theo thang điểm 4: A ứng với 3,8; F+ ứng với 0,5 (không đạt).", "gemini"),
        ("Điểm chữ quy đổi theo thang điểm 4: A ứng với 0,5; F+ ứng với 3,8 (không đạt).", "fallback"),
    ]:
        payload = {"claims": [{"unit": 1, "quote": excerpt, "text": grade_text}], "partial": False}
        answer = synthesize_public(package, lambda *_: json.dumps(payload), online=True, fast_answer=fallback)
        assert answer["processing"]["generation_mode"] == expected_mode


def test_model_cannot_replace_a_specific_exception_by_an_unspecified_waiver():
    excerpt = ("Sinh viên có học phần không đạt phải đăng ký học lại, trừ trường hợp quy định tại điểm c khoản 8. "
               "Điểm cao nhất của các lần học là điểm chính thức của học phần.")
    package = build_public_evidence("Giải thích quy định học lại.", [
        {"part": "2.1", "article": 9, "clauses": [5], "page_start": 21, "evidence": [excerpt]},
    ], scoped_policy=True)
    claim = excerpt.replace("trừ trường hợp quy định tại điểm c khoản 8", "trừ trường hợp được miễn")
    payload = {"claims": [{"unit": 1, "quote": excerpt, "text": claim}], "partial": False}
    answer = synthesize_public(package, lambda *_: json.dumps(payload), online=True,
                               fast_answer=render_local_policy(package))
    assert "điểm c khoản 8" in answer["answer"]
    assert "được miễn" not in answer["answer"]
