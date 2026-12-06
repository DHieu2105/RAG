"""Regression cases for incorrect routing, unsupported claims and academic facts."""

from datetime import UTC, datetime
from unittest.mock import patch
from uuid import uuid4

import pytest

from app.agent.handbook import answer_handbook
from app.agent.live_data import read_live
from app.agent.routing import plan_question
from app.agent.service import _recommend, run_turn
from app.rag.from_scratch.index_store import load_index
from app.rag.from_scratch.pipeline import (
    INVALID_CITATION_ANSWER,
    NO_RELEVANT_DOCUMENT_ANSWER,
    AnswerState,
    _filter_supporting_sources,
    _prepare_chat_context,
    answer_from_chat_context,
    chat_with_sources,
    classify_answer_state,
    extractive_answer,
    retrieve_for_chat,
)
from app.schemas.agent import AgentRequest, ConversationContext, HandbookTopic, LiveTool
from app.schemas.chat import ChatResponse


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("UNIGUIDE_AGENT_MODEL_ENABLED", "0")
    monkeypatch.setenv("UNIGUIDE_AGENT_HANDBOOK_ONLINE", "0")


def chunk(text, **metadata):
    return {"part": "2.1", "article": 7, "clauses": [1], "page_start": 20,
            "page_end": 20, "text": text, **metadata}


@pytest.mark.parametrize("citation", [
    "Khoản 1 Điều 7, Phần 9.9, Trang 20",
    "Khoản 1 Điều 7, Trang 99",
    "Khoản 2 Điều 7, Trang 20",
    "Khoản 1, 2 Điều 7, Trang 20",
    "Khoản 1 Điều 7, Trang 20–99",
])
def test_citation_must_match_all_metadata(citation):
    docs = [chunk("1. Mỗi học kỳ chính sinh viên đăng ký tối thiểu 12 tín chỉ.")]
    answer = f"- Mỗi học kỳ chính sinh viên đăng ký tối thiểu 12 tín chỉ *({citation})*."
    assert _filter_supporting_sources(docs, answer) == []


def test_every_claim_number_must_be_supported():
    docs = [chunk("1. Sinh viên đăng ký tối thiểu 12 tín chỉ và tối đa 25 tín chỉ.")]
    answer = "- Sinh viên đăng ký tối thiểu 12 tín chỉ và tối đa 99 tín chỉ *(Điều 7, Trang 20)*."
    assert _filter_supporting_sources(docs, answer) == []


def test_number_substrings_are_not_evidence():
    docs = [chunk("1. Sinh viên đăng ký tối thiểu 12 tín chỉ.")]
    assert _filter_supporting_sources(docs, "- Sinh viên đăng ký tối thiểu 2 tín chỉ *(Điều 7, Trang 20)*.") == []


def test_claim_cannot_borrow_evidence_from_another_clause():
    docs = [chunk("1. Sinh viên đăng ký tối thiểu 12 tín chỉ.\n2. Sinh viên đăng ký tối đa 25 tín chỉ.", clauses=[1, 2])]
    assert _filter_supporting_sources(docs, "- Sinh viên đăng ký tối đa 25 tín chỉ *(Khoản 1 Điều 7, Trang 20)*.") == []


@pytest.mark.parametrize("claim", [
    "Sinh viên đăng ký tối đa 12 tín chỉ",  # Number exists, bound is wrong.
    "Sinh viên được học 12 năm",  # Number exists, unit is wrong.
    "Sinh viên đăng ký tối thiểu 12 tín chỉ *(Điều 99, Trang 99)*",  # One fake citation among two.
])
def test_same_number_is_not_enough_to_verify_a_rule(claim):
    docs = [chunk("1. Sinh viên đăng ký tối thiểu 12 tín chỉ và tối đa 25 tín chỉ.")]
    assert _filter_supporting_sources(docs, f"- {claim} *(Điều 7, Trang 20)*.") == []


def test_one_valid_claim_does_not_authorize_an_unsupported_answer():
    docs = [chunk("1. Mỗi học kỳ chính sinh viên đăng ký tối thiểu 12 tín chỉ.")]
    answer = ("- Mỗi học kỳ chính sinh viên đăng ký tối thiểu 12 tín chỉ *(Điều 7, Trang 20)*.\n"
              "Nhà trường cấp laptop miễn phí cho toàn bộ sinh viên.")
    with patch("app.rag.from_scratch.pipeline.generate_answer", return_value=answer):
        response = answer_from_chat_context("Số tín chỉ đăng ký là bao nhiêu?", docs)
    assert response == {"answer": INVALID_CITATION_ANSWER, "sources": []}


@pytest.mark.parametrize("joiner", [" ", "\n### "])
def test_unsupported_sentence_cannot_hide_in_a_bullet_or_heading(joiner):
    docs = [chunk("1. Mỗi học kỳ chính sinh viên đăng ký tối thiểu 12 tín chỉ.")]
    answer = ("- Mỗi học kỳ chính sinh viên đăng ký tối thiểu 12 tín chỉ *(Điều 7, Trang 20)*."
              + joiner + "Nhà trường cấp laptop miễn phí cho toàn bộ sinh viên.")
    with patch("app.rag.from_scratch.pipeline.generate_answer", return_value=answer):
        response = answer_from_chat_context("Số tín chỉ đăng ký là bao nhiêu?", docs)
    assert response == {"answer": INVALID_CITATION_ANSWER, "sources": []}


def test_refusal_cannot_smuggle_an_unsupported_conclusion():
    answer = "Không tìm thấy thông tin liên quan trong sổ tay sinh viên. Bạn chắc chắn đủ điều kiện tốt nghiệp."
    with patch("app.rag.from_scratch.pipeline.generate_answer", return_value=answer):
        response = answer_from_chat_context("Số tín chỉ đăng ký là bao nhiêu?", [chunk("Tối thiểu 12 tín chỉ.")])
    assert response == {"answer": NO_RELEVANT_DOCUMENT_ANSWER, "sources": []}


@pytest.mark.parametrize("model_result", [
    "Nhà trường cấp laptop miễn phí.",
    "Không tìm thấy thông tin liên quan trong sổ tay sinh viên.",
    RuntimeError("provider unavailable"),
])
def test_public_chat_keeps_original_evidence_when_generation_fails(model_result):
    docs = [chunk("1. Mỗi học kỳ chính sinh viên đăng ký tối thiểu 12 tín chỉ.")]
    generate = patch("app.rag.from_scratch.pipeline.generate_answer",
                     **({"side_effect": model_result} if isinstance(model_result, Exception)
                        else {"return_value": model_result}))
    with patch("app.rag.from_scratch.pipeline.retrieve_for_chat", return_value=docs), generate:
        response = chat_with_sources("Mỗi học kỳ đăng ký tối thiểu bao nhiêu tín chỉ?", docs, object(), [])
    assert classify_answer_state(response["answer"]) == AnswerState.EXTRACTIVE
    assert "12 tín chỉ" in response["answer"] and "laptop" not in response["answer"]
    assert response["sources"][0]["evidence"] == [docs[0]["text"]]


def test_excerpts_prefer_the_governing_article_over_a_passing_mention():
    docs = [
        chunk("Sinh viên được cấp trợ cấp xã hội vẫn được xét học bổng.", article=1,
              article_title="Học bổng khuyến khích học tập"),
        chunk("Sinh viên thuộc đối tượng được cấp trợ cấp xã hội theo hồ sơ minh chứng.", article=4,
              article_title="Các đối tượng sinh viên được cấp trợ cấp xã hội"),
    ]
    response = extractive_answer("Ai được cấp trợ cấp xã hội?", docs)
    assert response and [s["article"] for s in response["sources"]] == [4]


@pytest.mark.parametrize("question", [
    "Trường có cấp laptop miễn phí cho sinh viên không?",
    "Sinh viên có được đi du lịch Nhật Bản miễn phí không?",
    "Tôi còn nợ môn nào?",  # A handbook must never invent an individual transcript.
])
def test_real_index_does_not_answer_unrelated_or_personal_questions(question):
    chunks, vectorizer, vectors = load_index()
    selected = retrieve_for_chat(question, chunks, vectorizer, vectors, validate_relevance=True)
    response = answer_handbook(question, _prepare_chat_context(selected, chunks))
    assert response.sources == []
    assert response.answer == NO_RELEVANT_DOCUMENT_ANSWER


def test_compound_policy_question_keeps_both_sources():
    question = "Điều kiện học bổng và tốt nghiệp là gì?"
    chunks, vectorizer, vectors = load_index()
    selected = retrieve_for_chat(question, chunks, vectorizer, vectors, validate_relevance=True)
    response = answer_handbook(question, _prepare_chat_context(selected, chunks))
    assert {s.part for s in response.sources} >= {"2.5", "2.1"}


def test_compound_question_can_share_one_article():
    question = "Khi nào sinh viên bị cảnh báo học tập và buộc thôi học?"
    chunks, vectorizer, vectors = load_index()
    selected = retrieve_for_chat(question, chunks, vectorizer, vectors, validate_relevance=True)
    response = answer_handbook(question, _prepare_chat_context(selected, chunks))
    assert response.sources
    assert set().union(*(set(s.clauses) for s in response.sources)) >= {1, 2, 3}


@pytest.mark.parametrize("question", [
    "GPA tối thiểu để xét học bổng là bao nhiêu?",
    "GPA toi thieu de xet hoc bong la bao nhieu?",
    "Khi nào sinh viên bị buộc thôi học?",
    "Điểm thấp quá thì có bị đuổi học không?",
    "Tôi có thuộc đối tượng được miễn học phí không?",
])
def test_real_policy_questions_keep_the_governing_source(question):
    chunks, vectorizer, vectors = load_index()
    selected = retrieve_for_chat(question, chunks, vectorizer, vectors, validate_relevance=True)
    response = answer_handbook(question, _prepare_chat_context(selected, chunks))
    assert response.sources


@pytest.mark.parametrize("question,tools,handbook", [
    ("GPA tối thiểu để xét học bổng là bao nhiêu?", set(), True),
    ("Với kết quả này tôi tốt nghiệp được chưa?", {LiveTool.GRADUATION, LiveTool.GRADES}, True),
    ("Tôi còn nợ môn nào?", {LiveTool.GRADES}, False),
    ("Tôi nên cải thiện môn nào?", {LiveTool.GRADES}, True),
])
def test_source_selection_matches_actual_intent(question, tools, handbook):
    plan = plan_question(question, ConversationContext())
    assert set(plan.tools) == tools
    assert plan.handbook == handbook


class GradeAPI:
    def read(self, tool):
        return {"gpa": 2.5, "earned_credits": 3, "courses": [
            {"code": "A", "course": "Môn A", "credits": 3, "score": 3, "passed": False},
            {"code": "A", "course": "Môn A", "credits": 3, "score": 7, "passed": True},
            {"code": "B", "course": "Môn B", "credits": 2, "score": 3, "passed": False},
        ]}, datetime.now(UTC)


def test_current_debt_excludes_failures_already_passed_on_retake():
    plan = plan_question("Tôi còn nợ môn nào?", ConversationContext())
    result = read_live(GradeAPI(), LiveTool.GRADES, plan)
    assert result.analysis_fields["failed_courses"] == 1
    assert result.table and [row[0] for row in result.table.rows] == ["B"]


def test_failed_history_remains_available_without_inflating_current_debt():
    plan = plan_question("Tôi đã từng trượt môn nào?", ConversationContext())
    result = read_live(GradeAPI(), LiveTool.GRADES, plan)
    assert result.table and [row[0] for row in result.table.rows] == ["A", "B"]
    assert result.analysis_fields["failed_courses"] == 1


def test_retake_advice_requires_policy_evidence():
    plan = plan_question("Tôi nên cải thiện môn nào?", ConversationContext())
    result = read_live(GradeAPI(), LiveTool.GRADES, plan)
    advice = _recommend("Tôi nên cải thiện môn nào?", plan, [result], ChatResponse(answer=""))
    assert "Chưa đủ" in advice
    assert "nhóm D" not in advice


def test_general_followup_does_not_keep_personal_tools():
    previous = ConversationContext(tools=[LiveTool.GRADES, LiveTool.TRAINING], handbook_topic=HandbookTopic.SCHOLARSHIP)
    plan = plan_question("Vậy điều kiện chung là gì?", previous)
    assert plan.handbook and not plan.tools
    assert plan.topic == HandbookTopic.SCHOLARSHIP


def test_model_cannot_remove_rules_from_an_eligibility_question(monkeypatch):
    monkeypatch.setenv("UNIGUIDE_AGENT_MODEL_ENABLED", "1")
    with patch("app.agent.routing._model_plan", return_value=((), False, None, False)):
        plan = plan_question("Với kết quả này tôi tốt nghiệp được chưa?", ConversationContext())
    assert plan.handbook
    assert set(plan.tools) == {LiveTool.GRADUATION, LiveTool.GRADES}


@pytest.mark.parametrize("question,expected", [
    ("Tôi nên cải thiện môn nào?", "partial"),
    ("Quy định xét học bổng như thế nào?", "unavailable"),
])
def test_handbook_outage_preserves_live_facts_and_reports_unavailability(question, expected):
    with patch("app.agent.service.search_student_handbook", side_effect=OSError("index unavailable")):
        response = list(run_turn(AgentRequest(question=question, conversation_id=uuid4()), GradeAPI()))[-1]
    assert response.status == expected
    assert "Không thể tra cứu sổ tay" in response.answer
    assert not response.sources
    if expected == "partial":
        assert response.tables and "2.50/4" in response.answer
