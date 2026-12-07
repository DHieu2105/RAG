from unittest.mock import patch
from app.agent.user_action import classify_action, explanation, split_requests
from app.agent.web_context import resolve_handbook_question
from app.agent.answer_contract import checked_answer, focused_excerpt
from app.agent.routing import plan_question
from app.schemas.agent import ConversationContext, LiveTool
from app.schemas.chat import ChatRequest
from app.routes.chat import chat_endpoint


def test_analysis_is_not_formula():
    q = 'Giải thích vì sao GPA của tôi thấp'
    assert classify_action(q).action == 'analyze'
    assert explanation(q) is None
    plan = plan_question(q, ConversationContext(), permit_model=False)
    assert LiveTool.GRADES in plan.tools
    assert plan.intent == 'gpa_impact' or (plan.analysis and plan.analysis.operation == 'gpa_impact')


def test_compound_does_not_drop_second_request():
    q = 'Cách tính GPA và tôi còn nợ học phí không?'
    assert len(split_requests(q)) == 2
    assert explanation(q) is None
    result = chat_endpoint(ChatRequest(question=q))
    assert 'Σ' in result.answer
    assert 'không có quyền truy cập' in result.answer


def test_multiturn_rank_survives_refinement_and_changes():
    history = [{'role': 'user', 'content': 'Điều kiện học bổng loại giỏi kỳ 3?'}]
    q = 'Điểm rèn luyện cần bao nhiêu?'
    result = resolve_handbook_question(q, history)
    assert 'học bổng' in result and 'loại giỏi' in result and 'học kỳ 3' in result
    history.append({'role': 'user', 'content': q})
    result = resolve_handbook_question('Còn loại xuất sắc thì sao?', history)
    assert 'loại xuất sắc' in result and 'loại giỏi' not in result
    assert '(Về' not in resolve_handbook_question('Quy định học phí?', history)


def test_excerpt_preserves_whole_exception():
    text = '1. Quy định: a) Học phí cần đóng đúng hạn. b) Học bổng loại giỏi cần rèn luyện tốt, trừ trường hợp có quyết định khác. c) Tốt nghiệp cần đủ tín chỉ.'
    focused = focused_excerpt('Học bổng loại giỏi?', text)
    assert 'trừ trường hợp có quyết định khác.' in focused
    assert 'Học phí' not in focused
    assert focused_excerpt('Tất cả điều kiện học bổng?', text) == text


def test_incomplete_explanation_is_marked():
    assert 'chưa giải thích đủ' in checked_answer('Cách tính GPA?', '3,2/4')
    assert checked_answer('GPA của tôi?', '3,2/4') == '3,2/4'
