from unittest.mock import patch
from app.agent.user_action import classify_action, explanation, current_request
from app.agent.web_context import resolve_handbook_question
from app.agent.routing import plan_question
from app.schemas.agent import ConversationContext, HandbookTopic, LiveTool
from app.schemas.chat import ChatRequest
from app.routes.chat import chat_endpoint


def test_decline_explanation_uses_grades():
    q = 'Giải thích GPA của tôi giảm so với kỳ trước'
    assert explanation(q) is None
    assert classify_action(q).action == 'analyze'
    assert LiveTool.GRADES in plan_question(q, ConversationContext(), permit_model=False).tools


def test_correction_does_not_request_records():
    q = 'Tôi hỏi điều kiện học bổng, không hỏi GPA'
    assert current_request(q) == 'Tôi hỏi điều kiện học bổng'
    plan = plan_question(q, ConversationContext(intent='grade_summary'), permit_model=False)
    assert not plan.tools and plan.topic == HandbookTopic.SCHOLARSHIP
    assert current_request('Tôi có đủ điều kiện không?') == 'Tôi có đủ điều kiện không?'


def test_relative_period_moves_once_and_keeps_topic():
    history = [{'role': 'user', 'content': 'Học bổng loại giỏi kỳ 3?'}]
    result = resolve_handbook_question('Còn kỳ trước?', history)
    assert 'học kỳ 2' in result and 'học kỳ 3' not in result
    history.append({'role': 'user', 'content': 'Còn kỳ trước?'})
    result = resolve_handbook_question('Còn kỳ trước?', history)
    assert 'học kỳ 1' in result and 'học kỳ 2' not in result


def test_school_formula_reads_handbook_instead_of_template():
    q = 'Cách tính GPA theo sổ tay của trường?'
    assert explanation(q) is None
    with (patch('app.routes.chat.get_rag_index', return_value=([], object(), [])),
          patch('app.routes.chat.get_bm25_index'),
          patch('app.routes.chat.rag_chat', return_value='Chưa tìm được căn cứ công thức.') as rag):
        result = chat_endpoint(ChatRequest(question=q))
    rag.assert_called_once()
    assert '3,4/4' not in result.answer
