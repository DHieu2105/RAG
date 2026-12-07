from unittest.mock import patch
import pytest
from app.agent.user_action import classify_action, explanation
from app.agent.routing import plan_question
from app.routes.chat import chat_endpoint
from app.schemas.chat import ChatRequest
from app.schemas.agent import ConversationContext


@pytest.mark.parametrize('question,action', [
    ('Cách tính GPA?', 'explain'), ('gpa tính sao', 'explain'),
    ('tính gpa ntn', 'explain'), ('điểm tb tính kiểu gì', 'explain'),
    ('GPA của tôi bao nhiêu?', 'lookup'), ('Sao GPA tôi thấp?', 'analyze'),
    ('Cần bao nhiêu điểm để GPA đạt 3,2?', 'simulate'),
    ('Điều kiện nhận học bổng?', 'policy'), ('Tôi đủ điều kiện học bổng chưa?', 'assess'),
    ('Học phí tính thế nào?', 'explain'), ('Tôi còn nợ học phí không?', 'lookup'),
])
def test_current_action(question, action):
    assert classify_action(question).action == action


def test_explanation_overrides_personal_history_without_loading_data():
    history = [{'role': 'user', 'content': 'GPA của tôi bao nhiêu?'},
               {'role': 'assistant', 'content': 'GPA 2,5'}]
    with patch('app.routes.chat.get_rag_index') as index:
        response = chat_endpoint(ChatRequest(question='tính gpa ntn', history=history))
    assert 'Σ' in response.answer and 'Ví dụ' in response.answer
    assert '2,5' not in response.answer
    index.assert_not_called()
    plan = plan_question('Cách tính GPA?', ConversationContext(intent='grade_summary'))
    assert not plan.tools and plan.handbook


def test_general_formula_is_not_invented_school_policy():
    for question in ['Cách tính GPA?', 'Học phí tính thế nào?']:
        answer = explanation(question)
        assert 'công thức chung' in answer.lower()
        assert 'giả định' in answer


def test_portal_explanation_does_not_read_student_records():
    from app.agent.service import run_turn
    from app.schemas.agent import AgentRequest, AgentResponse
    from unittest.mock import Mock
    api = Mock()
    events = list(run_turn(AgentRequest(question='gpa tính sao', conversation_id='00000000-0000-4000-8000-000000000001'), api))
    result = next(event for event in events if isinstance(event, AgentResponse))
    assert 'Σ' in result.answer
    assert result.context.intent is None
    assert api.mock_calls == []


def test_lookup_formula_then_explicit_lookup_keeps_current_action():
    assert classify_action('GPA của tôi bao nhiêu?').action == 'lookup'
    assert classify_action('tính gpa ntn').action == 'explain'
    assert classify_action('Còn GPA của tôi kỳ trước?').action == 'lookup'
