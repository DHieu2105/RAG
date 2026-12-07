from unittest.mock import Mock
from app.agent.answer_contract import finalize_response, missing_requirements
from app.agent.service import run_turn
from app.schemas.agent import AgentRequest, AgentResponse, ConversationContext
from app.schemas.chat import ChatRequest, ChatResponse, ChatSource
from app.routes.chat import chat_endpoint

ID = '00000000-0000-4000-8000-000000000001'


def test_formula_keeps_period_and_course_without_stale_intent():
    context = ConversationContext(term=3, course_code='EN101', intent='grade_summary')
    result = next(e for e in run_turn(AgentRequest(conversation_id=ID, question='Cách tính GPA?', context=context), Mock()) if isinstance(e, AgentResponse))
    assert result.context.term == 3 and result.context.course_code == 'EN101'
    assert result.context.intent is None
    assert context.intent == 'grade_summary'


def test_shared_request_covers_both_formulas():
    result = chat_endpoint(ChatRequest(question='Cách tính GPA và học phí?'))
    assert 'GPA =' in result.answer and 'Học phí =' in result.answer
    assert not missing_requirements('Cách tính GPA và học phí?', result.answer)


def test_question_heading_is_not_coverage():
    answer = '**GPA và học phí?**\nGPA là 3,0.'
    assert missing_requirements('GPA và học phí?', answer) == ['học phí']


def test_partial_answer_is_explicit():
    result = finalize_response('GPA và học phí?', AgentResponse(conversation_id=ID, query_type='hybrid', status='ok', answer='GPA là 3,0.'))
    assert result.status == 'partial' and 'học phí' in result.answer


def test_compact_view_retains_sources_and_labels_limits():
    evidence = 'Điều kiện học bổng gồm nhiều yêu cầu và ngoại lệ. ' * 50
    source = ChatSource(evidence=[evidence], page_start=45)
    result = finalize_response('Học bổng loại giỏi?', ChatResponse(answer='Thông tin mở đầu.\n\nHọc bổng loại giỏi cần rèn luyện tốt.\n\n' + evidence, sources=[source]))
    assert len(result.answer) < 1800
    assert 'chưa phải toàn bộ điều kiện' in result.answer
    assert result.sources[0].evidence == [evidence]
    full = finalize_response('Tất cả điều kiện học bổng?', ChatResponse(answer=evidence, sources=[source]))
    assert full.answer == evidence
