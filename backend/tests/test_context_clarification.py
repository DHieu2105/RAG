from unittest.mock import patch
from app.routes.chat import chat_endpoint
from app.schemas.chat import ChatRequest
from app.agent.web_context import clarify_handbook_question


def test_multiple_antecedents_do_not_retrieve():
    with patch('app.routes.chat.get_rag_index') as index:
        result = chat_endpoint(ChatRequest(question='Điều kiện đó là gì?', history=[
            {'role': 'user', 'content': 'Học bổng và tốt nghiệp cần gì?'},
        ]))
    assert 'học bổng hay tốt nghiệp' in result.answer
    index.assert_not_called()


def test_missing_antecedent_asks_for_subject():
    assert clarify_handbook_question('Quy định đó thì sao?', [])


def test_clear_reference_does_not_ask_unnecessarily():
    assert clarify_handbook_question('Điều kiện đó là gì?', [
        {'role': 'user', 'content': 'Học bổng cần gì?'},
    ]) is None
