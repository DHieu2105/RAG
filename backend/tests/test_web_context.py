from unittest.mock import patch

import pytest

from app.agent.web_context import resolve_handbook_question
from app.routes.chat import chat_endpoint
from app.schemas.chat import ChatRequest


@pytest.mark.parametrize("question,history,expected", [
    ("Còn loại xuất sắc thì sao?", [{"role": "user", "content": "Điều kiện học bổng loại giỏi?"}], "học bổng"),
    ("Tóm tắt lại", [{"role": "user", "content": "Quy định tốt nghiệp?"}], "tốt nghiệp"),
    ("Còn loại xuất sắc thì sao?", [{"role": "assistant", "content": "học bổng"}], None),
    ("Còn loại xuất sắc thì sao?", [{"role": "user", "content": "Học bổng và tốt nghiệp?"}], None),
    ("Còn loại xuất sắc thì sao?", [{"role": "user", "content": "Học bổng?"}, {"role": "user", "content": "Thời tiết hôm nay?"}], None),
    ("Còn học phí thì sao?", [{"role": "user", "content": "Học bổng?"}], None),
    ("Viết chương trình Python", [{"role": "user", "content": "Học bổng?"}], None),
    ("Còn loại xuất sắc thì sao?", [{"role": "user", "content": "Học bổng?"}, {"role": "user", "content": "ok"}], "học bổng"),
    ("Còn loại xuất sắc thì sao?", [{"role": "user", "content": "Học bổng?"}, {"role": "user", "content": "Điều kiện tốt nghiệp?"}], "tốt nghiệp"),
])
def test_topic_resolution(question, history, expected):
    result = resolve_handbook_question(question, history)
    if expected:
        assert result.endswith(f"(Về {expected})")
    else:
        assert "(Về " not in result


def test_followup_retrieves_evidence_instead_of_using_smalltalk():
    with (
        patch("app.routes.chat.get_rag_index", return_value=([], object(), [])),
        patch("app.routes.chat.get_bm25_index"),
        patch("app.routes.chat.rag_chat", return_value="Có căn cứ.") as rag,
        patch("app.routes.chat.conversational_llm_reply") as smalltalk,
    ):
        response = chat_endpoint(ChatRequest(question="Tóm tắt lại", history=[
            {"role": "user", "content": "Điều kiện học bổng?"},
            {"role": "assistant", "content": "Thông tin cũ có thể sai."},
        ]))
    assert response.answer == "Có căn cứ."
    assert "học bổng" in rag.call_args.args[0]
    smalltalk.assert_not_called()
