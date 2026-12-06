from datetime import UTC, datetime

import pytest

from app.agent import agentic
from app.agent.agentic import AgentFailure, AnswerBlock, Decision
from app.agent.agentic_input import projected_question, request_package
from app.agent.agentic_tools import ToolCall, ToolExecutor
from app.agent.student_api import PortalError
from app.rag.from_scratch.llm import GeminiFailure
from app.schemas.agent import ConversationContext


def test_projection_preserves_operators_and_discards_identifiers():
    clean = projected_question("Tại sao GPA 3.2 tăng khi chỉ cải thiện 2 môn, tính đến kỳ 3?")
    assert all(piece in clean for piece in ("tai sao", "3.2", "chi cai thien 2 mon", "tinh den ky 3"))
    assert not projected_question("GPA của Nguyễn Văn An, mã sinh viên 123456?")
    assert "nguyen" not in projected_question("So sánh GPA kỳ 1 và kỳ 2 cho Nguyễn Văn An")
    assert "23915570" not in projected_question("GPA kỳ 2 của tôi bao nhiêu 23915570?")
    assert request_package("GPA của tôi là bao nhiêu?", ConversationContext(), None, fixture=False) is None


class Portal:
    scopes = frozenset({"grades:read", "curriculum:read"})

    def __init__(self, *, attested=True):
        self.attested = attested

    def verified_fixture(self, _tools):
        return self.attested

    def read(self, tool):
        if tool == "get_curriculum":
            return {"program": "Fixture", "required_credits": 120}, datetime.now(UTC)
        return {"gpa": 2.5, "earned_credits": 12}, datetime.now(UTC)


def test_tools_validate_arguments_permissions_and_provenance():
    tools = ToolExecutor(Portal(attested=False))
    assert tools.execute([ToolCall(name="graduation"), ToolCall(name="grades", query="outside scope")], budget=2) == 0
    assert tools.execute([ToolCall(name="grades")], budget=1) == 1
    assert tools.provenance_lost and not tools.items
    assert tools.execute([ToolCall(name="grades")], budget=1) == 0


def test_executor_records_missing_source_and_accepts_followup_tool():
    tools = ToolExecutor(Portal())
    tools.execute([ToolCall(name="grades"), ToolCall(name="credits", mode="retake")], budget=4)
    assert any(row.values.get("need") == ["curriculum_or_graduation"] for row in tools.items)
    tools.execute([ToolCall(name="curriculum"), ToolCall(name="credits")], budget=4)
    assert any(row.values.get("program_credits") == 120 for row in tools.items)


def test_verifier_checks_numbers_and_discards_unsupported_optional_inference():
    tools = ToolExecutor(Portal())
    tools.add("period", {"term": 2, "gpa": 2.5}, None)
    good = AnswerBlock(kind="fact", text="GPA học kỳ 2 là 2,50/4.", refs=["E1"])
    bad = AnswerBlock(kind="inference", text="Bạn chăm chỉ hơn nên GPA đã tăng.", refs=["E1"])
    assert agentic.verify([good, bad], tools, "gpa hoc ky", partial=False)[0] == good.text
    assert agentic.verify([good.model_copy(update={"text": "GPA học kỳ 2 là 3,50/4."})], tools, "gpa hoc ky", partial=False) is None


@pytest.mark.parametrize("reason", ["rate_limit", "network"])
def test_agent_stops_after_provider_failure(monkeypatch, reason):
    calls = []

    def fail(*args, **kwargs):
        calls.append(kwargs)
        raise GeminiFailure(reason)

    monkeypatch.setattr(agentic, "_request_gemini", fail)
    with pytest.raises(AgentFailure) as failure:
        list(agentic.solve({"question": "gpa", "access": "attested_fixture"}, ToolExecutor(Portal())))
    assert failure.value.reason == reason and len(calls) == 1 and not calls[0]["retry"]


def test_tool_timeout_can_produce_explicit_partial_answer(monkeypatch):
    class TimeoutPortal(Portal):
        def read(self, tool):
            raise PortalError("timeout")

    decisions = iter([
        Decision(tools=[ToolCall(name="grades")]),
        Decision(answer=[AnswerBlock(kind="missing", text="Chưa có bảng điểm để đánh giá học tập.", refs=[])], partial=True),
    ])
    monkeypatch.setattr(agentic, "_model_turn", lambda _payload: next(decisions))
    events = list(agentic.solve({"question": "gpa", "access": "attested_fixture"}, ToolExecutor(TimeoutPortal())))
    assert events[-1][0].partial and not events[-1][2]
