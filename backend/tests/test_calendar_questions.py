"""Calendar questions keep their date predicates through every routing path."""

from datetime import datetime, timedelta, timezone
import json

import pytest

from app.agent import data_queries, routing
from app.schemas.agent import LiveTool
from tests.test_data_coverage import API, ask, offline, portal_data, visible


@pytest.fixture
def calendar_data(portal_data, monkeypatch):
    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            instant = datetime(2026, 12, 6, 3, tzinfo=timezone.utc)
            return instant.astimezone(tz) if tz else instant.replace(tzinfo=None)

    monkeypatch.setattr(data_queries, "datetime", FixedDatetime)
    target = "2026-12-08"
    rows = [
        {"date": target, "start": "10:00", "end": "11:45", "code": "EN102",
         "course": "Tiếng Anh 2", "room": "D261"},
        {"date": target, "start": "13:30", "end": "15:15", "code": "IT211",
         "course": "An toàn thông tin", "room": "B211"},
    ]
    for offset in range(3, 73):
        rows.append({"date": (datetime(2026, 12, 6).date() + timedelta(days=offset)).isoformat(),
                     "start": "08:00", "end": "09:45", "code": "IT204",
                     "course": "Môn ngoài ngày được hỏi", "room": "A201"})
    assert len(rows) == 72
    portal_data["schedule"] = {"entries": rows, "history": []}
    portal_data["exams"] = {"entries": rows[:2], "history": []}
    return portal_data


@pytest.mark.parametrize("enabled", ["0", "1"])
@pytest.mark.parametrize("question", [
    "ngày kia tôi học gì",
    "Ngày mốt tôi học những môn nào?",
    "Mốt học gì?",
    "Tôi ngày kia học môn gì?",
])
def test_day_after_tomorrow_returns_only_its_two_lessons(calendar_data, monkeypatch, enabled, question):
    monkeypatch.setenv("UNIGUIDE_AGENT_MODEL_ENABLED", enabled)
    monkeypatch.setattr(routing, "_request_gemini", lambda *_: pytest.fail("Known calendar intent must retain its constraints"))
    api = API(calendar_data)
    response = ask(question, api)
    assert response.status == "ok" and api.calls == [LiveTool.SCHEDULE]
    rows = response.tables[0].rows
    assert len(rows) == 2 and not response.tables[0].truncated
    assert all("2026-12-08" in row for row in rows)
    assert "Tiếng Anh 2" in visible(response) and "An toàn thông tin" in visible(response)
    assert "Môn ngoài ngày được hỏi" not in visible(response)
    assert response.context.lookup.date_from.isoformat() == "2026-12-08"
    assert response.context.lookup.date_to.isoformat() == "2026-12-08"


@pytest.mark.parametrize("question,expected", [
    ("Sáng ngày kia tôi học gì?", "Tiếng Anh 2"),
    ("Chiều ngày kia tôi có học không?", "An toàn thông tin"),
])
def test_relative_date_and_daypart_are_both_applied(calendar_data, question, expected):
    response = ask(question, calendar_data)
    assert response.status == "ok" and len(response.tables[0].rows) == 1
    assert expected in visible(response)


def test_evening_is_not_confused_with_the_personal_pronoun(calendar_data):
    response = ask("Tối ngày kia tôi học gì?", calendar_data)
    assert response.status == "ok" and not response.tables
    assert response.context.lookup.daypart == "toi"
    assert "Không ghi nhận" in response.answer


def test_tonight_question_is_a_calendar_lookup_without_the_word_schedule(calendar_data):
    response = ask("Tối nay tôi học gì?", calendar_data)
    assert response.status == "ok" and not response.tables
    assert response.context.lookup.daypart == "toi"
    assert response.context.lookup.date_from.isoformat() == "2026-12-06"


def test_followup_keeps_the_resolved_day(calendar_data):
    first = ask("ngày kia tôi học gì", calendar_data)
    second = ask("Còn buổi chiều thì sao?", calendar_data, context=first.context)
    assert second.status == "ok" and len(second.tables[0].rows) == 1
    assert "An toàn thông tin" in visible(second) and "Tiếng Anh 2" not in visible(second)
    assert second.context.schedule_date.isoformat() == "2026-12-08"


def test_relative_exam_question_uses_the_same_date_filter(calendar_data):
    response = ask("Ngày kia tôi thi gì?", calendar_data)
    assert response.status == "ok"
    assert {s.tool for s in response.live_sources} == {LiveTool.EXAMS}
    assert len(response.tables[0].rows) == 2
    assert all("2026-12-08" in row for row in response.tables[0].rows)


def test_gemini_selected_calendar_cannot_drop_the_date(calendar_data, monkeypatch):
    monkeypatch.setenv("UNIGUIDE_AGENT_MODEL_ENABLED", "1")
    monkeypatch.setattr(routing, "_request_gemini", lambda *_: json.dumps({
        "tools": [LiveTool.SCHEDULE.value], "handbook": False, "topic": None, "page": False,
    }))
    response = ask("Ngày kia tôi lên giảng đường lúc nào?", calendar_data)
    assert response.mode == "gemini" and response.status == "ok"
    assert len(response.tables[0].rows) == 2
    assert all("2026-12-08" in row for row in response.tables[0].rows)


def test_conflicting_days_do_not_read_or_display_the_whole_calendar(calendar_data):
    api = API(calendar_data)
    response = ask("Hôm nay và ngày mai tôi học gì?", api)
    assert response.status == "insufficient_data" and not response.tables
    assert not api.calls


def test_personal_calendar_question_on_public_web_requires_portal():
    from app.routes.chat import chat_endpoint
    from app.schemas.chat import ChatRequest

    response = chat_endpoint(ChatRequest(question="Ngày kia tôi học gì?"))
    assert not response.sources and "cổng sinh viên" in response.answer.lower()


def test_study_advice_is_not_interpreted_as_a_calendar(calendar_data):
    plan = routing.plan_question("Để tốt nghiệp tôi cần học gì trong năm sau?", routing.ConversationContext())
    assert LiveTool.SCHEDULE not in plan.tools


def test_general_calendar_policy_is_not_mistaken_for_a_personal_record():
    from app.rag.from_scratch.query_understanding import is_personal_record_lookup

    assert not is_personal_record_lookup("Tôi muốn biết quy định về lịch học của trường?")
