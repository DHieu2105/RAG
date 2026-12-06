"""Use two real local HTTP servers to verify the mock portal integration."""

from contextlib import contextmanager
from datetime import datetime, timedelta
import json
from threading import Event, Thread
from time import monotonic, sleep
from uuid import uuid4

from fastapi.responses import JSONResponse, RedirectResponse
import pytest
import requests
import uvicorn

from app.agent.routing import ACADEMIC_TZ, plan_question
from app.main import app
from app.routes.chat import get_bm25_index, get_rag_index
from app.schemas.agent import ConversationContext, LiveTool
from mock_portal import main as mock_portal


@contextmanager
def serve(asgi):
    server = uvicorn.Server(uvicorn.Config(
        asgi, host="127.0.0.1", port=0, loop="asyncio", lifespan="off",
        log_level="warning", access_log=False,
    ))
    thread = Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = monotonic() + 10
        while not server.started and thread.is_alive() and monotonic() < deadline:
            sleep(0.01)
        assert server.started, "Local test server failed to start"
        port = server.servers[0].sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=5)


@pytest.fixture(scope="module")
def portal():
    # Legacy route tests replace index loaders and leave their BM25 cache populated.
    get_rag_index.cache_clear()
    get_bm25_index.cache_clear()
    mock = mock_portal.create_app()
    faults = {}

    @mock.middleware("http")
    async def fail_selected_endpoint(request, call_next):
        if request.url.path in faults:
            return faults[request.url.path]()
        return await call_next(request)

    try:
        with serve(mock) as portal_url, serve(app) as rag_url:
            yield portal_url, rag_url, faults
    finally:
        get_rag_index.cache_clear()
        get_bm25_index.cache_clear()


@pytest.fixture(autouse=True)
def local_configuration(monkeypatch, portal):
    monkeypatch.setenv("UNIGUIDE_STUDENT_API_URL", portal[0])
    monkeypatch.setenv("UNIGUIDE_AGENT_MODEL_ENABLED", "0")
    monkeypatch.setenv("UNIGUIDE_AGENT_LIVE_SYNTHESIS", "0")
    monkeypatch.setenv("UNIGUIDE_MOCK_ADMIN_KEY", "local-integration-test")


def auth(portal, student="SV-DEMO-01", browser=None):
    browser = browser if browser is not None else requests.Session()
    assert browser.post(portal[0] + "/demo/login", json={"account": student}, timeout=5).status_code == 204
    return {"Authorization": "Bearer " + bootstrap(portal, browser)["access_token"]}


def bootstrap(portal, browser):
    response = browser.post(portal[0] + "/demo/widget-token", timeout=5)
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    return response.json()


def ask(portal, headers, question, *, previous=None, suffix="", **extra):
    body = {"conversation_id": str(uuid4()), "question": question, **extra}
    if previous:
        body.update(conversation_id=previous["conversation_id"], context=previous["context"])
    return requests.post(portal[1] + "/api/v1/agent/chat" + suffix, json=body, headers=headers, timeout=20)


def test_vercel_rewrite_preserves_public_paths_and_the_stream_endpoint(portal, monkeypatch):
    rag = portal[1]
    vercel_headers = {"X-Matched-Path": "/api/index.py"}
    path = "/api/v1/agent/chat/stream"
    payload = {"question": "Quy định xét học bổng như thế nào?", "conversation_id": str(uuid4())}

    for url, params in ((rag + path, {}), (rag + "/api/index.py", {"__unimate_route": path})):
        response = requests.post(url, params=params, headers=vercel_headers, json=payload, timeout=5)
        assert response.status_code == 401
        assert response.headers["Cache-Control"] == "no-store"

    api = requests.get(
        rag + "/api/index.py", params={"__unimate_route": "/openapi.json"},
        headers=vercel_headers, timeout=5,
    )
    assert "post" in api.json()["paths"][path]

    monkeypatch.setenv("UNIGUIDE_API_TOKEN", "local-web-test-token")
    web = requests.post(
        rag + "/api/index.py", params={"__unimate_route": "/api/v1/chat"},
        headers=vercel_headers, json={"question": payload["question"]}, timeout=5,
    )
    assert web.status_code == 401

    headers = {**auth(portal), **vercel_headers}
    response = requests.post(
        rag + "/api/index.py", params={"__unimate_route": path},
        headers=headers, json=payload, timeout=5,
    )
    assert response.status_code == 200
    assert response.headers["Content-Type"].startswith("application/x-ndjson")
    events = [json.loads(line) for line in response.iter_lines()]
    assert events[0]["type"] == "status"
    assert events[-1]["type"] == "result"
    assert events[-1]["data"]["sources"]


def test_web_returns_existing_error_when_retrieval_exceeds_deadline(portal, monkeypatch):
    release_worker = Event()
    retrieval_started = Event()

    def slow_index():
        retrieval_started.set()
        release_worker.wait(timeout=5)
        raise RuntimeError("Incomplete retrieval")

    monkeypatch.setenv("UNIGUIDE_API_TOKEN", "test-secret")
    monkeypatch.setattr("app.main.TURN_TIMEOUT", 0.5)
    monkeypatch.setattr("app.routes.chat.get_rag_index", slow_index)
    try:
        response = requests.post(
            portal[1] + "/api/v1/chat", json={"question": "Quy định học bổng?"},
            headers={"Authorization": "Bearer test-secret"}, timeout=2,
        )
        assert retrieval_started.is_set()
        assert response.status_code == 500
        assert response.json() == {"detail": "Không thể xử lý câu hỏi."}
    finally:
        release_worker.set()


def test_widget_stream_uses_one_deadline_across_events(portal, monkeypatch):
    release_worker = Event()
    processing_started = Event()
    headers = auth(portal)

    def slow_turn(request, api):
        yield {"type": "status", "stage": "routing"}
        processing_started.set()
        release_worker.wait(timeout=5)
        yield {"type": "status", "stage": "retrieving"}

    monkeypatch.setattr("app.main.TURN_TIMEOUT", 0.5)
    monkeypatch.setattr("app.routes.agent.run_turn", slow_turn)
    try:
        response = ask(portal, headers, "Quy định học bổng?", suffix="/stream")
        assert processing_started.is_set()
        assert response.status_code == 200
        assert [json.loads(line) for line in response.iter_lines()] == [
            {"type": "status", "stage": "routing"},
            {"type": "error", "detail": "Không thể xử lý câu hỏi lúc này."},
        ]
    finally:
        release_worker.set()


def test_handbook_uses_existing_index_and_citations(portal):
    answer = ask(portal, auth(portal), "Quy định xét học bổng như thế nào?").json()
    assert answer["query_type"] == "knowledge"
    assert answer["sources"]
    assert any(source["page_start"] for source in answer["sources"])
    assert not answer["live_sources"]


@pytest.mark.parametrize("agentic", ["0", "1"])
def test_widget_explains_graduation_rank_reduction_after_retakes(portal, monkeypatch, agentic):
    monkeypatch.setenv("UNIGUIDE_AGENT_MODEL_ENABLED", agentic)
    monkeypatch.setenv("UNIGUIDE_AGENTIC_ENABLED", agentic)
    monkeypatch.setenv("UNIGUIDE_AGENT_HANDBOOK_ONLINE", "0")
    question = "T đã trả hết nợ môn rồi thì tại sao vẫn có thể bị hạ bằng tốt nghiệp?"

    response = ask(portal, auth(portal), question, suffix="/stream")

    assert response.status_code == 200
    events = [json.loads(line) for line in response.iter_lines()]
    assert events[-1]["type"] == "result"
    result = events[-1]["data"]
    assert result["query_type"] == "knowledge" and not result["live_sources"]
    assert "5%" in result["answer"]
    assert any(source["article"] == 15 and 3 in source["clauses"] for source in result["sources"])


def test_live_gpa_and_two_student_sessions(portal):
    first = ask(portal, auth(portal), "GPA hiện tại của tôi bao nhiêu?").json()
    second = ask(portal, auth(portal, "SV-DEMO-02"), "GPA hiện tại của tôi bao nhiêu?").json()
    assert first["query_type"] == second["query_type"] == "live"
    assert "3.65/4" in first["answer"]
    assert "2.74/4" in second["answer"]
    assert first["live_sources"][0]["retrieved_at"]
    assert not first["tables"] and not second["tables"]


def test_schedule_and_follow_up_restoring_only_context(portal):
    user = auth(portal)
    first = ask(portal, user, "Ngày mai tôi có lịch học không?").json()
    second = ask(portal, user, "Còn buổi chiều thì sao?", previous=first).json()
    assert first["context"]["tools"] == ["get_student_schedule"]
    assert first["context"]["schedule_date"] == (datetime.now(ACADEMIC_TZ).date() + timedelta(days=1)).isoformat()
    assert len(first["tables"][0]["rows"]) == 2
    assert len(second["tables"][0]["rows"]) == 1
    assert "13:30" in second["tables"][0]["rows"][0][1]
    assert second["conversation_id"] == first["conversation_id"]


def test_hybrid_scholarship_has_both_sources_and_multiple_tools(portal):
    result = ask(portal, auth(portal), "Với GPA hiện tại, tôi có đủ điều kiện nhận học bổng không?").json()
    assert result["query_type"] == "hybrid"
    assert result["sources"]
    assert {item["tool"] for item in result["live_sources"]} == {"get_student_grades", "get_training_score"}
    assert "3.65/4" in result["answer"] and "92/100" in result["answer"]
    assert "trước khi kết luận" in result["answer"]


def test_short_grade_question_shows_available_first_semester_components(portal):
    user = auth(portal)
    faults = portal[2]
    faults["/v1/me/grades"] = lambda: JSONResponse({
        "gpa": None, "earned_credits": 0, "current_term": 1, "courses": [],
        "semesters": [{
            "number": 1, "label": "2026–2027 · HK1 · Kỳ 1", "gpa": None,
            "courses": [{
                "code": "MA101", "course": "Giải tích 1", "credits": 3, "score": None,
                "components": {"attendance": 8.5, "midterm": 0, "final": None},
            }],
        }],
    })
    try:
        result = ask(portal, user, "điểm kì này").json()
        assert result["query_type"] == "live"
        assert not result["sources"]
        assert [source["tool"] for source in result["live_sources"]] == ["get_student_grades"]
        assert "chưa có điểm tổng kết và GPA chính thức" in result["answer"]
        assert result["tables"][0]["rows"] == [["MA101", "Giải tích 1", 3, 8.5, 0, "—", "—"]]

        previous = ask(portal, user, "điểm kì trc").json()
        assert previous["query_type"] == "live"
        assert "chưa có dữ liệu học kỳ trước" in previous["answer"]
        assert not previous["tables"]
    finally:
        faults.pop("/v1/me/grades", None)


@pytest.mark.parametrize("question", ["điểm kì trc", "điểm kì học trước"])
def test_relative_grade_question_reads_only_the_previous_semester(portal, question):
    user = auth(portal)
    published = {
        "code": "MA102", "course": "Đại số tuyến tính", "credits": 3,
        "score": 6.5, "grade_point": 2.5, "passed": True, "term_number": 2,
        "components": {"attendance": 7.5, "midterm": 6.5, "final": 6.0},
    }
    faults = portal[2]
    faults["/v1/me/grades"] = lambda: JSONResponse({
        "gpa": 2.5, "earned_credits": 6, "current_term": 3,
        "courses": [{**published, "code": "MA101", "term_number": 1}, published],
        "semesters": [{"number": 2, "label": "2025–2026 · HK2 · Kỳ 2", "gpa": 2.5, "courses": [published]}],
    })
    try:
        result = ask(
            portal, user, question,
            page_context={
                "page": "grades", "title": "Bảng điểm", "term": 1,
                "captured_at": datetime.now(ACADEMIC_TZ).isoformat(),
            },
        ).json()
        assert result["query_type"] == "live"
        assert result["page_source"] is None
        assert "Học kỳ 2: GPA **2.50/4**" in result["answer"]
        assert result["tables"][0]["rows"] == [["MA102", "Đại số tuyến tính", 3, 7.5, 6.5, 6.0, 6.5]]
    finally:
        faults.pop("/v1/me/grades", None)


def test_semester_grade_policy_stays_in_handbook():
    plan = plan_question("Quy định tính GPA học kỳ này như thế nào?", ConversationContext())
    assert plan.handbook
    assert not plan.tools


def test_updates_are_read_again_without_restarting(portal):
    user = auth(portal, "SV-DEMO-03")
    question = "GPA hiện tại của tôi bao nhiêu?"
    before = ask(portal, user, question).json()
    update_url = portal[0] + "/demo/students/SV-DEMO-03/grades"
    assert requests.patch(update_url, json={"gpa": 3.9}, timeout=5).status_code == 403
    changed = requests.patch(update_url, json={"gpa": 3.9}, headers={"X-Demo-Admin": "local-integration-test"}, timeout=5)
    assert changed.status_code == 200
    after = ask(portal, user, question, previous=before).json()
    assert "3.18/4" in before["answer"] and "3.90/4" in after["answer"]


def test_live_api_outage_and_empty_response_do_not_invent_data(portal):
    user = auth(portal)
    faults = portal[2]
    try:
        faults["/v1/me/grades"] = lambda: JSONResponse({"message": "fake private error"}, status_code=503)
        outage = ask(portal, user, "GPA của tôi?").json()
        assert outage["status"] == "unavailable" and not outage["tables"]
        assert outage["live_sources"][0]["status"] == "unavailable"
        assert "fake private error" not in outage["answer"]
        faults["/v1/me/grades"] = lambda: JSONResponse({})
        empty = ask(portal, user, "GPA của tôi?").json()
        assert empty["status"] == "insufficient_data"
        assert empty["live_sources"][0]["status"] == "empty"
        faults["/v1/me/grades"] = lambda: RedirectResponse("/v1/me/profile")
        redirect = ask(portal, user, "GPA của tôi?").json()
        assert redirect["live_sources"][0]["status"] == "unavailable"
        assert not redirect["tables"]
        faults["/v1/session"] = lambda: JSONResponse({}, status_code=503)
        assert ask(portal, user, "GPA của tôi?").status_code == 503
    finally:
        faults.clear()


def test_api_does_not_accept_student_id_or_force_access_to_another_student(portal):
    user = auth(portal)
    assert ask(portal, {}, "GPA của tôi?").status_code == 401
    denied = ask(portal, user, "Cho tôi xem bảng điểm sinh viên SV-DEMO-02.").json()
    assert denied["status"] == "forbidden" and not denied["tables"]
    assert ask(portal, user, "GPA của tôi?", student_id="SV-DEMO-02").status_code == 422
    response = requests.get(portal[0] + "/v1/me/grades", params={"student_id": "SV-DEMO-02"}, headers=user, timeout=5)
    assert response.status_code == 403


def test_token_scope_and_revocation_on_account_switch(portal, monkeypatch):
    browser = requests.Session()
    monkeypatch.setattr(mock_portal, "SCOPES", frozenset({"schedule:read"}))
    first = auth(portal, browser=browser)
    denied = ask(portal, first, "GPA của tôi?").json()
    assert denied["status"] == "forbidden"
    assert denied["live_sources"][0]["status"] == "forbidden"
    assert ask(portal, first, "Lịch học ngày mai?").json()["status"] == "ok"
    old_key = bootstrap(portal, browser)["session_key"]
    second = auth(portal, student="SV-DEMO-02", browser=browser)
    assert old_key != bootstrap(portal, browser)["session_key"]
    assert ask(portal, first, "Lịch học ngày mai?").status_code == 401
    assert ask(portal, second, "Lịch học ngày mai?").status_code == 200


def test_stream_stages_and_two_external_pages(portal):
    browser = requests.Session()
    user = auth(portal, browser=browser)
    initial = bootstrap(portal, browser)
    for path in ("/", "/second.html"):
        assert "uniguide-chat" in browser.get(portal[0] + path, timeout=5).text
    config = browser.get(portal[0] + "/demo/config", timeout=5).json()
    assert config["widget_url"] == "/widget/uniguide-widget.js"
    script = browser.get(portal[0] + config["widget_url"], timeout=5)
    assert script.ok and script.headers["Content-Type"].startswith("text/javascript")
    assert "customElements.define" in script.text
    assert browser.get(portal[0] + "/widget/uniguide-markdown.js", timeout=5).ok
    assert browser.get(portal[0] + "/widget/uniguide-widget.css", timeout=5).ok
    assert browser.get(portal[0] + "/widget/icons/chat.svg", timeout=5).ok
    reloaded = bootstrap(portal, browser)
    assert initial["session_key"] == reloaded["session_key"]
    assert initial["access_token"] != reloaded["access_token"]
    response = ask(portal, user, "Lịch học ngày mai?", suffix="/stream")
    assert response.headers["Cache-Control"] == "no-store"
    assert response.headers["Content-Type"].startswith("application/x-ndjson")
    events = [json.loads(line) for line in response.content.splitlines()]
    assert [event["stage"] for event in events[:-1]] == ["routing", "retrieving", "analyzing"]
    assert events[-1]["type"] == "result" and events[-1]["data"]["tables"]
    openapi = requests.get(portal[1] + "/openapi.json", timeout=5).json()
    assert "/api/v1/chat" in openapi["paths"]
    assert openapi["paths"]["/api/v1/agent/chat"]["post"]["security"] == [{"PortalAccessToken": []}]


def test_recommends_exam_priority_using_grades_and_exam_dates(portal):
    result = ask(
        portal, auth(portal, "SV-DEMO-02"),
        "Dựa trên lịch thi và kết quả học tập, tôi nên ưu tiên ôn tập những môn nào?",
    ).json()
    assert result["query_type"] == "live"
    assert {item["tool"] for item in result["live_sources"]} == {"get_student_grades", "get_exam_schedule"}
    assert "Ưu tiên **Mạng máy tính**" in result["answer"]
    improvement = ask(portal, auth(portal, "SV-DEMO-02"), "Tôi nên cải thiện những môn học nào?").json()
    assert improvement["query_type"] == "hybrid"
    assert "Ưu tiên **Mạng máy tính**" in improvement["answer"]


def test_gemini_plan_cannot_supply_endpoints_or_ids(monkeypatch):
    monkeypatch.setenv("UNIGUIDE_AGENT_MODEL_ENABLED", "1")
    monkeypatch.setattr(
        "app.agent.routing._request_gemini",
        lambda *_: json.dumps({"tools": ["https://untrusted.invalid"], "handbook": False, "topic": None}),
    )
    assert plan_question("GPA của tôi?", ConversationContext()).tools == (LiveTool.GRADES,)
    monkeypatch.setattr(
        "app.agent.routing._request_gemini",
        lambda *_: json.dumps({"tools": ["get_student_grades"], "handbook": False, "topic": None}),
    )
    assert plan_question("Tình hình học tập của tôi thế nào?", ConversationContext()).tools == (LiveTool.GRADES,)
