"""Fake local portal with browser session and read-scoped delegated access tokens."""

from copy import deepcopy
from datetime import date, time as clock_time
from hmac import compare_digest
import os
from pathlib import Path
import secrets
from threading import Lock
from time import monotonic
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from .fixtures import fixtures


DEMO_DIR = Path(__file__).parent
WIDGET_DIR = DEMO_DIR.parents[1] / "frontend" / "public"
WIDGET_ASSETS = {
    "uniguide-widget.js": "text/javascript",
    "uniguide-markdown.js": "text/javascript",
    "uniguide-widget.css": "text/css",
    "icons/chat.svg": "image/svg+xml",
    "icons/unimate.svg": "image/svg+xml",
}
COOKIE = "uniguide_demo_session"
SCOPES = frozenset(f"{resource}:read" for resource in next(iter(fixtures().values())))
SESSION_TTL = 3600
TOKEN_TTL = 120


class DemoLogin(BaseModel):
    account: str


class DemoGradeUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    gpa: Annotated[float, Field(ge=0, le=4)]


class DemoCalendarEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: date
    start: clock_time
    end: clock_time
    code: str
    course: str
    room: str


class DemoScheduleUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entries: list[DemoCalendarEntry] = Field(max_length=100)


def create_app() -> FastAPI:
    app = FastAPI(title="UniMate local mock portal")
    students = fixtures()
    sessions: dict[str, tuple[str, str, float]] = {}
    tokens: dict[str, tuple[str, frozenset[str], float]] = {}
    lock = Lock()

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        local_hosts = {"127.0.0.1", "localhost", "::1"}
        if (
            not request.client or request.client.host not in local_hosts
            or request.url.hostname not in local_hosts
        ):
            return Response(status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    def protect_browser_request(request: Request) -> None:
        origin = request.headers.get("origin")
        if origin and origin != str(request.base_url).rstrip("/"):
            raise HTTPException(403, "Origin does not match the demo portal.")
        if request.headers.get("sec-fetch-site") in {"cross-site", "same-site"}:
            raise HTTPException(403, "Request must come from the demo portal.")

    def active_session(session_id: str):
        session = sessions.get(session_id)
        return session if session and session[2] > monotonic() else None

    def verified_token(request: Request):
        scheme, _, supplied = request.headers.get("authorization", "").partition(" ")
        token = tokens.get(supplied) if scheme.casefold() == "bearer" else None
        session = active_session(token[0]) if token else None
        if not token or not session or token[2] <= monotonic():
            raise HTTPException(401, "Invalid demo access token.")
        return session[0], token[1]

    def authorize_admin(request: Request) -> None:
        expected = os.getenv("UNIGUIDE_MOCK_ADMIN_KEY", "")
        supplied = request.headers.get("x-demo-admin", "")
        if not expected or not compare_digest(expected.encode(), supplied.encode()):
            raise HTTPException(403, "Configure and provide X-Demo-Admin to edit mock records.")

    @app.get("/", include_in_schema=False)
    @app.get("/second.html", include_in_schema=False)
    def external_demo():
        return FileResponse(DEMO_DIR / "demo.html", media_type="text/html")

    @app.get("/widget/{asset:path}", include_in_schema=False)
    def widget_asset(asset: str):
        if asset not in WIDGET_ASSETS:
            raise HTTPException(404, "Unknown widget asset.")
        return FileResponse(WIDGET_DIR / asset, media_type=WIDGET_ASSETS[asset])

    @app.get("/demo/config")
    def demo_config():
        widget = os.getenv("UNIGUIDE_DEMO_WIDGET_URL", "/widget/uniguide-widget.js")
        api = os.getenv("UNIGUIDE_DEMO_AGENT_URL", "http://localhost:8000/api/v1/agent/chat")
        return {"widget_url": widget, "api_url": api}

    @app.get("/demo/accounts")
    def list_accounts(request: Request):
        with lock:
            current = active_session(request.cookies.get(COOKIE, ""))
            return {"current": current[0] if current else None, "accounts": [
                {"id": student_id, "name": data["profile"]["display_name"]}
                for student_id, data in students.items()
            ]}

    @app.post("/demo/login", status_code=204)
    def login(body: DemoLogin, request: Request, response: Response):
        protect_browser_request(request)
        with lock:
            if body.account not in students:
                raise HTTPException(404, "Demo account not found.")
            sessions.pop(request.cookies.get(COOKIE, ""), None)
            now = monotonic()
            for key in [key for key, value in sessions.items() if value[2] <= now]:
                sessions.pop(key)
            session_id = secrets.token_urlsafe(32)
            sessions[session_id] = (body.account, secrets.token_urlsafe(24), now + SESSION_TTL)
        response.set_cookie(COOKIE, session_id, httponly=True, samesite="strict", max_age=SESSION_TTL)

    @app.post("/demo/logout", status_code=204)
    def logout(request: Request, response: Response):
        protect_browser_request(request)
        with lock:
            sessions.pop(request.cookies.get(COOKIE, ""), None)
        response.delete_cookie(COOKIE)

    @app.post("/demo/widget-token")
    def issue_token(request: Request):
        protect_browser_request(request)
        with lock:
            session_id = request.cookies.get(COOKIE, "")
            session = active_session(session_id)
            if not session:
                raise HTTPException(401, "Choose a demo student first.")
            now = monotonic()
            for key in [key for key, value in tokens.items() if value[2] <= now or value[0] not in sessions]:
                tokens.pop(key)
            access_token = secrets.token_urlsafe(32)
            tokens[access_token] = (session_id, SCOPES, now + TOKEN_TTL)
            return {"access_token": access_token, "session_key": session[1]}

    @app.get("/v1/session")
    def session_info(request: Request):
        with lock:
            _, scopes = verified_token(request)
            return {"active": True, "scopes": sorted(scopes)}

    @app.get("/v1/me/{resource}")
    def student_resource(resource: str, request: Request):
        with lock:
            student_id, scopes = verified_token(request)
            if request.query_params or f"{resource}:read" not in scopes:
                raise HTTPException(403, "Resource is outside the delegated access scope.")
            return deepcopy(students[student_id][resource])

    @app.patch("/demo/students/{student_id}/grades")
    def change_gpa(student_id: str, update: DemoGradeUpdate, request: Request):
        authorize_admin(request)
        with lock:
            if student_id not in students:
                raise HTTPException(404, "Demo account not found.")
            students[student_id]["grades"]["gpa"] = update.gpa
            return {"gpa": update.gpa}

    @app.put("/demo/students/{student_id}/schedule")
    def change_schedule(student_id: str, update: DemoScheduleUpdate, request: Request):
        authorize_admin(request)
        with lock:
            if student_id not in students:
                raise HTTPException(404, "Demo account not found.")
            students[student_id]["schedule"] = update.model_dump(mode="json")
            return deepcopy(students[student_id]["schedule"])

    return app


app = create_app()
