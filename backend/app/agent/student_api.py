"""Read-only portal adapter. Authentication is delegated to the configured portal."""

from dataclasses import dataclass
from datetime import UTC, datetime
from http.client import HTTPException
import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from app.deadline import TURN_TIMEOUT, phase_deadline, run_upstream_before_deadline
from app.schemas.agent import DataStatus, LiveTool


@dataclass(frozen=True)
class PortalResource:
    path: str
    scope: str
    label: str


RESOURCES = {
    LiveTool.PROFILE: PortalResource("profile", "profile:read", "Hồ sơ"),
    LiveTool.GRADES: PortalResource("grades", "grades:read", "Kết quả học tập"),
    LiveTool.SCHEDULE: PortalResource("schedule", "schedule:read", "Lịch học"),
    LiveTool.EXAMS: PortalResource("exams", "exams:read", "Lịch thi"),
    LiveTool.TUITION: PortalResource("tuition", "tuition:read", "Học phí"),
    LiveTool.TRAINING: PortalResource("training", "training:read", "Điểm rèn luyện"),
    LiveTool.CURRICULUM: PortalResource("curriculum", "curriculum:read", "Chương trình đào tạo"),
    LiveTool.GRADUATION: PortalResource("graduation", "graduation:read", "Tiến độ tốt nghiệp"),
    LiveTool.ANNOUNCEMENTS: PortalResource("announcements", "announcements:read", "Thông báo"),
    LiveTool.AWARDS: PortalResource("awards", "awards:read", "Học bổng đã nhận"),
    LiveTool.WARNINGS: PortalResource("warnings", "warnings:read", "Lịch sử cảnh báo học tập"),
    LiveTool.DECISIONS: PortalResource("decisions", "decisions:read", "Quyết định sinh viên"),
    LiveTool.CERTIFICATES: PortalResource("certificates", "certificates:read", "Chứng chỉ"),
    LiveTool.REGISTRATION: PortalResource("registration", "registration:read", "Đăng ký và nguyện vọng"),
}


class PortalError(Exception):
    def __init__(self, status: DataStatus):
        super().__init__(status)
        self.status = status


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class StudentAPI:
    """The model can select a tool enum. Only this adapter can form an HTTP request."""

    def __init__(self, token: str):
        try:
            base = urlsplit(os.getenv("UNIGUIDE_STUDENT_API_URL", "").strip())
            if (
                base.scheme not in {"http", "https"}
                or not base.hostname or base.username or base.password
                or base.query or base.fragment
                or (base.scheme == "http" and base.hostname not in {"localhost", "127.0.0.1", "::1"})
            ):
                raise ValueError
            self.base_url = base.geturl().rstrip("/")
            self._vercel_bypass = (
                os.getenv("UNIGUIDE_STUDENT_API_VERCEL_BYPASS_SECRET", "").strip() if base.scheme == "https" else ""
            )
            self.timeout = float(os.getenv("UNIGUIDE_STUDENT_API_TIMEOUT", "4"))
            if not 0 < self.timeout <= 30:
                raise ValueError
        except ValueError:
            raise PortalError("unavailable") from None
        self._token = token
        # Live tool workers share the same deadline as session verification.
        self._turn_deadline = phase_deadline(TURN_TIMEOUT)
        self.scopes: frozenset[str] = frozenset()

    def _get(self, path: str) -> dict:
        headers = {"Authorization": f"Bearer {self._token}", "Accept": "application/json", "Cache-Control": "no-store"}
        if self._vercel_bypass:
            headers["x-vercel-protection-bypass"] = self._vercel_bypass
        request = Request(
            f"{self.base_url}/{path}",
            headers=headers,
        )
        deadline = min(self._turn_deadline, phase_deadline(min(self.timeout, 8.0)))

        def read_response(timeout):
            opener = build_opener(NoRedirects(), ProxyHandler({}))
            with opener.open(request, timeout=timeout) as response:
                return response.read(512_001)

        try:
            body = run_upstream_before_deadline(read_response, deadline)
            if len(body) > 512_000:
                raise PortalError("invalid_data")
            if not body:
                return {}
            payload = json.loads(body)
            if payload is None:
                return {}
            if not isinstance(payload, dict):
                raise PortalError("invalid_data")
            return payload
        except HTTPError as exc:
            status = {401: "unauthorized", 403: "forbidden", 404: "empty"}.get(exc.code, "unavailable")
            exc.close()
            raise PortalError(status) from None
        except URLError as exc:
            raise PortalError("timeout" if isinstance(exc.reason, TimeoutError) else "unavailable") from None
        except TimeoutError:
            raise PortalError("timeout") from None
        except (UnicodeError, ValueError, RecursionError):
            raise PortalError("invalid_data") from None
        except (HTTPException, OSError):
            raise PortalError("unavailable") from None

    def verify_session(self) -> None:
        session = self._get("v1/session")
        if session.get("active") is not True:
            raise PortalError("unauthorized")
        scopes = session.get("scopes")
        if not isinstance(scopes, list) or not all(isinstance(scope, str) for scope in scopes):
            raise PortalError("invalid_data")
        self.scopes = frozenset(scopes)

    def read(self, tool: LiveTool) -> tuple[dict, datetime]:
        resource = RESOURCES[tool]
        if resource.scope not in self.scopes:
            raise PortalError("forbidden")
        data = self._get(f"v1/me/{resource.path}")
        return data, datetime.now(UTC)
