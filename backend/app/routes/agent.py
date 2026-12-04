"""REST and NDJSON endpoints for authenticated portal chat."""

import json
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.agent.service import run_turn
from app.agent.student_api import PortalError, StudentAPI
from app.deadline import run_before_deadline
from app.schemas.agent import AgentRequest, AgentResponse


router = APIRouter()
bearer = HTTPBearer(scheme_name="PortalAccessToken", auto_error=False)
BACKEND_ERROR = "Không thể xử lý câu hỏi lúc này."


async def require_portal_session(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> StudentAPI:
    if not credentials or len(credentials.credentials) > 4096:
        raise HTTPException(401, "Cần mã truy cập do cổng sinh viên cấp.", headers={"WWW-Authenticate": "Bearer"})
    try:
        api = StudentAPI(credentials.credentials)
        await run_before_deadline(api.verify_session)
        return api
    except PortalError as exc:
        if exc.status in {"unauthorized", "forbidden"}:
            raise HTTPException(401, "Phiên cổng sinh viên không hợp lệ hoặc đã hết hạn.",
                                headers={"WWW-Authenticate": "Bearer"}) from None
    except TimeoutError:
        pass
    raise HTTPException(503, "Không thể xác thực phiên với cổng sinh viên lúc này.") from None


PortalSession = Annotated[StudentAPI, Depends(require_portal_session)]


@router.post("", response_model=AgentResponse)
async def answer_turn(request: AgentRequest, api: PortalSession) -> AgentResponse:
    """Return one complete answer for a website that supplies its own chat UI."""
    try:
        return await run_before_deadline(_answer_turn, request, api)
    except Exception:
        # Keep upstream payloads and credentials out of error bodies and logs.
        raise HTTPException(500, BACKEND_ERROR) from None


def _answer_turn(request: AgentRequest, api: StudentAPI) -> AgentResponse:
    for event in run_turn(request, api):
        if isinstance(event, AgentResponse):
            return event
    raise RuntimeError(BACKEND_ERROR)


@router.post("/stream", response_class=StreamingResponse, responses={
    200: {
        "description": "NDJSON stream of status events followed by a result or error.",
        "content": {"application/x-ndjson": {"schema": {"type": "string"}}},
    },
})
async def stream_turn(request: AgentRequest, api: PortalSession) -> StreamingResponse:
    """Publish live stages for widgets and other streaming clients."""
    async def lines():
        events = run_turn(request, api)
        try:
            while (event := await run_before_deadline(next, events, None)) is not None:
                if isinstance(event, AgentResponse):
                    result = {"type": "result", "data": event.model_dump(mode="json")}
                    yield json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n"
                    return
                yield json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n"
        except Exception:
            yield json.dumps({"type": "error", "detail": BACKEND_ERROR}, ensure_ascii=False) + "\n"

    return StreamingResponse(
        lines(), media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no"},
    )
