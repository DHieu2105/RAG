import os
import re
from urllib.parse import parse_qsl, urlencode

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from app.deadline import TURN_TIMEOUT, deadline_scope, phase_deadline

load_dotenv()

from app.routes.chat import router as chat_router
from app.routes.agent import router as agent_router


CORS_ORIGINS_ENV = "UNIGUIDE_CORS_ORIGINS"
VERCEL_ENTRYPOINTS = ("/api/index.py", "/api/index", "/index.py")
VERCEL_ROUTE_PARAM = "__unimate_route"


def get_cors_origins() -> list[str]:
    """Return explicitly allowed browser origins for optional direct API access."""
    configured = os.getenv(CORS_ORIGINS_ENV, "http://localhost:3000")
    if configured.strip() == "*":
        return ["*"]
    return [
        origin.strip().rstrip("/")
        for origin in configured.split(",")
        if origin.strip()
    ]


app = FastAPI(
    title="UniMate AI API",
    description="Trợ lý học vụ thông minh, hỗ trợ tra cứu sổ tay sinh viên, truy xuất dữ liệu học vụ trực tiếp và tư vấn cá nhân hóa.",
    version="0.1.0",
)


@app.middleware("http")
async def normalize_vercel_paths(request: Request, call_next):
    """Use the path captured by the Vercel rewrite when it rewrites the ASGI path."""
    scope = request.scope
    path = scope["path"]
    query_string = scope.get("query_string", b"")
    if path in ("/", *VERCEL_ENTRYPOINTS) and VERCEL_ROUTE_PARAM.encode() in query_string:
        query = parse_qsl(query_string.decode("latin-1"), keep_blank_values=True)
        original = next((value for name, value in query if name == VERCEL_ROUTE_PARAM), "")
        if re.fullmatch(r"/[A-Za-z0-9._/-]*", original) and not original.startswith("//"):
            path = original
            scope["query_string"] = urlencode(
                [(name, value) for name, value in query if name != VERCEL_ROUTE_PARAM]
            ).encode("ascii")

    for prefix in VERCEL_ENTRYPOINTS:
        if path == prefix or path.startswith(prefix + "/"):
            path = path[len(prefix):] or "/"
            break

    if path != scope["path"]:
        scope["path"] = path
        scope["raw_path"] = path.encode("utf-8")

    with deadline_scope(phase_deadline(TURN_TIMEOUT)):
        response = await call_next(request)
    if path.rstrip("/") in {"/api/v1/agent/chat", "/api/v1/agent/chat/stream"}:
        response.headers["Cache-Control"] = "no-store"
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)

app.include_router(
    chat_router,
    prefix="/api/v1/chat",
    tags=["Chat"],
)
app.include_router(agent_router, prefix="/api/v1/agent/chat", tags=["Portal chat"])


@app.get("/", tags=["Health"])
@app.get("/health", tags=["Health"])
@app.get("/api/health", tags=["Health"])
@app.get("/api/index.py", tags=["Health"])
@app.get("/api/index.py/health", tags=["Health"])
def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "UniGuide AI API"}
