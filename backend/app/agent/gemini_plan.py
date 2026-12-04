"""Function calling for source selection. Never send retrieved material here."""

import json
import os
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from app.deadline import phase_deadline, run_upstream_before_deadline
from app.rag.from_scratch import llm
from app.schemas.agent import HandbookTopic, LiveTool


class PlanningError(RuntimeError):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


def select_sources(instruction: str, public_context: str) -> str:
    """Call Gemini with the question and bounded routing metadata only."""
    llm._ensure_env()
    key = os.getenv("GEMINI_API_KEY", "").strip() or llm.GEMINI_API_KEY
    model = os.getenv("GEMINI_MODEL", "").strip() or llm.GEMINI_MODEL
    if not key or not re.fullmatch(r"[a-zA-Z0-9._-]+", model):
        raise PlanningError("configuration")
    declaration = {
        "name": "select_sources",
        "description": "Chọn các nguồn chỉ đọc để trả lời. Chỉ backend thực hiện đọc dữ liệu.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "tools": {"type": "ARRAY", "maxItems": 4, "items": {"type": "STRING", "enum": list(LiveTool)}},
                "handbook": {"type": "BOOLEAN"},
                "topic": {"type": "STRING", "enum": list(HandbookTopic), "nullable": True},
                "page": {"type": "BOOLEAN"},
            },
            "required": ["tools", "handbook", "page"],
        },
    }
    payload = {
        "systemInstruction": {"parts": [{"text": instruction}]},
        "contents": [{"role": "user", "parts": [{"text": public_context}]}],
        "tools": [{"functionDeclarations": [declaration]}],
        "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["select_sources"]}},
        "generationConfig": {"temperature": 0},
    }
    req = Request(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                  data=json.dumps(payload, ensure_ascii=False).encode(),
                  headers={"Content-Type": "application/json", "x-goog-api-key": key}, method="POST")
    deadline = phase_deadline(8.0)

    def load_response(timeout):
        with urlopen(req, timeout=timeout) as response:
            return json.load(response)

    try:
        value = run_upstream_before_deadline(load_response, deadline)
        parts = value["candidates"][0]["content"]["parts"]
        calls = [part["functionCall"] for part in parts if "functionCall" in part]
        if len(calls) != 1 or calls[0]["name"] != "select_sources":
            raise PlanningError("invalid_response")
        return json.dumps(calls[0]["args"], ensure_ascii=False)
    except HTTPError as error:
        status = error.code
        error.close()
        reason = "rate_limit" if status == 429 else "configuration" if status in (401, 403, 404) else "provider"
        raise PlanningError(reason) from None
    except (URLError, TimeoutError, OSError):
        raise PlanningError("network") from None
    except (KeyError, TypeError, IndexError, ValueError):
        raise PlanningError("invalid_response") from None
