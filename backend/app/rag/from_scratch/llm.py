"""Generate answers with Google Gemini API using the standard library."""

import json
import os
from pathlib import Path
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import load_dotenv

from app.deadline import phase_deadline, remaining_seconds, run_upstream_before_deadline


SYNTHESIS_TIMEOUT = 16.0
ATTEMPT_TIMEOUT = 12.0
RETRY_DELAY = 0.5
MIN_RETRY_WINDOW = 3.0
TRANSIENT_STATUS = {500, 502, 503, 504}


class GeminiFailure(RuntimeError):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__("Không thể gọi Gemini API.")


def configured_model() -> str:
    return os.getenv("GEMINI_MODEL", "").strip() or GEMINI_MODEL or "gemini-3.5-flash-lite"


def _ensure_env() -> None:
    backend_env = Path(__file__).resolve().parents[3] / ".env"
    if backend_env.exists():
        load_dotenv(backend_env, override=False)
    load_dotenv(override=False)


_ensure_env()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

SYSTEM_PROMPT = """Bạn là UniMate, trợ lý học vụ thông minh hỗ trợ sinh viên giải đáp quy chế, quy định từ Sổ tay sinh viên.

Quy tắc trả lời BẮT BUỘC:
1. TRẢ LỜI NGẮN GỌN, SÚC TÍCH, ĐÚNG TRỌNG TÂM CÂU HỎI. Nếu câu hỏi chỉ hỏi một mức, một đối tượng hoặc một điều kiện cụ thể (ví dụ chỉ hỏi học bổng loại Giỏi hoặc chỉ hỏi loại Xuất sắc), CHỈ trích đúng phần được hỏi (và điều kiện chung bắt buộc nếu cần), KHÔNG liệt kê lan man các mức hay mục không được hỏi. Tuyệt đối không mở bài hay chào hỏi dài dòng.
2. Trình bày bằng các gạch đầu dòng rõ ràng (- ...). Mỗi ý bắt buộc phải trên một dòng riêng biệt, không viết liền khối.
3. ĐIỀU KHOẢN TRÍCH DẪN: Ở cuối mỗi gạch đầu dòng, BẮT BUỘC ghi rõ căn cứ quy định trong ngoặc đơn dựa trên metadata của [Tài liệu tham khảo], ví dụ: *(Khoản 1 Điều 15, Trang 25)* hoặc *(Điều 11, Trang 23)* hoặc *(Phần 2.7, Trang 50)*.
4. Chỉ sử dụng thông tin có trong [Tài liệu tham khảo]. Giữ nguyên các con số, ngưỡng điểm, số tín chỉ, mốc thời gian và điều kiện bắt buộc. Tuyệt đối không suy đoán hay thêm thắt ngoài tài liệu.
   Sổ tay nêu quy định chung. Không dùng nội dung sổ tay hoặc lịch sử hội thoại để khẳng định mã sinh viên, điểm, lịch, công nợ hoặc kết quả xét duyệt của người hỏi. Với câu hỏi kết hợp, nêu quy định có căn cứ và thông tin hồ sơ cần được xác minh.
5. Nếu tài liệu tham khảo hoàn toàn không có thông tin liên quan hoặc không thể trả lời, hãy trả lời chính xác:
   "Không tìm thấy thông tin liên quan trong sổ tay sinh viên."
"""


def _request_gemini(
    system_prompt: str,
    prompt_text: str,
    history: list[dict[str, str]] | None = None,
    *,
    json_response: bool = False,
    response_schema: dict | None = None,
    max_output_tokens: int = 2048,
    retry: bool = True,
    usage: dict | None = None,
) -> str:
    """Send request to Google Gemini API using urllib with transient retry."""
    _ensure_env()
    api_key = os.getenv("GEMINI_API_KEY", "").strip() or GEMINI_API_KEY
    model = configured_model()
    if not api_key:
        raise ValueError("Chưa cấu hình GEMINI_API_KEY trong .env")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    contents: list[dict[str, Any]] = []
    if history:
        for msg in history:
            role = "user" if msg.get("role") == "user" else "model"
            contents.append({
                "role": role,
                "parts": [{"text": msg.get("content", "")}],
            })

    contents.append({
        "role": "user",
        "parts": [{"text": prompt_text}],
    })

    payload = {
        "system_instruction": {
            "parts": [{"text": system_prompt}],
        },
        "contents": contents,
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": max_output_tokens,
        },
    }
    if json_response or response_schema:
        payload["generationConfig"]["responseMimeType"] = "application/json"
    if response_schema:
        payload["generationConfig"]["responseJsonSchema"] = response_schema

    request_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = Request(
        url,
        data=request_body,
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )

    deadline = phase_deadline(SYNTHESIS_TIMEOUT)
    reason = "network"
    for attempt in range(2 if retry else 1):
        attempt_deadline = min(deadline, phase_deadline(ATTEMPT_TIMEOUT))
        timeout = remaining_seconds(attempt_deadline)
        if timeout <= 0 or (attempt > 0 and timeout < MIN_RETRY_WINDOW):
            raise GeminiFailure(reason)
        try:
            response_data = run_upstream_before_deadline(
                lambda seconds: _load_response(request, seconds), attempt_deadline,
            )
            break
        except HTTPError as exc:
            retryable = exc.code in TRANSIENT_STATUS
            reason = (
                "rate_limit" if exc.code == 429
                else "configuration" if exc.code in {401, 403, 404}
                else "provider"
            )
            exc.close()
        except (URLError, TimeoutError):
            retryable = True
            reason = "network"
        except (OSError, ValueError):
            raise GeminiFailure("network") from None
        # Keep quota responses and permanent failures out of the retry loop.
        if not retry or not retryable or attempt > 0 or remaining_seconds(deadline) < RETRY_DELAY + MIN_RETRY_WINDOW:
            raise GeminiFailure(reason)
        time.sleep(RETRY_DELAY)

    if usage is not None:
        info = response_data.get("usageMetadata") or {}
        usage.update({
            key: info[key]
            for key in ("promptTokenCount", "totalTokenCount", "thoughtsTokenCount", "candidatesTokenCount")
            if isinstance(info.get(key), int) and info[key] >= 0
        })

    candidates = response_data.get("candidates", [])
    if candidates and "content" in candidates[0]:
        parts = candidates[0]["content"].get("parts", [])
        texts = [
            part["text"]
            for part in parts
            if isinstance(part, dict) and "text" in part and not part.get("thought")
        ]
        if texts:
            return "".join(texts).strip()

    return "Không nhận được phản hồi từ Gemini API."


def _load_response(request: Request, timeout: float) -> dict:
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def generate_answer(
    question: str,
    context: str,
    history: list[dict[str, str]] | None = None,
) -> str:
    """Ask Google Gemini API to answer a question using only the supplied context."""
    prompt_text = (
        f"Câu hỏi: {question}\n\n"
        f"[Tài liệu tham khảo]:\n{context}"
    )
    return _request_gemini(SYSTEM_PROMPT, prompt_text, history=history)
