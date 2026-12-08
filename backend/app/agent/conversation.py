"""Conversational intents, per-session history memory, and LLM-driven clarification."""

from collections import OrderedDict
import os
import re
from threading import Lock

from app.agent.understanding import fold
from app.rag.from_scratch.llm import GEMINI_API_KEY, GeminiFailure, _ensure_env, _request_gemini


MAX_CONVERSATIONS = 200
MAX_HISTORY_MESSAGES = 12
MAX_STORED_ANSWER_CHARS = 2400
_HISTORY_LOCK = Lock()
_CONVERSATION_HISTORY: OrderedDict[str, list[dict[str, str]]] = OrderedDict()

OUT_OF_SCOPE_ANSWER = (
    "Hiện tại mình chỉ hỗ trợ tra cứu quy chế trong Sổ tay sinh viên và thông tin học vụ cá nhân "
    "(như điểm GPA, bảng điểm, lịch học, lịch thi, học phí, điểm rèn luyện, điều kiện học bổng và tốt nghiệp), "
    "nên chưa thể giải đáp các câu hỏi nằm ngoài phạm vi này. Bạn cứ hỏi mình bất kỳ vấn đề học vụ nào nhé!"
)

DOMAIN_GUARD = re.compile(
    r"\b(?:gpa|diem|hoc phi|hoc bong|tin chi|tot nghiep|lich hoc|thoi khoa bieu|lich thi|"
    r"ren luyen|canh bao|hoc lai|cai thien|mon|hoc phan|quy che|so tay|dieu|khoan|ho so|"
    r"mssv|cong no|vay von|ktx|noi tru|bao hiem|thoi hoc|dang ky|chuong trinh|chung chi|"
    r"ky nay|ky truoc|ky sau|nam nhat|nam hai|nam ba|nam tu|nam hoc|"
    r"hom nay|ngay mai|tuan nay|tuan sau|khen thuong|quyet dinh|mien|giam)\b"
)
COURSE_OR_POLICY_REF = re.compile(
    r"\b[A-Z]{2,6}\s*-?\s*\d{2,4}[A-Z]?\b|\b(?:dieu|khoan|ky)\s+\d{1,2}\b",
    re.I,
)

GREETING_PREFIX = re.compile(
    r"^\s*(?:xin\s+chao|chao\s+(?:ban|unimate|ad|bot|cau|em|anh|chi)|"
    r"hello|hey|hi|alo|oi|e|ê)\b[,!.:;\s-]*",
    re.I,
)

PURE_GREETING = re.compile(
    r"^(?:xin\s+chao|chao(?:\s+(?:ban|unimate|ad|bot|cau|em|anh|chi|nhe|nha|moi\s+nguoi))?|"
    r"hello|hey|hi+|alo+|e+|oi+|ban\s+oi|ad\s+oi|bot\s+oi|unimate\s+oi|co\s+ai\s+(?:khong|o\s+day\s+khong)|"
    r"chao\s+buoi\s+(?:sang|chieu|toi)|good\s+(?:morning|afternoon|evening))$"
)

IDENTITY_OR_CAPABILITY = re.compile(
    r"\b(?:may\s+la\s+ai|ban\s+la\s+ai|cau\s+la\s+ai|em\s+la\s+ai|ten\s+gi|ten\s+la\s+gi|"
    r"ai\s+day|ai\s+vay|gioi\s+thieu\s+ban\s+than|unimate\s+la\s+(?:gi|ai)|"
    r"(?:ban|may|cau|bot|unimate)\s+(?:lam|giup|ho\s+tro|tra\s+cuu)\s+(?:duoc|nhung)\s+gi|"
    r"biet\s+lam\s+gi|co\s+tac\s+dung\s+gi|co\s+chuc\s+nang\s+gi|hoi\s+duoc\s+gi)\b"
)

THANKS_OR_FAREWELL = re.compile(
    r"\b(?:cam\s+on|thank(?:\s+you|s)?|tks|ty|tam\s+biet|bye+(?:\s+bye+)?|hen\s+gap\s+lai)\b"
)
ACKNOWLEDGMENT = re.compile(
    r"^(?:ok+|oke+|okay|vang|da|roi|um+|uh+|o|a|hieu\s+roi|ro\s+roi|the\s+a|vay\s+a|duoc\s+roi)$"
)

META_FOLLOWUP = re.compile(
    r"\b(?:noi\s+ngan\s+gon|tom\s+tat(?:\s+lai|\s+ngan\s+gon)?|ngan\s+gon(?:\s+lai)?|rut\s+gon(?:\s+lai)?|"
    r"ngan\s+lai|noi\s+gon|dai\s+qua|giai\s+thich\s+(?:ro|de\s+hieu|them|lai)?|"
    r"y\s+(?:ban|may)\s+la\s+(?:sao|gi)|hieu\s+roi|chua\s+hieu|noi\s+lai\s+xem|cu\s+the\s+hon|"
    r"nho\s+(?:context|ngu\s+canh|lich\s+su|cau\s+truoc|cu|khong|k|ko)|"
    r"(?:nay|luc\s+nay|vua\s+nay|truoc\s+do)\s+(?:toi|minh|em|tao)\s+hoi\s+gi)\b"
)

CONVERSATIONAL_SYSTEM_PROMPT = """Bạn là UniMate — trợ lý học vụ AI thân thiện, tự nhiên dành cho sinh viên, sử dụng RAG trên Sổ tay sinh viên và kết nối dữ liệu Cổng sinh viên.

Nguyên tắc trả lời:
1. Đọc kỹ lịch sử hội thoại trước đó (nếu có) để hiểu đúng ngữ cảnh tin nhắn hiện tại của người dùng.
2. Nếu người dùng nhắn ký tự hoặc cụm từ quá ngắn, mơ hồ, khó hiểu (ví dụ: "o", "a", "?", "hả") mà lịch sử trước đó không đủ để đoán rõ ý, hãy hỏi lại thật tự nhiên và ngắn gọn xem họ muốn nói gì (ví dụ hỏi rõ "o" nghĩa là gì) và gợi ý ngắn gọn những việc bạn có thể hỗ trợ.
3. Nếu lịch sử trước đó vừa có câu trả lời học vụ và người dùng chỉ phản hồi ngắn ("ok", "ừ", "o", "thế à", "cảm ơn") hoặc nhờ tóm tắt / giải thích dễ hiểu hơn, hãy phản hồi tự nhiên bám đúng nội dung đã trao đổi trước đó.
4. Nếu câu hỏi rõ ràng nằm ngoài phạm vi Sổ tay sinh viên và học vụ (ví dụ thời tiết, lập trình ngoài lề, cấp laptop miễn phí, đời sống không có trong sổ tay), hãy từ chối khéo, lịch sự bằng tiếng Việt và nêu rõ rằng hiện tại mình chỉ hỗ trợ tra cứu quy chế trong Sổ tay sinh viên và thông tin học vụ cá nhân nên chưa thể giải đáp các câu hỏi nằm ngoài phạm vi này.
5. TUYỆT ĐỐI không bịa điểm GPA, lịch học, lịch thi, học phí, tên môn hay điều khoản quy chế nếu thông tin đó chưa xuất hiện trong lịch sử hội thoại.
6. Trả lời bằng tiếng Việt tự nhiên, thân thiện, ngắn gọn (2–4 câu)."""


def strip_greeting_prefix(question: str) -> str:
    """Remove leading casual greetings when followed by a real question."""
    text = " ".join(question.split())
    if not text:
        return ""
    stripped = GREETING_PREFIX.sub("", text, count=1).strip()
    return stripped if stripped else text


def get_conversation_history(
    conversation_id: str,
    explicit: list[dict[str, str]] | None = None,
    limit: int = 8,
) -> list[dict[str, str]]:
    """Return recent conversation turns from explicit request history or bounded memory."""
    if explicit:
        cleaned = [
            {"role": str(item.get("role", "user")), "content": str(item.get("content", ""))[:MAX_STORED_ANSWER_CHARS]}
            for item in explicit
            if item.get("content")
        ]
        return cleaned[-limit:]
    if not conversation_id:
        return []
    with _HISTORY_LOCK:
        stored = _CONVERSATION_HISTORY.get(conversation_id)
        if not stored:
            return []
        _CONVERSATION_HISTORY.move_to_end(conversation_id)
        return [dict(item) for item in stored[-limit:]]


def record_conversation_turn(conversation_id: str, question: str, answer: str) -> None:
    """Persist one user/assistant turn in bounded in-memory session storage."""
    if not conversation_id or not question.strip() or not answer.strip():
        return
    compact_answer = " ".join(answer.split())
    if len(compact_answer) > MAX_STORED_ANSWER_CHARS:
        compact_answer = compact_answer[:MAX_STORED_ANSWER_CHARS].rsplit(" ", 1)[0] + "..."
    with _HISTORY_LOCK:
        bucket = _CONVERSATION_HISTORY.get(conversation_id)
        if bucket is None:
            bucket = []
            _CONVERSATION_HISTORY[conversation_id] = bucket
        bucket.append({"role": "user", "content": question.strip()[:400]})
        bucket.append({"role": "assistant", "content": compact_answer})
        if len(bucket) > MAX_HISTORY_MESSAGES:
            del bucket[:-MAX_HISTORY_MESSAGES]
        _CONVERSATION_HISTORY.move_to_end(conversation_id)
        while len(_CONVERSATION_HISTORY) > MAX_CONVERSATIONS:
            _CONVERSATION_HISTORY.popitem(last=False)


def needs_conversational_llm(question: str, history: list[dict[str, str]] | None = None) -> bool:
    """Return True for greetings, identity, ambiguous short inputs, or meta follow-ups."""
    cleaned = re.sub(r"[?!.,;:\"'~`()]+", " ", fold(question))
    normalized = " ".join(cleaned.split())
    if not normalized:
        return True
    if DOMAIN_GUARD.search(normalized) or COURSE_OR_POLICY_REF.search(question):
        return False
    if conversational_reply(question) is not None:
        return True
    tokens = normalized.split()
    if len(tokens) <= 2 and len(normalized) <= 12:
        return True
    if META_FOLLOWUP.search(normalized):
        return True
    return False


def conversational_reply(question: str, *, portal: bool = True) -> str | None:
    """Deterministic fallback for greetings, identity/capability queries, and thanks."""
    cleaned = re.sub(r"[?!.,;:\"'~`()]+", " ", fold(question))
    normalized = " ".join(cleaned.split())
    if not normalized:
        return None
    if DOMAIN_GUARD.search(normalized):
        return None

    if PURE_GREETING.fullmatch(normalized):
        if portal:
            return (
                "Chào bạn! Mình là **UniMate**, trợ lý AI học vụ của bạn.\n\n"
                "Bạn có thể hỏi mình về **Sổ tay sinh viên** (miễn giảm học phí, học bổng, cảnh báo học tập, điều kiện tốt nghiệp...) "
                "hoặc **thông tin học vụ cá nhân** (GPA, bảng điểm, lịch học, lịch thi, công nợ học phí). Bạn cần mình hỗ trợ gì nào?"
            )
        return (
            "Chào bạn! Mình là **UniMate**, trợ lý AI tra cứu Sổ tay sinh viên.\n\n"
            "Bạn có thể hỏi mình về quy chế đào tạo, điều kiện học bổng, miễn giảm học phí, cảnh báo học tập hoặc điều kiện tốt nghiệp nhé!"
        )

    if IDENTITY_OR_CAPABILITY.search(normalized):
        if portal:
            return (
                "Mình là **UniMate** — trợ lý học vụ AI sử dụng RAG trên **Sổ tay sinh viên** và kết nối trực tiếp với **Cổng sinh viên**.\n\n"
                "Mình có thể giúp bạn:\n"
                "- Tra cứu chính xác quy chế, điều khoản trong Sổ tay sinh viên kèm trích dẫn nguồn.\n"
                "- Xem nhanh GPA, bảng điểm, lịch học, lịch thi, điểm rèn luyện và học phí cá nhân.\n"
                "- Phân tích tiến độ học tập, dự báo GPA hoặc gợi ý học lại / cải thiện dựa trên dữ liệu thực tế của bạn."
            )
        return (
            "Mình là **UniMate** — trợ lý học vụ AI sử dụng RAG trên **Sổ tay sinh viên**.\n\n"
            "Mình giúp bạn tra cứu chính xác các quy chế, điều kiện học bổng, miễn giảm học phí, quy trình đăng ký học và điều kiện tốt nghiệp kèm trích dẫn điều khoản cụ thể."
        )

    if THANKS_OR_FAREWELL.search(normalized):
        return "Không có gì đâu ạ! Khi nào cần tra cứu quy chế hay kiểm tra thông tin học vụ, bạn cứ nhắn lại cho mình nhé."

    if ACKNOWLEDGMENT.fullmatch(normalized):
        return "Vâng ạ! Nếu cần kiểm tra thêm điểm số, lịch học hay quy chế nào trong sổ tay, bạn cứ hỏi mình nhé."

    return None


def _local_meta_followup_reply(question: str, history: list[dict[str, str]] | None) -> str | None:
    """Summarize or recall the previous turn when Gemini is unavailable or disabled."""
    if not history:
        return None
    folded_q = fold(question)
    if not META_FOLLOWUP.search(folded_q):
        return None
    last_user = next((m["content"].strip() for m in reversed(history) if m.get("role") == "user" and m.get("content")), "")
    last_assistant = next((m["content"].strip() for m in reversed(history) if m.get("role") == "assistant" and m.get("content")), "")
    if not last_assistant and not last_user:
        return None

    if re.search(r"nho\s+(?:context|ngu\s+canh|lich\s+su|cau\s+truoc|cu)|hoi\s+gi", folded_q) and last_user:
        preview = " ".join(last_assistant.split())[:220]
        return f'Lúc nãy bạn vừa hỏi: "{last_user}".\n\nTóm tắt nội dung mình đã trả lời: {preview}{"..." if len(last_assistant) > 220 else ""}'

    if not last_assistant:
        return None
    cleaned = re.sub(r"^\*\*Trích đoạn liên quan trong sổ tay\*\*\s*", "", last_assistant).strip()
    raw_parts = re.split(r"(?:\n+|(?<=[.!?])\s+(?=[0-9]+\.|[-•]))", cleaned)
    bullets: list[str] = []
    for part in raw_parts:
        line = " ".join(part.split()).strip(" -•*")
        if len(line) < 12 or line.lower() in {"trích đoạn sổ tay", "trích dẫn sổ tay"}:
            continue
        if len(line) > 200:
            line = line[:197].rsplit(" ", 1)[0] + "..."
        bullets.append(f"- {line}")
        if len(bullets) >= 4:
            break
    if not bullets:
        short = " ".join(cleaned.split())[:280]
        return f"**Tóm tắt ngắn gọn:**\n\n{short}{'...' if len(cleaned) > 280 else ''}"
    return "**Tóm tắt ngắn gọn nội dung vừa rồi:**\n\n" + "\n".join(bullets)


def conversational_llm_reply(
    question: str,
    history: list[dict[str, str]] | None = None,
    *,
    portal: bool = True,
    out_of_scope: bool = False,
) -> tuple[str, str]:
    """Generate a context-aware natural reply with Gemini, falling back safely if offline."""
    _ensure_env()
    has_key = bool(os.getenv("GEMINI_API_KEY", "").strip() or GEMINI_API_KEY)
    online_enabled = (
        os.getenv("UNIGUIDE_AGENT_MODEL_ENABLED", "0") == "1"
        or os.getenv("UNIGUIDE_AGENT_HANDBOOK_ONLINE", "1" if has_key else "0") == "1"
        or not portal
    )
    if has_key and online_enabled:
        scope_note = (
            "Trạng thái hiện tại: Đang kết nối Cổng sinh viên (có thể xem GPA, bảng điểm, lịch học, lịch thi, học phí, rèn luyện) và tra cứu Sổ tay sinh viên."
            if portal
            else "Trạng thái hiện tại: Chế độ UniMate Web (chỉ tra cứu Sổ tay sinh viên, chưa có dữ liệu hồ sơ cá nhân)."
        )
        hint = (
            "Lưu ý thêm: Câu hỏi này nằm ngoài dữ liệu Sổ tay sinh viên và phạm vi học vụ, hãy từ chối khéo theo đúng quy tắc 4."
            if out_of_scope
            else "Hãy phản hồi tự nhiên dựa theo ngữ cảnh lịch sử hội thoại."
        )
        prompt = f"{scope_note}\n{hint}\nTin nhắn hiện tại của sinh viên: {question.strip()}"
        try:
            answer = _request_gemini(
                CONVERSATIONAL_SYSTEM_PROMPT,
                prompt,
                history=(history or [])[-8:],
                max_output_tokens=2048,
                retry=True,
            )
            if answer and answer.strip():
                return answer.strip(), "gemini"
        except (GeminiFailure, ValueError):
            pass

    if out_of_scope:
        return OUT_OF_SCOPE_ANSWER, "local"
    if meta_fallback := _local_meta_followup_reply(question, history):
        return meta_fallback, "local"
    if fallback := conversational_reply(question, portal=portal):
        return fallback, "local"
    tokens = fold(question).split()
    if len(tokens) >= 4 and not META_FOLLOWUP.search(fold(question)):
        return OUT_OF_SCOPE_ANSWER, "local"
    return (
        f"Mình chưa hiểu rõ ý bạn khi nhắn \"{question.strip()}\". "
        "Bạn muốn tra cứu quy chế trong Sổ tay sinh viên hay kiểm tra thông tin học vụ cá nhân (GPA, lịch học, lịch thi, học phí) nhỉ?"
    ), "local"


_CONTEXT_RESOLVER_PROMPT = """Bạn là bộ phân tích ngữ cảnh hội thoại thông minh của UniMate AI (trợ lý học vụ dùng RAG Sổ tay sinh viên + API Cổng sinh viên).
Dựa vào lịch sử hội thoại trước đó và trạng thái ngữ cảnh hiện tại, hãy phân loại tin nhắn mới nhất của sinh viên thành ĐÚNG 1 JSON object:
- Nếu câu hỏi dạng Có/Không hoặc xác nhận ngắn (ví dụ: 'có hay không', 'có không', 'được không', 'vậy có bị đuổi không') ngay sau một câu trả lời trong lịch sử: BẮT BUỘC trả {"action": "direct", "answer": "..."} chốt thẳng **Có / Không / Có điều kiện** bám đúng nội dung lịch sử vừa trả lời, KHÔNG BAO GIỜ được bảo "chưa đủ rõ ý".
- Nếu câu hỏi có thể trả lời TRỰC TIẾP từ thông tin đã có sẵn trong lịch sử (ví dụ: hỏi chi tiết về lịch vừa liệt kê, nhờ tóm tắt, giải thích dễ hiểu hơn) HOẶC chỉ có vài ký tự vô nghĩa khi lịch sử trống:
  {"action": "direct", "answer": "<câu trả lời tiếng Việt tự nhiên, thân thiện, bám sát lịch sử, KHÔNG bịa số liệu chưa có>"}
- Nếu câu hỏi là câu hỏi nối tiếp hoặc hỏi trực tiếp về dữ liệu cá nhân (lịch học, lịch thi, GPA, học phí) hay quy chế sổ tay (ví dụ: 'mấy giờ', 'ngày mai học gì', 'loại tốt là bao nhiêu điểm', 'có con số không' khi vừa nói về điểm rèn luyện loại Tốt):
  {"action": "rewrite", "question": "<câu hỏi tiếng Việt đầy đủ chủ đề, từ khóa cụ thể (ví dụ: 'Kết quả rèn luyện loại Tốt là bao nhiêu điểm?') để hệ thống tra cứu chính xác ngay>"}
TUYỆT ĐỐI KHÔNG hỏi xin phép kiểu 'Bạn muốn mình tra không?' khi người dùng đã hỏi rõ ràng — hãy rewrite ngay để hệ thống trả kết quả.
Chỉ trả JSON hợp lệ, không thêm markdown."""


def resolve_with_gemini_context(
    question: str,
    history: list[dict[str, str]] | None,
    context_summary: str = "",
) -> tuple[str, str] | None:
    """Use Gemini + conversation history to resolve follow-ups or answer naturally."""
    _ensure_env()
    has_key = bool(os.getenv("GEMINI_API_KEY", "").strip() or GEMINI_API_KEY)
    if not has_key or not (history or context_summary):
        return None
    prompt = (
        f"Ngữ cảnh phiên hiện tại: {context_summary or 'Chưa có'}\n"
        f"Tin nhắn mới nhất của sinh viên: {question.strip()}"
    )
    try:
        raw = _request_gemini(
            _CONTEXT_RESOLVER_PROMPT,
            prompt,
            history=(history or [])[-8:],
            json_response=True,
            max_output_tokens=1024,
            retry=False,
        )
        import json as _json
        cleaned = re.sub(r"^\s*\x60{3}(?:json)?\s*|\s*\x60{3}\s*$", "", raw or "", flags=re.I)
        data = _json.loads(cleaned)
        action = data.get("action")
        if action == "direct" and isinstance(data.get("answer"), str) and data["answer"].strip():
            return "direct", data["answer"].strip()
        if action == "rewrite" and isinstance(data.get("question"), str) and data["question"].strip():
            return "rewrite", data["question"].strip()
    except Exception:
        return None
    return None
