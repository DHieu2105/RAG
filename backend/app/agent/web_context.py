"""Resolve elliptical handbook questions without copying facts from chat history."""

import re

from app.agent.understanding import fold, rewrite


# Only these public topic labels may be carried into the next retrieval query.
TOPICS = (
    (r"hoc bong", "học bổng"),
    (r"tot nghiep|ra truong", "tốt nghiệp"),
    (r"hoc phi|cong no", "học phí"),
    (r"ren luyen", "điểm rèn luyện"),
    (r"canh bao|thoi hoc", "cảnh báo học tập và thôi học"),
    (r"hoc lai|cai thien", "học lại và cải thiện"),
    (r"dang ky|tin chi", "đăng ký tín chỉ"),
    (r"ngoai ngu|tin hoc|chuan dau ra", "chuẩn đầu ra"),
)
FOLLOWUP = re.compile(
    r"^(?:con|the|vay|neu vay)\b|\b(?:thi sao|loai do|truong hop do|"
    r"dieu kien do|quy dinh do|tom tat|ngan gon|giai thich ro hon|cu the hon)\b"
)


from dataclasses import dataclass, field


@dataclass
class HandbookContext:
    topics: list[str] = field(default_factory=list)
    rank: str | None = None
    term: str | None = None
    course: str | None = None
    request: str = ""


def resolve_handbook_question(question: str, history: list[dict[str, str]]) -> str:
    state = HandbookContext()
    users = [m.get("content", "")[:2000] for m in history[-12:] if m.get("role") == "user"]
    for index, raw in enumerate([*users, question]):
        text = rewrite(raw)
        normalized = fold(text)
        topics = [label for pattern, label in TOPICS if re.search(rf"\b(?:{pattern})\b", normalized)]
        followup = bool(FOLLOWUP.search(normalized))
        refine = (state.topics == ["học bổng"] and topics == ["điểm rèn luyện"]
                  and bool(re.search(r"\b(?:can|bao nhieu|toi thieu)\b", normalized))
                  and not re.search(r"\b(?:quy dinh|cach tinh|chuyen)\b", normalized))
        if topics and not refine and topics != state.topics:
            state = HandbookContext(topics=topics)
        elif not topics and not followup and normalized.strip(" .!?") not in {"ok", "vang", "da", "cam on"}:
            state = HandbookContext()
        rank = re.search(r"\bloai (xuat sac|gioi|kha)\b", normalized)
        if rank:
            state.rank = {"xuat sac": "xuất sắc", "gioi": "giỏi", "kha": "khá"}[rank[1]]
        term = re.search(r"\b(?:hoc )?ky ([1-9][0-9]?)\b", normalized)
        if term:
            state.term = term[1]
        relative = re.search(r"\bky (truoc|sau)\b", normalized)
        if relative and not term and state.term:
            shifted = int(state.term) + (-1 if relative[1] == "truoc" else 1)
            state.term = str(shifted) if 1 <= shifted <= 40 else None
            # Use an absolute period in the resolved request, avoiding conflicting anchors.
            if state.term:
                text = re.sub(r"(?i)kỳ (?:trước|sau)", "học kỳ " + state.term, text)
        course = re.search(r"\b[A-Z]{2,8}[- ]?\d{2,6}[A-Z]?\b", text)
        if course:
            state.course = course[0].replace(" ", "")
        state.request = text
        if index == len(users) and len(state.topics) == 1 and (refine or (followup and not topics)):
            details = [state.topics[0]]
            if state.rank:
                details.append("loại " + state.rank)
            if state.term:
                details.append("học kỳ " + state.term)
            if state.course:
                details.append("học phần " + state.course)
            return text + " (Về " + ", ".join(details) + ")"
    return rewrite(question)


def clarify_handbook_question(question: str, history: list[dict[str, str]]) -> str | None:
    """Ask about unresolved policy references, never treat ambiguity as evidence."""
    text = fold(rewrite(question))
    if not re.search(r'\b(?:dieu kien do|quy dinh do|truong hop do|loai do)\b', text):
        return None
    if any(re.search(rf'\b(?:{pattern})\b', text) for pattern, _ in TOPICS):
        return None
    for message in reversed(history[-12:]):
        if message.get('role') != 'user':
            continue
        previous = fold(rewrite(message.get('content', '')[:2000]))
        topics = [label for pattern, label in TOPICS if re.search(rf'\b(?:{pattern})\b', previous)]
        if len(topics) == 1:
            return None
        if len(topics) > 1:
            return 'Bạn đang hỏi về ' + ' hay '.join(topics) + '?'
        if previous.strip(' .!?') not in {'ok', 'vang', 'cam on', 'da'} and not FOLLOWUP.search(previous):
            break
    return 'Bạn đang nhắc tới điều kiện hoặc quy định nào? Bạn nêu rõ nội dung để mình kiểm tra đúng nguồn nhé.'
