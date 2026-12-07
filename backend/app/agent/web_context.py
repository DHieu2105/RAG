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


def resolve_handbook_question(question: str, history: list[dict[str, str]]) -> str:
    """Use the nearest substantive user turn; never use assistant claims as evidence.

    A new explicit topic wins. An unrelated user turn blocks older topics, while
    acknowledgments and previously resolved elliptical turns may be skipped.
    """
    question = rewrite(question)
    normalized = fold(question)
    if not FOLLOWUP.search(normalized):
        return question
    if any(re.search(rf"\b(?:{pattern})\b", normalized) for pattern, _ in TOPICS):
        return question
    for message in reversed(history[-12:]):
        if message.get("role") != "user":
            continue
        previous = fold(rewrite(message.get("content", "")[:2000]))
        topics = [label for pattern, label in TOPICS if re.search(rf"\b(?:{pattern})\b", previous)]
        if len(topics) == 1:
            return f"{question} (Về {topics[0]})"
        if topics:
            return question  # Multiple possible antecedents: do not guess.
        if FOLLOWUP.search(previous) or previous.strip(" .!?") in {"ok", "vang", "cam on", "da"}:
            continue
        break
    return question
