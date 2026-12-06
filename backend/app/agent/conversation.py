"""Conversational intents (greetings, identity, thanks) and polite out-of-scope messaging."""

import re

from app.agent.understanding import fold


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
    r"hom nay|ngay mai|tuan nay|tuan sau)\b"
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
    r"^(?:(?:ok|vang|da|roi)\s+)?(?:cam\s+on(?:\s+(?:ban|nhieu|unimate|ad|bot))?|"
    r"thank(?:\s+you|s)?|tks|ty|tam\s+biet|bye+(?:\s+bye+)?|chao\s+tam\s+biet|hen\s+gap\s+lai)$"
)


def strip_greeting_prefix(question: str) -> str:
    """Remove leading casual greetings when followed by a real question."""
    text = " ".join(question.split())
    if not text:
        return ""
    stripped = GREETING_PREFIX.sub("", text, count=1).strip()
    return stripped if stripped else text


def conversational_reply(question: str, *, portal: bool = True) -> str | None:
    """Handle greetings, identity/capability queries, and thanks without hitting retrieval."""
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

    if THANKS_OR_FAREWELL.fullmatch(normalized):
        return "Không có gì đâu ạ! Khi nào cần tra cứu quy chế hay kiểm tra thông tin học vụ, bạn cứ nhắn lại cho mình nhé."

    return None
