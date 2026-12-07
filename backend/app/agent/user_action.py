"""Current-turn action classification, independent of historical personal data."""
from dataclasses import dataclass
import re
from app.agent.understanding import fold, rewrite


@dataclass(frozen=True)
class UserAction:
    action: str
    subject: str | None


def current_request(question: str) -> str:
    """Remove an explicitly rejected trailing request, not factual negations."""
    return re.split(r"[,;]\s*(?:không|khong)\s+(?:hỏi|hoi|muốn hỏi|muon hoi)\b", question, maxsplit=1, flags=re.I)[0].strip()


def school_policy(question: str) -> bool:
    return bool(re.search(r"\b(?:so tay|quy dinh (?:cua )?truong|quy che (?:cua )?truong|theo truong)\b", fold(question)))


def classify_action(question: str) -> UserAction:
    text = fold(rewrite(current_request(question)))
    text = re.sub(r"\bntn\b", "nhu the nao", text)
    text = re.sub(r"\bdiem tb\b", "diem trung binh", text)
    subject = next((name for name, pattern in (
        ("gpa", r"gpa|diem trung binh"), ("tuition", r"hoc phi|cong no"),
        ("scholarship", r"hoc bong"),
    ) if re.search(rf"\b(?:{pattern})\b", text)), None)
    explain = re.search(r"\b(?:cach tinh|cong thuc|tinh (?:sao|the nao|nhu the nao|kieu gi)|tinh gpa (?:sao|ntn|nhu the nao)|giai thich)\b", text)
    personal = re.search(r"\b(?:toi|minh|em|ca nhan)\b", text)
    if subject == "gpa" and re.search(r"\b(?:vi sao|tai sao|sao .*thap|phan tich|tinh sai|doi chieu|giam so voi|giam .*ky|thap hon)\b", text):
        return UserAction("analyze", subject)
    if "hoc bong" in text:
        return UserAction("assess" if personal and re.search(r"\b(?:toi|minh|em)\s+(?:co|da|du|duoc|dat|thuoc)|\bcua (?:toi|minh|em)\b", text) else "policy", "scholarship")
    if subject and explain and len(split_requests(question)) == 1 and not re.search(r"\b(?:dong thoi|va cho|roi xem)\b", text):
        return UserAction("explain", subject)
    if subject == "gpa" and re.search(r"\b(?:can bao nhieu|de .*dat|neu|gia su|muc tieu)\b", text):
        return UserAction("simulate", subject)
    if subject == "gpa" and re.search(r"\b(?:sao|vi sao|tai sao|phan tich|keo|thap)\b", text):
        return UserAction("analyze", subject)
    if subject == "scholarship":
        return UserAction("assess" if personal else "policy", subject)
    return UserAction("lookup" if personal and subject else "other", subject)


def explanation(question: str) -> str | None:
    if school_policy(question):
        return None
    action = classify_action(question)
    if action.action != "explain":
        return None
    if action.subject == "gpa":
        return (
            "GPA thường là trung bình có trọng số tín chỉ:\n\n"
            "**GPA = Σ(điểm quy đổi của môn × số tín chỉ môn) / Σ(số tín chỉ được tính).**\n\n"
            "1. Quy đổi điểm từng môn về cùng thang điểm.\n"
            "2. Nhân điểm với số tín chỉ, cộng các tích rồi chia tổng tín chỉ được tính.\n\n"
            "Ví dụ giả định trên thang 4: môn A 3 tín chỉ đạt 3,0; môn B 2 tín chỉ đạt 4,0. "
            "GPA = (3 × 3,0 + 2 × 4,0) / 5 = **3,4/4**.\n\n"
            "Đây là công thức chung. Bảng quy đổi, môn được tính và cách xử lý học lại phải đối chiếu quy định của trường."
        )
    if action.subject == "tuition":
        return (
            "Với cách thu theo tín chỉ, công thức chung là:\n\n"
            "**Học phí = Σ(số tín chỉ tính phí của môn × đơn giá tín chỉ của môn).**\n\n"
            "1. Xác định các môn tính phí và số tín chỉ.\n"
            "2. Áp đơn giá đúng ngành, khóa và loại học phần; cộng các khoản rồi đối chiếu miễn giảm, điều chỉnh.\n\n"
            "Ví dụ giả định: 15 tín chỉ cùng đơn giá 500.000 đồng thì học phí là **7.500.000 đồng**, trước miễn giảm. "
            "Đơn giá này chỉ minh họa. Công nợ còn phải đối chiếu số tiền đã nộp và các điều chỉnh trên cổng sinh viên."
        )
    return None


def split_requests(question: str) -> list[str]:
    """Split explicit independent requests; preserve comparisons and shared lists."""
    shared = re.fullmatch(r"\s*(cách tính|công thức tính)\s+(GPA|học phí)\s+và\s+(GPA|học phí)[?.!\s]*", question, re.I)
    if shared and shared[2].casefold() != shared[3].casefold():
        return [shared[1] + " " + shared[2], shared[1] + " " + shared[3]]
    normalized = fold(question)
    if re.search(r"\b(?:so sanh|chenh lech|doi chieu)\b", normalized) and not re.search(r"\b(?:cach tinh|cong thuc)\b", normalized):
        return [question]
    parts = re.split(r"\s*(?:;|[?？]\s+(?=\S)|\s+(?:và|đồng thời|rồi)\s+(?=(?:tôi|minh|mình|em|cho|xem|giải thích|cách|tính|kiểm tra)\b))\s*", question, flags=re.I)
    parts = [part.strip() for part in parts if part.strip()]
    return parts if 1 < len(parts) <= 4 else [question]
