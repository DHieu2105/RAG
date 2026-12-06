"""Positive projection for Gemini requests. Raw text and session data stay local."""

import os
import re

from app.agent.understanding import fold, public_question, rewrite
from app.schemas.agent import ConversationContext, PageContext


# Common academic vocabulary, operators, connectors and personal pronouns.
# No names, user identifiers, technical secrets, URLs or arbitrary numbers.
WORDS = frozenset("""
a b b+ c c+ d d+ f gpa tc hk ai anh huong ap bao bang ban banh bat bau bay bi biet binh bo boi bon buoc buoi
ca cac cach can canh cao cap cham chan chenh chi chia chinh cho chua chuyen co con cong cua cung cu cuoi
da dai dang danh dat dau day de den dieu diem dien doi dong du dung duoc duoi dua duoc duong
giai giam gioi gi gio giua goi gop gan gia giu hai han hanh hang hau het he hien hieu hin hoc hoi hon hoac
ich k67 ke ket khai khac khi khich khien kho khoi khong ky lai lam lan lap lay len le lieu lich loai long lui
luong luot luy muc mien minh mon mot mua muon moi nam nao nang nay neu nen ngan nghe nghia nghiep
nhat nhan nhat nhieu nho nhu nhung no noi nop nua o pham phan phat phi phong phu phuong qua quan quy ra rang
ren rot rut sau sao sach san sat sap sinh so som sua suot t tai tang tap tat te thang thanh thap thay the them thi
thieu thoa thoi thu thuc thuoc thuong tien tien trien tinh tin to toi ton tong tot tra trang trinh truoc tron truot
truong truong tu tuan tich tuc tung tuong uoc ung uu va vai vay ve vien viec voi vot vuot xa xac xep xem xin xong
xuat yeu yeu to y viet ky xet xinh xin ho so hoc tap diem yeu manh nhan xet thong tin thoi gian doc den tac dong
keo on on dinh toan ket qua phai da tung so sanh nhe the nao tai sao truong hop gia su neu muc tieu ke hoach
cai thien trong giua ngoai nhin ghi trach nhiem do an lich thi quy trinh duoc dat bao lau dua vao con lai dang hoc
chi phi tang len xet duyet ap dung den het vuong bo sung it nhat nhieu nhat co the diem chu xep loai tich luy
quan diem dieu kien can thiet toi da toi thieu chinh thuc giua ky chuyen can cuoi ky de xuat quy dinh canh bao
""".split())
BLOCKED = re.compile(r"https?://|www\.|[@<>\x60]|\b(?:mssv|ma sinh vien|token|api key|mat khau|cookie|bearer|ten|nguoi ten)\b", re.I)
NUMERIC = re.compile(r"\b(?:gpa|muc tieu(?: gpa)?|ky|nam thu|dieu|khoan|trang)\s+\d{1,2}(?:[.,]\d{1,3})?\b|"
                     r"\b\d{1,3}\s+(?:tin chi|mon|hoc phan|diem)\b|\b20\d{2}\s*[-–/]\s*20\d{2}\b")
TOKENS = re.compile(r"\d+(?:[.,]\d+)?|[a-z]+\+?|[?.,;!%]")


def enabled() -> bool:
    return os.getenv("UNIGUIDE_AGENTIC_ENABLED") == "1" and os.getenv("UNIGUIDE_AGENT_MODEL_ENABLED") == "1"


def projected_question(text: str) -> str | None:
    # The same folded spelling may denote a name or an academic word. Preserve
    # the unambiguous pronouns, but never forward title-cased sequences as names.
    text = re.sub(r"\b(?:[A-ZÀ-ỸĐ][a-zà-ỹđ]+[ \t]+){1,4}[A-ZÀ-ỸĐ][a-zà-ỹđ]+\b", "[ẩn]", text)
    text = re.sub(r"\b(?:Minh|Anh)\b", "[ẩn]", text)
    text = fold(rewrite(text))
    if len(text) > 650 or BLOCKED.search(text):
        return None
    bounds = [match.span() for match in NUMERIC.finditer(text)]
    pieces = []
    for match in TOKENS.finditer(text):
        word = match[0]
        if word in WORDS or word in {"?", ".", ",", ";", "!"} or (
            word[0].isdigit() and any(start <= match.start() and match.end() <= end for start, end in bounds)
        ):
            pieces.append(word)
        elif not pieces or pieces[-1] != "[ẩn]":
            pieces.append("[ẩn]")
    if sum(value in WORDS for value in pieces) < 2:
        return None
    return " ".join(pieces)


def request_package(text: str, previous: ConversationContext, page: PageContext | None, *, fixture: bool) -> dict | None:
    if not fixture:
        public = public_question(rewrite(text))
        return {"question": public, "access": "public_handbook"} if public else None
    safe = projected_question(text)
    if not safe:
        return None
    context = previous.model_dump(mode="json", include={"intent", "term", "term_reference", "academic_years",
                                                         "academic_year", "semester_in_year", "assumptions", "analysis",
                                                         "handbook_topic"}, exclude_none=True)
    if previous.course_code:
        context["has_course_reference"] = True
    package = {"question": safe, "context": context, "access": "attested_fixture"}
    if page:
        package["page_reference"] = {"page": page.page, "term": page.term}
    return package
