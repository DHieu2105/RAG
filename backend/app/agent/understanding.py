"""Vietnamese lexical normalization and public-egress safety checks."""

import re
import unicodedata


def fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
    return "".join(char for char in decomposed if not unicodedata.combining(char))


# Abbreviations are word tokens. Ambiguous initials are expanded only in their phrase.
ALIASES = {
    "kì": "kỳ", "ki": "kỳ", "hk": "học kỳ", "trc": "trước", "bn": "bao nhiêu", "bnh": "bao nhiêu",
    "ko": "không", "kh": "không", "k0": "không",
    "đk": "điều kiện", "dk": "điều kiện", "đki": "đăng ký",
    "th": "trường hợp", "sv": "sinh viên", "hb": "học bổng", "tn": "tốt nghiệp", "đt": "đối tượng", "dt": "đối tượng",
    "hphi": "học phí", "drl": "điểm rèn luyện", "đrl": "điểm rèn luyện",
    "ctdt": "chương trình đào tạo", "ctđt": "chương trình đào tạo",
    "cbht": "cảnh báo học tập", "tbtl": "trung bình tích lũy", "tbhk": "trung bình học kỳ",
    "cdr": "chuẩn đầu ra", "cđr": "chuẩn đầu ra",
    "kkht": "khuyến khích học tập", "tkb": "thời khóa biểu", "rl": "rèn luyện",
    "hki": "học kỳ một", "hkii": "học kỳ hai",
}
PHRASES = (
    ("hoc bong", "học bổng"), ("tot nghiep", "tốt nghiệp"), ("tin chi", "tín chỉ"),
    ("ren luyen", "rèn luyện"), ("hoc phi", "học phí"), ("tien hoc", "học phí"), ("hoc ky", "học kỳ"),
    ("ky truoc", "kỳ trước"), ("ky nay", "kỳ này"), ("dang ky", "đăng ký"),
    ("cai thien", "cải thiện"), ("on thi", "ôn thi"), ("gpa", "GPA"),
)
PRONOUN = re.compile(
    r"(?<!\w)(?:của|cua|cho|nếu|neu)\s+t\b|^t(?=\s+\w)|(?<=\s)t(?=\s+(?:học|hoc|có|co|đạt|dat|nên|nen|còn|con|nợ|no)\b)",
    re.I,
)


def rewrite(text: str) -> str:
    text = unicodedata.normalize("NFC", " ".join(text.split()))
    text = re.sub(r"\b(?:dk|đk)\s+(?=(?:hoc phan|học phần|mon|môn|tin chi|tín chỉ)\b)", "đăng ký ", text, flags=re.I)
    text = re.sub(r"\b[\w]+\b", lambda m: ALIASES.get(m[0].casefold(), m[0]), text)
    text = PRONOUN.sub(lambda m: re.sub(r"\bt\b", "tôi", m[0], flags=re.I), text)
    words = list(re.finditer(r"\b\w+\b", text))
    rewrites = []
    phrase_map = dict(PHRASES)
    for index, word in enumerate(words):
        end = words[index + 1].end() if index + 1 < len(words) else word.end()
        phrase = fold(text[word.start():end])
        if phrase == "tien hoc" and (word[0].casefold() == "tiên" or (index and fold(words[index - 1][0]) == "uu")):
            continue
        if phrase in phrase_map:
            rewrites.append((word.start(), end, phrase_map[phrase]))
        elif fold(word[0]) in phrase_map:
            rewrites.append((word.start(), word.end(), phrase_map[fold(word[0])]))
    for start, end, replacement in reversed(rewrites):
        text = text[:start] + replacement + text[end:]
    return text


# A positive vocabulary limits egress to public academic language. Unknown words,
# free-form names, identifiers and raw history stay local.
PUBLIC_WORDS = frozenset("""
ai bao bang bat bay ben bi bo bon buoc ca cach cac can cap canh cao cau chi chu
cho chinh chua co cong cua cuoi cu dan dau day de den dieu diem doi du dung biet
duoc duoi giam gi gia giai gio gioi gpa hai hanh hang han he hien hoc hoi
hoac hoan hung hop khac khai khao khi khich kho khoa khoan khong ky ky luat
lai lam la lan lap len lich loai luc luong mot mien muc muon nam nao nang neu
nganh ngay nghe nghiep nguoi nha nhan nhap nhat nhieu nhu nhung noi nop
o phan phap phi qua quy quyen quyet ra re ren rut sao sau sach san sinh so
son sang tay tai tap the theo them thi thang thieu thoi thong thu thuc
thuoc thuat tien tiet tin toi thieu toa ton tot tra trach trang trinh truoc
truong tu tich tuong ung va vang vao van ve vien vi viec voi xac xet xep
xin xuat yeu a b c d f pdf
""".split()) - {"toi", "son", "hung", "van", "hai", "nam"}


def public_question(text: str) -> str | None:
    """Return a public query when its vocabulary and numeric references are bounded."""
    if not text or len(text) > 240 or re.search(r"[^\w\s,.?!+%–-]", text):
        return None
    normalized = fold(text)
    without_limits = fold(re.sub(r"\btối (?:đa|thiểu)\b", "", text, flags=re.I))
    if re.search(r"\b(?:toi|minh|em|cua ban|ca nhan|mssv|ma sinh vien)\b", without_limits):
        return None
    if re.search(r"\b(?:nguoi khac|sinh vien khac|tai khoan)\b|"
                 r"\bcua\b(?!\s+(?:sinh vien|hoc phan|mon hoc|truong|chuong trinh)\b)", normalized):
        return None
    stripped = re.sub(
        r"\b(?:dieu|khoan|trang|phan)\s+\d{1,2}(?:\.\d{1,2})?\b|\bthang (?:diem )?(?:4|10)\b|\b(?:50|70|100)\s*%",
        "", normalized,
    )
    stripped = re.sub(
        r"\b(?:khuyen khich hoc tap|hoc bong chinh sach|ngoai le|giai thich|khac nhau|khac biet|"
        r"buoc thoi hoc|cong nhan tot nghiep|chuan dau ra|hoc phan tien quyet|hoc phan hoc truoc|tom tat|"
        r"(?:nhan|giao|bao ve) (?:hoc phan )?do an|hai viec|may lan|trong nam|xet bo sung|"
        r"ha hang tot nghiep|(?:da )?du loai xuat sac|nguoi duoc cong nhan tin chi|"
        r"dieu kien|giong nhau|khoi luong|nguong diem|toi thieu|toi da|nhung loai hoc bong|cac loai hoc bong|"
        r"cong nhan tin chi|tin chi|trinh tu|dang ky|ket qua hoc tap|"
        r"cai thien|so sanh|quy dinh|diem chinh thuc|chuyen doi tin chi|doi tuong)\b",
        "", stripped,
    )
    if any(token not in PUBLIC_WORDS for token in re.findall(r"\w+", stripped)):
        return None
    return text
