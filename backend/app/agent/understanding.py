"""Vietnamese lexical normalization and public-egress safety checks."""

from dataclasses import dataclass
import re
import unicodedata


from app.schemas.agent import AnalysisRequest, ConversationContext, ConversationIntent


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


TERM = re.compile(r"\b(?:hoc )?ky\s*(?:so\s*)?([1-9]\d?)\b")
COURSE = re.compile(r"\b[A-Z]{2,8}[- ]?\d{2,6}[A-Z]?\b")


def rewrite(text: str) -> str:
    text = unicodedata.normalize("NFC", " ".join(text.split()))
    text = re.sub(r"\b(?:dk|đk)\s+(?=(?:hoc phan|học phần|mon|môn|tin chi|tín chỉ)\b)", "đăng ký ", text, flags=re.I)
    text = re.sub(r"(?<![\w/-])\w+(?![\w/-])", lambda m: ALIASES.get(m[0].casefold(), m[0]), text)
    text = PRONOUN.sub(lambda m: re.sub(r"\bt\b", "tôi", m[0], flags=re.I), text)
    words = list(re.finditer(r"\b\w+\b", text))
    rewrites = []
    phrase_map = dict(PHRASES)
    for index, word in enumerate(words):
        end = words[index + 1].end() if index + 1 < len(words) else word.end()
        phrase = fold(text[word.start():end])
        if phrase == "tien hoc" and (
            word[0].casefold() == "tiên"
            or (index and fold(words[index - 1][0]) == "uu")
            or (index + 2 < len(words) and fold(words[index + 2][0]) == "bong")
        ):
            continue
        if phrase in phrase_map:
            rewrites.append((word.start(), end, phrase_map[phrase]))
        elif fold(word[0]) in phrase_map:
            rewrites.append((word.start(), word.end(), phrase_map[fold(word[0])]))
    for start, end, replacement in reversed(rewrites):
        text = text[:start] + replacement + text[end:]
    return text


@dataclass(frozen=True)
class Question:
    text: str
    intent: ConversationIntent | None
    personal: bool
    policy: bool
    follow_up: bool
    term: int | None
    term_reference: str | None
    course_code: str | None
    clarification: str = ""


def interpret(text: str, previous: ConversationContext | None = None) -> Question:
    rewritten = rewrite(text)
    normalized = fold(rewritten)
    words = set(re.findall(r"\w+", normalized))
    phrase_text = f" {re.sub(r'[^a-z0-9]+', ' ', normalized).strip()} "

    def has(*phrases: str) -> bool:
        return any(f" {p} " in phrase_text for p in phrases)

    personal = (
        bool(re.search(r"\b(?:tôi|mình|em)\b", rewritten, re.I))
        or bool(re.search(r"\b(?:toi(?!\s+(?:da|thieu)\b)|minh|em)\b|\btoi da (?:hoc|dang ky|co)\b", normalized))
        or has("ca nhan", "ban than")
    )
    guidance = has("nen", "uu tien", "goi y", "tu van", "can lam gi")
    assess = has("du dieu kien", "thuoc doi tuong", "duoc nhan", "chac chan", "co chac", "co the", "dat duoc", "chua", "du tot nghiep")
    max_limit = has("toi da") and (not personal or bool(re.search(r"\btối đa\b", rewritten, re.I)))
    policy = max_limit or has("quy dinh", "quy che", "thang diem", "cach tinh", "toi thieu", "theo dieu") or (
        not personal and has("dang ky") and has("tin chi", "hoc phan") and has("bao nhieu", "moi ky", "trong ky")
    )
    follow_up = normalized.startswith(("the ", "vay ", "con ", "neu vay")) or has(
        "trong so do", "mon day", "mon do", "ky do", "ky ay", "thi sao")
    if not personal and has("dieu kien") and not assess:
        policy = True
    relative = next((label for label, phrases in (
        ("current", ("ky nay", "ky hien tai", "ky dang hoc")),
        ("previous", ("ky truoc", "ky vua roi", "ky gan nhat da xong")),
        ("next", ("ky sau", "ky toi")),
        ("page", ("ky dang xem", "bang diem dang xem")),
        ("previous_reference", ("ky do", "ky ay")),
    ) if has(*phrases)), None)
    match = TERM.search(normalized)
    explicit_term = int(match[1]) if match and int(match[1]) <= 40 else None
    code = COURSE.search(rewritten)
    course_code = code[0].replace(" ", "").upper() if code else None
    trajectory = has("qua trinh hoc tap", "hanh trinh hoc tap", "qua cac ky", "cac ky da hoc")
    grade = trajectory or has("diem", "gpa", "bang diem", "ket qua hoc tap", "tinh hinh hoc tap")
    course = has("hoc mon", "hoc phan", "mon gi", "nhung mon", "mon nao", "mon do", "mon day", "dang hoc gi", "dang hoc nhung gi")
    academic_year = has("nam nhat", "nam hai", "nam ba", "nam tu", "nam bon", "nam nam",
                        "nam 1", "nam 2", "nam 3", "nam 4", "nam 5", "nam nay", "nam truoc", "nam sau")
    intent = None
    clarification = ""
    hypothetical_failure = has("neu", "gia su") and has("truot", "rot mon", "khong dat", "chua qua")
    failed_history = has("tung truot", "tung rot", "da truot", "da rot", "tra no", "hoc lai thanh cong")
    planning = has("ke hoach hoc tap", "lap ke hoach hoc", "ke hoach hoc ky", "sap xep viec hoc", "uu tien dang ky")
    weakness_followup = follow_up and previous and previous.intent in {"grade_analysis", "grade_weakness", "course_history"}
    if hypothetical_failure and personal and (relative == "current" or has("them", "ky", "gpa")):
        intent = "failure_scenario"
    elif hypothetical_failure and has("tot nghiep") and not has("bang diem", "ho so", "da truot", "da rot"):
        intent, policy = "policy", True
    elif failed_history and (personal or course or has("chua")):
        intent = "course_history"
    elif has("hoc bong") and (personal or assess or relative) and (assess or guidance or has("gpa", "diem", "ky nay", "danh gia")):
        intent = "scholarship"
    elif (has("tot nghiep") or (has("ra truong") and has("dung han", "muc tieu"))) and (
        (personal and has("con bao nhieu tin chi", "yeu cau gi"))
        or ((personal or guidance or (assess and not has("neu", "gia su"))) and (not policy or assess or guidance))
        or (follow_up and previous and previous.intent in {"graduation", "study_plan"} and has("dung han"))
    ):
        intent = "diploma" if has("khi nao", "ngay nao", "co bang", "nhan bang") else "graduation"
    elif (has("on thi", "on tap", "tap trung on") or (has("lich thi") and has("on"))) and (guidance or not policy):
        intent = "exam_advice"
    elif planning and (guidance or personal or has("lap", "goi y")) or (
        relative in {"next", "current"} and guidance and (course or has("tap trung", "hoc gi"))
    ):
        intent = "study_plan"
    elif has("cai thien") and course and (personal or follow_up) and has("du dieu kien", "liet ke", "danh sach", "tat ca"):
        intent = "improvement_options"
    elif has("cai thien", "hoc lai") and (guidance or personal or course_code or has("mon nay", "mon do", "mon day")
                                            or (follow_up and course)):
        intent = "improvement"
        if has("mon nay", "mon do", "mon day") and not course_code and not (previous and previous.course_code):
            clarification = "Bạn đang hỏi học phần nào? Cho mình tên hoặc mã môn để kiểm tra điểm chính thức và xem bạn cần học lại hay có thể cải thiện."
    elif weakness_followup and has("diem yeu", "diem manh", "yeu nhat", "han che lon nhat"):
        intent = "grade_weakness"
    elif grade and (has("neu", "du bao", "gia su", "uoc tinh", "len may", "thay doi") or (has("ky sau") and has("dat"))):
        intent = "gpa_projection"
    elif grade and has("keo", "anh huong", "lam giam", "lam tut", "tac dong"):
        intent = "gpa_impact"
    elif grade and not has("ren luyen") and (personal or has("so sanh", "xu huong")) and has(
        "on", "nhan xet", "danh gia", "so sanh", "xu huong", "tinh hinh hoc tap"
    ) and not has("dang xem", "hien thi", "bang nay"):
        if not (academic_year or (relative and not has("qua cac ky", "theo cac ky"))):
            intent = "grade_analysis"
    elif not policy and (
        ((course or has("mon")) and has("diem thap nhat", "diem kem nhat"))
        or (course_code and has("qua khong", "dat khong", "da qua", "da dat", "qua chua", "dat chua"))
    ):
        intent = "course_review"
    elif course and (relative or explicit_term) and not (
        policy or has("lich", "ngay", "tiet", "buoi", "lich thi", "thi mon", "sap thi", "di thi")
    ):
        intent = "term_courses"
    elif course and follow_up and has("kho nhat", "yeu nhat", "thap nhat", "can chu y"):
        intent = "course_review"
    elif has("ren luyen") and not policy and (personal or relative or explicit_term):
        intent = "training"
    elif grade and (explicit_term or relative == "page") and not policy:
        intent = "term_grades"
    elif (not policy and personal and grade and not academic_year and not relative
          and not has("bang diem", "hien thi") and has("gpa", "diem trung binh")):
        intent = "grade_summary"
    elif not policy and (has("lich thi", "phong thi", "ngay thi") or (
        has("thi") and has("hom nay", "ngay mai", "mai", "tuan nay", "tuan sau") and has("co thi", "thi gi", "thi mon")
    )):
        intent = "exams"
    elif has("lich hoc", "thoi khoa bieu", "co lop", "co lich", "co tiet") or (
        has("hom nay", "ngay mai", "mai", "tuan nay", "tuan sau") and has("hoc gi", "hoc mon gi", "hoc phong nao", "o phong nao")
    ):
        intent = "schedule"
    elif not policy and not grade and not course and has("cai nay", "cai do", "qua khong") and not (previous and follow_up):
        clarification = "Bạn đang hỏi về môn học hay kết quả của học kỳ nào? Cho mình tên môn, kỳ học hoặc tiêu chí bạn muốn kiểm tra."
    elif not personal and grade and not policy and not (relative or explicit_term) and len(words) <= 4 and has("sao roi", "the nao"):
        clarification = "Bạn muốn xem GPA tích lũy, kết quả của một học kỳ hay điểm của môn nào?"

    if follow_up and not intent and previous and not policy and not has("giam", "mien", "hoc bong", "tot nghiep"):
        if relative or explicit_term or has("buoi sang", "buoi chieu", "buoi toi") or (
            previous.intent in {"gpa_projection", "improvement"} and has("tin chi", "diem", "dat")
        ):
            intent = previous.intent
    if not course_code and follow_up and has("mon do", "mon day") and previous:
        course_code = previous.course_code
    return Question(rewritten, intent, personal, policy, follow_up, explicit_term, relative, course_code, clarification)


YEAR_ORDINALS = {"nhat": 1, "hai": 2, "ba": 3, "tu": 4, "bon": 4, "nam": 5}


def training_years(text: str) -> tuple[int, ...]:
    return tuple(dict.fromkeys(YEAR_ORDINALS.get(word, int(word) if word.isdigit() else 0)
                               for word in re.findall(r"\bnam (nhat|hai|ba|tu|bon|nam|[1-9]|1\d|20)\b", text)))


def analysis_request(question: Question, previous: ConversationContext) -> AnalysisRequest | None:
    text = fold(question.text)

    def has(pattern: str) -> bool:
        return re.search(rf"\b(?:{pattern})\b", text) is not None

    prior = previous.analysis
    grade = has("gpa|diem (?:trung binh|tich luy)|ket qua hoc tap")
    compare = has("so sanh|so voi|hon|chenh lech|tien bo")
    if compare and has("chuyen nganh|dai cuong|nhom (?:hoc phan|mon hoc)|hoc phan bat buoc|mon tu chon"):
        return AnalysisRequest(subject="course_groups", operation="compare",
                               measure="area" if has("chuyen nganh|dai cuong") else "curriculum_kind")
    if grade and len(training_years(text)) >= 2 and compare:
        return AnalysisRequest(subject="gpa", operation="compare", measure="year")

    repeats = has("tung truot|tung rot|hoc lai|cac lan hoc|tra no")
    change = has("tang (?:duoc )?(?:bao nhieu |nhieu )?diem|muc cai thien|muc tang|cai thien(?: duoc)? (?:nhieu|it|cao|thap)(?: diem)?")
    order = "lowest" if has("it nhat|thap nhat|nho nhat") else "highest"
    if change and (repeats or (prior and prior.subject == "score_change") or
                   (has("mon|hoc phan") and has("it nhat|nhieu nhat|thap nhat|cao nhat"))):
        attempt_filter = "prior_failure" if has("tung truot|tung rot|hoc lai|tra no") else (
            prior.attempt_filter if prior and prior.subject == "score_change" else "any_repeat")
        return AnalysisRequest(subject="score_change", operation="rank", measure="score_gain",
                               attempt_filter=attempt_filter, order=order)

    limit = re.search(r"\b(?:chi|toi da|khong qua)\b[^.!?]{0,32}?\b(mot|hai|ba|[0-9])\s+(?:mon|hoc phan)\b", text)
    restrict = has("khong muon[^.!?]{0,40}(?:qua nhieu|nhieu mon)|han che(?: so mon)?|it mon|khong (?:hoc |dang ky )?cai thien")
    improvement = has("cai thien|hoc lai")
    gpa_goal = has("nang gpa|tang gpa|keo gpa|nang diem tich luy|tang diem tich luy")
    if grade and has("tot nghiep|ra truong") and has("dung han") and has("muc tieu|uu tien|dat"):
        return AnalysisRequest(subject="gpa", operation="plan", priority="graduation_progress",
                               improvement_limit=0 if restrict and has("khong (?:hoc |dang ky )?cai thien") else None)
    if improvement and (limit or restrict) and (gpa_goal or has("nen|chon|cach nao") or prior and prior.operation == "plan"):
        count = None
        if has("khong (?:hoc |dang ky )?cai thien"):
            count = 0
        elif limit:
            count = {"mot": 1, "hai": 2, "ba": 3}.get(limit[1], int(limit[1]) if limit[1].isdigit() else None)
        return AnalysisRequest(subject="gpa", operation="plan", improvement_limit=count, limit_requested=True)

    if question.policy or has("tot nghiep|hoc bong|bao cao|bang diem|mon|hoc phan|du bao|uoc tinh|neu|gia su"):
        return None
    if grade and (has("bao nhieu|la may|hien la|sau ky|het nam|ket thuc|tinh den") or question.follow_up
                  or has("diem tich luy tong") or (has("gpa|diem tich luy") and (question.term or question.term_reference))):
        cumulative = has("tich luy|gpa tong|gpa toan khoa")
        annual = bool(training_years(text)) or has("nam hoc|nam (?:nay|truoc)") or bool(re.search(r"20\d{2}\s*[-–/]\s*20\d{2}", text))
        measure = "cumulative" if cumulative else "year" if annual else "semester" if question.term_reference or question.term else "cumulative"
        return AnalysisRequest(subject="gpa", operation="lookup", measure=measure)
    if (prior and prior.operation == "lookup" and question.follow_up
            and (question.term_reference or question.term or has("hien tai|tong"))):
        return prior
    return None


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
