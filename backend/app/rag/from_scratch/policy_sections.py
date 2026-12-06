"""Use indexed section metadata for explicit, high-relevance policy questions."""

from dataclasses import dataclass
import re
import unicodedata


@dataclass(frozen=True)
class Scope:
    part: str
    article: int | None
    clauses: frozenset[int]

    def matches(self, chunk: dict) -> bool:
        return (
            chunk.get("part") == self.part
            and chunk.get("article") == self.article
            and bool(self.clauses.intersection(chunk.get("clauses") or ()))
        )


def _fold(question: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", question.casefold().replace("đ", "d"))
                   if not unicodedata.combining(c))


def scholarship_overview(question: str) -> bool:
    text = _fold(question)
    return bool(re.search(r"\b(?:loai hoc bong|cac hoc bong|hoc bong nao)\b", text)
                and not re.search(r"\b(?:du dieu kien|muc|tieu chuan|duoc nhan|diem|quy trinh)\b", text))


def failure_and_graduation(question: str) -> bool:
    text = _fold(question)
    return "tot nghiep" in text and bool(re.search(r"\b(?:truot|rot mon|khong dat|chua qua)\b", text))


GUIDE_HEADING = re.compile(r"(?<!\S)([IVXLCDM]{1,8})\.\s+([A-ZÀ-ỸĐ][A-ZÀ-ỸĐ ,–-]+)(?=\s|$)")


def guide_context(question: str, chunks: list[dict]) -> list[dict]:
    """Read a named guide section in index order, independent of repeated clause numbers."""
    topic = "vay von" if re.search(r"\b(?:vay von|vay tin dung)\b", _fold(question)) else None
    if not topic:
        return []
    guides = [chunk for chunk in chunks if chunk.get("part") == "3"]
    for index, chunk in enumerate(guides):
        for heading in GUIDE_HEADING.finditer(chunk["text"]):
            if topic not in _fold(heading[2]):
                continue
            sections = []
            end_page = chunk["page_end"]
            for following in guides[index:]:
                text = following["text"][heading.end():] if following is chunk else following["text"]
                next_heading = GUIDE_HEADING.search(text)
                fragment = text[:next_heading.start()].strip() if next_heading else text.strip()
                if fragment:
                    sections.append(fragment)
                    end_page = following["page_end"]
                if next_heading:
                    break
            if sections:
                text = re.sub(r"\s+(?=B\d+:)", "\n", "\n\n".join(sections))
                return [{**chunk, "text": text, "article_title": heading[0].strip(), "clauses": [],
                         "page_end": end_page, "_guide": topic}]
    return []


def guide_answer(context: list[dict]) -> dict | None:
    chunk = next((item for item in context if item.get("_guide") == "vay von"), None)
    if not chunk:
        return None
    text = chunk["text"]
    source = {key: chunk.get(key) for key in ("part", "part_title", "article_title", "page_start", "page_end", "clauses")}
    source["evidence"] = [text]
    return {
        "answer": ("**Điều kiện** · Mục này của sổ tay hướng dẫn sinh viên thuộc đối tượng được vay vốn xin giấy xác nhận. "
                   "Mục này chưa liệt kê các nhóm đủ điều kiện vay.\n\n"
                   "**Xin giấy xác nhận và nộp hồ sơ vay**\n\n" + text),
        "sources": [source], "processing": {"generation_mode": "local"},
    }


def policy_scope(question: str) -> Scope | None:
    """Find the governing section, never supply policy facts outside the index."""
    text = _fold(question)
    if re.search(r"\bhoc phi\b", text) and re.search(r"\b(mien|giam)\b", text):
        clauses = set()
        if re.search(r"\bmien\b", text):
            clauses.add(1)
        if re.search(r"\bgiam\b", text):
            rates = {int(rate) for rate in re.findall(r"\b(50|70)\s*%", text)}
            clauses.update({50: 3, 70: 2}[rate] for rate in (rates or {50, 70}))
        return Scope("2.6", 3, frozenset(clauses))
    if "hoc bong" in text:
        if scholarship_overview(question):
            return Scope("2.5", None, frozenset({1, 2}))
        return Scope("2.5", None, frozenset({2} if "chinh sach" in text and "khuyen khich" not in text else {1}))
    if re.search(r"\bcanh bao (?:hoc|ket qua|la sao|la gi)\b", text):
        return Scope("2.1", 11, frozenset({1}))
    if re.search(r"\bma (?:mon|hoc phan) tien quyet\b", text):
        return Scope("2.1", 7, frozenset({6}))
    if re.search(r"\brut bot\b", text) and re.search(r"\b(?:lop|hoc phan|dang ky)\b", text):
        return Scope("2.1", 7, frozenset({7}))
    if re.search(r"\b(?:khoi luong|dang ky).*(?:ky chinh|tin chi)|ky chinh.*(?:toi thieu|toi da)\b", text) and (
        "ky chinh" in text and re.search(r"\b(?:khoi luong|toi thieu|toi da|ngoai le|dang ky)\b", text)
    ):
        return Scope("2.1", 7, frozenset({5}))
    if "xet" in text and "tot nghiep" in text and re.search(r"\b(?:may lan|bao nhieu lan|xet bo sung|dot xet)\b", text):
        return Scope("2.1", 15, frozenset({4}))
    if re.search(r"\b(?:ha|giam|tut) (?:xep )?(?:loai|hang) tot nghiep\b", text):
        return Scope("2.1", 15, frozenset({3}))
    if re.search(r"\b(?:nhan|giao|bao ve) (?:hoc phan )?do an\b", text):
        clause = 2 if "bao ve" in text else 1
        return Scope("2.1", 13, frozenset({clause}))
    if "tot nghiep" in text and not re.search(r"bao ve|nhan do an|do an tot nghiep", text):
        if re.search(r"xep (?:loai|hang)|loai gioi|loai xuat sac", text):
            return Scope("2.1", 15, frozenset({1, 3}))
        if failure_and_graduation(question) or re.search(r"dieu kien|yeu cau|cong nhan|duoc tot nghiep|du tot nghiep|tot nghiep chua|ky nua", text):
            return Scope("2.1", 15, frozenset({1}))
    if "xep loai hoc luc" in text:
        return Scope("2.1", 10, frozenset({4}))
    if re.search(r"\bhoc lai\b|\bcai thien diem\b|hoc cai thien|\bcai thien\b.{0,30}\bmon\b", text):
        return Scope("2.1", 9, frozenset({5}))
    return None


def scope_excerpt(chunk: dict, scope: Scope) -> str:
    """Keep requested clauses in an indexed chunk that may span several clauses."""
    text = chunk["text"]
    known = set(chunk.get("clauses") or ())
    if known <= scope.clauses:
        return text
    markers = [match for match in re.finditer(r"(?<!\S)(\d{1,2})\.\s+(?=[A-ZÀ-ỸĐ])", text)
               if int(match[1]) in known]
    if set(int(mark[1]) for mark in markers) != known:
        return ""
    return "\n\n".join(
        text[mark.start():markers[i + 1].start() if i + 1 < len(markers) else len(text)].strip()
        for i, mark in enumerate(markers) if int(mark[1]) in scope.clauses
    )


def policy_answer(question: str, prepared: list[dict]) -> dict | None:
    scope = policy_scope(question)
    return answer_policy_scope(scope, prepared) if scope else None


def answer_policy_scope(scope: Scope, prepared: list[dict]) -> dict | None:
    passages = []
    sources = []
    covered = set()
    for chunk in prepared:
        if not scope.matches(chunk) or not (excerpt := scope_excerpt(chunk, scope)):
            continue
        clauses = sorted(scope.clauses.intersection(chunk["clauses"]))
        covered.update(clauses)
        start, end = chunk.get("page_start"), chunk.get("page_end")
        article = f", Điều {scope.article}" if scope.article is not None else ""
        pages = f"{start}–{end}" if end and end != start else str(start)
        excerpt = re.sub(r"\s+(?=[a-zđ][.)]\s+[A-ZÀ-ỸĐ])", "\n\n", excerpt)
        passages.append(f"{excerpt}\n\n*(Phần {scope.part}{article}, khoản {', '.join(map(str, clauses))}, trang {pages})*")
        source = {key: chunk.get(key) for key in ("part", "chapter", "article", "part_title", "chapter_title",
                                                 "article_title", "page_start", "page_end")}
        source.update(clauses=clauses, evidence=[scope_excerpt(chunk, scope)])
        sources.append(source)
    if not scope.clauses.issubset(covered):
        return None
    return {"answer": "**Căn cứ sổ tay sinh viên**\n\n" + "\n\n".join(passages), "sources": sources}


def complementary_scopes(question: str) -> tuple[Scope, ...]:
    """Include separately named rules in public comparisons using the existing index."""
    text = _fold(question)
    scopes = []
    if "buoc thoi hoc" in text:
        scopes.append(Scope("2.1", 11, frozenset({2})))
    if all(phrase in text for phrase in ("hoc bong", "chinh sach", "khuyen khich")):
        scopes.append(Scope("2.5", None, frozenset({2})))
    if "hoc bong" in text and "hoc phi" in text and re.search(r"\b(mien|giam)\b", text):
        scopes.append(Scope("2.5", None, frozenset({2 if "chinh sach" in text else 1})))
    if "quy doi" in text and ("diem chu" in text or re.search(r"(?<![\w+])(?:[abcdf]\+|[abcdf](?=\s|[?.!,]|$))", text)):
        scopes.append(Scope("2.1", 10, frozenset({2})))
    if "hoc phan" in text and ("tien quyet" in text or ("hoc truoc" in text and "dang ky" in text)):
        scopes.append(Scope("2.1", 7, frozenset({6})))
    if re.search(r"\b(?:nhan|giao|bao ve) (?:hoc phan )?do an\b", text) and "cong nhan tot nghiep" in text:
        scopes.append(Scope("2.1", 15, frozenset({1})))
    if failure_and_graduation(question):
        scopes.append(Scope("2.1", 9, frozenset({5})))
    return tuple(dict.fromkeys(scopes))
