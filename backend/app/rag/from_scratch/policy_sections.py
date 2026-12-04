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


def policy_scope(question: str) -> Scope | None:
    """Find the governing section, never supply policy facts outside the index."""
    text = question.casefold().replace("đ", "d")
    text = "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))
    if re.search(r"\bhoc phi\b", text) and re.search(r"\b(mien|giam)\b", text):
        clauses = set()
        if re.search(r"\bmien\b", text):
            clauses.add(1)
        if re.search(r"\bgiam\b", text):
            rates = {int(rate) for rate in re.findall(r"\b(50|70)\s*%", text)}
            clauses.update({50: 3, 70: 2}[rate] for rate in (rates or {50, 70}))
        return Scope("2.6", 3, frozenset(clauses))
    if "hoc bong" in text:
        return Scope("2.5", None, frozenset({2} if "chinh sach" in text and "khuyen khich" not in text else {1}))
    if re.search(r"canh bao (?:hoc|ket qua)", text):
        return Scope("2.1", 11, frozenset({1}))
    if "tot nghiep" in text and not re.search(r"bao ve|nhan do an|do an tot nghiep", text):
        if re.search(r"xep (?:loai|hang)|loai gioi|loai xuat sac", text):
            return Scope("2.1", 15, frozenset({1, 3}))
        if re.search(r"dieu kien|cong nhan|duoc tot nghiep|du tot nghiep|tot nghiep chua|ky nua", text):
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
    if scope is None:
        return None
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
