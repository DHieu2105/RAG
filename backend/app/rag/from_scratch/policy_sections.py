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
    return next(iter(policy_scopes(question)), None)


def policy_scopes(question: str) -> tuple[Scope, ...]:
    """Find the governing section, never supply policy facts outside the index."""
    text = question.casefold().replace("đ", "d")
    text = "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))
    text = re.sub(r"duoi hoc|duoi khoi truong", "buoc thoi hoc", text)
    text = re.sub(r"ra truong", "tot nghiep", text)
    scopes = []
    if re.search(r"\bhoc phi\b", text) and re.search(r"\b(mien|giam)\b", text):
        clauses = set()
        if re.search(r"\bmien\b", text):
            clauses.add(1)
        if re.search(r"\bgiam\b", text):
            rates = {int(rate) for rate in re.findall(r"\b(50|70)\s*%", text)}
            clauses.update({50: 3, 70: 2}[rate] for rate in (rates or {50, 70}))
        scopes.append(Scope("2.6", 3, frozenset(clauses)))
    if "hoc bong" in text:
        scopes.append(Scope("2.5", None, frozenset({2} if "chinh sach" in text and "khuyen khich" not in text else {1})))
    if re.search(r"canh bao (?:hoc|ket qua)", text):
        scopes.append(Scope("2.1", 11, frozenset({1})))
    if "buoc thoi hoc" in text:
        scopes.append(Scope("2.1", 11, frozenset({2, 3})))
    if "tot nghiep" in text and not re.search(r"bao ve|nhan do an|do an tot nghiep", text):
        if re.search(r"xep (?:loai|hang)|loai gioi|loai xuat sac", text):
            scopes.append(Scope("2.1", 15, frozenset({1, 3})))
        else:
            scopes.append(Scope("2.1", 15, frozenset({1})))
    if "xep loai hoc luc" in text:
        scopes.append(Scope("2.1", 10, frozenset({4})))
    if re.search(r"\bhoc lai\b|\bcai thien diem\b|hoc cai thien|\bcai thien\b.{0,30}\bmon\b", text):
        scopes.append(Scope("2.1", 9, frozenset({5})))
    if re.search(r"(?:bang |cach )?quy doi.*thang diem|thang diem.*quy doi", text):
        scopes.append(Scope("2.1", 9, frozenset({4})))
    if re.search(r"cach tinh.*diem trung binh|cong thuc.*gpa", text):
        scopes.append(Scope("2.1", 10, frozenset({1})))
    merged = {}
    for scope in scopes:
        key = (scope.part, scope.article)
        merged[key] = merged.get(key, frozenset()) | scope.clauses
    return tuple(Scope(part, article, clauses) for (part, article), clauses in merged.items())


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
    scopes = policy_scopes(question)
    if not scopes:
        return None
    passages = []
    sources = []
    covered = {scope: set() for scope in scopes}
    for chunk in prepared:
        scope = next((scope for scope in scopes if scope.matches(chunk)), None)
        if scope is None:
            continue
        if not scope.matches(chunk) or not (excerpt := scope_excerpt(chunk, scope)):
            continue
        clauses = sorted(scope.clauses.intersection(chunk["clauses"]))
        covered[scope].update(clauses)
        start, end = chunk.get("page_start"), chunk.get("page_end")
        article = f", Điều {scope.article}" if scope.article is not None else ""
        pages = f"{start}–{end}" if end and end != start else str(start)
        excerpt = re.sub(r"\s+(?=[a-zđ][.)]\s+[A-ZÀ-ỸĐ])", "\n\n", excerpt)
        passages.append(f"{excerpt}\n\n*(Phần {scope.part}{article}, khoản {', '.join(map(str, clauses))}, trang {pages})*")
        source = {key: chunk.get(key) for key in ("part", "chapter", "article", "part_title", "chapter_title",
                                                 "article_title", "page_start", "page_end")}
        source.update(clauses=clauses, evidence=[scope_excerpt(chunk, scope)])
        sources.append(source)
    if any(not scope.clauses.issubset(covered[scope]) for scope in scopes):
        return None
    comparison = scholarship_comparison(question, sources)
    return {"answer": comparison or "**Căn cứ sổ tay sinh viên**\n\n" + "\n\n".join(passages), "sources": sources}


def scholarship_comparison(question: str, sources: list[dict]) -> str | None:
    """Reshape complete handbook paragraphs into criteria without inventing cutoffs."""
    if any(s['part'] != '2.5' or s['clauses'] != [1] for s in sources):
        return None  # A multi-policy request must retain its other governing clauses.
    text = unicodedata.normalize("NFD", question.casefold().replace("đ", "d"))
    text = "".join(c for c in text if not unicodedata.combining(c))
    if not re.search(r"so sanh|doi chieu|khac nhau|khac biet|so voi", text) or "hoc bong" not in text or "chinh sach" in text:
        return None
    ranks = [rank for key, rank in (("kha", "Khá"), ("gioi", "Giỏi"), ("xuat sac", "Xuất sắc"))
             if re.search(rf"\b{key}\b", text)]
    if len(ranks) < 2:
        return None
    evidence = " ".join(e for source in sources if source["part"] == "2.5" and source["clauses"] == [1]
                        for e in source["evidence"])
    rows = []
    for rank in ranks:
        match = re.search(rf"Mức học bổng loại {rank}:\s*(.+?)(?=\s*\+\s*Mức học bổng|\s*-\s*Điều kiện|$)", evidence)
        if not match or not match[1].rstrip().endswith('.'):
            return None
        conditions = re.fullmatch(r"(.+?)\s+và điểm rèn luyện\s+(.+?)\.\s*(Mức học bổng.+\.)", match[1].strip())
        if not conditions:
            return None
        def cell(value):
            return value.replace('|', '\\|').replace('\n', ' ')
        rows.append(f"| {rank} | {cell(conditions[1])} | {cell(conditions[2])} | {cell(conditions[3])} |")
    common = re.search(r"-\s*Điều kiện để sinh viên được xét cấp học bổng:\s*(.+?)(?=\s*-\s*Điểm Trung bình|$)", evidence)
    if not common or not common[1].strip().endswith('.') or "trong phạm vi quỹ học bổng" not in evidence:
        return None
    pages = sorted({p for source in sources if source['part'] == '2.5' for p in (source.get('page_start'), source.get('page_end')) if p is not None})
    citation = f"Phần 2.5, mục 1" + (f", trang {pages[0]}–{pages[-1]}" if pages else "")
    conditions = re.sub(r"\s*\+\s*", "\n- ", common[1]).strip()
    return ("**So sánh học bổng khuyến khích học tập**\n\n"
            "| Mức | Điều kiện học tập | Điều kiện rèn luyện | Mức học bổng |\n"
            "| --- | --- | --- | --- |\n" + "\n".join(rows)
            + "\n\n**Điều kiện xét chung (nguyên văn sổ tay):**\n\n" + conditions
            + f"\n\nCăn cứ: {citation}. Thuộc diện xét chưa đồng nghĩa chắc chắn được cấp; sổ tay còn nêu phạm vi quỹ học bổng của trường.")
