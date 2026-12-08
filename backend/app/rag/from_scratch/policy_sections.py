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
    claims = [line.strip() for line in text.splitlines() if line.strip()]
    source.update(claims=claims or [text], evidence=[text])
    return {
        "answer": ("**Điều kiện** · Mục này của sổ tay hướng dẫn sinh viên thuộc đối tượng được vay vốn xin giấy xác nhận. "
                   "Mục này chưa liệt kê các nhóm đủ điều kiện vay.\n\n"
                   "**Xin giấy xác nhận và nộp hồ sơ vay**\n\n" + text),
        "sources": [source], "processing": {"generation_mode": "local"},
    }


def policy_scope(question: str) -> Scope | None:
    return next(iter(policy_scopes(question)), None)


def policy_scopes(question: str) -> tuple[Scope, ...]:
    """Find the governing sections, never supply policy facts outside the index."""
    text = _fold(question)
    text = re.sub(r"duoi hoc|duoi khoi truong", "buoc thoi hoc", text)
    text = re.sub(r"ra truong", "tot nghiep", text)
    scopes = []
    if re.search(r"\bhoc phi\b", text) and re.search(r"\b(mien|giam)\b", text):
        clauses = set()
        if re.search(r"\bmien\b|\b100\s*%", text):
            clauses.add(1)
        if re.search(r"\bgiam\b", text):
            rates = {int(rate) for rate in re.findall(r"\b(50|70|100)\s*%", text)}
            if 100 in rates:
                clauses.add(1)
                rates.discard(100)
            if rates:
                clauses.update({50: 3, 70: 2}[rate] for rate in rates)
            elif not re.search(r"\b100\s*%", text):
                clauses.update({2, 3})
        scopes.append(Scope("2.6", 3, frozenset(clauses)))
    if "hoc bong" in text:
        if scholarship_overview(question):
            scopes.append(Scope("2.5", None, frozenset({1, 2})))
        else:
            scopes.append(Scope("2.5", None, frozenset({2} if "chinh sach" in text and "khuyen khich" not in text else {1})))
    if re.search(r"\bcanh bao (?:hoc|ket qua|la sao|la gi)\b", text):
        scopes.append(Scope("2.1", 11, frozenset({1})))
    if "buoc thoi hoc" in text:
        scopes.append(Scope("2.1", 11, frozenset({2, 3})))
    if re.search(r"\bma (?:mon|hoc phan) tien quyet\b", text):
        scopes.append(Scope("2.1", 7, frozenset({6})))
    if re.search(r"\brut bot\b", text) and re.search(r"\b(?:lop|hoc phan|dang ky)\b", text):
        scopes.append(Scope("2.1", 7, frozenset({7})))
    if re.search(r"\b(?:khoi luong|dang ky).*(?:ky chinh|tin chi)|ky chinh.*(?:toi thieu|toi da)\b", text) and (
        "ky chinh" in text and re.search(r"\b(?:khoi luong|toi thieu|toi da|ngoai le|dang ky)\b", text)
    ):
        scopes.append(Scope("2.1", 7, frozenset({5})))
    if "xet" in text and "tot nghiep" in text and re.search(r"\b(?:may lan|bao nhieu lan|xet bo sung|dot xet)\b", text):
        scopes.append(Scope("2.1", 15, frozenset({4})))
    if re.search(r"\b(?:ha|giam|tut) (?:xep )?(?:loai|hang|bac|bang) tot nghiep\b", text):
        scopes.append(Scope("2.1", 15, frozenset({3})))
    if re.search(r"\b(?:nhan|giao|bao ve) (?:hoc phan )?do an\b", text):
        clause = 2 if "bao ve" in text else 1
        scopes.append(Scope("2.1", 13, frozenset({clause})))
    if re.search(r"\b(?:gpa|xep loai)\b", text) and re.search(r"\bloai\s+(?:xuat sac|gioi|kha|trung binh|yeu|kem)\b", text) and "hoc bong" not in text and "ren luyen" not in text:
        scopes.append(Scope("2.1", 10, frozenset({4})))
    if "tot nghiep" in text and not re.search(r"bao ve|nhan do an|do an tot nghiep", text):
        if re.search(r"xep (?:loai|hang)|loai gioi|loai xuat sac", text):
            scopes.append(Scope("2.1", 15, frozenset({1, 3})))
        elif failure_and_graduation(question) or re.search(
            r"dieu kien|yeu cau|cong nhan|duoc tot nghiep|du tot nghiep|tot nghiep chua|ky nua", text,
        ) or not scopes:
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


def answer_policy_scope(scope: Scope, prepared: list[dict], question: str = "") -> dict | None:
    return _answer_scopes((scope,), prepared, question)


def _focus_excerpt_for_question(question: str, raw_excerpt: str) -> str:
    """Trim multi-tier or multi-clause policy dumps down to what the question actually asked."""
    folded_q = _fold(question)
    # 1. Focused single-tier scholarship query (when not comparing multiple tiers)
    tiers = [("xuat sac", "Xuất sắc"), ("gioi", "Giỏi"), ("kha", "Khá")]
    asked_tiers = [label for key, label in tiers if re.search(rf"\b{key}\b", folded_q)]
    if "hoc bong" in folded_q and len(asked_tiers) == 1 and "so sanh" not in folded_q:
        target = asked_tiers[0]
        lines: list[str] = []
        tier_match = re.search(
            rf"\+\s*Mức học bổng loại\s+{re.escape(target)}\s*:[^+–-]+?(?=\s*(?:\+|-\s*Điều kiện|$))",
            raw_excerpt,
            re.IGNORECASE,
        )
        if tier_match:
            lines.append(f"- {tier_match.group(0).lstrip('+ ').strip()}")
        cond_match = re.search(
            r"-\s*Điều kiện để sinh viên được xét cấp học bổng\s*:\s*(.+?)(?=\s*-\s*Điểm [Tt]rung bình chung|$)",
            raw_excerpt,
        )
        if cond_match:
            cond_parts = [p.strip(" +.") for p in re.split(r"\s*\+\s*", cond_match.group(1)) if p.strip()]
            if cond_parts:
                lines.append("- **Điều kiện chung xét cấp học bổng:**")
                lines.extend(f"  - {part}" for part in cond_parts)
        if lines:
            return "\n".join(lines)

    # 2. General clean formatting: split inline a., b., +, - markers onto readable lines
    text = re.sub(r"\s+(?=[a-zđ][.)]\s+[A-ZÀ-ỸĐ])", "\n", raw_excerpt)
    text = re.sub(r"\s+(?=[+\-]\s+[A-ZÀ-ỸĐ])", "\n  ", text)
    split_lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(split_lines) > 1:
        formatted = []
        for idx, line in enumerate(split_lines):
            if idx == 0 and not line.startswith(("-", "+")):
                formatted.append(line)
            elif line.startswith(("+", "-")):
                formatted.append(f"  - {line.lstrip('+- ').strip()}")
            else:
                formatted.append(f"- {line}")
        return "\n".join(formatted)
    return raw_excerpt


def _merge_overlapping_texts(parts: list[str]) -> str:
    """Merge consecutive overlapping chunk texts without duplicating shared spans."""
    if not parts:
        return ""
    merged = parts[0].strip()
    for nxt in parts[1:]:
        nxt = nxt.strip()
        if not nxt or nxt in merged:
            continue
        max_k = min(len(merged), len(nxt), 300)
        overlap = 0
        for k in range(max_k, 15, -1):
            if merged.endswith(nxt[:k]):
                overlap = k
                break
        if overlap:
            merged = merged + nxt[overlap:]
        else:
            merged = merged + "\n" + nxt
    return merged


def _answer_scopes(scopes: tuple[Scope, ...], prepared: list[dict], question: str = "") -> dict | None:
    if not scopes:
        return None
    grouped: dict[Scope, list[tuple[dict, str, list[int]]]] = {scope: [] for scope in scopes}
    covered = {scope: set() for scope in scopes}
    for chunk in prepared:
        scope = next((item for item in scopes if item.matches(chunk)), None)
        if scope is None:
            continue
        if not (raw_excerpt := scope_excerpt(chunk, scope)):
            continue
        clauses = sorted(scope.clauses.intersection(chunk["clauses"]))
        covered[scope].update(clauses)
        grouped[scope].append((chunk, raw_excerpt, clauses))
    if any(not scope.clauses.issubset(covered[scope]) for scope in scopes):
        return None

    passages = []
    sources = []
    for scope in scopes:
        items = grouped[scope]
        if not items:
            continue
        merged_raw = _merge_overlapping_texts([ex for _, ex, _ in items])
        all_clauses = sorted({c for _, _, cl in items for c in cl})
        starts = [ch.get("page_start") for ch, _, _ in items if ch.get("page_start") is not None]
        ends = [ch.get("page_end") for ch, _, _ in items if ch.get("page_end") is not None]
        start = min(starts) if starts else None
        end = max(ends) if ends else start
        article = f", Điều {scope.article}" if scope.article is not None else ""
        pages = f"{start}–{end}" if end and end != start else str(start)
        excerpt = _focus_excerpt_for_question(question, merged_raw) if question else merged_raw
        passages.append(f"{excerpt}\n\n*(Phần {scope.part}{article}, khoản {', '.join(map(str, all_clauses))}, trang {pages})*")
        first_chunk = items[0][0]
        source = {key: first_chunk.get(key) for key in ("part", "chapter", "article", "part_title", "chapter_title", "article_title")}
        claims = [line.lstrip("- ").strip() for line in excerpt.splitlines() if line.strip()]
        source.update(page_start=start, page_end=end, clauses=all_clauses, claims=claims or [merged_raw], evidence=[merged_raw])
        sources.append(source)
    comparison = scholarship_comparison(question, sources) if question else None
    return {"answer": comparison or "**Căn cứ sổ tay sinh viên**\n\n" + "\n\n".join(passages), "sources": sources}


def policy_answer(question: str, prepared: list[dict]) -> dict | None:
    return _answer_scopes(policy_scopes(question), prepared, question)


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


def scholarship_comparison(question: str, sources: list[dict]) -> str | None:
    """Reshape complete handbook paragraphs into criteria without inventing cutoffs."""
    if any(s["part"] != "2.5" or s["clauses"] != [1] for s in sources):
        return None  # A multi-policy request must retain its other governing clauses.
    text = _fold(question)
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
        if not match or not match[1].rstrip().endswith("."):
            return None
        conditions = re.fullmatch(r"(.+?)\s+và điểm rèn luyện\s+(.+?)\.\s*(Mức học bổng.+\.)", match[1].strip())
        if not conditions:
            return None
        def cell(value):
            return value.replace("|", "\\|").replace("\n", " ")
        rows.append(f"| {rank} | {cell(conditions[1])} | {cell(conditions[2])} | {cell(conditions[3])} |")
    common = re.search(r"-\s*Điều kiện để sinh viên được xét cấp học bổng:\s*(.+?)(?=\s*-\s*Điểm Trung bình|$)", evidence)
    if not common or not common[1].strip().endswith(".") or "trong phạm vi quỹ học bổng" not in evidence:
        return None
    pages = sorted({p for source in sources if source["part"] == "2.5" for p in (source.get("page_start"), source.get("page_end")) if p is not None})
    citation = "Phần 2.5, mục 1" + (f", trang {pages[0]}–{pages[-1]}" if pages else "")
    conditions = re.sub(r"\s*\+\s*", "\n- ", common[1]).strip()
    return ("**So sánh học bổng khuyến khích học tập**\n\n"
            "| Mức | Điều kiện học tập | Điều kiện rèn luyện | Mức học bổng |\n"
            "| --- | --- | --- | --- |\n" + "\n".join(rows)
            + "\n\n**Điều kiện xét chung (nguyên văn sổ tay):**\n\n" + conditions
            + f"\n\nCăn cứ: {citation}. Thuộc diện xét chưa đồng nghĩa chắc chắn được cấp; sổ tay còn nêu phạm vi quỹ học bổng của trường.")
