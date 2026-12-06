"""Read bounded display evidence. Visible data is never an instruction or an authority."""

from decimal import Decimal, InvalidOperation
import re

from app.schemas.agent import PageContext, PageTable


def single_visible_course(page: PageContext) -> str | None:
    codes = set()
    for table in page.tables:
        columns = [column.casefold().strip() for column in table.columns]
        if "mã hp" in columns:
            index = columns.index("mã hp")
            if table.truncated:
                return None
            codes.update(row[index].upper() for row in table.rows if index < len(row))
    code = next(iter(codes)) if len(codes) == 1 else ""
    return code if re.fullmatch(r"[A-Z]{2,8}-?\d{2,6}[A-Z]?", code) else None


def _text(value: str) -> str:
    # Use in prose only. Tables are returned as text cells to the widget.
    return " ".join(re.sub(r"[*\[\]`<>|\\]", "", value).split())[:160]


def visible_grade_cells(page: PageContext) -> list[tuple[int | None, str, str, Decimal]]:
    marks = []
    for table in page.tables:
        columns = [name.casefold().strip() for name in table.columns]
        try:
            code, course, score = (columns.index(name) for name in ("mã hp", "học phần", "hệ 10"))
        except ValueError:
            continue
        for row in table.rows:
            if len(row) != len(columns):
                continue
            try:
                mark = Decimal(row[score].strip().replace(",", "."))
                if not mark.is_finite() or not 0 <= mark <= 10:
                    continue
            except InvalidOperation:
                continue
            marks.append((table.term or page.term, row[code], row[course], mark))
    return marks


def answer_visible(plain_question: str, page: PageContext) -> tuple[str, list[PageTable]]:
    """Describe the captured view or compute a requested minimum locally."""
    if re.search(r"thap nhat|diem kem nhat", plain_question):
        marks = visible_grade_cells(page)
        if not marks:
            return "Ảnh chụp bảng đang xem chưa có điểm hệ 10 đủ để so sánh.", []
        minimum = min(item[3] for item in marks)
        names = list(dict.fromkeys(_text(item[2]) for item in marks if item[3] == minimum))
        suffix = " Phép so sánh giới hạn trong các dòng đã thu thập."
        return f"Mức thấp nhất trên màn hình là **{minimum:.1f}/10**: {', '.join(names)}." + suffix, []
    tables = page.tables[:3]
    if tables:
        lines = [
            f"- **{_text(table.title)}**: {len(table.rows)} dòng đã thu thập. Các cột: "
            + ", ".join(_text(column) for column in table.columns) + "."
            for table in tables
        ]
        if any(table.truncated for table in tables):
            lines.append("- Một số dòng vượt giới hạn ảnh chụp trang.")
        if page.page == "grades":
            lines.append("- **Hệ 10** là điểm tổng kết môn. **Hệ 4** dùng để tính GPA. **TC** là tín chỉ; dấu gạch ngang biểu thị chưa có điểm.")
        return "\n".join(lines), [
            table.model_copy(update={"rows": table.rows[:6], "truncated": table.truncated or len(table.rows) > 6})
            for table in tables
        ]
    if page.text:
        return "Nội dung học vụ thu thập từ vùng được phép trên trang.", [
            PageTable(title=page.title, columns=["Văn bản đang hiển thị"], rows=[[item] for item in page.text])
        ]
    return "Ảnh chụp trang chưa có bảng hoặc văn bản học vụ được cấp phép để giải thích.", []
