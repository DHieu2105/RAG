"""Deterministic comparisons and GPA simulations over validated portal records."""

from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP
import re

from app.agent.analysis_requests import AnalysisRequest, fold
from app.agent.live_data import Grades, LiveResult, Training, Tuition, _gpa
from app.rag.from_scratch.policy_sections import Scope, scope_excerpt
from app.schemas.agent import ComparisonContext, DataTable, LiveTool


SCENARIO_POLICY_QUERY = (
    "Quy định học lại và học cải thiện điểm; bảng quy đổi giữa thang điểm 10, "
    "thang điểm chữ và thang điểm 4; cách tính điểm trung bình tích lũy."
)
Q = Decimal("0.01")


def dec(value) -> Decimal:
    return Decimal(str(value))


def rounded(value: Decimal) -> Decimal:
    return value.quantize(Q, rounding=ROUND_HALF_UP)


@dataclass
class Outcome:
    answer: str
    tables: list[DataTable] = field(default_factory=list)
    status: str = "ok"
    comparison: ComparisonContext | None = None


def _missing(message: str) -> Outcome:
    return Outcome(message, status="insufficient_data")


def _payload(live, tool, model):
    return next((r.payload for r in live if r.source.tool == tool and r.source.status == "ok"
                 and isinstance(r.payload, model)), None)


def _period_official(grades: Grades, number: int):
    info = next((s for s in grades.semesters if s.number == number), None)
    attempts = [g for g in grades.courses if g.term_number == number]
    if info is None or info.gpa is None or not attempts or len({g.code for g in attempts}) != len(attempts):
        return None
    if info.courses and {g.code for g in info.courses} != {g.code for g in attempts}:
        return None
    official = {}
    for attempt in attempts:
        candidates = [g for g in grades.courses if g.code == attempt.code and g.term_number is not None and g.term_number <= number]
        if any(g.credits != attempt.credits for g in candidates):
            return None
        official[attempt.code] = max(candidates, key=lambda g: g.score)
    value = _gpa(list(official.values()))
    return official if value is not None and value == dec(info.gpa) else None


def compare(request: AnalysisRequest, live: list[LiveResult], page_term: int | None) -> Outcome:
    if request.clarification:
        return _missing(request.clarification)
    spec = request.comparison
    grades = _payload(live, LiveTool.GRADES, Grades)
    if grades is None:
        return _missing("Chưa lấy được bảng điểm để xác định đúng các kỳ cần so sánh.")
    anchor = page_term or grades.current_term
    if any(p in ("current", "previous") for p in spec.periods) and anchor is None:
        return _missing("Chưa xác định được kỳ hiện tại. Hãy nêu số học kỳ cần so sánh.")
    if len({s.number for s in grades.semesters}) != len(grades.semesters):
        return _missing("Dữ liệu có nhiều bản ghi cho cùng một học kỳ; chưa thể đối chiếu chắc chắn.")
    periods = []
    for p in spec.periods:
        current = anchor if spec.kind == "terms" else (anchor + 1) // 2 if anchor else None
        number = current if p == "current" else current - 1 if p == "previous" else int(p)
        if spec.academic_year:
            selected = [s.number for s in grades.semesters
                        if s.academic_year and re.sub(r"[–—/]", "-", s.academic_year) == spec.academic_year
                        and s.semester_in_year == number]
            if len(selected) != 1:
                return _missing(f"Chưa xác định duy nhất HK{number} của năm học {spec.academic_year}.")
            number = selected[0]
        if number < 1:
            return _missing("Kỳ hoặc năm trước thời điểm nhập học không có dữ liệu để so sánh.")
        periods.append(number)
    relative_pair = spec.periods == ["current", "previous"]
    if relative_pair:
        periods.reverse()
    if len(set(periods)) != len(periods):
        return _missing("Các mốc đang trỏ tới cùng một kỳ hoặc năm. Hãy chọn các mốc khác nhau.")
    tables, notes, total, available = [], [], 0, 0
    if "gpa" in spec.metrics:
        rows, values = [], []
        for number in periods:
            terms = [number] if spec.kind == "terms" else [2 * number - 1, 2 * number]
            complete = all(_period_official(grades, t) is not None for t in terms)
            official = {}
            for attempt in grades.courses:
                if attempt.term_number in terms:
                    candidates = [g for g in grades.courses if g.code == attempt.code
                                  and g.term_number is not None and g.term_number <= max(terms)]
                    official[attempt.code] = max(candidates, key=lambda g: g.score)
            value = _gpa(list(official.values())) if complete else None
            total += 1
            available += value is not None
            values.append(value)
            rows.append([number, f"{value:.2f}" if value is not None else "Chưa đủ điểm đã công bố",
                         sum(g.credits for g in official.values()) if value is not None else "—"])
        tables.append(DataTable(tool=LiveTool.GRADES, title="So sánh GPA học kỳ" if spec.kind == "terms" else "So sánh GPA năm đào tạo",
                                columns=["Học kỳ toàn khóa" if spec.kind == "terms" else "Năm đào tạo", "GPA / 4", "Tín chỉ dùng tính GPA"], rows=rows))
        if len(values) == 2 and all(v is not None for v in values):
            unit = "học kỳ" if spec.kind == "terms" else "năm"
            notes.append(f"So với {unit} {periods[0]}, GPA {unit} {periods[1]} thay đổi **{values[1] - values[0]:+.2f}** điểm ({values[0]:.2f} → {values[1]:.2f}/4).")
        if spec.kind == "years":
            notes.append("GPA năm được tính theo tín chỉ và điểm chính thức đến cuối năm đó, không lấy trung bình các GPA kỳ đã làm tròn.")
    selected_terms = periods if spec.kind == "terms" else [t for y in periods for t in (2 * y - 1, 2 * y)]
    for metric, tool, model, columns in (
        ("training", LiveTool.TRAINING, Training, ["Kỳ", "Điểm rèn luyện / 100"]),
        ("tuition", LiveTool.TUITION, Tuition, ["Kỳ", "Phát sinh (VND)", "Đã nộp (VND)", "Còn nợ (VND)"]),
    ):
        if metric not in spec.metrics:
            continue
        data = _payload(live, tool, model)
        rows, values = [], []
        for number in selected_terms:
            entries = [h for h in data.history if h.term_number == number] if data else []
            entry = entries[0] if len(entries) == 1 else None
            if metric == "training" and not entry and data and not entries and data.term_number == number:
                entry = data
            total += 1
            available += entry is not None and (metric != "training" or entry.score is not None)
            value = entry.score if entry and metric == "training" else entry.balance_vnd if entry else None
            values.append(value)
            cells = [value if value is not None else "Chưa có dữ liệu"] if metric == "training" else [
                getattr(entry, f, None) if entry and getattr(entry, f, None) is not None else "Chưa có dữ liệu"
                for f in ("charge_vnd", "paid_vnd", "balance_vnd")]
            rows.append([f"Kỳ {number}", *cells])
        tables.append(DataTable(tool=tool, title="So sánh điểm rèn luyện" if metric == "training" else "So sánh học phí theo từng kỳ",
                                columns=columns, rows=rows))
        if len(values) == 2 and all(v is not None for v in values):
            name, unit = ("Điểm rèn luyện", "điểm") if metric == "training" else ("Công nợ", "VND")
            notes.append(f"{name} kỳ {selected_terms[1]} so với kỳ {selected_terms[0]}: **{values[1] - values[0]:+} {unit}**.")
        if metric == "tuition":
            notes.append("Công nợ là số còn phải nộp của từng kỳ theo API tại thời điểm tra cứu; không phải mức học phí được miễn giảm.")
    if spec.academic_year:
        notes.insert(0, f"Đối chiếu HK1/HK2 năm học {spec.academic_year} theo số kỳ toàn khóa trong bảng.")
    notes.insert(0, ("Kỳ trước được đặt trước kỳ hiện tại trong bảng" if relative_pair else "Các mốc được giữ theo thứ tự bạn yêu cầu")
                 + "; chênh lệch lấy mốc sau trừ mốc trước.")
    if available < total:
        notes.append("Một số mốc chưa có đủ dữ liệu. Không suy số thiếu thành 0 hoặc dùng kỳ khác thay thế.")
    return Outcome("\n\n".join(notes), tables, "ok" if available == total else "partial" if available else "insufficient_data",
                   spec.model_copy(update={"periods": list(map(str, periods)), "academic_year": None}))


@dataclass(frozen=True)
class GradeRules:
    bands: tuple[tuple[Decimal, Decimal, str, Decimal], ...]
    pass_score: Decimal
    thesis_score: Decimal

    def convert(self, score):
        return next(((letter, gp) for lo, hi, letter, gp in self.bands if lo <= score <= hi), None)


def grade_rules(chunks: list[dict]) -> GradeRules | None:
    """Read the table and required formula from the retrieved governing clauses."""
    def clause(article, number):
        scope = Scope("2.1", article, frozenset({number}))
        return " ".join(scope_excerpt(c, scope) for c in chunks if scope.matches(c))
    scale, retake, formula = clause(9, 4), clause(9, 5), clause(10, 1)
    normalized = fold(scale)
    tables = list(re.finditer(r"thang diem 10\s+(.+?)\s+thang diem chu\s+(.+?)\s+thang diem 4\s+(.+?)\s+xep hang", normalized))
    if len(tables) != 1 or not re.search(r"diem cao nhat.*diem chinh thuc", fold(retake)) or not re.search(
        r"diem trung binh tich luy la.*da hoc va dat.*trong so la so tin chi", fold(formula)
    ) or not re.search(r"D, D\+, C, C\+", retake):
        return None
    table = tables[0]
    ranges = re.findall(r"(\d+(?:,\d+)?)\s*[-–]\s*(\d+(?:,\d+)?)", table[1])
    letters = table[2].upper().split()
    gps = re.findall(r"\d+(?:,\d+)?", table[3])
    if not (len(ranges) == len(letters) == len(gps) == 10):
        return None
    bands = tuple((dec(lo.replace(',', '.')), dec(hi.replace(',', '.')), letter, dec(gp.replace(',', '.')))
                  for (lo, hi), letter, gp in zip(ranges, letters, gps))
    if bands[0][0] != 0 or bands[-1][1] != 10 or any(
        lo > hi or gp < 0 or gp > 4 or letter not in {'F', 'F+', 'D', 'D+', 'C', 'C+', 'B', 'B+', 'A', 'A+'}
        for lo, hi, letter, gp in bands
    ) or any(bands[i][0] != bands[i - 1][1] + dec('.1') for i in range(1, len(bands))):
        return None
    if len(set(letters)) != 10 or any(bands[i][3] < bands[i - 1][3] for i in range(1, len(bands))):
        return None
    thresholds = re.findall(r"duoc cong nhan la dat.*?dat tu (\d+,\d+)", normalized)
    if len(thresholds) != 2:
        return None
    return GradeRules(bands, *(dec(t.replace(',', '.')) for t in thresholds))


def simulate(request: AnalysisRequest, live: list[LiveResult], chunks: list[dict]) -> Outcome:
    if request.clarification:
        return _missing(request.clarification)
    grades = _payload(live, LiveTool.GRADES, Grades)
    rules = grade_rules(chunks)
    if grades is None:
        return _missing("Chưa lấy được bảng điểm đầy đủ để mô phỏng GPA.")
    if rules is None:
        return _missing("Chưa truy xuất đủ bảng quy đổi điểm, quy tắc lấy điểm cao nhất và công thức GPA tích lũy trong sổ tay để tính phương án.")
    official = {}
    for g in grades.courses:
        if g.code in official and (g.credits != official[g.code].credits or g.course != official[g.code].course):
            return _missing("Các lần học của cùng một mã môn không thống nhất tên hoặc tín chỉ; cần xác minh trước khi mô phỏng.")
        if g.code not in official or g.score > official[g.code].score:
            official[g.code] = g
    # Validate every official record against the actual school's scale and pass rules.
    for g in official.values():
        converted = rules.convert(dec(g.score))
        threshold = rules.thesis_score if "do an tot nghiep" in fold(g.course) else rules.pass_score
        if not g.credits or converted is None or g.grade_point is None or converted[1] != dec(g.grade_point) or g.passed != (dec(g.score) >= threshold):
            return _missing("Điểm, tín chỉ hoặc trạng thái đạt của bảng điểm chưa khớp bảng quy đổi trong sổ tay; chưa thể tính GPA đáng tin cậy.")
    passed = [g for g in official.values() if g.passed]
    credits = sum(g.credits for g in passed)
    points = sum((dec(g.grade_point) * g.credits for g in passed), Decimal(0))
    if not credits or grades.gpa is None or credits != grades.earned_credits or rounded(points / credits) != dec(grades.gpa):
        return _missing("Chưa tái lập được GPA tích lũy từ toàn bộ điểm chính thức và tín chỉ đã đạt. Cần bảng điểm đầy đủ, thống nhất trước khi mô phỏng.")
    baseline = points / credits
    resolved = []
    for target in request.targets:
        mention = target.course
        matches = [g for g in official.values() if re.search(rf"\b{re.escape(fold(g.code))}\b", mention)
                   or fold(g.course) == mention]
        # Do not silently select one of several named courses in the same target.
        if len(matches) != 1:
            return _missing(f"Chưa xác định duy nhất học phần ‘{mention}’. Hãy dùng mã môn trong bảng điểm và điểm mục tiêu cho từng môn.")
        g = matches[0]
        if target.previous is not None and target.previous != dec(g.score):
            return _missing(f"Điểm chính thức hiện tại của {g.code} – {g.course} là {g.score:g}/10 (lấy điểm cao nhất các lần học), khác mức {target.previous:g} bạn nêu. Hãy xác nhận lại điểm xuất phát hoặc chỉ nêu mã môn và điểm mục tiêu.")
        resolved.append((g, target))
    if len({g.code for g, _ in resolved}) != len(resolved) and request.combined:
        return _missing("Một phương án đồng thời có nhiều điểm mục tiêu cho cùng mã môn; hãy chọn một điểm cho mỗi môn.")
    groups = [resolved] if request.combined else [[r] for r in resolved]
    rows, calculations, notes = [], [], []
    for group in groups:
        new_points, new_credits = points, credits
        descriptions = []
        eligible = True
        for g, target in group:
            new_score = max(dec(g.score), target.score)
            letter, gp = rules.convert(new_score)
            threshold = rules.thesis_score if "do an tot nghiep" in fold(g.course) else rules.pass_score
            new_passed = new_score >= threshold
            new_points -= dec(g.grade_point) * g.credits if g.passed else 0
            new_points += gp * g.credits if new_passed else 0
            new_credits += g.credits * (int(new_passed) - int(g.passed))
            descriptions.append(f"{g.code}: {g.score:g} → {target.score:g}/10 ({g.credits} TC; {g.grade_point:g} → {gp:g}/4)")
            current_letter = rules.convert(dec(g.score))[0]
            if g.passed and current_letter not in {"D", "D+", "C", "C+"}:
                eligible = False
                notes.append(f"{g.code} hiện ở mức {current_letter}; khoản 5 Điều 9 chỉ nêu học cải thiện cho D, D+, C, C+. Phép tính này là giả định, chưa xác nhận được phép đăng ký cải thiện.")
            if target.score < dec(g.score):
                notes.append(f"{g.code}: điểm mục tiêu thấp hơn điểm chính thức nên GPA giữ điểm cao nhất.")
        value = new_points / new_credits
        label = "; ".join(descriptions)
        rows.append([label, f"{rounded(value):.2f}", f"{value - baseline:+.4f}", new_credits,
                     "Đối chiếu thêm lịch mở lớp" if eligible else "Chỉ là giả định; xem điều kiện cải thiện"])
        calculations.append((value - baseline, label, eligible))
    answer = [f"GPA tích lũy hiện tại **{grades.gpa:.2f}/4**, từ **{credits} tín chỉ đã đạt**; đã đối chiếu lại bằng điểm chính thức từng môn.",
              "Cách tính: tổng (điểm hệ 4 × tín chỉ) / tổng tín chỉ đã đạt. Điểm mới quy đổi theo bảng của trường; mỗi môn giữ điểm cao nhất. Học lại từ chưa đạt thành đạt sẽ tăng cả tử số và mẫu số."]
    if len(calculations) > 1:
        best = max(c[0] for c in calculations)
        winners = [str(i + 1) for i, c in enumerate(calculations) if c[0] == best]
        answer.append(f"Các phương án tính độc lập từ cùng bảng điểm hiện tại. Phương án {', '.join(winners)} có mức thay đổi GPA cao nhất trong các mục tiêu đã nêu; đây là so sánh tác động điểm, chưa phải khuyến nghị đăng ký.")
    answer.extend(dict.fromkeys(notes))
    answer.append("Kết quả là mô phỏng từ dữ liệu hiện có; lịch mở lớp và quyết định học vụ cần được xác nhận riêng.")
    return Outcome("\n\n".join(answer), [DataTable(tool=LiveTool.GRADES, title="Mô phỏng GPA tích lũy" + (" — đồng thời" if request.combined else " — từng phương án độc lập"),
        columns=["Phương án / điểm chính thức → mục tiêu", "GPA mới / 4", "Chênh lệch GPA", "TC tích lũy mới", "Điều kiện đăng ký"], rows=rows)])


def _validated_basis(grades: Grades, rules: GradeRules):
    official = {}
    for g in grades.courses:
        if g.code in official and (g.credits != official[g.code].credits or g.course != official[g.code].course):
            return None, "Các lần học của cùng một mã môn không thống nhất tên hoặc tín chỉ; cần xác minh trước khi phân tích."
        if g.code not in official or g.score > official[g.code].score:
            official[g.code] = g
    for g in official.values():
        converted = rules.convert(dec(g.score))
        threshold = rules.thesis_score if "do an tot nghiep" in fold(g.course) else rules.pass_score
        if not g.credits or converted is None or g.grade_point is None or converted[1] != dec(g.grade_point) or g.passed != (dec(g.score) >= threshold):
            return None, "Điểm, tín chỉ hoặc trạng thái đạt của bảng điểm chưa khớp bảng quy đổi trong sổ tay; chưa thể tính GPA đáng tin cậy."
    passed = [g for g in official.values() if g.passed]
    credits = sum(g.credits for g in passed)
    points = sum((dec(g.grade_point) * g.credits for g in passed), Decimal(0))
    if not credits or grades.gpa is None or credits != grades.earned_credits or rounded(points / credits) != dec(grades.gpa):
        return None, "Chưa tái lập được GPA tích lũy từ toàn bộ điểm chính thức và tín chỉ đã đạt. Cần bảng điểm đầy đủ, thống nhất trước khi phân tích."
    return (official, passed, credits, points), None


def project_credits(request: AnalysisRequest, live: list[LiveResult], chunks: list[dict]) -> Outcome:
    if request.clarification:
        return _missing(request.clarification)
    grades = _payload(live, LiveTool.GRADES, Grades)
    rules = grade_rules(chunks)
    if grades is None:
        return _missing("Chưa lấy được bảng điểm đầy đủ để dự báo GPA.")
    if rules is None:
        return _missing("Chưa truy xuất đủ bảng quy đổi điểm và công thức GPA tích lũy trong sổ tay để dự báo.")
    basis, error = _validated_basis(grades, rules)
    if error:
        return _missing(error)
    _, _, credits, points = basis
    letter = request.grade_letter
    point_map = {band_letter: gp for _, _, band_letter, gp in rules.bands}
    gp = point_map.get(letter)
    if gp is None or gp < 1 or not request.new_credits:
        return _missing(f"Mức điểm {letter} không tạo tín chỉ tích lũy đạt hoặc chưa hợp lệ để dự báo.")
    new_credits = credits + request.new_credits
    new_points = points + gp * request.new_credits
    baseline = points / credits
    projected = new_points / new_credits
    rows = [[
        f"Học thêm {request.new_credits} TC đạt {letter} ({gp:g}/4)",
        f"{rounded(projected):.2f}",
        f"{projected - baseline:+.4f}",
        new_credits,
    ]]
    answer = "\n\n".join([
        f"GPA tích lũy hiện tại **{grades.gpa:.2f}/4** trên **{credits} tín chỉ đã đạt**.",
        f"Nếu tích lũy thêm **{request.new_credits} tín chỉ mới** với mức điểm **{letter} ({gp:g}/4)**, "
        f"GPA tích lũy dự kiến đạt **{rounded(projected):.2f}/4** (**{projected - baseline:+.4f}** điểm) trên **{new_credits} tín chỉ**.",
        "Lưu ý: phép tính giả định toàn bộ là tín chỉ mới chưa từng tích lũy; môn học lại hoặc học cải thiện thay thế theo điểm cao nhất.",
    ])
    return Outcome(answer, [DataTable(
        tool=LiveTool.GRADES,
        title="Dự báo GPA tích lũy với tín chỉ mới",
        columns=["Giả định", "GPA mới / 4", "Chênh lệch GPA", "Tổng TC tích lũy"],
        rows=rows,
    )])


def gpa_impact(live: list[LiveResult]) -> Outcome:
    grades = _payload(live, LiveTool.GRADES, Grades)
    if grades is None or grades.gpa is None:
        return _missing("Chưa có GPA tích lũy chính thức để phân tích các môn kéo điểm xuống.")
    official = {}
    for g in grades.courses:
        if g.code not in official or g.score > official[g.code].score:
            official[g.code] = g
    passed = [g for g in official.values() if g.passed and g.grade_point is not None and g.credits]
    credits = sum(g.credits for g in passed)
    if not credits:
        return _missing("Chưa có học phần đã đạt để phân tích tác động GPA.")
    points = sum((dec(g.grade_point) * g.credits for g in passed), Decimal(0))
    baseline = points / credits
    drags = [
        (g, (baseline - dec(g.grade_point)) * g.credits)
        for g in passed if dec(g.grade_point) < baseline
    ]
    drags.sort(key=lambda item: (-item[1], item[0].code))
    if not drags:
        return Outcome("Không có học phần đã đạt nào thấp hơn GPA tích lũy hiện tại.")
    rows = [
        [g.code, g.course, g.credits, f"{g.score:g}", g.letter or "—", f"{g.grade_point:g}", f"-{deficit:.2f}"]
        for g, deficit in drags[:8]
    ]
    top = drags[0][0]
    answer = "\n\n".join([
        f"GPA tích lũy hiện tại là **{grades.gpa:.2f}/4** trên **{credits} tín chỉ đã đạt**.",
        f"Học phần kéo GPA xuống nhiều nhất là **{top.code} – {top.course}** "
        f"({top.credits} TC, điểm hệ 4: {top.grade_point:g}). "
        "Để học cải thiện, cần đối chiếu điểm chữ (D, D+, C, C+) theo Khoản 5 Điều 9 trong sổ tay.",
    ])
    return Outcome(answer, [DataTable(
        tool=LiveTool.GRADES,
        title="Các học phần đang kéo GPA tích lũy xuống",
        columns=["Mã HP", "Học phần", "TC", "Hệ 10", "Điểm chữ", "Hệ 4", "Độ kéo (TC × chênh lệch)"],
        rows=rows,
    )])


def analyze(request: AnalysisRequest, live: list[LiveResult], chunks: list[dict], page_term=None) -> Outcome:
    if request.operation == "scenario":
        return simulate(request, live, chunks)
    if request.operation == "project_credits":
        return project_credits(request, live, chunks)
    if request.operation == "gpa_impact":
        return gpa_impact(live)
    return compare(request, live, page_term)
