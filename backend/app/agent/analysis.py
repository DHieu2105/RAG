"""Build verified facts for a requested academic operation."""

from dataclasses import dataclass, field
from decimal import Decimal

from app.agent.academic_answer import GPA_BASIS, GRADUATION, RETAKE, _name, _number, _priority_steps, _record, _reference, grade_scale_reference
from app.agent.academic_reasoning import (
    academic_letter, cumulative_basis, decimal, gpa_as_of, graduation_projection, group_gpa, improved_attempts,
    improvement_plan, period_performance, project_improvements, project_new_courses, round_gpa,
)
from app.agent.live_data import Curriculum, Grades, Graduation, LiveResult, grade_term
from app.agent.routing import Plan
from app.schemas.agent import LiveTool
from app.schemas.chat import ChatSource


@dataclass(frozen=True)
class Fact:
    text: str
    kind: str = ""
    values: dict = field(default_factory=dict)
    courses: tuple[str, ...] = ()


@dataclass(frozen=True)
class Observation:
    key: str
    anchor: str
    text: str


@dataclass(frozen=True)
class AnalysisResult:
    facts: tuple[Fact, ...]
    sources: list[ChatSource] = field(default_factory=list)
    term: int | None = None
    missing: tuple[str, ...] = ()
    calculated: bool = False
    observations: tuple[Observation, ...] = ()

    @property
    def text(self) -> str:
        return self.render(tuple(item.key for item in self.observations[:1]))

    def render(self, choices: tuple[str, ...]) -> str:
        options = {item.key: item for item in self.observations}
        sections = [" ".join([fact.text, *(options[key].text for key in choices if options[key].anchor == fact.kind)])
                    for fact in self.facts]
        return "\n\n".join([*sections, *self.missing])


def _year_terms(plan: Plan, grades: Grades) -> tuple[tuple[str, tuple[int, ...]], ...]:
    if plan.academic_years:
        return tuple((f"năm {year}", (2 * year - 1, 2 * year)) for year in sorted(plan.academic_years))
    if plan.academic_year:
        terms = tuple(sorted(row.number for row in grades.semesters if (row.academic_year or "").replace("–", "-") == plan.academic_year))
        return ((f"năm học {plan.academic_year}", terms),) if terms else ()
    if plan.academic_year_reference and grades.current_term:
        year = (grades.current_term + 1) // 2 - (plan.academic_year_reference == "previous")
        return ((f"năm {year}", (2 * year - 1, 2 * year)),) if year > 0 else ()
    return ()


def _year_analysis(plan: Plan, grades: Grades) -> AnalysisResult:
    periods = [(label, terms, period_performance(grades, terms)) for label, terms in _year_terms(plan, grades)]
    if not periods:
        return AnalysisResult((Fact("Cổng chưa xác định được năm học bạn muốn đối chiếu."),), missing=("Bạn cho mình năm học hoặc năm đào tạo cụ thể nhé.",))
    rows = []
    for label, terms, result in periods:
        if result.gpa is None:
            rows.append(Fact(f"Chưa đủ điểm hệ 4 và tín chỉ để xác định GPA {label}."))
            continue
        partial = result.graded_terms < len(terms)
        text = f"GPA **{label}** là **{_number(result.gpa)}/4**" + (" trên phần đã có điểm" if partial else "") + "."
        if plan.analysis.operation == "lookup":
            rows.append(Fact(text))
            continue
        if result.earned_credits is not None:
            text += f" Bạn tích lũy thêm {result.earned_credits} tín chỉ trong các kỳ đã có kết quả."
        text += f" Có {result.passed}/{result.attempted} lượt học có điểm đạt."
        rows.append(Fact(text, "year_performance", {"first_term": min(terms), "last_term": max(terms), "gpa": result.gpa,
                                                     "earned_credits": result.earned_credits, "graded_terms": result.graded_terms,
                                                     "attempts": result.attempted, "passed_attempts": result.passed}))
    if plan.analysis.operation != "compare" or len(periods) < 2:
        return AnalysisResult(tuple(rows), calculated=True)
    first, last = periods[0], periods[-1]
    first_gpa, last_gpa = first[2].gpa, last[2].gpa
    if first_gpa is None or last_gpa is None:
        return AnalysisResult((Fact("Chưa đủ GPA của hai mốc để kết luận về tiến bộ."), *rows), calculated=True)
    difference = last_gpa - first_gpa
    if difference > 0:
        summary = f"**Có tiến bộ về GPA.** Từ {first[0]} đến {last[0]}, GPA tăng **{_number(difference)} điểm**."
    elif difference < 0:
        summary = f"GPA giảm **{_number(-difference)} điểm** từ {first[0]} đến {last[0]}."
    else:
        summary = f"GPA của {first[0]} và {last[0]} bằng nhau."
    start, end = first[2], last[2]
    observations = []
    if start.earned_credits is not None and end.earned_credits is not None:
        credit_delta = end.earned_credits - start.earned_credits
        comparison = "cao hơn" if credit_delta > 0 else "thấp hơn" if credit_delta < 0 else "bằng"
        observations.append(Observation("credits_earned", "gpa_change", f"Số tín chỉ tích lũy thêm ở {last[0]} {comparison} {first[0]}."))
    if start.attempted and end.attempted:
        pass_delta = end.passed * start.attempted - start.passed * end.attempted
        comparison = "cao hơn" if pass_delta > 0 else "thấp hơn" if pass_delta < 0 else "bằng"
        observations.append(Observation("pass_rate", "gpa_change", f"Tỷ lệ lượt học đạt ở {last[0]} {comparison} {first[0]}."))
    return AnalysisResult((Fact(summary, "gpa_change", {"gpa_difference": difference}), *rows),
                          calculated=True, observations=tuple(observations))


def _gpa_lookup(plan: Plan, grades: Grades) -> AnalysisResult:
    measure = plan.analysis.measure
    if measure == "year":
        return _year_analysis(plan, grades)
    years = _year_terms(plan, grades)
    term = grade_term(plan, grades)
    label = f"kỳ {term}" if term and term > 0 else None
    if measure == "cumulative" and years and term is None and not plan.semester_in_year:
        year, terms = years[-1]
        term, label = max(terms), f"cuối {year} (kỳ {max(terms)})"
    if measure == "semester" and term is None and not (plan.term or plan.term_reference or plan.academic_year):
        term = grades.current_term
        label = f"kỳ {term}" if term else None
    if measure == "cumulative" and not any((plan.term, plan.term_reference, plan.academic_years, plan.academic_year, plan.academic_year_reference)):
        text = (f"GPA tích lũy hiện tại của bạn là **{grades.gpa:.2f}/4**." if grades.gpa is not None
                else "Portal chưa công bố GPA tích lũy hiện tại.")
        return AnalysisResult((Fact(text),))
    if not term or term < 1:
        return AnalysisResult((Fact("Portal chưa xác định được học kỳ ở mốc bạn hỏi."),))
    semester = next((row for row in grades.semesters if row.number == term), None)
    if measure == "semester":
        text = f"GPA học kỳ {term} là **{_number(semester.gpa)}/4**." if semester and semester.gpa is not None else f"Portal chưa công bố GPA học kỳ {term}."
        return AnalysisResult((Fact(text),), term=term)
    if plan.term_reference == "current" and grades.gpa is not None:
        return AnalysisResult((Fact(f"GPA tích lũy hiện tại (kỳ {term}) là **{grades.gpa:.2f}/4**."),), term=term)
    snapshot = gpa_as_of(grades, term)
    if snapshot is None:
        return AnalysisResult((Fact(f"Chưa có GPA tích lũy đến {label} đủ dữ kiện để xác minh."),), term=term)
    value, calculated = snapshot
    sources = _reference(GPA_BASIS) if calculated else []
    if calculated and not sources:
        return AnalysisResult((Fact(f"Chưa xác minh được quy chế tính lại GPA tích lũy đến {label}."),), term=term)
    detail = " Tính trên điểm chính thức có hiệu lực đến mốc này theo Điều 10." if calculated else " Theo số liệu lịch sử của Portal."
    return AnalysisResult((Fact(f"GPA tích lũy đến {label} là **{_number(value)}/4**.{detail}"),), sources, term=term, calculated=calculated)


def _compare_groups(plan: Plan, grades: Grades, curriculum: Curriculum | None) -> AnalysisResult:
    area = plan.analysis.measure == "area"
    categories = {"general": "đại cương", "specialization": "chuyên ngành"} if area else {"required": "bắt buộc", "elective": "tự chọn"}
    mapping = {row.code.upper(): tag for row in curriculum.courses
               if (tag := row.classification if area else row.kind) in categories} if curriculum else {}
    term = grade_term(plan, grades)
    terms = (term,) if term and term > 0 else tuple(number for _, years in _year_terms(plan, grades) for number in years)
    if not terms and (plan.term_reference or plan.academic_year or plan.academic_year_reference):
        return AnalysisResult((Fact("Portal chưa xác định được khoảng thời gian để so sánh các nhóm học phần."),))
    groups, unclassified = group_gpa(grades, mapping, terms=terms)
    if not categories.keys() <= groups.keys():
        label = "đại cương và chuyên ngành" if area else "bắt buộc và tự chọn"
        text = f"Chưa thể so sánh hai nhóm **{label}**. Portal chưa có đủ học phần có điểm hệ 4 và phân loại chính thức cho cả hai nhóm."
        if area and not mapping:
            text = "Portal chưa cung cấp phân loại **đại cương** và **chuyên ngành**, nên chưa đủ căn cứ để kết luận bạn học tốt nhóm nào hơn."
        return AnalysisResult((Fact(text),), term=term)
    first, second = categories
    values = {key: round_gpa(groups[key].gpa) for key in categories}
    gap = values[second] - values[first]
    verdict = (f"Nhóm **{categories[second if gap > 0 else first]}** có GPA cao hơn **{_number(abs(gap))} điểm**."
               if gap else "Hai nhóm có cùng GPA khi làm tròn đến hai chữ số.")
    stats = " ".join(f"Nhóm {categories[key]} đạt **{_number(values[key])}/4** trên {groups[key].credits} tín chỉ có điểm." for key in categories)
    coverage = (f" Có {unclassified} học phần có điểm chưa được phân loại theo tiêu chí này." if unclassified else "")
    return AnalysisResult((Fact(verdict), Fact(stats + " Điểm hệ 4 được tính theo trọng số tín chỉ của từng học phần." + coverage)),
                          term=term, calculated=True)


def _rank_attempts(plan: Plan, grades: Grades) -> AnalysisResult:
    prior_failure = plan.analysis.attempt_filter == "prior_failure"
    changes = improved_attempts(grades, prior_failure=prior_failure)
    smallest = plan.analysis.order == "lowest"
    changes.sort(key=lambda row: (row.gain if smallest else -row.gain, row.initial.code))
    if not changes:
        return AnalysisResult((Fact("Chưa có cặp lần học đủ dữ liệu để xác định môn tăng điểm trong phạm vi này."),))
    limit = changes[0].gain
    winners = [row for row in changes if row.gain == limit]
    names = ", ".join(f"**{_name(row.initial.course)}**" for row in winners)
    summary = f"{names} tăng {'ít' if smallest else 'nhiều'} điểm nhất, **+{_number(limit, 1)} điểm trên thang 10**."
    values = {"score_gain": limit, "tied_courses": len(winners)}
    if len(winners) == 1:
        mark = winners[0]
        summary += f" Điểm từ {_number(mark.initial.score, 1)} ở kỳ {mark.initial.term_number} lên {_number(mark.official.score, 1)} ở kỳ {mark.official.term_number}."
        values.update(first_term=mark.initial.term_number, last_term=mark.official.term_number,
                      first_score=mark.initial.score, last_score=mark.official.score, passed=mark.official.passed)
    facts = [Fact(summary, "rank_result", values, tuple(row.initial.code for row in winners))]
    examples = [row for row in changes if row not in winners] if len(winners) == 1 and len(changes) <= 4 else winners if len(winners) > 1 else []
    for change in examples:
        before, after = change.initial, change.official
        text = (f"**{_name(before.course)}** · {_number(before.score, 1)} ở kỳ {before.term_number} → "
                f"{_number(after.score, 1)} ở kỳ {after.term_number}, tăng {_number(change.gain, 1)} điểm.")
        facts.append(Fact(text, "attempt_change", {"first_term": before.term_number, "last_term": after.term_number,
                                                  "first_score": before.score, "last_score": after.score,
                                                  "score_gain": change.gain, "passed": after.passed}, (before.code,)))
    method = "lần chưa đạt đầu tiên" if prior_failure else "lần học có điểm đầu tiên"
    observations = (
        Observation("attempt_basis", "rank_result", f"Mức tăng được tính từ {method} đến điểm cao nhất đã công bố ở các lần sau."),
        Observation("score_gain_measure", "rank_result", "Thứ hạng đo mức chênh điểm hệ 10 của từng học phần qua các lần học."),
    )
    return AnalysisResult(tuple(facts), calculated=True, observations=observations)


def _strategy(plan: Plan, grades: Grades, curriculum: Curriculum | None, graduation: Graduation | None) -> AnalysisResult:
    basis = cumulative_basis(grades)
    if not basis:
        return AnalysisResult((Fact("Chưa đủ điểm chính thức và tín chỉ tính GPA để so sánh các phương án."),))
    analysis = plan.analysis
    target = plan.assumptions.target_gpa if plan.assumptions else None
    term = (curriculum.current_term or grades.current_term or 0) + 1 if curriculum else None
    attempted = {row.code.upper() for row in grades.courses} | {
        row.code.upper() for semester in grades.semesters if not term or semester.number < term for row in semester.courses
        if semester.status != "not_registered"
    }
    next_courses = [row for row in curriculum.courses if (row.planned_term or row.term_number) == term and row.credits
                    and row.progress == "not_registered" and not row.unmet_prerequisites and row.code.upper() not in attempted] if curriculum else []
    credits = sum(row.credits for row in next_courses)
    base = _number(round_gpa(basis.gpa))
    lead = ("**Ưu tiên tốt nghiệp đúng hạn.** Xếp học phần bắt buộc và tiên quyết trước khi dành chỗ cho cải thiện điểm."
            if analysis.priority else "**Ưu tiên điểm ở các môn mới.** Bạn có thể nâng GPA ngay cả khi không đăng ký cải thiện.")
    if analysis.improvement_limit == 1 and not analysis.priority:
        lead = "Có thể cân nhắc **cải thiện tối đa một môn** khi việc này phù hợp với lịch học."
    facts = [Fact(lead + f" GPA hiện tại **{base}/4** trên {basis.credits} tín chỉ dùng để tính GPA.", "strategy_base",
                  {"cumulative_gpa": round_gpa(basis.gpa), "gpa_credits": basis.credits})]
    sources = _reference(GPA_BASIS)
    if analysis.priority:
        sources += _reference(GRADUATION)
        if graduation:
            remaining = max(0, graduation.required_credits - graduation.earned_credits)
            steps = _priority_steps(curriculum, grades, term, on_time=True) if curriculum and term else ()
            detail = " " + " ".join(steps[:2]) if steps else " Kiểm tra thứ tự hoàn thành học phần bắt buộc, thực tập, đồ án và chuẩn đầu ra trước khi chốt lịch."
            facts.append(Fact(f"Bạn còn **{remaining} tín chỉ**." + detail,
                              "credit_progress", {"remaining_credits": remaining, "standard_terms": graduation.standard_terms}))
            if target is not None:
                estimate = graduation_projection(graduation, decimal(target), basis).required_mean
                if estimate is not None:
                    facts.append(Fact(f"Để chạm **GPA {_number(target)}/4**, các tín chỉ còn lại cần trung bình **{_number(estimate, 3)}/4** "
                                      "nếu đều tính GPA và điểm cũ giữ nguyên.", "graduation_projection",
                                      {"target_gpa": target, "required_average": estimate}))
    missing = []
    b_plus_scale, a_scale = grade_scale_reference("B+"), grade_scale_reference("A")
    scale = b_plus_scale + a_scale
    if credits and b_plus_scale and a_scale and sources:
        estimates = {letter: project_new_courses(basis, credits, letter) for letter in ("B+", "A")}
        if all(estimates.values()):
            names = ", ".join(_name(row.course) for row in next_courses)
            b_plus, a = estimates["B+"].gpa, estimates["A"].gpa
            facts.append(Fact(f"**Phương án môn mới.** Kỳ {term} dự kiến {credits} tín chỉ mới đủ dữ kiện ({names}). "
                              f"Nếu đăng ký và toàn bộ số tín chỉ đó đạt B+, GPA lên khoảng **{_number(b_plus, 3)}/4**. "
                              f"Nếu toàn A, khoảng **{_number(a, 3)}/4**.", "new_course_projection",
                              {"term": term, "new_credits": credits, "projection_B_plus": b_plus.quantize(Decimal(".001")),
                               "projection_A": a.quantize(Decimal(".001"))},
                              tuple(row.code for row in next_courses)))
            sources += [source for source in scale if source not in sources]
    else:
        missing.append("Cần xác nhận số tín chỉ mới sẽ đăng ký và mức điểm dự kiến để tính cụ thể phương án môn mới.")
    options = improvement_plan(grades)
    maximum = analysis.improvement_limit if analysis.improvement_limit is not None else 1 if analysis.priority else 2
    eligible = tuple(row for row in options.eligible if any(old.code == row.code for old in basis.courses))
    if maximum and eligible and (retake := _reference(RETAKE)) and a_scale and sources:
        candidate = eligible[0]
        chosen = eligible[:maximum]
        first = project_improvements(basis, (candidate,), "A")
        group = project_improvements(basis, chosen, "A")
        text = (f"**Phương án cải thiện.** Nếu chỉ chọn một môn, **{_name(candidate.course)}** ({academic_letter(candidate)}, "
                f"{candidate.credits} tín chỉ) có dư địa tăng GPA cao nhất trong nhóm đủ điều kiện. Nếu đạt A, GPA lên khoảng **{_number(first.gpa, 3)}/4**.")
        values = {"projection_one": first.gpa.quantize(Decimal(".001")), "official_score": candidate.score, "credits": candidate.credits,
                  "improved_courses": len(chosen)}
        if len(chosen) > 1:
            names = ", ".join(_name(row.course) for row in chosen[1:])
            text += (f" Nếu cải thiện thêm {names} và tất cả đạt A, GPA khoảng **{_number(group.gpa, 3)}/4**. "
                     "Các kịch bản được tính riêng với phương án môn mới.")
            values["projection_combined"] = group.gpa.quantize(Decimal(".001"))
        text += " Kiểm tra lớp mở và lịch các môn bắt buộc trước khi đăng ký cải thiện."
        option = Fact(text, "improvement_projection", values, tuple(row.code for row in chosen))
        if maximum == 1 and not analysis.priority:
            facts.insert(0, option)
        else:
            facts.append(option)
        sources += [source for source in [*retake, *a_scale] if source not in sources]
    elif maximum and not eligible:
        missing.append("Bảng điểm hiện chưa ghi nhận môn thuộc nhóm được cải thiện và có đủ dữ liệu tính GPA.")
    kinds = {fact.kind for fact in facts}
    observations = []
    if "new_course_projection" in kinds:
        observations.append(Observation("verify_registration_credits", "new_course_projection",
                                        "Khi có kết quả đăng ký, dùng số tín chỉ thực tế để cập nhật dự báo."))
        observations.append(Observation("monitor_component_marks", "new_course_projection",
                                        "Đặt mục tiêu điểm cho từng môn và theo dõi điểm thành phần sớm để điều chỉnh cách phân bổ thời gian."))
    if "improvement_projection" in kinds:
        observations.append(Observation("check_workload", "improvement_projection",
                                        "So sánh mức tăng GPA với khối lượng học thêm trước khi quyết định."))
    if "credit_progress" in kinds:
        observations.append(Observation("protect_required_courses", "credit_progress",
                                        "Nếu lịch bị trùng, giữ ưu tiên cho môn bắt buộc mở đường cho học phần của kỳ sau."))
    return AnalysisResult(tuple(facts), sources, term=term, missing=tuple(missing), calculated=True,
                          observations=tuple(observations))


def analyze(plan: Plan, live: list[LiveResult]) -> AnalysisResult:
    grades = _record(live, LiveTool.GRADES, Grades)
    if grades is None:
        return AnalysisResult((Fact("Cổng chưa cung cấp bảng điểm đã xác minh cho yêu cầu này."),))
    analysis = plan.analysis
    if analysis.subject == "course_groups":
        return _compare_groups(plan, grades, _record(live, LiveTool.CURRICULUM, Curriculum))
    if analysis.subject == "score_change":
        return _rank_attempts(plan, grades)
    if analysis.operation == "compare":
        return _year_analysis(plan, grades)
    if analysis.operation == "plan":
        return _strategy(plan, grades, _record(live, LiveTool.CURRICULUM, Curriculum), _record(live, LiveTool.GRADUATION, Graduation))
    return _gpa_lookup(plan, grades)
