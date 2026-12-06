"""Read-only capabilities and verified evidence for the bounded UniMate agent."""

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.agent.academic_answer import _reference
from app.agent.academic_reasoning import (
    GRADE_POINTS, academic_letter, course_history, cumulative_basis, decimal, gpa_as_of, graduation_projection,
    improved_attempts, improvement_plan, period_performance, project_improvements, project_new_courses, published_semesters,
    retake_credit_share,
)
from app.agent.agentic_input import projected_question
from app.agent.handbook import search_student_handbook
from app.agent.live_data import Calendar, Curriculum, Grades, Graduation, LiveResult, read_live
from app.agent.routing import Plan
from app.agent.student_api import RESOURCES, StudentAPI
from app.rag.from_scratch.policy_sections import Scope
from app.schemas.agent import LiveTool
from app.schemas.chat import ChatSource


ToolName = Literal["handbook", "grades", "curriculum", "graduation", "exams", "period", "attempts", "credits", "forecast"]


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: ToolName
    query: Annotated[str, Field(min_length=2, max_length=150)] | None = None
    part: Literal["2.1", "2.3", "2.5", "2.6", "3"] | None = None
    article: Annotated[int, Field(ge=1, le=35)] | None = None
    clauses: list[Annotated[int, Field(ge=1, le=25)]] = Field(default_factory=list, max_length=5)
    mode: Literal["semester", "year", "cumulative", "retake", "improvement", "new", "target"] | None = None
    term: Annotated[int, Field(ge=1, le=40)] | None = None
    years: list[Annotated[int, Field(ge=1, le=20)]] = Field(default_factory=list, max_length=4)
    terms: list[Annotated[int, Field(ge=1, le=40)]] = Field(default_factory=list, max_length=5)
    relative: Literal["previous", "current", "next"] | None = None
    count: Annotated[int, Field(ge=1, le=5)] | None = None
    order: Literal["highest", "lowest"] | None = None
    credits: Annotated[int, Field(ge=1, le=180)] | None = None
    letter: Literal["A+", "A", "B+", "B", "C+", "C", "D+", "D", "F"] | None = None
    target: Annotated[float, Field(ge=0, le=4)] | None = None


PORTAL_TOOLS = {"grades": LiveTool.GRADES, "curriculum": LiveTool.CURRICULUM,
                "graduation": LiveTool.GRADUATION, "exams": LiveTool.EXAMS}
PROPERTIES = {
    "handbook": "query or part+article+clauses | K67 passages and citation IDs. Multiple distinct sections allowed.",
    "grades": "no args | current cumulative GPA, term summaries, credits and aggregate history, read once each turn.",
    "curriculum": "no args | total program credits, planned next-term course aliases, required status and prerequisites.",
    "graduation": "no args | program credits, standard duration and overdue course count.",
    "exams": "no args | upcoming exam times and course aliases.",
    "period": "mode semester/year/cumulative, years or terms or term or relative | scoped GPA, credits and pass counts. Requires grades.",
    "attempts": "mode retake (previously failed) or improvement (earlier passing grade), count, order | attempt score gains. Requires grades.",
    "credits": "mode retake | distinct retake credits and share of total program credits. Requires grades and curriculum or graduation.",
    "forecast": "mode new (credits and letter), improvement (count and letter), or target (target) | GPA scenarios. Requires grades. New can infer credits from curriculum. Target needs curriculum or graduation.",
}
ALLOWED_ARGS = {
    "handbook": {"query", "part", "article", "clauses"},
    "period": {"mode", "term", "terms", "years", "relative"}, "attempts": {"mode", "count", "order"},
    "credits": {"mode"}, "forecast": {"mode", "target", "credits", "letter", "count"},
}


def available_tools(api: StudentAPI | None) -> dict[str, str]:
    if not api:
        return {"handbook": PROPERTIES["handbook"]}
    allowed = {name for name, tool in PORTAL_TOOLS.items() if RESOURCES[tool].scope in api.scopes}
    if "grades" in allowed:
        allowed.update(("period", "attempts", "forecast", "credits"))
    return {name: description for name, description in PROPERTIES.items() if name == "handbook" or name in allowed}


@dataclass(frozen=True)
class Evidence:
    id: str
    tool: str
    values: dict
    source: ChatSource | None = None


def _safe_values(values: dict) -> dict:
    return {key: round(float(value), 4) if isinstance(value, Decimal) else value for key, value in values.items() if value is not None}


class ToolExecutor:
    """Caches only within one turn. The next request always re-reads the Portal."""

    def __init__(self, api: StudentAPI | None, *, reference: str | None = None):
        self.api = api
        self.tools = available_tools(api)
        self.live: dict[str, LiveResult] = {}
        self.aliases: dict[str, tuple[str, str]] = {}
        self.items: list[Evidence] = []
        self.calls: set[str] = set()
        self.calculations: set[tuple[str, tuple[str, ...]]] = set()
        self.provenance_lost = False
        self.reference = reference

    def alias(self, code: str, name: str) -> str:
        if code not in self.aliases:
            self.aliases[code] = (f"HP-{len(self.aliases) + 1:03d}", name)
        return self.aliases[code][0]

    def add(self, name: str, values: dict, source: ChatSource | None = None) -> None:
        if len(self.items) < 38:
            self.items.append(Evidence(f"E{len(self.items) + 1}", name, _safe_values(values), source))

    def notice(self, tool: str, *missing: str) -> None:
        self.add(tool, {"status": "missing", "need": list(missing)})

    def _resource(self, call: ToolCall) -> tuple[ToolCall, LiveResult]:
        tool = PORTAL_TOOLS[call.name]
        result = read_live(self.api, tool, Plan((), False, None, grade_summary_only=True))
        return call, result

    def execute(self, proposed: Iterable[ToolCall], *, budget: int) -> int:
        calls = []
        seen = set()
        for call in proposed:
            key = call.model_dump_json(exclude_defaults=True)
            params = call.model_dump(exclude_defaults=True, exclude_none=True).keys()
            if (call.name not in self.tools or params - {"name"} - ALLOWED_ARGS.get(call.name, set())
                    or key in seen or len(calls) >= budget):
                continue
            if call.name in PORTAL_TOOLS or call.name == "handbook":
                if key in self.calls:
                    continue
                self.calls.add(key)
            seen.add(key)
            calls.append((key, call))
        reads = [call for _, call in calls if call.name in PORTAL_TOOLS]
        # Every academic computation authorizes reading its grade inputs. Add
        # that declared dependency once, within the same tool budget.
        if (any(call.name in {"period", "attempts", "credits", "forecast"} for _, call in calls)
                and "grades" in self.tools and "grades" not in self.live and not any(call.name == "grades" for call in reads)
                and len(calls) < budget):
            dependency = ToolCall(name="grades")
            self.calls.add(dependency.model_dump_json(exclude_defaults=True))
            reads.append(dependency)
        count = len(reads)
        if reads:
            with ThreadPoolExecutor(max_workers=min(4, len(reads))) as pool:
                for call, result in pool.map(self._resource, reads):
                    self.live[call.name] = result
                    if result.payload is not None and not self.api.verified_fixture((PORTAL_TOOLS[call.name],)):
                        self.provenance_lost = True
                    elif result.source.status == "ok":
                        self._record(call.name, result.payload)
                    else:
                        self.notice(call.name, result.source.status)
        if not self.provenance_lost:
            for key, call in calls:
                if call.name not in PORTAL_TOOLS:
                    available = tuple(sorted(name for name in self.live if self._get(name) is not None))
                    signature = (key, available)
                    if call.name != "handbook" and signature in self.calculations:
                        continue
                    self.calculations.add(signature)
                    self.calls.add(key)
                    self._calculate(call)
                    count += 1
            if any(call.name == "period" for _, call in calls):
                self._compare_periods()
        return count

    def _record(self, name: str, record) -> None:
        if isinstance(record, Grades):
            history = course_history(record)
            self.add(name, {"current_term": record.current_term, "gpa": record.gpa, "earned_credits": record.earned_credits,
                            "gpa_credits": record.gpa_credits, "recovered_courses": len(history.recovered),
                            "unresolved_courses": len(history.failed), "improved_courses": len(history.improved)})
            published = published_semesters(record)
            for semester in published[-8:]:
                self.add(name, {"term": semester.number, "gpa": semester.gpa, "earned_credits": semester.earned_credits,
                                "cumulative_gpa": semester.cumulative_gpa})
            if len(published) >= 2:
                start, end = published[0], published[-1]
                self.add(name, {"first_term": start.number, "last_term": end.number, "first_gpa": start.gpa,
                                "last_gpa": end.gpa, "gpa_change": decimal(end.gpa) - decimal(start.gpa)})
            if self.reference:
                candidates = [row for row in record.courses if row.code == self.reference]
                if candidates:
                    row = max(candidates, key=lambda item: item.score)
                    self.add(name, {"course": self.alias(row.code, row.course), "referenced": True, "official_score": row.score,
                                    "credits": row.credits, "passed": row.passed, "term": row.term_number})
        elif isinstance(record, Graduation):
            self.add(name, {"required_credits": record.required_credits, "earned_credits": record.earned_credits,
                            "remaining_credits": max(0, record.required_credits - record.earned_credits),
                            "standard_terms": record.standard_terms, "current_term": record.current_term,
                            "overdue_required_count": len(record.overdue_required)})
        elif isinstance(record, Curriculum):
            self.add(name, {"required_credits": record.required_credits, "current_term": record.current_term})
            current = record.current_term or 0
            relevant = [row for row in record.courses if row.progress != "passed" and
                        (row.planned_term or row.term_number) <= current + 1]
            for row in relevant[:16]:
                self.add(name, {"course": self.alias(row.code, row.course), "credits": row.credits,
                                "term": row.planned_term or row.term_number,
                                "in_progress": row.progress == "in_progress", "blocked": bool(row.unmet_prerequisites)})
        elif isinstance(record, Calendar):
            for row in sorted(record.entries, key=lambda entry: (entry.date, entry.start))[:6]:
                self.add(name, {"course": self.alias(row.code, row.course), "date": row.date.isoformat(), "start": row.start.strftime("%H:%M")})

    def _get(self, name: str):
        return self.live[name].payload if name in self.live and self.live[name].source.status == "ok" else None

    def _calculate(self, call: ToolCall) -> None:
        if call.name == "handbook":
            self._handbook(call)
            return
        grades = self._get("grades")
        if not isinstance(grades, Grades):
            self.notice(call.name, "grades")
            return
        if call.name == "period":
            self._period(call, grades)
        elif call.name == "attempts":
            prior_failure = call.mode != "improvement"
            changes = improved_attempts(grades, prior_failure=prior_failure, prior_pass=not prior_failure)
            changes.sort(key=lambda row: (row.gain if call.order == "lowest" else -row.gain, row.initial.code))
            if not changes:
                self.notice(call.name, "comparable_attempts")
            for index, row in enumerate(changes[:call.count or 3], 1):
                self.add(call.name, {"rank": index, "course": self.alias(row.initial.code, row.initial.course),
                                     "first_term": row.initial.term_number, "last_term": row.official.term_number,
                                     "first_score": row.initial.score, "last_score": row.official.score, "gain": row.gain,
                                     "passed": row.official.passed, "previously_failed": prior_failure})
        elif call.name == "credits":
            history = course_history(grades)
            courses = history.failed + history.recovered
            self.add(call.name, {"retake_courses": len(courses), "retake_credits": sum(row.credits for row in courses),
                                 "unresolved_courses": len(history.failed)})
            program = self._get("curriculum") or self._get("graduation")
            if not program or not program.required_credits:
                self.notice(call.name, "curriculum_or_graduation")
            elif share := retake_credit_share(grades, program.required_credits):
                _, credits, percentage = share
                values = {"retake_credits": credits, "program_credits": program.required_credits,
                          "retake_percent": percentage}
                self.add(call.name, values)
        elif call.name == "forecast":
            self._forecast(call, grades)

    def _period(self, call: ToolCall, grades: Grades) -> None:
        terms = list(dict.fromkeys(call.terms + ([call.term] if call.term else [])))
        if call.relative and grades.current_term:
            terms.append(grades.current_term + {"previous": -1, "current": 0, "next": 1}[call.relative])
        if call.mode == "cumulative":
            found = False
            for term in dict.fromkeys(terms + [year * 2 for year in call.years]):
                if value := gpa_as_of(grades, term):
                    self.add(call.name, {"term": term, "cumulative_gpa": value[0], "recalculated": value[1]})
                    found = True
            if not found:
                self.notice(call.name, "historical_cumulative_gpa")
            return
        periods = [(year, (2 * year - 1, 2 * year)) for year in dict.fromkeys(call.years)] if call.mode == "year" else [(None, (term,)) for term in terms]
        measures = []
        for year, numbers in periods:
            data = period_performance(grades, numbers)
            term = next((row for row in grades.semesters if row.number == numbers[0]), None) if not year else None
            gpa = decimal(term.gpa) if term and term.gpa is not None else data.gpa
            if gpa is not None:
                measures.append(gpa)
                self.add(call.name, {"year": year, "term": numbers[0] if not year else None,
                                     "gpa": gpa, "earned_credits": data.earned_credits,
                                     "graded_terms": data.graded_terms, "attempts": data.attempted, "passes": data.passed})
        if not periods or len(measures) < len(periods):
            self.notice(call.name, "period_results")

    def _compare_periods(self) -> None:
        for unit in ("year", "term"):
            periods = {item.values[unit]: item.values for item in self.items if item.tool == "period" and
                       unit in item.values and "gpa" in item.values}
            if len(periods) < 2:
                continue
            first, last = min(periods), max(periods)
            a, b = periods[first], periods[last]
            metrics = {f"first_{unit}": first, f"last_{unit}": last, "gpa_change": decimal(b["gpa"]) - decimal(a["gpa"])}
            for key in ("earned_credits", "passes", "attempts"):
                if a.get(key) is not None and b.get(key) is not None:
                    metrics[f"{key}_change"] = b[key] - a[key]
            if not any(item.tool == "period" and item.values == _safe_values(metrics) for item in self.items):
                self.add("period", metrics)

    def _forecast(self, call: ToolCall, grades: Grades) -> None:
        basis = cumulative_basis(grades)
        if not basis:
            self.notice(call.name, "verified_gpa_basis")
            return
        if call.mode == "target":
            graduation = self._get("graduation")
            curriculum = self._get("curriculum")
            if not graduation and curriculum:
                graduation = Graduation(required_credits=curriculum.required_credits, earned_credits=grades.earned_credits)
            if call.target is None or not graduation:
                self.notice(call.name, "target_and_program_credits")
                return
            result = graduation_projection(graduation, decimal(call.target), basis)
            self.add(call.name, {"target_gpa": result.target, "remaining_credits": result.remaining,
                                 "average_required": result.required_mean})
        elif call.mode == "improvement" and call.letter:
            grades_in_basis = {row.code for row in basis.courses}
            rows = tuple(row for row in improvement_plan(grades).eligible if row.code in grades_in_basis)[:call.count or 1]
            if (projection := project_improvements(basis, rows, call.letter)) is None:
                self.notice(call.name, "eligible_improvement_courses")
                return
            for row in rows:
                self.add(call.name, {"course": self.alias(row.code, row.course), "credits": row.credits,
                                     "official_score": row.score, "current_letter": academic_letter(row)})
            self.add(call.name, {"scenario": "improvement", "count": len(rows), "assumed_letter": call.letter,
                                 "projected_gpa": projection.gpa, "basis_credits": projection.credits, "cumulative_gpa": basis.gpa})
        elif call.mode == "new" and call.letter:
            credits = call.credits
            curriculum = self._get("curriculum")
            if not credits and curriculum and curriculum.current_term:
                attempted = {row.code for row in grades.courses} | {
                    row.code for term in grades.semesters if term.number <= curriculum.current_term for row in term.courses}
                credits = sum(row.credits for row in curriculum.courses if row.code not in attempted and not row.unmet_prerequisites
                              and (row.planned_term or row.term_number) == curriculum.current_term + 1)
            if not credits or (projection := project_new_courses(basis, credits, call.letter)) is None:
                self.notice(call.name, "new_credits_and_grade")
                return
            self.add(call.name, {"scenario": "new", "new_credits": credits, "assumed_letter": call.letter,
                                 "projected_gpa": projection.gpa, "basis_credits": projection.credits, "cumulative_gpa": basis.gpa})
        else:
            self.notice(call.name, "scenario_arguments")

    def _handbook(self, call: ToolCall) -> None:
        sources = []
        if call.part and call.clauses:
            sources = _reference(Scope(call.part, call.article, frozenset(call.clauses)))
        elif call.query and projected_question(call.query):
            for row in search_student_handbook(call.query)[:3]:
                source = {key: row.get(key) for key in ("part", "chapter", "article", "part_title", "chapter_title",
                                                          "article_title", "page_start", "page_end")}
                sources.append(ChatSource(**source, clauses=row.get("clauses") or [], evidence=[row["text"]]))
        if not sources:
            self.notice(call.name, "verified_handbook_section")
        for source in sources[:3]:
            if sum(map(len, source.evidence)) <= 3200:
                self.add(call.name, {"part": source.part, "article": source.article, "clauses": source.clauses,
                                     "page": source.page_start, "passages": source.evidence}, source)
