"""Model interface for the opt-in, attested local Student Portal fixture."""

from dataclasses import replace
from decimal import Decimal
import json
import os
import re

from app.agent.academic_answer import AcademicAnswer
from app.agent.analysis import AnalysisResult
from app.agent.academic_reasoning import course_history, improvement_plan, official_courses, planning_courses, published_semesters
from app.agent.live_data import Curriculum, Grades, LiveResult
from app.agent.routing import Plan, use_agent_model
from app.agent.student_api import RESOURCES, StudentAPI
from app.agent.understanding import fold
from app.deadline import remaining_seconds
from app.rag.from_scratch.llm import GeminiFailure, _request_gemini, configured_model
from app.schemas.agent import LiveTool
from app.schemas.chat import ProcessingInfo


OBJECTIVES = {
    "course_history": "Đối chiếu các lần học, xác định khoản nợ môn đã xử lý và khoản còn lại.",
    "term_courses": "Phân biệt môn có điểm thành phần, có điểm tổng kết và chưa có điểm.",
    "improvement_options": "Giải thích cách dùng danh sách đủ điều kiện và tiêu chí ưu tiên khi cần nâng GPA.",
    "improvement": "Tư vấn chọn môn và tác động dự kiến của việc nâng điểm.",
    "grade_analysis": "Nhận xét xu hướng học tập, sức mạnh và vấn đề có ảnh hưởng nhất.",
    "grade_weakness": "Giải thích vì sao nên ưu tiên học phần được đánh dấu course_priority và đề xuất một bước tiếp theo.",
    "failure_scenario": "Phân tích giả định trượt thêm môn, giới hạn của dự báo và dữ kiện cần hỏi.",
    "scholarship": "Đánh giá kết quả của kỳ xét, phân biệt ngưỡng học tập với quyết định cấp học bổng.",
    "graduation": "Tư vấn tốt nghiệp theo mục tiêu đã chọn. Với mục tiêu GPA, phân tích khả năng từ dự báo và việc cải thiện. Với mục tiêu đúng hạn, ưu tiên môn còn thiếu và tiên quyết.",
    "study_plan": "Lập thứ tự ưu tiên học và ôn thi, chú ý môn chưa đạt, tiên quyết và kế hoạch đào tạo.",
    "gpa_projection": "Giải thích dự báo GPA có điều kiện và việc cần xác nhận.",
}

METRICS = frozenset({
    "earned_credits", "required_credits", "remaining_credits", "gpa_credits", "weighted_points", "new_credits",
    "cumulative_gpa", "target_gpa", "required_remaining_mean", "standard_terms", "projection_B", "projection_B+",
    "projection_A", "standalone_improvement_projection", "review_term", "term_gpa", "first_attempt_credits",
    "hypothetical_failed_courses", "projected_gpa", "course_credits", "course_grade_point",
    "projected_gpa_B+", "projected_gpa_A", "weighted_deficit",
})


def _enabled() -> bool:
    return use_agent_model() and os.getenv("UNIGUIDE_AGENT_LIVE_SYNTHESIS") == "1"


def _json(system: str, inputs: dict) -> dict:
    raw = _request_gemini(system, json.dumps(inputs, ensure_ascii=False, allow_nan=False), json_response=True)
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I)
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("unexpected response")
    return parsed


def refine_fixture_plan(plan: Plan, api: StudentAPI) -> Plan:
    if plan.analysis:
        return _refine_analysis(plan, api)
    if not _enabled() or not api.fixture_session or plan.intent not in OBJECTIVES or not plan.tools or plan.page:
        return plan
    available = {tool.value: tool for tool in plan.tools if RESOURCES[tool].scope in api.scopes}
    if len(available) != len(plan.tools):
        return plan
    goal = plan.assumptions.goal if plan.assumptions else None
    focus = ("on_time", "prerequisites", "next_term") if goal == "on_time" else {
        "graduation": ("gpa_target", "prerequisites", "credit_progress"),
        "study_plan": ("retakes", "exams", "next_term", "gpa_target"),
        "grade_analysis": ("trajectory", "retakes", "credit_progress"),
        "grade_weakness": ("retakes", "gpa_impact"),
    }.get(plan.intent, (plan.intent,))
    if len(focus) == 1:
        return plan
    minimum = set(available)
    try:
        selected = _json(
            'Lập kế hoạch theo mục tiêu và ngữ cảnh đã xác minh về loại câu hỏi. '
            'Chọn trọng tâm phù hợp nhất và sắp công cụ cần đọc trước. Bắt buộc giữ công cụ required. '
            'Trả JSON đúng dạng {"focus":"giá trị từ focus_options","tools":["giá trị từ available"]}.',
            {"objective": OBJECTIVES[plan.intent], "goal": goal, "follow_up": plan.follow_up,
             "term_reference": plan.term_reference, "focus_options": focus, "available": list(available),
             "required": sorted(minimum)},
        )
        tools = selected["tools"]
        if (set(selected) != {"focus", "tools"} or selected["focus"] not in focus or not isinstance(tools, list)
                or len(tools) != len(set(tools)) or not minimum <= set(tools) <= available.keys()):
            raise ValueError("unexpected plan")
        return replace(plan, tools=tuple(available[name] for name in tools), mode="gemini", focus=selected["focus"])
    except GeminiFailure as exc:
        return replace(plan, mode="fallback", fallback_reason=exc.reason)
    except (RuntimeError, ValueError, TypeError, KeyError):
        return replace(plan, mode="fallback", fallback_reason="invalid_response")


def _analysis_scope(plan: Plan) -> dict:
    return {"analysis": plan.analysis.model_dump(exclude_none=True), "follow_up": plan.follow_up,
            "term": plan.term, "term_reference": plan.term_reference, "academic_years": list(plan.academic_years),
            "academic_year": plan.academic_year, "academic_year_reference": plan.academic_year_reference,
            "semester_in_year": plan.semester_in_year,
            "target_gpa": plan.assumptions.target_gpa if plan.assumptions else None}


def _refine_analysis(plan: Plan, api: StudentAPI) -> Plan:
    if (not _enabled() or not api.fixture_session or plan.analysis.subject == "course_groups"
            or plan.analysis.operation == "lookup" or not all(RESOURCES[tool].scope in api.scopes for tool in plan.tools)):
        return plan
    operation = plan.analysis.operation
    focuses = ("graduation_progress",) if plan.analysis.priority else {
        "compare": ("gpa_and_credits", "gpa_and_passed_attempts"),
        "rank": ("gain_with_attempts",),
        "plan": ("new_courses_first", "single_course_tradeoff"),
    }[operation]
    permitted = {tool.value: tool for tool in plan.tools}
    try:
        draft = _json(
            'Lập kế hoạch truy xuất học vụ theo yêu cầu đã phân tích. Giữ đầy đủ phạm vi thời gian, thao tác, bộ lọc, '
            'mục tiêu và giới hạn. Chọn một trọng tâm từ focus_options và trả đúng danh sách công cụ cần lấy. '
            'Trả JSON gồm hai trường focus và tools, với công cụ chỉ thuộc allowed_tools.',
            {**_analysis_scope(plan), "focus_options": focuses, "allowed_tools": list(permitted)},
        )
        if (set(draft) != {"focus", "tools"} or draft["focus"] not in focuses or not isinstance(draft["tools"], list)
                or len(draft["tools"]) != len(permitted) or set(draft["tools"]) != permitted.keys()):
            raise ValueError("invalid tool plan")
        return replace(plan, tools=tuple(permitted[name] for name in draft["tools"]), focus=draft["focus"], mode="gemini")
    except GeminiFailure as exc:
        return replace(plan, mode="fallback", fallback_reason=exc.reason)
    except (RuntimeError, ValueError, TypeError, KeyError):
        return replace(plan, mode="fallback", fallback_reason="invalid_response")


def _verify_analysis_draft(draft: dict, result: AnalysisResult) -> str:
    chosen = draft.get("observations")
    options = {item.key for item in result.observations}
    if (set(draft) != {"observations"} or not isinstance(chosen, list) or not 1 <= len(chosen) <= 2
            or not all(isinstance(key, str) and key in options for key in chosen) or len(set(chosen)) != len(chosen)):
        return ""
    if result.facts[0].kind == "rank_result":
        chosen = chosen[:1]
    return result.render(tuple(chosen))


def synthesize_analysis(plan: Plan, result: AnalysisResult, live: list[LiveResult], api: StudentAPI) -> tuple[str, ProcessingInfo]:
    info = ProcessingInfo(generation_mode="local", planner_mode="rules" if plan.mode == "offline" else plan.mode,
                          planner_fallback_reason=plan.fallback_reason, model=configured_model() if plan.mode != "offline" else None)
    if (not _enabled() or plan.analysis.subject == "course_groups" or plan.analysis.operation == "lookup"
            or not api.verified_fixture(plan.tools) or not all(item.source.status == "ok" for item in live)
            or not all(fact.kind for fact in result.facts) or not result.observations or len(result.facts) > 8):
        return result.text, info
    names = {}
    evidence = {}
    for index, fact in enumerate(result.facts, 1):
        values = {key: float(value) if isinstance(value, Decimal) else value for key, value in fact.values.items() if value is not None}
        aliases = [names.setdefault(code, f"HP-{len(names) + 1:03d}") for code in fact.courses]
        evidence[f"F{index}"] = {"kind": fact.kind, **values, **({"courses": aliases} if aliases else {})}
    policy = {f"P{index}": "\n".join(source.evidence) for index, source in enumerate(result.sources[:10], 1)}
    info.model = configured_model()
    info.generation_mode = "fallback"
    if remaining_seconds() < 5:
        info.generation_fallback_reason = "deadline"
        return result.text, info
    try:
        draft = _json(
            'Đọc trọn yêu cầu và các kết quả đã xác minh. Chọn tối đa hai nhận xét hoặc bước thực hiện từ supported_observations '
            'để bổ sung vào câu trả lời. Ưu tiên nhận xét giúp hiểu kết quả hơn và bước phù hợp với giới hạn người học đặt ra. '
            'Khi xếp hạng, chọn một cách giải thích về phương pháp, luôn tránh ngụ ý nguyên nhân thay đổi điểm. '
            'Khi mục tiêu là đúng hạn, ưu tiên học phần bắt buộc và tiên quyết. '
            'Trả JSON duy nhất với trường observations là mảng một hoặc hai mã đã chọn.',
            {**_analysis_scope(plan), "focus": plan.focus, "verified": evidence, "handbook": policy,
             "missing_inputs": bool(result.missing), "supported_observations": [item.key for item in result.observations]},
        )
        if text := _verify_analysis_draft(draft, result):
            info.generation_mode = "gemini"
            return text, info
        info.generation_fallback_reason = "analysis_coverage"
    except GeminiFailure as exc:
        info.generation_fallback_reason = exc.reason
    except (RuntimeError, ValueError, TypeError, KeyError):
        info.generation_fallback_reason = "invalid_response"
    return result.text, info


class Evidence:
    def __init__(self) -> None:
        self.facts: dict[str, dict] = {}
        self.names: dict[str, str] = {}
        self._aliases: dict[str, str] = {}

    def alias(self, code: str, name: str = "") -> str:
        if code not in self._aliases:
            self._aliases[code] = f"HP-{len(self._aliases) + 1:03d}"
        alias = self._aliases[code]
        if name:
            self.names[alias] = re.sub(r"[*\[\]\x60<>]", "", " ".join(name.split()))
        return alias

    def add(self, kind: str, **values) -> None:
        self.facts[f"F{len(self.facts) + 1}"] = {"kind": kind, **{key: value for key, value in values.items() if value is not None}}


def fixture_evidence(plan: Plan, academic: AcademicAnswer, live: list[LiveResult]) -> Evidence:
    evidence = Evidence()
    grades = next((item.payload for item in live if isinstance(item.payload, Grades) and item.source.status == "ok"), None)
    curriculum = next((item.payload for item in live if isinstance(item.payload, Curriculum) and item.source.status == "ok"), None)
    metrics = {key: value for key, value in academic.metrics if key in METRICS and value is not None}
    if metrics:
        evidence.add("verified_calculation", **metrics)
    if not grades:
        return evidence
    if plan.intent not in {"term_courses", "scholarship"}:
        evidence.add("cumulative", gpa=grades.gpa, earned_credits=grades.earned_credits, current_term=grades.current_term)
    if plan.intent == "grade_analysis":
        for term in published_semesters(grades):
            evidence.add("published_term", term=term.number, gpa=term.gpa, earned_credits=term.earned_credits)
    if plan.intent in {"course_history", "grade_analysis", "grade_weakness", "failure_scenario", "graduation", "study_plan"}:
        history = course_history(grades)
        for status, rows in (("recovered", history.recovered), ("failed", history.failed), ("improved", history.improved)):
            for row in rows[:25]:
                evidence.add(status, course=evidence.alias(row.code, row.course), credits=row.credits,
                             term=row.term_number, official_score=row.score)
        evidence.add("history_status", unresolved=bool(history.failed), recovered=bool(history.recovered))
    if plan.intent == "grade_weakness" and (course := official_courses(grades).get(academic.course_code)):
        evidence.add("course_priority", course=evidence.alias(course.code, course.course), credits=course.credits,
                     official_score=course.score, grade_point=course.grade_point, passed=course.passed)
    if plan.intent in {"improvement_options", "improvement", "graduation", "study_plan"}:
        eligible = improvement_plan(grades).eligible
        if academic.course_code:
            course = official_courses(grades).get(academic.course_code)
            eligible = (course,) if course else ()
        for row in eligible[:25 if plan.intent == "improvement_options" else 3]:
            evidence.add("official_grade", course=evidence.alias(row.code, row.course), credits=row.credits,
                         official_score=row.score, grade_point=row.grade_point, passed=row.passed)
    if plan.intent in {"term_courses", "failure_scenario"}:
        term = next((row for row in grades.semesters if row.number == academic.term), None)
        if term:
            evidence.add("term", term=term.number, gpa=term.gpa, registered_credits=sum(row.credits for row in term.courses),
                         gpa_published=term.gpa is not None)
            if plan.intent == "term_courses":
                for row in term.courses[:35]:
                    parts = row.components
                    evidence.add("term_course", term=term.number, course=evidence.alias(row.code, row.course),
                                 credits=row.credits, official_score=row.score, attendance=parts.attendance if parts else None,
                                 midterm=parts.midterm if parts else None, final=parts.final if parts else None,
                                 official_published=row.score is not None)
    if plan.intent == "scholarship":
        evidence.add("review_status", term=academic.term, current_term=grades.current_term, award_confirmed=False)
    if plan.intent in {"graduation", "study_plan"} and curriculum:
        term = academic.term or (curriculum.current_term or grades.current_term or 1) + 1
        names = {row.code: row.course for row in curriculum.courses}
        for row in planning_courses(curriculum, term, grades)[:20]:
            evidence.add("curriculum_plan", course=evidence.alias(row.code, row.course), credits=row.credits,
                         term=row.planned_term or row.term_number, required=row.kind == "required" if row.kind else None,
                         unmet_prerequisites=[evidence.alias(code, names.get(code, "")) for code in row.unmet_prerequisites])
        for item in live:
            if item.source.tool == LiveTool.EXAMS:
                for exam in item.exam_entries[:3]:
                    evidence.add("exam", course=evidence.alias(exam.code, exam.course), date=exam.date.isoformat(),
                                 start=exam.start.strftime("%H:%M"))
    return evidence


TOKEN = re.compile(r"(?<!\w)\d+(?:[.,]\d+)?(?!\w)")
ALIAS = re.compile(r"\bHP-\d+\b")
INTERNAL_TERMS = re.compile(r"\b(?:[FP]\d+|HP|backend|course_priority|fixture)\b", re.I)
UNSAFE_ASSERTION = re.compile(r"\b(?:chac chan|dam bao|da duoc cap|se duoc cap|chac suat|da duoc duyet|"
                              r"du tieu chuan|dat dieu kien|du dieu kien (?:tot nghiep|nhan hoc bong)|"
                              r"duoc cong nhan tot nghiep)\b")


def _numbers(value: str) -> set[str]:
    return {token.replace(",", ".").lstrip("0") for token in TOKEN.findall(ALIAS.sub("", value))}


def _verified_draft(draft: dict, evidence: Evidence, policy: dict[str, str], intent: str) -> str:
    points = draft.get("points")
    if set(draft) != {"points"} or not isinstance(points, list) or not 1 <= len(points) <= 4:
        return ""
    allowed = {key: json.dumps(value, ensure_ascii=False) for key, value in evidence.facts.items()} | policy
    verified = []
    for item in points:
        if not isinstance(item, dict) or set(item) != {"text", "evidence"}:
            continue
        paragraph, refs = item["text"], item["evidence"]
        if (not isinstance(paragraph, str) or not 35 <= len(paragraph) <= 520 or re.search(r"[<>\[\]`\r\n]|https?://", paragraph)
                or UNSAFE_ASSERTION.search(fold(paragraph)) or not isinstance(refs, list) or not refs
                or not all(isinstance(ref, str) and ref in allowed for ref in refs)
                or not any(ref in evidence.facts for ref in refs)):
            continue
        support = " ".join(allowed[ref] for ref in refs)
        aliases = set(ALIAS.findall(paragraph))
        if aliases - evidence.names.keys() or aliases - set(ALIAS.findall(support)) or _numbers(paragraph) - _numbers(support):
            continue
        if INTERNAL_TERMS.search(ALIAS.sub("", paragraph)):
            continue
        cited_facts = [evidence.facts[ref] for ref in refs if ref in evidence.facts]
        normalized = fold(paragraph)
        if intent == "grade_weakness" and not any(fact["kind"] == "course_priority" and fact["course"] in aliases
                                                  for fact in cited_facts):
            continue
        if re.search(r"\b(?:da hoc lai|da cai thien|tung duoc hoc lai|da tra no|da nang diem)\b", normalized):
            proven = {fact.get("course") for fact in cited_facts if fact["kind"] in {"improved", "recovered"}}
            if aliases - proven or (not aliases and not proven):
                continue
        # Keep explicit quantitative facts in their local tables/calculations.
        # This also prevents transferring a supported score to another course.
        if _numbers(paragraph):
            continue
        verified.append(ALIAS.sub(lambda match: f"**{evidence.names[match[0]]}**", paragraph.strip()))
    return "\n\n".join(dict.fromkeys(verified))


def synthesize_fixture(plan: Plan, academic: AcademicAnswer, live: list[LiveResult], api: StudentAPI) -> tuple[str, ProcessingInfo]:
    info = ProcessingInfo(generation_mode="local", planner_mode="rules" if plan.mode == "offline" else plan.mode,
                          planner_fallback_reason=plan.fallback_reason, model=configured_model() if plan.mode != "offline" else None)
    if not _enabled() or plan.intent not in OBJECTIVES or plan.page or not api.verified_fixture(plan.tools):
        return "", info
    if any(item.source.status != "ok" for item in live):
        return "", info
    evidence = fixture_evidence(plan, academic, live)
    if not evidence.facts:
        return "", info
    policy = {f"P{index}": "\n".join(source.evidence) for index, source in enumerate(academic.sources[:12], 1)}
    info.model = configured_model()
    info.generation_mode = "fallback"
    if remaining_seconds() < 5:
        info.generation_fallback_reason = "deadline"
        return "", info
    try:
        draft = _json(
            'Bạn là cố vấn học vụ. Tự phân tích dữ kiện, nêu vì sao và đề xuất bước tiếp theo bằng tiếng Việt. '
            'Gọi người hỏi là bạn. Viết hai đoạn ngắn, mỗi đoạn ghi mã dữ kiện hỗ trợ. Dùng bí danh HP nguyên dạng '
            'khi nói về một học phần, dùng từ học phần khi nói chung. '
            'Chỉ gọi môn đã học lại hoặc đã cải thiện khi bản ghi là recovered hoặc improved. '
            'Không đánh đồng GPA với điều kiện được xét hoặc được cấp học bổng. '
            'Chỉ viết mã dữ kiện trong mảng evidence. Không nhắc tên trường dữ liệu hay thuật ngữ nội bộ trong text. '
            'Các số liệu và điều kiện chính xác có phần riêng nên trong phần này không viết số, ngày hay điểm chữ. '
            'Không thêm lịch, ngưỡng, lớp đăng ký, kết quả xét duyệt hoặc khẳng định ngoài dữ kiện. '
            'Khi dữ kiện chỉ là giả định, giữ điều kiện. Nếu thiếu dữ liệu, nêu rõ thông tin cần xác nhận. '
            'Trả JSON duy nhất theo dạng {"points":[{"text":"nhận định hoặc bước tiếp theo","evidence":["F1"]}]}.',
            {"objective": OBJECTIVES[plan.intent], "focus": plan.focus, "follow_up": plan.follow_up,
             "goal": plan.assumptions.goal if plan.assumptions else None, "verified": evidence.facts, "handbook": policy},
        )
        paragraph = _verified_draft(draft, evidence, policy, plan.intent)
        if paragraph:
            info.generation_mode = "gemini"
            return paragraph, info
        info.generation_fallback_reason = "unverified_draft"
    except GeminiFailure as exc:
        info.generation_fallback_reason = exc.reason
    except (RuntimeError, ValueError, TypeError, KeyError):
        info.generation_fallback_reason = "invalid_response"
    return "", info
