"""Run the selected tools for one turn and emit actual progress events."""

from concurrent.futures import ThreadPoolExecutor
from collections.abc import Iterator
from dataclasses import replace
import re

from app.agent.academic_answer import HONORS, compose_academic_answer
from app.agent.analysis import analyze
from app.agent.agentic import AgentFailure, portal_turn
from app.agent.agentic_input import enabled as agentic_enabled, request_package
from app.agent.fixture_model import refine_fixture_plan, synthesize_analysis, synthesize_fixture
from app.agent.handbook import answer_handbook, search_student_handbook
from app.agent.live_data import LiveResult, read_live, reproject_live
from app.agent.page_context import answer_visible, visible_grade_cells
from app.agent.routing import Plan, fold, plan_question, requests_another_student
from app.agent.student_api import StudentAPI
from app.agent.understanding import analysis_request, interpret
from app.agent.synthesis import LocalEvidence, render_local
from app.deadline import phase_deadline
from app.rag.from_scratch.llm import configured_model
from app.rag.from_scratch.policy_sections import policy_scope
from app.schemas.agent import AgentRequest, AgentResponse, ConversationContext, HandbookTopic, LiveTool, PageSource
from app.schemas.chat import ChatResponse, ProcessingInfo


ISSUES = {
    "empty": "Cổng sinh viên chưa có dữ liệu cho mục này.",
    "unauthorized": "Quyền truy cập đã hết hạn. Hãy tải lại phiên cổng sinh viên.",
    "forbidden": "Phiên hiện tại chưa được cấp quyền đọc mục này.",
    "timeout": "Cổng sinh viên phản hồi quá thời hạn.",
    "unavailable": "Không thể lấy dữ liệu từ cổng sinh viên lúc này.",
    "invalid_data": "Cổng sinh viên trả về dữ liệu không đúng cấu trúc.",
}


def _course_label(name: str) -> str:
    return re.sub(r"[*\[\]\x60<>]", "", " ".join(name.split()))


def _recommend(
    question: str,
    plan: Plan,
    live: list[LiveResult],
    handbook: ChatResponse,
) -> str:
    grades = next((result for result in live if result.source.tool == LiveTool.GRADES), None)
    exams = next((result for result in live if result.source.tool == LiveTool.EXAMS), None)
    normalized = fold(question)
    if plan.topic == HandbookTopic.TUITION_POLICY:
        return ("### Đánh giá cá nhân\n\nCông nợ không chứng minh thuộc diện miễn hoặc giảm. "
                "Cần đối chiếu diện áp dụng, điều kiện kèm theo và hồ sơ minh chứng. API hiện tại chưa cung cấp đủ dữ kiện đó.")
    if grades and exams and re.search(r"uu tien|on tap", normalized):
        matches = [entry for entry in exams.exam_entries if entry.code in grades.grades_by_code]
        if matches:
            first = min(matches, key=lambda entry: (grades.grades_by_code[entry.code].score, entry.date, entry.start))
            return (
                f"### Gợi ý ôn tập\n\nƯu tiên **{_course_label(first.course)}** dựa trên điểm thấp nhất "
                "trong các môn sắp thi có điểm đối chiếu. Dành thêm thời gian cho các môn thi gần nhất."
            )
    if grades and grades.grades_by_code and "cai thien" in normalized:
        pending = [grade for grade in grades.grades_by_code.values() if not grade.passed]
        eligible = [grade for grade in grades.grades_by_code.values() if grade.passed and 4 <= grade.score < 7]
        lines = []
        if pending:
            retry = min(pending, key=lambda grade: (grade.score, grade.code))
            lines.append(f"Ưu tiên **{_course_label(retry.course)}** để xử lý học phần chưa đạt; đây là học lại.")
        if eligible:
            candidate = min(eligible, key=lambda grade: (grade.score, grade.code))
            lines.append(f"Có thể xem xét cải thiện **{_course_label(candidate.course)}**, môn đã đạt có điểm thấp trong nhóm D đến C+.")
        return "### Gợi ý học lại và cải thiện\n\n" + " ".join(
            lines or ["Dữ liệu hiện tại chưa ghi nhận học phần phù hợp để đề xuất."]
        )
    if not plan.handbook:
        return ""
    if not handbook.sources or any(item.source.status != "ok" for item in live):
        return "### Nhận định\n\nChưa đủ dữ liệu hoặc căn cứ sổ tay để kết luận cho trường hợp này."
    if plan.topic == HandbookTopic.SCHOLARSHIP:
        if plan.term:
            return ("### Nhận định\n\nĐối chiếu GPA và rèn luyện của đúng kỳ xét. "
                    "Cần xác minh điểm lần học thứ nhất, kết quả các học phần điều kiện và tình trạng kỷ luật trước khi kết luận.")
        return (
            "### Nhận định\n\nCổng đang cung cấp GPA tích lũy. Cần đối chiếu điểm của học kỳ xét, "
            "điểm rèn luyện cùng kỳ và tình trạng kỷ luật trước khi kết luận."
        )
    if plan.topic == HandbookTopic.GRADUATION:
        return ("### Nhận định\n\nĐối chiếu danh sách điều kiện còn thiếu do cổng cung cấp và căn cứ sổ tay. "
                "Kết luận công nhận tốt nghiệp cần xác nhận toàn bộ chuẩn đầu ra và trạng thái xét duyệt.")
    if grades and grades.analysis_fields.get("failed_courses"):
        return (
            "### Nhận định\n\nBảng điểm có học phần chưa đạt. Hãy đối chiếu các học phần này "
            "với điều kiện áp dụng trong kỳ xét trước khi kết luận."
        )
    if any(item.analysis_fields.get("remaining_credits", 0) > 0 for item in live):
        return "### Nhận định\n\nTiến độ trên cổng còn thiếu tín chỉ. Hãy đối chiếu thêm từng điều kiện trong sổ tay."
    return "### Nhận định\n\nHãy kiểm tra đủ các tiêu chí trong sổ tay và thông tin của kỳ xét trước khi kết luận."


def _status(plan: Plan, live: list[LiveResult], handbook: ChatResponse, has_page: bool = False) -> str:
    if not live:
        if has_page and plan.handbook and not handbook.sources:
            return "partial"
        return "ok" if handbook.sources or has_page else "insufficient_data"
    successful = sum(item.source.status == "ok" for item in live)
    if successful == len(live):
        return "partial" if plan.handbook and not handbook.sources else "ok"
    if successful or handbook.sources or has_page:
        return "partial"
    if all(item.source.status in {"forbidden", "unauthorized"} for item in live):
        return "forbidden"
    if all(item.source.status in {"empty", "forbidden", "unauthorized"} for item in live):
        return "insufficient_data"
    return "unavailable"


def run_turn(request: AgentRequest, api: StudentAPI) -> Iterator[dict | AgentResponse]:
    if not agentic_enabled() or requests_another_student(request.question):
        yield from _legacy_turn(request, api)
        return
    previous = request.context or ConversationContext()
    meaning = interpret(request.question, previous)
    # Scalar lookups and data classes that are outside the fixture grant stay local.
    frame = analysis_request(meaning, previous)
    compound = re.search(r"\b(?:vi sao|tai sao|so sanh|so voi|chenh lech|khac|thay doi|dong thoi)\b", fold(meaning.text))
    if (frame and ((frame.operation == "lookup" and not compound) or frame.subject == "course_groups")) or meaning.intent in {"schedule", "training"}:
        yield from _legacy_turn(request, api, permit_online=False)
        return
    package = request_package(request.question, previous, request.page_context, fixture=api.fixture_session)
    if not package:
        yield from _legacy_turn(request, api, permit_online=False)
        return
    yield {"type": "status", "stage": "routing"}
    try:
        yield from portal_turn(request, api, package)
        return
    except AgentFailure as error:
        reason, planned, cached = error.reason, error.planner, error.live
    for event in _legacy_turn(request, api, permit_online=False, cached=cached):
        if isinstance(event, AgentResponse) and reason != "local_data_required":
            event.processing = ProcessingInfo(planner_mode="gemini" if planned else "fallback", generation_mode="fallback",
                                              model=configured_model(), planner_fallback_reason=None if planned else reason,
                                              generation_fallback_reason=reason)
            event.mode = "fallback"
            event.fallback_reason = reason
        yield event


def _legacy_turn(request: AgentRequest, api: StudentAPI, *, permit_online: bool = True,
                 cached: dict[LiveTool, LiveResult] | None = None) -> Iterator[dict | AgentResponse]:
    previous = request.context or ConversationContext()
    if requests_another_student(request.question):
        yield AgentResponse(
            conversation_id=request.conversation_id, context=previous, query_type="live", status="forbidden",
            answer="Bạn chỉ có quyền truy xuất dữ liệu của tài khoản đang xác thực.",
        )
        return
    yield {"type": "status", "stage": "routing"}
    page = request.page_context
    plan = plan_question(request.question, previous, page) if permit_online else plan_question(request.question, previous, page, permit_model=False)
    if permit_online:
        plan = refine_fixture_plan(plan, api)
    elif LiveTool.GRADES in plan.tools and policy_scope(plan.query) == HONORS:
        plan = replace(plan, tools=tuple(dict.fromkeys((*plan.tools, LiveTool.CURRICULUM)))[:4], handbook=True,
                       topic=HandbookTopic.GRADUATION)
    if plan.clarification:
        yield AgentResponse(
            conversation_id=request.conversation_id, context=previous, query_type="knowledge",
            status="insufficient_data", answer=plan.clarification, processing=ProcessingInfo(),
        )
        return
    yield {"type": "status", "stage": "retrieving", "groups": list(plan.tools), "handbook": plan.handbook,
           "page": plan.page, "mode": plan.mode, "fallback_reason": plan.fallback_reason, "focus": plan.focus}
    live = []
    if plan.tools:
        def get(tool: LiveTool) -> LiveResult:
            return reproject_live(cached[tool], plan) if cached and tool in cached else read_live(api, tool, plan)

        with ThreadPoolExecutor(max_workers=len(plan.tools)) as pool:
            live = list(pool.map(get, plan.tools))
    if plan.analysis:
        yield {"type": "status", "stage": "analyzing"}
        result = analyze(plan, live)
        answer, processing = (synthesize_analysis(plan, result, live, api) if permit_online else
                              (result.text, ProcessingInfo(generation_mode="local")))
        context = plan.context()
        if result.term and 1 <= result.term <= 40:
            context.term = result.term
        context.sources = ["portal", *(["handbook"] if result.sources else []),
                           *(["calculation"] if result.calculated else [])]
        yield AgentResponse(
            conversation_id=request.conversation_id, query_type=plan.query_type,
            status=_status(plan, live, ChatResponse(answer=answer, sources=result.sources)),
            answer=answer, sources=result.sources, live_sources=[item.source for item in live],
            context=context, mode=plan.mode, fallback_reason=plan.fallback_reason, processing=processing,
        )
        return
    if live:
        try:
            academic = compose_academic_answer(plan, live)
        except OSError:
            academic = None
        if academic is not None:
            yield {"type": "status", "stage": "analyzing"}
            context = plan.context()
            context.term = academic.term or context.term
            if academic.course_code and re.fullmatch(r"[A-Z]{2,8}-?\d{2,6}[A-Z]?", academic.course_code):
                context.course_code = academic.course_code
            context.sources = ["portal", *(["handbook"] if academic.sources else []),
                               *(["calculation"] if academic.calculated else [])]
            evidence = LocalEvidence(
                question=request.question, intent=plan.intent or "academic",
                references=tuple(str(value) for value in (context.term, context.academic_year, context.course_code)
                                 if value is not None),
                policy=tuple(academic.sources),
                verified_facts=() if academic.calculated else (academic.text,),
                calculations=(academic.text,) if academic.calculated else (),
                assumptions=academic.assumptions, missing=academic.missing, next_steps=academic.next_steps,
                live_sources=tuple((item.source.tool, item.source.status) for item in live),
                metrics=academic.metrics,
            )
            answer = render_local(evidence)
            paragraph, processing = (synthesize_fixture(plan, academic, live, api) if permit_online else
                                     ("", ProcessingInfo(generation_mode="local")))
            if paragraph:
                answer = f"{paragraph}\n\n{answer}"
            yield AgentResponse(
                conversation_id=request.conversation_id, query_type=plan.query_type,
                status=_status(plan, live, ChatResponse(answer=academic.text, sources=academic.sources)),
                answer=answer, sources=academic.sources,
                live_sources=[item.source for item in live], context=context,
                mode=plan.mode, fallback_reason=plan.fallback_reason,
                processing=processing,
            )
            return
    policy_question = plan.query
    if plan.intent == "gpa_projection":
        policy_question = "Theo Điều 10, điểm chữ được quy đổi sang thang điểm 4 như thế nào?"
    elif plan.intent == "diploma":
        policy_question = "Điều 15 khoản 2 thời hạn cấp bằng tốt nghiệp sau khi đủ điều kiện và hoàn thành nghĩa vụ"
    if plan.topic and policy_scope(policy_question) is None and (plan.tools or plan.follow_up):
        hint = "học phí" if plan.topic == HandbookTopic.TUITION_POLICY else plan.topic.value
        policy_question = f"{request.question} — {hint}"
    handbook_deadline = phase_deadline(14.0)
    try:
        chunks = search_student_handbook(policy_question) if plan.handbook else []
    except (OSError, ValueError, RuntimeError):
        chunks = []
    yield {"type": "status", "stage": "analyzing"}
    handbook = (
        answer_handbook(policy_question, chunks, deadline=handbook_deadline,
                        permit_online=permit_online and not (plan.tools or plan.page))
        if plan.handbook else ChatResponse(answer="")
    )
    if plan.topic == HandbookTopic.GRADUATION and re.search(
        r"\b(?:xep (?:loai|hang)|tot nghiep loai)\b", fold(plan.query)
    ) and any(
        source.part == "2.1" and source.article == 15 and 3 in source.clauses for source in handbook.sources
    ):
        classification_question = "Quy định xếp loại học lực theo điểm trung bình tích lũy như thế nào?"
        classification = answer_handbook(
            classification_question, search_student_handbook(classification_question), deadline=handbook_deadline,
            permit_online=permit_online and not (plan.tools or plan.page),
        )
        if classification.sources:
            handbook.answer += f"\n\n{classification.answer}"
            handbook.sources.extend(classification.sources)
    sections = []
    page_source = None
    page_tables = []
    has_page = bool(plan.page and page and (page.tables or page.text))
    if plan.page and page:
        page_source = PageSource(**page.model_dump(exclude={"tables", "text", "filters"}))
        if LiveTool.GRADES in plan.tools and page.page == "grades":
            snapshot_note = f"Học kỳ {page.term} đang xem." if page.term else "Bộ lọc hiện tại chưa chọn một học kỳ."
            latest = next((result for result in live if result.source.tool == LiveTool.GRADES), None)
            if latest and latest.term_grades:
                latest_marks = {row.code: row.score for row in latest.term_grades}
                mismatches = sum(code in latest_marks and float(value) != latest_marks[code]
                                 for term, code, _, value in visible_grade_cells(page) if term == page.term)
                if mismatches:
                    snapshot_note += f" Có {mismatches} điểm hiển thị khác API mới nhất; phần nhận xét dùng dữ liệu API."
            sections.append("### Trang đang xem\n\n" + snapshot_note)
        else:
            description, page_tables = answer_visible(fold(request.question), page)
            sections.append("### Nội dung đang hiển thị\n\n" + description)
    if live:
        summaries = [
            f"- {item.source.label}: {ISSUES[item.source.status]}"
            if item.source.status != "ok" else f"- {item.summary or f'{item.source.label} có trong bảng bên dưới.'}"
            for item in live
        ]
        if len(live) == 1 and not handbook.answer and not sections and live[0].summary:
            sections.append(live[0].summary)
        else:
            sections.append("### Dữ liệu cổng sinh viên\n\n" + "\n".join(summaries))
    if handbook.answer:
        sections.append(f"### Sổ tay sinh viên\n\n{handbook.answer}" if live else handbook.answer)
    if live:
        advice = _recommend(plan.query, plan, live, handbook)
        if advice:
            sections.append(advice)
    processing = handbook.processing or ProcessingInfo()
    if plan.mode != "offline":
        processing.planner_mode = plan.mode
        processing.model = processing.model or configured_model()
        processing.planner_fallback_reason = plan.fallback_reason
    if live and processing.generation_mode == "none":
        processing.generation_mode = "local"
    context = plan.context()
    selected_term = next((item.selected_term for item in live if item.selected_term is not None), None)
    if selected_term is not None and 1 <= selected_term <= 40:
        context.term = selected_term
    if not context.course_code:
        context.course_code = next((item.referenced_course for item in live
                                    if item.referenced_course and re.fullmatch(
                                        r"[A-Z]{2,8}-?\d{2,6}[A-Z]?", item.referenced_course
                                    )), None)
    yield AgentResponse(
        conversation_id=request.conversation_id,
        query_type=plan.query_type, status=_status(plan, live, handbook, has_page),
        answer="\n\n".join(sections), sources=handbook.sources,
        live_sources=[item.source for item in live],
        tables=[item.table for item in live if item.table is not None],
        context=context, processing=processing,
        mode=plan.mode, fallback_reason=plan.fallback_reason, page_source=page_source, page_tables=page_tables,
    )
