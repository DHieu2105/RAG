"""Run the selected tools for one turn and emit actual progress events."""

from concurrent.futures import ThreadPoolExecutor
from collections.abc import Iterator
import re

from app.agent.user_action import explanation, split_requests, current_request
from app.agent.agentic import AgentFailure, portal_turn
from app.agent.agentic_input import enabled as agentic_enabled, request_package
from app.agent.conversation import (
    OUT_OF_SCOPE_ANSWER,
    conversational_llm_reply,
    get_conversation_history,
    needs_conversational_llm,
    record_conversation_turn,
    resolve_with_gemini_context,
    strip_greeting_prefix,
)
from app.agent.handbook import answer_handbook, search_student_handbook
from app.agent.academic_analysis import SCENARIO_POLICY_QUERY, analyze
from app.agent.data_lookup import execute_lookup
from app.agent.live_data import LiveResult, read_live, reproject_live
from app.agent.page_context import answer_visible, visible_grade_cells
from app.agent.routing import Plan, fold, plan_question, requests_another_student
from app.agent.student_api import StudentAPI
from app.agent.understanding import analysis_request, interpret, rewrite
from app.deadline import phase_deadline
from app.rag.from_scratch.llm import configured_model
from app.rag.from_scratch.pipeline import NO_RELEVANT_DOCUMENT_ANSWER
from app.rag.from_scratch.policy_sections import policy_scope
from app.rag.from_scratch.query_understanding import is_personal_record_lookup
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
        if not handbook.sources or grades.source.status != "ok":
            return "### Nhận định\n\nChưa đủ dữ liệu hoặc căn cứ sổ tay để đề xuất học lại hoặc học cải thiện."
        pending = [grade for grade in grades.grades_by_code.values() if not grade.passed]
        passed = [grade for grade in grades.grades_by_code.values() if grade.passed]
        lines = []
        if pending:
            retry = min(pending, key=lambda grade: (grade.score, grade.code))
            lines.append(f"Ưu tiên **{_course_label(retry.course)}** để xử lý học phần chưa đạt; đây là học lại.")
        if passed:
            candidate = min(passed, key=lambda grade: (grade.score, grade.code))
            lines.append(f"Trong các môn đã đạt, **{_course_label(candidate.course)}** có điểm thấp nhất "
                         f"(**{candidate.score:g}/10**). Cần đối chiếu điều kiện học cải thiện trong sổ tay "
                         "và lịch mở lớp trước khi đăng ký.")
        return "### Gợi ý học lại và cải thiện\n\n" + " ".join(
            lines or ["Dữ liệu hiện tại chưa ghi nhận học phần phù hợp để đề xuất."]
        )
    if not plan.handbook:
        return ""
    if not handbook.sources or any(item.source.status != "ok" for item in live):
        return "### Nhận định\n\nChưa đủ dữ liệu hoặc căn cứ sổ tay để kết luận cho trường hợp này."
    # Eligibility advice is rendered from validated facts. Free-form model
    # text (including a conclusion without digits) is not evidence of approval.
    if plan.topic == HandbookTopic.SCHOLARSHIP:
        training_res = next((item for item in live if item.source.tool == LiveTool.TRAINING), None)
        training_note = ""
        if training_res and training_res.summary:
            m = re.search(r"(\d+(?:[.,]\d+)?)\s*/\s*100", training_res.summary)
            if m:
                sc = float(m.group(1).replace(",", "."))
                rank = "Xuất sắc" if sc >= 90 else ("Tốt" if sc >= 80 else ("Khá" if sc >= 70 else "Chưa đạt mức Khá"))
                ok_str = "Đạt yêu cầu rèn luyện (từ Khá trở lên)" if sc >= 70 else "Chưa đạt ngưỡng Khá (tối thiểu 70/100)"
                training_note = f"- **Điểm rèn luyện:** {sc:g}/100 (xếp loại **{rank}** — {ok_str}).\n"
        gpa_note = "- **GPA:** Cổng hiện cung cấp GPA tích lũy (chưa đủ dữ kiện ĐTBCHK riêng của đúng kỳ xét).\n" if not plan.term else "- **GPA:** Đã đối chiếu kỳ xét.\n"
        return (
            "### Kết luận điều kiện xét học bổng\n\n"
            + training_note
            + gpa_note
            + "- **Kết luận:** **Chưa đủ dữ kiện để khẳng định đủ điều kiện chính thức**, vì Cổng sinh viên chưa cung cấp đủ: "
            "(1) Điểm trung bình chung học kỳ (thang 4) của đúng kỳ xét, "
            "(2) Số tín chỉ đăng ký lần thứ nhất (từ 15 tín chỉ trở lên, không tính ngoại ngữ tăng cường), "
            "(3) Điểm từng học phần lần thứ nhất / GDTC / GDQP (từ 5,0/10 trở lên), và "
            "(4) Trạng thái không bị kỷ luật từ Khiển trách trở lên."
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
    from app.agent.answer_contract import finalize_response
    for event in _run_turn(request, api):
        if isinstance(event, AgentResponse):
            event = finalize_response(request.question, event)
        yield event


def _run_turn(request: AgentRequest, api: StudentAPI) -> Iterator[dict | AgentResponse]:
    if not requests_another_student(request.question):
        request = request.model_copy(update={"question": current_request(request.question)})
    previous = request.context or ConversationContext()
    anchor = previous.model_copy(deep=True, update={"intent": None, "tools": [], "analysis": None, "lookup": None, "comparison": None, "assumptions": None})
    parts = split_requests(request.question)
    if len(parts) > 1 and not requests_another_student(request.question):
        results = []
        current_context = previous
        for part in parts:
            result = None
            try:
                for event in run_turn(request.model_copy(update={"question": part, "context": current_context}), api):
                    if isinstance(event, AgentResponse):
                        result = event
                        if event.status in {"ok", "partial"}:
                            current_context = event.context
                    else:
                        yield event
            except Exception:
                pass
            results.append(result or AgentResponse(conversation_id=request.conversation_id,
                query_type="knowledge", status="unavailable", answer="Chưa thể xác minh phần này lúc này."))
        yield AgentResponse(conversation_id=request.conversation_id, query_type="hybrid",
            status="ok" if all(r.status == "ok" for r in results) else "partial",
            answer="\n\n".join(f"**{part}**\n{r.answer or 'Chưa đủ thông tin để trả lời phần này.'}" for part, r in zip(parts, results)),
            sources=[s for r in results for s in r.sources],
            live_sources=[s for r in results for s in r.live_sources],
            tables=[t for r in results for t in r.tables], context=current_context)
        return
    if not requests_another_student(request.question) and (answer := explanation(request.question)):
        yield AgentResponse(conversation_id=request.conversation_id, context=anchor,
                            query_type="knowledge", status="ok", answer=answer, mode="offline")
        return
    if not agentic_enabled() or requests_another_student(request.question):
        yield from _legacy_turn(request, api)
        return
    previous = request.context or ConversationContext()
    meaning = interpret(request.question, previous)
    quick_plan = plan_question(request.question, previous, request.page_context, permit_model=False)
    if quick_plan.clarification:
        yield from _legacy_turn(request, api, permit_online=True)
        return
    if quick_plan.handbook and not quick_plan.tools and not quick_plan.page and not quick_plan.analysis:
        yield from _legacy_turn(request, api, permit_online=True)
        return
    # Scalar lookups and data classes that are outside the fixture grant stay local.
    frame = analysis_request(meaning, previous)
    compound = re.search(r"\b(?:vi sao|tai sao|so sanh|so voi|chenh lech|khac|thay doi|dong thoi)\b", fold(meaning.text))
    if (frame and ((frame.operation == "lookup" and not compound) or frame.subject == "course_groups")) or meaning.intent in {"schedule", "training"}:
        yield from _legacy_turn(request, api, permit_online=False)
        return
    package = request_package(request.question, previous, request.page_context, fixture=api.fixture_session)
    if not package:
        yield from _legacy_turn(request, api, permit_online=True)
        return
    yield {"type": "status", "stage": "routing"}
    try:
        yield from portal_turn(request, api, package)
        return
    except AgentFailure as error:
        reason, planned, cached = error.reason, error.planner, error.live
    for event in _legacy_turn(request, api, permit_online=(reason == "local_data_required"), cached=cached):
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
    raw_question = request.question
    conversation_id = str(request.conversation_id)
    history = get_conversation_history(conversation_id, [m.model_dump() for m in request.history])

    def _finish(response: AgentResponse) -> AgentResponse:
        record_conversation_turn(conversation_id, raw_question, response.answer)
        return response

    if needs_conversational_llm(raw_question, history):
        answer, gen_mode = conversational_llm_reply(raw_question, history, portal=True)
        yield _finish(AgentResponse(
            conversation_id=request.conversation_id, context=previous, query_type="knowledge",
            status="ok", answer=answer, mode="gemini" if gen_mode == "gemini" else "offline",
            processing=ProcessingInfo(
                planner_mode="gemini" if gen_mode == "gemini" else "rules",
                generation_mode=gen_mode,
                model=configured_model() if gen_mode == "gemini" else None,
            ),
        ))
        return
    cleaned = strip_greeting_prefix(raw_question)
    if cleaned and cleaned != raw_question:
        request = request.model_copy(update={"question": cleaned})
    if requests_another_student(request.question):
        yield _finish(AgentResponse(
            conversation_id=request.conversation_id, context=previous, query_type="live", status="forbidden",
            answer="Bạn chỉ có quyền truy xuất dữ liệu của tài khoản đang xác thực.",
        ))
        return
    yield {"type": "status", "stage": "routing"}
    page = request.page_context
    from app.agent.web_context import clarify_handbook_question, resolve_handbook_question
    if not (history and permit_online) and (clarification := clarify_handbook_question(request.question, history)):
        yield _finish(AgentResponse(conversation_id=request.conversation_id, query_type="knowledge",
                                   status="insufficient_data", answer=clarification, context=previous))
        return
    resolved = resolve_handbook_question(request.question, history)
    request = request.model_copy(update={"question": resolved})
    plan = plan_question(request.question, previous, page, permit_model=permit_online)
    if permit_online and not plan.tools and not plan.conversational and (history or previous.tools or previous.handbook_topic):
        q_meaning = interpret(request.question, previous)
        if plan.clarification or q_meaning.follow_up or (not policy_scope(request.question) and len(fold(request.question).split()) <= 7):
            ctx_summary = f"tools={[t.value for t in previous.tools]}, handbook_topic={previous.handbook_topic}, term={previous.term}"
            resolved_ctx = resolve_with_gemini_context(raw_question, history, ctx_summary)
            if resolved_ctx:
                action, payload = resolved_ctx
                if action == "direct":
                    yield _finish(AgentResponse(
                        conversation_id=request.conversation_id, context=previous, query_type="knowledge",
                        status="ok", answer=payload, mode="gemini",
                        processing=ProcessingInfo(planner_mode="gemini", generation_mode="gemini", model=configured_model()),
                    ))
                    return
                if action == "rewrite":
                    request = request.model_copy(update={"question": payload})
                    plan = plan_question(request.question, previous, page, permit_model=permit_online)
    if plan.conversational:
        answer, gen_mode = conversational_llm_reply(raw_question, history, portal=True)
        yield _finish(AgentResponse(
            conversation_id=request.conversation_id, context=previous, query_type="knowledge",
            status="ok", answer=answer, mode="gemini" if gen_mode == "gemini" else "offline",
            processing=ProcessingInfo(
                planner_mode="gemini",
                generation_mode=gen_mode,
                model=configured_model() if gen_mode == "gemini" else None,
            ),
        ))
        return
    if clarification := plan.lookup_error or plan.clarification:
        yield _finish(AgentResponse(conversation_id=request.conversation_id, query_type="live", status="insufficient_data",
                                    answer=clarification, context=previous))
        return
    if not plan.tools and not plan.page and not policy_scope(request.question) and is_personal_record_lookup(request.question):
        yield _finish(AgentResponse(conversation_id=request.conversation_id, query_type="live", status="insufficient_data",
                                    answer="Mình chưa xác định đủ mục dữ liệu hoặc điều kiện bạn muốn tra cứu. Hãy nêu trường thông tin, mã môn, học kỳ hoặc khoảng ngày; dữ liệu cá nhân cần được đọc từ cổng của phiên hiện tại.",
                                    context=ConversationContext()))
        return
    yield {"type": "status", "stage": "retrieving", "groups": list(plan.tools), "handbook": plan.handbook,
           "page": plan.page, "mode": plan.mode, "fallback_reason": plan.fallback_reason}
    live = []
    if plan.tools:
        def get(tool: LiveTool) -> LiveResult:
            return reproject_live(cached[tool], plan) if cached and tool in cached else read_live(api, tool, plan)

        with ThreadPoolExecutor(max_workers=len(plan.tools)) as pool:
            live = list(pool.map(get, plan.tools))
    if plan.lookups:
        yield {"type": "status", "stage": "analyzing"}
        outcomes = [execute_lookup(query, live, plan.term) for query in plan.lookups]
        base = _status(plan, live, ChatResponse(answer=""))
        if base == "ok":
            statuses = [o.status for o in outcomes]
            status = "ok" if all(s == "ok" for s in statuses) else "insufficient_data" if all(s == "insufficient_data" for s in statuses) else "partial"
        else:
            status = base
        answers = [o.answer for o in outcomes]
        answers.extend(f"{item.source.label}: {ISSUES[item.source.status]}" for item in live if item.source.status != "ok")
        context = plan.context()
        if len(outcomes) == 1 and outcomes[0].context:
            context.lookup = outcomes[0].context
        yield _finish(AgentResponse(
            conversation_id=request.conversation_id, query_type=plan.query_type, status=status,
            answer="\n\n".join(answers), live_sources=[item.source for item in live],
            tables=[t for o in outcomes for t in o.tables], context=context,
            mode=plan.mode, fallback_reason=plan.fallback_reason,
            page_source=PageSource(**page.model_dump(exclude={"tables", "text", "filters"})) if plan.page and page else None,
        ))
        return
    policy_question = rewrite(request.question)
    if plan.analysis and plan.analysis.operation in ("scenario", "project_credits"):
        policy_question = SCENARIO_POLICY_QUERY
    if plan.topic and policy_scope(policy_question) is None and (plan.tools or plan.follow_up):
        hint = "học phí" if plan.topic == HandbookTopic.TUITION_POLICY else plan.topic.value
        policy_question = f"{request.question} — {hint}"
    handbook_deadline = phase_deadline(14.0)
    handbook_error = False
    try:
        chunks = search_student_handbook(policy_question) if plan.handbook else []
    except (OSError, RuntimeError, ValueError):
        # Keep successfully retrieved student facts when the knowledge source
        # is unavailable; never present an outage as absence of a regulation.
        chunks, handbook_error = [], True
    yield {"type": "status", "stage": "analyzing"}
    handbook = (
        answer_handbook(policy_question, chunks, deadline=handbook_deadline, permit_online=permit_online)
        if plan.handbook else ChatResponse(answer="")
    )
    if handbook_error:
        handbook = ChatResponse(answer="Không thể tra cứu sổ tay lúc này. Chưa có căn cứ quy định để kết luận.")
    elif handbook.answer == NO_RELEVANT_DOCUMENT_ANSWER:
        if permit_online and not live:
            conv_answer, _ = conversational_llm_reply(raw_question, history, portal=True)
            handbook.answer = conv_answer or OUT_OF_SCOPE_ANSWER
        else:
            handbook.answer = OUT_OF_SCOPE_ANSWER
    asks_classification_scale = bool(
        plan.tools
        or re.search(r"xep loai|thang diem|muc diem|\bgpa\b|bao nhieu diem|loai (?:xuat sac|gioi|kha|trung binh)", fold(policy_question))
    )
    if asks_classification_scale and plan.topic == HandbookTopic.GRADUATION and any(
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
    if plan.analysis:
        outcome = analyze(plan.analysis, live, chunks, plan.term)
        base_status = _status(plan, live, handbook)
        status = outcome.status if base_status == "ok" else base_status
        if handbook_error and not any(item.source.status == "ok" for item in live):
            status = "unavailable"
        issues = [f"{item.source.label}: {ISSUES[item.source.status]}" for item in live if item.source.status != "ok"]
        answer = outcome.answer
        if handbook_error and plan.analysis.operation == "scenario":
            answer += "\n\n" + handbook.answer
        if plan.analysis.operation in ("scenario", "project_credits") and handbook.sources:
            answer += "\n\nCăn cứ: Phần 2.1, Điều 9 khoản 4–5 và Điều 10 khoản 1; xem trích dẫn sổ tay kèm theo."
        elif plan.handbook and plan.analysis.operation == "compare":
            answer += "\n\n" + handbook.answer + "\n\nPhần so sánh trên chưa xác nhận bạn đủ điều kiện; cần đối chiếu đầy đủ dữ kiện của đúng kỳ xét và các điều kiện chung."
        if issues:
            answer += "\n\n" + "\n".join(issues)
        context = plan.context()
        if outcome.comparison:
            context.comparison = outcome.comparison
        processing = handbook.processing or ProcessingInfo(generation_mode="local")
        if plan.mode != "offline":
            processing.planner_mode = plan.mode
            processing.model = processing.model or configured_model()
            processing.planner_fallback_reason = plan.fallback_reason
        yield _finish(AgentResponse(
            conversation_id=request.conversation_id, query_type=plan.query_type, status=status,
            answer=answer, sources=handbook.sources, live_sources=[item.source for item in live],
            tables=outcome.tables, context=context, processing=processing,
            mode=plan.mode, fallback_reason=plan.fallback_reason,
            page_source=PageSource(**page.model_dump(exclude={"tables", "text", "filters"})) if plan.page and page else None,
        ))
        return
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
        advice = _recommend(request.question, plan, live, handbook)
        if advice:
            sections.append(advice)
    processing = handbook.processing or ProcessingInfo()
    if plan.mode != "offline":
        processing.planner_mode = plan.mode
        processing.model = processing.model or configured_model()
        processing.planner_fallback_reason = plan.fallback_reason
    if live and processing.generation_mode == "none":
        processing.generation_mode = "local"
    yield _finish(AgentResponse(
        conversation_id=request.conversation_id,
        query_type=plan.query_type,
        status=("unavailable" if handbook_error and not has_page and not any(item.source.status == "ok" for item in live)
                else _status(plan, live, handbook, has_page)),
        answer="\n\n".join(sections), sources=handbook.sources,
        live_sources=[item.source for item in live],
        tables=[item.table for item in live if item.table is not None],
        context=plan.context(), processing=processing,
        mode=plan.mode, fallback_reason=plan.fallback_reason, page_source=page_source, page_tables=page_tables,
    ))
