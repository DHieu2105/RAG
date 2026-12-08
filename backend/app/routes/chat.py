"""HTTP endpoint for the RAG chat pipeline."""

from functools import lru_cache
from hmac import compare_digest
import os
import re
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, status

from app.agent.conversation import (
    OUT_OF_SCOPE_ANSWER,
    conversational_llm_reply,
    needs_conversational_llm,
    resolve_with_gemini_context,
    strip_greeting_prefix,
)
from app.agent.routing import fold, requests_another_student
from app.agent.web_context import clarify_handbook_question
from app.agent.user_action import explanation, split_requests, current_request
from app.agent.understanding import rewrite
from app.agent.web_context import resolve_handbook_question
from app.deadline import run_before_deadline
from app.rag.from_scratch.bm25 import build_bm25_index
from app.rag.from_scratch.index_store import INDEX_PATH, load_index, save_index
from app.rag.from_scratch.policy_sections import policy_scope
from app.rag.from_scratch.pipeline import (
    AnswerState,
    HYBRID_RETRIEVAL_MODE,
    SUPPORTED_RETRIEVAL_MODES,
    _prepare_chat_context,
    build_index,
    chat_with_sources,
    classify_answer_state,
)
from app.rag.from_scratch.policy_sections import Scope, scope_excerpt
from app.rag.from_scratch.query_understanding import has_personal_reference, is_personal_record_lookup, normalize_query
from app.schemas.chat import ChatRequest, ChatResponse, ChatSource, ProcessingInfo


rag_chat = chat_with_sources
RETRIEVAL_MODE_ENV = "UNIGUIDE_RETRIEVAL_MODE"
API_TOKEN_ENV = "UNIGUIDE_API_TOKEN"
PORTAL_GUIDANCE = {
    "term_courses": "Mình cần danh sách học phần đúng kỳ để trả lời. Mở UniMate trong cổng sinh viên để xem các môn đã học hoặc đang học.",
    "term_grades": "Mở UniMate trong cổng sinh viên và chọn học kỳ bạn muốn xem. Ở đó mình có thể đối chiếu với bảng điểm mới nhất.",
    "gpa_impact": "Để xác định môn kéo GPA xuống, mình cần điểm chính thức và số tín chỉ từng môn. Bạn có thể mở UniMate trong cổng sinh viên để mình phân tích.",
    "grade_analysis": "Mình cần GPA của các học kỳ đã công bố để nhận xét xu hướng. Bạn có thể mở UniMate trong cổng sinh viên để mình xem cùng bạn.",
    "exam_advice": "Mình cần lịch thi và kết quả từng môn để đề xuất thứ tự ôn. Bạn có thể mở UniMate trong cổng sinh viên để mình đối chiếu.",
    "study_plan": "Mình cần tiến độ, môn tiên quyết và thời khóa biểu của bạn để lên kế hoạch. Bạn có thể mở UniMate trong cổng sinh viên để thực hiện.",
}
DIRECT_STUDENT_RECORD_REQUEST = re.compile(
    r"(?:cho (?:toi|minh|em) (?:xem|biet) |xem )?"
    r"(?:ma sinh vien|mssv|ho so(?: sinh vien)?|gpa(?: tich luy)?|bang diem|lich hoc|"
    r"thoi khoa bieu|lich thi|hoc phi|cong no(?: hoc phi)?|diem ren luyen)"
    r" (?:cua (?:toi|minh|em)|ca nhan)"
    r"(?: (?:hien tai|hom nay|ngay mai|tuan nay|tuan sau|(?:hoc )?ky nay))?"
    r"(?: (?:la (?:gi|bao nhieu)|bao nhieu|the nao|co gi|gom nhung gi))?[?.!]*"
)


def require_api_token(
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    """Reject requests that do not carry the configured Bearer token."""
    expected_token = os.getenv(API_TOKEN_ENV, "").strip()
    if not expected_token:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API access token is not configured.",
        )

    scheme, separator, supplied_token = (authorization or "").partition(" ")
    if (
        not separator
        or scheme.casefold() != "bearer"
        or not supplied_token
        or not compare_digest(supplied_token, expected_token)
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing access token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


router = APIRouter(dependencies=[Depends(require_api_token)])


@lru_cache(maxsize=1)
def get_rag_index():
    """Load the persisted index once, or build it if missing."""
    if not INDEX_PATH.exists():
        chunks, vectorizer, vectors = build_index()
        save_index(chunks, vectorizer, vectors)
        return chunks, vectorizer, vectors
    return load_index()


@lru_cache(maxsize=1)
def get_bm25_index():
    """Build the BM25 index once and reuse it across chat requests."""
    chunks, _, _ = get_rag_index()
    return build_bm25_index(chunks)


def get_retrieval_mode() -> str:
    """Read the production retrieval mode with a legacy rollback option."""
    mode = os.getenv(RETRIEVAL_MODE_ENV, HYBRID_RETRIEVAL_MODE).strip().lower()
    if mode not in SUPPORTED_RETRIEVAL_MODES:
        supported = ", ".join(sorted(SUPPORTED_RETRIEVAL_MODES))
        raise ValueError(
            f"Invalid {RETRIEVAL_MODE_ENV}={mode!r}; expected {supported}."
        )
    return mode


@router.post("", name="chat_endpoint", response_model=ChatResponse)
async def chat_endpoint_with_deadline(request: ChatRequest) -> ChatResponse:
    """Answer a student's question using the cached RAG index."""
    try:
        return await run_before_deadline(chat_endpoint, request)
    except TimeoutError:
        raise HTTPException(status_code=500, detail="Không thể xử lý câu hỏi.") from None


def _scope_sources(scope: Scope) -> list[ChatSource]:
    try:
        chunks, _, _ = get_rag_index()
    except (OSError, ValueError):
        return []
    prepared = _prepare_chat_context([chunk for chunk in chunks if scope.matches(chunk)], chunks)
    sources = []
    for chunk in prepared:
        if excerpt := scope_excerpt(chunk, scope):
            sources.append(ChatSource(
                part=scope.part, chapter=chunk.get("chapter"), article=scope.article,
                part_title=chunk.get("part_title"), chapter_title=chunk.get("chapter_title"),
                article_title=chunk.get("article_title"),
                clauses=sorted(scope.clauses.intersection(chunk["clauses"])),
                page_start=chunk.get("page_start"), page_end=chunk.get("page_end"),
                evidence=[excerpt],
            ))
    return sources


def chat_endpoint(request: ChatRequest) -> ChatResponse:
    from app.agent.answer_contract import finalize_response
    response = _chat_endpoint(request)
    return finalize_response(request.question, response)


def _chat_endpoint(request: ChatRequest) -> ChatResponse:
    web_limit = (
        "UniMate Web không có quyền truy cập hồ sơ của bạn. "
        "Hãy mở Trợ lý UniMate trong cổng sinh viên sau khi đăng nhập để tra cứu dữ liệu cá nhân."
    )
    if requests_another_student(request.question):
        return ChatResponse(answer="Bạn chỉ có quyền truy xuất dữ liệu của tài khoản đang xác thực trong cổng sinh viên.")
    request = request.model_copy(update={"question": current_request(request.question)})
    parts = split_requests(request.question)
    if len(parts) > 1:
        results = []
        for part in parts:
            try:
                result = chat_endpoint(request.model_copy(update={"question": part}))
            except Exception:
                result = ChatResponse(answer="Chưa thể xác minh nội dung này lúc này.")
            results.append(result)
        return ChatResponse(
            answer="\n\n".join(f"**{part}**\n{result.answer or 'Chưa đủ thông tin để trả lời phần này.'}" for part, result in zip(parts, results)),
            sources=[source for result in results for source in result.sources],
        )
    if clarification := clarify_handbook_question(request.question, [m.model_dump() for m in request.history]):
        return ChatResponse(answer=clarification)
    if answer := explanation(request.question):
        return ChatResponse(answer=answer, processing=ProcessingInfo(generation_mode="local"))
    history = [message.model_dump() for message in request.history]
    resolved_question = resolve_handbook_question(
        strip_greeting_prefix(request.question) or request.question, history,
    )
    context_resolved = resolved_question != rewrite(strip_greeting_prefix(request.question) or request.question)
    if not context_resolved and needs_conversational_llm(request.question, history):
        answer, gen_mode = conversational_llm_reply(request.question, history, portal=False)
        return ChatResponse(
            answer=answer,
            processing=ProcessingInfo(planner_mode="gemini" if gen_mode == "gemini" else "rules", generation_mode=gen_mode),
        )
    if not context_resolved and history and len(fold(request.question).split()) <= 7 and not policy_scopes(request.question):
        if resolved_ctx := resolve_with_gemini_context(request.question, history):
            action, payload = resolved_ctx
            if action == "direct":
                return ChatResponse(
                    answer=payload,
                    processing=ProcessingInfo(planner_mode="gemini", generation_mode="gemini"),
                )
            if action == "rewrite":
                resolved_question = payload

    question = resolved_question
    if is_personal_record_lookup(question) or DIRECT_STUDENT_RECORD_REQUEST.fullmatch(fold(normalize_query(question))):
        return ChatResponse(answer=web_limit)

    folded = fold(question)
    if re.search(r"\b(?:cap bang|nhan bang|thoi han cap bang)\b", folded):
        sources = _scope_sources(Scope("2.1", 15, frozenset({2})))
        evidence = fold(" ".join(text for source in sources for text in source.evidence))
        if sources and re.search(r"\b0?3 thang\b", evidence):
            return ChatResponse(
                answer="Theo sổ tay, trường cấp bằng trong **03 tháng** từ khi bạn đủ điều kiện tốt nghiệp "
                       "và hoàn thành nghĩa vụ với trường. " + (web_limit if has_personal_reference(question) else ""),
                sources=sources,
            )

    try:
        chunks, vectorizer, document_vectors = get_rag_index()
        retrieval_mode = get_retrieval_mode()
        bm25_index = (
            get_bm25_index()
            if retrieval_mode == HYBRID_RETRIEVAL_MODE
            else None
        )
        result = rag_chat(
            question,
            chunks,
            vectorizer,
            document_vectors,
            history=[message.model_dump() for message in request.history],
            bm25_index=bm25_index,
            retrieval_mode=retrieval_mode,
            public_only=True,
        )
        if isinstance(result, str):
            return ChatResponse(answer=result)
        if "tot nghiep" in folded and result.get("sources"):
            honors_match = re.search(r"\bloai\s+(gioi|xuat sac)\b", folded)
            if honors_match:
                classification = _scope_sources(Scope("2.1", 10, frozenset({4})))
                if classification:
                    evidence = fold(" ".join(text for source in classification for text in source.evidence))
                    excellent = honors_match[1] == "xuat sac"
                    expected = "3,6 den 4,0" if excellent else "3,2 den can 3,6"
                    if expected in evidence:
                        ranking = "Xuất sắc từ **3,6 đến 4,0/4**." if excellent else "Giỏi từ **3,2 đến dưới 3,6/4**."
                        result["answer"] = f"Sổ tay xếp loại {ranking}\n\n" + result["answer"]
                        result["sources"] += [source.model_dump() for source in classification]
        if has_personal_reference(question):
            result["answer"] = web_limit + ("\n\n" + result["answer"] if result.get("sources") else "")
        elif not result.get("sources") and classify_answer_state(result.get("answer", "")) == AnswerState.NO_RELEVANT_DOCUMENT:
            conv_answer, _ = conversational_llm_reply(request.question, history, portal=False, out_of_scope=True)
            result["answer"] = conv_answer or OUT_OF_SCOPE_ANSWER
        return ChatResponse(**result)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Không thể xử lý câu hỏi.",
        ) from exc
