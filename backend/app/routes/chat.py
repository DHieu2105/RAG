"""HTTP endpoint for the RAG chat pipeline."""

from functools import lru_cache
from hmac import compare_digest
import os
import re
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, status

from app.agent.routing import academic_assumptions, requests_another_student
from app.agent.understanding import fold, interpret
from app.deadline import run_before_deadline
from app.rag.from_scratch.bm25 import build_bm25_index
from app.rag.from_scratch.index_store import INDEX_PATH, load_index, save_index
from app.rag.from_scratch.policy_sections import policy_scope
from app.rag.from_scratch.pipeline import (
    HYBRID_RETRIEVAL_MODE,
    SUPPORTED_RETRIEVAL_MODES,
    build_index,
    chat_with_sources,
)
from app.rag.from_scratch.query_understanding import normalize_query
from app.schemas.chat import ChatRequest, ChatResponse
from app.schemas.agent import ConversationContext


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


def chat_endpoint(request: ChatRequest) -> ChatResponse:
    web_limit = ("UniMate Web không có quyền truy cập hồ sơ của bạn. "
                 "Bạn có thể mở Trợ lý UniMate trong cổng sinh viên sau khi đăng nhập để xem thông tin cá nhân.")
    if requests_another_student(request.question):
        return ChatResponse(answer="UniMate chỉ hỗ trợ dữ liệu của tài khoản đang xác thực trong cổng sinh viên.")
    meaning = interpret(request.question)
    question = meaning.text
    last_question = next((item.content for item in reversed(request.history) if item.role == "user"), "")
    previous = interpret(last_question)
    previous_scope = policy_scope(previous.text)
    if meaning.follow_up and not policy_scope(question) and previous_scope and previous_scope.part == "2.6":
        if re.search(r"\b(?:giam|mien)\b|%", fold(question)):
            question += " học phí"
    scope = policy_scope(question)
    personal_policy = bool((scope and meaning.personal and meaning.intent != "policy") or meaning.intent in {
        "graduation", "diploma", "improvement", "scholarship", "gpa_projection",
    })
    live_intent = bool(meaning.intent and meaning.intent != "policy" and not meaning.policy)
    if not personal_policy and (
        DIRECT_STUDENT_RECORD_REQUEST.fullmatch(fold(normalize_query(question))) or live_intent
        or (meaning.follow_up and not scope and (previous.personal or previous.intent))
        or (meaning.personal and meaning.intent != "policy" and re.search(r"\b(?:hoc|diem|lich|gpa|no|hoc phi)\b", fold(question)))
    ):
        return ChatResponse(answer=PORTAL_GUIDANCE.get(meaning.intent, web_limit))
    if meaning.clarification and not personal_policy:
        return ChatResponse(answer=meaning.clarification)
    if meaning.clarification and meaning.intent == "improvement":
        return ChatResponse(answer=meaning.clarification + " " + web_limit)
    if meaning.intent == "gpa_projection":
        from app.agent.academic_answer import grade_scale_reference
        from app.agent.academic_reasoning import GRADE_POINTS

        assumed = academic_assumptions(question, ConversationContext())
        letter = assumed.grade_letter if assumed else None
        sources = grade_scale_reference(letter) if letter else []
        note = f" Theo sổ tay, **{letter} = {str(GRADE_POINTS[letter]).replace('.', ',')}/4**." if sources else ""
        return ChatResponse(answer=web_limit + note + (
            " Để dự báo GPA, cần tổng điểm có trọng số hiện tại, số tín chỉ tính GPA "
            "và số tín chỉ cùng điểm giả định của các môn mới. Môn cải thiện thay điểm cũ khi đạt mức cao hơn."
        ), sources=sources)
    if meaning.intent == "diploma":
        from app.agent.academic_answer import diploma_reference

        sources = diploma_reference()
        if sources:
            return ChatResponse(
                answer="Theo sổ tay, trường cấp bằng trong **03 tháng** từ khi bạn đủ điều kiện tốt nghiệp "
                "và hoàn thành nghĩa vụ với trường. " + web_limit, sources=sources,
            )
        return ChatResponse(answer=web_limit)

    from app.agent.agentic import public_turn
    from app.agent.agentic_input import enabled as agentic_enabled

    agentic = agentic_enabled()
    if agentic and not personal_policy and (answer := public_turn(question)):
        return answer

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
            **({"online": False} if agentic else {}),
        )
        if isinstance(result, str):
            return ChatResponse(answer=result)
        if meaning.intent == "graduation" and result.get("sources"):
            assumptions = academic_assumptions(question, ConversationContext())
            if assumptions and assumptions.target_class:
                from app.agent.academic_answer import graduation_class_reference

                classification = graduation_class_reference()
                if classification:
                    evidence = fold(" ".join(e for source in classification for e in source.evidence))
                    excellent = assumptions.target_class == "excellent"
                    expected = "3,6 den 4,0" if excellent else "3,2 den can 3,6"
                    if expected in evidence:
                        ranking = "Xuất sắc từ **3,6 đến 4,0/4**." if excellent else "Giỏi từ **3,2 đến dưới 3,6/4**."
                        result["answer"] = f"Sổ tay xếp loại {ranking}\n\n" + result["answer"]
                        result["sources"] += [source.model_dump() for source in classification]
        if personal_policy:
            result["answer"] = web_limit + ("\n\n" + result["answer"] if result.get("sources") else "")
        return ChatResponse(**result)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Không thể xử lý câu hỏi.",
        ) from exc
