"""Adapt the existing handbook retrieval and citation pipeline for the agent."""

import os

from app.deadline import deadline_scope, phase_deadline
from app.rag.from_scratch.pipeline import (
    HYBRID_RETRIEVAL_MODE,
    NO_RELEVANT_DOCUMENT_ANSWER,
    answer_from_chat_context,
    prepare_answer_context,
    retrieve_for_chat,
)
from app.routes.chat import get_bm25_index, get_rag_index, get_retrieval_mode
from app.schemas.chat import ChatResponse, ProcessingInfo


def search_student_handbook(question: str) -> list[dict]:
    chunks, vectorizer, vectors = get_rag_index()
    mode = get_retrieval_mode()
    results = retrieve_for_chat(
        question, chunks, vectorizer, vectors, retrieval_mode=mode,
        bm25_index=get_bm25_index() if mode == HYBRID_RETRIEVAL_MODE else None,
    )
    if any(not item.get("_context_complete", True) for item in results):
        return []
    return prepare_answer_context(question, results, chunks)


def answer_handbook(question: str, chunks: list[dict], *, deadline: float | None = None,
                    permit_online: bool = True) -> ChatResponse:
    if not chunks:
        return ChatResponse(answer=NO_RELEVANT_DOCUMENT_ANSWER,
                            processing=ProcessingInfo(failure_stage="retrieval"))
    with deadline_scope(phase_deadline(14.0) if deadline is None else deadline):
        return ChatResponse(**answer_from_chat_context(
            question, chunks, public_only=True,
            online=permit_online and os.getenv("UNIGUIDE_AGENT_HANDBOOK_ONLINE", "0") == "1",
        ))
