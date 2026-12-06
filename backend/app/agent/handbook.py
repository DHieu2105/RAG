"""Adapt the existing handbook retrieval and citation pipeline for the agent."""

import os

from app.deadline import deadline_scope, phase_deadline
from app.rag.from_scratch.grounding import context_is_relevant
from app.rag.from_scratch.policy_sections import policy_answer
from app.rag.from_scratch.pipeline import (
    HYBRID_RETRIEVAL_MODE,
    NO_RELEVANT_DOCUMENT_ANSWER,
    _prepare_chat_context,
    _select_sources,
    answer_from_chat_context,
    retrieve_for_chat,
)
from app.rag.from_scratch.query_understanding import analyze_query
from app.routes.chat import get_bm25_index, get_rag_index, get_retrieval_mode
from app.schemas.chat import ChatResponse


def search_student_handbook(question: str) -> list[dict]:
    chunks, vectorizer, vectors = get_rag_index()
    mode = get_retrieval_mode()
    results = retrieve_for_chat(
        question, chunks, vectorizer, vectors, retrieval_mode=mode,
        bm25_index=get_bm25_index() if mode == HYBRID_RETRIEVAL_MODE else None,
        validate_relevance=True,
    )
    if any(not item.get("_context_complete", True) for item in results):
        return []
    return _prepare_chat_context(results, chunks)


def answer_handbook(question: str, chunks: list[dict], *, deadline: float | None = None) -> ChatResponse:
    if not chunks:
        return ChatResponse(answer=NO_RELEVANT_DOCUMENT_ANSWER)
    grounded_policy = policy_answer(question, chunks)
    if grounded_policy:
        return ChatResponse(**grounded_policy)
    if os.getenv("UNIGUIDE_AGENT_HANDBOOK_ONLINE", "0") == "1":
        try:
            with deadline_scope(phase_deadline(14.0) if deadline is None else deadline):
                generated = ChatResponse(**answer_from_chat_context(question, chunks))
            if generated.sources:
                return generated
        except (RuntimeError, ValueError):
            pass

    # Offline demo excerpts keep the original evidence and source metadata.
    analysis = analyze_query(question)
    relevant = [chunk for chunk in chunks if context_is_relevant(analysis, [chunk])]
    excerpts = []
    selected = []
    for chunk in relevant[:4]:
        sources = _select_sources([chunk])
        if not sources:
            continue
        source = sources[0]
        article = f"Điều {source['article']}" if source["article"] is not None else "Sổ tay sinh viên"
        page = f", trang {source['page_start']}" if source.get("page_start") is not None else ""
        excerpt = " ".join(chunk["text"].split())
        excerpts.append(f"- {excerpt} *({article}{page})*")
        selected += sources
    if not selected:
        return ChatResponse(answer=NO_RELEVANT_DOCUMENT_ANSWER)
    return ChatResponse(answer="**Trích đoạn sổ tay**\n\n" + "\n".join(excerpts), sources=selected)
