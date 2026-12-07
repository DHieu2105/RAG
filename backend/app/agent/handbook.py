"""Adapt the existing handbook retrieval and citation pipeline for the agent."""

import os

from app.agent.conversation import strip_greeting_prefix
from app.deadline import deadline_scope, phase_deadline
from app.rag.from_scratch.grounding import context_is_relevant
from app.rag.from_scratch.policy_sections import guide_context, policy_answer, policy_scopes
from app.rag.from_scratch.pipeline import (
    HYBRID_RETRIEVAL_MODE,
    NO_RELEVANT_DOCUMENT_ANSWER,
    _select_sources,
    answer_from_chat_context,
    prepare_answer_context,
    retrieve_for_chat,
)
from app.rag.from_scratch.query_processing import generate_search_queries
from app.rag.from_scratch.query_understanding import analyze_query
from app.routes.chat import get_bm25_index, get_rag_index, get_retrieval_mode
from app.schemas.chat import ChatResponse, ProcessingInfo


def search_student_handbook(question: str) -> list[dict]:
    cleaned = strip_greeting_prefix(question)
    chunks, vectorizer, vectors = get_rag_index()
    mode = get_retrieval_mode()
    results = retrieve_for_chat(
        cleaned, chunks, vectorizer, vectors, retrieval_mode=mode,
        bm25_index=get_bm25_index() if mode == HYBRID_RETRIEVAL_MODE else None,
        validate_relevance=True,
    )
    if any(not item.get("_context_complete", True) for item in results):
        return []
    context = prepare_answer_context(cleaned, results, chunks)
    if context and not guide_context(cleaned, chunks) and not policy_scopes(cleaned):
        known = vectorizer.vocabulary.keys()
        if not any(context_is_relevant(analyze_query(v), context, known_terms=known) for v in generate_search_queries(cleaned)):
            return []
    return context


def answer_handbook(question: str, chunks: list[dict], *, deadline: float | None = None,
                    permit_online: bool = True) -> ChatResponse:
    if not chunks:
        return ChatResponse(answer=NO_RELEVANT_DOCUMENT_ANSWER,
                            processing=ProcessingInfo(failure_stage="retrieval"))
    handbook_online = os.getenv(
        "UNIGUIDE_AGENT_HANDBOOK_ONLINE",
        "1" if os.getenv("GEMINI_API_KEY") else "0",
    ) == "1"
    grounded_policy = policy_answer(question, chunks)
    if grounded_policy and not (permit_online and handbook_online):
        return ChatResponse(**grounded_policy, processing=ProcessingInfo(generation_mode="local"))
    if permit_online and handbook_online:
        try:
            with deadline_scope(phase_deadline(14.0) if deadline is None else deadline):
                generated = ChatResponse(**answer_from_chat_context(
                    question, chunks, public_only=True, online=True,
                ))
            if generated.sources or (generated.processing and generated.processing.generation_mode == "gemini"):
                return generated
            if generated.answer == NO_RELEVANT_DOCUMENT_ANSWER:
                return ChatResponse(answer=NO_RELEVANT_DOCUMENT_ANSWER,
                                    processing=ProcessingInfo(failure_stage="retrieval"))
        except (RuntimeError, ValueError):
            pass

    # Offline demo excerpts keep the original evidence and source metadata.
    if grounded_policy:
        return ChatResponse(**grounded_policy, processing=ProcessingInfo(generation_mode="local"))
    variants = generate_search_queries(question)
    relevant = [
        chunk for chunk in chunks
        if any(context_is_relevant(analyze_query(v), [chunk]) for v in variants)
    ]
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
        return ChatResponse(answer=NO_RELEVANT_DOCUMENT_ANSWER,
                            processing=ProcessingInfo(failure_stage="retrieval"))
    return ChatResponse(
        answer="**Trích đoạn sổ tay**\n\n" + "\n\n".join(excerpts),
        sources=selected,
        processing=ProcessingInfo(generation_mode="local"),
    )
