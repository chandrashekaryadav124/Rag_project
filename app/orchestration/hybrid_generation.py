
import time
from typing import Optional

from app.core.prompts import build_hybrid_prompt_value
from app.core.rag_config import get_rag_settings
from app.core.rag_grounding import (
    DOMAIN_REJECTED_MESSAGE,
    ResponseDecision,
    evaluate_rag_grounding,
    format_document_context,
    format_structured_context,
    is_explicit_out_of_domain,
    log_rag_diagnostics,
    resolve_followup_query,
    truncate_conversation_history,
)
from app.core.security import UserPrincipal
from app.orchestration.hybrid_retrieval import retrieve_hybrid_context
from app.orchestration.conversation_memory import (
    get_or_create_session,
    get_recent_messages,
    save_message,
)
from app.generation import create_llm, extract_answer


def prepare_document_context(documents, max_chars: int | None = None):
    settings = get_rag_settings()
    budget = max_chars if max_chars is not None else settings.max_context_chars
    return format_document_context(
        documents,
        max_chars=budget,
        include_type=True,
        default_source_name="Knowledge Base",
    )


def prepare_structured_context(structured_data, max_chars: int | None = None):
    settings = get_rag_settings()
    budget = max_chars if max_chars is not None else settings.max_structured_chars
    return format_structured_context(structured_data, max_chars=budget)


def build_hybrid_prompt(
    role: str,
    question: str,
    structured_context: str,
    document_context: str,
    conversation_history: str = "",
    grounding_instruction: str = "",
):
    return build_hybrid_prompt_value(
        role=role,
        question=question,
        structured_context=structured_context,
        document_context=document_context,
        conversation_history=conversation_history,
        grounding_instruction=grounding_instruction,
    )


def _persist_turn(
    principal: UserPrincipal,
    session_id: str,
    question: str,
    answer: str,
) -> None:
    save_message(
        principal=principal,
        session_id=session_id,
        message_type="user",
        content=question,
    )
    save_message(
        principal=principal,
        session_id=session_id,
        message_type="assistant",
        content=answer,
    )


def generate_hybrid_answer(
    principal: UserPrincipal,
    question: str,
    task: Optional[str] = None,
    order_id: Optional[str] = None,
    limit: int = 10,
    session_id: Optional[str] = None,
) -> dict:

    question = question.strip() if question else ""

    if not question:
        raise ValueError("Question cannot be empty.")

    if not principal.is_active:
        raise PermissionError("Inactive users cannot ask questions.")

    settings = get_rag_settings()

    # 1. Create or validate the conversation session (enforces ownership).
    session = get_or_create_session(
        principal=principal,
        session_id=session_id,
    )
    active_session_id = session["id"]

    # 2. Load previous messages BEFORE saving the current question.
    history_messages = get_recent_messages(
        principal=principal,
        session_id=active_session_id,
        limit=10,
    )

    # 3. Pre-retrieval explicit out-of-domain guard.
    if settings.domain_validation_enabled and is_explicit_out_of_domain(question):
        _persist_turn(principal, active_session_id, question, DOMAIN_REJECTED_MESSAGE)
        log_rag_diagnostics(
            role=principal.role.value,
            source_types=["none"],
            retrieved_doc_count=0,
            accepted_doc_count=0,
            relevance_scores=[],
            decision=ResponseDecision.DOMAIN_REJECTED,
            grounded=False,
            retrieval_time=0.0,
            generation_time=0.0,
        )
        return {
            "answer": DOMAIN_REJECTED_MESSAGE,
            "role": principal.role.value,
            "session_id": active_session_id,
            "sources": [],
            "found_context": False,
            "decision": ResponseDecision.DOMAIN_REJECTED.value,
            "grounded": False,
            "missing_topics": [],
            "retrieval_time": 0.0,
            "generation_time": 0,
        }

    # 4. Resolve follow-up retrieval query using prior user turns only.
    retrieval_query, domain_text, _ = resolve_followup_query(question, history_messages)
    conversation_history = truncate_conversation_history(
        history_messages,
        max_chars=settings.max_history_chars,
    )

    # 5. Retrieve authorized SQL and document context.
    retrieval_start = time.perf_counter()

    hybrid_context = retrieve_hybrid_context(
        principal=principal,
        question=retrieval_query,
        task=task,
        order_id=order_id,
        limit=limit,
    )

    retrieval_time = round(
        time.perf_counter() - retrieval_start,
        2
    )

    structured_data = hybrid_context.get("structured_data")
    documents = hybrid_context.get("knowledge_documents") or []

    # 6. Run centralized domain, relevance, and partial-coverage decision layer.
    evaluation = evaluate_rag_grounding(
        question=question,
        domain_text=domain_text,
        raw_documents=documents,
        structured_data=structured_data,
        order_id=order_id,
        task=task,
        settings=settings,
    )

    if evaluation.decision in (
        ResponseDecision.DOMAIN_REJECTED,
        ResponseDecision.NO_RELEVANT_CONTEXT,
    ) and (evaluation.decision == ResponseDecision.DOMAIN_REJECTED or settings.strict_rag_mode):
        _persist_turn(principal, active_session_id, question, evaluation.fallback_answer)
        log_rag_diagnostics(
            role=principal.role.value,
            source_types=["none"],
            retrieved_doc_count=evaluation.raw_doc_count,
            accepted_doc_count=0,
            relevance_scores=evaluation.relevance_scores,
            decision=evaluation.decision,
            grounded=False,
            retrieval_time=retrieval_time,
            generation_time=0.0,
        )
        return {
            "answer": evaluation.fallback_answer,
            "role": principal.role.value,
            "session_id": active_session_id,
            "sources": [],
            "found_context": False,
            "decision": evaluation.decision.value,
            "grounded": False,
            "missing_topics": [],
            "retrieval_time": retrieval_time,
            "generation_time": 0,
        }

    # 7. Prepare bounded authorized contexts & citations.
    structured_context, sql_sources = (
        prepare_structured_context(structured_data, max_chars=settings.max_structured_chars)
        if evaluation.use_structured_data
        else ("", [])
    )

    document_context, document_sources = prepare_document_context(
        evaluation.relevant_documents,
        max_chars=settings.max_context_chars,
    )

    sources = sql_sources + document_sources
    source_types = []
    if sql_sources:
        source_types.append("structured_data")
    if document_sources:
        source_types.append("document")

    # 8. Build grounded prompt with bounded conversation history.
    prompt = build_hybrid_prompt(
        role=principal.role.value,
        question=question,
        structured_context=structured_context,
        document_context=document_context,
        conversation_history=conversation_history,
        grounding_instruction=evaluation.grounding_instruction,
    )

    # 9. Generate answer using Groq.
    model = create_llm()

    generation_start = time.perf_counter()
    response = model.invoke(prompt)

    generation_time = round(
        time.perf_counter() - generation_start,
        2
    )

    answer = extract_answer(response)

    # 10. Persist completed user + assistant turn (avoiding orphaned user messages on failure).
    _persist_turn(principal, active_session_id, question, answer)

    log_rag_diagnostics(
        role=principal.role.value,
        source_types=source_types,
        retrieved_doc_count=evaluation.raw_doc_count,
        accepted_doc_count=evaluation.accepted_doc_count,
        relevance_scores=evaluation.relevance_scores,
        decision=evaluation.decision,
        grounded=evaluation.grounded,
        retrieval_time=retrieval_time,
        generation_time=generation_time,
    )

    # 11. Return grounded response and decision metadata.
    return {
        "answer": answer,
        "role": principal.role.value,
        "session_id": active_session_id,
        "sources": sources,
        "found_context": True,
        "decision": evaluation.decision.value,
        "grounded": evaluation.grounded,
        "missing_topics": evaluation.missing_topics,
        "retrieval_time": retrieval_time,
        "generation_time": generation_time,
    }
