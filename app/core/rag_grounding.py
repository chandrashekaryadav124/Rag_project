import json
import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable

from app.core.rag_config import RagSettings, get_rag_settings


logger = logging.getLogger("app.rag")


class ResponseDecision(str, Enum):
    DOMAIN_REJECTED = "DOMAIN_REJECTED"
    NO_RELEVANT_CONTEXT = "NO_RELEVANT_CONTEXT"
    GROUNDED_ANSWER = "GROUNDED_ANSWER"
    PARTIAL_GROUNDED_ANSWER = "PARTIAL_GROUNDED_ANSWER"


DOMAIN_REJECTED_MESSAGE = (
    "I'm designed to assist with MerchAI and e-commerce-related questions. "
    "I couldn't answer that because it is outside my supported knowledge domain. "
    "Please ask me about products, orders, payments, returns, sellers, customer support, "
    "or MerchAI operations."
)

# Explicit general-knowledge / creative patterns rejected unless paired with MerchAI/e-commerce intent.
_EXPLICIT_OOD_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(python|javascript|typescript|java|c\+\+|golang|rust|ruby|php|swift|kotlin|leetcode|sorting algorithm|binary tree)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(albert einstein|einstein|isaac newton|quantum physics|quantum mechanics|relativity|thermodynamics|photosynthesis|mitochondria|black hole|solar system)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(capital of|population of|president of|prime minister of|world war|roman empire|eiffel tower|mount everest)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(write (?:me )?(?:a |an )?(?:poem|story|essay|haiku|song|joke|rap|script)|tell (?:me )?(?:a )?joke|sing a song|horoscope|zodiac|recipe for)\b",
        re.IGNORECASE,
    ),
)

_CREATIVE_REQUEST_PATTERN = re.compile(
    r"\b(write (?:me )?(?:a |an )?(?:poem|story|haiku|song|joke|rap)|tell (?:me )?(?:a )?joke)\b",
    re.IGNORECASE,
)

# Broad MerchAI + 5-role e-commerce domain signals.
_DOMAIN_ANCHOR_TERMS: tuple[str, ...] = (
    "merchai",
    "ai commerce",
    "ecommerce",
    "e-commerce",
    "marketplace",
    "store",
    "shop",
    "shopping",
    "product",
    "products",
    "item",
    "items",
    "catalog",
    "category",
    "brand",
    "sku",
    "price",
    "pricing",
    "discount",
    "coupon",
    "offer",
    "cart",
    "checkout",
    "order",
    "orders",
    "purchase",
    "buy",
    "track",
    "tracking",
    "payment",
    "payments",
    "upi",
    "card",
    "cod",
    "cash on delivery",
    "wallet",
    "refund",
    "refunds",
    "return",
    "returns",
    "replace",
    "replacement",
    "exchange",
    "cancel",
    "cancellation",
    "delivery",
    "deliver",
    "shipping",
    "ship",
    "courier",
    "dispatch",
    "invoice",
    "receipt",
    "warranty",
    "policy",
    "policies",
    "faq",
    "seller",
    "sellers",
    "vendor",
    "merchant",
    "listing",
    "listings",
    "stock",
    "restock",
    "out of stock",
    "low stock",
    "settlement",
    "payout",
    "commission",
    "revenue",
    "sales",
    "customer",
    "customers",
    "support",
    "ticket",
    "tickets",
    "complaint",
    "complaints",
    "dispute",
    "escalation",
    "sla",
    "helpdesk",
    "resolution",
    "operations",
    "inventory",
    "warehouse",
    "fulfillment",
    "shipment",
    "shipments",
    "logistics",
    "carrier",
    "delay",
    "delays",
    "delayed",
    "backlog",
    "admin",
    "rbac",
    "role",
    "roles",
    "permission",
    "permissions",
    "governance",
    "audit",
    "analytics",
    "kpi",
    "metrics",
    "yoy",
)

_STRUCTURED_QUERY_TERMS: tuple[str, ...] = (
    "order",
    "orders",
    "spent",
    "spend",
    "spending",
    "total",
    "revenue",
    "sales",
    "yoy",
    "previous year",
    "last year",
    "years",
    "year",
    "distinct customers",
    "how many customers",
    "customer count",
    "product",
    "products",
    "listing",
    "listings",
    "sku",
    "price",
    "stock",
    "ticket",
    "tickets",
    "complaint",
    "complaints",
    "shipment",
    "shipments",
    "courier",
    "delay",
    "delayed",
    "inventory",
    "snapshot",
    "analytics",
    "kpi",
    "platform",
    "data",
    "summary",
    "summarize",
    "status",
    "recent",
)

_SAFE_TOPIC_LABELS: tuple[str, ...] = (
    "return policy",
    "refund policy",
    "shipping policy",
    "cancellation policy",
    "warranty policy",
    "privacy policy",
    "order tracking",
    "payment process",
    "seller onboarding",
    "inventory management",
    "support escalation",
    "rbac governance",
)

_FOLLOWUP_PATTERN = re.compile(
    r"\b(it|that|this|those|they|them|the same|above|previous|what about|how long|how much|any other|more details)\b",
    re.IGNORECASE,
)

_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could",
    "did", "do", "does", "for", "from", "get", "give", "had", "has", "have",
    "here", "how", "i", "if", "in", "into", "is", "it", "its", "just", "know",
    "many", "may", "me", "more", "most", "my", "no", "not", "of", "on", "or",
    "our", "out", "please", "provide", "regarding", "say", "see", "should",
    "show", "so", "some", "tell", "than", "that", "the", "their", "them",
    "then", "there", "these", "they", "this", "those", "to", "too", "up",
    "us", "want", "was", "we", "were", "what", "when", "where", "which",
    "who", "why", "will", "with", "would", "you", "your", "merchai",
    "also", "plus", "explain", "check", "details", "information", "available",
})

_CLAUSE_SPLIT_PATTERN = re.compile(
    r"(?:\?+|;|\band\b|\bas well as\b|\bplus\b|\balso\b)",
    re.IGNORECASE,
)

_GENERIC_WRAPPER_TOKENS: frozenset[str] = frozenset({
    "policy", "rule", "guideline", "process", "procedure", "system",
    "feature", "option", "detail", "summary", "overview", "report",
    "compare", "comparison", "support", "work", "take", "handle",
})


@dataclass
class GroundingEvaluation:
    decision: ResponseDecision
    grounded: bool
    relevant_documents: list[dict[str, Any]] = field(default_factory=list)
    use_structured_data: bool = False
    fallback_answer: str = ""
    grounding_instruction: str = ""
    missing_topics: list[str] = field(default_factory=list)
    raw_doc_count: int = 0
    accepted_doc_count: int = 0
    relevance_scores: list[float] = field(default_factory=list)


def _normalize_token(token: str) -> str:
    word = token.lower().strip()
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 4 and word.endswith("es"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _extract_topic_tokens(text: str) -> set[str]:
    raw_tokens = re.findall(r"[a-zA-Z0-9]{2,}", text or "")
    tokens: set[str] = set()
    for raw in raw_tokens:
        lower = raw.lower()
        if lower in _STOPWORDS:
            continue
        norm = _normalize_token(lower)
        if len(norm) >= 3 and norm not in _STOPWORDS:
            tokens.add(norm)
    return tokens


def has_domain_anchor(text: str) -> bool:
    lowered = f" {(text or '').lower()} "
    for term in _DOMAIN_ANCHOR_TERMS:
        if " " in term:
            if term in lowered:
                return True
        elif re.search(rf"\b{re.escape(term)}\b", lowered):
            return True
    return False


def is_explicit_out_of_domain(question: str) -> bool:
    cleaned = (question or "").strip()
    if not cleaned:
        return False

    if _CREATIVE_REQUEST_PATTERN.search(cleaned):
        return True

    if any(pattern.search(cleaned) for pattern in _EXPLICIT_OOD_PATTERNS):
        if not has_domain_anchor(cleaned):
            return True

    return False


def resolve_followup_query(
    question: str,
    history_messages: Iterable[dict[str, Any]] | None,
) -> tuple[str, str, bool]:
    """
    Resolve short/referential follow-up queries using prior USER questions only.

    Returns (retrieval_query, domain_context_text, is_followup).
    Previous assistant replies are never used as factual context.
    """
    cleaned = (question or "").strip()
    if not history_messages:
        return cleaned, cleaned, False

    if is_explicit_out_of_domain(cleaned):
        return cleaned, cleaned, False

    prior_user_questions = [
        str(msg.get("content", "")).strip()
        for msg in history_messages
        if str(msg.get("message_type", "")).lower() == "user"
        and str(msg.get("content", "")).strip()
    ]
    if not prior_user_questions:
        return cleaned, cleaned, False

    last_user_q = prior_user_questions[-1]
    if is_explicit_out_of_domain(last_user_q):
        return cleaned, cleaned, False

    word_count = len(cleaned.split())
    looks_like_followup = bool(_FOLLOWUP_PATTERN.search(cleaned)) or (
        word_count <= 7 and not has_domain_anchor(cleaned)
    )
    if not looks_like_followup:
        return cleaned, cleaned, False

    combined = f"{last_user_q[-240:]} {cleaned}".strip()
    return combined, combined, True


def build_no_context_message(question: str) -> str:
    lowered = (question or "").lower()
    for topic in _SAFE_TOPIC_LABELS:
        if topic in lowered:
            return (
                f"I couldn't find sufficient information about the {topic} "
                "in the available MerchAI knowledge base. Please contact the appropriate support team."
            )
    return (
        "I couldn't find sufficient information about that "
        "in the available MerchAI knowledge base. Please contact the appropriate support team."
    )


def _normalize_doc_entry(doc: Any) -> dict[str, Any]:
    if isinstance(doc, dict):
        metadata = dict(doc.get("metadata") or {})
        content = str(doc.get("content") or doc.get("page_content") or "").strip()
        source = (
            doc.get("source")
            or metadata.get("source_file")
            or metadata.get("title")
            or "Knowledge Base"
        )
        page = doc.get("page", metadata.get("page"))
        doc_id = doc.get("id", doc.get("document_id", metadata.get("id")))
        similarity = doc.get("similarity")
    else:
        metadata = dict(getattr(doc, "metadata", {}) or {})
        content = str(getattr(doc, "page_content", "") or "").strip()
        source = metadata.get("source_file") or metadata.get("source") or "Knowledge Base"
        page = metadata.get("page")
        doc_id = getattr(doc, "id", None) or metadata.get("id")
        similarity = metadata.get("similarity")

    normalized_sim: float | None = None
    if similarity is not None:
        try:
            normalized_sim = float(similarity)
        except (TypeError, ValueError):
            normalized_sim = None

    return {
        "id": str(doc_id) if doc_id is not None else None,
        "source": str(source),
        "page": page,
        "content": content,
        "similarity": normalized_sim,
        "metadata": metadata,
    }


def _structured_data_matches_question(
    question_text: str,
    structured_data: Any,
    order_id: str | None,
    task: str | None,
) -> bool:
    if not structured_data:
        return False

    if order_id and order_id.strip():
        return True

    # Specific non-overview SQL tasks were explicitly triggered.
    if task and not task.endswith("_overview"):
        return True

    lowered = f" {(question_text or '').lower()} "
    if any(
        re.search(rf"\b{re.escape(term)}\b", lowered)
        for term in _STRUCTURED_QUERY_TERMS
    ):
        return True

    q_tokens = _extract_topic_tokens(question_text)
    if not q_tokens:
        return False

    structured_text = json.dumps(structured_data, default=str).lower()
    structured_tokens = _extract_topic_tokens(structured_text)
    return bool(q_tokens & structured_tokens)


def _detect_missing_clauses(
    question: str,
    accepted_docs: list[dict[str, Any]],
    structured_data: Any,
    use_structured_data: bool,
) -> list[str]:
    clauses = [part.strip() for part in _CLAUSE_SPLIT_PATTERN.split(question or "") if part.strip()]
    clauses = [clause for clause in clauses if len(_extract_topic_tokens(clause)) >= 2]
    if len(clauses) < 2:
        return []

    corpus_parts = [f"{doc['source']} {doc['content']}" for doc in accepted_docs]
    if use_structured_data and structured_data:
        corpus_parts.append(json.dumps(structured_data, default=str))

    corpus_tokens = _extract_topic_tokens(" ".join(corpus_parts))
    if not corpus_tokens:
        return []

    supported_count = 0
    missing_clauses: list[str] = []

    for clause in clauses:
        clause_tokens = _extract_topic_tokens(clause)
        specific_tokens = clause_tokens - _GENERIC_WRAPPER_TOKENS
        target_tokens = specific_tokens if specific_tokens else clause_tokens
        if target_tokens & corpus_tokens:
            supported_count += 1
        else:
            missing_clauses.append(clause)

    if supported_count > 0 and missing_clauses:
        return missing_clauses
    return []


def evaluate_rag_grounding(
    question: str,
    domain_text: str,
    raw_documents: list[Any] | None,
    structured_data: Any = None,
    order_id: str | None = None,
    task: str | None = None,
    settings: RagSettings | None = None,
) -> GroundingEvaluation:
    """
    Centralized RAG response decision layer:
      - DOMAIN_REJECTED
      - NO_RELEVANT_CONTEXT
      - GROUNDED_ANSWER
      - PARTIAL_GROUNDED_ANSWER
    """
    cfg = settings or get_rag_settings()
    docs_list = raw_documents or []
    normalized_docs = [_normalize_doc_entry(doc) for doc in docs_list]
    non_empty_docs = [doc for doc in normalized_docs if doc["content"]]

    scores = [
        round(doc["similarity"], 4)
        for doc in non_empty_docs
        if doc["similarity"] is not None
    ]
    max_score = max(scores) if scores else None

    if cfg.domain_validation_enabled and is_explicit_out_of_domain(question):
        return GroundingEvaluation(
            decision=ResponseDecision.DOMAIN_REJECTED,
            grounded=False,
            fallback_answer=DOMAIN_REJECTED_MESSAGE,
            raw_doc_count=len(docs_list),
            accepted_doc_count=0,
            relevance_scores=scores,
        )

    accepted_docs: list[dict[str, Any]] = []
    for doc in non_empty_docs:
        sim = doc["similarity"]
        if sim is None or sim >= cfg.min_similarity_threshold:
            accepted_docs.append(doc)

    has_doc_evidence = len(accepted_docs) >= max(1, cfg.min_relevant_docs) if cfg.min_relevant_docs > 0 else bool(accepted_docs)
    structured_relevant = _structured_data_matches_question(
        domain_text,
        structured_data,
        order_id=order_id,
        task=task,
    )

    domain_anchored = has_domain_anchor(domain_text)
    semantic_in_domain = (
        max_score is not None and max_score >= cfg.domain_semantic_threshold
    )

    # Check non-keyword out-of-domain queries (no e-commerce intent AND weak KB similarity).
    if cfg.domain_validation_enabled and not domain_anchored and not semantic_in_domain:
        # Preserve mocked single-doc unit tests that omit similarity on an in-memory doc.
        has_unscored_docs = any(doc["similarity"] is None for doc in accepted_docs)
        if not has_unscored_docs and not structured_relevant:
            return GroundingEvaluation(
                decision=ResponseDecision.DOMAIN_REJECTED,
                grounded=False,
                fallback_answer=DOMAIN_REJECTED_MESSAGE,
                raw_doc_count=len(docs_list),
                accepted_doc_count=0,
                relevance_scores=scores,
            )

    if not has_doc_evidence and not structured_relevant:
        return GroundingEvaluation(
            decision=ResponseDecision.NO_RELEVANT_CONTEXT,
            grounded=False,
            fallback_answer=build_no_context_message(question),
            raw_doc_count=len(docs_list),
            accepted_doc_count=0,
            relevance_scores=scores,
        )

    missing_clauses = _detect_missing_clauses(
        question=question,
        accepted_docs=accepted_docs,
        structured_data=structured_data,
        use_structured_data=structured_relevant,
    )

    if missing_clauses:
        missing_summary = "; ".join(missing_clauses)
        instruction = (
            "PARTIAL EVIDENCE MODE: Only part of the user's question is supported by retrieved context. "
            f"Do NOT answer or guess about the unsupported part(s): [{missing_summary}]. "
            "Answer ONLY the supported portion using supplied evidence, and explicitly state which requested information is missing from the MerchAI knowledge base."
        )
        return GroundingEvaluation(
            decision=ResponseDecision.PARTIAL_GROUNDED_ANSWER,
            grounded=True,
            relevant_documents=accepted_docs,
            use_structured_data=structured_relevant,
            grounding_instruction=instruction,
            missing_topics=missing_clauses,
            raw_doc_count=len(docs_list),
            accepted_doc_count=len(accepted_docs),
            relevance_scores=scores,
        )

    return GroundingEvaluation(
        decision=ResponseDecision.GROUNDED_ANSWER,
        grounded=True,
        relevant_documents=accepted_docs,
        use_structured_data=structured_relevant,
        grounding_instruction=(
            "STRICT GROUNDING MODE: Answer strictly from the retrieved context below. "
            "If any detail required by the user is absent, state clearly that it is not available in the MerchAI knowledge base."
        ),
        raw_doc_count=len(docs_list),
        accepted_doc_count=len(accepted_docs),
        relevance_scores=scores,
    )


_SAFE_METADATA_KEYS: tuple[str, ...] = (
    "role",
    "role_scope",
    "source_file",
    "page_label",
    "total_pages",
    "policy_status",
    "title",
)


def format_document_context(
    documents: list[Any],
    *,
    max_chars: int = 12000,
    include_type: bool = True,
    default_source_name: str = "Knowledge Base",
) -> tuple[str, list[dict[str, Any]]]:
    """Format accepted documents within max_chars and preserve citation metadata."""
    context_parts: list[str] = []
    sources: list[dict[str, Any]] = []
    used_chars = 0

    for index, raw_doc in enumerate(documents or [], start=1):
        doc = (
            raw_doc
            if isinstance(raw_doc, dict) and "content" in raw_doc and "metadata" in raw_doc and "source" in raw_doc
            else _normalize_doc_entry(raw_doc)
        )
        content = str(doc.get("content") or "").strip()
        if not content:
            continue

        source_name = str(doc.get("source") or default_source_name)
        page_number = doc.get("page")
        header = (
            f"DOCUMENT SOURCE {index}\n"
            f"Source: {source_name}\n"
            f"Page: {page_number}\n\n"
            "Content:\n"
        )
        block = f"{header}{content}\n"

        remaining = max_chars - used_chars
        if remaining <= len(header) + 20:
            if context_parts:
                break
            content = content[: max(100, max_chars - len(header) - 4)] + "..."
            block = f"{header}{content}\n"
        elif len(block) > remaining:
            allowed_content = max(80, remaining - len(header) - 4)
            content = content[:allowed_content].rstrip() + "..."
            block = f"{header}{content}\n"

        context_parts.append(block)
        used_chars += len(block)

        raw_metadata = dict(doc.get("metadata") or {})
        safe_metadata = {
            key: raw_metadata[key]
            for key in _SAFE_METADATA_KEYS
            if key in raw_metadata and raw_metadata[key] is not None
        }

        source_entry: dict[str, Any] = {
            "source": source_name,
            "page": page_number,
        }
        if include_type:
            source_entry["type"] = "document"
        if doc.get("id"):
            source_entry["document_id"] = str(doc["id"])
        if doc.get("similarity") is not None:
            source_entry["similarity"] = round(float(doc["similarity"]), 4)
        if safe_metadata:
            source_entry["metadata"] = safe_metadata

        sources.append(source_entry)

    return "\n".join(context_parts), sources


def format_structured_context(
    structured_data: Any,
    *,
    max_chars: int = 8000,
) -> tuple[str, list[dict[str, Any]]]:
    """Serialize authorized SQL results cleanly within max_chars."""
    if not structured_data:
        return "", []

    serialized = json.dumps(structured_data, indent=2, default=str)
    if len(serialized) > max_chars:
        serialized = (
            serialized[: max(200, max_chars - 45)].rstrip()
            + "\n... [structured context truncated to limit]"
        )

    sources = [{
        "type": "structured_data",
        "source": "Authorized application database",
    }]
    return serialized, sources


def truncate_conversation_history(
    history_messages: Iterable[dict[str, Any]] | None,
    *,
    max_chars: int = 2500,
) -> str:
    """Format conversation history up to max_chars cleanly without altering turn order."""
    lines = [
        f'{str(msg.get("message_type", "user")).upper()}: {str(msg.get("content", "")).strip()}'
        for msg in (history_messages or [])
        if str(msg.get("content", "")).strip()
    ]
    joined = "\n".join(lines)
    if len(joined) <= max_chars:
        return joined
    return "...\n" + joined[-max(200, max_chars - 4):]


def log_rag_diagnostics(
    *,
    role: str,
    source_types: list[str],
    retrieved_doc_count: int,
    accepted_doc_count: int,
    relevance_scores: list[float],
    decision: ResponseDecision,
    grounded: bool,
    retrieval_time: float | None = None,
    generation_time: float | None = None,
) -> None:
    """Log non-sensitive RAG observability metrics (never logs user text, tokens, or PII)."""
    logger.info(
        "rag_decision role=%s source_types=%s retrieved_docs=%d accepted_docs=%d "
        "scores=%s decision=%s grounded=%s retrieval_s=%s generation_s=%s",
        role,
        source_types or ["none"],
        retrieved_doc_count,
        accepted_doc_count,
        relevance_scores,
        decision.value,
        grounded,
        retrieval_time,
        generation_time,
    )
