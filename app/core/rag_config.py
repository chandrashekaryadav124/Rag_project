import os
from dataclasses import dataclass


def _parse_bool(env_name: str, default: bool) -> bool:
    raw = os.getenv(env_name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_float(env_name: str, default: float, min_val: float, max_val: float) -> float:
    raw = os.getenv(env_name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return max(min_val, min(max_val, value))


def _parse_int(env_name: str, default: int, min_val: int, max_val: int) -> int:
    raw = os.getenv(env_name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(min_val, min(max_val, value))


@dataclass(frozen=True)
class RagSettings:
    """Configurable controls for strict domain validation and retrieval grounding."""

    strict_rag_mode: bool = True
    domain_validation_enabled: bool = True
    min_similarity_threshold: float = 0.34
    domain_semantic_threshold: float = 0.24
    min_relevant_docs: int = 1
    max_context_chars: int = 12000
    max_structured_chars: int = 8000
    max_history_chars: int = 2500
    retrieval_top_k: int = 4


def get_rag_settings() -> RagSettings:
    """Load current RAG grounding configuration from environment variables."""
    return RagSettings(
        strict_rag_mode=_parse_bool("RAG_STRICT_MODE", True),
        domain_validation_enabled=_parse_bool("RAG_DOMAIN_VALIDATION_ENABLED", True),
        min_similarity_threshold=_parse_float("RAG_MIN_SIMILARITY_THRESHOLD", 0.34, 0.0, 1.0),
        domain_semantic_threshold=_parse_float("RAG_DOMAIN_SEMANTIC_THRESHOLD", 0.24, 0.0, 1.0),
        min_relevant_docs=_parse_int("RAG_MIN_RELEVANT_DOCS", 1, 0, 10),
        max_context_chars=_parse_int("RAG_MAX_CONTEXT_CHARS", 12000, 1000, 50000),
        max_structured_chars=_parse_int("RAG_MAX_STRUCTURED_CHARS", 8000, 500, 30000),
        max_history_chars=_parse_int("RAG_MAX_HISTORY_CHARS", 2500, 300, 15000),
        retrieval_top_k=_parse_int("RAG_RETRIEVAL_TOP_K", 4, 1, 20),
    )
