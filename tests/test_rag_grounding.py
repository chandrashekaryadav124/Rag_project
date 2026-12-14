import logging
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.core.rag_config import get_rag_settings
from app.core.rag_grounding import (
    DOMAIN_REJECTED_MESSAGE,
    ResponseDecision,
)
from app.core.security import UserPrincipal, UserRole
from app.generation import generate_answer
from app.orchestration.hybrid_generation import generate_hybrid_answer
from app.orchestration.hybrid_retrieval import retrieve_hybrid_context
from main import app


client = TestClient(app)


def _principal(role: UserRole, user_id: str = "USR-TEST") -> UserPrincipal:
    return UserPrincipal(user_id=user_id, role=role, is_active=True)


def _dev_headers(user_id: str, role: str) -> dict[str, str]:
    return {"X-Dev-User-Id": user_id, "X-Dev-Role": role}


@pytest.fixture
def mock_session_store(monkeypatch):
    sessions: dict[str, list[dict]] = {}

    def _get_or_create(principal, session_id=None):
        if session_id and session_id.startswith("other-"):
            raise PermissionError("Conversation session not found or not owned by this user.")
        sid = session_id or f"sess-{principal.user_id}"
        sessions.setdefault(sid, [])
        return {"id": sid}

    def _get_recent(principal, session_id, limit=10):
        return list(sessions.get(session_id, []))[-limit:]

    def _save(principal, session_id, message_type, content):
        entry = {"message_type": message_type, "content": content}
        sessions.setdefault(session_id, []).append(entry)
        return entry

    monkeypatch.setattr("app.orchestration.hybrid_generation.get_or_create_session", _get_or_create)
    monkeypatch.setattr("app.orchestration.hybrid_generation.get_recent_messages", _get_recent)
    monkeypatch.setattr("app.orchestration.hybrid_generation.save_message", _save)
    return sessions


# ---------------------------------------------------------------------------
# A. Out-of-domain questions -> DOMAIN_REJECTED
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "question",
    [
        "What is Python?",
        "Explain quantum physics.",
        "Who is Albert Einstein?",
        "Write a poem.",
        "What is the capital of Japan?",
    ],
)
@patch("app.generation.create_llm")
@patch("app.generation.retrieve_supabase_documents")
def test_public_faq_rejects_out_of_domain_without_llm(
    mock_retrieve,
    mock_create_llm,
    question,
):
    result = generate_answer(question)

    assert result["decision"] == ResponseDecision.DOMAIN_REJECTED.value
    assert result["grounded"] is False
    assert result["found_context"] is False
    assert result["sources"] == []
    assert result["answer"] == DOMAIN_REJECTED_MESSAGE
    mock_create_llm.assert_not_called()
    mock_retrieve.assert_not_called()


@patch("app.orchestration.hybrid_generation.create_llm")
@patch("app.orchestration.hybrid_generation.retrieve_hybrid_context")
def test_seller_default_overview_does_not_bypass_domain_rejection(
    mock_retrieval,
    mock_create_llm,
    mock_session_store,
):
    result = generate_hybrid_answer(
        principal=_principal(UserRole.SELLER, "SELLER-01"),
        question="What is Python?",
        task="seller_hybrid_overview",
    )

    assert result["decision"] == ResponseDecision.DOMAIN_REJECTED.value
    assert result["grounded"] is False
    assert result["found_context"] is False
    assert result["sources"] == []
    assert result["answer"] == DOMAIN_REJECTED_MESSAGE
    mock_create_llm.assert_not_called()
    mock_retrieval.assert_not_called()


@patch("app.orchestration.hybrid_generation.create_llm")
@patch("app.orchestration.hybrid_generation.retrieve_hybrid_context")
def test_non_keyword_out_of_domain_rejected_via_low_kb_similarity(
    mock_retrieval,
    mock_create_llm,
    mock_session_store,
):
    mock_retrieval.return_value = {
        "structured_data": None,
        "knowledge_documents": [
            {
                "id": "doc-1",
                "content": "Standard delivery takes 3-5 business days.",
                "source": "policy.pdf",
                "page": 0,
                "similarity": 0.09,
            }
        ],
    }

    result = generate_hybrid_answer(
        principal=_principal(UserRole.CUSTOMER),
        question="Who won the 1998 World Cup?",
    )

    assert result["decision"] == ResponseDecision.DOMAIN_REJECTED.value
    assert result["grounded"] is False
    assert result["found_context"] is False
    assert result["sources"] == []
    mock_create_llm.assert_not_called()


# ---------------------------------------------------------------------------
# B. In-domain questions with relevant docs -> GROUNDED_ANSWER
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "role, question, doc_content, doc_source",
    [
        (
            UserRole.CUSTOMER,
            "How do I track an order?",
            "Track your order status inside My Orders using your tracking link.",
            "02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf",
        ),
        (
            UserRole.SELLER,
            "How can a seller add a product?",
            "Approved sellers add listings in seller_products with SKU, price, and stock.",
            "01_Seller_Policies_Catalog_and_Fulfillment_BASELINE_v1_0.pdf",
        ),
        (
            UserRole.CUSTOMER,
            "What is the payment process?",
            "AI Commerce supports UPI, debit/credit cards, net banking, and cash on delivery.",
            "02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf",
        ),
    ],
)
@patch("app.orchestration.hybrid_generation.create_llm")
@patch("app.orchestration.hybrid_generation.retrieve_hybrid_context")
def test_in_domain_questions_with_relevant_docs_return_grounded_answer(
    mock_retrieval,
    mock_create_llm,
    mock_session_store,
    role,
    question,
    doc_content,
    doc_source,
):
    mock_retrieval.return_value = {
        "structured_data": None,
        "knowledge_documents": [
            {
                "id": "doc-1234",
                "content": doc_content,
                "source": doc_source,
                "page": 1,
                "similarity": 0.54,
                "metadata": {"role": role.value, "source_file": doc_source, "page_label": "2"},
            }
        ],
    }
    mock_model = MagicMock()
    mock_model.invoke.return_value.content = f"Grounded response: {doc_content}"
    mock_create_llm.return_value = mock_model

    result = generate_hybrid_answer(
        principal=_principal(role),
        question=question,
    )

    assert result["decision"] == ResponseDecision.GROUNDED_ANSWER.value
    assert result["grounded"] is True
    assert result["found_context"] is True
    assert result["sources"][0]["document_id"] == "doc-1234"
    assert result["sources"][0]["similarity"] == 0.54
    assert result["sources"][0]["metadata"]["source_file"] == doc_source
    mock_model.invoke.assert_called_once()


# ---------------------------------------------------------------------------
# C. In-domain questions without relevant docs -> NO_RELEVANT_CONTEXT
# ---------------------------------------------------------------------------


@patch("app.generation.create_llm")
@patch("app.generation.retrieve_supabase_documents")
def test_in_domain_question_without_docs_returns_no_relevant_context(
    mock_retrieve,
    mock_create_llm,
):
    mock_retrieve.return_value = []

    result = generate_answer("What is MerchAI's return policy?")

    assert result["decision"] == ResponseDecision.NO_RELEVANT_CONTEXT.value
    assert result["grounded"] is False
    assert result["found_context"] is False
    assert result["sources"] == []
    assert "return policy" in result["answer"]
    assert "MerchAI knowledge base" in result["answer"]
    mock_create_llm.assert_not_called()


@patch("app.orchestration.hybrid_generation.create_llm")
@patch("app.orchestration.hybrid_generation.retrieve_hybrid_context")
def test_in_domain_question_with_low_similarity_returns_no_relevant_context(
    mock_retrieval,
    mock_create_llm,
    mock_session_store,
):
    mock_retrieval.return_value = {
        "structured_data": None,
        "knowledge_documents": [
            {
                "id": "doc-low",
                "content": "Unrelated chunk mentioning general policies.",
                "source": "policy.pdf",
                "similarity": 0.28,
            }
        ],
    }

    result = generate_hybrid_answer(
        principal=_principal(UserRole.CUSTOMER),
        question="What is the warranty policy for drones?",
    )

    assert result["decision"] == ResponseDecision.NO_RELEVANT_CONTEXT.value
    assert result["grounded"] is False
    assert result["found_context"] is False
    assert result["sources"] == []
    mock_create_llm.assert_not_called()


# ---------------------------------------------------------------------------
# D. Partial evidence -> PARTIAL_GROUNDED_ANSWER
# ---------------------------------------------------------------------------


@patch("app.orchestration.hybrid_generation.create_llm")
@patch("app.orchestration.hybrid_generation.retrieve_hybrid_context")
def test_partial_evidence_triggers_partial_grounded_answer(
    mock_retrieval,
    mock_create_llm,
    mock_session_store,
):
    mock_retrieval.return_value = {
        "structured_data": None,
        "knowledge_documents": [
            {
                "id": "doc-ret",
                "content": "Returns are allowed within 10 calendar days of delivery.",
                "source": "02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf",
                "page": 0,
                "similarity": 0.61,
            }
        ],
    }
    mock_model = MagicMock()
    mock_model.invoke.return_value.content = (
        "Returns are allowed within 10 calendar days. "
        "Cryptocurrency cashback policy information is not available in the knowledge base."
    )
    mock_create_llm.return_value = mock_model

    result = generate_hybrid_answer(
        principal=_principal(UserRole.CUSTOMER),
        question="What is the return policy and what is the cryptocurrency cashback policy?",
    )

    assert result["decision"] == ResponseDecision.PARTIAL_GROUNDED_ANSWER.value
    assert result["grounded"] is True
    assert result["found_context"] is True
    assert len(result["missing_topics"]) == 1
    sent_system_prompt = mock_model.invoke.call_args[0][0].to_messages()[0].content
    assert "PARTIAL EVIDENCE MODE" in sent_system_prompt


# ---------------------------------------------------------------------------
# E. Role-based security, public FAQ isolation & cross-user isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "endpoint, allowed_role",
    [
        ("/api/v1/hybrid-chat", UserRole.CUSTOMER),
        ("/api/v1/seller/hybrid-chat", UserRole.SELLER),
        ("/api/v1/support/hybrid-chat", UserRole.SUPPORT),
        ("/api/v1/operations/hybrid-chat", UserRole.OPERATIONS),
        ("/api/v1/admin/hybrid-chat", UserRole.ADMIN),
    ],
)
@patch("app.orchestration.hybrid_generation.create_llm")
@patch("app.orchestration.document_retrieval.retrieve_supabase_documents")
def test_all_five_role_endpoints_filter_kb_by_authorized_role(
    mock_supabase_retrieve,
    mock_create_llm,
    mock_session_store,
    monkeypatch,
    endpoint,
    allowed_role,
):
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("AUTH_PROVIDER", "development")
    monkeypatch.setattr(
        "app.orchestration.hybrid_retrieval.retrieve_role_data",
        lambda **kwargs: [{"metric": 10}],
    )
    mock_supabase_retrieve.return_value = [
        {
            "id": f"doc-{allowed_role.value}",
            "content": f"Authorized guidance for {allowed_role.value} order and policy tracking.",
            "source": f"{allowed_role.value}_kb.pdf",
            "page": 0,
            "similarity": 0.55,
        }
    ]
    mock_model = MagicMock()
    mock_model.invoke.return_value.content = f"Role-isolated answer for {allowed_role.value}."
    mock_create_llm.return_value = mock_model

    resp = client.post(
        endpoint,
        headers=_dev_headers(f"USR-{allowed_role.value}", allowed_role.value),
        json={"question": "Show my authorized order and policy summary"},
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["role"] == allowed_role.value
    assert body["decision"] == ResponseDecision.GROUNDED_ANSWER.value
    assert body["grounded"] is True
    mock_supabase_retrieve.assert_called_once()
    assert mock_supabase_retrieve.call_args.kwargs["role"] == allowed_role.value.upper()


@patch("app.generation.create_llm")
@patch("app.generation.retrieve_supabase_documents")
def test_public_faq_queries_only_customer_role_never_private_roles(
    mock_supabase_retrieve,
    mock_create_llm,
):
    mock_supabase_retrieve.return_value = [
        {
            "id": "pub-1",
            "content": "Returns can be requested within 10 calendar days.",
            "source": "02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf",
            "page": 1,
            "similarity": 0.62,
        }
    ]
    mock_model = MagicMock()
    mock_model.invoke.return_value.content = "Returns are allowed within 10 days."
    mock_create_llm.return_value = mock_model

    resp = client.post("/chat", json={"question": "What is the return policy?"})

    assert resp.status_code == 200
    assert resp.json()["decision"] == ResponseDecision.GROUNDED_ANSWER.value
    mock_supabase_retrieve.assert_called_once()
    assert mock_supabase_retrieve.call_args.kwargs["role"] == "CUSTOMER"


def test_cross_user_session_blocked_even_on_out_of_domain_question(mock_session_store):
    with pytest.raises(PermissionError, match="not owned by this user"):
        generate_hybrid_answer(
            principal=_principal(UserRole.CUSTOMER, "USER-A"),
            question="What is Python?",
            session_id="other-user-session",
        )


# ---------------------------------------------------------------------------
# F. Follow-up questions
# ---------------------------------------------------------------------------


@patch("app.orchestration.hybrid_generation.create_llm")
@patch("app.orchestration.hybrid_generation.retrieve_hybrid_context")
def test_followup_question_resolves_prior_user_context_without_assistant_facts(
    mock_retrieval,
    mock_create_llm,
    mock_session_store,
):
    mock_retrieval.return_value = {
        "structured_data": None,
        "knowledge_documents": [
            {
                "id": "doc-ret-1",
                "content": "Refund processing takes 7-10 business days after approval.",
                "source": "02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf",
                "page": 2,
                "similarity": 0.58,
            }
        ],
    }
    mock_model = MagicMock()
    mock_model.invoke.return_value.content = "Returns are allowed within 10 days."
    mock_create_llm.return_value = mock_model

    first = generate_hybrid_answer(
        principal=_principal(UserRole.CUSTOMER, "USR-FOLLOW"),
        question="How can I return a product?",
        session_id="sess-follow",
    )
    assert first["decision"] == ResponseDecision.GROUNDED_ANSWER.value

    mock_model.invoke.return_value.content = "Refunds take 7-10 business days after approval."
    followup = generate_hybrid_answer(
        principal=_principal(UserRole.CUSTOMER, "USR-FOLLOW"),
        question="How long does it take?",
        session_id="sess-follow",
    )

    assert followup["decision"] == ResponseDecision.GROUNDED_ANSWER.value
    assert followup["grounded"] is True
    # Retrieval query for turn 2 should include prior USER question context, not assistant reply.
    retrieval_question_arg = mock_retrieval.call_args.kwargs["question"]
    assert "return a product" in retrieval_question_arg.lower()
    assert "how long does it take" in retrieval_question_arg.lower()


# ---------------------------------------------------------------------------
# G. Infrastructure & LLM failure handling + Config + Diagnostics
# ---------------------------------------------------------------------------


@patch("app.orchestration.hybrid_retrieval.retrieve_authorized_documents")
def test_vector_db_unavailable_raises_runtime_error_not_domain_rejected(
    mock_doc_retrieve,
    mock_session_store,
    monkeypatch,
):
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("AUTH_PROVIDER", "development")
    mock_doc_retrieve.side_effect = RuntimeError("Vector knowledge base is temporarily unavailable.")

    resp = client.post(
        "/api/v1/hybrid-chat",
        headers=_dev_headers("CUST-1", "customer"),
        json={"question": "What is the return policy?"},
    )

    assert resp.status_code == 503
    assert "unavailable" in resp.json()["detail"].lower()


@patch("app.orchestration.hybrid_retrieval.retrieve_role_data")
def test_mysql_unavailable_raises_503_in_hybrid_chat(
    mock_sql_retrieve,
    mock_session_store,
    monkeypatch,
):
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("AUTH_PROVIDER", "development")
    mock_sql_retrieve.side_effect = ConnectionError("MySQL connection refused")

    with pytest.raises(RuntimeError, match="unavailable"):
        retrieve_hybrid_context(
            principal=_principal(UserRole.SELLER),
            question="Show my store analytics",
            task="seller_hybrid_overview",
        )


@patch("app.orchestration.hybrid_generation.create_llm")
@patch("app.orchestration.hybrid_generation.retrieve_hybrid_context")
def test_llm_timeout_returns_504_and_preserves_session_integrity(
    mock_retrieval,
    mock_create_llm,
    mock_session_store,
    monkeypatch,
):
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("AUTH_PROVIDER", "development")
    mock_retrieval.return_value = {
        "structured_data": None,
        "knowledge_documents": [
            {
                "id": "doc-1",
                "content": "Return requests are supported within 10 calendar days.",
                "source": "policy.pdf",
                "similarity": 0.65,
            }
        ],
    }
    mock_model = MagicMock()
    mock_model.invoke.side_effect = TimeoutError("Groq request timed out")
    mock_create_llm.return_value = mock_model

    resp = client.post(
        "/api/v1/hybrid-chat",
        headers=_dev_headers("CUST-TIMEOUT", "customer"),
        json={"question": "What is the return policy?"},
    )

    assert resp.status_code == 504
    assert mock_session_store.get("sess-CUST-TIMEOUT", []) == []


def test_rag_config_overrides_and_diagnostics_never_log_sensitive_content(
    monkeypatch,
    caplog,
    mock_session_store,
):
    monkeypatch.setenv("RAG_MIN_SIMILARITY_THRESHOLD", "0.75")
    monkeypatch.setenv("RAG_MAX_CONTEXT_CHARS", "1500")
    monkeypatch.setenv("RAG_STRICT_MODE", "true")
    cfg = get_rag_settings()
    assert cfg.min_similarity_threshold == 0.75
    assert cfg.max_context_chars == 1500
    assert cfg.strict_rag_mode is True

    with patch("app.orchestration.hybrid_generation.retrieve_hybrid_context") as mock_ret, patch(
        "app.orchestration.hybrid_generation.create_llm"
    ) as mock_llm:
        mock_ret.return_value = {
            "structured_data": None,
            "knowledge_documents": [
                {
                    "id": "doc-mid",
                    "content": "Returns take 10 days.",
                    "source": "policy.pdf",
                    "similarity": 0.55,
                }
            ],
        }
        with caplog.at_level(logging.INFO, logger="app.rag"):
            result = generate_hybrid_answer(
                principal=_principal(UserRole.CUSTOMER, "SECRET-USER-TOKEN-999"),
                question="What is the return policy for order ORD-SECRET-123?",
            )

    assert result["decision"] == ResponseDecision.NO_RELEVANT_CONTEXT.value
    mock_llm.assert_not_called()
    assert "decision=NO_RELEVANT_CONTEXT" in caplog.text
    assert "SECRET-USER-TOKEN-999" not in caplog.text
    assert "ORD-SECRET-123" not in caplog.text
