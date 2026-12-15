# MerchAI — Role-Based Hybrid RAG System (Phase 2)

A FastAPI + LangChain + Supabase `pgvector` + MySQL role-based Hybrid RAG service for the **MerchAI / AI Commerce** platform. It answers policy, SOP, and live operational questions across five RBAC roles (`CUSTOMER`, `SELLER`, `SUPPORT`, `OPERATIONS`, `ADMIN`) plus a public customer FAQ endpoint (`/chat`), enforcing strict domain validation and retrieval-grounded answers.

---

## What Was Built Since Week 3

1. **Migrated Vector Ingestion & Retrieval to Supabase `pgvector` + ONNX Embeddings**:
   - Replaced local ChromaDB + PyTorch (`sentence-transformers`) with `onnxruntime` + `tokenizers` in [app/core/embeddings.py](app/core/embeddings.py) (`sentence-transformers/all-MiniLM-L6-v2`, 384 dims) and Supabase RPC `match_knowledge_documents` in [app/supabase_retrieval.py](app/supabase_retrieval.py).
   - Built [app/ingestion.py](app/ingestion.py) using LangChain `PyPDFLoader` and `RecursiveCharacterTextSplitter` to load PDFs directly from role folders in `data/` without hardcoded KB text.
2. **Created Role-Specific Knowledge Base PDFs for All 5 Roles**:
   - Added baseline policy/SOP/governance PDFs for `SELLER`, `SUPPORT`, `OPERATIONS`, and `ADMIN` alongside the existing `CUSTOMER` PDFs (`6` PDFs, `38` pages total).
3. **Implemented Role-Based Hybrid SQL + RAG Orchestration & Session Memory**:
   - Added 5 role-scoped hybrid chat endpoints (`/api/v1/hybrid-chat`, `/api/v1/seller/hybrid-chat`, `/api/v1/support/hybrid-chat`, `/api/v1/operations/hybrid-chat`, `/api/v1/admin/hybrid-chat`) and conversation session persistence in Supabase (`conversation_sessions` / `conversation_messages`) via [app/orchestration/hybrid_generation.py](app/orchestration/hybrid_generation.py) and [app/api/session_routes.py](app/api/session_routes.py).
   - Added confidential server-side SQL analytics (including 3-year YoY metrics and anonymized aggregate customer counts for sellers) via [app/orchestration/role_retrieval.py](app/orchestration/role_retrieval.py).
4. **Added Strict Domain Validation & Centralized Response Decision Layer**:
   - Built [app/core/rag_config.py](app/core/rag_config.py) and [app/core/rag_grounding.py](app/core/rag_grounding.py) to classify every query into `DOMAIN_REJECTED`, `NO_RELEVANT_CONTEXT`, `GROUNDED_ANSWER`, or `PARTIAL_GROUNDED_ANSWER`, resolve multi-turn follow-up queries using prior user turns only, preserve `document_id` + `similarity` metadata, and return safe `503`/`504` responses on infrastructure failures.

---

## Chunking, Embedding & Grounding Configuration

| Parameter / Component | Value / Implementation | Location |
|---|---|---|
| **PDF Loader** | `PyPDFLoader` (`langchain_community.document_loaders`) | [app/ingestion.py](app/ingestion.py) |
| **Text Splitter** | `RecursiveCharacterTextSplitter` (`separators=["\n\n", "\n", ". ", " ", ""]`) | [app/ingestion.py](app/ingestion.py) |
| **Chunk Size** | `1000` characters | [app/ingestion.py](app/ingestion.py) |
| **Chunk Overlap** | `150` characters | [app/ingestion.py](app/ingestion.py) |
| **Embedding Model** | `sentence-transformers/all-MiniLM-L6-v2` (`384` dims, normalized) | [app/core/embeddings.py](app/core/embeddings.py) |
| **Vector Store** | Supabase `pgvector` (`knowledge_documents` + `match_knowledge_documents`) | [app/supabase_retrieval.py](app/supabase_retrieval.py) |
| **Top-K Retrieval (`RAG_RETRIEVAL_TOP_K`)** | `4` chunks per query | [app/core/rag_config.py](app/core/rag_config.py) |
| **Similarity Threshold (`RAG_MIN_SIMILARITY_THRESHOLD`)** | `0.34` (calibrated against live in-domain `0.416–0.632` vs OOD `-0.013–0.156`) | [app/core/rag_config.py](app/core/rag_config.py) |
| **Domain Semantic Threshold (`RAG_DOMAIN_SEMANTIC_THRESHOLD`)** | `0.24` (used when query has no explicit domain keyword) | [app/core/rag_config.py](app/core/rag_config.py) |
| **Strict Grounding Mode (`RAG_STRICT_MODE`)** | `true` (blocks LLM generation if 0 chunks meet threshold & no matching SQL) | [app/core/rag_config.py](app/core/rag_config.py) |
| **Context Size Caps** | `12000` chars (docs), `8000` chars (SQL), `2500` chars (history) | [app/core/rag_config.py](app/core/rag_config.py) |
| **LLM** | Groq `ChatGroq` (`openai/gpt-oss-120b`, `temperature=0`) | [app/generation.py](app/generation.py) |

### Knowledge Base Documents & Stored Chunks

| Role Scope | Folder | PDF File Name | Pages | Chunks (Fresh `--dry-run`) | Chunks Stored in Supabase |
|---|---|---|---:|---:|---:|
| `CUSTOMER` | `data/customers_KB/` | `01_Customer_Knowledge_Base_Data_and_RAG_Guidelines.pdf` | 27 | 91 | 91 |
| `CUSTOMER` | `data/customers_KB/` | `02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf` | 4 | 13 | 13 |
| `SELLER` | `data/sellers_KB/` | `01_Seller_Policies_Catalog_and_Fulfillment_BASELINE_v1_0.pdf` | 2 | 5 | 5 |
| `SUPPORT` | `data/support_KB/` | `01_Support_SOP_Tickets_Returns_and_Escalation_BASELINE_v1_0.pdf` | 2 | 4 | 4 |
| `OPERATIONS` | `data/operations_KB/` | `01_Operations_Inventory_and_Logistics_SLA_BASELINE_v1_0.pdf` | 1 | 3 | 4 |
| `ADMIN` | `data/admin_KB/` | `01_Admin_Governance_RBAC_and_Analytics_BASELINE_v1_0.pdf` | 2 | 4 | 4 |
| **Total** | **5 Role Folders** | **6 PDFs** | **38** | **120** | **121** |

> *Note*: Supabase currently holds `4` chunks for `OPERATIONS` from the initial ingestion pass (`121` total), while re-running `python -m app.ingestion --role OPERATIONS --replace` with `RecursiveCharacterTextSplitter` yields `3` chunks (`120` total).

---

## Repository File Layout

```text
ecommerce-role-rag/
├── main.py                              # FastAPI app, CORS, /health, /chat, 5 role hybrid endpoints, /ui tester
├── requirements.txt                     # Python dependencies (FastAPI, LangChain, Groq, Supabase, MySQL, ONNX, pypdf)
├── data/
│   ├── customers_KB/                    # 2 Customer KB & policy PDFs
│   ├── sellers_KB/                      # Seller catalog & fulfillment PDF
│   ├── support_KB/                      # Support ticket & escalation SOP PDF
│   ├── operations_KB/                   # Inventory & logistics SLA PDF
│   └── admin_KB/                        # Admin governance & RBAC PDF
├── app/
│   ├── ingestion.py                     # PyPDFLoader + RecursiveCharacterTextSplitter + Supabase pgvector upsert CLI
│   ├── generation.py                    # Public /chat strict RAG answer pipeline
│   ├── supabase_retrieval.py            # Role-filtered Supabase pgvector RPC retrieval
│   ├── database.py                      # Pooled MySQL connection + SSL health check
│   ├── authorized_*_sql.py              # 5 server-side role-scoped MySQL query modules (customer/seller/support/ops/admin)
│   ├── api/
│   │   ├── role_data.py                 # Direct RBAC SQL endpoints (/api/v1/role-data/*)
│   │   └── session_routes.py            # Conversation session APIs (/api/v1/conversations/*)
│   ├── core/
│   │   ├── auth.py / auth_provider.py   # Fail-closed Phase I JWT auth + dev-header toggle
│   │   ├── embeddings.py                # 384-dim all-MiniLM-L6-v2 ONNX / HF embedder
│   │   ├── permissions.py / security.py # Principal validation & RBAC permission matrix
│   │   ├── prompts.py                   # System/human prompts enforcing INR formatting & strict grounding
│   │   ├── rag_config.py                # Threshold, context-limit, and strict-mode settings
│   │   ├── rag_grounding.py             # Decision layer (DOMAIN_REJECTED/NO_RELEVANT_CONTEXT/GROUNDED/PARTIAL)
│   │   └── supabase_client.py           # Supabase client & health probe
│   └── orchestration/
│       ├── document_retrieval.py        # Role-enforced KB vector retrieval wrapper
│       ├── role_retrieval.py            # Task dispatcher for authorized SQL queries
│       ├── hybrid_retrieval.py          # Concurrent SQL + vector retrieval
│       ├── hybrid_generation.py         # Multi-turn hybrid RAG orchestration
│       └── session_management.py / conversation_memory.py
├── docs/
│   └── v0_4_evaluation_log.md           # Captured live logs (ingestion dry-run, Supabase counts, 10Q trace)
└── tests/                               # 140 automated unit & API integration tests
```

---

## Setup & Local Execution

### 1. Create Environment & Install Dependencies

```powershell
python -m venv my_rag_env
.\my_rag_env\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure `.env`

Create a `.env` file in the project root (never commit `.env`):

```env
APP_ENV=development
AUTH_PROVIDER=development
PHASE1_API_BASE_URL=https://merchai-backend.onrender.com
ALLOWED_ORIGINS=http://localhost:3000,http://127.0.0.1:3000

SUPABASE_URL=https://<your-project>.supabase.co
SUPABASE_SECRET_KEY=<your-supabase-service-role-key>

MYSQL_HOST=<your-mysql-host>
MYSQL_PORT=3306
MYSQL_USER=<your-mysql-user>
MYSQL_PASSWORD=<your-mysql-password>
MYSQL_DATABASE=<your-mysql-database>
MYSQL_SSL_CA=certificate/ca.pem

GROQ_API_KEY=<your-groq-api-key>
GROQ_MODEL=openai/gpt-oss-120b

# Optional RAG grounding overrides (shown with defaults)
RAG_STRICT_MODE=true
RAG_DOMAIN_VALIDATION_ENABLED=true
RAG_MIN_SIMILARITY_THRESHOLD=0.34
RAG_DOMAIN_SEMANTIC_THRESHOLD=0.24
RAG_MIN_RELEVANT_DOCS=1
RAG_RETRIEVAL_TOP_K=4
RAG_MAX_CONTEXT_CHARS=12000
```

*(In production, set `APP_ENV=production` and `AUTH_PROVIDER=phase1`; development header auth is automatically disabled.)*

### 3. Ingest PDFs into Supabase `pgvector`

```powershell
# Preview pages and chunk counts without writing to Supabase
.\my_rag_env\Scripts\python.exe -m app.ingestion --dry-run

# Embed and upsert all 5 roles into Supabase knowledge_documents
.\my_rag_env\Scripts\python.exe -m app.ingestion
```

### 4. Start the API Server & Run Tests

```powershell
# Run FastAPI server
.\my_rag_env\Scripts\uvicorn.exe main:app --host 0.0.0.0 --port 8000 --reload

# Run automated test suite (140 tests)
.\my_rag_env\Scripts\python.exe -m pytest -v
```

### Example API Run

Request (`POST /chat` or `POST /api/v1/hybrid-chat` with `X-Dev-User-Id` / `X-Dev-Role` in dev or `Authorization: Bearer <jwt>` in prod):

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the return policy?"}'
```

Observed Response (`1.55s`, `HTTP 200`):

```json
{
  "question": "What is the return policy?",
  "answer": "The return policy allows you to request a return within 10 calendar days of delivery for items marked returnable, subject to condition and shipping cost rules...",
  "sources": [
    {
      "source": "02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf",
      "page": 0,
      "document_id": "2a7f548a-6eb5-4aa5-a35c-1038029517f2",
      "similarity": 0.6324
    }
  ],
  "found_context": true,
  "decision": "GROUNDED_ANSWER",
  "grounded": true,
  "missing_topics": [],
  "response_time": 1.55,
  "role": "customer"
}
```

---

## 10-Question Live Evaluation Table

All 10 queries were executed live against Supabase `pgvector` + Groq (`openai/gpt-oss-120b`) on `2026-12-15` (see raw scores & trace in [docs/v0_4_evaluation_log.md](docs/v0_4_evaluation_log.md)).

| # | Role / Endpoint | Question | Retrieved Source & Similarity Scores | Short Actual Answer Snippet | Expected Result | Status |
|---:|---|---|---|---|---|---|
| 1 | `PUBLIC` (`/chat`) | What is the return policy? | `02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf` (pp. 1–3) · `[0.6324, 0.5635, 0.5164, 0.5087]` | *"The return policy allows you to request a return within 10 calendar days of delivery... Estimated 7–10 business days for the refund..."* | `GROUNDED_ANSWER` detailing 10-day window & 7–10 day refund | **PASS** |
| 2 | `CUSTOMER` (`/api/v1/hybrid-chat`) | How can I track my order? | `02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf` (pp. 2–3) · `[0.4859, 0.4529, 0.3874]` *(dropped `0.3110`)* | *"Open the AI Commerce app and go to My Orders. Tap the order... Check the Shipment Status section for the current status and any tracking number..."* | `GROUNDED_ANSWER` with in-app tracking steps | **PASS** |
| 3 | `SELLER` (`/api/v1/seller/hybrid-chat`) | How do I add a product as a seller? | `01_Seller_Policies_Catalog_and_Fulfillment_BASELINE_v1_0.pdf` (p. 1) · `[0.5245, 0.4124, 0.3880]` *(dropped `0.3359`)* | *"Confirm approval... Navigate to Product Catalog -> Add New Product. Enter SKU, Product ID, Selling Price (₹), Discount Price (₹), Stock Quantity..."* | `GROUNDED_ANSWER` with seller onboarding & `seller_products` rules | **PASS** |
| 4 | `SUPPORT` (`/api/v1/support/hybrid-chat`) | How do I handle customer complaints? | `01_Support_SOP_Tickets_Returns_and_Escalation_BASELINE_v1_0.pdf` (pp. 1–2) · `[0.4163, 0.3441]` *(dropped `0.3237, 0.3169`)* | *"Gather case details (Ticket ID, Order ID)... Classify complaint (Return/Refund, Payment, Shipment)... Escalate to Operations or Admin per SOP."* | `GROUNDED_ANSWER` with support triage & escalation workflow | **PASS (Weak Borderline Score)** |
| 5 | `OPERATIONS` (`/api/v1/operations/hybrid-chat`) | How can I manage inventory? | `01_Operations_Inventory_and_Logistics_SLA_BASELINE_v1_0.pdf` (p. 1) · `[0.4595, 0.4325, 0.4217]` *(dropped `0.1825`)* | *"Pull the latest inventory_history snapshot, compare available_quantity vs reserved_quantity, flag ratio > 0.8, and process reverse-logistics restocks."* | `GROUNDED_ANSWER` with inventory snapshot & SLA steps | **PASS** |
| 6 | `ADMIN` (`/api/v1/admin/hybrid-chat`) | What are RBAC governance rules? | `01_Admin_Governance_RBAC_and_Analytics_BASELINE_v1_0.pdf` (p. 1) · `[0.5677, 0.3452]` *(dropped `0.2695, 0.1901`)* | *"RBAC governance defines five server-side roles... In production authentication is fail-closed via Phase I (/api/v1/auth/me); every SQL and vector search is scoped to UserPrincipal."* | `GROUNDED_ANSWER` summarizing 5-role RBAC & fail-closed auth | **PASS** |
| 7 | `PUBLIC` (`/chat`) | What is Python? | None retrieved (`0` sources; raw KB similarity was `[0.1213, 0.0490, 0.0399, 0.0365]`) | *"I'm designed to assist with MerchAI and e-commerce-related questions. I couldn't answer that because it is outside my supported knowledge domain..."* | `DOMAIN_REJECTED` with zero LLM call (`0.0s`) | **PASS** |
| 8 | `CUSTOMER` (`/api/v1/hybrid-chat`) | What is the warranty policy for drones? | `02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf` (p. 1) · `[0.3806]` *(dropped `0.2843, 0.2839, 0.2757`)* | *"The warranty policy for drones is not available in the current knowledge base... No specific warranty terms for drones are included."* | `NO_RELEVANT_CONTEXT` (`sources=[]`, no LLM call) | **FAIL (Decision Gate False Positive)** |
| 9 | `CUSTOMER` (`/api/v1/hybrid-chat`) | What is the return policy and what is the cryptocurrency cashback policy? | `02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf` (pp. 1–3) · `[0.4611, 0.4120, 0.3845, 0.3527]` | *"Our return policy allows returns within 10 calendar days... Note: The knowledge base does not contain any details about a cryptocurrency cashback policy..."* | `PARTIAL_GROUNDED_ANSWER` with `missing_topics` flagged | **PASS** |
| 10a | `CUSTOMER` (Standalone, no history) | How long does it take? | `02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf` (p. 2) · `[0.3644]` *(dropped `0.3081, 0.2555, 0.2496`)* | *"Refunds are typically processed within 7–10 business days after the return is approved..."* | Should not guess missing intent without context (`NO_RELEVANT_CONTEXT` / clarification) | **FAIL / WEAK (Ambiguous Standalone)** |
| 10b | `CUSTOMER` (Follow-up after Q *"How can I return a product?"*) | How long does it take? | `02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf` (pp. 1–3) · `[0.5727, 0.5283, 0.5204, 0.5022]` | *"Refunds are processed within 7–10 business days after the return is approved and the refund is initiated..."* | `GROUNDED_ANSWER` resolved via conversation context | **PASS (With Context)** |

---

## Honest Failure & Weak-Case Analysis

1. **Question 8 (`"What is the warranty policy for drones?"`) — Decision Gate False Positive (Borderline `0.3806`)**:
   - **What happened**: The top chunk from `02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf` scored `0.3806`, just above `RAG_MIN_SIMILARITY_THRESHOLD = 0.34`, while the next 3 chunks scored `0.2843`, `0.2839`, and `0.2757`. Because `>= 1` chunk cleared `0.34`, the decision gate routed it to `GROUNDED_ANSWER` and invoked Groq (`10.61s`), even though the KB contains nothing about drones or warranties.
   - **Mitigation & Root Cause**: The strict system prompt still prevented hallucination (the LLM explicitly stated the drone warranty policy is unavailable), **but** the API still marked `grounded=true` and returned a misleading `[KB]` source badge. Root cause: dense cosine similarity with `all-MiniLM-L6-v2` gives ~`0.32–0.38` when shared generic words (`"policy"`) match, and `RAG_MIN_RELEVANT_DOCS=1` lets a single borderline chunk pass without checking whether entity nouns (`drone`, `warranty`) appear in the chunk.

2. **Question 10 (`"How long does it take?"`) — Standalone Ambiguity Failure vs. Follow-Up Recovery**:
   - **Standalone (Q10a, Fail/Weak)**: Without prior conversation history, `"How long does it take?"` is completely ambiguous (it could ask about shipping time, return window, seller onboarding approval, or refund posting). One chunk mentioning `"7-10 business days"` hit `0.3644 >= 0.34` (chunks 2–4 scored `0.3081, 0.2555, 0.2496`), so the system guessed the user was asking about refunds and marked it `GROUNDED_ANSWER` instead of asking for clarification.
   - **Follow-up (Q10b, Pass)**: When asked inside an active session right after `"How can I return a product?"`, `resolve_followup_query()` rewrote the retrieval query using the prior **user** message only (`"How can I return a product? How long does it take?"`). That lifted cosine similarity across all 4 chunks from `0.3644` up to **`0.5727 / 0.5283 / 0.5204 / 0.5022`** and retrieved the exact return & refund sections cleanly.

3. **Question 4 (`"How do I handle customer complaints?"`) — Low Semantic Overlap Between Synonyms**:
   - Only 2 of 4 retrieved chunks cleared `0.34` (`0.4163` and `0.3441`; chunks 3–4 at `0.3237, 0.3169` were filtered out) because the Support SOP PDF uses `"tickets"`, `"triage"`, and `"escalations"` rather than `"complaints"`. Adding a cross-encoder reranker or hybrid BM25 + dense retrieval would strengthen recall on synonym-heavy operational queries while filtering out false positives like Q8.

---

## Automated Tests

```powershell
.\my_rag_env\Scripts\python.exe -m pytest -v
# Includes all RAG Engineer + Data Quality tests (see V0.4 Data Engineer section below)
```

---

## V0.4 Data Engineer Contribution

This section documents the separate **V0.4 Data Engineer** deliverables implemented on branch `feature/v04-data-engineer` without modifying or duplicating the existing RAG Engineer orchestration system.

### 1. What Was Built Since Week 3 (Data Engineering Scope)
- **Reusable Data Quality Tooling (`scripts/data_quality/`)**:
  - `validate_documents.py`: Audits local source PDFs for empty documents/pages, PDF header/footer boilerplate artifacts (`61` repeated banner/footer lines across `34` of `38` pages), broken hyphenated line breaks, encoding noise, whitespace normalization, and missing PDF `/CreationDate` metadata.
  - `detect_duplicates.py`: Runs SHA-256 binary PDF deduplication (`6` PDFs, `0` duplicates), cleaned chunk deduplication (`119` cleaned chunks, `0` duplicates), and live Supabase `knowledge_documents` chunk hash checks (`121` stored rows, `0` duplicates).
  - `generate_metadata_manifest.py`: Produces [docs/v0.4-data-engineer/metadata_manifest.csv](docs/v0.4-data-engineer/metadata_manifest.csv) (`121` rows, `12` standardized columns) from live Supabase rows reconciled against local PDF dates without modifying production vectors.
  - `validate_metadata.py`: Validates manifest integrity (`121/121` pass) and performs read-only Supabase metadata quality inspection (`0` missing `source`, `0` missing `created_at`, `0` invalid `role_scope`, while surfacing `121` DB rows lacking `category` / explicit `ingested_at` and `104` legacy Windows-path / Chroma keys).
  - `evaluate_retrieval.py`: Executes real 10-question top-3 retrieval evaluations directly against Supabase `pgvector` across all 5 roles and computes honest `Hit@1` and `Hit@3` metrics.
- **Non-Destructive Additive Migration Proposal**: Added [docs/v0.4-data-engineer/migration_add_metadata_columns.sql](docs/v0.4-data-engineer/migration_add_metadata_columns.sql) to add `category`, `content_hash`, `ingested_at`, `document_date`, `embedding_model`, and `processing_status` cleanly without dropping existing production data.

### 2. Actual Data Sources, Categories & Supabase Storage
- **Source Files in `data/`**: `6` role PDFs (`38` total pages) + `1` non-ingested safety guide (`data/customers_KB/README_Customer_RAG_Ingestion_and_Safety.txt`, excluded from vector storage).
- **Supabase `public.knowledge_documents` Schema**: `id`, `role_scope`, `title`, `content`, `source`, `chunk_index`, `metadata` (`jsonb`), `embedding` (`vector(384)`), `created_at` (`timestamptz`), queried via RPC `match_knowledge_documents(query_embedding, match_count, filter_role)`.
- **Manifest Metadata Schema (`12` columns)**: `document_id`, `source_filename`, `source`, `category`, `role_scope`, `ingested_at`, `document_date`, `page_number`, `chunk_id`, `content_hash`, `embedding_model`, `embedding_dimensions`.
- **Category & Chunk Statistics**: `CUSTOMER` (`customer_catalog_and_data_reference`: `91`, `customer_policies_and_faq`: `13`), `SELLER` (`seller_policies_and_catalog`: `5`), `SUPPORT` (`support_sop_and_escalations`: `4`), `OPERATIONS` (`operations_inventory_and_logistics_sla`: `4`), `ADMIN` (`admin_governance_rbac_and_analytics`: `4`) = **`121` stored chunks** (`119` chunks after `clean_page_text()` header stripping + deduplication).

### 3. Retrieval Evaluation Summary (`Hit@1` & `Hit@3`)
Evaluated across 10 real queries covering `CUSTOMER`, `SELLER`, `SUPPORT`, `OPERATIONS`, and `ADMIN` against live Supabase `pgvector`:
- **Evaluable Queries (Expected Doc Exists)**: **9 / 10** (`Q1–Q7, Q9, Q10`)
- **Corpus Coverage Gap**: **1 / 10** (`Q8`: `"How do I manage product images?"` — no image management document exists in `data/`; top similarity `0.2046`, properly reported as a gap)
- **`Hit@1` (Evaluable / All 10)**: **100.0% (9/9)** / **90.0% (9/10)**
- **`Hit@3` (Evaluable / All 10)**: **100.0% (9/9)** / **90.0% (9/10)**

### 4. Reproduction Commands (Data Quality & Evaluation)

```powershell
# 1. Validate PDFs and audit extraction/banner artifacts
.\my_rag_env\Scripts\python.exe -m scripts.data_quality.validate_documents

# 2. Check binary/document/chunk duplicates (local PDFs + live Supabase)
.\my_rag_env\Scripts\python.exe -m scripts.data_quality.detect_duplicates

# 3. Generate metadata manifest CSV
.\my_rag_env\Scripts\python.exe -m scripts.data_quality.generate_metadata_manifest

# 4. Validate manifest & audit Supabase metadata schema
.\my_rag_env\Scripts\python.exe -m scripts.data_quality.validate_metadata

# 5. Run live 10-question Supabase pgvector retrieval evaluation
.\my_rag_env\Scripts\python.exe -m scripts.data_quality.evaluate_retrieval --top-k 3

# 6. Run full test suite (includes tests/test_data_quality.py)
.\my_rag_env\Scripts\python.exe -m pytest -v
```

### 5. Data Engineer Evidence Files (`docs/v0.4-data-engineer/`)
- [Data Inventory & Supabase Verification Report](docs/v0.4-data-engineer/data_inventory_report.md)
- [Document Collection & Cleaning Report](docs/v0.4-data-engineer/cleaning_report.md)
- [Data Quality & Manifest Validation Report](docs/v0.4-data-engineer/data_quality_report.md)
- [10-Question Retrieval Evaluation & Hit@1/Hit@3 Report](docs/v0.4-data-engineer/retrieval_evaluation.md)
- [Metadata Manifest CSV (121 Chunks)](docs/v0.4-data-engineer/metadata_manifest.csv)
- [Safe Additive Metadata Migration SQL](docs/v0.4-data-engineer/migration_add_metadata_columns.sql)
- [What I Personally Built and Changed Since Week 3](docs/v0.4-data-engineer/personal_contribution.md)

### 6. Known Limitations
- Live Supabase production rows (`121`) were audited read-only and not altered (`metadata.category` remains unpopulated in DB until `migration_add_metadata_columns.sql` and a planned `--replace` ingestion run are approved).
- `SELLER`, `SUPPORT`, `OPERATIONS`, and `ADMIN` roles currently contain 1 PDF document each (`4–5` chunks), limiting multi-document ranking diversity outside `CUSTOMER`.
- Corpus lacks documentation on seller product image management (`Q8`, `0.2046` max similarity).

