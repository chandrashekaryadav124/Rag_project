# What I Personally Built and Changed Since Week 3

This document cleanly separates inherited team/prior-phase components from the new **V0.4 Data Engineer** contributions implemented on branch `feature/v04-data-engineer`.

---

## 1. Existing Inherited Project Functionality
Before this V0.4 Data Engineer milestone, the repository already contained:
- FastAPI application (`main.py`) with `/chat`, 5 authenticated role hybrid endpoints, `/health`, and `/ui`.
- PDF ingestion script (`app/ingestion.py`) using `PyPDFLoader` + `RecursiveCharacterTextSplitter` and 384-dim `all-MiniLM-L6-v2` ONNX embeddings (`app/core/embeddings.py`).
- Supabase `pgvector` retrieval (`app/supabase_retrieval.py`) and read-only MySQL role queries (`app/authorized_*_sql.py`).
- Strict RAG domain validation and decision layer (`app/core/rag_config.py`, `app/core/rag_grounding.py`) plus 140 automated backend tests.

---

## 2. New Data Engineering Work Personally Built in This Milestone

1. **Reusable Data Quality & Audit Package (`scripts/data_quality/`)**:
   - `_common.py`: Shared corpus discovery, deterministic `document_id` (UUID5) and SHA-256 `content_hash` helpers, role-to-category classifier, real PDF `/CreationDate` parser (preserving missing dates transparently), and page cleaning function (`clean_page_text`).
   - `validate_documents.py`: Audited all `6` PDFs (`38` pages) for empty docs/pages, encoding anomalies, broken hyphenated line breaks, whitespace noise, missing PDF `/CreationDate` (`5/6` PDFs), and repeated PDF headers/footers (`61` boilerplate lines detected across `34` pages).
   - `detect_duplicates.py`: Verified binary SHA-256 uniqueness across local PDFs (`6` PDFs, `0` duplicates), cleaned chunk deduplication (`119` chunks, `0` duplicates), and live Supabase `knowledge_documents` chunk hashes (`121` rows, `0` duplicates).
   - `generate_metadata_manifest.py`: Built reproducible `metadata_manifest.csv` (`121` rows, `12` required columns) reconciled directly from live Supabase records + PDF creation dates without modifying production rows.
   - `validate_metadata.py`: Implemented automated manifest schema/integrity verification (`121/121` pass) plus read-only Supabase metadata quality auditing (surfacing `121` rows missing `category` / `ingested_at` metadata and `104` legacy Windows path / Chroma metadata rows).
   - `evaluate_retrieval.py`: Executed 10 live top-3 retrieval queries against Supabase `pgvector` across all 5 roles and calculated `Hit@1` (`100.0%` on `9` evaluable queries, `90.0%` across all `10`), `Hit@3` (`100.0%` / `90.0%`), role-wise, and category-wise metrics while explicitly separating the Q8 corpus coverage gap (`"How do I manage product images?"`, top similarity `0.2046`).

2. **Safe Non-Destructive Schema Migration & Evidence Documentation (`docs/v0.4-data-engineer/`)**:
   - `migration_add_metadata_columns.sql`: Proposed non-destructive `ALTER TABLE` + backfill SQL for `category`, `content_hash`, `ingested_at`, `document_date`, `embedding_model`, `processing_status`, and a role+hash index.
   - `metadata_manifest.csv`, `data_inventory_report.md`, `cleaning_report.md`, `data_quality_report.md`, `retrieval_evaluation.md`, and `personal_contribution.md`.

3. **Automated Data Quality Test Suite (`tests/test_data_quality.py`)**:
   - Added unit tests covering document validation, header/footer cleaning, binary & chunk duplicate detection, metadata manifest schema & failure cases, and category/date handling.

---

## 3. Independently Tested & Verified
- Ran `python -m scripts.data_quality.validate_documents` (`6` PDFs, `38` pages checked).
- Ran `python -m scripts.data_quality.detect_duplicates` (`6` PDFs, `119` fresh chunks, `121` Supabase rows).
- Ran `python -m scripts.data_quality.generate_metadata_manifest` (`121` rows exported).
- Ran `python -m scripts.data_quality.validate_metadata` (`valid: true`, `0` manifest errors).
- Ran `python -m scripts.data_quality.evaluate_retrieval` (`9/9` evaluable `Hit@1` and `Hit@3`, `1` corpus gap).
- Ran `pytest -v` covering both existing tests and new data quality tests.

---

## 4. Remaining Limitations
- Production Supabase `knowledge_documents` rows were audited read-only and **not** altered (`121` rows retain legacy Chroma keys and lack `metadata.category` until an authorized maintenance run executes `migration_add_metadata_columns.sql` and `--replace` ingestion).
- `SELLER`, `SUPPORT`, `OPERATIONS`, and `ADMIN` roles currently have 1 PDF document each (`4–5` chunks), so document-level retrieval evaluation does not yet measure multi-document competition inside those 4 roles.
- The corpus lacks documentation for seller product image management (`Q8`, `0.2046` max similarity) and full payment-gateway settlement details (`Q7`).
