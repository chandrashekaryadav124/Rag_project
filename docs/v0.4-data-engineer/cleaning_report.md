# Document Collection & Data Cleaning Report

**Executed By**: `scripts/data_quality/validate_documents.py` & `scripts/data_quality/detect_duplicates.py`  
**Execution Timestamp**: `2026-12-15`  
**Mode**: Non-destructive audit against all `6` role PDFs in `data/` + read-only duplicate verification against `121` Supabase `knowledge_documents` chunks.

---

## 1. Cleaning Pipeline Operations Summary

| Cleaning Operation | Records Checked | Records Flagged / Changed / Removed | Details |
|---|---:|---:|---|
| **Empty document detection** | 6 PDFs | 0 | All 6 role PDFs contain extractable text. |
| **Empty page detection** | 38 pages | 0 | Minimum cleaned page length exceeds 10 characters on every page. |
| **Duplicate file detection (binary SHA-256)** | 6 PDFs | 0 | Zero identical binary PDF files across `data/`. |
| **Duplicate document text detection (cleaned SHA-256)** | 6 PDFs | 0 | Zero duplicate extracted full-document texts. |
| **Duplicate chunk detection (cleaned fresh chunks)** | 119 chunks | 0 | Zero exact duplicate SHA-256 chunk hashes after `RecursiveCharacterTextSplitter`. |
| **Duplicate chunk detection (live Supabase DB)** | 121 rows | 0 | Zero duplicate chunk SHA-256 hashes in `public.knowledge_documents`. |
| **PDF extraction artifact removal (headers/footers/page banners)** | 38 pages | 34 pages (**61** lines stripped) | Stripped repeated `AI Commerce | Customer RAG Knowledge Base | Dataset-derived reference`, standalone `Page N`, and role footer lines `AI Commerce <ROLE> Knowledge Base | Page X of Y`. |
| **Broken hyphenated line-break repair** | 38 pages | 0 joins triggered | Checked `([a-z]{2,})-\n([a-z]{2,})`; 0 mid-word PDF wraps occurred in current corpus. |
| **Encoding & invisible character fixes** | 38 pages | 0 | Checked `\ufeff`, `\u200b`, `\u00a0`, `\u202f`, ASCII control chars. |
| **Whitespace normalization** | 38 pages | 0 additional diffs | CRLF/trailing-space cleanup beyond banner removal left headings & paragraphs intact. |
| **Metadata quality checks (live DB + PDFs)** | 121 DB rows / 6 PDFs | 121 DB rows lacking `category` & `ingested_at`; 5 PDFs lacking `/CreationDate`; 104 legacy Windows paths | Captured in `validate_metadata.py` and resolved in `metadata_manifest.csv` + `migration_add_metadata_columns.sql`. |

---

## 2. Per-Document Breakdown (`validate_documents.py`)

| Role Scope | File Name | Pages | Empty Pages | Pages With Header/Footer Artifacts | Artifact Lines Removed | Has PDF `/CreationDate` |
|---|---|---:|---:|---:|---:|---|
| `CUSTOMER` | `01_Customer_Knowledge_Base_Data_and_RAG_Guidelines.pdf` | 27 | 0 | 27 | 54 | No |
| `CUSTOMER` | `02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf` | 4 | 0 | 0 | 0 | Yes (`2026-11-18`) |
| `SELLER` | `01_Seller_Policies_Catalog_and_Fulfillment_BASELINE_v1_0.pdf` | 2 | 0 | 2 | 2 | No |
| `SUPPORT` | `01_Support_SOP_Tickets_Returns_and_Escalation_BASELINE_v1_0.pdf` | 2 | 0 | 2 | 2 | No |
| `OPERATIONS` | `01_Operations_Inventory_and_Logistics_SLA_BASELINE_v1_0.pdf` | 1 | 0 | 1 | 1 | No |
| `ADMIN` | `01_Admin_Governance_RBAC_and_Analytics_BASELINE_v1_0.pdf` | 2 | 0 | 2 | 2 | No |
| **Total** | **6 PDFs** | **38** | **0** | **34** | **61** | **1 / 6 PDFs** |

---

## 3. Why Stripping Repeated PDF Headers & Footers Matters
- In `01_Customer_Knowledge_Base_Data_and_RAG_Guidelines.pdf`, **27 of 27 pages** opened with `"AI Commerce | Customer RAG Knowledge Base | Dataset-derived reference"` and `"Page X"`, contributing **54** repetitive non-content lines inside `1000`-char chunks.
- Removing those boilerplate lines in `clean_page_text()` reduces noisy token overlap across unrelated pages (producing `119` cleaner chunks instead of `120–121`) without altering any policy deadlines, INR values, or procedural steps.
