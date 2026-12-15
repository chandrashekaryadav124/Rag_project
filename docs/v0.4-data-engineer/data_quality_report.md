# Data Quality & Manifest Validation Report

**Audit Scripts**: `scripts/data_quality/generate_metadata_manifest.py`, `scripts/data_quality/validate_metadata.py`  
**Audit Date**: `2026-12-15`

---

## 1. Metadata Manifest Validation (`docs/v0.4-data-engineer/metadata_manifest.csv`)

| Check | Result |
|---|---|
| Manifest rows checked | **121** |
| Required schema columns present (`12` columns) | **PASS** (`0` missing) |
| Missing `document_id`, `chunk_id`, `source_filename`, `source`, `category`, `ingested_at`, `page_number` | **0** |
| Invalid `role_scope` (outside `CUSTOMER`, `SELLER`, `SUPPORT`, `OPERATIONS`, `ADMIN`) | **0** |
| Invalid SHA-256 `content_hash` | **0** (`121` valid 64-hex digests) |
| `embedding_dimensions != 384` | **0** (`121` equal to `384`, `sentence-transformers/all-MiniLM-L6-v2`) |
| Machine-local path (`:\`) or secrets exposed in manifest | **0** |
| Rows missing source PDF `/CreationDate` (`document_date == ""`) | **108 / 121** (transparently blank; only `02_Customer_Policies...pdf` carries `/CreationDate`) |
| Overall manifest validation status | **PASS (`valid: true`)** |

---

## 2. Live Supabase `knowledge_documents` Metadata Quality Audit (Read-Only)

| Quality Check | Rows Checked | Issues Found | Impact & Remediation |
|---|---:|---:|---|
| Missing `source` column | 121 | 0 | Compliant |
| Missing `created_at` column | 121 | 0 | Compliant |
| Invalid `role_scope` | 121 | 0 | Compliant; all 5 roles strictly valid |
| Missing `category` (column & `metadata.category`) | 121 | **121** | Added category enrichment in `metadata_manifest.csv` + safe backfill SQL in `migration_add_metadata_columns.sql` |
| Missing explicit `metadata.ingested_at` | 121 | **121** | Covered by `created_at` in DB; backfill SQL adds explicit `ingested_at` column |
| Legacy local Windows path in `metadata.source` | 121 | **104** (`CUSTOMER`) | Legacy Chroma migration left `D:\SocialPrachar\...`; normalized to relative `data/customers_KB/...` in manifest |
| Legacy Chroma fields (`chroma_original_id`, `original_collection`) | 121 | **104** (`CUSTOMER`) | Harmless legacy metadata; safe to clean on next planned full re-ingestion (`python -m app.ingestion --replace`) |

---

## 3. Security & Privacy Verification
- Verified that **no** MySQL PII (`users.password_hash`, emails, addresses, phone numbers, card data) or `.env` secrets are stored in `knowledge_documents` or `metadata_manifest.csv`.
- Verified that all `SELLER`, `SUPPORT`, `OPERATIONS`, `ADMIN`, and `CUSTOMER` vector records are strictly segregated by `role_scope`.
