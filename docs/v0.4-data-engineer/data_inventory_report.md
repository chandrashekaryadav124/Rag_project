# Data Inventory & Supabase Verification Report

**Audit Date**: `2026-12-15`  
**Scope**: Read-only verification of `data/` source corpus, `public.knowledge_documents` in Supabase `pgvector`, and [metadata_manifest.csv](metadata_manifest.csv).  
**Production Mutation Policy**: Zero rows in `public.knowledge_documents` were modified or deleted during this audit.

---

## 1. Source Corpus Inventory (`data/`)

| Role Scope | Folder | File Name | Format | Pages | Bytes | Ingested into Supabase | Notes |
|---|---|---|---|---:|---:|---|---|
| `CUSTOMER` | `data/customers_KB/` | `01_Customer_Knowledge_Base_Data_and_RAG_Guidelines.pdf` | PDF | 27 | 118,282 | Yes (`91` chunks) | Missing PDF `/CreationDate` |
| `CUSTOMER` | `data/customers_KB/` | `02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf` | PDF | 4 | 35,907 | Yes (`13` chunks) | `/CreationDate`: `2026-11-18T10:22:51+00:00` |
| `CUSTOMER` | `data/customers_KB/` | `README_Customer_RAG_Ingestion_and_Safety.txt` | TXT | N/A | 3,426 | No (reference rules) | Safety instructions only; excluded from vector index |
| `SELLER` | `data/sellers_KB/` | `01_Seller_Policies_Catalog_and_Fulfillment_BASELINE_v1_0.pdf` | PDF | 2 | 6,869 | Yes (`5` chunks) | Missing PDF `/CreationDate` |
| `SUPPORT` | `data/support_KB/` | `01_Support_SOP_Tickets_Returns_and_Escalation_BASELINE_v1_0.pdf` | PDF | 2 | 5,652 | Yes (`4` chunks) | Missing PDF `/CreationDate` |
| `OPERATIONS` | `data/operations_KB/` | `01_Operations_Inventory_and_Logistics_SLA_BASELINE_v1_0.pdf` | PDF | 1 | 4,231 | Yes (`4` chunks) | Missing PDF `/CreationDate` |
| `ADMIN` | `data/admin_KB/` | `01_Admin_Governance_RBAC_and_Analytics_BASELINE_v1_0.pdf` | PDF | 2 | 4,540 | Yes (`4` chunks) | Missing PDF `/CreationDate` |

**Totals**: `6` PDF source documents (`38` pages) + `1` non-ingested `.txt` safety README = `7` files in `data/`. No CSV or JSON files are present in `data/`.

---

## 2. Supabase `knowledge_documents` Read-Only Verification

### Schema Columns Observed
`id`, `role_scope`, `title`, `content`, `source`, `chunk_index`, `metadata` (`jsonb`), `embedding` (`vector(384)`), `created_at` (`timestamptz`).

### Verification SQL Queries & Captured Live Output

Equivalent read-only queries executed via Supabase PostgREST (`scripts/data_quality/validate_metadata.py` & `scripts/data_quality/detect_duplicates.py`):

```sql
-- 1. Total distinct documents & total stored chunks
SELECT COUNT(DISTINCT source) AS total_documents,
       COUNT(*) AS total_chunks
FROM public.knowledge_documents;

-- 2. Chunk count by role_scope and source
SELECT role_scope, source, COUNT(*) AS chunks
FROM public.knowledge_documents
GROUP BY role_scope, source
ORDER BY role_scope, source;

-- 3. Missing source, category, ingestion timestamp & legacy metadata audit
SELECT
  COUNT(*) AS total_rows,
  COUNT(*) FILTER (WHERE source IS NULL OR source = '') AS missing_source,
  COUNT(*) FILTER (WHERE metadata->>'category' IS NULL) AS missing_metadata_category,
  COUNT(*) FILTER (WHERE metadata->>'ingested_at' IS NULL) AS missing_metadata_ingested_at,
  COUNT(*) FILTER (WHERE created_at IS NULL) AS missing_created_at
FROM public.knowledge_documents;

-- 4. Exact duplicate chunk content check
SELECT COUNT(*) AS duplicate_hash_groups
FROM (
  SELECT encode(digest(btrim(content), 'sha256'), 'hex') AS content_hash
  FROM public.knowledge_documents
  GROUP BY 1
  HAVING COUNT(*) > 1
) d;
```

Captured live results (`2026-12-15`):

| Metric | Observed Value |
|---|---:|
| Total ingested PDF documents (`COUNT(DISTINCT source)`) | **6** |
| Total stored chunks (`COUNT(*)`) | **121** |
| `CUSTOMER` chunks (`01_...` + `02_...`) | **104** (`91` + `13`) |
| `SELLER` chunks (`01_Seller_...`) | **5** |
| `SUPPORT` chunks (`01_Support_...`) | **4** |
| `OPERATIONS` chunks (`01_Operations_...`) | **4** |
| `ADMIN` chunks (`01_Admin_...`) | **4** |
| Missing `source` | **0** |
| Missing `created_at` (DB timestamp) | **0** |
| Missing `metadata.category` in DB | **121** (0% populated in DB; populated in manifest) |
| Missing explicit `metadata.ingested_at` key in DB | **121** (covered via `created_at`) |
| Duplicate chunk SHA-256 hashes in DB | **0** groups (`0` extra rows) |
| Legacy `CUSTOMER` metadata (`chroma_original_id` / Windows path `D:\...` in `metadata.source`) | **104** rows |

---

## 3. Category Breakdown (Manifest Reconciliation)

| Category | Role Scope | Manifest & DB Chunks |
|---|---|---:|
| `customer_catalog_and_data_reference` | `CUSTOMER` | 91 |
| `customer_policies_and_faq` | `CUSTOMER` | 13 |
| `seller_policies_and_catalog` | `SELLER` | 5 |
| `support_sop_and_escalations` | `SUPPORT` | 4 |
| `operations_inventory_and_logistics_sla` | `OPERATIONS` | 4 |
| `admin_governance_rbac_and_analytics` | `ADMIN` | 4 |
| **Total** | **All 5 Roles** | **121** |

---

## 4. Manifest vs. Database Comparison & Mismatches

1. **Row Count & Chunk ID Parity**: `docs/v0.4-data-engineer/metadata_manifest.csv` contains **121** rows matching the **121** stored rows in `public.knowledge_documents` 1-to-1 by `chunk_id`.
2. **Schema / Metadata Mismatches Flagged**:
   - **Missing `category` in Supabase**: Supabase `knowledge_documents` lacks a top-level `category` column and `metadata.category` is `NULL` on all `121` rows. The manifest assigns deterministic categories (`customer_catalog_and_data_reference`, etc.), and [migration_add_metadata_columns.sql](migration_add_metadata_columns.sql) proposes a non-destructive additive schema update.
   - **Cleaned Re-Chunking Count Delta (`119` vs `121`)**: Running the newly added cleaning pipeline (`scripts/data_quality/detect_duplicates.py`) on local PDFs produces **`119`** cleaned chunks (`1` fewer in `CUSTOMER` after stripping 54 repeated header/banner lines across 27 pages + `3` instead of `4` chunks in `OPERATIONS` using `RecursiveCharacterTextSplitter`). Production rows were intentionally preserved rather than rewritten.
   - **Missing Source `document_date`**: Only `02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf` (`13` chunks) embeds `/CreationDate` (`2026-11-18T10:22:51+00:00`). The other `5` PDFs (`108` chunks) omit `/CreationDate`, so `document_date` is left blank (`""`) rather than fabricated.
   - **Legacy Chroma Migration Artifacts**: `104` `CUSTOMER` rows in Supabase still retain `chroma_original_id`, `original_collection`, and Windows paths (`D:\SocialPrachar\...`) inside JSON `metadata.source`; the manifest normalizes `source` cleanly to relative repository paths (`data/customers_KB/...`).
