# Real Supabase `pgvector` Retrieval Evaluation (10 Questions)

**Script**: `python -m scripts.data_quality.evaluate_retrieval --top-k 3`  
**Execution Date**: `2026-12-15`  
**Vector Store**: Live Supabase `public.knowledge_documents` via RPC `match_knowledge_documents(query_embedding, match_count=3, filter_role)`  
**Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` (`384` dims)

---

## 1. Evaluation Methodology

1. Ten representative e-commerce questions were assigned to their appropriate RBAC role (`CUSTOMER`, `SELLER`, `SUPPORT`, `OPERATIONS`, `ADMIN`).
2. Before running retrieval, the actual `data/` PDFs were inspected to determine the genuine expected source filename and category—identifying **Question 8 (`"How do I manage product images?"`)** upfront as a real **corpus coverage gap** because no document in `data/` explains product-image management.
3. Each query was embedded with `embed_query()` and executed live against Supabase `match_knowledge_documents` with `top_k=3` and `filter_role`.
4. **Metrics**:
   - `Hit@1` = Questions where `expected_source == actual_top_1_source` / Evaluable questions
   - `Hit@3` = Questions where `expected_source in [top_1, top_2, top_3]` / Evaluable questions
   - Missing expected corpus documents are reported separately as **`CORPUS_COVERAGE_GAP`** rather than counted as retrieval successes.

---

## 2. Ten-Question Retrieval Results Table

| ID | Question | Role | Expected source | Actual top-1 | Actual top-2 | Actual top-3 | Hit@3 | Result |
|---:|---|---|---|---|---|---|---|---|
| 1 | What is the return policy? | `CUSTOMER` | `02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf` | `02_Customer_Policies_..._v1_0.pdf` (`0.6324`, p.1) | `02_Customer_Policies_..._v1_0.pdf` (`0.5635`, p.2) | `02_Customer_Policies_..._v1_0.pdf` (`0.5164`, p.2) | Yes (`Hit@1=Yes`) | **PASS** |
| 2 | How can I track my order? | `CUSTOMER` | `02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf` | `02_Customer_Policies_..._v1_0.pdf` (`0.4859`, p.3) | `02_Customer_Policies_..._v1_0.pdf` (`0.4529`, p.2) | `02_Customer_Policies_..._v1_0.pdf` (`0.3874`, p.2) | Yes (`Hit@1=Yes`) | **PASS** *(chunk-level nuance)* |
| 3 | How do I add a product as a seller? | `SELLER` | `01_Seller_Policies_Catalog_and_Fulfillment_BASELINE_v1_0.pdf` | `01_Seller_Policies_..._v1_0.pdf` (`0.5245`, p.1) | `01_Seller_Policies_..._v1_0.pdf` (`0.4124`, p.1) | `01_Seller_Policies_..._v1_0.pdf` (`0.3880`, p.1) | Yes (`Hit@1=Yes`) | **PASS** |
| 4 | How do I handle customer complaints? | `SUPPORT` | `01_Support_SOP_Tickets_Returns_and_Escalation_BASELINE_v1_0.pdf` | `01_Support_SOP_..._v1_0.pdf` (`0.4163`, p.1) | `01_Support_SOP_..._v1_0.pdf` (`0.3441`, p.2) | `01_Support_SOP_..._v1_0.pdf` (`0.3237`, p.1) | Yes (`Hit@1=Yes`) | **PASS** *(borderline top-3)* |
| 5 | How can I manage inventory? | `OPERATIONS` | `01_Operations_Inventory_and_Logistics_SLA_BASELINE_v1_0.pdf` | `01_Operations_Inventory_..._v1_0.pdf` (`0.4595`, p.1) | `01_Operations_Inventory_..._v1_0.pdf` (`0.4325`, p.1) | `01_Operations_Inventory_..._v1_0.pdf` (`0.4217`, p.1) | Yes (`Hit@1=Yes`) | **PASS** |
| 6 | What are RBAC governance rules? | `ADMIN` | `01_Admin_Governance_RBAC_and_Analytics_BASELINE_v1_0.pdf` | `01_Admin_Governance_..._v1_0.pdf` (`0.5677`, p.1) | `01_Admin_Governance_..._v1_0.pdf` (`0.3452`, p.1) | `01_Admin_Governance_..._v1_0.pdf` (`0.2695`, p.2) | Yes (`Hit@1=Yes`) | **PASS** |
| 7 | How are customer payments processed? | `CUSTOMER` | `02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf` | `02_Customer_Policies_..._v1_0.pdf` (`0.5357`, p.2) | `02_Customer_Policies_..._v1_0.pdf` (`0.4563`, p.3) | `02_Customer_Policies_..._v1_0.pdf` (`0.3672`, p.1) | Yes (`Hit@1=Yes`) | **PASS** *(weak chunk coverage)* |
| 8 | How do I manage product images? | `SELLER` | `NONE (Corpus Coverage Gap)` | `01_Seller_Policies_..._v1_0.pdf` (`0.2046`, p.1) | `01_Seller_Policies_..._v1_0.pdf` (`0.1944`, p.1) | `01_Seller_Policies_..._v1_0.pdf` (`0.1826`, p.1) | N/A (`No`) | **CORPUS_COVERAGE_GAP** |
| 9 | How do I handle a customer refund? | `SUPPORT` | `01_Support_SOP_Tickets_Returns_and_Escalation_BASELINE_v1_0.pdf` | `01_Support_SOP_..._v1_0.pdf` (`0.5276`, p.1) | `01_Support_SOP_..._v1_0.pdf` (`0.5131`, p.1) | `01_Support_SOP_..._v1_0.pdf` (`0.2910`, p.2) | Yes (`Hit@1=Yes`) | **PASS** |
| 10 | How can I manage product listings and inventory? | `SELLER` | `01_Seller_Policies_Catalog_and_Fulfillment_BASELINE_v1_0.pdf` | `01_Seller_Policies_..._v1_0.pdf` (`0.4615`, p.1) | `01_Seller_Policies_..._v1_0.pdf` (`0.4166`, p.1) | `01_Seller_Policies_..._v1_0.pdf` (`0.3851`, p.1) | Yes (`Hit@1=Yes`) | **PASS** |

---

## 3. Aggregate Hit@1 & Hit@3 Metrics

| Metric | Value | Notes |
|---|---:|---|
| Total questions executed | **10** | Across all 5 RBAC roles |
| Evaluable questions (expected doc exists in corpus) | **9** | Q1–Q7, Q9, Q10 |
| Corpus coverage gap questions (no source doc in corpus) | **1** | Q8 (`"How do I manage product images?"`) |
| **Hit@1 (Evaluable = 9/9)** | **100.0%** | Across all 10 including Q8 gap: **90.0% (9/10)** |
| **Hit@3 (Evaluable = 9/9)** | **100.0%** | Across all 10 including Q8 gap: **90.0% (9/10)** |

### Role-Wise & Category-Wise Breakdown

| Role Scope | Category | Evaluable | Hit@1 | Hit@3 | Coverage Gaps |
|---|---|---:|---:|---:|---:|
| `CUSTOMER` | `customer_policies_and_faq` | 3 | 3 / 3 (100%) | 3 / 3 (100%) | 0 |
| `SELLER` | `seller_policies_and_catalog` / `corpus_coverage_gap` | 2 | 2 / 2 (100%) | 2 / 2 (100%) | 1 (Q8) |
| `SUPPORT` | `support_sop_and_escalations` | 2 | 2 / 2 (100%) | 2 / 2 (100%) | 0 |
| `OPERATIONS` | `operations_inventory_and_logistics_sla` | 1 | 1 / 1 (100%) | 1 / 1 (100%) | 0 |
| `ADMIN` | `admin_governance_rbac_and_analytics` | 1 | 1 / 1 (100%) | 1 / 1 (100%) | 0 |

---

## 4. Honest Failure, Coverage Gap & Weak-Case Analysis

1. **Q8 Corpus Coverage Gap (`"How do I manage product images?"`, `SELLER`)**:
   - **Finding**: No document in `data/sellers_KB/` or any other role KB covers image upload specs, file formats, resolution limits, or gallery sorting. (Only the CSV filename `product_images.csv` appears in `CUSTOMER` reference doc page 1.)
   - **Retrieval Behavior**: Cosine similarity returned `[0.2046, 0.1944, 0.1826]`—all well below `RAG_MIN_SIMILARITY_THRESHOLD=0.34`, meaning the strict RAG threshold blocks hallucination cleanly, while flagging a real documentation gap to fill in the seller corpus.

2. **Why `SELLER` / `SUPPORT` / `OPERATIONS` / `ADMIN` Document-Level Hit@1 Is 100%**:
   - Each of these 4 role scopes currently contains **1 PDF file** (`4–5` chunks), isolated by `filter_role`. Because the retriever cannot cross role boundaries, any returned chunk comes from that role's single document. The real quality test is whether **chunk-level similarity** clears `0.34` and surfaces the exact answer paragraph rather than boilerplate headers.
   - For `CUSTOMER` (which has `2` PDFs / `104` chunks), dense retrieval cleanly distinguished `02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf` (13 chunks) ahead of the larger `01_Customer_Knowledge_Base_Data_and_RAG_Guidelines.pdf` (91 chunks) on Q1, Q2, and Q7.

3. **Weak Chunk-Level Ranking Cases**:
   - **Q2 (`"How can I track my order?"`)**: Top-1 chunk (`e0a637da`, `0.4859`, p.3) is an order-cancellation FAQ snippet right next to tracking, while Rank-2 (`ee8e29c1`, `0.4529`, p.2) holds the courier/seller-managed tracking details.
   - **Q4 (`"How do I handle customer complaints?"`)**: Only 2 chunks exceeded `0.34` (`0.4163`, `0.3441`), with Rank-3 dropping to `0.3237` (chunk 1 banner text) because the Support SOP uses `"tickets"` and `"triage"` rather than the word `"complaints"`.
   - **Q7 (`"How are customer payments processed?"`)**: Document source matched (`02_Customer_Policies_and_FAQ...pdf`, `0.5357`), but the baseline policy PDF only covers *"debited but order not confirmed"* safety advice rather than a full payment-gateway processing flow.

4. **Recommended Data Engineering Improvements**:
   - Author and ingest a dedicated Seller Media & Product Images SOP (`02_Seller_Product_Media_Guidelines.pdf`) to close the Q8 gap.
   - Re-run cleaned ingestion (`--replace`) using `clean_page_text()` so the `61` repeated PDF header/footer lines and `104` legacy Windows path metadata entries are eliminated from Supabase.
   - Apply [migration_add_metadata_columns.sql](migration_add_metadata_columns.sql) and add BM25 hybrid reranking to lift synonym queries like Q4 (`complaints` vs `tickets`).
