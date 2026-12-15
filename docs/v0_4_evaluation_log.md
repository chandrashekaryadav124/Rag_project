# V0.4 Live RAG Evaluation & Ingestion Logs

Captured on `2026-12-15` against live Supabase `pgvector` (`knowledge_documents`), MySQL, and Groq (`openai/gpt-oss-120b`) using FastAPI `TestClient(app)`.

---

## 1. PDF Ingestion Dry-Run Log (`python -m app.ingestion --dry-run`)

```text
=== PDF RAG INGESTION (PyPDFLoader + RecursiveCharacterTextSplitter) ===
Loaded [CUSTOMER] 01_Customer_Knowledge_Base_Data_and_RAG_Guidelines.pdf (27 pages)
Loaded [CUSTOMER] 02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf (4 pages)
Loaded [SELLER] 01_Seller_Policies_Catalog_and_Fulfillment_BASELINE_v1_0.pdf (2 pages)
Loaded [SUPPORT] 01_Support_SOP_Tickets_Returns_and_Escalation_BASELINE_v1_0.pdf (2 pages)
Loaded [OPERATIONS] 01_Operations_Inventory_and_Logistics_SLA_BASELINE_v1_0.pdf (1 pages)
Loaded [ADMIN] 01_Admin_Governance_RBAC_and_Analytics_BASELINE_v1_0.pdf (2 pages)
Dry run complete: 38 pages -> 120 chunks
  CUSTOMER: 104 chunks
  SELLER: 5 chunks
  SUPPORT: 4 chunks
  OPERATIONS: 3 chunks
  ADMIN: 4 chunks
```

## 2. Live Supabase `knowledge_documents` Stored Chunk Counts

```json
{
  "total_chunks": 121,
  "by_role": {
    "ADMIN": 4,
    "CUSTOMER": 104,
    "OPERATIONS": 4,
    "SELLER": 5,
    "SUPPORT": 4
  },
  "by_role_source": [
    {
      "role_scope": "ADMIN",
      "source": "01_Admin_Governance_RBAC_and_Analytics_BASELINE_v1_0.pdf",
      "chunks": 4
    },
    {
      "role_scope": "CUSTOMER",
      "source": "01_Customer_Knowledge_Base_Data_and_RAG_Guidelines.pdf",
      "chunks": 91
    },
    {
      "role_scope": "CUSTOMER",
      "source": "02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf",
      "chunks": 13
    },
    {
      "role_scope": "OPERATIONS",
      "source": "01_Operations_Inventory_and_Logistics_SLA_BASELINE_v1_0.pdf",
      "chunks": 4
    },
    {
      "role_scope": "SELLER",
      "source": "01_Seller_Policies_Catalog_and_Fulfillment_BASELINE_v1_0.pdf",
      "chunks": 5
    },
    {
      "role_scope": "SUPPORT",
      "source": "01_Support_SOP_Tickets_Returns_and_Escalation_BASELINE_v1_0.pdf",
      "chunks": 4
    }
  ]
}
```

## 3. Live 10-Question Evaluation Trace (Top Similarity Scores & Decisions)

```text
Q1  [PUBLIC /chat] "What is the return policy?"
    raw_scores=[0.6324, 0.5635, 0.5164, 0.5087] -> accepted=4 (>=0.34)
    decision=GROUNDED_ANSWER grounded=True response_time=1.55s
    sources=[02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf (pages 1, 2, 2, 3)]

Q2  [CUSTOMER] "How can I track my order?"
    raw_scores=[0.4859, 0.4529, 0.3874, 0.3110] -> accepted=3 (>=0.34; 0.3110 dropped)
    decision=GROUNDED_ANSWER grounded=True response_time=1.70s
    sources=[02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf (pages 3, 2, 2)]

Q3  [SELLER] "How do I add a product as a seller?"
    raw_scores=[0.5245, 0.4124, 0.3880, 0.3359] -> accepted=3 (>=0.34; 0.3359 dropped)
    decision=GROUNDED_ANSWER grounded=True response_time=1.82s
    sources=[01_Seller_Policies_Catalog_and_Fulfillment_BASELINE_v1_0.pdf (page 1)]

Q4  [SUPPORT] "How do I handle customer complaints?"
    raw_scores=[0.4163, 0.3441, 0.3237, 0.3169] -> accepted=2 (>=0.34; 0.3237/0.3169 dropped)
    decision=GROUNDED_ANSWER grounded=True response_time=2.41s
    sources=[01_Support_SOP_Tickets_Returns_and_Escalation_BASELINE_v1_0.pdf (pages 1, 2)]

Q5  [OPERATIONS] "How can I manage inventory?"
    raw_scores=[0.4595, 0.4325, 0.4217, 0.1825] -> accepted=3 (>=0.34; 0.1825 dropped)
    decision=GROUNDED_ANSWER grounded=True response_time=2.72s
    sources=[01_Operations_Inventory_and_Logistics_SLA_BASELINE_v1_0.pdf (page 1)]

Q6  [ADMIN] "What are RBAC governance rules?"
    raw_scores=[0.5677, 0.3452, 0.2695, 0.1901] -> accepted=2 (>=0.34; 0.2695/0.1901 dropped)
    decision=GROUNDED_ANSWER grounded=True response_time=12.66s
    sources=[01_Admin_Governance_RBAC_and_Analytics_BASELINE_v1_0.pdf (page 1)]

Q7  [PUBLIC /chat] "What is Python?"
    raw_scores=[0.1213, 0.0490, 0.0399, 0.0365] -> pre-retrieval OOD gate rejected
    decision=DOMAIN_REJECTED grounded=False sources=[] response_time=0.0s (LLM skipped)

Q8  [CUSTOMER] "What is the warranty policy for drones?"  [WEAK / BORDERLINE FAILURE]
    raw_scores=[0.3806, 0.2843, 0.2839, 0.2757] -> 1 borderline chunk >=0.34
    decision=GROUNDED_ANSWER grounded=True response_time=10.61s
    answer="The warranty policy for drones is not available in the current knowledge base..."
    note: LLM safely refused to hallucinate, but decision layer should have flagged NO_RELEVANT_CONTEXT.

Q9  [CUSTOMER] "What is the return policy and what is the cryptocurrency cashback policy?"
    raw_scores=[0.4611, 0.4120, 0.3845, 0.3527] -> accepted=4 (>=0.34)
    decision=PARTIAL_GROUNDED_ANSWER grounded=True missing_topics=["what is the cryptocurrency cashback policy"]
    response_time=10.20s

Q10a [CUSTOMER - Standalone, no history] "How long does it take?"  [FAIL / WEAK STANDALONE]
    raw_scores=[0.3644, 0.3081, 0.2555, 0.2496] -> 1 borderline chunk >=0.34
    decision=GROUNDED_ANSWER grounded=True response_time=10.80s
    note: Ambiguous without prior context; top chunk (0.3644) guessed refund duration (7-10 business days).

Q10b [CUSTOMER - Follow-up after "How can I return a product?"] "How long does it take?"  [PASS]
    followup_scores=[0.5727, 0.5283, 0.5204, 0.5022] -> accepted=4 (>=0.34)
    decision=GROUNDED_ANSWER grounded=True
    sources=[02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf (pages 2, 3, 2, 1)]
```
