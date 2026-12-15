-- Safe, non-destructive additive migration for public.knowledge_documents
-- Proposed during V0.4 Data Engineer audit to eliminate missing top-level metadata columns
-- without dropping or rewriting existing production vectors destructively.

ALTER TABLE public.knowledge_documents
    ADD COLUMN IF NOT EXISTS category TEXT,
    ADD COLUMN IF NOT EXISTS content_hash TEXT,
    ADD COLUMN IF NOT EXISTS ingested_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS document_date TEXT,
    ADD COLUMN IF NOT EXISTS embedding_model TEXT DEFAULT 'sentence-transformers/all-MiniLM-L6-v2',
    ADD COLUMN IF NOT EXISTS processing_status TEXT DEFAULT 'chunked_and_embedded';

-- Backfill ingested_at safely from created_at where NULL
UPDATE public.knowledge_documents
SET ingested_at = created_at
WHERE ingested_at IS NULL
  AND created_at IS NOT NULL;

-- Backfill category from metadata->>'category' or deterministic source/role mapping
UPDATE public.knowledge_documents
SET category = CASE
    WHEN metadata->>'category' IS NOT NULL THEN metadata->>'category'
    WHEN role_scope = 'CUSTOMER' AND source LIKE '01_%' THEN 'customer_catalog_and_data_reference'
    WHEN role_scope = 'CUSTOMER' AND source LIKE '02_%' THEN 'customer_policies_and_faq'
    WHEN role_scope = 'SELLER' THEN 'seller_policies_and_catalog'
    WHEN role_scope = 'SUPPORT' THEN 'support_sop_and_escalations'
    WHEN role_scope = 'OPERATIONS' THEN 'operations_inventory_and_logistics_sla'
    WHEN role_scope = 'ADMIN' THEN 'admin_governance_rbac_and_analytics'
    ELSE 'uncategorized'
END
WHERE category IS NULL;

-- Lookup index to support fast role-scoped deduplication checks
CREATE INDEX IF NOT EXISTS idx_knowledge_documents_role_hash
    ON public.knowledge_documents (role_scope, content_hash);
