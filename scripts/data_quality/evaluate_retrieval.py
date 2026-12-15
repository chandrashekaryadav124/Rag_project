import argparse
import json
from collections import defaultdict

from scripts.data_quality._common import classify_category
from app.supabase_retrieval import retrieve_supabase_documents


RETRIEVAL_EVALUATION_SUITE: list[dict] = [
    {
        "id": 1,
        "question": "What is the return policy?",
        "role": "CUSTOMER",
        "expected_source": "02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf",
        "expected_category": "customer_policies_and_faq",
        "in_corpus": True,
    },
    {
        "id": 2,
        "question": "How can I track my order?",
        "role": "CUSTOMER",
        "expected_source": "02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf",
        "expected_category": "customer_policies_and_faq",
        "in_corpus": True,
    },
    {
        "id": 3,
        "question": "How do I add a product as a seller?",
        "role": "SELLER",
        "expected_source": "01_Seller_Policies_Catalog_and_Fulfillment_BASELINE_v1_0.pdf",
        "expected_category": "seller_policies_and_catalog",
        "in_corpus": True,
    },
    {
        "id": 4,
        "question": "How do I handle customer complaints?",
        "role": "SUPPORT",
        "expected_source": "01_Support_SOP_Tickets_Returns_and_Escalation_BASELINE_v1_0.pdf",
        "expected_category": "support_sop_and_escalations",
        "in_corpus": True,
    },
    {
        "id": 5,
        "question": "How can I manage inventory?",
        "role": "OPERATIONS",
        "expected_source": "01_Operations_Inventory_and_Logistics_SLA_BASELINE_v1_0.pdf",
        "expected_category": "operations_inventory_and_logistics_sla",
        "in_corpus": True,
    },
    {
        "id": 6,
        "question": "What are RBAC governance rules?",
        "role": "ADMIN",
        "expected_source": "01_Admin_Governance_RBAC_and_Analytics_BASELINE_v1_0.pdf",
        "expected_category": "admin_governance_rbac_and_analytics",
        "in_corpus": True,
    },
    {
        "id": 7,
        "question": "How are customer payments processed?",
        "role": "CUSTOMER",
        "expected_source": "02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf",
        "expected_category": "customer_policies_and_faq",
        "in_corpus": True,
    },
    {
        "id": 8,
        "question": "How do I manage product images?",
        "role": "SELLER",
        "expected_source": "NONE (No product image management guide exists in corpus)",
        "expected_category": "corpus_coverage_gap",
        "in_corpus": False,
    },
    {
        "id": 9,
        "question": "How do I handle a customer refund?",
        "role": "SUPPORT",
        "expected_source": "01_Support_SOP_Tickets_Returns_and_Escalation_BASELINE_v1_0.pdf",
        "expected_category": "support_sop_and_escalations",
        "in_corpus": True,
    },
    {
        "id": 10,
        "question": "How can I manage product listings and inventory?",
        "role": "SELLER",
        "expected_source": "01_Seller_Policies_Catalog_and_Fulfillment_BASELINE_v1_0.pdf",
        "expected_category": "seller_policies_and_catalog",
        "in_corpus": True,
    },
]


def run_retrieval_evaluation(top_k: int = 3) -> dict:
    """Execute real top-k Supabase pgvector retrieval across 10 questions and compute Hit@1/Hit@3."""
    results: list[dict] = []
    role_stats = defaultdict(lambda: {"evaluable": 0, "hit1": 0, "hit3": 0, "gaps": 0})
    cat_stats = defaultdict(lambda: {"evaluable": 0, "hit1": 0, "hit3": 0, "gaps": 0})

    for item in RETRIEVAL_EVALUATION_SUITE:
        docs = retrieve_supabase_documents(
            question=item["question"],
            role=item["role"],
            top_k=top_k,
        )
        top_hits = [
            {
                "rank": idx,
                "source": doc.get("source"),
                "document_id": doc.get("id"),
                "page": (doc.get("metadata") or {}).get("page_label"),
                "similarity": round(float(doc.get("similarity", 0.0)), 4),
                "snippet": (doc.get("content") or "").replace("\n", " ")[:140],
            }
            for idx, doc in enumerate(docs, start=1)
        ]
        retrieved_sources = [h["source"] for h in top_hits]

        if not item["in_corpus"]:
            hit_at_1 = False
            hit_at_3 = False
            outcome = "CORPUS_COVERAGE_GAP"
            role_stats[item["role"]]["gaps"] += 1
            cat_stats[item["expected_category"]]["gaps"] += 1
        else:
            hit_at_1 = bool(retrieved_sources and retrieved_sources[0] == item["expected_source"])
            hit_at_3 = item["expected_source"] in retrieved_sources[:3]
            outcome = "PASS" if hit_at_3 else "FAIL"
            role_stats[item["role"]]["evaluable"] += 1
            role_stats[item["role"]]["hit1"] += int(hit_at_1)
            role_stats[item["role"]]["hit3"] += int(hit_at_3)
            cat_stats[item["expected_category"]]["evaluable"] += 1
            cat_stats[item["expected_category"]]["hit1"] += int(hit_at_1)
            cat_stats[item["expected_category"]]["hit3"] += int(hit_at_3)

        results.append({
            **item,
            "top_hits": top_hits,
            "hit_at_1": hit_at_1,
            "hit_at_3": hit_at_3,
            "result": outcome,
        })

    evaluable = [r for r in results if r["in_corpus"]]
    hit1_count = sum(1 for r in evaluable if r["hit_at_1"])
    hit3_count = sum(1 for r in evaluable if r["hit_at_3"])
    evaluable_count = len(evaluable)

    return {
        "total_questions": len(results),
        "evaluable_questions": evaluable_count,
        "corpus_coverage_gaps": len(results) - evaluable_count,
        "hit_at_1_count": hit1_count,
        "hit_at_3_count": hit3_count,
        "hit_at_1_evaluable": round(hit1_count / evaluable_count, 4) if evaluable_count else 0.0,
        "hit_at_3_evaluable": round(hit3_count / evaluable_count, 4) if evaluable_count else 0.0,
        "hit_at_1_all_10": round(hit1_count / len(results), 4),
        "hit_at_3_all_10": round(hit3_count / len(results), 4),
        "by_role": dict(role_stats),
        "by_category": dict(cat_stats),
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute 10-question real Supabase pgvector retrieval evaluation.")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    report = run_retrieval_evaluation(top_k=args.top_k)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    print("=== 10-QUESTION SUPABASE PGVECTOR RETRIEVAL EVALUATION ===")
    print(
        f"Total={report['total_questions']} | Evaluable={report['evaluable_questions']} | "
        f"Coverage Gaps={report['corpus_coverage_gaps']}"
    )
    print(
        f"Hit@1 (evaluable): {report['hit_at_1_count']}/{report['evaluable_questions']} ({report['hit_at_1_evaluable']*100:.1f}%)"
    )
    print(
        f"Hit@3 (evaluable): {report['hit_at_3_count']}/{report['evaluable_questions']} ({report['hit_at_3_evaluable']*100:.1f}%)"
    )
    for r in report["results"]:
        top1 = r["top_hits"][0]["source"] if r["top_hits"] else None
        s1 = r["top_hits"][0]["similarity"] if r["top_hits"] else None
        print(f"Q{r['id']:02d} [{r['role']:10s}] {r['result']:19s} | top1={top1} ({s1})")


if __name__ == "__main__":
    main()
