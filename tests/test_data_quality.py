from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.data_quality._common import (
    MANIFEST_DEFAULT_PATH,
    classify_category,
    clean_page_text,
    parse_pdf_date,
)
from scripts.data_quality.detect_duplicates import detect_corpus_duplicates
from scripts.data_quality.evaluate_retrieval import (
    RETRIEVAL_EVALUATION_SUITE,
    run_retrieval_evaluation,
)
from scripts.data_quality.validate_documents import validate_corpus_documents
from scripts.data_quality.validate_metadata import validate_manifest


def _write_test_pdf(path: Path, text: str) -> None:
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT\n/F1 12 Tf\n72 720 Td\n({escaped}) Tj\nET\n".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"endstream",
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{idx} 0 obj\n".encode("ascii"))
        buf.extend(obj)
        buf.extend(b"\nendobj\n")
    xref = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for offset in offsets[1:]:
        buf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    buf.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))


def test_clean_page_text_strips_headers_encoding_and_hyphen_wraps():
    raw = (
        "\ufeffAI Commerce | Customer RAG Knowledge Base | Dataset-derived reference\r\n"
        "Page 3\r\n"
        "Returns\u00a0require   prompt fulfill-\nment.\n\n\n"
        "AI Commerce CUSTOMER Knowledge Base | Page 3 of 27"
    )
    cleaned, stats = clean_page_text(raw)

    assert "Dataset-derived reference" not in cleaned
    assert "Page 3 of 27" not in cleaned
    assert "fulfillment." in cleaned
    assert stats["encoding_fixes"] == 1
    assert stats["artifact_lines_removed"] == 3
    assert stats["broken_line_joins"] == 1
    assert stats["whitespace_normalized"] == 1


def test_validate_corpus_documents_flags_empty_pages_in_tmp_dir(tmp_path):
    _write_test_pdf(tmp_path / "customers_KB" / "valid.pdf", "Approved return policy text.")
    _write_test_pdf(tmp_path / "sellers_KB" / "empty.pdf", "   ")

    report = validate_corpus_documents(base_data_dir=tmp_path)

    assert report["documents_checked"] == 2
    assert report["empty_documents"] == 1
    assert report["empty_pages"] == 1


def test_validate_real_project_documents_counts():
    report = validate_corpus_documents()

    assert report["documents_checked"] == 6
    assert report["pages_checked"] == 38
    assert report["empty_documents"] == 0
    assert report["artifact_lines_removed"] == 61


def test_detect_corpus_duplicates_identifies_identical_pdfs(tmp_path):
    _write_test_pdf(tmp_path / "customers_KB" / "a.pdf", "Duplicate seller and customer policy text.")
    _write_test_pdf(tmp_path / "sellers_KB" / "b.pdf", "Duplicate seller and customer policy text.")

    report = detect_corpus_duplicates(base_data_dir=tmp_path, check_supabase=False)

    assert report["files_checked"] == 2
    assert report["duplicate_binary_files"] == 1
    assert report["duplicate_document_texts"] == 1
    assert report["duplicate_fresh_chunk_groups"] == 1


def test_metadata_manifest_csv_is_valid_and_complete():
    result = validate_manifest(MANIFEST_DEFAULT_PATH)

    assert result["valid"] is True
    assert result["rows_checked"] == 121
    assert result["missing_columns"] == []
    assert result["validation_errors"] == []


def test_validate_manifest_rejects_invalid_role_and_hash(tmp_path):
    bad_csv = tmp_path / "bad_manifest.csv"
    bad_csv.write_text(
        "document_id,source_filename,source,category,role_scope,ingested_at,document_date,page_number,chunk_id,content_hash,embedding_model,embedding_dimensions\n"
        "doc1,a.pdf,data/a.pdf,,INVALID_ROLE,2026-12-01T00:00:00Z,,1,chunk1,badhash,model,384\n",
        encoding="utf-8",
    )

    result = validate_manifest(bad_csv)
    assert result["valid"] is False
    assert any("category" in err for err in result["validation_errors"])
    assert any("invalid role_scope" in err for err in result["validation_errors"])
    assert any("invalid content_hash" in err for err in result["validation_errors"])


def test_parse_pdf_date_and_classify_category():
    assert parse_pdf_date("D:20261118102251+00'00'") == "2026-11-18T10:22:51+00:00"
    assert parse_pdf_date("") == ""
    assert classify_category("SELLER", "01_Seller_Policies_Catalog_and_Fulfillment_BASELINE_v1_0.pdf") == "seller_policies_and_catalog"


def test_retrieval_evaluation_enforces_role_filters_and_separates_coverage_gap():
    seen_roles = []

    def _fake_retrieve(question: str, role: str, top_k: int = 3):
        seen_roles.append(role)
        matching = next(q for q in RETRIEVAL_EVALUATION_SUITE if q["question"] == question)
        if not matching["in_corpus"]:
            return [{"id": "gap-1", "source": "01_Seller_Policies_Catalog_and_Fulfillment_BASELINE_v1_0.pdf", "similarity": 0.20, "content": "Unrelated"}]
        return [{"id": "hit-1", "source": matching["expected_source"], "similarity": 0.55, "content": "Matched"}]

    with patch("scripts.data_quality.evaluate_retrieval.retrieve_supabase_documents", side_effect=_fake_retrieve):
        summary = run_retrieval_evaluation(top_k=3)

    assert len(seen_roles) == 10
    assert set(seen_roles) == {"CUSTOMER", "SELLER", "SUPPORT", "OPERATIONS", "ADMIN"}
    assert summary["evaluable_questions"] == 9
    assert summary["corpus_coverage_gaps"] == 1
    assert summary["hit_at_1_evaluable"] == 1.0
    assert summary["hit_at_3_evaluable"] == 1.0
    assert summary["results"][7]["result"] == "CORPUS_COVERAGE_GAP"
