from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.ingestion import (
    ROLE_KB_FOLDERS,
    build_supabase_records,
    ingest_pdfs_to_supabase,
    load_pdf_documents,
    split_documents,
)


def _write_minimal_pdf(path: Path, text: str) -> None:
    """Create a minimal single-page PDF containing extractable text for loader tests."""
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
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for offset in offsets[1:]:
        buf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))


def test_load_and_split_real_project_pdfs():
    documents = load_pdf_documents()
    assert len(documents) > 0

    roles_loaded = {doc.metadata["role_scope"] for doc in documents}
    assert roles_loaded == set(ROLE_KB_FOLDERS.keys())

    chunks = split_documents(documents)
    assert len(chunks) >= len(documents)
    assert all(chunk.page_content.strip() for chunk in chunks)
    assert all("source_file" in chunk.metadata and "policy_status" in chunk.metadata for chunk in chunks)


def test_load_pdf_documents_rejects_unknown_role(tmp_path):
    with pytest.raises(ValueError, match="Unsupported role"):
        load_pdf_documents(role="MANAGER", base_data_dir=tmp_path)


def test_ingest_pdfs_to_supabase_reads_only_pdf_files_with_pypdf_loader(tmp_path, monkeypatch):
    for role_scope, folder_name in ROLE_KB_FOLDERS.items():
        pdf_path = tmp_path / folder_name / f"01_{role_scope.lower()}_BASELINE_v1_0.pdf"
        _write_minimal_pdf(
            pdf_path,
            f"Approved policy baseline document for {role_scope} knowledge retrieval.",
        )

    fake_table = MagicMock()
    fake_table.upsert.return_value.execute.return_value = MagicMock(data=[])
    fake_table.delete.return_value.eq.return_value.execute.return_value = MagicMock(data=[])
    fake_supabase = MagicMock()
    fake_supabase.table.return_value = fake_table

    monkeypatch.setattr("app.ingestion.get_supabase_client", lambda: fake_supabase)
    monkeypatch.setattr("app.ingestion.embed_query", lambda text: [0.05] * 384)

    summary = ingest_pdfs_to_supabase(base_data_dir=tmp_path, replace_existing=True)

    assert set(summary.keys()) == set(ROLE_KB_FOLDERS.keys())
    assert all(count >= 1 for count in summary.values())
    assert fake_table.delete.call_count == len(ROLE_KB_FOLDERS)
    assert fake_table.upsert.call_count == 1


def test_build_supabase_records_validates_embedding_dimensions(tmp_path):
    pdf_path = tmp_path / ROLE_KB_FOLDERS["SELLER"] / "seller_guide.pdf"
    _write_minimal_pdf(pdf_path, "Seller fulfillment SLA baseline guidelines.")

    docs = load_pdf_documents(role="SELLER", base_data_dir=tmp_path)
    chunks = split_documents(docs)

    with pytest.raises(ValueError, match="Invalid embedding dimension"):
        build_supabase_records(chunks, embed_fn=lambda _: [0.1] * 10)
