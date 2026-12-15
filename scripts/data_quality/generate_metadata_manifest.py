import argparse
import csv
from pathlib import Path

from scripts.data_quality._common import (
    DATA_DIR,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    MANIFEST_COLUMNS,
    MANIFEST_DEFAULT_PATH,
    classify_category,
    extract_pdf_creation_dates,
    fetch_supabase_knowledge_documents,
    parse_pdf_date,
    sha256_text,
    stable_document_id,
)
from app.ingestion import ROLE_KB_FOLDERS


def build_manifest_rows(base_data_dir: Path = DATA_DIR) -> list[dict]:
    """
    Build metadata manifest rows strictly from actual Supabase knowledge_documents rows
    enriched with verified PDF creation dates and role/category mappings.
    Never invents missing dates or identifiers.
    """
    rows = fetch_supabase_knowledge_documents()
    pdf_dates = extract_pdf_creation_dates(base_data_dir)
    manifest_rows: list[dict] = []

    for row in rows:
        metadata = dict(row.get("metadata") or {})
        role_scope = str(row.get("role_scope") or "").strip().upper()
        source_filename = str(
            row.get("source")
            or metadata.get("source_file")
            or "unknown.pdf"
        ).strip()
        folder_name = ROLE_KB_FOLDERS.get(role_scope, "")
        relative_source = (
            f"data/{folder_name}/{source_filename}"
            if folder_name
            else source_filename
        )

        page_label = metadata.get("page_label")
        if page_label is None or str(page_label).strip() == "":
            raw_page = metadata.get("page")
            page_number = str(int(raw_page) + 1) if raw_page is not None else ""
        else:
            page_number = str(page_label).strip()

        raw_doc_date = (
            metadata.get("creationdate")
            or metadata.get("CreationDate")
            or ""
        )
        doc_date = parse_pdf_date(raw_doc_date) or pdf_dates.get((role_scope, source_filename), "")

        manifest_rows.append({
            "document_id": stable_document_id(role_scope, source_filename),
            "source_filename": source_filename,
            "source": relative_source,
            "category": classify_category(role_scope, source_filename),
            "role_scope": role_scope,
            "ingested_at": str(row.get("created_at") or ""),
            "document_date": doc_date,
            "page_number": page_number,
            "chunk_id": str(row.get("id") or ""),
            "content_hash": sha256_text((row.get("content") or "").strip()),
            "embedding_model": EMBEDDING_MODEL,
            "embedding_dimensions": EMBEDDING_DIMENSIONS,
        })

    return manifest_rows


def write_manifest_csv(
    output_path: Path = MANIFEST_DEFAULT_PATH,
    base_data_dir: Path = DATA_DIR,
) -> tuple[Path, int]:
    rows = build_manifest_rows(base_data_dir=base_data_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MANIFEST_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    return output_path, len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate V0.4 Data Engineer metadata manifest CSV.")
    parser.add_argument(
        "--output",
        type=Path,
        default=MANIFEST_DEFAULT_PATH,
        help="Output CSV path.",
    )
    args = parser.parse_args()

    out_path, count = write_manifest_csv(output_path=args.output)
    print(f"Generated {count} manifest rows at: {out_path}")


if __name__ == "__main__":
    main()
