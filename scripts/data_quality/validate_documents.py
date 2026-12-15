import argparse
import json
from pathlib import Path

from pypdf import PdfReader

from scripts.data_quality._common import (
    DATA_DIR,
    classify_category,
    clean_page_text,
    discover_role_pdfs,
)


def validate_corpus_documents(base_data_dir: Path = DATA_DIR) -> dict:
    """
    Audit all local role-scoped PDFs for empty documents/pages, PDF extraction artifacts,
    encoding issues, broken line breaks, excessive whitespace, and missing metadata.
    Does not mutate source PDFs or production database records.
    """
    pdfs = discover_role_pdfs(base_data_dir)

    summary = {
        "documents_checked": len(pdfs),
        "pages_checked": 0,
        "empty_documents": 0,
        "empty_pages": 0,
        "pages_with_encoding_fixes": 0,
        "pages_with_header_footer_artifacts": 0,
        "artifact_lines_removed": 0,
        "broken_line_joins": 0,
        "pages_with_whitespace_normalized": 0,
        "documents_missing_creation_date": 0,
        "per_document": [],
    }

    for role_scope, folder_name, pdf_path in pdfs:
        reader = PdfReader(str(pdf_path))
        page_count = len(reader.pages)
        pdf_meta = reader.metadata or {}
        has_creation_date = bool(str(pdf_meta.get("/CreationDate") or "").strip())
        if not has_creation_date:
            summary["documents_missing_creation_date"] += 1

        doc_empty_pages = 0
        doc_encoding_pages = 0
        doc_artifact_pages = 0
        doc_artifact_lines = 0
        doc_line_joins = 0
        doc_ws_pages = 0
        non_empty_chars = 0

        for page in reader.pages:
            summary["pages_checked"] += 1
            raw_text = page.extract_text() or ""
            cleaned, stats = clean_page_text(raw_text)

            if len(cleaned) < 10:
                summary["empty_pages"] += 1
                doc_empty_pages += 1
            else:
                non_empty_chars += len(cleaned)

            if stats["encoding_fixes"]:
                summary["pages_with_encoding_fixes"] += 1
                doc_encoding_pages += 1
            if stats["artifact_lines_removed"] > 0:
                summary["pages_with_header_footer_artifacts"] += 1
                summary["artifact_lines_removed"] += stats["artifact_lines_removed"]
                doc_artifact_pages += 1
                doc_artifact_lines += stats["artifact_lines_removed"]
            if stats["broken_line_joins"] > 0:
                summary["broken_line_joins"] += stats["broken_line_joins"]
                doc_line_joins += stats["broken_line_joins"]
            if stats["whitespace_normalized"]:
                summary["pages_with_whitespace_normalized"] += 1
                doc_ws_pages += 1

        if non_empty_chars == 0:
            summary["empty_documents"] += 1

        summary["per_document"].append({
            "role_scope": role_scope,
            "folder": folder_name,
            "filename": pdf_path.name,
            "category": classify_category(role_scope, pdf_path.name),
            "pages": page_count,
            "empty_pages": doc_empty_pages,
            "encoding_fix_pages": doc_encoding_pages,
            "artifact_pages": doc_artifact_pages,
            "artifact_lines_removed": doc_artifact_lines,
            "broken_line_joins": doc_line_joins,
            "whitespace_normalized_pages": doc_ws_pages,
            "has_pdf_creation_date": has_creation_date,
        })

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate local MerchAI PDF documents.")
    parser.add_argument("--json", action="store_true", help="Output JSON report.")
    args = parser.parse_args()

    report = validate_corpus_documents()
    if args.json:
        print(json.dumps(report, indent=2))
        return

    print("=== DOCUMENT VALIDATION & CLEANING AUDIT ===")
    print(f"Documents checked             : {report['documents_checked']}")
    print(f"Pages checked                 : {report['pages_checked']}")
    print(f"Empty documents               : {report['empty_documents']}")
    print(f"Empty pages                   : {report['empty_pages']}")
    print(f"Pages with encoding fixes     : {report['pages_with_encoding_fixes']}")
    print(f"Pages with header/footer tags : {report['pages_with_header_footer_artifacts']} ({report['artifact_lines_removed']} lines)")
    print(f"Broken hyphenated line joins  : {report['broken_line_joins']}")
    print(f"Pages whitespace-normalized   : {report['pages_with_whitespace_normalized']}")
    print(f"PDFs missing /CreationDate    : {report['documents_missing_creation_date']}")


if __name__ == "__main__":
    main()
