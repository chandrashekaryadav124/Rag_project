import argparse
import json
from collections import defaultdict
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.ingestion import CHUNK_OVERLAP, CHUNK_SIZE
from scripts.data_quality._common import (
    DATA_DIR,
    clean_page_text,
    discover_role_pdfs,
    fetch_supabase_knowledge_documents,
    sha256_file,
    sha256_text,
)


def detect_corpus_duplicates(
    base_data_dir: Path = DATA_DIR,
    check_supabase: bool = True,
) -> dict:
    """Detect duplicate source PDFs, duplicate fresh chunks, and duplicate live Supabase chunks."""
    pdfs = discover_role_pdfs(base_data_dir)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    file_hashes: dict[str, list[str]] = defaultdict(list)
    text_hashes: dict[str, list[str]] = defaultdict(list)
    chunk_hashes: dict[str, list[str]] = defaultdict(list)
    total_fresh_chunks = 0

    for role_scope, _, pdf_path in pdfs:
        rel_name = f"{role_scope}/{pdf_path.name}"
        file_hashes[sha256_file(pdf_path)].append(rel_name)

        reader = PdfReader(str(pdf_path))
        cleaned_pages: list[str] = []
        for page_num, page in enumerate(reader.pages, start=1):
            cleaned, _ = clean_page_text(page.extract_text() or "")
            if cleaned:
                cleaned_pages.append(cleaned)
                for chunk in splitter.split_text(cleaned):
                    stripped = chunk.strip()
                    if stripped:
                        total_fresh_chunks += 1
                        chunk_hashes[sha256_text(stripped)].append(f"{rel_name}#p{page_num}")

        full_text_hash = sha256_text("\n".join(cleaned_pages))
        text_hashes[full_text_hash].append(rel_name)

    dup_files = {h: paths for h, paths in file_hashes.items() if len(paths) > 1}
    dup_doc_texts = {h: paths for h, paths in text_hashes.items() if len(paths) > 1}
    dup_fresh_chunks = {h: locs for h, locs in chunk_hashes.items() if len(locs) > 1}

    report = {
        "files_checked": len(pdfs),
        "duplicate_binary_files": len(dup_files),
        "duplicate_document_texts": len(dup_doc_texts),
        "fresh_chunks_checked": total_fresh_chunks,
        "duplicate_fresh_chunk_groups": len(dup_fresh_chunks),
        "duplicate_fresh_extra_chunks": sum(len(v) - 1 for v in dup_fresh_chunks.values()),
        "duplicate_fresh_details": dup_fresh_chunks,
        "supabase_checked": False,
        "supabase_chunks_checked": 0,
        "supabase_duplicate_chunk_groups": 0,
        "supabase_duplicate_extra_chunks": 0,
    }

    if check_supabase:
        rows = fetch_supabase_knowledge_documents()
        sb_hashes: dict[str, list[str]] = defaultdict(list)
        for row in rows:
            h = sha256_text((row.get("content") or "").strip())
            sb_hashes[h].append(f"{row.get('role_scope')}:{row.get('source')}:{row.get('id')}")
        sb_dups = {h: locs for h, locs in sb_hashes.items() if len(locs) > 1}
        report["supabase_checked"] = True
        report["supabase_chunks_checked"] = len(rows)
        report["supabase_duplicate_chunk_groups"] = len(sb_dups)
        report["supabase_duplicate_extra_chunks"] = sum(len(v) - 1 for v in sb_dups.values())

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect duplicate PDFs and text chunks.")
    parser.add_argument("--local-only", action="store_true", help="Skip Supabase live check.")
    parser.add_argument("--json", action="store_true", help="Output JSON.")
    args = parser.parse_args()

    report = detect_corpus_duplicates(check_supabase=not args.local_only)
    if args.json:
        print(json.dumps(report, indent=2))
        return

    print("=== DUPLICATE DETECTION REPORT ===")
    print(f"PDF files checked               : {report['files_checked']}")
    print(f"Duplicate binary PDFs           : {report['duplicate_binary_files']}")
    print(f"Duplicate extracted PDF texts   : {report['duplicate_document_texts']}")
    print(f"Cleaned chunks checked          : {report['fresh_chunks_checked']}")
    print(f"Duplicate cleaned chunk groups  : {report['duplicate_fresh_chunk_groups']} (extra={report['duplicate_fresh_extra_chunks']})")
    if report["supabase_checked"]:
        print(f"Supabase stored chunks checked  : {report['supabase_chunks_checked']}")
        print(f"Supabase duplicate chunk groups : {report['supabase_duplicate_chunk_groups']} (extra={report['supabase_duplicate_extra_chunks']})")


if __name__ == "__main__":
    main()
