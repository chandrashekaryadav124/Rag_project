import argparse
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Callable

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.embeddings import embed_query
from app.core.supabase_client import get_supabase_client


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"

ROLE_KB_FOLDERS: dict[str, str] = {
    "CUSTOMER": "customers_KB",
    "SELLER": "sellers_KB",
    "SUPPORT": "support_KB",
    "OPERATIONS": "operations_KB",
    "ADMIN": "admin_KB",
}

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
BATCH_SIZE = 25
EMBEDDING_DIM = 384


def resolve_role_folders(role: str | None = None) -> dict[str, str]:
    """Return the validated mapping of role_scope -> folder name."""
    if role is None:
        return dict(ROLE_KB_FOLDERS)

    normalized = role.strip().upper()
    if normalized not in ROLE_KB_FOLDERS:
        allowed = ", ".join(ROLE_KB_FOLDERS.keys())
        raise ValueError(f"Unsupported role '{role}'. Expected one of: {allowed}")

    return {normalized: ROLE_KB_FOLDERS[normalized]}


def _classify_policy_status(file_name: str) -> str:
    upper_name = file_name.upper()
    if file_name.startswith("02_") or "BASELINE" in upper_name or "APPROVED" in upper_name:
        return "approved_project_baseline"
    return "reference"


def load_pdf_documents(
    role: str | None = None,
    base_data_dir: Path = DATA_DIR,
) -> list[Document]:
    """Load PDFs from data/<role_folder>/ using LangChain PyPDFLoader."""
    target_folders = resolve_role_folders(role)
    documents: list[Document] = []

    for role_scope, folder_name in target_folders.items():
        pdf_folder = base_data_dir / folder_name
        if not pdf_folder.is_dir():
            raise FileNotFoundError(f"PDF folder not found: {pdf_folder}")

        pdf_files = sorted(
            path for path in pdf_folder.iterdir()
            if path.is_file() and path.suffix.lower() == ".pdf"
        )
        if not pdf_files:
            raise ValueError(f"No PDF documents found in {pdf_folder}")

        for pdf_path in pdf_files:
            loader = PyPDFLoader(str(pdf_path))
            page_docs = loader.load()
            total_pages = len(page_docs)

            for doc in page_docs:
                page_idx = doc.metadata.get("page", 0)
                doc.metadata = {
                    **doc.metadata,
                    "role": role_scope.lower(),
                    "role_scope": role_scope,
                    "source_file": pdf_path.name,
                    "page": page_idx,
                    "page_label": str(doc.metadata.get("page_label", int(page_idx) + 1)),
                    "total_pages": doc.metadata.get("total_pages", total_pages),
                    "policy_status": _classify_policy_status(pdf_path.name),
                }

            documents.extend(page_docs)
            print(f"Loaded [{role_scope}] {pdf_path.name} ({total_pages} pages)")

    return documents


def split_documents(
    documents: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Split loaded LangChain Documents using RecursiveCharacterTextSplitter."""
    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def build_supabase_records(
    chunks: list[Document],
    embed_fn: Callable[[str], list[float]] = embed_query,
) -> list[dict]:
    """Convert chunked LangChain Documents into embedded Supabase records."""
    records: list[dict] = []
    chunk_counters: dict[tuple[str, str], int] = defaultdict(int)

    for chunk in chunks:
        text = chunk.page_content.strip()
        if not text:
            continue

        metadata = dict(chunk.metadata or {})
        role_scope = str(metadata.get("role_scope") or metadata.get("role", "")).upper()
        source_file = str(metadata.get("source_file") or Path(metadata.get("source", "unknown.pdf")).name)

        if not role_scope:
            raise ValueError(f"Missing role_scope metadata for chunk from '{source_file}'")

        key = (role_scope, source_file)
        chunk_index = chunk_counters[key]
        chunk_counters[key] += 1

        embedding = embed_fn(text)
        if len(embedding) != EMBEDDING_DIM:
            raise ValueError(
                f"Invalid embedding dimension {len(embedding)} for {source_file} chunk {chunk_index}"
            )

        chunk_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_DNS,
                f"{role_scope}:{source_file}:{chunk_index}",
            )
        )
        records.append({
            "id": chunk_id,
            "role_scope": role_scope,
            "title": source_file,
            "content": text,
            "source": source_file,
            "chunk_index": chunk_index,
            "metadata": metadata,
            "embedding": [float(value) for value in embedding],
        })

    return records


def ingest_pdfs_to_supabase(
    role: str | None = None,
    base_data_dir: Path = DATA_DIR,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    batch_size: int = BATCH_SIZE,
    replace_existing: bool = False,
) -> dict[str, int]:
    """Load PDFs from data/, split with LangChain, embed, and upsert to Supabase."""
    documents = load_pdf_documents(role=role, base_data_dir=base_data_dir)
    chunks = split_documents(
        documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    records = build_supabase_records(chunks)

    supabase = get_supabase_client()
    counts_by_role: dict[str, int] = defaultdict(int)

    if replace_existing:
        for role_scope in resolve_role_folders(role):
            supabase.table("knowledge_documents").delete().eq("role_scope", role_scope).execute()

    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        supabase.table("knowledge_documents").upsert(
            batch,
            on_conflict="id",
        ).execute()

    for record in records:
        counts_by_role[record["role_scope"]] += 1

    return dict(counts_by_role)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest role-scoped PDF files from data/ into Supabase pgvector."
    )
    parser.add_argument(
        "--role",
        type=str,
        default=None,
        help="Optional role scope to ingest (CUSTOMER, SELLER, SUPPORT, OPERATIONS, ADMIN).",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Delete existing rows for each processed role_scope before upserting.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load and chunk PDFs only, without computing embeddings or writing to Supabase.",
    )
    return parser.parse_args()


def main():
    args = _parse_args()
    print("\n=== PDF RAG INGESTION (PyPDFLoader + RecursiveCharacterTextSplitter) ===")

    if args.dry_run:
        docs = load_pdf_documents(role=args.role)
        chunks = split_documents(docs)
        per_role: dict[str, int] = defaultdict(int)
        for chunk in chunks:
            per_role[chunk.metadata["role_scope"]] += 1
        print(f"Dry run complete: {len(docs)} pages -> {len(chunks)} chunks")
        for role_scope, count in per_role.items():
            print(f"  {role_scope}: {count} chunks")
        return

    summary = ingest_pdfs_to_supabase(
        role=args.role,
        replace_existing=args.replace,
    )
    print("\n=== INGESTION COMPLETE ===")
    for role_scope, count in summary.items():
        print(f"  {role_scope}: {count} chunks")


if __name__ == "__main__":
    main()
