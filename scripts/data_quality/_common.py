import hashlib
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

load_dotenv(BASE_DIR / ".env", override=False)

from app.core.embeddings import EMBEDDING_MODEL
from app.core.supabase_client import get_supabase_client
from app.ingestion import ROLE_KB_FOLDERS

DATA_DIR = BASE_DIR / "data"
MANIFEST_DEFAULT_PATH = BASE_DIR / "docs" / "v0.4-data-engineer" / "metadata_manifest.csv"
EMBEDDING_DIMENSIONS = 384

CATEGORY_BY_ROLE_AND_FILE: dict[tuple[str, str], str] = {
    ("CUSTOMER", "01_Customer_Knowledge_Base_Data_and_RAG_Guidelines.pdf"): "customer_catalog_and_data_reference",
    ("CUSTOMER", "02_Customer_Policies_and_FAQ_APPROVED_PROJECT_BASELINE_v1_0.pdf"): "customer_policies_and_faq",
    ("SELLER", "01_Seller_Policies_Catalog_and_Fulfillment_BASELINE_v1_0.pdf"): "seller_policies_and_catalog",
    ("SUPPORT", "01_Support_SOP_Tickets_Returns_and_Escalation_BASELINE_v1_0.pdf"): "support_sop_and_escalations",
    ("OPERATIONS", "01_Operations_Inventory_and_Logistics_SLA_BASELINE_v1_0.pdf"): "operations_inventory_and_logistics_sla",
    ("ADMIN", "01_Admin_Governance_RBAC_and_Analytics_BASELINE_v1_0.pdf"): "admin_governance_rbac_and_analytics",
}

DEFAULT_CATEGORY_BY_ROLE: dict[str, str] = {
    "CUSTOMER": "customer_general_kb",
    "SELLER": "seller_general_kb",
    "SUPPORT": "support_general_kb",
    "OPERATIONS": "operations_general_kb",
    "ADMIN": "admin_general_kb",
}

MANIFEST_COLUMNS: tuple[str, ...] = (
    "document_id",
    "source_filename",
    "source",
    "category",
    "role_scope",
    "ingested_at",
    "document_date",
    "page_number",
    "chunk_id",
    "content_hash",
    "embedding_model",
    "embedding_dimensions",
)

_BANNER_LINE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^AI Commerce\s*\|\s*Customer RAG Knowledge Base\s*\|\s*Dataset-derived reference$", re.IGNORECASE),
    re.compile(r"^Page\s+\d+$", re.IGNORECASE),
    re.compile(r"^AI Commerce\s+(CUSTOMER|SELLER|SUPPORT|OPERATIONS|ADMIN)\s+Knowledge Base\s*\|\s*Page\s+\d+\s+of\s+\d+$", re.IGNORECASE),
)

_PDF_DATE_PATTERN = re.compile(
    r"^D:(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})([+-]\d{2}'?\d{2}'?|Z)?$"
)


def classify_category(role_scope: str, filename: str) -> str:
    role_key = role_scope.strip().upper()
    return CATEGORY_BY_ROLE_AND_FILE.get(
        (role_key, filename),
        DEFAULT_CATEGORY_BY_ROLE.get(role_key, "uncategorized"),
    )


def stable_document_id(role_scope: str, filename: str) -> str:
    return str(
        uuid.uuid5(
            uuid.NAMESPACE_DNS,
            f"doc:{role_scope.strip().upper()}:{filename}",
        )
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_pdf_date(raw_value: Any) -> str:
    """Convert PDF metadata date string to ISO-8601 when available; return '' if absent."""
    if not raw_value:
        return ""
    raw = str(raw_value).strip()
    if not raw:
        return ""
    match = _PDF_DATE_PATTERN.match(raw)
    if not match:
        return raw if re.match(r"^\d{4}-\d{2}-\d{2}", raw) else ""
    year, month, day, hour, minute, second, tz = match.groups()
    if not tz or tz == "Z":
        tz_iso = "+00:00"
    else:
        clean_tz = tz.replace("'", "")
        tz_iso = f"{clean_tz[:3]}:{clean_tz[3:5]}" if len(clean_tz) >= 5 else "+00:00"
    return f"{year}-{month}-{day}T{hour}:{minute}:{second}{tz_iso}"


def extract_pdf_creation_dates(base_data_dir: Path = DATA_DIR) -> dict[tuple[str, str], str]:
    """Read real /CreationDate values from local PDF metadata without inventing missing dates."""
    dates: dict[tuple[str, str], str] = {}
    for role_scope, folder_name in ROLE_KB_FOLDERS.items():
        folder = base_data_dir / folder_name
        if not folder.is_dir():
            continue
        for pdf_path in sorted(folder.glob("*.pdf")):
            reader = PdfReader(str(pdf_path))
            meta = reader.metadata or {}
            parsed = parse_pdf_date(meta.get("/CreationDate") or meta.get("creationdate"))
            dates[(role_scope, pdf_path.name)] = parsed
    return dates


def clean_page_text(raw_text: str) -> tuple[str, dict[str, int]]:
    """
    Normalize encoding/whitespace and strip repeated PDF headers, footers, and line-break artifacts
    while keeping headings, policy facts, and paragraph boundaries intact.
    """
    stats = {
        "encoding_fixes": 0,
        "artifact_lines_removed": 0,
        "broken_line_joins": 0,
        "whitespace_normalized": 0,
    }
    text = raw_text or ""

    # 1. Encoding / invisible Unicode whitespace cleanup
    replaced = (
        text.replace("\ufeff", "")
        .replace("\u200b", "")
        .replace("\u00a0", " ")
        .replace("\u202f", " ")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )
    replaced_ctrl = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", replaced)
    if replaced_ctrl != text:
        stats["encoding_fixes"] = 1
    text = replaced_ctrl

    # 2. Strip repeated PDF header/footer lines
    kept_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if any(pattern.match(stripped) for pattern in _BANNER_LINE_PATTERNS):
            stats["artifact_lines_removed"] += 1
            continue
        kept_lines.append(line.rstrip())
    text = "\n".join(kept_lines)

    # 3. Repair lowercase hyphenated PDF line wraps (e.g. "fulfill-\nment" -> "fulfillment")
    joined, join_count = re.subn(r"([a-z]{2,})-\n([a-z]{2,})", r"\1\2", text)
    stats["broken_line_joins"] = join_count
    text = joined

    # 4. Whitespace normalization preserving paragraph boundaries
    normalized = re.sub(r"[ \t]{2,}", " ", text)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
    if normalized != text.strip():
        stats["whitespace_normalized"] = 1

    return normalized, stats


def discover_role_pdfs(base_data_dir: Path = DATA_DIR) -> list[tuple[str, str, Path]]:
    """Return sorted (role_scope, folder_name, pdf_path) across all role KB folders."""
    discovered: list[tuple[str, str, Path]] = []
    for role_scope, folder_name in ROLE_KB_FOLDERS.items():
        folder = base_data_dir / folder_name
        if not folder.is_dir():
            continue
        for pdf_path in sorted(folder.iterdir()):
            if pdf_path.is_file() and pdf_path.suffix.lower() == ".pdf":
                discovered.append((role_scope, folder_name, pdf_path))
    return discovered


def fetch_supabase_knowledge_documents() -> list[dict[str, Any]]:
    """Read-only paginated fetch of public.knowledge_documents rows (without raw embedding floats)."""
    client = get_supabase_client()
    rows: list[dict[str, Any]] = []
    offset = 0
    while True:
        res = (
            client.table("knowledge_documents")
            .select("id, role_scope, title, content, source, chunk_index, metadata, created_at")
            .order("role_scope")
            .order("source")
            .order("chunk_index")
            .range(offset, offset + 499)
            .execute()
        )
        batch = res.data or []
        rows.extend(batch)
        if len(batch) < 500:
            break
        offset += 500
    return rows
