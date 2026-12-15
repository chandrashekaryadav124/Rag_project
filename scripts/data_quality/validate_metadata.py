import argparse
import csv
import json
import re
from pathlib import Path

from scripts.data_quality._common import (
    EMBEDDING_DIMENSIONS,
    MANIFEST_COLUMNS,
    MANIFEST_DEFAULT_PATH,
    fetch_supabase_knowledge_documents,
)

VALID_ROLES = {"CUSTOMER", "SELLER", "SUPPORT", "OPERATIONS", "ADMIN"}
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def validate_manifest(manifest_path: Path = MANIFEST_DEFAULT_PATH) -> dict:
    """Validate manifest CSV completeness, types, role scopes, and hygiene."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Metadata manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = tuple(reader.fieldnames or ())
        rows = list(reader)

    missing_columns = [col for col in MANIFEST_COLUMNS if col not in fieldnames]
    errors: list[str] = []
    missing_document_dates = 0

    for idx, row in enumerate(rows, start=1):
        for req in (
            "document_id",
            "source_filename",
            "source",
            "category",
            "role_scope",
            "ingested_at",
            "page_number",
            "chunk_id",
            "content_hash",
            "embedding_model",
            "embedding_dimensions",
        ):
            if not str(row.get(req) or "").strip():
                errors.append(f"Row {idx}: missing '{req}'")

        if str(row.get("role_scope") or "").strip().upper() not in VALID_ROLES:
            errors.append(f"Row {idx}: invalid role_scope '{row.get('role_scope')}'")

        if not _SHA256_RE.match(str(row.get("content_hash") or "").strip()):
            errors.append(f"Row {idx}: invalid content_hash")

        if str(row.get("embedding_dimensions") or "").strip() != str(EMBEDDING_DIMENSIONS):
            errors.append(f"Row {idx}: unexpected embedding_dimensions '{row.get('embedding_dimensions')}'")

        if ":\\" in str(row.get("source") or ""):
            errors.append(f"Row {idx}: machine-local path exposed in source")

        if not str(row.get("document_date") or "").strip():
            missing_document_dates += 1

    return {
        "manifest_path": str(manifest_path),
        "rows_checked": len(rows),
        "missing_columns": missing_columns,
        "validation_errors": errors,
        "valid": len(missing_columns) == 0 and len(errors) == 0 and len(rows) > 0,
        "rows_without_source_document_date": missing_document_dates,
    }


def inspect_supabase_metadata_quality() -> dict:
    """Read-only metadata audit of stored Supabase knowledge_documents rows."""
    rows = fetch_supabase_knowledge_documents()
    missing_source = 0
    missing_category = 0
    missing_ingested_at_key = 0
    missing_created_at = 0
    invalid_role_scope = 0
    local_windows_path_in_meta = 0
    legacy_chroma_keys = 0

    for row in rows:
        meta = row.get("metadata") or {}
        if not row.get("source"):
            missing_source += 1
        if not meta.get("category"):
            missing_category += 1
        if not meta.get("ingested_at"):
            missing_ingested_at_key += 1
        if not row.get("created_at"):
            missing_created_at += 1
        if str(row.get("role_scope") or "").upper() not in VALID_ROLES:
            invalid_role_scope += 1
        if ":\\" in str(meta.get("source") or ""):
            local_windows_path_in_meta += 1
        if "chroma_original_id" in meta or "original_collection" in meta:
            legacy_chroma_keys += 1

    return {
        "supabase_rows_checked": len(rows),
        "missing_source": missing_source,
        "missing_metadata_category": missing_category,
        "missing_metadata_ingested_at": missing_ingested_at_key,
        "missing_created_at": missing_created_at,
        "invalid_role_scope": invalid_role_scope,
        "legacy_windows_path_in_metadata": local_windows_path_in_meta,
        "legacy_chroma_metadata_rows": legacy_chroma_keys,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate metadata manifest and inspect Supabase metadata.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_DEFAULT_PATH)
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    result = {"manifest": validate_manifest(args.manifest)}
    if not args.manifest_only:
        result["supabase"] = inspect_supabase_metadata_quality()

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        m = result["manifest"]
        print("=== METADATA MANIFEST VALIDATION ===")
        print(f"Rows checked                  : {m['rows_checked']}")
        print(f"Valid                         : {m['valid']}")
        print(f"Validation errors             : {len(m['validation_errors'])}")
        print(f"Rows missing PDF CreationDate : {m['rows_without_source_document_date']}")
        if "supabase" in result:
            s = result["supabase"]
            print("\n=== SUPABASE READ-ONLY METADATA AUDIT ===")
            for key, val in s.items():
                print(f"{key:32s}: {val}")

    if not result["manifest"]["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
