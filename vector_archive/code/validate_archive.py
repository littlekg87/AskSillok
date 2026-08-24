"""Validate a portable Parquet vector archive before public release."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Iterable

import pyarrow as pa
import pyarrow.parquet as pq


WINDOWS_ABSOLUTE_PATH = re.compile(r"^[A-Za-z]:[\\/]")
HOME_PATH = re.compile(r"(?:^|[\\/])Users[\\/][^\\/]+|(?:^|/)home/[^/]+", re.IGNORECASE)
SECRET_PATTERNS = {
    "aws_access_key": re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "github_token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    "bearer_token": re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]{16,}=*"),
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
}
PROHIBITED_MANIFEST_KEYS = {
    "endpoint",
    "qdrant_path",
    "token_source",
    "auth_scheme",
    "health",
    "models_snapshot",
    "npu_stat_before",
    "npu_stat_after",
    "device",
}
REQUIRED_DOCUMENT_COLUMNS = {
    "row",
    "chunk_id",
    "text_original",
    "text_for_embedding",
    "metadata_json",
    "article_id",
    "record_code",
    "record_title",
    "article_title",
    "date",
    "year",
    "subjects",
    "people",
    "people_refs",
    "original_article_id",
    "chunk_index",
    "chunk_total",
    "chunking",
}
REQUIRED_VECTOR_COLUMNS = {"point_id", "chunk_id", "vector", "metadata_json"}


def iter_json_values(value: Any, location: str = "$") -> Iterable[tuple[str, str, Any]]:
    if isinstance(value, dict):
        for key, item in value.items():
            child = f"{location}.{key}"
            yield child, str(key), item
            yield from iter_json_values(item, child)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from iter_json_values(item, f"{location}[{index}]")


def looks_like_absolute_or_home_path(value: str) -> bool:
    if WINDOWS_ABSOLUTE_PATH.search(value) or HOME_PATH.search(value):
        return True
    return value.startswith("/") and not value.startswith("//")


def scan_manifest(manifest: dict[str, Any]) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    for location, key, value in iter_json_values(manifest):
        if key.lower() in PROHIBITED_MANIFEST_KEYS:
            findings.append({"location": location, "kind": "prohibited_key", "detail": key})
        if not isinstance(value, str):
            continue
        if looks_like_absolute_or_home_path(value):
            findings.append({"location": location, "kind": "host_path", "detail": "redacted"})
        for name, pattern in SECRET_PATTERNS.items():
            if pattern.search(value):
                findings.append({"location": location, "kind": name, "detail": "redacted"})
    return findings


def parquet_ids(path: Path) -> tuple[int, list[str]]:
    parquet_file = pq.ParquetFile(path)
    values: list[str] = []
    for batch in parquet_file.iter_batches(columns=["chunk_id"], batch_size=65536):
        values.extend(str(value) for value in batch.column(0).to_pylist())
    return parquet_file.metadata.num_rows, values


def check_vector_sample(path: Path, expected_dimension: int, sample_size: int) -> dict[str, Any]:
    parquet_file = pq.ParquetFile(path)
    missing_columns = REQUIRED_VECTOR_COLUMNS - set(parquet_file.schema_arrow.names)
    if missing_columns:
        raise ValueError(f"{path.name}: missing vector columns {sorted(missing_columns)}")
    field_type = parquet_file.schema_arrow.field("vector").type
    if not pa.types.is_fixed_size_list(field_type):
        raise ValueError(f"{path.name}: vector must be fixed_size_list<float32>, got {field_type}")
    if field_type.list_size != expected_dimension:
        raise ValueError(
            f"{path.name}: vector dimension {field_type.list_size} != manifest dimension {expected_dimension}"
        )
    if field_type.value_type != pa.float32():
        raise ValueError(f"{path.name}: vector values must be float32, got {field_type.value_type}")

    norms: list[float] = []
    remaining = sample_size
    for batch in parquet_file.iter_batches(columns=["vector"], batch_size=min(sample_size, 1024)):
        for vector in batch.column(0).to_pylist():
            values = [float(value) for value in vector]
            if any(not math.isfinite(value) for value in values):
                raise ValueError(f"{path.name}: sample contains NaN or Infinity")
            norm = math.sqrt(sum(value * value for value in values))
            if norm == 0.0:
                raise ValueError(f"{path.name}: sample contains a zero vector")
            norms.append(norm)
            remaining -= 1
            if remaining == 0:
                break
        if remaining == 0:
            break
    return {
        "dimension": field_type.list_size,
        "sample_size": len(norms),
        "sample_norm_min": min(norms) if norms else None,
        "sample_norm_max": max(norms) if norms else None,
    }


def scan_metadata_paths(path: Path) -> int:
    parquet_file = pq.ParquetFile(path)
    columns = [name for name in ("metadata_json", "source_file") if name in parquet_file.schema_arrow.names]
    findings = 0
    for batch in parquet_file.iter_batches(columns=columns, batch_size=8192):
        for column in batch.columns:
            for value in column.to_pylist():
                if isinstance(value, str) and (WINDOWS_ABSOLUTE_PATH.search(value) or HOME_PATH.search(value)):
                    findings += 1
    return findings


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_archive(archive_dir: Path, sample_size: int, compute_checksums: bool) -> dict[str, Any]:
    manifest_path = archive_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("archive_format") != "portable-parquet-embedding-dataset":
        raise ValueError("Unexpected or missing archive_format")
    if manifest.get("schema_version") != "1.0.0":
        raise ValueError("Public manifest must declare schema_version 1.0.0")
    dimension = int(manifest["dimension"])
    privacy_findings = scan_manifest(manifest)

    documents_path = archive_dir / "documents.parquet"
    document_schema = pq.ParquetFile(documents_path).schema_arrow
    missing_document_columns = REQUIRED_DOCUMENT_COLUMNS - set(document_schema.names)
    if missing_document_columns:
        raise ValueError(f"documents.parquet is missing columns {sorted(missing_document_columns)}")
    document_rows, document_ids = parquet_ids(documents_path)
    if len(set(document_ids)) != len(document_ids):
        raise ValueError("documents.parquet contains duplicate chunk_id values")
    manifest_document_rows = int((manifest.get("documents") or {}).get("rows", -1))
    if manifest_document_rows != document_rows:
        raise ValueError(
            f"manifest documents rows {manifest_document_rows} != documents.parquet rows {document_rows}"
        )

    vector_paths = sorted(archive_dir.glob("*_vectors.parquet"))
    if not vector_paths:
        raise FileNotFoundError(f"No *_vectors.parquet files found in {archive_dir}")

    vectors: dict[str, Any] = {}
    for vector_path in vector_paths:
        rows, vector_ids = parquet_ids(vector_path)
        if rows != document_rows:
            raise ValueError(f"{vector_path.name}: {rows} rows != documents rows {document_rows}")
        if vector_ids != document_ids:
            raise ValueError(f"{vector_path.name}: chunk_id order does not match documents.parquet")
        variant = vector_path.name.removesuffix("_vectors.parquet")
        manifest_vector = (manifest.get("vectors") or {}).get(variant) or {}
        if int(manifest_vector.get("rows", -1)) != rows:
            raise ValueError(f"{vector_path.name}: manifest row count does not match")
        if int(manifest_vector.get("vector_size", -1)) != dimension:
            raise ValueError(f"{vector_path.name}: manifest vector_size does not match dimension")
        details = check_vector_sample(vector_path, dimension, sample_size)
        details["rows"] = rows
        vectors[vector_path.name] = details

    metadata_path_findings = scan_metadata_paths(documents_path)
    if metadata_path_findings:
        privacy_findings.append(
            {
                "location": "documents.parquet",
                "kind": "host_path",
                "detail": f"{metadata_path_findings} metadata value(s)",
            }
        )

    files = [manifest_path, documents_path, *vector_paths]
    checksums = {path.name: sha256_file(path) for path in files} if compute_checksums else None
    return {
        "status": "ok" if not privacy_findings else "privacy_review_required",
        "archive": archive_dir.name,
        "dimension": dimension,
        "documents_rows": document_rows,
        "unique_chunk_ids": len(document_ids),
        "vectors": vectors,
        "privacy_findings": privacy_findings,
        "checksums": checksums,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_dir")
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--checksums", action="store_true")
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    report = validate_archive(Path(args.archive_dir), args.sample_size, args.checksums)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["privacy_findings"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
