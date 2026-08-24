"""Export trusted local Qdrant collections to a portable Parquet archive.

This reproduces the original export path, which reads Qdrant's local SQLite
storage. The database must come from a trusted source because stored points are
deserialized with pickle. No host path is written to the output manifest.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sqlite3
import sys
from pathlib import Path
from typing import Any, Iterable

import pyarrow as pa
import pyarrow.parquet as pq


DEFAULT_VECTOR_SIZE = 0
DOCUMENT_PREVIEW_CHARS = 800
S3_VECTOR_METADATA_EXCLUDE_KEYS = {"text_preview", "text_for_embedding_preview"}


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def input_files_from_manifest(qdrant_path: Path, chunks_dir: Path | None) -> list[Path]:
    manifest_path = qdrant_path / "manifest.json"
    manifest = load_json(manifest_path)
    recorded = [Path(path) for path in manifest.get("input_files", [])]
    files = [chunks_dir / path.name for path in recorded] if chunks_dir else recorded
    missing = [str(path) for path in files if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing chunk input files from manifest: {missing}")
    return files


def clean_metadata(payload: dict[str, Any], exclude_keys: set[str] | None = None) -> dict[str, Any]:
    exclude_keys = exclude_keys or set()
    return {
        key: value
        for key, value in payload.items()
        if key not in exclude_keys and value is not None
    }


def public_artifact_id(value: Any) -> str | None:
    """Return a non-host-specific identifier suitable for a public manifest."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    path = Path(text)
    if path.is_absolute() or path.exists():
        return path.name
    if "/" in text:
        return text.replace("\\", "/")
    return path.name


def document_from_row(row_index: int, row: dict[str, Any]) -> dict[str, Any]:
    metadata = dict(row.get("metadata") or {})
    text_original = row.get("text_original") or ""
    text_for_embedding = row.get("text_for_embedding") or ""
    chunk_id = row.get("id")
    if not chunk_id:
        raise ValueError(f"row={row_index}: missing id")

    return {
        "row": row_index,
        "chunk_id": chunk_id,
        "text_original": text_original,
        "text_for_embedding": text_for_embedding,
        "text_preview": text_original[:DOCUMENT_PREVIEW_CHARS],
        "text_for_embedding_preview": text_for_embedding[:DOCUMENT_PREVIEW_CHARS],
        "metadata_json": compact_json(metadata),
        "article_id": metadata.get("article_id"),
        "record_code": metadata.get("record_code"),
        "record_title": metadata.get("record_title"),
        "article_title": metadata.get("article_title"),
        "date_raw": metadata.get("date_raw"),
        "date": metadata.get("date"),
        "year": metadata.get("year"),
        "reign_date": metadata.get("reign_date"),
        "ganji": metadata.get("ganji"),
        "subjects": metadata.get("subjects") or [],
        "people": metadata.get("people") or [],
        "people_refs": metadata.get("people_refs") or [],
        "people_sorts": metadata.get("people_sorts") or [],
        "has_saron": metadata.get("has_saron"),
        "source_file": metadata.get("source_file"),
        "record_title_source": metadata.get("record_title_source"),
        "original_article_id": metadata.get("original_article_id"),
        "chunk_index": metadata.get("chunk_index"),
        "chunk_total": metadata.get("chunk_total"),
        "chunking": metadata.get("chunking"),
    }


def iter_chunk_documents(input_files: list[Path], limit: int | None = None):
    row_index = 0
    for path in input_files:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                if limit is not None and row_index >= limit:
                    return
                row = json.loads(line)
                yield document_from_row(row_index, row)
                row_index += 1


def parquet_writer(path: Path, table: pa.Table, writer: pq.ParquetWriter | None) -> pq.ParquetWriter:
    if writer is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = pq.ParquetWriter(path, table.schema, compression="zstd")
    writer.write_table(table)
    return writer


def write_documents_parquet(
    *,
    input_files: list[Path],
    output_path: Path,
    batch_size: int,
    limit: int | None,
    progress_every: int,
) -> dict[str, Any]:
    writer: pq.ParquetWriter | None = None
    batch: list[dict[str, Any]] = []
    count = 0
    try:
        for record in iter_chunk_documents(input_files, limit=limit):
            batch.append(record)
            count += 1
            if len(batch) >= batch_size:
                table = pa.Table.from_pylist(batch)
                writer = parquet_writer(output_path, table, writer)
                batch.clear()
            if progress_every and count % progress_every == 0:
                print(f"[documents] exported={count}", flush=True)
        if batch:
            table = pa.Table.from_pylist(batch)
            writer = parquet_writer(output_path, table, writer)
    finally:
        if writer is not None:
            writer.close()
    return {
        "path": output_path.name,
        "rows": count,
        "format": "parquet",
        "compression": "zstd",
    }


def iter_qdrant_points(qdrant_path: Path, collection_name: str, limit: int | None = None):
    storage_path = qdrant_path / "collection" / collection_name / "storage.sqlite"
    if not storage_path.exists():
        raise FileNotFoundError(f"Qdrant SQLite storage not found: {storage_path}")

    seen = 0
    con = sqlite3.connect(f"file:{storage_path}?mode=ro", uri=True)
    try:
        for (blob,) in con.execute("select point from points"):
            if limit is not None and seen >= limit:
                return
            yield pickle.loads(blob)
            seen += 1
    finally:
        con.close()


def validate_vector(vector: Iterable[Any], *, chunk_id: str | None, vector_size: int) -> list[float]:
    values = [float(value) for value in vector]
    if len(values) != vector_size:
        raise ValueError(f"{chunk_id}: expected vector size {vector_size}, got {len(values)}")
    if not any(value != 0.0 for value in values):
        raise ValueError(f"{chunk_id}: zero vector is not valid for cosine search")
    for value in values:
        if not math.isfinite(value):
            raise ValueError(f"{chunk_id}: vector contains NaN or Infinity")
    return values


def vector_table(records: list[dict[str, Any]], *, vector_size: int) -> pa.Table:
    flat_vectors = []
    for record in records:
        flat_vectors.extend(record["vector"])

    vector_values = pa.array(flat_vectors, type=pa.float32())
    vector_array = pa.FixedSizeListArray.from_arrays(vector_values, vector_size)
    return pa.table(
        {
            "point_id": pa.array([record["point_id"] for record in records], type=pa.int64()),
            "chunk_id": pa.array([record["chunk_id"] for record in records], type=pa.string()),
            "vector": vector_array,
            "metadata_json": pa.array([record["metadata_json"] for record in records], type=pa.string()),
        }
    )


def point_to_vector_record(point: Any, *, vector_size: int) -> dict[str, Any]:
    payload = dict(point.payload or {})
    chunk_id = payload.get("chunk_id")
    if not chunk_id:
        raise ValueError(f"point_id={point.id}: missing chunk_id")
    metadata = clean_metadata(payload, exclude_keys=S3_VECTOR_METADATA_EXCLUDE_KEYS)
    return {
        "point_id": int(point.id),
        "chunk_id": str(chunk_id),
        "vector": validate_vector(point.vector, chunk_id=str(chunk_id), vector_size=vector_size),
        "metadata_json": compact_json(metadata),
    }


def write_vectors_parquet(
    *,
    qdrant_path: Path,
    collection_name: str,
    variant: str,
    output_path: Path,
    vector_size: int,
    batch_size: int,
    limit: int | None,
    progress_every: int,
) -> dict[str, Any]:
    writer: pq.ParquetWriter | None = None
    batch: list[dict[str, Any]] = []
    count = 0
    max_metadata_bytes = {"bytes": 0, "chunk_id": None}
    try:
        for point in iter_qdrant_points(qdrant_path, collection_name, limit=limit):
            record = point_to_vector_record(point, vector_size=vector_size)
            metadata_bytes = len(record["metadata_json"].encode("utf-8"))
            if metadata_bytes > max_metadata_bytes["bytes"]:
                max_metadata_bytes = {"bytes": metadata_bytes, "chunk_id": record["chunk_id"]}
            batch.append(record)
            count += 1
            if len(batch) >= batch_size:
                table = vector_table(batch, vector_size=vector_size)
                writer = parquet_writer(output_path, table, writer)
                batch.clear()
            if progress_every and count % progress_every == 0:
                print(f"[{variant}] exported={count}", flush=True)
        if batch:
            table = vector_table(batch, vector_size=vector_size)
            writer = parquet_writer(output_path, table, writer)
    finally:
        if writer is not None:
            writer.close()
    return {
        "variant": variant,
        "source_collection_role": variant,
        "path": output_path.name,
        "rows": count,
        "vector_size": vector_size,
        "format": "parquet",
        "compression": "zstd",
        "metadata_excluded_keys": sorted(S3_VECTOR_METADATA_EXCLUDE_KEYS),
        "max_metadata_bytes": max_metadata_bytes,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Qdrant local DB into a portable Parquet embedding archive.")
    parser.add_argument("--qdrant-path", required=True)
    parser.add_argument(
        "--chunks-dir",
        default=None,
        help="Directory containing the logical input file names recorded by the public builder.",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--variant", choices=["base", "lora", "both"], default="both")
    parser.add_argument("--limit", type=int, default=0, help="Use 0 for all rows.")
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--progress-every", type=int, default=50000)
    parser.add_argument("--skip-documents", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--archive-name", default=None)
    parser.add_argument("--vector-size", type=int, default=0, help="Use 0 to read from the Qdrant manifest.")
    parser.add_argument("--base-collection", default=None)
    parser.add_argument("--lora-collection", default=None)
    return parser.parse_args()


def ensure_output_dir(output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"Output directory is not empty: {output_dir}. Use --overwrite to write into it.")
    output_dir.mkdir(parents=True, exist_ok=True)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()
    qdrant_path = Path(args.qdrant_path)
    output_dir = Path(args.output_dir)
    limit = args.limit or None
    ensure_output_dir(output_dir, args.overwrite)

    qdrant_manifest = load_json(qdrant_path / "manifest.json")
    input_files = input_files_from_manifest(
        qdrant_path,
        Path(args.chunks_dir) if args.chunks_dir else None,
    )
    manifest_collections = qdrant_manifest.get("collections") or {}
    vector_size = (
        args.vector_size
        or (manifest_collections.get("base") or {}).get("vector_size")
        or (manifest_collections.get("lora") or {}).get("vector_size")
        or DEFAULT_VECTOR_SIZE
    )
    if not vector_size:
        raise ValueError("Vector size is missing. Pass --vector-size or provide it in the source manifest.")
    collection_names = {
        "base": args.base_collection
        or (manifest_collections.get("base") or {}).get("collection")
        or None,
        "lora": args.lora_collection
        or (manifest_collections.get("lora") or {}).get("collection")
        or None,
    }

    requested_variants = ["base", "lora"] if args.variant == "both" else [args.variant]
    missing_collections = [variant for variant in requested_variants if not collection_names[variant]]
    if missing_collections:
        raise ValueError(
            "Collection names are missing for: "
            f"{missing_collections}. Pass --base-collection/--lora-collection or provide them in the source manifest."
        )

    archive: dict[str, Any] = {
        "archive_name": args.archive_name or output_dir.name,
        "archive_format": "portable-parquet-embedding-dataset",
        "schema_version": "1.0.0",
        "source_backend": "qdrant-local",
        "base_model": public_artifact_id(qdrant_manifest.get("base_model")),
        "model_revision": qdrant_manifest.get("model_revision"),
        "adapter_id": (
            public_artifact_id(qdrant_manifest.get("adapter_id"))
            if qdrant_manifest.get("adapter_id")
            else Path(str(qdrant_manifest.get("adapter_dir"))).name
            if qdrant_manifest.get("adapter_dir")
            else None
        ),
        "adapter_revision": qdrant_manifest.get("adapter_revision"),
        "dimension": vector_size,
        "distance_metric": "cosine",
        "normalize_embeddings": True,
        "document_embedding_instruction": None,
        "query_instruction": qdrant_manifest.get("query_instruction"),
        "vector_text": qdrant_manifest.get("vector_text"),
        "limit": limit,
        "documents": None,
        "vectors": {},
    }

    if not args.skip_documents:
        archive["documents"] = write_documents_parquet(
            input_files=input_files,
            output_path=output_dir / "documents.parquet",
            batch_size=args.batch_size,
            limit=limit,
            progress_every=args.progress_every,
        )

    variants = requested_variants
    for variant in variants:
        collection_name = collection_names[variant]
        archive["vectors"][variant] = write_vectors_parquet(
            qdrant_path=qdrant_path,
            collection_name=collection_name,
            variant=variant,
            output_path=output_dir / f"{variant}_vectors.parquet",
            vector_size=vector_size,
            batch_size=args.batch_size,
            limit=limit,
            progress_every=args.progress_every,
        )

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(archive, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(archive, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

