"""Build a database-neutral Parquet archive with local Qwen3 and LoRA models."""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import pyarrow as pa
import pyarrow.parquet as pq
from peft import PeftModel
from sentence_transformers import SentenceTransformer


ARCHIVE_FORMAT = "portable-parquet-embedding-dataset"
SCHEMA_VERSION = "1.0.0"
DOCUMENT_PREVIEW_CHARS = 800
METADATA_EXCLUDE_KEYS = {"text_preview", "text_for_embedding_preview"}
DEFAULT_QUERY_INSTRUCTION = (
    "Given a historical research query about the Annals of the Joseon Dynasty, "
    "retrieve relevant passages that answer the query"
)

DOCUMENT_SCHEMA = pa.schema(
    [
        ("row", pa.int64()),
        ("chunk_id", pa.string()),
        ("text_original", pa.string()),
        ("text_for_embedding", pa.string()),
        ("text_preview", pa.string()),
        ("text_for_embedding_preview", pa.string()),
        ("metadata_json", pa.string()),
        ("article_id", pa.string()),
        ("record_code", pa.string()),
        ("record_title", pa.string()),
        ("article_title", pa.string()),
        ("date_raw", pa.string()),
        ("date", pa.string()),
        ("year", pa.int64()),
        ("reign_date", pa.string()),
        ("ganji", pa.string()),
        ("subjects", pa.list_(pa.string())),
        ("people", pa.list_(pa.string())),
        ("people_refs", pa.list_(pa.string())),
        ("people_sorts", pa.list_(pa.string())),
        ("has_saron", pa.bool_()),
        ("source_file", pa.string()),
        ("record_title_source", pa.string()),
        ("original_article_id", pa.string()),
        ("chunk_index", pa.int64()),
        ("chunk_total", pa.int64()),
        ("chunking", pa.string()),
    ]
)


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def public_artifact_id(value: str | None) -> str | None:
    """Return a public-safe model identifier without storing a host path."""
    if not value:
        return None
    path = Path(value)
    if path.is_absolute() or path.exists():
        return path.name
    return value.replace("\\", "/")


def require_public_identifier(name: str, value: str | None) -> str | None:
    if value is None:
        return None
    if Path(value).is_absolute() or value.startswith(("./", "../")) or "\\" in value:
        raise ValueError(f"{name} must be a public identifier, not a filesystem path")
    return value


def input_paths(chunks_dir: Path, codes: str) -> list[Path]:
    if codes == "all":
        paths = sorted(chunks_dir.glob("*.jsonl"))
    else:
        paths = [chunks_dir / f"{code.strip()}.jsonl" for code in codes.split(",") if code.strip()]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing chunk files: {missing}")
    if not paths:
        raise FileNotFoundError(f"No JSONL files found in {chunks_dir}")
    return paths


def count_rows(paths: list[Path], limit: int | None) -> tuple[dict[str, int], int]:
    counts: dict[str, int] = {}
    total = 0
    for path in paths:
        count = 0
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                if limit is not None and total >= limit:
                    break
                count += 1
                total += 1
        counts[path.name] = count
        if limit is not None and total >= limit:
            break
    return counts, total


def iter_rows(paths: list[Path], limit: int | None = None):
    emitted = 0
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                if limit is not None and emitted >= limit:
                    return
                yield json.loads(line)
                emitted += 1


def next_batch(iterator: Iterable[dict[str, Any]], batch_size: int) -> list[dict[str, Any]]:
    batch = []
    for _ in range(batch_size):
        try:
            batch.append(next(iterator))  # type: ignore[arg-type]
        except StopIteration:
            break
    return batch


def clean_metadata(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in payload.items()
        if key not in METADATA_EXCLUDE_KEYS and value is not None
    }


def document_from_row(row_index: int, row: dict[str, Any]) -> dict[str, Any]:
    metadata = dict(row.get("metadata") or {})
    text_original = row.get("text_original") or ""
    text_for_embedding = row.get("text_for_embedding") or ""
    chunk_id = row.get("id")
    if not chunk_id:
        raise ValueError(f"row={row_index}: missing id")
    return {
        "row": row_index,
        "chunk_id": str(chunk_id),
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


def vector_text(row: dict[str, Any], mode: str) -> str:
    if mode == "body":
        return row.get("text_original") or row.get("text_for_embedding") or ""
    return row.get("text_for_embedding") or row.get("text_original") or ""


def vector_metadata(row: dict[str, Any]) -> str:
    payload = dict(row.get("metadata") or {})
    payload["chunk_id"] = row.get("id")
    return compact_json(clean_metadata(payload))


def parquet_writer(path: Path, table: pa.Table, writer: pq.ParquetWriter | None) -> pq.ParquetWriter:
    if writer is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = pq.ParquetWriter(path, table.schema, compression="zstd")
    writer.write_table(table)
    return writer


def write_documents(
    paths: list[Path],
    output_path: Path,
    row_count: int,
    batch_size: int,
) -> dict[str, Any]:
    writer: pq.ParquetWriter | None = None
    records: list[dict[str, Any]] = []
    count = 0
    try:
        for row_index, row in enumerate(iter_rows(paths, limit=row_count)):
            records.append(document_from_row(row_index, row))
            count += 1
            if len(records) >= batch_size:
                table = pa.Table.from_pylist(records, schema=DOCUMENT_SCHEMA)
                writer = parquet_writer(output_path, table, writer)
                records.clear()
        if records:
            table = pa.Table.from_pylist(records, schema=DOCUMENT_SCHEMA)
            writer = parquet_writer(output_path, table, writer)
    finally:
        if writer is not None:
            writer.close()
    if count != row_count:
        raise ValueError(f"documents rows {count} != expected rows {row_count}")
    return {
        "path": output_path.name,
        "rows": count,
        "format": "parquet",
        "compression": "zstd",
    }


def make_model(
    base_model: str,
    model_revision: str,
    adapter_dir: Path | None,
    adapter_revision: str | None,
    device: str,
    max_sequence_length: int,
    trust_remote_code: bool,
) -> SentenceTransformer:
    model = SentenceTransformer(
        base_model,
        revision=model_revision,
        device=device,
        trust_remote_code=trust_remote_code,
    )
    if adapter_dir is not None:
        adapter_kwargs = {"revision": adapter_revision} if adapter_revision else {}
        model[0].auto_model = PeftModel.from_pretrained(
            model[0].auto_model,
            str(adapter_dir),
            **adapter_kwargs,
        )
    model.max_seq_length = max_sequence_length
    return model


def validate_vector(values: Any, chunk_id: str, expected_dimension: int) -> tuple[list[float], float]:
    vector = [float(value) for value in values]
    if len(vector) != expected_dimension:
        raise ValueError(f"{chunk_id}: dimension {len(vector)} != expected {expected_dimension}")
    if any(not math.isfinite(value) for value in vector):
        raise ValueError(f"{chunk_id}: vector contains NaN or Infinity")
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        raise ValueError(f"{chunk_id}: zero vector is invalid for cosine search")
    return vector, norm


def vector_table(records: list[dict[str, Any]], dimension: int) -> pa.Table:
    flat_values = [value for record in records for value in record["vector"]]
    values = pa.array(flat_values, type=pa.float32())
    vectors = pa.FixedSizeListArray.from_arrays(values, dimension)
    return pa.table(
        {
            "point_id": pa.array([record["point_id"] for record in records], type=pa.int64()),
            "chunk_id": pa.array([record["chunk_id"] for record in records], type=pa.string()),
            "vector": vectors,
            "metadata_json": pa.array([record["metadata_json"] for record in records], type=pa.string()),
        }
    )


def build_variant(
    *,
    variant: str,
    paths: list[Path],
    output_path: Path,
    row_count: int,
    base_model: str,
    model_revision: str,
    adapter_dir: Path | None,
    adapter_id: str | None,
    adapter_revision: str | None,
    device: str,
    max_sequence_length: int,
    trust_remote_code: bool,
    vector_text_mode: str,
    embed_batch_size: int,
    parquet_batch_size: int,
    expected_dimension: int,
    progress_every: int,
) -> dict[str, Any]:
    print(f"[{variant}] loading model={base_model} adapter={adapter_id}", flush=True)
    model = make_model(
        base_model,
        model_revision,
        adapter_dir,
        adapter_revision,
        device,
        max_sequence_length,
        trust_remote_code,
    )
    iterator = iter_rows(paths, limit=row_count)
    writer: pq.ParquetWriter | None = None
    records: list[dict[str, Any]] = []
    count = 0
    norm_min: float | None = None
    norm_max: float | None = None
    norm_sum = 0.0
    started = time.perf_counter()
    try:
        while True:
            rows = next_batch(iterator, embed_batch_size)
            if not rows:
                break
            vectors = model.encode(
                [vector_text(row, vector_text_mode) for row in rows],
                batch_size=embed_batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            for row, raw_vector in zip(rows, vectors):
                chunk_id = str(row.get("id") or "")
                if not chunk_id:
                    raise ValueError(f"row={count}: missing id")
                vector, norm = validate_vector(raw_vector, chunk_id, expected_dimension)
                norm_min = norm if norm_min is None else min(norm_min, norm)
                norm_max = norm if norm_max is None else max(norm_max, norm)
                norm_sum += norm
                records.append(
                    {
                        "point_id": count,
                        "chunk_id": chunk_id,
                        "vector": vector,
                        "metadata_json": vector_metadata(row),
                    }
                )
                count += 1
            if len(records) >= parquet_batch_size:
                table = vector_table(records, expected_dimension)
                writer = parquet_writer(output_path, table, writer)
                records.clear()
            if progress_every and (count == row_count or count % progress_every < embed_batch_size):
                elapsed = time.perf_counter() - started
                rate = count / elapsed if elapsed else 0.0
                print(f"[{variant}] embedded={count}/{row_count} rate={rate:.2f}/s", flush=True)
        if records:
            table = vector_table(records, expected_dimension)
            writer = parquet_writer(output_path, table, writer)
    finally:
        if writer is not None:
            writer.close()
        del model
        gc.collect()

    if count != row_count:
        raise ValueError(f"{variant} rows {count} != expected rows {row_count}")
    return {
        "variant": variant,
        "path": output_path.name,
        "rows": count,
        "vector_size": expected_dimension,
        "format": "parquet",
        "compression": "zstd",
        "adapter_id": adapter_id,
        "norm_stats": {
            "min": norm_min,
            "max": norm_max,
            "avg": norm_sum / count if count else None,
        },
    }


def ensure_output_dir(output_dir: Path, overwrite: bool) -> None:
    known_files = {
        "manifest.json",
        "documents.parquet",
        "base_vectors.parquet",
        "lora_vectors.parquet",
    }
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    if overwrite and output_dir.exists():
        unexpected = [child.name for child in output_dir.iterdir() if child.name not in known_files]
        if unexpected:
            raise ValueError(f"Refusing to overwrite unexpected entries: {sorted(unexpected)}")
        for child in output_dir.iterdir():
            if child.is_file():
                child.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks-dir", required=True)
    parser.add_argument("--codes", default="all")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--archive-name", required=True)
    parser.add_argument("--base-model", required=True, help="Hugging Face ID or runtime local path.")
    parser.add_argument("--base-model-id", default=None, help="Public model ID when --base-model is local.")
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--adapter-dir", default=None, help="Runtime adapter path; never recorded.")
    parser.add_argument("--adapter-id", default=None, help="Public adapter identifier recorded in the manifest.")
    parser.add_argument("--adapter-revision", default=None)
    parser.add_argument("--variant", choices=["base", "lora", "both"], default="both")
    parser.add_argument("--expected-dimension", type=int, required=True)
    parser.add_argument("--vector-text", choices=["title_body", "body"], default="title_body")
    parser.add_argument("--query-instruction", default=DEFAULT_QUERY_INSTRUCTION)
    parser.add_argument("--max-sequence-length", type=int, default=2048)
    parser.add_argument("--embed-batch-size", type=int, default=4)
    parser.add_argument("--parquet-batch-size", type=int, default=1000)
    parser.add_argument("--document-batch-size", type=int, default=1000)
    parser.add_argument("--limit", type=int, default=0, help="Use 0 for all rows.")
    parser.add_argument("--device", default="cpu", help="Runtime-only device; never recorded.")
    parser.add_argument("--progress-every", type=int, default=1000)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    if args.expected_dimension < 1:
        raise ValueError("--expected-dimension must be positive")
    if args.variant in {"lora", "both"}:
        if not args.adapter_dir:
            raise ValueError("--adapter-dir is required for LoRA generation")
        if not args.adapter_id:
            raise ValueError("--adapter-id is required for a reproducible public manifest")

    base_model_path = Path(args.base_model)
    if (base_model_path.is_absolute() or base_model_path.exists()) and not args.base_model_id:
        raise ValueError("--base-model-id is required when --base-model is a local path")
    base_model_id = require_public_identifier(
        "--base-model-id",
        args.base_model_id or public_artifact_id(args.base_model),
    )
    adapter_id = require_public_identifier("--adapter-id", args.adapter_id)

    chunks_dir = Path(args.chunks_dir)
    paths = input_paths(chunks_dir, args.codes)
    row_limit = args.limit or None
    per_file_counts, row_count = count_rows(paths, row_limit)
    if row_count == 0:
        raise ValueError("No rows selected")

    output_dir = Path(args.output_dir)
    ensure_output_dir(output_dir, args.overwrite)
    documents = write_documents(
        paths,
        output_dir / "documents.parquet",
        row_count,
        args.document_batch_size,
    )

    variants = ["base", "lora"] if args.variant == "both" else [args.variant]
    vector_results: dict[str, Any] = {}
    for variant in variants:
        vector_results[variant] = build_variant(
            variant=variant,
            paths=paths,
            output_path=output_dir / f"{variant}_vectors.parquet",
            row_count=row_count,
            base_model=args.base_model,
            model_revision=args.model_revision,
            adapter_dir=Path(args.adapter_dir) if variant == "lora" else None,
            adapter_id=adapter_id if variant == "lora" else None,
            adapter_revision=args.adapter_revision if variant == "lora" else None,
            device=args.device,
            max_sequence_length=args.max_sequence_length,
            trust_remote_code=args.trust_remote_code,
            vector_text_mode=args.vector_text,
            embed_batch_size=args.embed_batch_size,
            parquet_batch_size=args.parquet_batch_size,
            expected_dimension=args.expected_dimension,
            progress_every=args.progress_every,
        )

    manifest = {
        "archive_name": args.archive_name,
        "archive_format": ARCHIVE_FORMAT,
        "schema_version": SCHEMA_VERSION,
        "source": "local-sentence-transformers",
        "base_model": base_model_id,
        "model_revision": args.model_revision,
        "adapter_id": adapter_id if "lora" in variants else None,
        "adapter_revision": args.adapter_revision if "lora" in variants else None,
        "dimension": args.expected_dimension,
        "distance_metric": "cosine",
        "normalize_embeddings": True,
        "document_embedding_instruction": None,
        "query_instruction": args.query_instruction,
        "vector_text": args.vector_text,
        "max_sequence_length": args.max_sequence_length,
        "trust_remote_code": args.trust_remote_code,
        "limit": row_limit,
        "chunks_dir": chunks_dir.name,
        "input_files": [path.name for path in paths],
        "input_file_counts": per_file_counts,
        "chunk_count": row_count,
        "documents": documents,
        "vectors": vector_results,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
