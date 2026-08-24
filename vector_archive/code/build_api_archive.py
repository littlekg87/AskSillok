"""Build a portable Parquet archive through an embeddings HTTP API.

The API endpoint and authentication token are runtime inputs and are never
written to the manifest. The endpoint must implement ``POST /v1/embeddings``
with an OpenAI-compatible response body.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import pyarrow as pa
import pyarrow.parquet as pq
import requests


DEFAULT_CHUNKS_DIR = "work/chunks"
DEFAULT_OUTPUT_DIR = "work/api_archive"
TOKEN_ENV = "VECTOR_ARCHIVE_API_TOKEN"
DEFAULT_QUERY_INSTRUCTION = (
    "Given a historical research query about the Annals of the Joseon Dynasty, "
    "retrieve relevant passages that answer the query"
)

ARCHIVE_FORMAT = "portable-parquet-embedding-dataset"
BASE_MODEL_NAME = "Qwen/Qwen3-Embedding-8B"
VECTOR_SIZE = 4096
DOCUMENT_PREVIEW_CHARS = 800
S3_VECTOR_METADATA_EXCLUDE_KEYS = {"text_preview", "text_for_embedding_preview"}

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


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def require_public_identifier(name: str, value: str | None) -> str | None:
    if value is None:
        return None
    if Path(value).is_absolute():
        raise ValueError(f"{name} must be a public identifier, not an absolute path.")
    return value.replace("\\", "/")


def input_paths(chunks_dir: Path, codes: str) -> list[Path]:
    if codes == "all":
        paths = sorted(chunks_dir.glob("*.jsonl"))
    else:
        paths = [chunks_dir / f"{code.strip()}.jsonl" for code in codes.split(",") if code.strip()]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing chunk files: {missing}")
    if not paths:
        raise FileNotFoundError(f"No .jsonl chunk files found in {chunks_dir}")
    return paths


def count_rows(paths: list[Path], limit: int | None) -> tuple[dict[str, int], int]:
    per_file: dict[str, int] = {}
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
        per_file[path.name] = count
        if limit is not None and total >= limit:
            break
    return per_file, total


def iter_rows(paths: list[Path], limit: int | None = None, skip: int = 0):
    seen = 0
    yielded = 0
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                if seen < skip:
                    seen += 1
                    continue
                if limit is not None and yielded >= limit:
                    return
                yield json.loads(line)
                seen += 1
                yielded += 1


def clean_metadata(payload: dict[str, Any], exclude_keys: set[str] | None = None) -> dict[str, Any]:
    exclude_keys = exclude_keys or set()
    return {
        key: value
        for key, value in payload.items()
        if key not in exclude_keys and value is not None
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


def payload_from_row(row: dict[str, Any]) -> dict[str, Any]:
    payload = dict(row.get("metadata") or {})
    payload["chunk_id"] = row.get("id")
    payload["text_preview"] = (row.get("text_original") or "")[:DOCUMENT_PREVIEW_CHARS]
    payload["text_for_embedding_preview"] = (row.get("text_for_embedding") or "")[:DOCUMENT_PREVIEW_CHARS]
    return payload


def vector_text(row: dict[str, Any], mode: str) -> str:
    if mode == "body":
        return row.get("text_original") or row.get("text_for_embedding") or ""
    return row.get("text_for_embedding") or row.get("text_original") or ""


def next_batch(iterator: Iterable[dict[str, Any]], batch_size: int) -> list[dict[str, Any]]:
    batch = []
    for _ in range(batch_size):
        try:
            batch.append(next(iterator))  # type: ignore[arg-type]
        except StopIteration:
            break
    return batch


def parquet_writer(path: Path, table: pa.Table, writer: pq.ParquetWriter | None) -> pq.ParquetWriter:
    if writer is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = pq.ParquetWriter(path, table.schema, compression="zstd")
    writer.write_table(table)
    return writer


def write_documents_parquet(
    *,
    paths: list[Path],
    output_path: Path,
    row_count: int,
    batch_size: int,
) -> dict[str, Any]:
    writer: pq.ParquetWriter | None = None
    batch: list[dict[str, Any]] = []
    count = 0
    try:
        for row_index, row in enumerate(iter_rows(paths, limit=row_count)):
            batch.append(document_from_row(row_index, row))
            count += 1
            if len(batch) >= batch_size:
                table = pa.Table.from_pylist(batch, schema=DOCUMENT_SCHEMA)
                writer = parquet_writer(output_path, table, writer)
                batch.clear()
        if batch:
            table = pa.Table.from_pylist(batch, schema=DOCUMENT_SCHEMA)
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


def load_token() -> str:
    token = os.environ.get(TOKEN_ENV, "").strip()
    if not token:
        raise RuntimeError(f"Set {TOKEN_ENV} in the process environment before running this command.")
    return token


class EmbeddingApiClient:
    def __init__(
        self,
        *,
        endpoint: str,
        token: str,
        auth_scheme: str,
        timeout: int,
        retries: int,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout
        self.retries = retries
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"{auth_scheme} {token}",
        }

    def get_json(self, path: str, timeout: int = 30) -> Any:
        response = requests.get(
            f"{self.endpoint}{path}",
            headers={"Authorization": self.headers["Authorization"]},
            timeout=timeout,
        )
        response.raise_for_status()
        return response.json()

    def embed(
        self,
        *,
        model: str,
        device: int | None,
        texts: list[str],
        max_length: int,
        normalize: bool,
    ) -> list[list[float]]:
        payload: dict[str, Any] = {
            "model": model,
            "input": texts,
            "max_length": max_length,
            "normalize": normalize,
        }
        if device is not None:
            payload["device"] = device
        for attempt in range(self.retries):
            try:
                response = requests.post(
                    f"{self.endpoint}/v1/embeddings",
                    headers=self.headers,
                    json=payload,
                    timeout=self.timeout,
                )
                response.raise_for_status()
                data = sorted(response.json()["data"], key=lambda item: item["index"])
                if len(data) != len(texts):
                    raise ValueError(f"API returned {len(data)} vectors for {len(texts)} inputs")
                return [item["embedding"] for item in data]
            except Exception as exc:
                if attempt + 1 >= self.retries:
                    raise
                wait = min(30, 2**attempt)
                print(
                    f"[api] retry={attempt + 1}/{self.retries} "
                    f"error={type(exc).__name__} wait={wait}s",
                    flush=True,
                )
                time.sleep(wait)
        raise RuntimeError("unreachable")


def validate_vector(vector: Iterable[Any], *, chunk_id: str | None, vector_size: int) -> tuple[list[float], float]:
    values = [float(value) for value in vector]
    if len(values) != vector_size:
        raise ValueError(f"{chunk_id}: expected vector size {vector_size}, got {len(values)}")
    if not any(value != 0.0 for value in values):
        raise ValueError(f"{chunk_id}: zero vector is not valid for cosine search")
    for value in values:
        if not math.isfinite(value):
            raise ValueError(f"{chunk_id}: vector contains NaN or Infinity")
    norm = math.sqrt(sum(value * value for value in values))
    return values, norm


def vector_table(records: list[dict[str, Any]], vector_size: int) -> pa.Table:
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


def part_files(parts_dir: Path) -> list[Path]:
    return sorted(parts_dir.glob("part-*.parquet"))


def completed_part_rows(parts_dir: Path) -> int:
    total = 0
    for path in part_files(parts_dir):
        total += pq.ParquetFile(path).metadata.num_rows
    return total


def write_part(parts_dir: Path, part_index: int, records: list[dict[str, Any]], vector_size: int) -> Path:
    parts_dir.mkdir(parents=True, exist_ok=True)
    output_path = parts_dir / f"part-{part_index:06d}.parquet"
    if output_path.exists():
        raise FileExistsError(f"Part already exists: {output_path}")
    table = vector_table(records, vector_size)
    pq.write_table(table, output_path, compression="zstd")
    return output_path


def combine_parts(parts_dir: Path, output_path: Path) -> None:
    files = part_files(parts_dir)
    if not files:
        raise FileNotFoundError(f"No vector parts found in {parts_dir}")

    writer: pq.ParquetWriter | None = None
    try:
        for path in files:
            table = pq.read_table(path)
            writer = parquet_writer(output_path, table, writer)
    finally:
        if writer is not None:
            writer.close()


def build_vector_variant(
    *,
    client: EmbeddingApiClient,
    paths: list[Path],
    output_dir: Path,
    variant: str,
    api_model: str,
    device: int | None,
    row_count: int,
    api_batch_size: int,
    parquet_batch_size: int,
    max_length: int,
    normalize: bool,
    vector_text_mode: str,
    resume: bool,
    progress_every: int,
) -> dict[str, Any]:
    parts_dir = output_dir / "_work" / variant
    output_path = output_dir / f"{variant}_vectors.parquet"
    if output_path.exists() and not resume:
        raise FileExistsError(f"Output file exists: {output_path}. Use --overwrite or --resume.")

    completed = completed_part_rows(parts_dir) if resume else 0
    if completed > row_count:
        raise ValueError(f"[{variant}] completed part rows {completed} exceed target rows {row_count}")
    if completed and output_path.exists():
        print(f"[{variant}] final parquet exists; rebuilding from parts after resume completes", flush=True)

    records: list[dict[str, Any]] = []
    count = completed
    part_index = len(part_files(parts_dir))
    max_metadata_bytes = {"bytes": 0, "chunk_id": None}
    norm_min: float | None = None
    norm_max: float | None = None
    norm_sum = 0.0
    started = time.perf_counter()

    device_label = "cpu" if device is None else str(device)
    print(
        f"[{variant}] start model={api_model} device={device_label} "
        f"skip={completed} target={row_count}",
        flush=True,
    )
    iterator = iter_rows(paths, limit=row_count - completed, skip=completed)
    while True:
        batch_rows = next_batch(iterator, api_batch_size)
        if not batch_rows:
            break
        texts = [vector_text(row, vector_text_mode) for row in batch_rows]
        vectors = client.embed(
            model=api_model,
            device=device,
            texts=texts,
            max_length=max_length,
            normalize=normalize,
        )

        for row_offset, (row, vector) in enumerate(zip(batch_rows, vectors), start=count):
            chunk_id = row.get("id")
            values, norm = validate_vector(vector, chunk_id=chunk_id, vector_size=VECTOR_SIZE)
            norm_min = norm if norm_min is None else min(norm_min, norm)
            norm_max = norm if norm_max is None else max(norm_max, norm)
            norm_sum += norm

            metadata = clean_metadata(payload_from_row(row), exclude_keys=S3_VECTOR_METADATA_EXCLUDE_KEYS)
            metadata_json = compact_json(metadata)
            metadata_bytes = len(metadata_json.encode("utf-8"))
            if metadata_bytes > max_metadata_bytes["bytes"]:
                max_metadata_bytes = {"bytes": metadata_bytes, "chunk_id": chunk_id}

            records.append(
                {
                    "point_id": row_offset,
                    "chunk_id": str(chunk_id),
                    "vector": values,
                    "metadata_json": metadata_json,
                }
            )

        count += len(batch_rows)
        if len(records) >= parquet_batch_size:
            write_part(parts_dir, part_index, records, VECTOR_SIZE)
            part_index += 1
            records.clear()
        if count == row_count or (progress_every and count % progress_every < api_batch_size):
            elapsed = time.perf_counter() - started
            rate = (count - completed) / elapsed if elapsed else 0.0
            print(f"[{variant}] embedded={count}/{row_count} rate={rate:.2f}/s", flush=True)

    if records:
        write_part(parts_dir, part_index, records, VECTOR_SIZE)
        records.clear()

    if output_path.exists():
        output_path.unlink()
    combine_parts(parts_dir, output_path)
    rows = pq.ParquetFile(output_path).metadata.num_rows
    if rows != row_count:
        raise ValueError(f"[{variant}] expected {row_count} rows in final parquet, got {rows}")

    total_processed = count - completed
    norm_avg = (norm_sum / total_processed) if total_processed else None
    return {
        "variant": variant,
        "api_model": api_model,
        "path": output_path.name,
        "rows": rows,
        "vector_size": VECTOR_SIZE,
        "format": "parquet",
        "compression": "zstd",
        "metadata_excluded_keys": sorted(S3_VECTOR_METADATA_EXCLUDE_KEYS),
        "max_metadata_bytes": max_metadata_bytes,
        "norm_stats_for_current_run": {
            "min": norm_min,
            "max": norm_max,
            "avg": norm_avg,
        },
    }


def verify_archive(output_dir: Path, row_count: int, variants: list[str]) -> dict[str, Any]:
    documents_path = output_dir / "documents.parquet"
    documents = pq.ParquetFile(documents_path)
    if documents.metadata.num_rows != row_count:
        raise ValueError(f"documents rows mismatch: {documents.metadata.num_rows} != {row_count}")

    document_chunk_ids = pq.read_table(documents_path, columns=["chunk_id"]).to_pydict()["chunk_id"]
    result: dict[str, Any] = {
        "documents_rows": documents.metadata.num_rows,
        "vectors": {},
    }

    for variant in variants:
        vector_path = output_dir / f"{variant}_vectors.parquet"
        vectors = pq.ParquetFile(vector_path)
        if vectors.metadata.num_rows != row_count:
            raise ValueError(f"{variant} rows mismatch: {vectors.metadata.num_rows} != {row_count}")
        vector_field = vectors.schema_arrow.field("vector").type
        if not pa.types.is_fixed_size_list(vector_field) or vector_field.list_size != VECTOR_SIZE:
            raise ValueError(f"{variant} vector schema mismatch: {vector_field}")

        vector_chunk_ids = pq.read_table(vector_path, columns=["chunk_id"]).to_pydict()["chunk_id"]
        if document_chunk_ids != vector_chunk_ids:
            mismatch = next(
                (
                    i
                    for i, (left, right) in enumerate(zip(document_chunk_ids, vector_chunk_ids))
                    if left != right
                ),
                None,
            )
            raise ValueError(f"{variant} chunk_id order mismatch at row {mismatch}")

        sample_count = min(100, row_count)
        vector_table_sample = vectors.read_row_group(0, columns=["vector"]).slice(0, sample_count).to_pydict()
        norms = []
        for vector in vector_table_sample["vector"]:
            values = [float(value) for value in vector]
            if not any(value != 0.0 for value in values):
                raise ValueError(f"{variant}: zero vector found in sample")
            if any(not math.isfinite(value) for value in values):
                raise ValueError(f"{variant}: NaN/Inf found in sample")
            norms.append(math.sqrt(sum(value * value for value in values)))

        result["vectors"][variant] = {
            "rows": vectors.metadata.num_rows,
            "vector_size": VECTOR_SIZE,
            "sample_norm_min": min(norms) if norms else None,
            "sample_norm_max": max(norms) if norms else None,
        }
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a Qwen3 8B NPU portable Parquet embedding archive.")
    parser.add_argument("--chunks-dir", default=DEFAULT_CHUNKS_DIR)
    parser.add_argument("--codes", default="all")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--archive-name", default="sillok_qwen3_8b")
    parser.add_argument("--endpoint", required=True, help="Runtime-only API URL; never recorded in the manifest.")
    parser.add_argument("--auth-scheme", default="Bearer")
    parser.add_argument("--base-api-model", required=True)
    parser.add_argument("--lora-api-model", default=None)
    parser.add_argument("--base-model-id", default=BASE_MODEL_NAME)
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--adapter-id", default=None)
    parser.add_argument("--adapter-revision", default=None)
    parser.add_argument("--variant", choices=["base", "lora", "both"], default="both")
    parser.add_argument("--device", type=int, default=None, help="Optional provider-specific routing hint; not recorded.")
    parser.add_argument("--limit", type=int, default=0, help="Use 0 for all rows.")
    parser.add_argument("--api-batch-size", type=int, default=8)
    parser.add_argument("--parquet-batch-size", type=int, default=128)
    parser.add_argument("--document-batch-size", type=int, default=1000)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--timeout", type=int, default=330)
    parser.add_argument("--retries", type=int, default=6)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--vector-text", choices=["title_body", "body"], default="title_body")
    parser.add_argument("--skip-documents", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--keep-work", action="store_true", help="Keep intermediate _work parquet parts.")
    return parser.parse_args()


def ensure_output_dir(output_dir: Path, overwrite: bool, resume: bool) -> None:
    if output_dir.exists() and any(output_dir.iterdir()) and not (overwrite or resume):
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. Use --overwrite or --resume."
        )
    if overwrite and output_dir.exists():
        known_names = {
            "manifest.json",
            "documents.parquet",
            "base_vectors.parquet",
            "lora_vectors.parquet",
            "_work",
        }
        unexpected = [child.name for child in output_dir.iterdir() if child.name not in known_names]
        if unexpected:
            raise ValueError(
                f"Refusing to overwrite a directory with unexpected entries: {sorted(unexpected)}"
            )
        for child in output_dir.iterdir():
            if child.name == "_work" and child.is_dir():
                shutil.rmtree(child)
            elif child.is_file():
                child.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)


def merge_manifest_for_write(manifest_path: Path, archive: dict[str, Any]) -> dict[str, Any]:
    if not manifest_path.exists():
        return archive
    existing = load_json(manifest_path)
    merged = dict(existing)
    for key, value in archive.items():
        if key in {"vectors", "verification"}:
            continue
        merged[key] = value
    merged["documents"] = archive.get("documents") or existing.get("documents")
    merged_vectors = dict(existing.get("vectors") or {})
    merged_vectors.update(archive.get("vectors") or {})
    merged["vectors"] = merged_vectors
    merged_verification = dict(existing.get("verification") or {})
    merged_verification.update(archive.get("verification") or {})
    if "vectors" in existing.get("verification", {}) or "vectors" in archive.get("verification", {}):
        merged_verification["vectors"] = {
            **(existing.get("verification", {}).get("vectors") or {}),
            **(archive.get("verification", {}).get("vectors") or {}),
        }
    merged["verification"] = merged_verification
    return merged


def sanitize_manifest_for_public(archive: dict[str, Any]) -> dict[str, Any]:
    """Remove host and provider details, including values from resumed manifests."""
    cleaned = dict(archive)
    cleaned.pop("qdrant_path", None)
    cleaned["chunks_dir"] = Path(str(cleaned.get("chunks_dir") or "chunks")).name
    cleaned["input_files"] = [Path(str(value)).name for value in cleaned.get("input_files") or []]
    cleaned["input_file_counts"] = {
        Path(str(key)).name: value
        for key, value in (cleaned.get("input_file_counts") or {}).items()
    }

    api = dict(cleaned.get("api") or {})
    for key in (
        "endpoint",
        "auth_scheme",
        "token_source",
        "health",
        "models_snapshot",
        "npu_stat_before",
        "npu_stat_after",
        "device",
    ):
        api.pop(key, None)
    cleaned["api"] = api

    documents = dict(cleaned.get("documents") or {})
    if documents.get("path"):
        documents["path"] = Path(str(documents["path"])).name
    cleaned["documents"] = documents or None

    vectors = {}
    for variant, details in (cleaned.get("vectors") or {}).items():
        entry = dict(details or {})
        if entry.get("path"):
            entry["path"] = Path(str(entry["path"])).name
        entry.pop("device", None)
        vectors[variant] = entry
    cleaned["vectors"] = vectors
    return cleaned


def cleanup_variant_work_dirs(output_dir: Path, variants: list[str]) -> None:
    work_dir = output_dir / "_work"
    for variant in variants:
        variant_work_dir = work_dir / variant
        if variant_work_dir.exists():
            shutil.rmtree(variant_work_dir)
    if work_dir.exists() and not any(work_dir.iterdir()):
        work_dir.rmdir()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()
    if args.variant in {"lora", "both"} and not args.lora_api_model:
        raise ValueError("--lora-api-model is required when --variant is 'lora' or 'both'.")
    base_model_id = require_public_identifier("--base-model-id", args.base_model_id)
    adapter_id = require_public_identifier("--adapter-id", args.adapter_id)
    paths = input_paths(Path(args.chunks_dir), args.codes)
    row_limit = args.limit or None
    per_file_counts, row_count = count_rows(paths, row_limit)
    if row_count == 0:
        raise ValueError("No rows selected.")

    output_dir = Path(args.output_dir)
    ensure_output_dir(output_dir, args.overwrite, args.resume)
    manifest_path = output_dir / "manifest.json"
    existing_archive = load_json(manifest_path) if args.resume and manifest_path.exists() else None

    client = EmbeddingApiClient(
        endpoint=args.endpoint,
        token=load_token(),
        auth_scheme=args.auth_scheme,
        timeout=args.timeout,
        retries=args.retries,
    )
    api_models = {"base": args.base_api_model, "lora": args.lora_api_model}

    archive: dict[str, Any] = {
        "archive_name": args.archive_name,
        "archive_format": ARCHIVE_FORMAT,
        "schema_version": "1.0.0",
        "source": "openai-compatible-embedding-api",
        "base_model": base_model_id,
        "model_revision": args.model_revision,
        "adapter_id": adapter_id,
        "adapter_revision": args.adapter_revision,
        "dimension": VECTOR_SIZE,
        "distance_metric": "cosine",
        "normalize_embeddings": True,
        "document_embedding_instruction": None,
        "query_instruction": DEFAULT_QUERY_INSTRUCTION,
        "vector_text": args.vector_text,
        "limit": row_limit,
        "chunks_dir": Path(args.chunks_dir).name,
        "input_files": [path.name for path in paths],
        "input_file_counts": per_file_counts,
        "chunk_count": row_count,
        "api": {
            "protocol": "openai-compatible-v1-embeddings",
            "models": api_models,
            "max_length": args.max_length,
            "api_batch_size": args.api_batch_size,
            "parquet_batch_size": args.parquet_batch_size,
            "normalize": True,
            "endpoint_recorded": False,
            "authentication_recorded": False,
        },
        "documents": None,
        "vectors": {},
    }
    if existing_archive:
        archive["documents"] = existing_archive.get("documents")
        archive["vectors"] = dict(existing_archive.get("vectors") or {})
        archive["previous_manifest_archive_name"] = existing_archive.get("archive_name")

    if not args.skip_documents:
        print(f"[documents] writing rows={row_count}", flush=True)
        archive["documents"] = write_documents_parquet(
            paths=paths,
            output_path=output_dir / "documents.parquet",
            row_count=row_count,
            batch_size=args.document_batch_size,
        )
    elif archive["documents"] is None and (output_dir / "documents.parquet").exists():
        archive["documents"] = {
            "path": "documents.parquet",
            "rows": pq.ParquetFile(output_dir / "documents.parquet").metadata.num_rows,
            "format": "parquet",
            "compression": "zstd",
        }

    variants = ["base", "lora"] if args.variant == "both" else [args.variant]
    for variant in variants:
        archive["vectors"][variant] = build_vector_variant(
            client=client,
            paths=paths,
            output_dir=output_dir,
            variant=variant,
            api_model=api_models[variant],
            device=args.device,
            row_count=row_count,
            api_batch_size=args.api_batch_size,
            parquet_batch_size=args.parquet_batch_size,
            max_length=args.max_length,
            normalize=True,
            vector_text_mode=args.vector_text,
            resume=args.resume,
            progress_every=args.progress_every,
        )

    variants_to_verify = [
        variant
        for variant in ["base", "lora"]
        if (output_dir / f"{variant}_vectors.parquet").exists()
    ]
    archive["verification"] = verify_archive(output_dir, row_count, variants_to_verify)
    if not args.keep_work:
        cleanup_variant_work_dirs(output_dir, variants)

    archive = merge_manifest_for_write(manifest_path, archive)
    archive = sanitize_manifest_for_public(archive)
    manifest_path.write_text(json.dumps(archive, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(archive, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
