"""Build reproducible Qdrant collections for Qwen3 base/LoRA comparison.

The Qdrant database is an intermediate artifact. Use
``export_qdrant_archive.py`` to create the database-neutral Parquet release.
Only logical artifact identifiers are written to the generated manifest;
host-specific paths are intentionally omitted.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

from peft import PeftModel
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer


DEFAULT_BASE_MODEL = "Qwen/Qwen3-Embedding-0.6B"
DEFAULT_QUERY_INSTRUCTION = (
    "Given a historical research query about the Annals of the Joseon Dynasty, "
    "retrieve relevant passages that answer the query"
)


def public_artifact_id(value: str | None) -> str | None:
    """Convert a local path or repository ID into a public-safe identifier."""
    if not value:
        return None
    path = Path(value)
    if path.is_absolute() or path.exists():
        return path.name
    return value.replace("\\", "/")


def load_rows(path: Path, limit: int | None = None) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def input_paths(chunks: str, chunks_dir: str | None, codes: str) -> list[Path]:
    if chunks_dir:
        root = Path(chunks_dir)
        if codes == "all":
            paths = sorted(root.glob("*.jsonl"))
        else:
            paths = [root / f"{code.strip()}.jsonl" for code in codes.split(",") if code.strip()]
    else:
        paths = [Path(chunks)]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing chunk files: {missing}")
    return paths


def input_counts(paths: list[Path], limit: int | None) -> tuple[dict[str, int], int]:
    counts = {}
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
    yielded = 0
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                if limit is not None and yielded >= limit:
                    return
                yield json.loads(line)
                yielded += 1


def iter_file_rows(path: Path, limit: int | None = None, skip: int = 0):
    seen = 0
    yielded = 0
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


def next_batch(iterator, batch_size: int) -> list[dict]:
    rows = []
    for _ in range(batch_size):
        try:
            rows.append(next(iterator))
        except StopIteration:
            break
    return rows


def make_model(
    base_model: str,
    adapter_dir: Path | None,
    device: str,
    max_seq_length: int,
    model_revision: str | None,
    adapter_revision: str | None,
    trust_remote_code: bool,
) -> SentenceTransformer:
    model_kwargs = {
        "device": device,
        "trust_remote_code": trust_remote_code,
    }
    if model_revision:
        model_kwargs["revision"] = model_revision
    model = SentenceTransformer(base_model, **model_kwargs)
    if adapter_dir is not None:
        adapter_kwargs = {"revision": adapter_revision} if adapter_revision else {}
        model[0].auto_model = PeftModel.from_pretrained(
            model[0].auto_model,
            str(adapter_dir),
            **adapter_kwargs,
        )
    model.max_seq_length = max_seq_length
    return model


def vector_text(row: dict, mode: str) -> str:
    if mode == "body":
        return row.get("text_original") or row.get("text_for_embedding") or ""
    return row.get("text_for_embedding") or row.get("text_original") or ""


def payload_from_row(row: dict, preview_chars: int) -> dict:
    payload = dict(row.get("metadata") or {})
    payload["chunk_id"] = row.get("id")
    payload["text_preview"] = (row.get("text_original") or "")[:preview_chars]
    payload["text_for_embedding_preview"] = (row.get("text_for_embedding") or "")[:preview_chars]
    return payload


def recreate_collection(client: QdrantClient, collection_name: str, vector_size: int) -> None:
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )


def collection_vector_size(info) -> int | None:
    vectors = info.config.params.vectors
    if hasattr(vectors, "size"):
        return int(vectors.size)
    if isinstance(vectors, dict) and vectors:
        first_vector = next(iter(vectors.values()))
        if hasattr(first_vector, "size"):
            return int(first_vector.size)
    return None


def upsert_batch(
    client: QdrantClient,
    collection_name: str,
    rows: list[dict],
    vectors,
    offset: int,
    preview_chars: int,
) -> None:
    points = []
    for idx, (row, vector) in enumerate(zip(rows, vectors), start=offset):
        points.append(
            PointStruct(
                id=idx,
                vector=vector.tolist(),
                payload=payload_from_row(row, preview_chars),
            )
        )
    client.upsert(collection_name=collection_name, points=points)


def encode_documents(model: SentenceTransformer, texts: list[str], batch_size: int):
    return model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )


def build_collection(
    client: QdrantClient,
    input_files: list[Path],
    input_file_counts: dict[str, int],
    row_count: int,
    args: argparse.Namespace,
    label: str,
    adapter_dir: Path | None,
    adapter_id: str | None,
) -> dict:
    collection_name = f"{args.collection_prefix}_{label}"
    existing_points = 0
    existing_vector_size = None
    collection_ready = False
    if args.resume and client.collection_exists(collection_name):
        collection_ready = True
        info = client.get_collection(collection_name)
        existing_points = int(info.points_count or 0)
        existing_vector_size = collection_vector_size(info)
        if existing_points > row_count:
            raise ValueError(
                f"[{label}] existing points ({existing_points}) exceed input rows ({row_count}). "
                "Check --chunks-dir/--codes/--limit before resuming."
            )
        print(
            f"[{label}] resume collection={collection_name} "
            f"existing_points={existing_points}/{row_count} vector_size={existing_vector_size}",
            flush=True,
        )
        if existing_points == row_count:
            return {
                "collection": collection_name,
                "label": label,
                "adapter_id": adapter_id,
                "vector_size": existing_vector_size,
                "points": existing_points,
                "elapsed_seconds": 0.0,
                "resumed_from_points": existing_points,
                "skipped": True,
            }

    print(f"[{label}] loading model={args.base_model} adapter={adapter_dir}", flush=True)
    model = make_model(
        args.base_model,
        adapter_dir,
        args.device,
        args.max_seq_length,
        args.model_revision,
        args.adapter_revision,
        args.trust_remote_code,
    )

    started = time.perf_counter()
    vector_size = existing_vector_size
    done = existing_points
    skip_remaining = existing_points

    for input_file in input_files:
        file_count = input_file_counts.get(input_file.name, 0)
        if file_count == 0:
            continue
        if skip_remaining >= file_count:
            skip_remaining -= file_count
            print(
                f"[{label}] file_skip={input_file.name} rows={file_count} "
                f"total={done}/{row_count}",
                flush=True,
            )
            continue

        file_started = time.perf_counter()
        skip_in_file = skip_remaining
        rows_to_write = file_count - skip_in_file
        skip_remaining = 0
        file_done = 0
        print(
            f"[{label}] file_start={input_file.name} rows={file_count} "
            f"skip={skip_in_file} write={rows_to_write}",
            flush=True,
        )
        iterator = iter_file_rows(input_file, limit=rows_to_write, skip=skip_in_file)

        while True:
            batch_rows = next_batch(iterator, args.embed_batch_size)
            if not batch_rows:
                break
            vectors = encode_documents(
                model,
                [vector_text(row, args.vector_text) for row in batch_rows],
                args.embed_batch_size,
            )
            if vector_size is None:
                vector_size = int(vectors.shape[1])
                recreate_collection(client, collection_name, vector_size)
                collection_ready = True
                print(f"[{label}] vector_size={vector_size}", flush=True)
            elif not collection_ready:
                client.create_collection(
                    collection_name=collection_name,
                    vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
                )
                collection_ready = True
            upsert_batch(client, collection_name, batch_rows, vectors, done, args.preview_chars)
            done += len(batch_rows)
            file_done += len(batch_rows)
            if done == row_count or done % args.progress_every < args.embed_batch_size:
                elapsed = time.perf_counter() - started
                rate = done / elapsed if elapsed else 0
                print(f"[{label}] upserted={done}/{row_count} elapsed={elapsed:.1f}s rate={rate:.2f}/s", flush=True)

        file_elapsed = time.perf_counter() - file_started
        file_rate = file_done / file_elapsed if file_elapsed else 0
        print(
            f"[{label}] file_done={input_file.name} rows={file_done} skipped={skip_in_file} "
            f"elapsed={file_elapsed:.1f}s rate={file_rate:.2f}/s total={done}/{row_count}",
            flush=True,
        )

    if vector_size is None:
        raise ValueError("No rows loaded from input files.")

    info = client.get_collection(collection_name)
    elapsed = time.perf_counter() - started
    del model
    gc.collect()
    return {
        "collection": collection_name,
        "label": label,
        "adapter_id": adapter_id,
        "vector_size": vector_size,
        "points": info.points_count,
        "elapsed_seconds": round(elapsed, 3),
        "resumed_from_points": existing_points,
        "skipped": False,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Build Qwen3 base/LoRA Qdrant collections.")
    parser.add_argument("--chunks", default="work/chunks.jsonl")
    parser.add_argument("--chunks-dir", default=None, help="Directory of JSONL chunk files. Overrides --chunks.")
    parser.add_argument("--codes", default="all", help="Comma-separated record codes when --chunks-dir is used.")
    parser.add_argument("--qdrant-path", default="work/qdrant")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--adapter-id", default=None, help="Public adapter identifier recorded in the manifest.")
    parser.add_argument("--adapter-revision", default=None)
    parser.add_argument("--collection-prefix", default="sillok_qwen3")
    parser.add_argument("--vector-text", choices=["title_body", "body"], default="title_body")
    parser.add_argument("--limit", type=int, default=0, help="Use 0 for all chunks.")
    parser.add_argument("--only", choices=["base", "lora", "both"], default="both")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--embed-batch-size", type=int, default=4)
    parser.add_argument("--preview-chars", type=int, default=800)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--query-instruction", default=DEFAULT_QUERY_INSTRUCTION)
    parser.add_argument("--resume", action="store_true", help="Continue from existing collection point counts.")
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow model repository code. Review the pinned model revision before enabling.",
    )
    args = parser.parse_args()

    if args.only in {"lora", "both"} and not args.adapter_dir:
        parser.error("--adapter-dir is required when --only is 'lora' or 'both'")
    adapter_id = args.adapter_id or (Path(args.adapter_dir).name if args.adapter_dir else None)
    adapter_id = public_artifact_id(adapter_id)
    base_model_id = public_artifact_id(args.base_model)

    files = input_paths(args.chunks, args.chunks_dir, args.codes)
    per_file_counts, row_count = input_counts(files, limit=args.limit or None)
    if row_count == 0:
        raise ValueError(f"No rows loaded from input files: {[str(path) for path in files]}")

    qdrant_path = Path(args.qdrant_path)
    qdrant_path.parent.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(qdrant_path))
    results = {}
    try:
        if args.only in {"base", "both"}:
            results["base"] = build_collection(
                client,
                files,
                per_file_counts,
                row_count,
                args,
                "base",
                adapter_dir=None,
                adapter_id=None,
            )
        if args.only in {"lora", "both"}:
            results["lora"] = build_collection(
                client,
                files,
                per_file_counts,
                row_count,
                args,
                "lora",
                adapter_dir=Path(args.adapter_dir),
                adapter_id=adapter_id,
            )

        manifest = {
            "chunks": None if args.chunks_dir else Path(args.chunks).name,
            "chunks_dir": Path(args.chunks_dir).name if args.chunks_dir else None,
            "codes": args.codes,
            "input_files": [path.name for path in files],
            "input_file_counts": per_file_counts,
            "chunk_count": row_count,
            "intermediate_backend": "qdrant-local",
            "base_model": base_model_id,
            "model_revision": args.model_revision,
            "adapter_id": adapter_id,
            "adapter_revision": args.adapter_revision,
            "collection_prefix": args.collection_prefix,
            "max_seq_length": args.max_seq_length,
            "vector_text": args.vector_text,
            "embed_batch_size": args.embed_batch_size,
            "query_instruction": args.query_instruction,
            "resume": args.resume,
            "collections": results,
        }
        manifest_path = qdrant_path / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
