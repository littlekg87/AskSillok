"""Prepare Sillok JSONL chunks for reproducible embedding generation.

This keeps the original extraction output intact and writes a normalized copy:
- fills missing record_title values for records whose XML front matter lacks one
- splits unusually long article-level rows into smaller retrievable chunks
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


DEFAULT_RECORD_TITLES = {
    "woa": "광해군일기[중초본]",
    "wob": "광해군일기[정초본]",
    "wrb": "현종개수실록",
    "wsa": "숙종실록",
    "wsb": "숙종보궐정오실록",
    "wta": "경종실록",
    "wtb": "경종수정실록",
}

SENTENCE_BOUNDARY = re.compile(r"(?<=[。.!?！？])\s+")


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            yield line_no, json.loads(line)


def clean_text(text: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def split_long_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    text = clean_text(text)
    if len(text) <= max_chars:
        return [text]

    parts: list[str] = []
    current = ""
    for paragraph in text.split("\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        candidates = [paragraph]
        if len(paragraph) > max_chars:
            candidates = [piece for piece in SENTENCE_BOUNDARY.split(paragraph) if piece]
        for candidate in candidates:
            if len(candidate) > max_chars:
                if current:
                    parts.append(current.strip())
                    current = ""
                parts.extend(hard_split(candidate, max_chars, overlap_chars))
                continue
            if current and len(current) + 1 + len(candidate) > max_chars:
                parts.append(current.strip())
                max_tail = max_chars - len(candidate) - 1
                current = overlap_tail(current, min(overlap_chars, max_tail))
            current = f"{current}\n{candidate}".strip() if current else candidate
    if current:
        parts.append(current.strip())
    return parts


def hard_split(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(end - overlap_chars, start + 1)
    return [chunk for chunk in chunks if chunk]


def overlap_tail(text: str, overlap_chars: int) -> str:
    if overlap_chars <= 0 or len(text) <= overlap_chars:
        return ""
    return text[-overlap_chars:].lstrip()


def embedding_text(title: str | None, body: str) -> str:
    return f"{title or ''}\n\n{body}".strip()


def normalize_row(row: dict, max_chars: int, overlap_chars: int) -> list[dict]:
    metadata = dict(row.get("metadata") or {})
    record_code = metadata.get("record_code")
    if not metadata.get("record_title") and record_code in DEFAULT_RECORD_TITLES:
        metadata["record_title"] = DEFAULT_RECORD_TITLES[record_code]
        metadata["record_title_source"] = "code_map"
    else:
        metadata.setdefault("record_title_source", "source")

    original_id = row.get("id") or metadata.get("article_id")
    title = metadata.get("article_title")
    body = row.get("text_original") or row.get("text_for_embedding") or ""
    chunks = split_long_text(body, max_chars=max_chars, overlap_chars=overlap_chars)

    if len(chunks) == 1:
        metadata = dict(metadata)
        metadata["original_article_id"] = original_id
        metadata["chunk_index"] = 1
        metadata["chunk_total"] = 1
        metadata["chunking"] = "article"
        metadata["article_id"] = original_id
        return [
            {
                "id": original_id,
                "text_for_embedding": embedding_text(title, chunks[0]),
                "text_original": chunks[0],
                "metadata": metadata,
            }
        ]

    rows = []
    for index, chunk in enumerate(chunks, 1):
        chunk_id = f"{original_id}_part{index:03d}"
        chunk_metadata = dict(metadata)
        chunk_metadata["article_id"] = chunk_id
        chunk_metadata["original_article_id"] = original_id
        chunk_metadata["chunk_index"] = index
        chunk_metadata["chunk_total"] = len(chunks)
        chunk_metadata["chunking"] = "split_by_char"
        rows.append(
            {
                "id": chunk_id,
                "text_for_embedding": embedding_text(title, chunk),
                "text_original": chunk,
                "metadata": chunk_metadata,
            }
        )
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_file(input_path: Path, output_path: Path, max_chars: int, overlap_chars: int) -> dict:
    output_rows = []
    input_rows = 0
    split_articles = 0
    filled_record_titles = 0
    for _, row in iter_jsonl(input_path):
        input_rows += 1
        before_title = (row.get("metadata") or {}).get("record_title")
        normalized = normalize_row(row, max_chars=max_chars, overlap_chars=overlap_chars)
        if not before_title and normalized[0]["metadata"].get("record_title"):
            filled_record_titles += 1
        if len(normalized) > 1:
            split_articles += 1
        output_rows.extend(normalized)

    write_jsonl(output_path, output_rows)
    return {
        # Store logical file names, never host-specific absolute paths.
        "input": input_path.name,
        "output": output_path.name,
        "input_rows": input_rows,
        "output_rows": len(output_rows),
        "split_articles": split_articles,
        "filled_record_titles": filled_record_titles,
        "bytes": output_path.stat().st_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize and split Sillok JSONL chunks for vector DB indexing.")
    parser.add_argument("--input-dir", default="data/chunks_by_record")
    parser.add_argument("--output-dir", default="data/chunks_for_vectordb")
    parser.add_argument("--max-chars", type=int, default=2000)
    parser.add_argument("--overlap-chars", type=int, default=200)
    parser.add_argument("--codes", default="all", help="Comma-separated record codes or 'all'.")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    if args.codes == "all":
        input_paths = sorted(input_dir.glob("*.jsonl"))
    else:
        input_paths = [input_dir / f"{code.strip()}.jsonl" for code in args.codes.split(",") if code.strip()]

    records = {}
    totals = {
        "input_rows": 0,
        "output_rows": 0,
        "split_articles": 0,
        "filled_record_titles": 0,
        "bytes": 0,
    }
    for input_path in input_paths:
        if not input_path.exists():
            raise FileNotFoundError(input_path)
        output_path = output_dir / input_path.name
        result = prepare_file(input_path, output_path, args.max_chars, args.overlap_chars)
        code = input_path.stem
        records[code] = result
        for key in totals:
            totals[key] += result[key]
        print(json.dumps({"code": code, **result}, ensure_ascii=False), flush=True)

    manifest = {
        "source_dir": input_dir.name,
        "output_dir": output_dir.name,
        "max_chars": args.max_chars,
        "overlap_chars": args.overlap_chars,
        "record_title_fallbacks": DEFAULT_RECORD_TITLES,
        "totals": totals,
        "records": records,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(output_dir / "manifest.json"), "totals": totals}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
