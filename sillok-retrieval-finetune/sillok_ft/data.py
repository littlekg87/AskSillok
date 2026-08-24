"""JSONL loading for training pairs and evaluation sets.

Training pairs (`train.jsonl`, `dev.jsonl`)
    {"id": "...", "title": "...", "body": "..."}
    The Korean title is the query; the Classical Chinese body is the document.

Evaluation corpus (`corpus.jsonl`)
    {"id": "...", "body": "..."}

Evaluation queries (`queries.jsonl`)
    {"qid": "...", "query": "...", "gold_id": "<id present in the corpus>"}
"""
from __future__ import annotations

import json
import random
from pathlib import Path

PAIR_FIELDS = ("title", "body")
CORPUS_FIELDS = ("id", "body")
QUERY_FIELDS = ("query", "gold_id")


def load_jsonl(path: Path | str) -> list[dict]:
    """Read a JSONL file into a list of dicts, skipping blank lines."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"data file not found: {path}")
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno} is not valid JSON: {exc}") from exc
    return rows


def check_fields(rows: list[dict], fields: tuple[str, ...], source: str) -> None:
    """Verify the first row carries the fields the trainer will read."""
    if not rows:
        raise ValueError(f"{source} is empty")
    missing = [f for f in fields if f not in rows[0]]
    if missing:
        raise ValueError(
            f"{source} rows are missing required field(s) {missing}; "
            f"found {sorted(rows[0])}")


def load_pairs(path: Path | str) -> list[dict]:
    rows = load_jsonl(path)
    check_fields(rows, PAIR_FIELDS, str(path))
    return rows


def load_corpus(path: Path | str) -> list[dict]:
    rows = load_jsonl(path)
    check_fields(rows, CORPUS_FIELDS, str(path))
    return rows


def load_queries(path: Path | str) -> list[dict]:
    rows = load_jsonl(path)
    check_fields(rows, QUERY_FIELDS, str(path))
    return rows


class PairDataset:
    """Shuffled iterator over training pairs, reshuffled at each epoch boundary.

    The shuffle order is driven by a dedicated `random.Random(seed)` so that it
    can be saved and restored with the rest of the training state on resume.
    """

    def __init__(self, rows: list[dict], seed: int):
        self.rows = rows
        self.rng = random.Random(seed)
        self.idx = list(range(len(rows)))

    def __len__(self) -> int:
        return len(self.rows)

    def epoch_iter(self):
        self.rng.shuffle(self.idx)
        for i in self.idx:
            yield self.rows[i]
