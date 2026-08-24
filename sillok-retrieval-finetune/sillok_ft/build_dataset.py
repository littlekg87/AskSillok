"""Build the training dataset from the published source XML.

Three deterministic stages take the source XML of the *Veritable Records of the
Chosŏn Dynasty* (the Sillok) to the exact train/dev/test files used in the paper:

    extract   parse the XML into title-body pairs        -> 381,701 rows
    filter    drop short rows (title >= 2, body >= 10)   -> 345,691 rows
    split     dedup, shuffle with seed 20260526, 8:1:1   -> 266,462 / 33,308 / 33,307

Run the whole chain:

    python -m sillok_ft.build_dataset all --xml-dir <unpacked XML> --out-dir data/built

or one stage at a time (`extract`, `filter`, `split`; see `--help` on each).

A fourth, optional stage turns a split file into an evaluation pool:

    pool      {id,title,body} rows -> corpus.jsonl + queries.jsonl

`pool --src test.jsonl` builds the pool behind the paper's test-set scores:
every title in the test split is a query, and the corpus holds all 33,307 test
bodies. Score it with `python -m sillok_ft.evaluation --eval-dir <pool dir>`.
The source XML is published by the National Institute of Korean History and
distributed through the Korea public data portal (data.go.kr, dataset 15053647).
The archive this pipeline was verified against is the 2022-11-03 release:
673 XML files plus a DTD, archive MD5 `9eedddb5f2a850fbaf00802af6024188`.

Every stage is deterministic, so a rebuild from the same archive reproduces the
released dataset row for row. Three properties carry that determinism:

* XML files are read in sorted filename order, and rows are emitted in document
  order within each file. Later deduplication keeps the first copy of a body,
  so the traversal order decides which copy survives; sorting pins that choice
  to the filenames rather than to the filesystem.
* "Characters" are Unicode code points counted after whitespace normalization:
  every run of whitespace, including the ideographic space (U+3000) and the
  non-breaking space, collapses to one space, and the string is stripped. The
  XML is pretty-printed, so skipping the normalization misclassifies rows.
* The shuffle is a Mersenne Twister seeded with 20260526, and the split sizes
  are `int(round(n * ratio))` for train and dev with the remainder to test.
  Changing any of that (a different RNG, floor instead of round) yields a
  different split from the same rows.

The filter and split outputs carry `{"id", "date", "title", "body"}`, where
`date` is empty on every row — an artifact of the original build, kept so that
a rebuild reproduces the released files byte for byte. Nothing downstream
reads it; pass `--no-date` to `filter` (or `all`) to omit it and get the
minimal `{"id", "title", "body"}` schema instead.

When an input matches the canonical row counts, the tool also checks the
result against the canonical counts and id-order signatures below and reports
the comparison; `--strict` turns a mismatch into a hard failure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

SEED = 20260526
RATIO = (0.8, 0.1, 0.1)
TITLE_MIN_CHARS = 2
BODY_MIN_CHARS = 10

# Row counts of the released dataset at each stage, and the SHA-256 (first 16
# hex digits) of each split's newline-joined id sequence. A rebuild from the
# 2022-11-03 archive must reproduce all of these exactly.
CANONICAL_COUNTS = {
    "extracted": 381_701,
    "after_length_filter": 345_691,
    "after_dedup": 333_077,
    "train": 266_462,
    "dev": 33_308,
    "test": 33_307,
}
CANONICAL_ID_SIGNATURES = {
    "train": "e9f6400ee13b7935",
    "dev": "6436e6f4f18c4b40",
    "test": "4f06f53e4d4ee117",
}

# The trainer's own evaluation pool (`eval_dir` in the shipped configs): the
# first 20,000 rows of the released test split as documents and the first
# 3,000 as queries.
TRAINER_POOL_CORPUS_N = 20_000
TRAINER_POOL_QUERY_N = 3_000

_WHITESPACE = re.compile(r"[　\xa0\s]+")


def clean(text: str | None) -> str:
    """Collapse every whitespace run to one space and strip the ends."""
    return _WHITESPACE.sub(" ", text).strip() if text else ""


def _element_text(element) -> str:
    """All character data under an element, in document order, cleaned.

    `itertext()` descends into child elements, so text inside inline markup,
    including annotation elements, is kept; only the tags themselves vanish.
    """
    if element is None:
        return ""
    return clean("".join(element.itertext()))


def iter_articles(root):
    """Yield (id, title, body) for every article in one parsed XML file.

    An article is identified structurally: the grandparent of each
    `biblioData` element whose `type` attribute is "T". Its id is the
    article element's `id` attribute, its title the text of
    `front/biblioData/title/mainTitle`, and its body every piece of character
    data under `text/content`.
    """
    parent = {child: p for p in root.iter() for child in p}
    for biblio in root.iter("biblioData"):
        if biblio.get("type") != "T":
            continue
        front = parent.get(biblio)
        article = parent.get(front) if front is not None else None
        if article is None:
            continue
        article_id = article.get("id") or ""
        title = clean(article.findtext("front/biblioData/title/mainTitle"))
        body = _element_text(article.find("text/content"))
        yield article_id, title, body


def _expect(name: str, got: int | str, want: int | str, strict: bool) -> bool:
    """Compare a result against its canonical value; warn or fail on mismatch."""
    if got == want:
        print(f"[build_dataset] ok    {name}: {got} matches the canonical value")
        return True
    message = f"{name}: got {got}, canonical is {want}"
    if strict:
        raise SystemExit(f"[build_dataset] FAIL  {message}")
    print(f"[build_dataset] WARN  {message}")
    return False


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"[build_dataset] input not found: {path}")
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def id_signature(rows: list[dict]) -> str:
    """First 16 hex digits of the SHA-256 of the newline-joined id sequence."""
    joined = "\n".join(row.get("id", "") for row in rows)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Stage 1: extract
# ---------------------------------------------------------------------------
def extract(xml_dir: Path, out_path: Path, strict: bool = False) -> dict:
    """Parse every XML file under `xml_dir` into one JSONL of title-body pairs."""
    files = sorted(xml_dir.rglob("*.xml"))
    if not files:
        raise SystemExit(f"[build_dataset] no *.xml under {xml_dir}")
    print(f"[build_dataset] extract: {len(files)} XML files -> {out_path}")
    started = time.time()

    total = failures = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for index, xml_path in enumerate(files, start=1):
            try:
                root = ET.parse(xml_path).getroot()
            except ET.ParseError as error:
                print(f"[build_dataset] parse failure, file skipped: "
                      f"{xml_path.name}: {error}")
                failures += 1
                continue
            for article_id, title, body in iter_articles(root):
                total += 1
                handle.write(json.dumps(
                    {"id": article_id, "title": title, "body": body},
                    ensure_ascii=False) + "\n")
            if index % 100 == 0:
                print(f"[build_dataset]   {index}/{len(files)} files, "
                      f"{total:,} rows, {time.time() - started:.0f}s")

    print(f"[build_dataset] extracted {total:,} rows "
          f"({failures} parse failures) in {time.time() - started:.1f}s")
    _expect("extracted rows", total, CANONICAL_COUNTS["extracted"], strict)
    if failures:
        _expect("parse failures", failures, 0, strict)
    return {"files": len(files), "rows": total, "parse_failures": failures}


# ---------------------------------------------------------------------------
# Stage 2: filter
# ---------------------------------------------------------------------------
def filter_pairs(src: Path, out_path: Path,
                 title_min: int = TITLE_MIN_CHARS,
                 body_min: int = BODY_MIN_CHARS,
                 emit_date: bool = True,
                 strict: bool = False) -> dict:
    """Keep rows whose title and body meet the minimum lengths.

    By default the always-empty `date` field is written, in the released
    files' key order, so that the rebuilt files match the released dataset
    byte for byte. `emit_date=False` omits it; it carries no information
    either way.
    """
    print(f"[build_dataset] filter: title >= {title_min} chars "
          f"and body >= {body_min} chars")
    read = kept = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with src.open("r", encoding="utf-8") as source, \
            out_path.open("w", encoding="utf-8") as handle:
        for line in source:
            line = line.strip()
            if not line:
                continue
            read += 1
            row = json.loads(line)
            title = row.get("title") or ""
            body = row.get("body") or ""
            if len(title) >= title_min and len(body) >= body_min:
                kept += 1
                out = {"id": row.get("id") or ""}
                if emit_date:
                    out["date"] = row.get("date") or ""
                out.update(title=title, body=body)
                handle.write(json.dumps(out, ensure_ascii=False) + "\n")

    print(f"[build_dataset] kept {kept:,} of {read:,} rows "
          f"(dropped {read - kept:,}) -> {out_path}")
    if (read == CANONICAL_COUNTS["extracted"]
            and (title_min, body_min) == (TITLE_MIN_CHARS, BODY_MIN_CHARS)):
        _expect("rows after length filter", kept,
                CANONICAL_COUNTS["after_length_filter"], strict)
    return {"rows_read": read, "rows_kept": kept, "rows_dropped": read - kept}


# ---------------------------------------------------------------------------
# Stage 3: split
# ---------------------------------------------------------------------------
def split(src: Path, out_dir: Path, seed: int = SEED,
          ratio: tuple = RATIO, strict: bool = False) -> dict:
    """Dedup on the body, shuffle with the seed, and cut 8:1:1."""
    if len(ratio) != 3 or abs(sum(ratio) - 1.0) > 1e-6:
        raise SystemExit(f"[build_dataset] ratio must be three floats "
                         f"summing to 1.0, got {ratio}")
    rows = _read_jsonl(src)
    print(f"[build_dataset] split: {len(rows):,} rows from {src}")

    # Exact deduplication on the SHA-256 of the body, keeping the first copy.
    seen: set = set()
    deduped: list[dict] = []
    for row in rows:
        digest = hashlib.sha256((row.get("body") or "").encode("utf-8")).digest()
        if digest in seen:
            continue
        seen.add(digest)
        deduped.append(row)
    dropped = len(rows) - len(deduped)
    print(f"[build_dataset] after dedup: {len(deduped):,} "
          f"(dropped {dropped:,} duplicate bodies)")

    # Seeded Mersenne Twister shuffle. random.Random(seed).shuffle() walks the
    # same sequence as seeding the module-level RNG, so either spelling
    # reproduces the canonical order.
    random.Random(seed).shuffle(deduped)

    # Train and dev sizes round to the nearest integer; the remainder absorbs
    # the rounding error into test. Flooring instead would shift two rows into
    # test at the canonical size and produce a different held-out population.
    count = len(deduped)
    n_train = int(round(count * ratio[0]))
    n_dev = int(round(count * ratio[1]))
    splits = {
        "train": deduped[:n_train],
        "dev": deduped[n_train:n_train + n_dev],
        "test": deduped[n_train + n_dev:],
    }

    canonical_input = (len(rows) == CANONICAL_COUNTS["after_length_filter"]
                       and seed == SEED and tuple(ratio) == RATIO)
    if canonical_input:
        _expect("rows after dedup", len(deduped),
                CANONICAL_COUNTS["after_dedup"], strict)

    signatures = {}
    for name, subset in splits.items():
        _write_jsonl(out_dir / f"{name}.jsonl", subset)
        signatures[name] = id_signature(subset)
        print(f"[build_dataset] wrote {out_dir / (name + '.jsonl')} "
              f"({len(subset):,} rows, id signature {signatures[name]})")
        if canonical_input:
            _expect(f"{name} rows", len(subset), CANONICAL_COUNTS[name], strict)
            _expect(f"{name} id signature", signatures[name],
                    CANONICAL_ID_SIGNATURES[name], strict)

    meta = {
        "source": str(src),
        "seed": seed,
        "ratio": list(ratio),
        "dedup": "SHA-256 of the body, exact match, first copy kept",
        "split": "seeded shuffle, then int(round(n*ratio)) for train and dev, "
                 "remainder to test",
        "rows_in": len(rows),
        "rows_after_dedup": len(deduped),
        "duplicate_bodies_dropped": dropped,
        "splits": {name: len(subset) for name, subset in splits.items()},
        "id_signatures": signatures,
        "canonical_counts": CANONICAL_COUNTS,
        "canonical_id_signatures": CANONICAL_ID_SIGNATURES,
        "matches_canonical": canonical_input and all(
            len(splits[name]) == CANONICAL_COUNTS[name]
            and signatures[name] == CANONICAL_ID_SIGNATURES[name]
            for name in splits),
    }
    meta_path = out_dir / "build_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    print(f"[build_dataset] wrote {meta_path}")
    return meta


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Optional stage: a split file as an evaluation pool
def pool(src: Path, out_dir: Path, strict: bool = False,
         corpus_n: int | None = None, query_n: int | None = None) -> dict:
    """Write a split file as `corpus.jsonl` + `queries.jsonl` for the evaluation CLI.

    Every row becomes one corpus document `{"id", "body"}` and one query
    `{"qid", "query", "gold_id"}` whose target is the row's own body, in file
    order. Applied to the released `test.jsonl`, the result is the 33,307-query,
    33,307-document pool that the paper's test-set table reports on.

    With `corpus_n` and `query_n`, the first `corpus_n` rows become the
    documents and the first `query_n` rows the queries, so every query's
    target is in the corpus. The trainer's own pool is the released test
    split cut this way at 20,000 documents and 3,000 queries.
    """
    rows = _read_jsonl(src)
    missing = [i for i, row in enumerate(rows)
               if not row.get("id") or row.get("title") is None or row.get("body") is None]
    if missing:
        raise SystemExit(f"[build_dataset] pool: {len(missing)} rows in {src} lack "
                         f"id, title, or body (first at line {missing[0] + 1})")
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"[build_dataset] pool: duplicate ids in {src}")
    corpus_rows = rows if corpus_n is None else rows[:corpus_n]
    query_rows = corpus_rows if query_n is None else rows[:query_n]
    if corpus_n is not None and corpus_n > len(rows):
        raise SystemExit(f"[build_dataset] pool: --corpus-n {corpus_n} exceeds "
                         f"the {len(rows)} rows in {src}")
    if len(query_rows) > len(corpus_rows):
        raise SystemExit(f"[build_dataset] pool: --query-n {len(query_rows)} exceeds "
                         f"the corpus of {len(corpus_rows)} documents; every "
                         f"query's target must be in the corpus")
    print(f"[build_dataset] pool: {len(rows):,} rows from {src}; "
          f"{len(corpus_rows):,} documents, {len(query_rows):,} queries")

    corpus_path = out_dir / "corpus.jsonl"
    queries_path = out_dir / "queries.jsonl"
    _write_jsonl(corpus_path, ({"id": row["id"], "body": row["body"]} for row in corpus_rows))
    _write_jsonl(queries_path, ({"qid": row["id"], "query": row["title"],
                                 "gold_id": row["id"]} for row in query_rows))
    print(f"[build_dataset] wrote {corpus_path} and {queries_path}")

    signature = id_signature(rows)
    is_test = (len(rows) == CANONICAL_COUNTS["test"]
               and signature == CANONICAL_ID_SIGNATURES["test"])
    if len(rows) == CANONICAL_COUNTS["test"]:
        _expect("test id signature", signature, CANONICAL_ID_SIGNATURES["test"], strict)
    meta = {
        "source": str(src),
        "rows": len(rows),
        "id_signature": signature,
        "is_released_test_split": is_test,
        "corpus_n": len(corpus_rows),
        "query_n": len(query_rows),
        "is_trainer_pool": (is_test and len(corpus_rows) == TRAINER_POOL_CORPUS_N
                            and len(query_rows) == TRAINER_POOL_QUERY_N),
        "queries": "one per row, in file order; the query is the title, "
                   "the target is the row's own body",
    }
    meta_path = out_dir / "pool_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    print(f"[build_dataset] wrote {meta_path}")
    return meta


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m sillok_ft.build_dataset",
        description="Rebuild the training dataset from the source XML.")
    commands = parser.add_subparsers(dest="command", required=True)

    cmd = commands.add_parser("extract", help="source XML to title-body pairs")
    cmd.add_argument("--xml-dir", type=Path, required=True,
                     help="directory holding the unpacked source XML")
    cmd.add_argument("--out", type=Path, default=Path("pairs_raw.jsonl"))
    cmd.add_argument("--strict", action="store_true",
                     help="fail instead of warning when a canonical check misses")

    cmd = commands.add_parser("filter", help="drop rows below the length minimums")
    cmd.add_argument("--src", type=Path, required=True)
    cmd.add_argument("--out", type=Path, default=Path("pairs_filtered.jsonl"))
    cmd.add_argument("--title-min", type=int, default=TITLE_MIN_CHARS)
    cmd.add_argument("--body-min", type=int, default=BODY_MIN_CHARS)
    cmd.add_argument("--no-date", dest="emit_date", action="store_false",
                     help="omit the always-empty date field (the default "
                          "keeps it, matching the released files byte for byte)")
    cmd.add_argument("--strict", action="store_true")

    cmd = commands.add_parser("split", help="dedup, shuffle, and cut train/dev/test")
    cmd.add_argument("--src", type=Path, required=True)
    cmd.add_argument("--out-dir", type=Path, required=True)
    cmd.add_argument("--seed", type=int, default=SEED)
    cmd.add_argument("--ratio", default="0.8,0.1,0.1",
                     help="train,dev,test fractions summing to 1.0")
    cmd.add_argument("--strict", action="store_true")

    cmd = commands.add_parser("pool", help="a split file as an evaluation pool "
                                            "(corpus.jsonl + queries.jsonl)")
    cmd.add_argument("--src", type=Path, required=True,
                     help="a split file such as test.jsonl")
    cmd.add_argument("--out-dir", type=Path, required=True)
    cmd.add_argument("--corpus-n", type=int, default=None,
                     help="use only the first N rows as documents (default: all)")
    cmd.add_argument("--query-n", type=int, default=None,
                     help="use only the first N rows as queries (default: every "
                          "document); the trainer's pool is --corpus-n 20000 "
                          "--query-n 3000 on test.jsonl")
    cmd.add_argument("--strict", action="store_true",
                     help="with 33,307 rows, fail unless the ids are the released test split")

    cmd = commands.add_parser("all", help="run extract, filter, and split in order")
    cmd.add_argument("--xml-dir", type=Path, required=True)
    cmd.add_argument("--out-dir", type=Path, required=True)
    cmd.add_argument("--title-min", type=int, default=TITLE_MIN_CHARS)
    cmd.add_argument("--body-min", type=int, default=BODY_MIN_CHARS)
    cmd.add_argument("--no-date", dest="emit_date", action="store_false",
                     help="omit the always-empty date field (the default "
                          "keeps it, matching the released files byte for byte)")
    cmd.add_argument("--seed", type=int, default=SEED)
    cmd.add_argument("--ratio", default="0.8,0.1,0.1")
    cmd.add_argument("--strict", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "extract":
        extract(args.xml_dir, args.out, strict=args.strict)
    elif args.command == "filter":
        filter_pairs(args.src, args.out, args.title_min, args.body_min,
                     emit_date=args.emit_date, strict=args.strict)
    elif args.command == "split":
        ratio = tuple(float(part) for part in args.ratio.split(","))
        split(args.src, args.out_dir, seed=args.seed, ratio=ratio,
              strict=args.strict)
    elif args.command == "pool":
        pool(args.src, args.out_dir, strict=args.strict,
             corpus_n=args.corpus_n, query_n=args.query_n)
    elif args.command == "all":
        out_dir = args.out_dir
        raw = out_dir / "pairs_raw.jsonl"
        filtered = out_dir / "pairs_filtered.jsonl"
        ratio = tuple(float(part) for part in args.ratio.split(","))
        extract(args.xml_dir, raw, strict=args.strict)
        filter_pairs(raw, filtered, args.title_min, args.body_min,
                     emit_date=args.emit_date, strict=args.strict)
        split(filtered, out_dir, seed=args.seed, ratio=ratio,
              strict=args.strict)
    return 0


if __name__ == "__main__":
    sys.exit(main())
