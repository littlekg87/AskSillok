#!/usr/bin/env python3
"""Regression tests for the dataset build pipeline. No GPU, no dataset.

    python -m tests.test_build_dataset      (from the repository root)

These pin the properties that make the rebuild deterministic: whitespace
normalization, structural XML extraction in sorted file order, the length
filter's boundaries, keep-first deduplication, round-not-floor split sizing,
and the stability of the seeded shuffle itself. If a Python release ever
changes `random.shuffle`, the pinned signatures here fail before a full
rebuild silently produces a different dataset.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from sillok_ft import build_dataset  # noqa: E402

PASSED = 0


def check(condition, message):
    global PASSED
    if not condition:
        raise AssertionError(message)
    PASSED += 1


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def write_jsonl(path: Path, rows) -> Path:
    return write(path, "".join(json.dumps(r, ensure_ascii=False) + "\n"
                               for r in rows))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines() if line]


def article(article_id: str, title: str, body: str) -> str:
    return (f'<level3 id="{article_id}">'
            f'<front><biblioData type="T"><title><mainTitle>{title}'
            f'</mainTitle></title></biblioData></front>'
            f'<text><content>{body}</content></text></level3>')


# --------------------------------------------------------------------------
def test_clean_normalizes_whitespace():
    check(build_dataset.clean("  a\n　b\xa0 c  ") == "a b c",
          "runs of mixed whitespace collapse to single spaces")
    check(build_dataset.clean(None) == "" and build_dataset.clean("") == "",
          "missing text cleans to the empty string")
    check(build_dataset.clean("\n 　 ") == "",
          "pure whitespace cleans to the empty string")


def test_extract_structure_and_sorted_order(tmp: Path):
    # The second file sorts first; extraction order must follow the sort, not
    # the write order. The annotation's text must survive; only tags vanish.
    write(tmp / "xml" / "b_002.xml",
          "<record-set>"
          + article("id_b1", "title b one", "body of b one 　 padded")
          + article("id_b2", " spaced\n title ",
                    "start <annotation>note text</annotation> end padded")
          + "</record-set>")
    write(tmp / "xml" / "a_001.xml",
          "<record-set>"
          + article("id_a1", "title a one", "body of a one padded")
          + '<level3 id="id_skip"><front><biblioData type="X"><title>'
            "<mainTitle>not an article</mainTitle></title></biblioData>"
            "</front><text><content>ignored body here</content></text></level3>"
          + "</record-set>")

    out = tmp / "pairs.jsonl"
    stats = build_dataset.extract(tmp / "xml", out)
    rows = read_jsonl(out)
    check([r["id"] for r in rows] == ["id_a1", "id_b1", "id_b2"],
          "rows follow sorted filename order, then document order")
    check(stats["rows"] == 3 and stats["parse_failures"] == 0,
          "only type-T biblioData yields a row")
    check(rows[2]["title"] == "spaced title",
          "titles are whitespace-normalized")
    check(rows[2]["body"] == "start note text end padded",
          "annotation text is kept, annotation tags are not")
    check(set(rows[0]) == {"id", "title", "body"},
          "extract emits exactly id, title, body")


def test_filter_boundaries(tmp: Path):
    src = write_jsonl(tmp / "raw.jsonl", [
        {"id": "short_title", "title": "a", "body": "0123456789"},
        {"id": "short_body", "title": "ab", "body": "012345678"},
        {"id": "at_minimum", "title": "ab", "body": "0123456789"},
        {"id": "comfortable", "title": "a longer title", "body": "0123456789ab"},
    ])
    out = tmp / "filtered.jsonl"
    stats = build_dataset.filter_pairs(src, out)
    rows = read_jsonl(out)
    check([r["id"] for r in rows] == ["at_minimum", "comfortable"],
          "both minimums are inclusive; anything shorter drops")
    check(stats == {"rows_read": 4, "rows_kept": 2, "rows_dropped": 2},
          "filter stats count reads, keeps, and drops")
    check(all(list(r.keys()) == ["id", "date", "title", "body"] and r["date"] == ""
              for r in rows),
          "the default output carries the released files' empty date field, "
          "in the released key order")

    out_min = tmp / "filtered_nodate.jsonl"
    build_dataset.filter_pairs(src, out_min, emit_date=False)
    rows_min = read_jsonl(out_min)
    check(all("date" not in r for r in rows_min)
          and [r["id"] for r in rows_min] == [r["id"] for r in rows],
          "emit_date=False omits the field without changing the rows")


def test_split_dedup_and_rounding(tmp: Path):
    # Fifteen rows, two of them duplicate an earlier body; 13 survive.
    # At 13 rows and 8:1:1 the sizes must be round(10.4)=10 / round(1.3)=1 / 2.
    rows = [{"id": f"id_{i:02d}", "title": f"title {i:02d}",
             "body": f"unique body {i:02d}"} for i in range(13)]
    rows.insert(5, {"id": "dup_of_00", "title": "another title",
                    "body": "unique body 00"})
    rows.append({"id": "dup_of_07", "title": "yet another",
                 "body": "unique body 07"})
    src = write_jsonl(tmp / "pairs.jsonl", rows)

    meta = build_dataset.split(src, tmp / "out")
    check(meta["rows_after_dedup"] == 13 and
          meta["duplicate_bodies_dropped"] == 2,
          "duplicate bodies drop, first copy kept")
    survivors = {r["id"] for name in ("train", "dev", "test")
                 for r in read_jsonl(tmp / "out" / f"{name}.jsonl")}
    check("dup_of_00" not in survivors and "id_00" in survivors,
          "keep-first: the earlier copy survives, the later one drops")
    check(meta["splits"] == {"train": 10, "dev": 1, "test": 2},
          "split sizes round to nearest, remainder goes to test")
    check(json.loads((tmp / "out" / "build_meta.json").read_text())
          ["id_signatures"] == meta["id_signatures"],
          "build_meta.json records the id signatures")


def test_seeded_shuffle_is_stable(tmp: Path):
    # Pinned output of the canonical seed on a fixed synthetic input. If this
    # fails on a new Python version, random.shuffle changed and a rebuild
    # would no longer reproduce the released dataset.
    rows = [{"id": f"id_{i:03d}", "title": f"title {i:03d}",
             "body": f"synthetic body {i:03d}"} for i in range(20)]
    src = write_jsonl(tmp / "pairs.jsonl", rows)
    meta = build_dataset.split(src, tmp / "out")
    check(meta["splits"] == {"train": 16, "dev": 2, "test": 2},
          "16/2/2 at twenty rows")
    check(meta["id_signatures"] == {"train": "e1031cd1b1a14d66",
                                    "dev": "0088ab631200a4f2",
                                    "test": "3de81f26e23760a0"},
          "the seeded shuffle order is unchanged")
    check([r["id"] for r in read_jsonl(tmp / "out" / "train.jsonl")][:3]
          == ["id_001", "id_007", "id_017"],
          "the first shuffled rows are the expected ones")


def test_pool_from_split(tmp: Path):
    # A split file becomes an evaluation pool: one corpus document and one
    # query per row, in file order, the query's target being its own body.
    rows = [{"id": f"id_{i:03d}", "date": "", "title": f"title {i:03d}",
             "body": f"synthetic body {i:03d}"} for i in range(5)]
    src = write_jsonl(tmp / "test.jsonl", rows)
    meta = build_dataset.pool(src, tmp / "pool")
    corpus = read_jsonl(tmp / "pool" / "corpus.jsonl")
    queries = read_jsonl(tmp / "pool" / "queries.jsonl")
    check(len(corpus) == 5 and len(queries) == 5, "one document and one query per row")
    check(all(set(r) == {"id", "body"} for r in corpus), "corpus rows are {id, body}")
    check(all(set(r) == {"qid", "query", "gold_id"} for r in queries),
          "query rows are {qid, query, gold_id}")
    check([r["id"] for r in corpus] == [r["id"] for r in rows], "file order is kept")
    check(all(q["gold_id"] == q["qid"] and q["query"] == r["title"]
              for q, r in zip(queries, rows)),
          "each query is the row's title and targets the row's own body")
    check(meta["rows"] == 5 and meta["is_released_test_split"] is False,
          "five synthetic rows do not claim to be the released test split")
    try:
        build_dataset.pool(write_jsonl(tmp / "dup.jsonl", rows + rows[:1]), tmp / "dup")
    except SystemExit:
        pass
    else:
        raise AssertionError("duplicate ids must raise SystemExit")

    # A prefix pool, the shape of the trainer's own 20,000 / 3,000 pool: the
    # first corpus_n rows are the documents, the first query_n the queries.
    meta = build_dataset.pool(src, tmp / "prefix", corpus_n=3, query_n=2)
    corpus = read_jsonl(tmp / "prefix" / "corpus.jsonl")
    queries = read_jsonl(tmp / "prefix" / "queries.jsonl")
    check([r["id"] for r in corpus] == ["id_000", "id_001", "id_002"]
          and [q["qid"] for q in queries] == ["id_000", "id_001"],
          "a prefix pool keeps the first rows, in order")
    check(meta["corpus_n"] == 3 and meta["query_n"] == 2
          and meta["is_trainer_pool"] is False,
          "the prefix pool records its sizes without claiming to be the trainer's pool")
    try:
        build_dataset.pool(src, tmp / "bad", corpus_n=2, query_n=3)
    except SystemExit:
        check(True, "more queries than documents is refused")
    else:
        raise AssertionError("query_n > corpus_n must raise SystemExit")


def test_canonical_expectation_modes():
    check(build_dataset._expect("demo", 1, 1, strict=True),
          "a match passes in strict mode")
    check(build_dataset._expect("demo", 1, 2, strict=False) is False,
          "a mismatch only warns when not strict")
    try:
        build_dataset._expect("demo", 1, 2, strict=True)
    except SystemExit:
        check(True, "a mismatch fails hard in strict mode")
    else:
        raise AssertionError("strict mismatch must raise SystemExit")


def test_end_to_end_on_synthetic_corpus(tmp: Path):
    bodies = [f"synthetic body number {i:03d}" for i in range(8)]
    bodies += [bodies[0], bodies[3]]          # two duplicates
    bodies += ["tiny", "also tiny"]           # two below the body minimum
    articles = "".join(article(f"id_{i:03d}", f"title {i:03d}", body)
                       for i, body in enumerate(bodies))
    write(tmp / "xml" / "only.xml", f"<record-set>{articles}</record-set>")

    raw = tmp / "raw.jsonl"
    filtered = tmp / "filtered.jsonl"
    build_dataset.extract(tmp / "xml", raw)
    stats = build_dataset.filter_pairs(raw, filtered)
    check(stats == {"rows_read": 12, "rows_kept": 10, "rows_dropped": 2},
          "the two tiny bodies drop at the filter")
    meta = build_dataset.split(filtered, tmp / "out")
    check(meta["rows_after_dedup"] == 8 and
          sum(meta["splits"].values()) == 8,
          "the two duplicate bodies drop at the split, nothing is lost after")
    check(meta["matches_canonical"] is False,
          "a synthetic corpus does not claim to be the canonical dataset")


# --------------------------------------------------------------------------
def main() -> int:
    tests = [fn for name, fn in sorted(globals().items()) if name.startswith("test_")]
    with tempfile.TemporaryDirectory() as tmpdir:
        for fn in tests:
            root = Path(tmpdir) / fn.__name__
            root.mkdir(parents=True, exist_ok=True)
            args = (root,) if fn.__code__.co_argcount else ()
            fn(*args)
            print(f"  ok  {fn.__name__}")
    print(f"\n{len(tests)} tests, {PASSED} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
