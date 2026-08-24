#!/usr/bin/env python3
"""Regression tests for the parts of the pipeline that do not need a GPU.

    python -m tests.test_pipeline          (from the repository root)

These cover the contracts that are easy to break silently and expensive to
discover on a rented GPU: config resolution, run identity, dataset validation,
the adapter manifest, and adapter selection for merging.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from sillok_ft import checkpointing, config, data, evaluation, merge  # noqa: E402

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


# --------------------------------------------------------------------------
def test_config_overlay_and_override(tmp: Path):
    write(tmp / "base.yaml", "lr: 6.0e-5\nmicro_batch: 16\nuse_rslora: true\ntag: base\n")
    write(tmp / "variant.yaml", "_base: base.yaml\ntag: variant\nmicro_batch: 8\n")

    cfg = config.load_config(tmp / "variant.yaml")
    check(cfg["tag"] == "variant", "overlay must win over base")
    check(cfg["micro_batch"] == 8, "overlay must override scalar keys")
    check(cfg["lr"] == 6.0e-5, "keys absent from the overlay come from base")
    check(cfg["use_rslora"] is True, "booleans survive the merge")

    cfg = config.load_config(tmp / "variant.yaml", override="micro_batch=32,lr=1e-4")
    check(cfg["micro_batch"] == 32 and isinstance(cfg["micro_batch"], int),
          "--override keeps the original type")
    check(cfg["lr"] == 1e-4, "--override applies after the overlay merge")


def test_yaml_exponent_is_float(tmp: Path):
    # YAML 1.1 reads `6e-5` (no decimal point) as a string; feeding that to the
    # optimizer would fail or silently misbehave.
    write(tmp / "sci.yaml", "lr: 6e-5\ntau: 2e-2\ngrad_clip: 1\n")
    cfg = config.load_config(tmp / "sci.yaml")
    check(isinstance(cfg["lr"], float) and cfg["lr"] == 6e-5, "lr must be a float")
    check(isinstance(cfg["tau"], float), "tau must be a float")


def test_run_id_is_a_hyperparameter_fingerprint(tmp: Path):
    base = {"model_name": "m", "lr": 6e-5, "seed": 1, "tag": "a", "experiment": "e"}
    same_but_labelled = dict(base, tag="b", out_dir="somewhere", save_every=100)
    different_seed = dict(base, seed=2)

    check(config.cfg_hash(base) == config.cfg_hash(same_but_labelled),
          "labels and operational keys must not change the hash")
    check(config.cfg_hash(base) != config.cfg_hash(different_seed),
          "the seed must change the hash")

    meta = config.run_meta(base, "configs/x.yaml", tmp)
    check(meta["run_id"] == f"e-a-{meta['cfg_sha8']}", "run_id shape")
    check(meta["out_dir"] == tmp / "runs" / "e" / meta["run_id"], "default out_dir")

    explicit = config.run_meta(dict(base, out_dir="custom/place"), "configs/x.yaml", tmp)
    check(explicit["out_dir"] == tmp / "custom" / "place", "explicit out_dir wins")


def test_config_validation_rejects_bad_configs():
    good = {k: 1 for k in config.REQUIRED_KEYS}
    good.update({"lora_target": ["q_proj"], "tau": 0.02, "warmup_ratio": 0.05,
                 "epochs": 1.0, "train_steps": 0, "micro_batch": 4, "grad_accum": 4})
    config.validate(good)                       # must not raise

    for broken, why in (
            ({**good, "tau": 0.0}, "tau must be positive"),
            ({**good, "micro_batch": 0}, "micro_batch must be >= 1"),
            ({**good, "warmup_ratio": 1.5}, "warmup_ratio must be < 1"),
            ({**good, "epochs": 0, "train_steps": 0}, "needs epochs or train_steps"),
            ({**good, "lora_target": []}, "lora_target must be non-empty")):
        try:
            config.validate(broken)
        except (ValueError, KeyError):
            pass
        else:
            raise AssertionError(f"validate() accepted a bad config: {why}")
    global PASSED
    PASSED += 5

    missing = {k: v for k, v in good.items() if k != "lr"}
    try:
        config.validate(missing)
    except KeyError as exc:
        check("lr" in str(exc), "the error must name the missing key")
    else:
        raise AssertionError("validate() accepted a config with no lr")


def test_data_loading_reports_bad_rows(tmp: Path):
    write(tmp / "pairs.jsonl",
          '{"id": "a", "title": "t", "body": "b"}\n\n{"id": "c", "title": "u", "body": "d"}\n')
    rows = data.load_pairs(tmp / "pairs.jsonl")
    check(len(rows) == 2, "blank lines are skipped")

    write(tmp / "wrong.jsonl", '{"id": "a", "text": "t"}\n')
    try:
        data.load_pairs(tmp / "wrong.jsonl")
    except ValueError as exc:
        check("title" in str(exc), "the error must name the missing field")
    else:
        raise AssertionError("load_pairs accepted rows without a title")

    write(tmp / "broken.jsonl", '{"id": "a"\n')
    try:
        data.load_jsonl(tmp / "broken.jsonl")
    except ValueError as exc:
        check("broken.jsonl:1" in str(exc), "the error must name file and line")
    else:
        raise AssertionError("load_jsonl accepted malformed JSON")


def test_pair_dataset_is_seed_reproducible():
    rows = [{"title": str(i), "body": str(i)} for i in range(50)]
    first = [r["title"] for r in data.PairDataset(rows, seed=7).epoch_iter()]
    second = [r["title"] for r in data.PairDataset(rows, seed=7).epoch_iter()]
    other = [r["title"] for r in data.PairDataset(rows, seed=8).epoch_iter()]
    check(first == second, "the same seed must give the same order")
    check(first != other, "a different seed must give a different order")
    check(sorted(first) == sorted(r["title"] for r in rows), "every row appears once")


def test_manifest_indexes_snapshots(tmp: Path):
    run = tmp / "run"
    (run / "adapters" / "step_000200").mkdir(parents=True)
    (run / "adapters" / "step_000400").mkdir(parents=True)
    (run / "adapter").mkdir(parents=True)
    for name in ("adapters/step_000200", "adapters/step_000400", "adapter"):
        (run / name / checkpointing.ADAPTER_FILE).write_bytes(b"weights")

    write(run / "train_log.jsonl", "\n".join(json.dumps(r) for r in [
        {"step": 200, "lr": 5e-5, "loss": 2.0, "grad_norm": 1.0},
        {"step": 400, "lr": 3e-5, "loss": 1.0, "grad_norm": 0.5},
    ]))
    write(run / "metrics.json", json.dumps({
        "run_id": "e-t-abcd1234",
        "quality": {"dev_trajectory": [{"step": 200, "R@1": 0.5},
                                       {"step": 400, "R@1": 0.8}]}}))

    manifest = checkpointing.build_manifest(run)
    check(manifest["n"] == 3, "two snapshots plus the final adapter")
    by_name = {a["name"]: a for a in manifest["adapters"]}
    check(by_name["step_000400"]["loss"] == 1.0, "loss comes from the step record")
    check(by_name["step_000400"]["dev_R@1"] == 0.8, "dev score is joined by step")
    check(by_name["step_000200"]["sha256"] is not None, "weights are hashed")
    check(all(a["present"] for a in manifest["adapters"]), "presence is recorded")

    best = checkpointing.best_adapter(manifest)
    check(best["name"] == "step_000400", "best adapter is chosen by dev score")
    check(checkpointing.load_manifest(run)["n"] == 3, "manifest round-trips to disk")


def test_merge_selects_the_right_adapter(tmp: Path):
    run = tmp / "run"
    manifest = {"adapters": [
        {"name": "step_000200", "step": 200, "dev_R@1": 0.5, "path": "adapters/step_000200"},
        {"name": "step_000600", "step": 600, "dev_R@1": 0.9, "path": "adapters/step_000600"},
    ]}
    check(merge.adapter_dir_for(run, "final") == run / "adapter", "final")
    check(merge.adapter_dir_for(run, "step:600") == run / "adapters" / "step_000600", "step:N")
    check(merge.adapter_dir_for(run, "best:dev_R@1", manifest)
          == run / "adapters" / "step_000600", "best:metric")

    check(merge.which_slug("final") == "final", "slug: final")
    check(merge.which_slug("step:600") == "step600", "slug: step")
    check(merge.which_slug("best:dev_R@1") == "best", "slug: best")

    try:
        merge.adapter_dir_for(run, "best:dev_R@1", None)
    except ValueError:
        global PASSED
        PASSED += 1
    else:
        raise AssertionError("best: without a manifest must raise")

    adapter = tmp / "adapter"
    write(adapter / "adapter_config.json",
          json.dumps({"base_model_name_or_path": "Qwen/Qwen3-Embedding-4B", "r": 32}))
    check(merge.read_base_id(adapter) == "Qwen/Qwen3-Embedding-4B", "base id from adapter")
    check(merge.read_base_id(adapter, "other/model") == "other/model", "--base wins")

    out = merge.default_out_dir(Path("/repo"), "Qwen/Qwen3-Embedding-4B", "run-1", "final")
    check(out == Path("/repo/merged/Qwen3-Embedding-4B__run-1__final"), "default out dir")


def test_metrics_recomputed_from_ranks():
    ranks = [1, 1, 3, 7, 40]
    check(evaluation.recall_at_k(ranks, 1) == 0.4, "R@1")
    check(evaluation.recall_at_k(ranks, 5) == 0.6, "R@5")
    check(evaluation.recall_at_k(ranks, 10) == 0.8, "R@10")
    check(abs(evaluation.mrr_at_k(ranks, 10) - (1 + 1 + 1/3 + 1/7) / 5) < 1e-12, "MRR@10")
    check(evaluation.recall_at_k([], 5) == 0.0, "empty rank vector is safe")


def test_evaluation_output_path_follows_what_was_scored(tmp: Path):
    model_dir = tmp / "merged"
    model_dir.mkdir()
    P = evaluation.default_out_path
    check(P("x/out.json", "run", None, None) == Path("x/out.json"), "--out wins")
    check(P(None, "runs/a/b", None, None) == Path("runs/a/b/eval_pool.json"), "--run: in the run")
    check(P(None, None, "ad/apter", None) == Path("ad/apter/eval_pool.json"), "--adapter: in the adapter")
    check(P(None, None, None, str(model_dir)) == model_dir / "eval_pool.json", "--model dir: in the model")
    check(P(None, None, None, "Qwen/Qwen3-Embedding-0.6B") == Path("eval_pool.json"),
          "--model hub id: working directory")


def test_shipped_configs_are_valid():
    for path in sorted((REPO_ROOT / "configs").glob("*.yaml")):
        cfg = config.load_config(path)
        config.validate(cfg)
        check(cfg["micro_batch"] * cfg["grad_accum"] > 0, f"{path.name}: batch")
        meta = config.run_meta(cfg, path, REPO_ROOT)
        check(meta["run_id"].startswith(cfg["experiment"]), f"{path.name}: run_id")


def test_bundled_sample_data_is_loadable():
    sample = REPO_ROOT / "data" / "sample"
    if not sample.exists():
        return
    train = data.load_pairs(sample / "train.jsonl")
    corpus = data.load_corpus(sample / "eval" / "corpus.jsonl")
    queries = data.load_queries(sample / "eval" / "queries.jsonl")
    check(len(train) > 0 and len(corpus) > 0 and len(queries) > 0, "sample is non-empty")
    corpus_ids = {r["id"] for r in corpus}
    check(all(q["gold_id"] in corpus_ids for q in queries),
          "every sample query's gold document is in the sample corpus")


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
