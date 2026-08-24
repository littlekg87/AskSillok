#!/usr/bin/env python3
"""Fine-tune a Qwen3-Embedding model on Sillok title-body pairs with LoRA.

    python -m sillok_ft.train --config configs/qwen3-4b.yaml
    python -m sillok_ft.train --config configs/qwen3-4b.yaml --override lr=3e-5,epochs=1.0

The objective is in-batch InfoNCE: within an accumulation micro-batch, each
Korean title is scored against every Classical Chinese body, and the body drawn
from the same entry is the only positive. The micro-batch therefore sets the
number of negatives per query (15 at micro_batch 16); gradient accumulation
raises the effective batch to 256 and steadies the gradient, but does not widen
that pool. Both are held fixed across model sizes so the sizes stay comparable.

Only the LoRA parameters are trained; the base encoder stays frozen. A run
writes its adapter, its logs, its metrics, and its provenance into a directory
named after the hash of its own config.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

from . import provenance as prov
from .checkpointing import (build_manifest, clear_checkpoint, load_checkpoint,
                            save_checkpoint, save_snapshot)
from .config import (base_file_of, load_config, resolve_path, run_meta, validate)
from .data import PairDataset, load_corpus, load_pairs, load_queries
from .evaluation import evaluate_dev, evaluate_pool
from .modeling import build_model, encode, infonce

REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def _peak_memory_gb() -> float:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 1e9
    except Exception:
        pass
    return 0.0


def _reset_peak_memory() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _synchronize() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def step_time_stats(times: list[float]) -> dict:
    """Descriptive statistics for per-step wall time, used for ETA and reporting."""
    n = len(times)
    if n == 0:
        return {"n": 0}
    mean = sum(times) / n
    variance = sum((t - mean) ** 2 for t in times) / (n - 1) if n > 1 else 0.0
    std = variance ** 0.5
    ordered = sorted(times)

    def percentile(p: float):
        if n == 1:
            return ordered[0]
        pos = (n - 1) * p
        low, high = int(pos), min(int(pos) + 1, n - 1)
        return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)

    return {"n": n, "mean": mean, "std": std,
            "cv": (std / mean) if mean else None,
            "min": ordered[0], "p50": percentile(0.50), "p95": percentile(0.95),
            "max": ordered[-1]}


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def run_train(config_path: str, override: str | None = None) -> int:
    cfg = load_config(config_path, override)
    validate(cfg)

    meta = run_meta(cfg, config_path, REPO_ROOT)
    experiment, tag = meta["experiment"], meta["tag"]
    run_id, cfg_sha8 = meta["run_id"], meta["cfg_sha8"]
    out = meta["out_dir"]
    out.mkdir(parents=True, exist_ok=True)

    micro_batch = int(cfg["micro_batch"])
    grad_accum = int(cfg["grad_accum"])
    eff_batch = micro_batch * grad_accum
    epochs = float(cfg["epochs"])

    data_dir = resolve_path(cfg["data_dir"], REPO_ROOT)
    eval_dir = resolve_path(cfg["eval_dir"], REPO_ROOT)

    started = prov.now_iso()
    env = prov.capture_env()
    git_info = prov.capture_git(REPO_ROOT)
    dataset_info = {
        "train": prov.dataset_provenance(data_dir, ("train.jsonl", "dev.jsonl")),
        "eval": prov.dataset_provenance(eval_dir, ("corpus.jsonl", "queries.jsonl")),
    }
    base_file = base_file_of(config_path)
    prov.write_config_resolved(out, cfg, prov.provenance_block(
        config_path=str(config_path), base_file=base_file, override=override,
        run_id=run_id, cfg_sha8=cfg_sha8, git=git_info, dataset=dataset_info,
        started=started))

    def write_run_json(status: str, ended: str | None) -> None:
        prov.write_run_json(out, prov.build_run_json(
            experiment=experiment, tag=tag, run_id=run_id, cfg_sha8=cfg_sha8,
            kind=str(cfg.get("kind", "train")), seed=cfg.get("seed"),
            git=git_info, dataset=dataset_info, config_path=str(config_path),
            base_file=base_file, override=override, out_dir=str(out),
            started=started, ended=ended, status=status))

    write_run_json("running", None)
    print(f"[train] run_id={run_id}")
    print(f"[train] model={cfg['model_name']} eff_batch={eff_batch} "
          f"(micro {micro_batch} x accum {grad_accum}) seed={cfg['seed']}")
    print(f"[train] output -> {out}")

    import random
    import numpy as np
    import torch

    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # ---- data ------------------------------------------------------------
    train_rows = load_pairs(data_dir / "train.jsonl")
    dev_rows_all = load_pairs(data_dir / "dev.jsonl")
    dev_rows = dev_rows_all[:int(cfg["dev_eval_n"])]
    corpus_rows = load_corpus(eval_dir / "corpus.jsonl")
    query_rows = load_queries(eval_dir / "queries.jsonl")
    print(f"[data] train={len(train_rows):,} dev_slice={len(dev_rows):,} "
          f"eval_corpus={len(corpus_rows):,} eval_queries={len(query_rows):,}")

    steps_per_epoch = math.ceil(len(train_rows) / eff_batch)
    explicit_steps = int(cfg["train_steps"])
    if explicit_steps > 0:
        train_steps = explicit_steps
        print(f"[train] train_steps={train_steps} (explicit; epochs ignored)")
    else:
        train_steps = int(round(epochs * steps_per_epoch))
        print(f"[train] steps_per_epoch={steps_per_epoch} "
              f"(ceil({len(train_rows)}/{eff_batch})), epochs={epochs} "
              f"-> train_steps={train_steps}")

    dataset = PairDataset(train_rows, seed=seed)

    # ---- model -----------------------------------------------------------
    load_started = time.time()
    tokenizer, model, param_stats, attn_used = build_model(cfg)
    load_seconds = time.time() - load_started
    env["attn_impl_used"] = attn_used
    print(f"[model] ready in {load_seconds:.1f}s, trainable "
          f"{param_stats['params_trainable']:,} / {param_stats['params_total']:,} "
          f"({param_stats['trainable_ratio']:.4%})")

    # ---- optimizer -------------------------------------------------------
    from transformers import get_cosine_schedule_with_warmup
    warmup_steps = max(1, int(round(train_steps * float(cfg["warmup_ratio"]))))
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, train_steps)
    post_load_peak = _peak_memory_gb()

    # ---- resume ----------------------------------------------------------
    save_every = int(cfg["save_every"])
    start_step = 1
    resumed_stats = None
    if str(cfg["resume"]) != "never":
        resumed_step, resumed_stats = load_checkpoint(
            out, model, optimizer, scheduler, dataset)
        if resumed_step > 0:
            start_step = resumed_step + 1
            print(f"[resume] continuing from step {resumed_step} "
                  f"({start_step}/{train_steps})")

    tau = float(cfg["tau"])
    grad_clip = float(cfg["grad_clip"])
    query_seq = int(cfg["query_seq"])
    doc_seq = int(cfg["doc_seq"])
    eval_every = int(cfg["eval_every"])

    # ---- training loop ---------------------------------------------------
    log_path = out / "train_log.jsonl"
    log_file = log_path.open("a" if start_step > 1 else "w", encoding="utf-8")
    step_times = list((resumed_stats or {}).get("step_times", []))
    eval_history = list((resumed_stats or {}).get("eval_history", []))
    dev_eval_seconds = float((resumed_stats or {}).get("dev_eval_seconds", 0.0))
    loop_started = time.time()
    model.train()
    pair_iter = dataset.epoch_iter()

    for step in range(start_step, train_steps + 1):
        _reset_peak_memory()
        step_started = time.time()
        optimizer.zero_grad()
        accum_loss = forward_seconds = backward_seconds = 0.0
        tokens_processed = 0

        for _ in range(grad_accum):
            batch = []
            for _ in range(micro_batch):
                try:
                    batch.append(next(pair_iter))
                except StopIteration:      # epoch boundary: reshuffle and continue
                    pair_iter = dataset.epoch_iter()
                    batch.append(next(pair_iter))

            forward_started = time.time()
            query_emb, query_shape = encode(
                tokenizer, model, [r["title"] for r in batch], query_seq)
            doc_emb, doc_shape = encode(
                tokenizer, model, [r["body"] for r in batch], doc_seq)
            loss = infonce(query_emb, doc_emb, tau) / grad_accum
            _synchronize()
            forward_ended = time.time()

            loss.backward()
            _synchronize()
            backward_ended = time.time()

            forward_seconds += forward_ended - forward_started
            backward_seconds += backward_ended - forward_ended
            tokens_processed += (int(query_shape[0]) * int(query_shape[1])
                                 + int(doc_shape[0]) * int(doc_shape[1]))
            accum_loss += loss.item()

        optimizer_started = time.time()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], grad_clip)
        optimizer.step()
        scheduler.step()
        _synchronize()
        optimizer_ended = time.time()

        step_seconds = time.time() - step_started
        peak_gb = _peak_memory_gb()
        step_times.append(step_seconds)

        record = {
            "step": step, "loss": accum_loss, "lr": scheduler.get_last_lr()[0],
            "grad_norm": float(grad_norm), "step_time_s": round(step_seconds, 4),
            "fwd_time_s": round(forward_seconds, 4),
            "bwd_time_s": round(backward_seconds, 4),
            "opt_time_s": round(optimizer_ended - optimizer_started, 4),
            "peak_mem_gb": round(peak_gb, 3),
            "tokens_processed": tokens_processed,
            "tokens_per_sec": round(tokens_processed / max(step_seconds, 1e-6), 1),
            "pairs_per_sec": round(eff_batch / max(step_seconds, 1e-6), 3),
            "wall_elapsed_s": round(time.time() - loop_started, 1),
        }
        log_file.write(json.dumps(record) + "\n")
        log_file.flush()

        if step % 20 == 0 or step <= 3:
            eta_hours = ((train_steps - step)
                         * (sum(step_times) / len(step_times)) / 3600.0)
            print(f"[step {step:>5}/{train_steps}] loss={accum_loss:.4f} "
                  f"lr={record['lr']:.2e} grad_norm={grad_norm:.2f} "
                  f"{step_seconds:.2f}s peak={peak_gb:.1f}GB eta={eta_hours:.2f}h")

        if eval_every > 0 and step % eval_every == 0:
            eval_started = time.time()
            scores = evaluate_dev(tokenizer, model, dev_rows, cfg)
            dev_eval_seconds += time.time() - eval_started
            scores["step"] = step
            eval_history.append(scores)
            print(f"[dev  {step:>5}] R@1={scores['R@1']:.4f} "
                  f"R@10={scores['R@10']:.4f} MRR@10={scores['MRR@10']:.4f} "
                  f"(pool {scores['n']})")
            log_file.write(json.dumps({"step": step, "dev_eval": scores}) + "\n")
            log_file.flush()

        if save_every > 0 and step % save_every == 0 and step < train_steps:
            try:
                snapshot = save_snapshot(model, out, step)
                save_checkpoint(out, model, optimizer, scheduler, dataset, step, {
                    "step_times": step_times, "eval_history": eval_history,
                    "dev_eval_seconds": dev_eval_seconds})
                print(f"[ckpt {step:>5}] snapshot -> {snapshot.relative_to(out)}")
            except Exception as exc:
                print(f"[ckpt {step:>5}] save failed, continuing: {exc}")

    log_file.close()
    train_wall_seconds = time.time() - loop_started

    # ---- final evaluation ------------------------------------------------
    final_pool = evaluate_pool(tokenizer, model, corpus_rows, query_rows, cfg)
    print(f"[eval] R@1={final_pool['R@1']:.4f} R@5={final_pool['R@5']:.4f} "
          f"R@10={final_pool['R@10']:.4f} MRR@10={final_pool['MRR@10']:.4f} "
          f"median_rank={final_pool['median_rank']} ({final_pool['eval_s']}s)")

    # ---- save adapter ----------------------------------------------------
    adapter_dir = out / "adapter"
    adapter_saved = False
    if bool(cfg["save_adapter"]):
        try:
            model.save_pretrained(str(adapter_dir))
            adapter_saved = True
            print(f"[save] adapter -> {adapter_dir}")
        except Exception as exc:
            print(f"[save] adapter save failed: {exc}")

    clear_checkpoint(out)

    # ---- metrics ---------------------------------------------------------
    peaks = []
    token_rates = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except Exception:
            continue
        if record.get("peak_mem_gb") is not None:
            peaks.append(record["peak_mem_gb"])
        if "tokens_per_sec" in record:
            token_rates.append(record["tokens_per_sec"])

    compute_seconds = sum(step_times)
    metrics = {
        "run_id": run_id, "experiment": experiment, "tag": tag,
        "cfg_sha8": cfg_sha8, "model_name": cfg["model_name"], "status": "ok",
        "env": env, "code": git_info, "dataset": dataset_info,
        "data": {"n_train": len(train_rows), "eff_batch": eff_batch,
                 "steps_per_epoch": steps_per_epoch, "epochs": epochs,
                 "train_steps": train_steps},
        "param_stats": param_stats,
        "timing": {
            "model_load_s": round(load_seconds, 2),
            "train_wall_s": round(train_wall_seconds, 2),
            "train_compute_s": round(compute_seconds, 2),
            "train_compute_h": round(compute_seconds / 3600.0, 4),
            "dev_eval_total_s": round(dev_eval_seconds, 2),
            "final_eval_s": final_pool["eval_s"],
            "note": ("train_compute_s is the sum of per-step wall time; periodic "
                     "dev evaluation is measurement overhead and is reported "
                     "separately rather than folded into training time."),
        },
        "step_time": step_time_stats(step_times[1:] if len(step_times) >= 2 else step_times),
        "throughput": {
            "mean_tokens_per_sec": (round(sum(token_rates) / len(token_rates), 1)
                                    if token_rates else None),
        },
        "memory": {"post_load_peak_gb": round(post_load_peak, 3),
                   "peak_mem_gb": round(max([post_load_peak, _peak_memory_gb()] + peaks), 3)},
        "quality": {
            "dev_eval_n": int(cfg["dev_eval_n"]),
            "dev_trajectory": [{k: e[k] for k in ("step", "R@1", "R@10", "MRR@10")}
                               for e in eval_history],
            "final_pool": final_pool,
        },
        "adapter_saved": adapter_saved,
        "adapter_dir": str(adapter_dir) if adapter_saved else None,
    }
    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    write_run_json("ok", prov.now_iso())

    try:
        manifest = build_manifest(out)
        print(f"[store] indexed {manifest['n']} adapter(s)")
    except Exception as exc:
        print(f"[store] manifest build failed, continuing: {exc}")

    try:
        from . import plots
        plots.plot_run(out)
    except Exception as exc:      # matplotlib is optional at runtime
        print(f"[plots] skipped: {exc}")

    print(f"[done] {run_id}: {compute_seconds / 3600:.2f}h of compute, "
          f"final R@1={final_pool['R@1']:.4f}")
    print(f"[done] metrics -> {out / 'metrics.json'}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m sillok_ft.train",
        description="LoRA fine-tuning for Sillok cross-lingual retrieval.")
    parser.add_argument("--config", required=True,
                        help="path to a YAML config, e.g. configs/qwen3-4b.yaml")
    parser.add_argument("--override", default=None,
                        help="comma-separated key=value overrides, e.g. 'lr=3e-5,epochs=1.0'")
    args = parser.parse_args(argv)
    return run_train(args.config, args.override)


if __name__ == "__main__":
    sys.exit(main())
