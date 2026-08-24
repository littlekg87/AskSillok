"""Retrieval evaluation.

Two evaluations run at different points and answer different questions:

`evaluate_dev` runs every `eval_every` steps on a small fixed slice of the dev
split. Each row's own body is its only positive and the other rows in the slice
are the distractors, so the pool is tiny and the numbers are optimistic; its
purpose is to show the shape of the learning curve and whether it has flattened.

`evaluate_pool` runs once after training against a fixed corpus with its own
query file. This is the number to report. It can also be run on its own, against
any adapter or merged model and any corpus:

    python -m sillok_ft.evaluation --run runs/qwen3-4b/<run_id> \
        --eval-dir data/eval/retr20k_q3k
"""
from __future__ import annotations

import time

from .modeling import batched_encode


def evaluate_dev(tokenizer, model, dev_rows, cfg, batch_size=16) -> dict:
    """Rank each dev title against the bodies of the same dev slice."""
    import torch
    model.eval()
    queries = batched_encode(tokenizer, model, [r["title"] for r in dev_rows],
                             cfg["query_seq"], batch_size)
    docs = batched_encode(tokenizer, model, [r["body"] for r in dev_rows],
                          cfg["doc_seq"], batch_size)
    sims = queries @ docs.T
    n = sims.size(0)
    labels = torch.arange(n)
    ranks = (sims.argsort(1, descending=True) == labels.unsqueeze(1)).int().argmax(1) + 1
    reciprocal = 1.0 / ranks.float()
    model.train()
    return {
        "R@1": (ranks <= 1).float().mean().item(),
        "R@10": (ranks <= 10).float().mean().item(),
        "MRR@10": reciprocal.where(ranks <= 10, torch.zeros_like(reciprocal)).mean().item(),
        "n": n,
    }


def evaluate_pool(tokenizer, model, corpus_rows, query_rows, cfg, batch_size=16) -> dict:
    """Rank each query against the whole corpus.

    The gold rank is the number of documents scoring strictly higher than the
    gold document, plus one; ties therefore favour the gold document. The
    per-query rank vector is kept so that R@k, MRR@k, and nDCG@k for any k can
    be derived afterwards without re-encoding the corpus.
    """
    import torch
    model.eval()

    # Smoke runs cap the pool so that a 12-step sanity check does not spend an
    # hour encoding the full corpus at eval_doc_seq.
    query_cap = int(cfg.get("eval_query_n") or 0)
    corpus_cap = int(cfg.get("eval_corpus_n") or 0)
    if query_cap > 0:
        query_rows = query_rows[:query_cap]
    if corpus_cap > 0:
        capped = list(corpus_rows[:corpus_cap])
        present = {r["id"] for r in capped}
        by_id = {r["id"]: r for r in corpus_rows}
        # Keep every gold document, otherwise the rank of a capped-out query is
        # undefined rather than merely harder.
        for row in query_rows:
            gold = row.get("gold_id")
            if gold is not None and gold not in present and gold in by_id:
                capped.append(by_id[gold])
                present.add(gold)
        corpus_rows = capped

    corpus_ids = [r["id"] for r in corpus_rows]
    id_to_pos = {cid: i for i, cid in enumerate(corpus_ids)}

    kept = [r for r in query_rows if r.get("gold_id") in id_to_pos]
    if len(kept) < len(query_rows):
        print(f"[eval] dropped {len(query_rows) - len(kept)} queries whose gold "
              f"document is absent from the corpus")
    query_rows = kept
    if not query_rows:
        raise ValueError("no evaluation query has its gold document in the corpus")

    gold_pos = [id_to_pos[r["gold_id"]] for r in query_rows]
    eval_doc_seq = int(cfg.get("eval_doc_seq", 2048))
    print(f"[eval] scoring {len(query_rows):,} queries against {len(corpus_rows):,} "
          f"documents at doc_seq={eval_doc_seq}")

    started = time.time()
    doc_emb = batched_encode(tokenizer, model, [r["body"] for r in corpus_rows],
                             eval_doc_seq, batch_size, keep_on_device=True)
    query_emb = batched_encode(tokenizer, model, [r["query"] for r in query_rows],
                               cfg["query_seq"], batch_size, keep_on_device=True)
    gold_pos_t = torch.tensor(gold_pos, device=doc_emb.device)

    ranks = []
    chunk = 256
    total_queries = query_emb.size(0)
    for start in range(0, total_queries, chunk):
        sims = query_emb[start:start + chunk] @ doc_emb.T
        gold = gold_pos_t[start:start + chunk]
        gold_score = sims.gather(1, gold.unsqueeze(1))
        ranks.append((sims > gold_score).sum(1).cpu() + 1)
    ranks = torch.cat(ranks)
    reciprocal = 1.0 / ranks.float()
    per_query_rank = ranks.tolist()
    model.train()

    return {
        "R@1": (ranks <= 1).float().mean().item(),
        "R@5": (ranks <= 5).float().mean().item(),
        "R@10": (ranks <= 10).float().mean().item(),
        "MRR@10": reciprocal.where(ranks <= 10, torch.zeros_like(reciprocal)).mean().item(),
        "corpus_n": len(corpus_rows),
        "query_n": total_queries,
        "eval_doc_seq": eval_doc_seq,
        "tie_policy": "strictly_better",
        "median_rank": int(sorted(per_query_rank)[total_queries // 2]),
        "per_query_rank": per_query_rank,
        "eval_s": round(time.time() - started, 2),
    }


def recall_at_k(per_query_rank: list[int], k: int) -> float:
    """R@k recomputed from a stored rank vector."""
    if not per_query_rank:
        return 0.0
    return sum(1 for r in per_query_rank if r <= k) / len(per_query_rank)


def mrr_at_k(per_query_rank: list[int], k: int) -> float:
    """MRR@k recomputed from a stored rank vector."""
    if not per_query_rank:
        return 0.0
    return sum((1.0 / r) for r in per_query_rank if r <= k) / len(per_query_rank)


# --------------------------------------------------------------------------
# Command line: score an already-trained model
# --------------------------------------------------------------------------
def load_for_eval(model_id: str | None, adapter_dir=None, dtype_str: str = "bfloat16",
                  attn: str = "sdpa", device: str = "auto"):
    """Load either a merged model or a base model with an adapter applied."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    if adapter_dir is not None:
        from .merge import read_base_id
        base_id = model_id or read_base_id(adapter_dir)
    else:
        if not model_id:
            raise ValueError("pass --model or --adapter/--run")
        base_id = model_id

    dtype = getattr(torch, dtype_str)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[eval] base={base_id} dtype={dtype_str} attn={attn} device={device}")
    tokenizer = AutoTokenizer.from_pretrained(base_id)
    model = AutoModel.from_pretrained(base_id, torch_dtype=dtype,
                                      attn_implementation=attn)
    if adapter_dir is not None:
        from peft import PeftModel
        print(f"[eval] adapter={adapter_dir}")
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    return tokenizer, model.eval().to(device)


def default_out_path(out, run, adapter, model):
    """Where `eval_pool.json` goes: `--out` if given; else beside what was scored
    (the run directory, the adapter directory, or a local model directory);
    else, for a hub id, the working directory."""
    from pathlib import Path
    if out:
        return Path(out)
    if run:
        return Path(run) / "eval_pool.json"
    if adapter:
        return Path(adapter) / "eval_pool.json"
    if model and Path(model).is_dir():
        return Path(model) / "eval_pool.json"
    return Path("eval_pool.json")


def main(argv=None) -> int:
    import argparse
    import json
    from pathlib import Path

    from .data import load_corpus, load_queries

    parser = argparse.ArgumentParser(
        prog="python -m sillok_ft.evaluation",
        description="Score a trained adapter or a merged model on a retrieval pool.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", help="a run directory; pick the adapter with --which")
    source.add_argument("--adapter", help="an adapter directory")
    source.add_argument("--model", help="a merged model directory or hub id")
    parser.add_argument("--which", default="final",
                        help="with --run: final (default) | best[:metric] | step:<N>")
    parser.add_argument("--base", default=None,
                        help="base model id; defaults to the adapter's own config")
    parser.add_argument("--eval-dir", required=True,
                        help="directory holding corpus.jsonl and queries.jsonl")
    parser.add_argument("--doc-seq", type=int, default=2048)
    parser.add_argument("--query-seq", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dtype", default="bfloat16",
                        choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--attn", default="sdpa")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--corpus-n", type=int, default=0, help="cap the corpus (0 = all)")
    parser.add_argument("--query-n", type=int, default=0, help="cap the queries (0 = all)")
    parser.add_argument("--out", default=None, help="where to write the JSON result")
    args = parser.parse_args(argv)

    adapter_dir = None
    if args.run:
        from .merge import adapter_dir_for
        from .checkpointing import load_manifest
        run_dir = Path(args.run)
        manifest = load_manifest(run_dir) if args.which.startswith("best") else None
        adapter_dir = adapter_dir_for(run_dir, args.which, manifest)
    elif args.adapter:
        adapter_dir = Path(args.adapter)

    eval_dir = Path(args.eval_dir)
    corpus_rows = load_corpus(eval_dir / "corpus.jsonl")
    query_rows = load_queries(eval_dir / "queries.jsonl")

    tokenizer, model = load_for_eval(
        args.model or args.base, adapter_dir,
        dtype_str=args.dtype, attn=args.attn, device=args.device)

    cfg = {"query_seq": args.query_seq, "eval_doc_seq": args.doc_seq,
           "eval_corpus_n": args.corpus_n, "eval_query_n": args.query_n}
    scores = evaluate_pool(tokenizer, model, corpus_rows, query_rows, cfg,
                           batch_size=args.batch_size)

    print("[eval] " + " ".join(f"{k}={scores[k]:.4f}"
                               for k in ("R@1", "R@5", "R@10", "MRR@10"))
          + f" (median rank {scores['median_rank']}, "
            f"{scores['query_n']:,} queries over {scores['corpus_n']:,} documents, "
            f"{scores['eval_s']:.0f}s)")

    out_path = default_out_path(args.out, args.run, args.adapter, args.model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "model": args.model, "adapter_dir": str(adapter_dir) if adapter_dir else None,
        "eval_dir": str(eval_dir), "dtype": args.dtype, "attn": args.attn,
        "scores": scores,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eval] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
