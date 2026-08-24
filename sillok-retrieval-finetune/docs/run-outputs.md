# What a run produces

Every file a run writes, with its schema, so that a finished run can be read
without the code that wrote it. Paths are relative to the run directory,
`runs/<experiment>/<run_id>/` unless `out_dir` says otherwise; see
[configuration.md](configuration.md#run-identity) for how the run id is
formed.

```
runs/qwen3-4b/qwen3-4b-prod-<hash>/
├── config_resolved.json      the config as used, plus provenance
├── run.json                  identity, code, data fingerprints, status
├── train_log.jsonl           one record per step, plus validation evaluations
├── metrics.json              timing, throughput, memory, curves, final scores
├── adapter/                  the final LoRA adapter
├── adapters/
│   ├── step_000200/          a permanent snapshot every save_every steps
│   ├── step_000400/
│   └── manifest.json         every adapter with its step, loss, validation score, checksum
├── eval_pool.json            written by the evaluation CLI, when it is pointed at the run
├── checkpoint/               resumable state; present only while a run is unfinished
└── plots/                    curves, and the numbers behind them
```

The first two files are written before the first step, so an interrupted run
still records its identity. `metrics.json` and the manifest are written only when
training completes.

## `config_resolved.json`

The resolved config, flat, as the trainer read it (after the `_base:`
merge, defaults, overrides, and numeric coercion), with one extra key:

```
"_provenance": {
  "config_path": "configs/qwen3-4b.yaml",
  "base_file":   null | "<path of the _base: file>",
  "override":    null | "lr=3e-5,epochs=1.0",
  "run_id":      "qwen3-4b-prod-<hash>",
  "cfg_sha8":    "<hash>",
  "code":        { "git_commit", "dirty", "branch" },
  "dataset":     { "train": {...}, "eval": {...} },
  "started":     "<ISO timestamp>"
}
```

## `run.json`

```
{
  "schema":      "sillok-ft.run.v1",
  "experiment":  "qwen3-4b", "tag": "prod", "run_id": "...", "kind": "train",
  "cfg_sha8":    "...", "seed": 20260526,
  "code":        { "git_commit": "<sha> | null", "dirty": true | false | null, "branch": "<name> | null" },
  "dataset": {
    "train": { "dir": "...", "present": true,
               "files": { "train.jsonl": { "sha256": "...", "size_bytes": N }, "dev.jsonl": {...} } },
    "eval":  { "dir": "...", "present": true,
               "files": { "corpus.jsonl": {...}, "queries.jsonl": {...} } }
  },
  "config_path": "...", "base_file": null, "override": null,
  "out_dir":     "...",
  "started":     "<ISO>", "ended": "<ISO> | null",
  "status":      "running" | "ok"
}
```

`code` is read from `git` at launch; all three fields are `null` when the
folder is not a git checkout or has no commits. `dirty` is whether the working
tree had uncommitted changes. The dataset block fingerprints each input file by
SHA-256 and size, so two runs can be checked for having read the same data
without keeping the data.

`status` takes only two values. It is `running` from launch and `ok` once the
final adapter and metrics are written. A run that crashed or was killed keeps
`running` with `ended: null`; there is no failure status, because the
process that would write it is the one that died.

## `train_log.jsonl`

One JSON object per line, of two shapes. A resumed run appends; a fresh run
starts the file over.

A step record, one per optimizer step:

| field | meaning |
|---|---|
| `step` | 1-indexed optimizer step |
| `loss` | the accumulated InfoNCE loss for the step (each micro-batch loss is divided by `grad_accum` before summing, so this is on the scale of one micro-batch) |
| `lr` | learning rate after this step's scheduler update |
| `grad_norm` | global gradient norm before clipping |
| `step_time_s`, `fwd_time_s`, `bwd_time_s`, `opt_time_s` | wall seconds for the whole step, the forward passes, the backward passes, and the clip-and-update |
| `peak_mem_gb` | peak CUDA memory allocated during the step; `0.0` off GPU |
| `tokens_processed` | padded query and document tokens in the step's micro-batches |
| `tokens_per_sec`, `pairs_per_sec` | throughput over `step_time_s` |
| `wall_elapsed_s` | seconds since the training loop began |

A validation record, one every `eval_every` steps:

```
{"step": 200, "dev_eval": {"R@1": ..., "R@10": ..., "MRR@10": ..., "n": 500, "step": 200}}
```

`n` is the size of the validation slice. The scores rank each title against
the bodies of the same slice, so they are optimistic and serve only to show
the curve; see [method.md](method.md#evaluation).

## `metrics.json`

Written once, at the end of a completed run.

| key | contents |
|---|---|
| `run_id`, `experiment`, `tag`, `cfg_sha8`, `model_name`, `status` | identity; `status` is always `ok` here |
| `env` | `gpu_name`, `gpu_mem_total`, `driver`, `torch`, `cuda`, `transformers`, `peft`, `flash_attn`, `python`, `timestamp_iso`, and `attn_impl_used`, the attention backend used after any fallback |
| `code`, `dataset` | as in `run.json` |
| `data` | `n_train`, `eff_batch`, `steps_per_epoch`, `epochs`, `train_steps` |
| `param_stats` | `params_total`, `params_trainable`, `trainable_ratio` |
| `timing` | `model_load_s`; `train_wall_s`, the whole loop including validation evaluations; `train_compute_s` and `train_compute_h`, the sum of step times, which exclude them; `dev_eval_total_s`; `final_eval_s`; and `note`, a sentence naming what the compute time excludes |
| `step_time` | over the step times with the first step dropped: `n`, `mean`, `std`, `cv`, `min`, `p50`, `p95`, `max` |
| `throughput` | `mean_tokens_per_sec` |
| `memory` | `post_load_peak_gb`, after the model and optimizer are built; `peak_mem_gb`, the maximum over the run |
| `quality.dev_eval_n` | size of the validation slice |
| `quality.dev_trajectory` | `[{step, R@1, R@10, MRR@10}, ...]`, one per validation evaluation |
| `quality.final_pool` | the final fixed-pool evaluation, below |
| `adapter_saved`, `adapter_dir` | whether and where the final adapter was written |

The final evaluation block, which the evaluation CLI also produces:

```
{
  "R@1": ..., "R@5": ..., "R@10": ..., "MRR@10": ...,
  "corpus_n": 20000, "query_n": 3000, "eval_doc_seq": 2048,
  "tie_policy": "strictly_better",
  "median_rank": ...,
  "per_query_rank": [1, 1, 3, 1, 12, ...],
  "eval_s": ...
}
```

`per_query_rank[i]` is the rank of query `i`'s target document: the number of
documents that scored strictly higher, plus one, so a tie goes to the target.
Because the whole vector is kept, any rank-based measure at any cutoff can be
computed later without a model:

```python
import json
from sillok_ft.evaluation import recall_at_k, mrr_at_k

ranks = json.load(open("runs/qwen3-4b/<run_id>/metrics.json"))["quality"]["final_pool"]["per_query_rank"]
print(recall_at_k(ranks, 20), mrr_at_k(ranks, 100))
```

`median_rank` is the upper median of that vector. Queries whose target
document is not in the corpus are dropped before scoring and reported on the
console;
`query_n` counts what was scored.

## Adapters and snapshots

`adapter/` is the final adapter, written by `save_pretrained` when training
ends: `adapter_config.json`, `adapter_model.safetensors`, and whatever else
the PEFT version adds. `adapter_config.json` carries the rank, alpha, target
modules, and rsLoRA flag, so the merge step reads how the adapter was trained
from the adapter itself.

`adapters/step_NNNNNN/` are the periodic snapshots, six-digit zero-padded,
one every `save_every` steps. The last step is never a snapshot, even when it
falls on a multiple of `save_every`; the final adapter is `adapter/`. A
snapshot that fails to save is logged and skipped, never fatal.

`adapters/manifest.json` indexes all of them, `adapter/` included, and is
rebuilt at the end of every completed run:

```
{
  "schema": "sillok-ft.adapter-manifest.v1",
  "run_id": "...", "experiment": "...", "n": 6,
  "adapters": [
    { "name": "step_000200", "step": 200, "lr": ..., "loss": ..., "dev_R@1": ...,
      "sha256": "<sha of adapter_model.safetensors>", "path": "adapters/step_000200",
      "size_bytes": N, "present": true },
    ...
    { "name": "adapter", "step": null, ... }
  ]
}
```

`lr` and `loss` come from the step record at that step in `train_log.jsonl`;
`dev_R@1` from the nearest validation evaluation at or before it.
`--which best:dev_R@1` reads that field when merging.

## `checkpoint/`

The resumable state, overwritten at every `save_every` and deleted when the
run completes, so its presence means the run is unfinished:

```
checkpoint/
├── adapter/              the adapter weights at that step
└── trainer_state.pt      step, optimizer, scheduler, RNG states, shuffle state, accumulated stats
```

`trainer_state.pt` holds `step`, the optimizer and scheduler state dicts, the
Python, NumPy, torch, and CUDA RNG states, the training-pair shuffle
generator's state, and the step times and validation history accumulated so
far. It
is written to a temporary name and renamed into place; the adapter directory
beside it is overwritten in place, so a crash in the middle of a save can
leave the pair inconsistent. On `resume: auto` the trainer restores all of
it and continues at `step + 1`; a checkpoint it cannot read is reported and
the run starts from scratch rather than failing, with the permanent snapshots
untouched.

## `plots/`

Written at the end of a completed run, or on demand with
`python -m sillok_ft.plots --run <run dir>`. Matplotlib is optional; if it is
missing, the run still completes and says so.

| file | content |
|---|---|
| `loss.png`, `lr.png`, `grad_norm.png`, `step_time.png` | each series against step |
| `dev_retrieval.png` | `R@1`, `R@10`, `MRR@10` of the validation slice against step; only if validation records exist |
| `plot_data.json` | the numbers behind the plots: `step_series` (`step`, `loss`, `lr`, `grad_norm`, `step_time_s`, `peak_mem_gb`, `tokens_per_sec`, `wall_elapsed_s`), `dev_series`, and `final_pool` without the rank vector, alongside `run_id`, `source`, `n_steps`, and `n_dev_points` |

## `eval_pool.json`

Written by `python -m sillok_ft.evaluation` beside whatever was scored: in
the run directory for `--run`, in the adapter directory for `--adapter`, and
in the model directory for `--model` when that names a local directory. A
hub id has no directory, so the file then goes to the working directory.
`--out` overrides all of this:

```
{
  "model": null | "<merged model>", "adapter_dir": null | "<adapter>",
  "eval_dir": "...", "dtype": "bfloat16", "attn": "sdpa",
  "scores": { ...the final evaluation block above, rank vector included... }
}
```

## Merged models

`python -m sillok_ft.merge` writes a complete Hugging Face model directory,
weights in safetensors and the tokenizer alongside, to
`merged/<base name>__<run id>__<selector>/` unless `--out` says otherwise. A
`merge_provenance.json` sits next to the weights:

```
{
  "schema": "sillok-ft.merge.v1", "created_iso": "...",
  "base_model": "Qwen/Qwen3-Embedding-4B",
  "run": "runs/qwen3-4b/<run_id>", "run_id": "...",
  "adapter_dir": "...", "adapter_sha256": "...",
  "adapter_config": { "r": 32, "lora_alpha": 64, "use_rslora": true, "use_dora": false,
                      "target_modules": [...], "peft_type": "LORA" },
  "dtype": "bfloat16",
  "versions": { "torch": "...", "transformers": "...", "peft": "..." },
  "git": { "git_commit", "dirty", "branch" },
  "verify": { "n_texts": 6, "cos_min": ..., "cos_mean": ..., "max_abs_diff": ...,
              "threshold": 0.997, "passed": true },
  "out_dir": "..."
}
```

`verify` is the before-and-after check: six probe texts, covering Korean,
Classical Chinese, and plain ASCII, are encoded with the adapter applied and
again with the merged weights, both with no prefix, last-token pooling, and
fp32 unit vectors, so that the two sides are directly comparable. A correct
merge agrees to the rounding of the storage dtype: the threshold on the
minimum cosine is `0.9999` for fp32 and `0.997` otherwise, and a broken merge
lands far below either. Without `--strict` a failure is printed and the
weights are saved anyway; with it, nothing is saved.

`--which` picks the adapter from a run directory:

| form | adapter |
|---|---|
| `final` (default) | `adapter/` |
| `step:<N>` | `adapters/step_<N zero-padded to six>/` |
| `best` or `best:<metric>` | the snapshot with the highest value of `<metric>`, default `dev_R@1`; needs `adapters/manifest.json`, and considers only entries that carry a step, so the final `adapter/` is never chosen |
| `<name>` | `adapters/<name>/`, or `<name>/` under the run directory |

The adapter's own `adapter_config.json` supplies the rank, alpha, and scaling,
so the merge cannot disagree with how the adapter was trained.
