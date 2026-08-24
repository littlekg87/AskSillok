# Configuration

A config is one flat YAML mapping. Every key the trainer reads is either
listed in it or supplied by the defaults in the table below, and nothing is
read from anywhere else. The three shipped configs,
`configs/qwen3-{0.6b,4b,8b}.yaml`, carry the exact values that produced the
released adapters, and `configs/smoke.yaml` is a six-step version of them for
checking an environment. Everything on this page is implemented in
`sillok_ft/config.py`.

## How a config is resolved

1. The file is read. If it names a sibling with `_base:`, that file is read
   first and the remaining keys are laid over it; the merge is flat, one level
   deep, and `_base:` is the only inheritance there is.
2. Defaults fill in any optional key that is still missing. They never replace
   a value the file set.
3. `--override key=value,...` is applied last, each value cast to the type the
   key already holds.
4. `lr`, `tau`, `weight_decay`, `warmup_ratio`, and `grad_clip` are coerced to
   float if YAML handed them over as strings. YAML 1.1 reads `6e-5` as a
   string and `6.0e-5` as a number; without this step a bare exponent would
   feed a string to the optimizer.
5. The result is validated, and its hash becomes part of the run id.

The resolved mapping is written to `config_resolved.json` in the run
directory, so the values a run used are on record.

## Keys

Types are what the trainer casts to. Keys without a default are required;
`validate()` refuses a config that lacks one.

### Model and data

| key | type | default | meaning |
|---|---|---|---|
| `model_name` | str | required | Hugging Face id or local path of the base encoder, passed unchanged to `AutoModel` and `AutoTokenizer`. |
| `data_dir` | path | required | Directory holding `train.jsonl` and `dev.jsonl`. A relative path is resolved against the repository root, not the working directory. |
| `eval_dir` | path | required | Directory holding `corpus.jsonl` and `queries.jsonl`, resolved the same way. |

### Runtime

| key | type | default | meaning |
|---|---|---|---|
| `dtype` | str | required | Any `torch` dtype name; the shipped configs use `bfloat16`. Not validated up front: an unknown name fails when the model is built. |
| `attn_impl` | str | required | Attention backend handed to `AutoModel.from_pretrained`. `flash_attention_2` in the shipped configs, `sdpa` in the smoke config. If the requested backend cannot be initialized the trainer falls back to `sdpa` and records the backend it used in `metrics.json` under `env.attn_impl_used`. A Hugging Face authentication or license error is re-raised instead, since it would fail the same way under any backend. |
| `grad_checkpoint` | bool | required | Recompute activations in the backward pass. Off for 0.6B, on for 4B and 8B, where it lets a micro-batch of 16 fit on one 80 GB card without shrinking the negative pool. |

### LoRA

| key | type | default | meaning |
|---|---|---|---|
| `lora_r` | int | required | Adapter rank. 32 in every shipped config. |
| `lora_alpha` | int | required | Adapter scaling numerator. 64. |
| `lora_target` | list[str] | required | Module-name suffixes the adapter attaches to: `[q_proj, k_proj, v_proj, o_proj]`, the attention projections of every layer. Must be a non-empty list, which means it cannot be set from `--override` (see below). |
| `use_rslora` | bool | required | Rank-stabilized scaling, `alpha / sqrt(r)` instead of `alpha / r`. On. |
| `use_dora` | bool | required | Weight-decomposed LoRA. Off. |

Dropout is zero and no bias terms are trained; those are fixed in
`sillok_ft/modeling.py` rather than configurable.

### Sequence lengths

| key | type | default | meaning |
|---|---|---|---|
| `query_seq` | int | required | Token cap for the title side, at training and at every evaluation. 64. |
| `doc_seq` | int | required | Token cap for the body side during training and in the validation trajectory. 1,024. |
| `eval_doc_seq` | int | required | Token cap for the corpus in the final fixed-pool evaluation. 2,048, matched to the serving length. |

Caps, not fixed lengths: each micro-batch is padded to its own longest member.

### Optimization

| key | type | default | meaning |
|---|---|---|---|
| `lr` | float | required | AdamW peak learning rate. `6.0e-5`. |
| `weight_decay` | float | required | AdamW weight decay. `0.0`. |
| `warmup_ratio` | float | required | Fraction of the run spent in linear warmup before the cosine decay; must be in `[0, 1)`. `0.05`, which is 52 steps of 1,041. At least one warmup step is always taken. |
| `grad_clip` | float | required | Global-norm clip applied to the trainable parameters before every step. `1.0`. |
| `tau` | float | required | InfoNCE temperature; must be `> 0`. `0.02`. |

### Batch and length of training

| key | type | default | meaning |
|---|---|---|---|
| `micro_batch` | int | required | Pairs per forward pass, and therefore the size of the negative pool: each query sees `micro_batch - 1` negatives. 16. |
| `grad_accum` | int | required | Micro-batches accumulated per optimizer step. 16, for an effective batch of 256. Raising it steadies the gradient but adds no negatives. |
| `epochs` | float | `1.0` | Training length in passes over `train.jsonl`. Fractions are allowed; the step count is `round(epochs * ceil(n_train / effective_batch))`. |
| `train_steps` | int | `0` | If `> 0`, the exact number of optimizer steps, and `epochs` is ignored. The smoke config uses `6`. |
| `seed` | int | required | Seeds Python, NumPy, torch, and the dedicated shuffle generator for the training pairs. Part of the run id, so a new seed is a new run. `20260526`. |

### Evaluation and checkpoints

| key | type | default | meaning |
|---|---|---|---|
| `eval_every` | int | required | Score the validation slice every this many steps and append the result to `train_log.jsonl`. `0` disables the trajectory. 100 for 4B and 8B, 30 for 0.6B. |
| `dev_eval_n` | int | required | Size of the validation slice: the first `dev_eval_n` rows of `dev.jsonl`, ranked against each other. 500. |
| `eval_query_n` | int | `0` | If `> 0`, cap the final evaluation to the first this many queries. None of the shipped configs set it; it is meant for short trial runs, usually through `--override`. |
| `eval_corpus_n` | int | `0` | If `> 0`, cap the final evaluation corpus to the first this many documents, then add back every query's target document so that no rank is undefined. None of the shipped configs set it either. |
| `save_every` | int | `0` | Every this many steps, write a permanent adapter snapshot and overwrite the resumable checkpoint. `0` writes neither; the final adapter is still saved. 200 in the shipped configs. |
| `save_adapter` | bool | `true` | Save the final adapter to `adapter/` when training ends. |
| `resume` | `auto` \| `never` | `auto` | `auto` continues from the run directory's checkpoint if one exists and starts fresh otherwise; `never` always starts fresh. The smoke config uses `never`. |

### Naming

| key | type | default | meaning |
|---|---|---|---|
| `experiment` | str | config filename | First segment of the run id and the grouping directory under `runs/`. |
| `tag` | str | config filename | Second segment of the run id. |
| `out_dir` | path | `runs/<experiment>/<run_id>` | Explicit output directory; a relative path is resolved against the repository root. |
| `kind` | str | `train` | Free-text label written to `run.json` for tools that index many runs, for instance to tell training runs from ablations. The trainer itself never reads it. |

## Overrides

```bash
python -m sillok_ft.train --config configs/qwen3-4b.yaml --override lr=3e-5,epochs=1.0,grad_checkpoint=true
```

The string is split on commas, each part on its first `=`, and both sides are
stripped. The value is cast to the type the key currently holds:

- bool: `1`, `true`, `yes`, `on` (any case) are true; **any other spelling is
  false**, including misspellings.
- int: parsed as int, or as float if that fails.
- float: parsed as float.
- anything else, including a key the config does not have yet: kept as a
  string.

Two consequences. A key introduced only through `--override` is a string, so
a new numeric knob must be declared in the YAML first. And a list-valued key
such as `lora_target` cannot be overridden at all; the string it would become
fails validation. Edit the config, or write an overlay.

## Overlays

```yaml
# configs/qwen3-4b-lowlr.yaml
_base: qwen3-4b.yaml
tag: lowlr
lr: 3.0e-5
```

`_base:` is resolved relative to the overlay file's own directory. The
overlay's keys replace the base's; everything else is inherited. The base file
used is recorded in `run.json` and in `config_resolved.json` under
`_provenance.base_file`.

## Run identity

```
run_id = <experiment>-<tag>-<cfg_sha8>
```

`cfg_sha8` is the first eight hex digits of the SHA-256 of the resolved
config, serialized with sorted keys. Six keys are left out of the hash because
they change where a run writes or how often it checkpoints, never the weights:
`out_dir`, `experiment`, `tag`, `resume`, `save_every`, `kind`. Every other
key, including `seed`, is in.

So an identical config resolves to the same directory and, with
`resume: auto`, continues from its checkpoint; a changed hyperparameter
resolves to a new directory, and two runs never write over each other. Two
corollaries follow: changing only `tag` or `experiment` moves the output
directory without changing the hash, and changing only `save_every` changes
neither.

## Validation

`validate()` runs before anything is loaded and raises on the first problem it
finds:

| message | condition |
|---|---|
| `config is missing required keys: ...` | a required key is absent; with an overlay, usually a misspelled `_base:` |
| `micro_batch and grad_accum must both be >= 1` | either is zero or negative |
| `tau (InfoNCE temperature) must be > 0` | zero or negative temperature |
| `warmup_ratio must be in [0, 1)` | negative, or 1.0 and above |
| `set either epochs > 0 or train_steps > 0` | both are zero or negative |
| `lora_target must be a non-empty list of module names` | empty, or a string, which is what an `--override` of `lora_target` produces |

The CPU test suite (`python -m tests.test_pipeline`) loads and validates every
shipped config, so a config that no longer resolves fails there first.

## Changing things with intent

*To fit a smaller GPU.* Turn `grad_checkpoint` on first; then lower
`doc_seq`, which is where nearly all activation memory goes.
Lowering `micro_batch` also works but shrinks the negative pool, and the
result is no longer comparable with the released runs.

*To train longer or shorter.* Set `epochs` (fractions allowed) or
`train_steps`. The warmup and the cosine decay rescale with the total, so the
schedule keeps its shape.

*To compare against a released run.* Start from the matching shipped config
and change one key through an overlay with its own `tag`. The run id's hash
will differ, the directory name will say why, and `config_resolved.json` in
each directory gives the exact diff.
