# Reproducing the results

Three things can be reproduced from this repository, at three different
strengths: the dataset, byte for byte; the reported scores, by re-scoring the
released adapters; and the training itself, which should give the same curve
and the same scores but not every digit. The page gives the commands for
each and says what to expect.

> The code loads the base model by name, which resolves to whatever the Hub
> serves as `main` at the moment of the download. [The base
> model](#the-base-model) below records the exact revisions the released
> adapters were trained against, and how to pin them.

## Environment

| | |
|---|---|
| Python | 3.10 or newer (`scripts/setup.sh` prefers 3.11) |
| torch | 2.3 or newer, CUDA build |
| transformers / peft | `4.55.0` / `0.13.2`, pinned in `requirements.txt` to the versions that trained the released adapters |
| attention | FlashAttention-2 for the released runs; `sdpa` reproduces the scores, not the step times |
| versions behind the released runs | torch `2.8.0+cu128` for 0.6B and 8B, `2.5.1+cu124` for 4B; flash-attn `2.8.3` for all three |
| GPU | one 80 GB card for the shipped configs as they stand; the trainer is single-process and single-GPU, with no distributed mode |

`bash scripts/setup.sh` builds that environment; `SKIP_FA2=1` skips
FlashAttention-2, `CUDA_INDEX=cu121` picks another PyTorch index, and
`USE_SYSTEM_SITE=1` lets the environment reuse a CUDA torch that the machine
already has, as GPU-rental images usually do, building `.venv` on the
interpreter that carries it. That flag is a convenience, not a reproduction
setting: a different torch changes the bfloat16 arithmetic after the first
step, so a rerun meant to come as close as possible to a released run should
use the torch and flash-attn versions in the table. Then
`python -m sillok_ft.train --config configs/smoke.yaml` confirms that the
environment works.

## The base model

The configs name the base model, `model_name: Qwen/Qwen3-Embedding-4B`, and the
code passes that name to `AutoTokenizer.from_pretrained` and
`AutoModel.from_pretrained` unchanged, with no `revision` argument. A bare name
resolves to whatever the Hub serves as `main` when the download happens, so
nothing in a fresh checkout ties a reproduction to the weights the adapters
were trained on. Those weights are these revisions:

| Base model | Revision |
|---|---|
| `Qwen/Qwen3-Embedding-0.6B` | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` |
| `Qwen/Qwen3-Embedding-4B` | `5cf2132abc99cad020ac570b19d031efec650f2b` |
| `Qwen/Qwen3-Embedding-8B` | `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af` |

At the time of writing, `main` on all three repositories still points at these
commits, so a checkout that downloads the base models now gets the weights
behind the reported numbers. That is a statement about the upstream
repositories today, not a guarantee about tomorrow, and one command checks it:

```bash
python -c "from huggingface_hub import model_info; print(model_info('Qwen/Qwen3-Embedding-4B').sha)"
```

If that prints anything other than the revision in the table, pin the base
model before reproducing anything.

### Pinning without changing the code

`model_name` takes a local path as readily as a Hub id, and `--base` overrides
the base model for evaluation and for merging, so one downloaded snapshot pins
every entry point:

```bash
hf download Qwen/Qwen3-Embedding-4B --revision 5cf2132abc99cad020ac570b19d031efec650f2b --local-dir base/qwen3-4b
python -m sillok_ft.train --config configs/qwen3-4b.yaml --override model_name=base/qwen3-4b
python -m sillok_ft.evaluation --adapter <adapter dir> --base base/qwen3-4b --eval-dir data/eval/test33307
python -m sillok_ft.merge --adapter <adapter dir> --base base/qwen3-4b --out merged/qwen3-4b
```

`hf` is the command-line tool of `huggingface_hub`, which the requirements
install; `huggingface-cli download` is the same command under its older name.
One consequence to expect: `model_name` is part of the config hash, so training
against a local path lands in a different run directory from the one in section
3 while training on the same weights.

### Pinning in the code

Enforcing the revision on every load takes one keyword argument at the calls
that build a model. None of them pass it today:

| file | calls |
|---|---|
| `sillok_ft/modeling.py` | `AutoTokenizer.from_pretrained`, and `AutoModel.from_pretrained` inside `_load` |
| `sillok_ft/evaluation.py` | the tokenizer and model load that precede scoring |
| `sillok_ft/merge.py` | the tokenizer and base model load that precede the merge |

```python
REVISION = "5cf2132abc99cad020ac570b19d031efec650f2b"

tokenizer = AutoTokenizer.from_pretrained(model_name, revision=REVISION)
model = AutoModel.from_pretrained(model_name, revision=REVISION,
                                  torch_dtype=dtype, attn_implementation=attn_impl)
```

Reading the revision from the config instead of a constant keeps the three
sizes in one place: add a `base_revision` key to each config and pass
`cfg.get("base_revision")` at each call, where a missing key gives `None` and
`None` behaves exactly as the code behaves now. The released runs were produced
by the code as it stands, so this is an addition for whoever reproduces, not a
correction to what was run.

### Why a revision, and not a name

An upstream commit of 2025-06-06 made the tokenizer append an end-of-text token
to every input. Last-token pooling reads exactly that position, so a revision
from before that commit pools a different token and returns vectors that do not
match the adapter, with nothing raised and nothing printed
([method.md](method.md#encoding-contract) sets out the contract). The revisions
in the table are well after that change. The point is that such a mismatch is
silent, which is what makes a name a weaker reference than a hash.

## 1. The dataset

The derived dataset ships in the repository, gzip-compressed. The source XML
archive is not redistributed here. Unpacking gives the files the released
runs read; the first command unpacks the splits and the second cuts the
trainer's evaluation pool from the test split:

```bash
python -m gzip -d data/canonical/t2b10_seed20260526/*.jsonl.gz
python -m sillok_ft.build_dataset pool --src data/canonical/t2b10_seed20260526/test.jsonl --out-dir data/eval/retr20k_q3k --corpus-n 20000 --query-n 3000 --strict
```

```
data/canonical/t2b10_seed20260526/{train,dev,test}.jsonl
data/eval/retr20k_q3k/{corpus,queries}.jsonl
data/eval/retr20k_q3k/pool_meta.json
```

Download the official 2022-11-03 source archive from the [Korean Public Data
Portal](https://www.data.go.kr/data/15053647/fileData.do), verify the SHA-256
recorded in [../data/README.md](../data/README.md#rebuilding-the-dataset-from-the-source),
and unpack it. Rebuilding derives the same files from that archive, which is
the check that the shipped splits are what the code says they are:

```bash
shasum -a 256 /path/to/sillok-xml-20221103.zip
unzip -q /path/to/sillok-xml-20221103.zip -d /path/to/sillok-xml
python -m sillok_ft.build_dataset all --xml-dir /path/to/sillok-xml --out-dir data/rebuilt --strict
```

`--strict` fails unless every stage lands on the canonical counts, 381,701
extracted, 345,691 after the length filter, 333,077 after deduplication, and
each split's id sequence hashes to the recorded signature; the `pool` stage
fails unless its input is the released test split. A rebuild that passes has
written files byte for byte identical to the unpacked ones.
[../data/README.md](../data/README.md) records the counts, the signatures,
and the hashes of the source archive and every shipped and unpacked file. The
rebuild is the strongest reproduction in the repository: it needs no GPU,
takes a minute or two, and either matches or names the stage that did not.

## 2. The reported scores

The paper's test-set table scores each model on the whole held-out test
split: every one of the 33,307 test titles is a query, and the model ranks it
against all 33,307 test bodies. The `pool` stage of the dataset build writes
that pool from `test.jsonl`, and the evaluation command scores a released
adapter on it:

```bash
python -m sillok_ft.build_dataset pool --src data/canonical/t2b10_seed20260526/test.jsonl --out-dir data/eval/test33307 --strict
python -m sillok_ft.evaluation --adapter <released adapter dir> --eval-dir data/eval/test33307
```

`--strict` fails unless the 33,307 ids are the released test split. The
evaluation reads the base model from the adapter's own `adapter_config.json`;
its defaults of `--query-seq 64`, `--doc-seq 2048`, and `--dtype bfloat16` are
the paper's settings. It writes the result, rank vector included, to
`eval_pool.json` inside the adapter directory, or at `--out` (see
[run-outputs.md](run-outputs.md#eval_pooljson)). A
merged model is scored the same way with `--model <dir>` in place of
`--adapter`. Encoding 33,307 bodies at 2,048 tokens is most of the work: on
one H100 the pool took about ten minutes for 0.6B and thirty for 4B.

| Model | Variant | R@1 | R@5 | R@10 | MRR@10 | Median target rank |
|---|---|---|---|---|---|---|
| Qwen3-Embedding 0.6B | Base | 0.069 | 0.137 | 0.177 | 0.099 | 398 |
| Qwen3-Embedding 0.6B | Fine-tuned | 0.620 | 0.796 | 0.848 | 0.696 | 1 |
| Qwen3-Embedding 4B | Base | 0.225 | 0.363 | 0.425 | 0.284 | 24 |
| Qwen3-Embedding 4B | Fine-tuned | 0.762 | 0.892 | 0.924 | 0.818 | 1 |
| Qwen3-Embedding 8B | Base | 0.236 | 0.364 | 0.421 | 0.291 | 26 |
| Qwen3-Embedding 8B | Fine-tuned | 0.784 | 0.908 | 0.937 | 0.838 | 1 |

The values are the paper's Table 4. The Base rows score the frozen base model
under the same contract, which is the reference that fine-tuning is measured
against:

```bash
python -m sillok_ft.evaluation --model Qwen/Qwen3-Embedding-0.6B --eval-dir data/eval/test33307
```

The trainer's own end-of-run evaluation uses the smaller pool from section 1,
`data/eval/retr20k_q3k` (20,000 documents, 3,000 queries), which scores in a
fraction of the time. Its numbers are comparable across runs and model sizes,
but they are not the paper's numbers: recall rises as the pool shrinks, so
the same adapter scores higher on the 20,000-document pool than on the
33,307-document test split.

A reproduced score should agree with the table to the precision shown. A
disagreement beyond rounding is rarely the weights; it is the encoding
contract. Check, in order: that no instruction prefix was added, that pooling
is last-token, that the unit vectors are cast to fp32 before the similarity is
computed, and that `--doc-seq` is 2048.
[troubleshooting.md](troubleshooting.md#wrong-numbers) lists the ways each of
these goes wrong.

## 3. Training from scratch

```bash
python -m sillok_ft.train --config configs/qwen3-0.6b.yaml
python -m sillok_ft.train --config configs/qwen3-4b.yaml
python -m sillok_ft.train --config configs/qwen3-8b.yaml
```

The run id is a function of the config alone, so a rerun of a shipped config,
on any machine, lands in the same directory name:

| config | run directory |
|---|---|
| `configs/qwen3-0.6b.yaml` | `runs/qwen3-0.6b/qwen3-0.6b-prod-37c030f8/` |
| `configs/qwen3-4b.yaml` | `runs/qwen3-4b/qwen3-4b-prod-07dc5540/` |
| `configs/qwen3-8b.yaml` | `runs/qwen3-8b/qwen3-8b-prod-b7e449c0/` |
| `configs/smoke.yaml` | `runs/smoke/smoke-sample-7fce7ba5/` |

A different hash means the resolved config differs; `config_resolved.json`
says where. Each run takes 1,041 optimizer steps, with 52 of warmup, and
evaluates the validation slice every 100 steps (every 30 for 0.6B). On one NVIDIA
H100 PCIe (80 GB) with FlashAttention-2 the three runs took 3.4, 10.2, and
13.4 hours, 27.0 hours in total.

What to compare, and how closely:

| | expect |
|---|---|
| `data` in `metrics.json` | identical: `n_train` 266,462, `eff_batch` 256, `steps_per_epoch` 1,041, `train_steps` 1,041 |
| `param_stats.trainable_ratio` | identical for the same base model and PEFT version |
| the loss curve and `quality.dev_trajectory` | the same shape, flattening at the same place; individual points differ |
| `quality.final_pool` | close to the reported scores, not every digit |
| `timing`, `step_time`, `memory` | depend on the hardware; the figures above are for one H100 PCIe (80 GB) |

Seeding covers Python, NumPy, torch, and the shuffle order of the training
pairs, and the RNG state travels with the checkpoint across a resume. Seeding
does not control the arithmetic: attention kernels and reduction orders differ
between GPU architectures and between FlashAttention-2 and `sdpa`, so
bit-level identity across machines is not a goal, and a run that matches the
curve and the scores has reproduced the result.

Every run records its environment, so a mismatch can be traced: the resolved
config and its hash, the SHA-256 of each input file, the commit and dirty
flag of the code, the versions of torch, transformers, and peft, the GPU and
driver, and the attention backend used. All of it is in `run.json` and
`metrics.json` next to the weights ([run-outputs.md](run-outputs.md)).

## 4. Merging, and checking the merge

```bash
python -m sillok_ft.merge --run runs/qwen3-4b/qwen3-4b-prod-07dc5540 --strict
python -m sillok_ft.merge --adapter <released adapter dir> --out merged/qwen3-4b --strict
```

The merge encodes six probe texts before and after merging the adapter and
compares the vectors. In fp32 (`--dtype float32`) a correct merge gives a
minimum cosine of `1.000000` and a maximum absolute difference around `1e-6`;
in bfloat16 the cosine stays above `0.997`, the difference being the storage
rounding. `--strict` refuses to write weights that fail the check. The
numbers are kept in `merge_provenance.json`, so a merged model carries
evidence of the adapter it came from.

## 5. Scoring on other data

The evaluation is not tied to the two pools above. Any directory holding a
`corpus.jsonl` and a `queries.jsonl` in the format of
[../data/README.md](../data/README.md) can be passed as `--eval-dir`, and
`python -m sillok_ft.build_dataset pool` writes such a directory from any
`{id, title, body}` file, whole or cut with `--corpus-n` and `--query-n`, as
sections 1 and 2 do for the test split.
