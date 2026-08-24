# Troubleshooting

Messages the code prints, and behaviors that print nothing but surprise
people, each with its cause and fix. Grouped by where in the pipeline they
occur. Messages are quoted as the code emits them, with placeholders in angle
brackets.

## Installing

**`[setup] nvidia-smi not found; training will fall back to CPU and will be very slow`**
No NVIDIA driver is visible. Setup continues and builds a CPU environment,
which is enough for the tests and the dataset rebuild, not for training. The
smoke run does complete on a CPU, in minutes, with `--override dtype=float32`;
in `bfloat16`, the config's default for a GPU, a CPU can take longer than
ten minutes on the first step.

**`[setup] FlashAttention-2 install failed; the trainer will fall back to sdpa`**
The `flash-attn` wheel must match the installed torch ABI and sometimes has
to compile. Nothing is lost except speed; set `attn_impl: sdpa` in the config
or let the trainer fall back on its own. `SKIP_FA2=1 bash scripts/setup.sh`
skips the attempt.

**`[setup] flash-attn installed but does not import (wheel built against another torch?); the trainer will fall back to sdpa`**
`pip` accepted a wheel that was compiled against a different torch, which
shows only when the module is imported, typically as `undefined symbol`.
The trainer detects this at model load and falls back to `sdpa`. To use
FlashAttention-2 anyway, install the wheel that matches the installed torch
version and CUDA build, for example from the project's release page, and
confirm with `python -c "import flash_attn"`.

**`no suitable CUDA build of torch; installing from the cu124 index`**
The existing torch is missing, older than 2.3, or a CPU build. Setup installs
one from the PyTorch index named by `CUDA_INDEX`; pick `cu121` or another
index if the driver is older. A torch installed outside `.venv` is invisible
to it and triggers this download too; `USE_SYSTEM_SITE=1 bash scripts/setup.sh`
creates `.venv` with access to the machine's packages so that it is found.
The flag only acts when `.venv` is first created; delete `.venv` to rebuild.
A machine can hold several Python versions, and an environment sees only the
packages of the one it was built on, so the flag picks the interpreter that
carries a CUDA torch rather than the newest Python present. When none does,
setup says so and downloads torch as usual. `PYBIN=<path>` overrides the
choice, which is the way to pin a particular Python version.

**Model downloads fail outright with a message about `hf_transfer`.**
Some GPU-rental images set `HF_HUB_ENABLE_HF_TRANSFER=1`, and the hub then
refuses to download without the `hf_transfer` package. It is in
`requirements.txt` for that reason; reinstall the requirements, or unset the
variable.

## Loading the model

**`could not load <model>: this looks like a Hugging Face authentication or license-acceptance problem, not an attention backend problem. Set HF_TOKEN and accept the model license.`**
The hub refused the request. Set `HF_TOKEN` to a token of an account that has
accepted the model's terms. The trainer raises the error instead of falling
back to `sdpa` because the failure has nothing to do with attention.

**`[model] flash_attention_2 unavailable (<reason>); falling back to sdpa`**
The requested backend could not be initialized and the model was loaded with
`sdpa` instead. Usually the reason is a missing or mismatched `flash-attn`
wheel, and the run is fine. Read the reason anyway: the fallback catches every
non-authentication error at load time, so a dtype that FlashAttention-2
rejects (`float32`) or an out-of-memory error during the load lands here
too, and the second attempt will then fail on its own terms. The backend a
run used is recorded in `metrics.json` as `env.attn_impl_used`.

**`AttributeError: module 'torch' has no attribute '<name>'`**
`dtype` in the config is not a torch dtype name. Use `bfloat16`, `float16`,
or `float32`. Config validation does not check the key.

## Config

**`config is missing required keys: <keys>`**
A required key is absent. When an overlay config reports *many* missing keys,
the usual cause is a misspelled `_base:` (for example `base:`): an unknown
key is ignored, no base file is merged, and the overlay is used alone.

**`base config not found: <path>`**
`_base:` is resolved relative to the overlay's own directory, not the
working directory.

**`override must be key=value, got '<text>'`**
Each `--override` item needs an `=`; items are separated by commas.

**`lora_target must be a non-empty list of module names`, right after an `--override`.**
Overrides produce strings, and a list-valued key cannot be set from the
command line. Edit the config or write an overlay.

**An override seems to have no effect.**
A misspelled key (`lr_rate=1e-4`) creates a new string-valued key and leaves
the real one untouched; validation does not reject unknown keys. Check
`config_resolved.json` in the run directory, which shows what the trainer
used. Also: a boolean override accepts `1`, `true`, `yes`, `on` (any
case) and treats every other spelling as false.

**A learning rate written as `6e-5` is read as a string.**
YAML 1.1 needs a decimal point in the mantissa. The trainer coerces `lr`,
`tau`, `weight_decay`, `warmup_ratio`, and `grad_clip` to float on its own;
for any other numeric key write `6.0e-5`.

## Data

**`data file not found: <path>`**
A relative `data_dir` or `eval_dir` is resolved against the repository root,
not the working directory, and must hold `train.jsonl` and `dev.jsonl`, or
`corpus.jsonl` and `queries.jsonl`.

**`<file>:<line> is not valid JSON`** and **`<file> rows are missing required field(s) [...]; found [...]`**
The first names the offending line. The second checks the first row only, so
a file whose schema changes part-way through is not caught at load time.

**`[eval] dropped <n> queries whose gold document is absent from the corpus`**
Queries whose `gold_id` names no `id` in the corpus are excluded from the
score, which is reported over the rest. A large count means `corpus.jsonl`
and `queries.jsonl` come from different pools. If every query is dropped the
run stops with `no evaluation query has its gold document in the corpus`.

## Training

**`CUDA out of memory`**
The trainer does not handle it; the run dies and `run.json` keeps
`status: running`. The shipped configs fit one 80 GB card as they are. On a smaller card, change
the config in the order given in
[configuration.md](configuration.md#changing-things-with-intent): gradient
checkpointing first, document length second, micro-batch last, because the
micro-batch is the negative pool.

**The run resumed when a fresh run was wanted, or vice versa.**
The run directory is named after a hash of the config, and `resume: auto`
continues from whatever checkpoint that directory holds. `experiment`,
`tag`, `save_every`, `resume`, `kind`, and `out_dir` are outside the hash;
everything else, `seed` included, is inside. To start over beside an existing
run, give it a new `tag`, which moves the directory without changing the
hash. `resume: never` starts at step 1 regardless, and over an existing
directory it truncates `train_log.jsonl` and rewrites snapshots in place, so
prefer a new `tag` to `never` ([configuration.md](configuration.md#run-identity)).

**`[resume] checkpoint unreadable, starting from scratch: <reason>`**
The checkpoint exists but could not be restored, typically after a crash
mid-write or a PEFT version change. The run restarts at step 1 and the log
starts over. The state file is written atomically but the adapter weights
beside it are overwritten in place, so a crash in the middle of a save can
leave the two inconsistent; the permanent snapshots under `adapters/step_*`
are untouched either way.

**`run.json` says `status: running` but no process is running.**
The run crashed or was killed; `running` and `ok` are the only two statuses
([run-outputs.md](run-outputs.md#runjson)). The tail of the console log says
why; rerunning the same command resumes from the last checkpoint.

**`[ckpt <step>] save failed, continuing: <reason>`** and **`[save] adapter save failed: <reason>`**
Disk full or permissions, almost always. Neither stops training, and a run
can therefore finish with `status: ok` and no final adapter: check
`adapter_saved` in `metrics.json` before assuming the weights exist.

**The loss sits near 2.77 and `grad_norm` is near zero.**
`ln(16) = 2.77` is the loss of a model that scores all sixteen candidates
alike; a run that starts there and does not move is not delivering gradient
to the adapter. With gradient checkpointing, that happens when the embedding
output does not require grad; the trainer enables that itself, so the usual
cause is a PEFT or transformers version far from the pinned ones.

**Validation scores during training are higher than the final score.**
They should be. The validation slice ranks 500 titles against 500 bodies; the
final evaluation ranks 3,000 queries against 20,000 documents; and the
paper's test-set scores rank 33,307 queries against 33,307 documents. Recall
falls as the pool grows. The curve's shape is the information, not its level
([method.md](method.md#evaluation)).

**`[plots] skipped: <reason>`**
Matplotlib is missing or failed to import. The run is complete; draw the
curves later with `python -m sillok_ft.plots --run <dir>` once it is
installed.

## Wrong numbers

A released adapter, or a merged model, that scores well below the reported
figure almost always has an encoding mismatch rather than a weights problem.
None of the following raises an error:

| if the stack... | the effect |
|---|---|
| adds an instruction prefix to queries | the base model's general-purpose recipe; these adapters were trained without one |
| applies mean pooling | the adapters were trained with last-token pooling; the two vectors are unrelated |
| loads through sentence-transformers | a merged directory carries no pooling configuration, so that stack falls back to mean pooling and its own prompt |
| pads on the left | last-token pooling indexes `attention_mask.sum(-1) - 1`, which is the last real token only under right padding, the tokenizer's default for this model; a stack that sets `padding_side="left"` pools a padding position for every shorter sequence in a batch |
| computes similarities in bfloat16 | scores are rounded to about three significant digits, 0.4 logits at the training temperature; the contract casts the unit vectors to fp32 first ([method.md](method.md#encoding-contract)) |
| truncates documents short of 2048 tokens | the reported numbers use `--doc-seq 2048` |
| loads an unpinned base model | a bare model name resolves to the Hub's current `main`, and an upstream change moves the vectors under a fixed adapter; [reproducing.md](reproducing.md#the-base-model) records the revisions the released adapters were trained against |

[models.md](models.md) has a reference implementation of the contract in
twenty lines.

## Evaluation and merge

**`--which best needs adapters/manifest.json`**
The manifest is written when a run completes. For an interrupted run,
rebuild it: `python -c "from sillok_ft.checkpointing import build_manifest; build_manifest('runs/<experiment>/<run_id>', write=True)"`.

**`no snapshot in the manifest carries 'dev_R@1'`**
No validation evaluation landed at or before any snapshot, usually because
`eval_every` was `0`. Pick by `step:<N>` instead.

**`[error] <dir> has no adapter_config.json`** and **`[error] <dir>/adapter_model.safetensors not found`**
The path is not an adapter directory, or `--which` named a snapshot that was
never written. The final step is never a snapshot; it is `adapter/`, which
is `--which final`.

**`<dir>/adapter_config.json has no base_model_name_or_path; pass --base explicitly.`**
The adapter was saved without a base model reference. Pass `--base
Qwen/Qwen3-Embedding-<size>`.

**`[verify] cos_min=<x> cos_mean=<y> max|delta|=<z> passed=False`**
The merged weights do not reproduce the adapter's embeddings within
tolerance (`0.9999` in fp32, `0.997` otherwise). Without `--strict` the
weights are written anyway and the failure is recorded in
`merge_provenance.json`; do not ship them. Check the `peft` version against
the pin in `requirements.txt` and the `--dtype`; merging in `float32` and
casting afterwards removes the dtype as a variable. With `--strict` the
message is `merge verification failed: cos_min=<x> < <threshold>. Nothing was saved (--strict).`

## Unpacking and rebuilding the dataset

**`shasum -a 256 -c data/SHA256SUMS` reports `FAILED`**, or `python -m gzip -d` reports `Not a gzipped file`.
A shipped dataset archive was truncated or altered on its way to the machine: an
interrupted download, a checkout that converted line endings, or a copy that
skipped the large files. The archives are plain binary files and
`.gitattributes` marks them `binary`; fetch the file again and check it
against `data/SHA256SUMS`.

**`[build_dataset] FAIL  extracted rows: got <n>, canonical is 381701`**
The XML is not the 2022-11-03 release, or the archive was only partly
unpacked. The official archive has the checksums that `data/README.md`
records and holds 673 XML files and one DTD; download it from the linked
Public Data Portal page and point `--xml-dir` at the directory where it was
unpacked.

**`[build_dataset] parse failure, file skipped: <file>: <reason>`**
One XML file could not be parsed and was skipped; the extracted count will
then miss the canonical value. Re-download that file.

**`--strict` reports nothing for a stage.**
The canonical checks run only at canonical settings: the shipped length
minimums, seed, and split ratio, on an input of canonical size. With other
settings there is no canonical value to compare against, so the stage runs
without a check rather than failing a check that does not apply.

**`[build_dataset] no *.xml under <dir>`** and **`[build_dataset] ratio must be three floats summing to 1.0, got <ratio>`**
Point `--xml-dir` at the directory that holds the files themselves, and
write `--ratio 0.8,0.1,0.1`.
