# Getting started

A walk through the pipeline on one machine: install, confirm the environment
on the sample corpus, unpack the dataset, train an adapter, then merge, score,
and plot what the run produced. Every command runs from the repository folder.
The page is about getting each step to run; the commands that reproduce the
paper's numbers, with the values a rerun should match, are in
[reproducing.md](reproducing.md).

## Install

```bash
git clone <repository-url>
cd <path-to-this-folder>
bash scripts/setup.sh
```

The folder is self-contained: the code and the scripts resolve every path
relative to the folder itself, so the folder works under any name and at any
depth in a repository. The setup script creates `.venv`, installs a CUDA build
of PyTorch if the machine does not already have one, then installs
`requirements.txt` and, optionally, FlashAttention-2. The environment is
isolated, so a torch installed outside it does not count; on a machine that
already has one, `USE_SYSTEM_SITE=1 bash scripts/setup.sh` creates `.venv`
with access to the machine's packages and skips the download, while the
pinned versions in `requirements.txt` are still installed inside and take
precedence. Such an environment only sees the packages of the interpreter it
was built on, so that flag also makes setup build `.venv` on whichever
interpreter carries a CUDA torch; `PYBIN=<path> bash scripts/setup.sh` names
one directly. The comments at the top of
[../requirements.txt](../requirements.txt) describe the manual equivalent.

FlashAttention-2 is optional. Without it, set `attn_impl: sdpa` in the config;
the trainer also falls back to `sdpa` on its own if the requested backend cannot
be initialized.

The tests take seconds and need no GPU, no model download, and no dataset;
the README's [Tests](../README.md#tests) section says what they cover:

```bash
python -m tests.test_pipeline
python -m tests.test_build_dataset
```

## Check the environment first

```bash
python -m sillok_ft.train --config configs/smoke.yaml
```

The smoke config trains an adapter with the full training loop for six steps
against the sample corpus in [../data/sample/](../data/sample/), then evaluates,
saves, and plots. Its scores carry no meaning, but the run confirms that the
model downloads, the loss decreases, snapshots are written, and evaluation
completes. A setup that fails here fails within minutes rather than hours into a
GPU run.

## Unpack the dataset

The shipped configs read the training and validation sets from
`data/canonical/t2b10_seed20260526/` and evaluate on the pool in
`data/eval/retr20k_q3k/`. The splits ship in that directory, gzip-compressed;
the first command unpacks them and the second cuts the pool from the test
split, in seconds and without a GPU:

```bash
python -m gzip -d data/canonical/t2b10_seed20260526/*.jsonl.gz
python -m sillok_ft.build_dataset pool --src data/canonical/t2b10_seed20260526/test.jsonl --out-dir data/eval/retr20k_q3k --corpus-n 20000 --query-n 3000 --strict
```

[../data/README.md](../data/README.md#unpacking-the-dataset) lists the hash
every unpacked file should have. The source XML archive is not redistributed
in this repository. [Rebuilding the dataset from the source](../data/README.md#rebuilding-the-dataset-from-the-source)
links to the official download, records its checksum, and derives the same
files from it with `--strict` checks at every stage. This is how a reader
confirms that the shipped splits are what the code says they are.

## Train

```bash
python -m sillok_ft.train --config configs/qwen3-4b.yaml
```

Configs are flat YAML and self-contained; the three shipped configs carry the
values used for the released adapters. Any key can be changed from the command
line without editing a file, and an overlay config may name a sibling with
`_base:` and change only the keys it needs:

```bash
python -m sillok_ft.train --config configs/qwen3-4b.yaml --override lr=3e-5,epochs=1.0
```

Detach long runs from the terminal; the 8B run takes 13.4 hours:

```bash
nohup bash scripts/train.sh configs/qwen3-8b.yaml > train.log 2>&1 &
```

The wrapper runs the same trainer with the environment a detached job needs:
it activates `.venv`, resolves paths against the repository folder so that the
command works from any directory, and leaves stdout unbuffered so that a
redirected log fills in as the run goes. A second argument becomes
`--override`, so
`bash scripts/train.sh configs/qwen3-4b.yaml "lr=3e-5,epochs=1.0"`
is the wrapped form of the command above. The header of each file in
[../scripts/](../scripts/) lists its arguments and the environment variables
it reads, as `--help` does for the Python entry points.

If a run stops, start it again with the same command: the trainer writes a
resumable checkpoint every `save_every` steps, and the restarted run continues
from it. Each run writes to `runs/<experiment>/<run_id>/`, where the run id
includes a hash of the resolved config, so an identical config resumes and a
changed one starts a new directory; two runs never overwrite each other.
[configuration.md](configuration.md) describes every key and the run identity,
and [troubleshooting.md](troubleshooting.md) takes ten minutes to read and
precedes a ten-hour run well.

## After training

```bash
# merge the adapter into the base model, then verify the result
python -m sillok_ft.merge --run runs/qwen3-4b/<run_id>

# score an adapter against any corpus
python -m sillok_ft.evaluation --run runs/qwen3-4b/<run_id> --eval-dir data/eval/retr20k_q3k

# redraw the training curves
python -m sillok_ft.plots --run runs/qwen3-4b/<run_id>
```

Each command takes `--help`, which lists options these examples do not use:
the device and dtype to run on, the attention implementation, the size of the
pool to score, and the verification threshold the merge accepts.

The merge re-encodes a fixed set of probe texts with the adapted and the merged
model and, under `--strict`, refuses to save a result that disagrees. The
evaluation stores the target rank of every query, so Recall@k (R@k), MRR@k, and
the median target rank for any k follow from the stored ranks without
re-encoding the corpus. [run-outputs.md](run-outputs.md) lists what each tool
writes and the schema of every file in a run directory, and
[reproducing.md](reproducing.md#3-training-from-scratch) says which of those
numbers a rerun of a shipped config should match, and how closely.
