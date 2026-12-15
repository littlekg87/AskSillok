# Released adapters

The fine-tuned adapters are distributed outside this repository. The source
XML archive is also obtained separately from its publisher through the Korean
Public Data Portal. Everything else a reproduction needs is either in the
repository, available as a public base model, or built by the code here: the
evaluation pools from the test split and a standalone merged model from an
adapter.

## Adapters

The three fine-tuned models of the paper are released as LoRA adapters, each
a directory of `adapter_config.json` and `adapter_model.safetensors` (PEFT
0.13.2 format). The adapter is what a run saves, and the merge step rebuilds
a standalone model from it. See [Siheon Lee’s Hugging Face collection](https://huggingface.co/collections/bde31/sillok-retrieval-6b1fa06fbd067548dbe32631) for the model repositories:
[0.6B](https://huggingface.co/bde31/sillok-retrieval-0.6B), [4B](https://huggingface.co/bde31/sillok-retrieval-4B) and [8B](https://huggingface.co/bde31/sillok-retrieval-8B).
The checksums below refer to the adapter files in the shared folder,
[sillok-retrieval-adapters](https://drive.google.com/drive/folders/1tmYYq6fDgNprIju0698l6VtkTGrI9gRr),
with one sub-folder per model:

| Model | Base model | LoRA adapter |
|---|---|---|
| 0.6B | `Qwen/Qwen3-Embedding-0.6B` | [sillok-retrieval-0.6B-adapter](https://drive.google.com/drive/folders/1Z_A-fQwuo89aGXpIHzlWAUdenvg_z5ma) (35 MB) |
| 4B | `Qwen/Qwen3-Embedding-4B` | [sillok-retrieval-4B-adapter](https://drive.google.com/drive/folders/1ulqqOUrqQ0cWVu4om5OkymG0cKV_WnwC) (90 MB) |
| 8B | `Qwen/Qwen3-Embedding-8B` | [sillok-retrieval-8B-adapter](https://drive.google.com/drive/folders/1uISTdoECFLmtlY-2ArleIB-pNhMaK0Ql) (117 MB) |

Each adapter was trained with the matching config in [configs/](../configs/),
unchanged, and its test-set scores are the ones in
[reproducing.md](reproducing.md#2-the-reported-scores). SHA-256 of the
released adapter files:

```
d7a66f5b6172fcb769e2cc3e04aa22d2b80a635102642f01b3687d38422c7c5b  sillok-retrieval-0.6B-adapter/adapter_config.json
53d32d31a158f4f08967659ac73cdb253b715ea858c4567734612302fc0d9049  sillok-retrieval-0.6B-adapter/adapter_model.safetensors
938fcd23a0114a26d3b3ecab8fa368fb6bcd8dc4551859f86852f70f0969a146  sillok-retrieval-4B-adapter/adapter_config.json
dd02897691b3b27c9be2371288412897d8db74f35b35971f3c705be840ab3a3d  sillok-retrieval-4B-adapter/adapter_model.safetensors
2a0061d6e44c0cda2ca628b5b395e2f4891522bad7585fd47873d3e3ccd9bcb6  sillok-retrieval-8B-adapter/adapter_config.json
8973c76fdf8e063300b0534040ddf266a2d800a429d110352ea9b5f0ead0c065  sillok-retrieval-8B-adapter/adapter_model.safetensors
```

The base model column above holds a name, and a name resolves to whatever the
Hub serves as `main`. The released adapters were trained against revision
`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` of the 0.6B base model,
`5cf2132abc99cad020ac570b19d031efec650f2b` of the 4B, and
`1d8ad4ca9b3dd8059ad90a75d4983776a23d44af` of the 8B.
[reproducing.md](reproducing.md#the-base-model) gives the ways to pin them, and
why an unpinned base model fails without saying so.

## Dataset

The derived dataset ships in this repository, gzip-compressed. The source XML
archive it was derived from is not redistributed here. The first command
unpacks the splits; the second writes the trainer's own evaluation pool from
the test split:

```bash
python -m gzip -d data/canonical/t2b10_seed20260526/*.jsonl.gz
python -m sillok_ft.build_dataset pool --src data/canonical/t2b10_seed20260526/test.jsonl --out-dir data/eval/retr20k_q3k --corpus-n 20000 --query-n 3000 --strict
```

The shipped configs then run unchanged. [../data/README.md](../data/README.md)
gives the schema, the derivation, the hash of every shipped file, and the
official source download and checksum needed to rebuild the splits under
`--strict`.

## Using a released adapter

The encoding contract is not the base model's default, and a stack that gets
it wrong returns wrong vectors without raising an error. Encode with no
instruction prefix and last-token pooling, L2-normalize the pooled vector, and
cast the unit vector to fp32 before comparing with cosine similarity. Queries
are truncated at 64 tokens and documents at 2,048. Load the base model, pinned
to the revision the adapter was trained on, apply the adapter with PEFT, and
encode with the function below, which is the trainer's own `encode` reduced to
its essentials.

```python
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer

base_id = "Qwen/Qwen3-Embedding-4B"
revision = "5cf2132abc99cad020ac570b19d031efec650f2b"      # the revision this adapter was trained on
tokenizer = AutoTokenizer.from_pretrained(base_id, revision=revision)
base = AutoModel.from_pretrained(base_id, revision=revision, torch_dtype=torch.bfloat16)
model = PeftModel.from_pretrained(base, "<adapter dir>").eval().cuda()


def embed(texts, max_length):
    batch = tokenizer(texts, padding=True, truncation=True,
                      max_length=max_length, return_tensors="pt").to(model.device)
    with torch.no_grad():
        hidden = model(**batch).last_hidden_state
    last = batch["attention_mask"].sum(-1) - 1                 # last non-padding token (right padding)
    pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), last]
    return F.normalize(pooled, dim=-1).float()                  # unit vectors, then fp32


queries = embed(["훈민정음을 창제하다"], max_length=64)                       # a modern Korean title
documents = embed(["○是月, 上親制諺文二十八字, 其字倣古篆, 分爲初中終聲, 合之然後乃成字, "
                   "凡干文字及本國俚語, 皆可得而書, 字雖簡要, 轉換無窮, 是謂訓民正音。"],
                  max_length=2048)                                          # its Classical Chinese body
scores = queries @ documents.T                                               # cosine similarity
```

A merged model, built as described below, loads with
`AutoModel.from_pretrained("<merged dir>")` in place of the base-plus-adapter
pair and encodes the same way. A merged directory carries no
sentence-transformers pooling configuration, and none should be declared for
it: that stack would fall back to mean pooling and its own default prompt and
return wrong vectors without reporting it.

## Building a merged model

Given an adapter directory, the merge is one command, checked as it runs:

```bash
python -m sillok_ft.merge --adapter <adapter dir> --out merged/my-model
```

The merge re-encodes a fixed set of probe texts with the adapted and the
merged model and, under `--strict`, refuses to save a result that disagrees.
[run-outputs.md](run-outputs.md#merged-models) describes the checks it runs
and the provenance it records; [reproducing.md](reproducing.md) gives the full
path from base model to reported number.
