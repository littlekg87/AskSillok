# Archive-specific retrieval fine-tuning for the Sillok

[English](#english) | [한국어](#korean)

---

<a id="english"></a>

## English

[한국어로 이동](#korean)

Fine-tuning code for the retrieval models described in the accompanying paper,
*Fine-Tuned Embeddings in Historical RAG: Benchmark Performance and Expert
Evaluation on the Veritable Records of the Chosŏn Dynasty*. The paper calls the
archive the Sillok (Chosŏn wangjo sillok, 朝鮮王朝實錄; Chosŏn is also romanized
as Joseon), and so does the code. Each Sillok entry is a dated unit of metadata,
an editorial title in modern Korean, and a body in Classical Chinese. The
retrieval task is cross-lingual and asymmetric: the short modern Korean title of
an entry is the query, and the longer Classical Chinese body of the same entry
is the document.

Treating the title as the query and the body as its paired document turns the
Sillok's own structure into retrieval data: the archive supplies the correct
document for every training example. The trainer fits a LoRA adapter on a frozen
`Qwen3-Embedding` encoder with an InfoNCE contrastive objective over in-batch
negatives, so the fine-tuned model places a title and its body near each other
in the shared embedding space. The repository holds the code and the dataset
behind the paper's description of the data and the training.

> The release is anonymized for peer review. Author, affiliation, and citation
> details are withheld, and the fine-tuned adapters are available from an
> anonymous shared folder ([docs/models.md](docs/models.md)).

### What is in the repository

The repository contains the fine-tuning pipeline and the dataset build: the
configs, the trainer, checkpointing, training curves, the adapter-to-base merge
step, and the pipeline that derives the title–body pairs from the published
source XML. The retrieval application and the expert-evaluation analysis behind
the paper's figures are not part of this folder. The derived dataset ships in
the repository, compressed. The source XML archive is not redistributed here;
it is available from the [Korean Public Data Portal](https://www.data.go.kr/data/15053647/fileData.do),
and the code rebuilds the shipped splits from the official 2022-11-03 archive
byte for byte ([data/README.md](data/README.md)). The fine-tuned adapters are
distributed separately ([docs/models.md](docs/models.md)).

```
sillok_ft/
├── build_dataset.py   source XML to the splits and the evaluation pools (corpus + queries)
├── config.py          config loading, validation, run identity
├── data.py            JSONL loading, the shuffled epoch iterator
├── modeling.py        base model + LoRA, encoding, InfoNCE
├── evaluation.py      validation-slice trajectory and fixed-pool evaluation, and its CLI
├── checkpointing.py   snapshots, resumable checkpoints, adapter manifest
├── provenance.py      environment, git, and dataset fingerprints
├── plots.py           training curves
├── train.py           the training entry point
└── merge.py           adapter-to-base merge
configs/               one config per model size, plus the smoke config
scripts/               environment setup and a training wrapper
data/canonical/        the train/dev/test splits, gzip-compressed (219 MB unpacked)
data/sample/           a small sample corpus, enough to exercise the pipeline
docs/                  the topic pages listed below
tests/                 CPU regression tests
```

Five modules are command-line entry points; the others are the library they
share. Every one of them lists its full set of options with `--help`, including
the ones the pages below leave out. Three answer `--help` on a fresh checkout
with nothing installed; the two marked below import a package first, and
`scripts/setup.sh` installs both.

| | |
|---|---|
| `python -m sillok_ft.train` | train from a config, and resume an interrupted run (`--help` needs PyYAML) |
| `python -m sillok_ft.evaluation` | score a run, an adapter, or a merged model against a pool |
| `python -m sillok_ft.merge` | fold an adapter into the base weights, and verify the result |
| `python -m sillok_ft.plots` | redraw the curves of a finished or a running job (`--help` needs matplotlib) |
| `python -m sillok_ft.build_dataset` | rebuild the splits and the evaluation pools from the source XML |

### Training configuration

The table repeats Table 2 of the paper, which lists the configuration in the
terms the code uses. The three shipped configs under [configs/](configs/) carry
the same values.

| Setting | Value |
|---|---|
| Base model | `Qwen/Qwen3-Embedding-0.6B`, `-4B`, `-8B` (frozen) |
| Objective | InfoNCE contrastive, in-batch negatives |
| Similarity | cosine (last-token pooling, L2-normalized) |
| Temperature τ | 0.02 |
| Fine-tuning method | rsLoRA |
| Rank r / lora_alpha | 32 / 64 |
| Adapter modules | `q/k/v/o_proj` (attention) |
| Query prefix | none |
| Sequence length (query / body) | 64 / 1,024 tokens (2,048 at retrieval) |
| Learning rate | 6.0e-5 |
| Effective batch size | 256 |
| Training length | 1 epoch (1,041 steps) |
| Hardware | one NVIDIA H100 PCIe (80 GB) |
| Training time (0.6B / 4B / 8B) | 3.4 / 10.2 / 13.4 hours |

Pilot runs on the 0.6B model fixed these values, and the 4B and 8B runs use the
same values, so differences between the released models follow from model size
rather than from training. [docs/method.md](docs/method.md) explains each
setting. Two settings have consequences that the table does not show. The
effective batch of 256 is a micro-batch of 16 accumulated over 16 steps, and the
micro-batch, not the effective batch, sets the number of in-batch negatives: 15
per query. The encoding contract (no instruction prefix, last-token pooling, L2
normalization) differs from the base model's default, so an adapter loaded
through a stack that adds an instruction prefix or applies mean pooling returns
wrong vectors without raising an error.

### Results

The table repeats Table 4 of the paper. Each model is scored on the whole
held-out test split: every one of the 33,307 test titles is a query, ranked
against all 33,307 test bodies at the retrieval document length of 2,048
tokens. The Base rows score the frozen base model under the same encoding
contract, which is the reference that fine-tuning is measured against.

| Model | Variant | R@1 | R@5 | R@10 | MRR@10 | Median target rank |
|---|---|---|---|---|---|---|
| Qwen3-Embedding 0.6B | Base | 0.069 | 0.137 | 0.177 | 0.099 | 398 |
| Qwen3-Embedding 0.6B | Fine-tuned | 0.620 | 0.796 | 0.848 | 0.696 | 1 |
| Qwen3-Embedding 4B | Base | 0.225 | 0.363 | 0.425 | 0.284 | 24 |
| Qwen3-Embedding 4B | Fine-tuned | 0.762 | 0.892 | 0.924 | 0.818 | 1 |
| Qwen3-Embedding 8B | Base | 0.236 | 0.364 | 0.421 | 0.291 | 26 |
| Qwen3-Embedding 8B | Fine-tuned | 0.784 | 0.908 | 0.937 | 0.838 | 1 |

[docs/reproducing.md](docs/reproducing.md) gives the commands behind the
table: unpacking the dataset and rebuilding it from the separately downloaded
official source archive byte for byte, scoring a released adapter on the test
split, and retraining from the shipped configs, with what a rerun should and
should not match.

### Released adapters

The three fine-tuned models are released as LoRA adapters (35, 90, and 117 MB)
on the frozen `Qwen3-Embedding` base models, from an anonymous shared folder
while the paper is under review. [docs/models.md](docs/models.md) has the
links, the SHA-256 of every released file, the encoding contract as twenty
lines of code, and the merge command that rebuilds a standalone model from an
adapter.

An adapter is only as reproducible as the base model under it, and the code
loads that base model by name, which resolves to whatever the Hub serves as
`main`. [docs/reproducing.md](docs/reproducing.md#the-base-model) records the
exact revisions the released adapters were trained against, and how to pin
them.

### Quick start

```bash
bash scripts/setup.sh                                     # .venv, PyTorch, requirements
python -m sillok_ft.train --config configs/smoke.yaml     # six steps on the sample corpus
python -m sillok_ft.train --config configs/qwen3-4b.yaml  # the paper's 4B run, 10.2 hours
```

The smoke run finishes within minutes and needs no dataset. The third command
reads the dataset, which ships compressed; [data/README.md](data/README.md)
unpacks it in two commands.
[docs/getting-started.md](docs/getting-started.md) walks through install, the
smoke test, the dataset, training, and the merge, evaluation, and plotting
steps that follow a run.

### Documentation

One topic per page under [docs/](docs/), in plain Markdown.

| | |
|---|---|
| [docs/getting-started.md](docs/getting-started.md) | install, the smoke test, training, and what to do with a finished run |
| [docs/method.md](docs/method.md) | what is trained, every setting, and why |
| [docs/configuration.md](docs/configuration.md) | every config key, overrides, and run identity |
| [docs/run-outputs.md](docs/run-outputs.md) | the files a run writes and their schemas |
| [docs/reproducing.md](docs/reproducing.md) | the commands behind each released adapter and reported number |
| [docs/troubleshooting.md](docs/troubleshooting.md) | error messages and unexpected behaviors, with fixes |
| [docs/models.md](docs/models.md) | the released adapters, how to encode with them, and how to build a merged model |
| [data/README.md](data/README.md) | data format, the dataset's derivation, unpacking it, and rebuilding it from the separately downloaded official source |

Reading order by purpose. To check the paper's claims: method, data/README,
then reproducing. To run the pipeline: getting-started, then run-outputs, with
troubleshooting before a long run. To adapt the trainer to other data:
data/README for the input format, configuration for every key, then the
[encoding contract](docs/method.md#encoding-contract) that any consumer of
the resulting model must follow. To use a released adapter: models, then
[Wrong numbers](docs/troubleshooting.md#wrong-numbers) in troubleshooting for
the ways it breaks.

### Tests

```bash
python -m tests.test_pipeline
python -m tests.test_build_dataset
```

The tests need no GPU, no model download, and no dataset. The first file covers
config resolution and validation, run identity, dataset validation, the adapter
manifest, adapter selection for merging, metric recomputation from stored
ranks, and where the evaluation tool writes its result, and it checks that
every shipped config still loads and validates. The
second pins the dataset build, down to the order of the seeded shuffle, so a
Python release that changed `random.shuffle` would fail here rather than
rebuild a different dataset.

### License and attribution

Code in this repository is released under the Apache License 2.0; see
[LICENSE](LICENSE) and [NOTICE](NOTICE).

The underlying text comes from the *Veritable Records of the Chosŏn Dynasty*,
published by the National Institute of Korean History and distributed through
the Public Data Portal (dataset 15053647), which lists the dataset under a "no
restrictions" license. Rights to the original text rest with the provider;
check the portal's current terms before redistributing the text or anything
derived from it. The `Qwen3-Embedding` base models carry their publisher's
Apache License 2.0.

[Back to the top](#archive-specific-retrieval-fine-tuning-for-the-sillok) |
[한국어로 이동](#korean)

---

<a id="korean"></a>

## 한국어

[Go to English](#english)

이 폴더는 동봉 논문 *Fine-Tuned Embeddings in Historical RAG: Benchmark
Performance and Expert Evaluation on the Veritable Records of the Chosŏn
Dynasty*에서 설명한 검색 모델의 파인튜닝 코드를 제공합니다. 논문과 코드는
조선왕조실록(朝鮮王朝實錄; Chosŏn은 Joseon으로도 표기)을 Sillok이라고
부릅니다. 실록의 각 기사는 날짜 관련 metadata, 현대 한국어로 작성된 편집
제목, 한문 본문으로 이루어집니다. 검색 과제는 언어와 길이가 비대칭입니다.
짧은 현대 한국어 제목을 query로 사용하고, 같은 기사의 더 긴 한문 본문을
document로 사용합니다.

제목을 query, 본문을 그에 대응하는 document로 보면 실록 자체의 구조를 검색
학습 데이터로 바꿀 수 있습니다. 각 학습 예제의 정답 document가 archive 안에
이미 존재하기 때문입니다. Trainer는 동결된 `Qwen3-Embedding` encoder 위에
LoRA adapter를 학습하며, batch 내부 negative를 사용하는 InfoNCE 대조 학습
목적함수를 적용합니다. 그 결과 파인튜닝 모델은 제목과 대응 본문을 공통
embedding 공간에서 가깝게 배치하도록 학습됩니다. 이 폴더에는 논문의 데이터
구성과 학습 방법을 뒷받침하는 코드와 데이터셋이 들어 있습니다.

> 이 공개본은 익명 심사를 위해 저자, 소속 및 인용 정보를 제외했습니다.
> 파인튜닝 adapter는 익명 공유 폴더에서 별도로 제공합니다
> ([docs/models.md](docs/models.md)).

### 저장소에 포함된 항목

이 폴더에는 파인튜닝 pipeline과 데이터셋 구축 과정이 들어 있습니다. Config,
trainer, checkpointing, 학습 curve, adapter와 base weight의 merge 단계, 공개
원천 XML에서 제목–본문 pair를 만드는 pipeline을 포함합니다. 논문 figure의
기반이 되는 검색 application과 전문가 평가 분석은 이 폴더의 범위가 아닙니다.
가공 데이터셋은 압축하여 포함하지만 원천 XML archive는 재배포하지 않습니다.
원천 자료는 [공공데이터포털](https://www.data.go.kr/data/15053647/fileData.do)에서
받을 수 있으며, 코드는 공식 2022-11-03 archive로부터 공개 split을 byte
단위까지 동일하게 재구축합니다([data/README.md](data/README.md)). 파인튜닝
adapter는 별도로 배포합니다([docs/models.md](docs/models.md)).

```
sillok_ft/
├── build_dataset.py   원천 XML에서 split과 평가 pool(corpus + query) 생성
├── config.py          config 로딩, 검증 및 run identity
├── data.py            JSONL 로딩 및 shuffle된 epoch iterator
├── modeling.py        base model + LoRA, encoding, InfoNCE
├── evaluation.py      validation slice 추이와 고정 pool 평가 및 CLI
├── checkpointing.py   snapshot, 재개 가능한 checkpoint, adapter manifest
├── provenance.py      실행 환경, Git 및 데이터셋 fingerprint
├── plots.py           학습 curve
├── train.py           학습 진입점
└── merge.py           adapter와 base model merge
configs/               모델 크기별 config와 smoke config
scripts/               환경 설정 및 학습 wrapper
data/canonical/        gzip 압축 train/dev/test split(압축 해제 시 219 MB)
data/sample/           pipeline 실행 확인용 소규모 sample corpus
docs/                  아래에 설명한 주제별 문서
tests/                 CPU regression test
```

다섯 모듈은 command-line 진입점이고 나머지는 이들이 공유하는 library입니다.
각 진입점은 `--help`로 전체 option을 보여줍니다. 새 checkout에서 package를
설치하지 않아도 세 모듈의 도움말을 확인할 수 있습니다. 아래에서 별도로 표시한
두 모듈은 먼저 package를 import하며, `scripts/setup.sh`가 필요한 package를
설치합니다.

| 명령 | 역할 |
|---|---|
| `python -m sillok_ft.train` | config로 학습하고 중단된 run을 재개합니다(`--help`에 PyYAML 필요). |
| `python -m sillok_ft.evaluation` | run, adapter 또는 merged model을 pool에 대해 평가합니다. |
| `python -m sillok_ft.merge` | adapter를 base weight에 합치고 결과를 검증합니다. |
| `python -m sillok_ft.plots` | 완료되었거나 실행 중인 job의 curve를 다시 그립니다(`--help`에 matplotlib 필요). |
| `python -m sillok_ft.build_dataset` | 원천 XML에서 split과 평가 pool을 재구축합니다. |

### 학습 설정

다음 표는 코드에서 사용하는 용어로 논문 Table 2의 설정을 옮긴 것입니다.
[configs/](configs/)에 포함된 세 config가 같은 값을 사용합니다.

| 설정 | 값 |
|---|---|
| Base model | `Qwen/Qwen3-Embedding-0.6B`, `-4B`, `-8B`(동결) |
| 목적함수 | InfoNCE 대조 학습, batch 내부 negative |
| 유사도 | cosine(last-token pooling, L2 정규화) |
| Temperature τ | 0.02 |
| 파인튜닝 방법 | rsLoRA |
| Rank r / lora_alpha | 32 / 64 |
| Adapter module | `q/k/v/o_proj`(attention) |
| Query prefix | 없음 |
| Sequence 길이(query / body) | 64 / 1,024 token(검색 시 2,048) |
| Learning rate | 6.0e-5 |
| Effective batch size | 256 |
| 학습 길이 | 1 epoch(1,041 step) |
| Hardware | NVIDIA H100 PCIe 80 GB 1장 |
| 학습 시간(0.6B / 4B / 8B) | 3.4 / 10.2 / 13.4시간 |

0.6B 모델의 pilot run으로 위 값을 확정했고 4B와 8B에도 같은 값을
사용했습니다. 따라서 공개 모델 사이의 차이는 학습 설정이 아니라 모델 크기에서
비롯됩니다. 각 설정은 [docs/method.md](docs/method.md)에 설명되어 있습니다.
표에 드러나지 않는 두 가지 중요한 점이 있습니다. Effective batch 256은
micro-batch 16을 16 step 누적한 값이며, query당 batch 내부 negative 수는
effective batch가 아니라 micro-batch에 의해 15개로 결정됩니다. 또한 encoding
contract는 instruction prefix 없음, last-token pooling, L2 정규화입니다. 이는
base model 기본값과 다르므로 instruction prefix를 추가하거나 mean pooling을
적용하는 stack에서 adapter를 불러오면 오류 없이 잘못된 vector가 생성됩니다.

### 결과

다음 표는 논문 Table 4를 옮긴 것입니다. 각 모델은 전체 held-out test split에서
평가합니다. Test 제목 33,307개 각각을 query로 사용하고, document 길이
2,048 token으로 encoding한 test 본문 33,307개 전체에서 순위를 계산합니다.
Base 행도 동일한 encoding contract로 동결 base model을 평가하며, 이를
파인튜닝 효과를 측정하는 기준으로 사용합니다.

| 모델 | 형태 | R@1 | R@5 | R@10 | MRR@10 | 정답 순위 중앙값 |
|---|---|---|---|---|---|---|
| Qwen3-Embedding 0.6B | Base | 0.069 | 0.137 | 0.177 | 0.099 | 398 |
| Qwen3-Embedding 0.6B | Fine-tuned | 0.620 | 0.796 | 0.848 | 0.696 | 1 |
| Qwen3-Embedding 4B | Base | 0.225 | 0.363 | 0.425 | 0.284 | 24 |
| Qwen3-Embedding 4B | Fine-tuned | 0.762 | 0.892 | 0.924 | 0.818 | 1 |
| Qwen3-Embedding 8B | Base | 0.236 | 0.364 | 0.421 | 0.291 | 26 |
| Qwen3-Embedding 8B | Fine-tuned | 0.784 | 0.908 | 0.937 | 0.838 | 1 |

[docs/reproducing.md](docs/reproducing.md)는 별도로 내려받은 공식 원천 archive에서
데이터셋을 byte 단위까지 동일하게 재구축하고, 공개 adapter를 test split에서
평가하며, 포함된 config로 다시 학습하는 명령을 제공합니다. 또한 재실행에서
일치해야 하는 항목과 일치하지 않을 수 있는 항목을 구분합니다.

### 공개 adapter

파인튜닝한 세 모델은 동결된 `Qwen3-Embedding` base model 위의 LoRA
adapter(35, 90, 117 MB)로 공개합니다. 논문 익명 심사 기간에는 익명 공유
폴더에서 제공합니다. [docs/models.md](docs/models.md)에는 다운로드 링크,
공개 파일별 SHA-256, 20줄 분량의 encoding contract 예제와 adapter를 독립
모델로 만드는 merge 명령이 있습니다.

Adapter 재현성은 그 기반이 되는 base model revision에 좌우됩니다. 코드는
base model 이름을 사용하며, 이름은 Hub의 현재 `main`으로 해석됩니다.
[docs/reproducing.md](docs/reproducing.md#the-base-model)는 공개 adapter 학습에
사용한 정확한 revision과 이를 고정하는 방법을 기록합니다.

### 빠른 시작

```bash
bash scripts/setup.sh                                     # .venv, PyTorch, requirements
python -m sillok_ft.train --config configs/smoke.yaml     # sample corpus로 6 step 실행
python -m sillok_ft.train --config configs/qwen3-4b.yaml  # 논문의 4B run, 10.2시간
```

Smoke run은 몇 분 안에 끝나며 전체 데이터셋이 필요하지 않습니다. 세 번째
명령은 압축하여 제공하는 데이터셋을 읽습니다. 압축 해제 명령은
[data/README.md](data/README.md)에 있습니다.
[docs/getting-started.md](docs/getting-started.md)는 설치, smoke test, 데이터셋,
학습과 run 이후의 merge·평가·plotting 과정을 순서대로 설명합니다.

### 문서

[docs/](docs/) 아래에 주제별 Markdown 문서가 있습니다.

| 문서 | 내용 |
|---|---|
| [docs/getting-started.md](docs/getting-started.md) | 설치, smoke test, 학습 및 완료된 run의 사용 방법 |
| [docs/method.md](docs/method.md) | 학습 대상, 모든 설정과 그 이유 |
| [docs/configuration.md](docs/configuration.md) | 모든 config key, override 및 run identity |
| [docs/run-outputs.md](docs/run-outputs.md) | run이 생성하는 파일과 schema |
| [docs/reproducing.md](docs/reproducing.md) | 공개 adapter와 보고 수치의 재현 명령 |
| [docs/troubleshooting.md](docs/troubleshooting.md) | 오류 메시지와 예상 밖 동작 및 해결 방법 |
| [docs/models.md](docs/models.md) | 공개 adapter, encoding 방법 및 merged model 생성 |
| [data/README.md](data/README.md) | 데이터 형식, 파생 과정, 압축 해제 및 별도로 받은 공식 원천에서 재구축하는 방법 |

논문 주장을 확인하려면 method, data/README, reproducing 순서로 읽습니다.
Pipeline을 실행하려면 getting-started와 run-outputs를 읽고, 긴 run 전에는
troubleshooting을 확인합니다. 다른 데이터에 trainer를 적용하려면
data/README에서 입력 형식을, configuration에서 모든 key를 확인한 다음 결과
모델의 모든 사용자가 따라야 하는
[encoding contract](docs/method.md#encoding-contract)를 확인합니다. 공개
adapter를 사용하려면 models를 읽고, 이어서 troubleshooting의
[Wrong numbers](docs/troubleshooting.md#wrong-numbers)를 확인합니다.

### 테스트

```bash
python -m tests.test_pipeline
python -m tests.test_build_dataset
```

테스트에는 GPU, 모델 다운로드 또는 전체 데이터셋이 필요하지 않습니다. 첫 번째
파일은 config 해석과 검증, run identity, 데이터셋 검증, adapter manifest,
merge용 adapter 선택, 저장 rank에서 metric 재계산, 평가 결과 저장 위치를
검사하며 모든 공개 config가 정상적으로 로드·검증되는지도 확인합니다. 두 번째
파일은 seeded shuffle 순서까지 데이터셋 build를 고정합니다. 따라서 Python
release에서 `random.shuffle`의 동작이 바뀌면 다른 데이터셋을 조용히 만드는
대신 테스트가 실패합니다.

### 라이선스와 출처 표시

이 폴더의 코드는 Apache License 2.0으로 공개합니다. 자세한 내용은
[LICENSE](LICENSE)와 [NOTICE](NOTICE)를 참고하십시오.

원문은 국사편찬위원회가 공개하고 공공데이터포털 데이터셋 15053647을 통해
배포한 조선왕조실록입니다. 포털은 이용허락범위를 제한 없음으로 표시합니다.
원문에 대한 권리는 제공기관에 있으며, 원문 또는 파생물을 다시 배포하기 전에
공공데이터포털의 현재 이용 조건을 확인해야 합니다. `Qwen3-Embedding` base
model에는 배포자의 Apache License 2.0이 적용됩니다.

[맨 위로 이동](#archive-specific-retrieval-fine-tuning-for-the-sillok) |
[Go to English](#english)
