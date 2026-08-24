# Data

[English](#english) | [한국어](#korean)

---

<a id="english"></a>

## English

[한국어로 이동](#korean)

The trainer never builds a corpus; it reads prepared JSONL files. This document
describes the format it expects and the dataset the paper used.

### Format

Four files, one JSON object per line, UTF-8.

`train.jsonl`, `dev.jsonl` - training and validation pairs.

```json
{"id": "wda_11004004_003", "title": "modern Korean title of the entry", "body": "Classical Chinese body of the entry"}
```

`corpus.jsonl` - the documents that retrieval ranks over.

```json
{"id": "wda_11004004_003", "body": "Classical Chinese body of the entry"}
```

`queries.jsonl` - the queries, each naming its target document.

```json
{"qid": "wda_11004004_003", "query": "modern Korean title of the entry", "gold_id": "wda_11004004_003"}
```

The title is the query side and the body the document side, which is what makes
the task cross-lingual. Every `gold_id` must name an `id` that appears in the
corpus; the trainer drops queries whose target document is missing and
reports the count, rather than failing at the end of a long run.

Nothing else in a row is read. Extra fields are ignored, so a richer corpus can
be passed through unchanged.

### Layout

Point `data_dir` and `eval_dir` in a config at any two directories with this
shape. The shipped configs expect:

```
data/
├── SHA256SUMS                    checksums of the three shipped archives
├── canonical/t2b10_seed20260526/
│   ├── train.jsonl.gz            shipped; unpacks to train.jsonl
│   ├── dev.jsonl.gz              shipped; unpacks to dev.jsonl
│   └── test.jsonl.gz             shipped; unpacks to test.jsonl
├── eval/retr20k_q3k/             written by the pool stage from test.jsonl
│   ├── corpus.jsonl
│   ├── queries.jsonl
│   └── pool_meta.json
└── sample/                       a small sample, for the smoke config
    ├── train.jsonl
    ├── dev.jsonl
    └── eval/{corpus,queries}.jsonl
```

The three splits ship in this repository, gzip-compressed and byte for byte
the files the released runs read. Two commands unpack them and cut the
evaluation pool ("Unpacking the dataset" below). The derivation from XML to
splits also ships as code and reproduces the shipped splits byte for byte from
the official source archive. The source archive itself is not redistributed
in this repository; download it from the publisher as described in
"Rebuilding the dataset from the source" below.

The trainer reads `train.jsonl` and `dev.jsonl` from `data_dir`, and both files
from `eval_dir`. `test.jsonl` ships with the dataset as the held-out test split,
and the trainer never opens it. The paper's test-set scores rank every test
title against all 33,307 test bodies; `python -m sillok_ft.build_dataset pool
--src test.jsonl --out-dir <dir>` writes that pool as a corpus and a query
file, and `python -m sillok_ft.evaluation --adapter <adapter dir> --eval-dir
<dir>` scores it
([../docs/reproducing.md](../docs/reproducing.md)).

### Unpacking the dataset

```bash
python -m gzip -d data/canonical/t2b10_seed20260526/*.jsonl.gz
python -m sillok_ft.build_dataset pool --src data/canonical/t2b10_seed20260526/test.jsonl --out-dir data/eval/retr20k_q3k --corpus-n 20000 --query-n 3000 --strict
```

The first command writes each `.jsonl` beside its archive and leaves the
archive in place (`gzip -d -k` does the same). The second cuts the trainer's
evaluation pool from the test split, and `--strict` fails unless the 33,307
input rows are the released test split. The shipped configs then run
unchanged. `shasum -a 256 -c data/SHA256SUMS` checks the three shipped
archives; the unpacked files hash to:

| file | rows | bytes | SHA-256 |
|---|---:|---:|---|
| `train.jsonl` | 266,462 | 175,490,755 | `e5dbaf955eb5fafaaaaedae20bffdd318f8ea1d2f405eca02dfb17b2d9934edb` |
| `dev.jsonl` | 33,308 | 21,966,599 | `ce40ea6d138a6b9372dfeb3ca02f31eaa7102804180ee637b1ae5d17f3d58cac` |
| `test.jsonl` | 33,307 | 21,903,831 | `88ff2e7e329eebfed5498f80582d0274048cc7d1e15d8a85a75fd152aeec55e6` |

The archives are plain files, not Git LFS pointers, and `.gitattributes`
marks them binary so that no checkout converts their bytes.

### The dataset used in the paper

Source text: the *Veritable Records of the Chosŏn Dynasty* (朝鮮王朝實錄; the
Sillok), published by the National Institute of Korean History. Each entry, a
dated unit of metadata, an editorial title, and a body, supplies one pair: its
modern Korean title and its Classical Chinese body.

Derivation, with the count surviving each stage:

| stage | pairs | removed |
|---|---:|---:|
| title–body pairs extracted from the source XML | 381,701 | |
| length filter: title >= 2 characters and body >= 10 characters | 345,691 | 36,010 |
| exact duplicate removal on SHA-256 of the body, keeping the first | 333,077 | 12,614 |

"Characters" means Unicode code points, counted after runs of whitespace,
including the ideographic space and non-breaking space, are collapsed to a
single space and the string is stripped. The distinction matters because the
source XML is pretty-printed: a body that looks long can collapse to a few
characters.

The deduplicated set is shuffled with seed 20260526 and split 8:1:1, with each
split size rounded to the nearest integer:

| split | pairs |
|---|---:|
| training (`train.jsonl`) | 266,462 |
| validation (`dev.jsonl`) | 33,308 |
| test (`test.jsonl`) | 33,307 |
| total | 333,077 |

At an effective batch of 256, one epoch over the training split is
`ceil(266,462 / 256) = 1,041` optimizer steps.

The paper's test-set scores come from the whole test split: 33,307 queries
against 33,307 documents. The trainer's own end-of-run evaluation uses a
smaller fixed pool of 20,000 documents and 3,000 queries, `eval/retr20k_q3k`,
so that runs and model sizes are comparable with each other at a fraction of
the cost; its numbers are higher than the test-split numbers because the pool
is smaller. Both pools are cuts of the test split, written by the `pool`
stage of the build: the trainer's pool takes the first 20,000 rows as
documents and the first 3,000 as queries, and the paper's pool takes every
row as both. During training the trainer also scores a validation slice of
500 pairs to draw the curve; [../docs/method.md](../docs/method.md#evaluation)
explains why those numbers are not comparable with either pool.

### Rebuilding the dataset from the source

The derivation above does not only describe the files the models were trained
on; it ships as code. The source XML archive itself is not redistributed in
this repository. Download the 2022-11-03 release from the National Institute
of Korean History through the [Korean Public Data Portal, dataset
15053647](https://www.data.go.kr/data/15053647/fileData.do). The archive used
to build the released dataset is 143,263,188 bytes and contains 673 XML files
and one DTD. Its MD5 is
`9eedddb5f2a850fbaf00802af6024188`, SHA-256
`9d3b908e14853d1540d8286dc7e397b5d5f3eb472ffffee137dcbd2efa2b740c`.
Verify the downloaded ZIP before unpacking it. Then point `--xml-dir` at the
directory containing the unpacked XML and write the rebuilt splits to a
separate directory:

```bash
shasum -a 256 /path/to/sillok-xml-20221103.zip
unzip -q /path/to/sillok-xml-20221103.zip -d /path/to/sillok-xml
python -m sillok_ft.build_dataset all --xml-dir /path/to/sillok-xml --out-dir data/rebuilt --strict
```

`--strict` makes the run fail unless every stage lands on the canonical
counts above and each split's id sequence, joined with newlines and hashed
with SHA-256, matches the recorded signature:

| split | id-sequence signature (first 16 hex digits) |
|---|---|
| train | `e9f6400ee13b7935` |
| dev | `6436e6f4f18c4b40` |
| test | `4f06f53e4d4ee117` |

A run that passes has written, into `data/rebuilt/`, files that are byte for
byte the unpacked shipped splits (`cmp data/rebuilt/test.jsonl
data/canonical/t2b10_seed20260526/test.jsonl` is silent), with the hashes in
the table under "Unpacking the dataset". The rebuild takes a minute or two on
a laptop and needs no GPU and no third-party packages. The stages also run
separately (`extract`, `filter`, `split`, `pool`); see `--help` on each,
and change the length minimums, the seed, or the ratio to derive a different
dataset from the same source. The `all` command leaves its intermediate
files, `pairs_raw.jsonl` and `pairs_filtered.jsonl`, beside the splits, and
the split stage writes `build_meta.json` there as well. The
`pool` stage checks, under `--strict`, that its 33,307 input rows are the
released test split, and the 20,000 / 3,000 cut of that split is the pool the
released runs were scored on, byte for byte.

The shipped splits carry one extra field: a `date` that is empty on every
row, an artifact of the original build kept for fidelity to the files the
models were trained on. The rebuild writes it too, which is what makes the
byte-for-byte match possible, and the trainer ignores it. Pass `--no-date`
for the minimal `{id, title, body}` schema instead.

### The sample in this repository

[sample/](sample/) holds 256 training pairs, 64 validation pairs, and a 512-document
evaluation pool with 64 queries, taken from the trainer's evaluation pool. It
exists so that `configs/smoke.yaml` can exercise the whole pipeline on a machine
that has no dataset yet. It is too small to train or measure anything, and
its splits overlap by design.

### Terms

The original text is published by the National Institute of Korean History and
its rights rest with the publisher. The dataset's page at the Public Data
Portal (data.go.kr, dataset 15053647) lists it under a "no restrictions"
license, which is the basis on which the splits derived from it are
redistributed here; check the current terms there before
redistributing the text or work derived from it further. The code in this repository is licensed separately; see
[../LICENSE](../LICENSE).

[Back to the top](#data) | [한국어로 이동](#korean)

---

<a id="korean"></a>

## 한국어

[Go to English](#english)

Trainer는 corpus를 직접 만들지 않고 미리 준비된 JSONL 파일을 읽습니다. 이
문서는 trainer가 요구하는 형식과 논문에서 사용한 데이터셋을 설명합니다.

### 형식

UTF-8로 인코딩한 파일 네 개를 사용하며, 한 줄에 JSON object 하나를
저장합니다.

`train.jsonl`, `dev.jsonl`: 학습 및 validation pair입니다.

```json
{"id": "wda_11004004_003", "title": "기사의 현대 한국어 제목", "body": "기사의 한문 본문"}
```

`corpus.jsonl`: 검색 순위를 계산할 document입니다.

```json
{"id": "wda_11004004_003", "body": "기사의 한문 본문"}
```

`queries.jsonl`: query와 각 query의 정답 document를 기록합니다.

```json
{"qid": "wda_11004004_003", "query": "기사의 현대 한국어 제목", "gold_id": "wda_11004004_003"}
```

제목은 query, 본문은 document이므로 이 과제는 cross-lingual retrieval입니다.
모든 `gold_id`는 corpus에 있는 `id`를 가리켜야 합니다. 정답 document가 없는
query는 긴 run이 끝날 때 실패시키는 대신 trainer가 제외하고 그 수를
보고합니다.

한 행의 다른 field는 읽지 않습니다. 추가 field는 무시하므로 더 풍부한
metadata가 있는 corpus도 변경 없이 전달할 수 있습니다.

### 폴더 구성

Config의 `data_dir`과 `eval_dir`은 아래 구조를 가진 두 디렉터리를 가리켜야
합니다. 함께 제공하는 config는 다음 위치를 사용합니다.

```
data/
├── SHA256SUMS                    공개 archive 3개의 checksum
├── canonical/t2b10_seed20260526/
│   ├── train.jsonl.gz            포함됨; train.jsonl로 압축 해제
│   ├── dev.jsonl.gz              포함됨; dev.jsonl로 압축 해제
│   └── test.jsonl.gz             포함됨; test.jsonl로 압축 해제
├── eval/retr20k_q3k/             test.jsonl에서 pool 단계가 생성
│   ├── corpus.jsonl
│   ├── queries.jsonl
│   └── pool_meta.json
└── sample/                       smoke config용 소규모 sample
    ├── train.jsonl
    ├── dev.jsonl
    └── eval/{corpus,queries}.jsonl
```

세 split은 gzip으로 압축하여 저장소에 포함하며, 공개 run이 실제로 읽은 파일과
byte 단위까지 동일합니다. 아래 "데이터셋 압축 해제"의 두 명령은 split을
압축 해제하고 평가 pool을 만듭니다. XML에서 split으로 변환하는 코드도 함께
제공하며, 공식 원천 archive에서 공개 split을 byte 단위까지 동일하게
재구축합니다. 원천 archive 자체는 이 저장소에서 재배포하지 않습니다. 아래
"원천 데이터에서 데이터셋 재구축"에 따라 제공기관에서 내려받으십시오.

Trainer는 `data_dir`의 `train.jsonl`과 `dev.jsonl`, `eval_dir`의 두 파일을
읽습니다. `test.jsonl`은 held-out test split으로 포함하지만 trainer는 이를
열지 않습니다. 논문의 test 점수는 test 제목 33,307개 각각을 query로 사용하여
test 본문 33,307개 전체에서 순위를 계산한 결과입니다. 다음 명령은 test
split에서 corpus와 query 파일을 만들고 평가합니다.

```text
python -m sillok_ft.build_dataset pool --src test.jsonl --out-dir <dir>
python -m sillok_ft.evaluation --adapter <adapter dir> --eval-dir <dir>
```

자세한 내용은 [../docs/reproducing.md](../docs/reproducing.md)를 참고하십시오.

### 데이터셋 압축 해제

```bash
python -m gzip -d data/canonical/t2b10_seed20260526/*.jsonl.gz
python -m sillok_ft.build_dataset pool --src data/canonical/t2b10_seed20260526/test.jsonl --out-dir data/eval/retr20k_q3k --corpus-n 20000 --query-n 3000 --strict
```

첫 번째 명령은 각 `.jsonl`을 archive 옆에 만들고 archive를 그대로 둡니다.
`gzip -d -k`도 같은 방식으로 사용할 수 있습니다. 두 번째 명령은 test
split에서 trainer 평가 pool을 만듭니다. 입력 33,307행이 공개 test split과
일치하지 않으면 `--strict`가 실패합니다. 이후 포함된 config를 변경 없이
실행할 수 있습니다. 다음 명령은 공개 archive 3개의 checksum을 검사합니다.

```bash
shasum -a 256 -c data/SHA256SUMS
```

압축 해제한 파일의 행 수, byte 수 및 SHA-256은 다음과 같습니다.

| 파일 | 행 | byte | SHA-256 |
|---|---:|---:|---|
| `train.jsonl` | 266,462 | 175,490,755 | `e5dbaf955eb5fafaaaaedae20bffdd318f8ea1d2f405eca02dfb17b2d9934edb` |
| `dev.jsonl` | 33,308 | 21,966,599 | `ce40ea6d138a6b9372dfeb3ca02f31eaa7102804180ee637b1ae5d17f3d58cac` |
| `test.jsonl` | 33,307 | 21,903,831 | `88ff2e7e329eebfed5498f80582d0274048cc7d1e15d8a85a75fd152aeec55e6` |

이 archive는 Git LFS pointer가 아니라 일반 파일입니다. `.gitattributes`는
checkout 과정에서 byte가 변하지 않도록 binary로 표시합니다.

### 논문에서 사용한 데이터셋

원천 자료는 국사편찬위원회가 공개한 조선왕조실록(朝鮮王朝實錄)입니다. 날짜
관련 metadata, 편집 제목, 본문으로 구성된 기사 하나에서 현대 한국어 제목과
한문 본문 pair 하나를 만듭니다.

각 단계 후 남은 pair 수는 다음과 같습니다.

| 단계 | pair | 제거 |
|---|---:|---:|
| 원천 XML에서 추출한 제목–본문 pair | 381,701 | |
| 길이 filter: 제목 2자 이상, 본문 10자 이상 | 345,691 | 36,010 |
| 본문 SHA-256 기준 완전 중복 제거, 첫 행 유지 | 333,077 | 12,614 |

여기서 글자 수는 Unicode code point 수입니다. 전각 공백과 non-breaking
space를 포함한 연속 공백을 하나의 공백으로 합치고 문자열 양끝을 제거한 뒤
계산합니다. 원천 XML은 보기 좋게 공백과 줄바꿈을 넣은 형식이므로, 겉으로 긴
본문도 정규화 후에는 몇 글자만 남을 수 있습니다.

중복을 제거한 데이터는 seed 20260526으로 shuffle한 뒤 8:1:1로 나눕니다.
각 split 크기는 가장 가까운 정수로 반올림합니다.

| split | pair |
|---|---:|
| 학습(`train.jsonl`) | 266,462 |
| validation(`dev.jsonl`) | 33,308 |
| test(`test.jsonl`) | 33,307 |
| 합계 | 333,077 |

Effective batch 256으로 학습 split을 한 epoch 실행하면
`ceil(266,462 / 256) = 1,041` optimizer step입니다.

논문의 test 점수는 전체 test split, 즉 query 33,307개와 document 33,307개를
사용합니다. Trainer의 run 종료 평가는 더 작은 고정 pool
`eval/retr20k_q3k`에서 document 20,000개와 query 3,000개를 사용합니다. 이렇게
하면 훨씬 낮은 비용으로 run과 모델 크기를 서로 비교할 수 있습니다. 작은
pool이므로 이 수치는 test split 수치보다 높습니다. 두 pool 모두 build의
`pool` 단계가 test split에서 만듭니다. Trainer pool은 첫 20,000행을
document로, 첫 3,000행을 query로 사용하고 논문 pool은 모든 행을 양쪽에
사용합니다. 학습 중에는 curve를 그리기 위해 validation pair 500개도
평가합니다. 세 평가 수치를 직접 비교할 수 없는 이유는
[../docs/method.md](../docs/method.md#evaluation)에 설명되어 있습니다.

### 원천 데이터에서 데이터셋 재구축

위 변환 과정은 설명뿐 아니라 코드로 제공합니다. 원천 XML archive 자체는 이
저장소에 포함하지 않습니다. 국사편찬위원회의 2022-11-03 배포본을
[공공데이터포털 데이터셋
15053647](https://www.data.go.kr/data/15053647/fileData.do)에서 내려받으십시오.
공개 데이터셋 구축에 사용한 archive 크기는 143,263,188 byte이며 XML 파일
673개와 DTD 하나가 들어 있습니다. Checksum은 다음과 같습니다.

```text
MD5     9eedddb5f2a850fbaf00802af6024188
SHA-256 9d3b908e14853d1540d8286dc7e397b5d5f3eb472ffffee137dcbd2efa2b740c
```

다운로드한 ZIP을 압축 해제하기 전에 checksum을 확인합니다. 그다음
`--xml-dir`에 압축 해제한 XML 디렉터리를 지정하고, 재구축 split은 별도
디렉터리에 기록합니다.

```bash
shasum -a 256 /path/to/sillok-xml-20221103.zip
unzip -q /path/to/sillok-xml-20221103.zip -d /path/to/sillok-xml
python -m sillok_ft.build_dataset all --xml-dir /path/to/sillok-xml --out-dir data/rebuilt --strict
```

모든 단계가 위 canonical 행 수에 도달하고, 각 split ID를 줄바꿈으로 연결한
SHA-256 signature가 다음 값과 일치해야 `--strict`가 통과합니다.

| split | ID 순서 signature(앞 16자리 hex) |
|---|---|
| train | `e9f6400ee13b7935` |
| dev | `6436e6f4f18c4b40` |
| test | `4f06f53e4d4ee117` |

통과한 run은 `data/rebuilt/`에 공개 split을 압축 해제한 파일과 byte 단위까지
같은 파일을 만듭니다. 예를 들어 다음 명령은 아무것도 출력하지 않습니다.

```bash
cmp data/rebuilt/test.jsonl data/canonical/t2b10_seed20260526/test.jsonl
```

재구축은 laptop에서 1~2분 정도 걸리며 GPU나 third-party package가 필요하지
않습니다. `extract`, `filter`, `split`, `pool` 단계는 따로 실행할 수도
있습니다. 각 단계의 `--help`를 참고하십시오. 길이 최솟값, seed 또는 분할
비율을 바꾸면 같은 원천에서 다른 데이터셋을 만들 수 있습니다. `all` 명령은
중간 파일 `pairs_raw.jsonl`, `pairs_filtered.jsonl`과 split 단계의
`build_meta.json`을 결과 디렉터리에 남깁니다. `pool` 단계의 `--strict`는
입력 33,307행이 공개 test split인지 확인하고, 20,000/3,000 cut이 공개 run
평가 pool과 byte 단위까지 같은지도 검사합니다.

공개 split에는 모든 행에서 빈 값인 `date` field가 하나 더 있습니다. 실제 학습
파일과의 일치를 유지하기 위해 원래 build의 artifact를 남긴 것이며, 재구축
코드도 byte 단위 일치를 위해 이 field를 기록합니다. Trainer는 이를 무시합니다.
최소 `{id, title, body}` schema만 원한다면 `--no-date`를 사용하십시오.

### 저장소에 포함된 sample

[sample/](sample/)에는 trainer 평가 pool에서 가져온 학습 pair 256개,
validation pair 64개, document 512개와 query 64개의 평가 pool이 있습니다.
전체 데이터셋이 없는 machine에서도 `configs/smoke.yaml`로 pipeline 전체를
실행할 수 있게 만든 sample입니다. 실제 학습이나 성능 측정에는 너무 작으며,
의도적으로 split 사이에 중복이 있습니다.

### 이용 조건

원문은 국사편찬위원회가 공개하며 원문에 대한 권리는 제공기관에 있습니다.
공공데이터포털 데이터셋 15053647은 이용허락범위를 제한 없음으로 표시하며,
이를 근거로 이 저장소에서 파생 split을 재배포합니다. 원문이나 파생물을 다시
배포하기 전에는 공공데이터포털의 현재 이용 조건을 확인하십시오. 코드는 별도
라이선스를 적용하며 [../LICENSE](../LICENSE)를 참고하십시오.

[맨 위로 이동](#data) | [Go to English](#english)
