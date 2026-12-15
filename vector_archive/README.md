# AskSillok Portable Vector Archive

Database-neutral embeddings of the Annals of the Joseon Dynasty for historical
semantic search and retrieval research.

[English](#english) | [한국어](#korean)

---

<a id="english"></a>

## English

[한국어로 이동](#korean)

> Download the 0.6B, 4B and 8B Parquet archives from [Hugging Face · KunhaKIM/AskSillok](https://huggingface.co/datasets/KunhaKIM/AskSillok).

### What is this project?

This repository is the vector-data reproducibility package for **AskSillok**, a
historical retrieval project built on the Annals of the Joseon Dynasty. The
research asks whether a domain-adapted Qwen3 embedding model retrieves more
useful historical passages than its unchanged base model.

It supports the paper *Fine-Tuned Embeddings in Historical RAG: Benchmark
Performance and Expert Evaluation on the Veritable Records of the Chosŏn
Dynasty* by preserving the retrieval corpus and the base/adapted embeddings in
a database-neutral archive format.

The package turns prepared Sillok articles into two comparable embedding sets:

- **base vectors** produced by an unchanged Qwen3 embedding model;
- **adapted vectors** produced by the same model size with a domain-adapted
  LoRA or fine-tuned variant.

The same document chunks, row order, metadata, normalization policy, and cosine
distance are used for both variants. This isolates the effect of model
adaptation in retrieval experiments.

This repository does **not** contain generated Parquet files or a ready-made
FAISS, Qdrant, or cloud index. The released code produces a portable Parquet
archive that can be imported into any compatible vector database.

### Research use

The archive supports two related uses:

1. **Retrieval evaluation:** compare base and adapted models on the same
   historical questions and document corpus.
2. **RAG retrieval:** retrieve relevant Sillok passages and provide those
   passages as evidence to a downstream answer-generation model.

The vector archive covers the retrieval layer. A search UI, answer-generation
model, and production cloud infrastructure are outside the scope of this
standalone release.

### Source data

The source is the National Institute of Korean History's original-text XML
release of the Annals of the Joseon Dynasty:

- [Korean Public Data Portal dataset 15053647](https://www.data.go.kr/data/15053647/fileData.do)
- [Official Annals of the Joseon Dynasty website](https://sillok.history.go.kr/)

The official dataset page describes XML records from the Annals of King Taejo
through the Annals of King Cheoljong and lists Korea Open Government License Type 1 (attribution).

### Corpus construction

The vector package begins with article-level JSONL extracted from the source
XML. XML extraction is an upstream corpus-preparation step; this repository
focuses on the vector-archive stage.

The recorded corpus transformation is:

~~~text
Original Sillok XML
  -> 380,010 article-level JSONL rows
  -> fill known missing record titles
  -> split long article bodies at 2,000 characters with 200-character overlap
  -> 383,659 retrieval chunks across 30 record-code JSONL files
~~~

Recorded preprocessing totals:

| Item | Value |
| --- | ---: |
| Input article-level rows | 380,010 |
| Output retrieval chunks | 383,659 |
| Long articles split | 2,440 |
| Rows whose missing record title was filled | 79,533 |
| Maximum body length per chunk | 2,000 characters |
| Overlap for split chunks | 200 characters |

Each prepared JSONL row contains:

- <code>id</code>: stable chunk identifier;
- <code>text_original</code>: chunk body shown to researchers;
- <code>text_for_embedding</code>: article title followed by the chunk body;
- <code>metadata</code>: article, record, date, reign, subject, person, source,
  and chunking fields.

The document encoder receives <code>text_for_embedding</code> without a document
instruction. Queries use the following retrieval instruction:

> Given a historical research query about the Annals of the Joseon Dynasty,
> retrieve relevant passages that answer the query

### Supported model configurations

| Model family | Dimension | Generation path |
| --- | ---: | --- |
| Qwen3-Embedding-0.6B | 1,024 | Local base model, with optional PEFT adapter |
| Qwen3-Embedding-4B | 2,560 | Local base model, with optional PEFT adapter |
| Qwen3-Embedding-8B | 4,096 | Embeddings API, with optional adapted-model endpoint |

For the corpus described above, a complete build produces 383,659 normalized
<code>float32</code> vectors per selected model variant. Cosine distance is the
intended similarity metric. Model revisions and optional adapter identifiers
are supplied at runtime and recorded in the generated manifest.

### What is inside an archive?

The build scripts produce the following files locally. The [published dataset](https://huggingface.co/datasets/KunhaKIM/AskSillok/tree/main) distributes the Parquet files. The manifest is a local build output.

~~~text
manifest.json
documents.parquet
base_vectors.parquet       # when the base variant is selected
lora_vectors.parquet       # when an adapted variant is selected
~~~

#### Relationship between the Parquet files

~~~mermaid
flowchart TB
    D["documents.parquet<br/>Canonical source text + full metadata<br/>383,659 chunks"]
    B["base_vectors.parquet<br/>Base embedding + DB-import metadata copy"]
    L["lora_vectors.parquet<br/>Adapted embedding + DB-import metadata copy"]
    B -->|"join by chunk_id"| D
    L -->|"join by chunk_id"| D
~~~

The three files represent different parts of the **same logical chunk**:

| File | What it stores for one <code>chunk_id</code> | Role |
| --- | --- | --- |
| <code>documents.parquet</code> | Original text, embedding input text, and full document metadata | Canonical document table |
| <code>base_vectors.parquet</code> | Base-model vector and a compact metadata copy | Base-model search/index import |
| <code>lora_vectors.parquet</code> | Adapted-model vector and a compact metadata copy | Adapted-model search/index import |

For example, if all three files contain
<code>chunk_id = waa_10107017_001</code>, the document row holds that chunk's
text and metadata, while the two vector rows hold two different embeddings of
the same text. The metadata in a vector file is a convenience copy for direct
database import; <code>documents.parquet</code> remains the authoritative source
for the full text and document metadata.

All prepared files currently have matching row order, but consumers must join
them by <code>chunk_id</code>, not by row position alone. A database import selects
one vector file for the model variant being evaluated and uses
<code>documents.parquet</code> as the document lookup table.

<code>documents.parquet</code> stores the source text and 27 document/metadata
columns. It is model-independent and can be shared by archives generated from
the same prepared chunks.

#### Complete <code>documents.parquet</code> data dictionary

The 27 columns consist of seven archive/text columns and 20 flattened metadata
columns. The flat metadata columns are convenient for typed filtering and
analysis; <code>metadata_json</code> stores the same 20 fields as one compact JSON
object for systems that accept a single payload.

**Archive, join, and text columns (7)**

| Column | Arrow type | Meaning |
| --- | --- | --- |
| <code>row</code> | <code>int64</code> | Zero-based row number assigned while building the archive. It matches <code>point_id</code> in the released vector files, but <code>chunk_id</code> is the authoritative join key. |
| <code>chunk_id</code> | string | Stable identifier for the current chunk and the join key shared with every vector file. In this release it is also equal to <code>article_id</code>. |
| <code>text_original</code> | string | Article body for an unsplit article, or the body segment for a split article. The article title is not prepended. |
| <code>text_for_embedding</code> | string | Exact document text embedded by the model: article title, a blank line, and the current body chunk (with empty parts removed). |
| <code>text_preview</code> | string | First 800 characters of <code>text_original</code>, provided for quick inspection. |
| <code>text_for_embedding_preview</code> | string | First 800 characters of <code>text_for_embedding</code>. |
| <code>metadata_json</code> | string (JSON) | Compact JSON serialization of the 20 metadata fields in the next table. It does not contain additional hidden fields. |

**Flattened document and historical metadata (20)**

| Metadata field | Arrow type | Source and meaning |
| --- | --- | --- |
| <code>article_id</code> | string | Identifier of the normalized article/chunk. It is the original article ID when unsplit and receives a <code>_partNNN</code> suffix when split. |
| <code>record_code</code> | string | Short code identifying the annals series in the source XML and filenames, for example <code>waa</code>. |
| <code>record_title</code> | string | Title of the annals record/series, obtained from the source XML or filled from the built-in record-code map. |
| <code>article_title</code> | string | Article-level title extracted from the XML bibliography. |
| <code>date_raw</code> | string | Original Gregorian-date value from the XML <code>dateOccured</code> element of type <code>서기</code>; the <code>date</code> attribute is preferred and its text value is the fallback. |
| <code>date</code> | string | Normalized leading date token from <code>date_raw</code>, normally <code>YYYY</code>, <code>YYYY-MM</code>, or <code>YYYY-MM-DD</code>. |
| <code>year</code> | <code>int64</code> | Four-digit Gregorian year parsed from <code>date</code>. |
| <code>reign_date</code> | string | Source text of the XML date element of type <code>재위연도</code>, such as a king name and reign year. |
| <code>ganji</code> | string | Sexagenary-cycle date value from the XML date element of type <code>간지</code>. This is the only nullable metadata field in the current full archive: 250 of 383,659 rows are null. |
| <code>subjects</code> | <code>list&lt;string&gt;</code> | Subject classifications from the article bibliography's <code>subjectClass</code> elements. |
| <code>people</code> | <code>list&lt;string&gt;</code> | Display text of XML <code>index</code> elements whose type is <code>이름</code>. |
| <code>people_refs</code> | <code>list&lt;string&gt;</code> | Source authority/reference IDs from the corresponding name-index <code>ref</code> attributes. |
| <code>people_sorts</code> | <code>list&lt;string&gt;</code> | Source-provided normalized or sorting values from the name-index <code>sort</code> attributes. |
| <code>has_saron</code> | <code>bool</code> | <code>true</code> when the article contains a <code>postScript</code> element whose type is <code>史論</code>; otherwise <code>false</code>. |
| <code>source_file</code> | string | Basename of the source XML file, not an absolute local path. |
| <code>record_title_source</code> | string | Provenance of <code>record_title</code>: <code>source</code> when retained from input metadata, or <code>code_map</code> when backfilled from the record-code map. |
| <code>original_article_id</code> | string | Article ID before any long-article splitting. All chunks from one original article share this value. |
| <code>chunk_index</code> | <code>int64</code> | One-based position of this chunk within the original article. |
| <code>chunk_total</code> | <code>int64</code> | Total number of chunks produced from the original article. |
| <code>chunking</code> | string | Chunking mode: <code>article</code> for an unsplit article or <code>split_by_char</code> for a long article split with character overlap. |

In the current full archive, all 20 keys occur in every document
<code>metadata_json</code> object; missing <code>ganji</code> values are represented as
JSON <code>null</code>. Each vector-file <code>metadata_json</code> is a DB-import copy
containing these 20 fields plus <code>chunk_id</code>, with null-valued fields
omitted. Consequently, the 250 vector rows without <code>ganji</code> do not carry
that key. The <code>people</code>, <code>people_refs</code>, and
<code>people_sorts</code> lists are independently de-duplicated while preserving
source order, so consumers should not assume that equal list positions always
form a one-to-one person tuple.

Each <code>*_vectors.parquet</code> file contains:

| Column | Type | Meaning |
| --- | --- | --- |
| <code>point_id</code> | <code>int64</code> | Stable zero-based row number |
| <code>chunk_id</code> | string | Join key to the document table |
| <code>vector</code> | fixed-size list of <code>float32</code> | Dense embedding |
| <code>metadata_json</code> | string | Compact metadata for DB import |

<code>manifest.json</code> records the model identity, vector dimension,
distance metric, normalization policy, text construction, row counts, and
logical file names. Public manifests must not contain local paths, credentials,
service endpoints, or hardware diagnostics.

### Where are code and data distributed?

The project separates executable source code from large research artifacts:

| Material | Distribution | Version reference |
| --- | --- | --- |
| Archive-building and validation code | This GitHub repository | Git commit or release tag |
| Generated document and vector Parquet files | [Hugging Face · KunhaKIM/AskSillok](https://huggingface.co/datasets/KunhaKIM/AskSillok) | Dataset commit or release tag |
| Adapted embedding model or LoRA adapter | [Hugging Face model collection](https://huggingface.co/collections/bde31/sillok-retrieval-6b1fa06fbd067548dbe32631) | Model commit or release tag |

GitHub is therefore the reproducibility **code** repository, while the dataset
repository is the downloadable **research artifact**. No unavailable URL is
listed here as though it were already public.

Each published model-size archive should remain a self-contained validation
unit:

~~~text
qwen3_06b/
  manifest.json
  documents.parquet
  base_vectors.parquet
  lora_vectors.parquet
  archive_checksums.json
~~~

Within one model-size archive, the base and adapted vectors share one
<code>documents.parquet</code>. Separate model sizes may be stored in separate
subdirectories of the same dataset repository. This preserves the simple
<code>chunk_id</code> joins and allows each directory to be downloaded and checked
independently. Checksums are generated only after the public data files are
final.

Do not upload an internal working archive directly. A distributable directory
must be produced or re-exported with the released code, pass
<code>validate_archive.py</code>, and contain a public manifest with
<code>schema_version = 1.0.0</code>. This prevents legacy manifests or local
runtime details from being mistaken for release metadata.

### How does the code work?

~~~text
article-level JSONL
  -> code/prepare_chunks.py
  -> prepared chunk JSONL
  -> code/build_local_archive.py       (local 0.6B or 4B model)
     or code/build_api_archive.py      (8B embeddings API)
  -> documents.parquet + vector Parquet files + manifest.json
  -> code/validate_archive.py
  -> import into a vector database chosen by the researcher
~~~

The main scripts are:

| Script | Input | Output |
| --- | --- | --- |
| <code>prepare_chunks.py</code> | Article-level JSONL | Normalized and split chunk JSONL |
| <code>build_local_archive.py</code> | Prepared chunks, base model, optional adapter | Portable document and vector Parquet files |
| <code>build_api_archive.py</code> | Prepared chunks and an embeddings API | Portable document and vector Parquet files |
| <code>validate_archive.py</code> | Completed archive directory | Schema, row-order, vector, and privacy report |
| <code>generate_checksums.py</code> | Final release files | Relative-path SHA-256 inventory |

The primary workflow does not require a vector database. Historical Qdrant
scripts are retained only under <code>code/provenance/legacy_qdrant/</code> to
document how the earlier 0.6B and 4B artifacts were produced.

### How is the archive used for search?

A target database loader performs the following generic operation. Compatible
targets can include FAISS, Qdrant, Milvus, pgvector, or S3 Vectors, provided
that the target supports the archive's vector dimension and cosine similarity
requirements.

~~~text
read one row from *_vectors.parquet
  -> use chunk_id as the database key
  -> store vector as float32
  -> store metadata_json as payload
~~~

At query time:

~~~text
historical question
  -> encode with the matching model variant and query instruction
  -> normalize the query vector
  -> cosine nearest-neighbor search
  -> retrieve chunk_id values
  -> join chunk_id with documents.parquet
  -> return source passages and metadata
  -> optionally pass selected passages to a RAG answer generator
~~~

A base query must search the base vector set, and an adapted query must search
the corresponding adapted vector set. Mixing query and document encoders would
invalidate the model comparison.

### Minimal code workflow

Install the recorded Python environment:

~~~bash
python -m venv .venv
python -m pip install -r requirements.txt
~~~

Prepare chunks:

~~~bash
python code/prepare_chunks.py \
  --input-dir external/source_chunks \
  --output-dir work/chunks \
  --max-chars 2000 \
  --overlap-chars 200 \
  --codes all
~~~

Build a local 0.6B base archive:

~~~bash
python code/build_local_archive.py \
  --chunks-dir work/chunks \
  --output-dir work/archive_06b \
  --archive-name sillok_qwen3_06b \
  --base-model Qwen/Qwen3-Embedding-0.6B \
  --model-revision MODEL_COMMIT \
  --expected-dimension 1024 \
  --variant base
~~~

Validate the result:

~~~bash
python code/validate_archive.py work/archive_06b --sample-size 100
~~~

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for the complete commands
and numerical-reproducibility notes.

### Repository layout

~~~text
code/          Preprocessing, archive generation, validation, and provenance
configs/       Published model and archive parameters
schemas/       Manifest schema and Parquet field documentation
docs/          Code usage, numerical reproducibility, and privacy procedures
~~~

### Included in this code release

| Material | Current scope |
| --- | --- |
| Portable archive code | Article-JSONL chunk preparation, local/API vector generation, Parquet archive construction, validation, and checksum-generation scripts |
| Configuration files | Base-model names, dimensions, text construction, query instruction, chunking parameters, and expected row counts |
| Schema and documentation | Manifest schema, Parquet field descriptions, complete metadata dictionary, code usage, numerical-reproducibility notes, and privacy rules |
| Historical provenance code | Earlier Qdrant generation/export scripts, isolated under <code>code/provenance/legacy_qdrant/</code> and not required by the portable workflow |
| Generated Parquet data | [Hugging Face · KunhaKIM/AskSillok](https://huggingface.co/datasets/KunhaKIM/AskSillok) |

### License

Unless otherwise noted, the code and documentation in this directory are
licensed under the Apache License 2.0. See [LICENSE](../LICENSE) and
[NOTICE](../NOTICE).

This statement does not relicense the original Sillok text, third-party
models, or generated vector datasets. Their respective terms are described
in the corresponding data and model documentation.

[한국어로 이동](#korean) · [맨 위로](#asksillok-portable-vector-archive)

---

<a id="korean"></a>

## 한국어

[Go to English](#english)

> 0.6B·4B·8B Parquet 아카이브를 다운로드할 수 있습니다. [Hugging Face · KunhaKIM/AskSillok](https://huggingface.co/datasets/KunhaKIM/AskSillok)

### 이 프로젝트는 무엇인가?

이 저장소는 조선왕조실록 기반 역사 검색 프로젝트 **AskSillok**의 vector data
재현 패키지입니다. 연구의 핵심 질문은 역사 자료에 맞게 domain adaptation한
Qwen3 embedding 모델이 수정하지 않은 base 모델보다 역사 연구에 유용한 실록
기사를 더 잘 검색하는지 확인하는 것입니다.

이 패키지는 논문 *Fine-Tuned Embeddings in Historical RAG: Benchmark
Performance and Expert Evaluation on the Veritable Records of the Chosŏn
Dynasty*에서 사용한 검색 corpus와 base/adapted embedding을 특정 database에
종속되지 않는 archive 형식으로 보존합니다.

이 패키지는 같은 실록 문서에서 서로 비교 가능한 두 종류의 embedding을
생성합니다.

- 수정하지 않은 Qwen3 embedding 모델이 생성한 **base vector**
- 같은 크기의 모델에 역사 domain LoRA 또는 fine-tuning을 적용해 생성한
  **adapted vector**

두 실험군은 같은 문서 chunk, 행 순서, metadata, 정규화 정책 및 cosine
distance를 사용합니다. 따라서 검색 성능 차이를 모델 adaptation의 효과로
비교할 수 있습니다.

이 저장소에는 생성된 Parquet 파일이나 완성된 FAISS, Qdrant 또는 특정 cloud
index가 들어 있지 않습니다. 공개된 코드는 여러 vector database로 변환할 수
있는 범용 Parquet archive를 생성합니다.

### 연구에서 어떻게 사용하는가?

이 archive는 두 가지 연구 목적을 지원합니다.

1. **검색 성능 평가:** 동일한 역사 질문과 문서 corpus에서 base 모델과 adapted
   모델의 검색 결과를 비교합니다.
2. **RAG 근거 검색:** 질문과 관련된 실록 기사를 찾아 downstream 답변 생성
   모델에 근거 자료로 제공합니다.

Vector archive는 이 가운데 검색 계층을 담당합니다. 검색 UI, 답변 생성 모델 및
운영 cloud infrastructure는 이 독립 공개본의 범위에 포함되지 않습니다.

### 원천 데이터

원천 자료는 국사편찬위원회가 공개한 조선왕조실록 원문 XML입니다.

- [공공데이터포털 데이터셋 15053647](https://www.data.go.kr/data/15053647/fileData.do)
- [조선왕조실록 공식 사이트](https://sillok.history.go.kr/)

공식 데이터셋 페이지는 태조실록부터 철종실록까지의 XML 원문을 제공한다고
설명하며, 이용허락범위를 공공누리 제1유형(출처표시)으로 표시합니다.

### Corpus는 어떻게 만들었는가?

Vector package의 시작점은 원천 XML에서 추출한 기사 단위 JSONL입니다. XML
추출은 upstream corpus 준비 단계이고, 이 저장소는 vector archive 생성 단계에
초점을 둡니다.

기록된 corpus 변환 과정은 다음과 같습니다.

~~~text
조선왕조실록 원문 XML
  -> 기사 단위 JSONL 380,010행
  -> 알려진 누락 실록명 보완
  -> 긴 기사 본문을 최대 2,000자, 200자 중첩으로 분할
  -> 30개 실록 코드 JSONL에 검색용 chunk 383,659개
~~~

기록된 전처리 수치는 다음과 같습니다.

| 항목 | 값 |
| --- | ---: |
| 입력 기사 단위 행 | 380,010 |
| 출력 검색용 chunk | 383,659 |
| 분할된 긴 기사 | 2,440 |
| 누락된 실록명을 보완한 행 | 79,533 |
| chunk당 최대 본문 길이 | 2,000자 |
| 분할 chunk 중첩 | 200자 |

정제된 각 JSONL 행은 다음 정보를 가집니다.

- <code>id</code>: 변하지 않는 chunk 식별자
- <code>text_original</code>: 연구자에게 보여주는 chunk 본문
- <code>text_for_embedding</code>: 기사 제목과 chunk 본문을 결합한 입력문
- <code>metadata</code>: 기사, 실록, 날짜, 재위 정보, 주제, 인물, 원천 파일 및
  chunking 정보

문서 embedding에는 별도의 document instruction을 붙이지 않고
<code>text_for_embedding</code>을 입력합니다. 질문 embedding에는 다음 retrieval
instruction을 사용합니다.

> Given a historical research query about the Annals of the Joseon Dynasty,
> retrieve relevant passages that answer the query

### 지원하는 모델 설정

| 모델 계열 | 차원 | 생성 방식 |
| --- | ---: | --- |
| Qwen3-Embedding-0.6B | 1,024 | 로컬 base 모델, 선택적 PEFT adapter 지원 |
| Qwen3-Embedding-4B | 2,560 | 로컬 base 모델, 선택적 PEFT adapter 지원 |
| Qwen3-Embedding-8B | 4,096 | Embedding API, 선택적 adapted 모델 endpoint 지원 |

위 corpus 전체를 생성하면 선택한 모델 variant마다 정규화된
<code>float32</code> vector 383,659개가 만들어집니다. 검색에는 cosine distance를
사용합니다. 모델 revision과 선택적 adapter 식별자는 실행할 때 입력하며 생성된
manifest에 기록됩니다.

### Archive에는 무엇이 들어 있는가?

아래는 생성 코드를 실행하면 만들어지는 파일입니다. [공개 데이터셋](https://huggingface.co/datasets/KunhaKIM/AskSillok/tree/main)에서는 Parquet 파일을 배포하며, manifest는 로컬 생성 과정에서 만들어집니다.

~~~text
manifest.json
documents.parquet
base_vectors.parquet       # base variant를 선택한 경우
lora_vectors.parquet       # adapted variant를 선택한 경우
~~~

#### Parquet 파일은 어떻게 연결되는가?

~~~mermaid
flowchart TB
    D["documents.parquet<br/>기준 원문 + 전체 metadata<br/>383,659개 chunk"]
    B["base_vectors.parquet<br/>Base embedding + DB 적재용 metadata 복사본"]
    L["lora_vectors.parquet<br/>Adapted embedding + DB 적재용 metadata 복사본"]
    B -->|"chunk_id로 조인"| D
    L -->|"chunk_id로 조인"| D
~~~

세 파일은 **동일한 논리적 chunk의 서로 다른 부분**을 저장합니다.

| 파일 | 하나의 <code>chunk_id</code>에 저장하는 내용 | 역할 |
| --- | --- | --- |
| <code>documents.parquet</code> | 원문, embedding 입력문 및 전체 문서 metadata | 기준 문서 테이블 |
| <code>base_vectors.parquet</code> | Base 모델 vector와 간결한 metadata 복사본 | Base 모델 검색 및 index 적재 |
| <code>lora_vectors.parquet</code> | Adapted 모델 vector와 간결한 metadata 복사본 | Adapted 모델 검색 및 index 적재 |

예를 들어 세 파일에 모두 <code>chunk_id = waa_10107017_001</code>이 있다면,
문서 행에는 해당 chunk의 원문과 metadata가 들어 있고 두 vector 행에는 같은
텍스트를 서로 다른 모델로 embedding한 결과가 들어 있습니다. Vector 파일의
metadata는 database에 바로 적재하기 위한 편의용 복사본이고, 전체 원문과 문서
metadata의 기준은 <code>documents.parquet</code>입니다.

현재 준비된 파일은 행 순서도 서로 같지만, 연결할 때는 행 위치만 사용하지 말고
반드시 <code>chunk_id</code>로 조인해야 합니다. Database를 만들 때는 평가할 모델에
해당하는 vector 파일 하나를 선택하고, <code>documents.parquet</code>를 원문 조회
테이블로 사용합니다.

<code>documents.parquet</code>에는 원문과 27개 문서/metadata column이 들어
있습니다. 이 파일은 모델과 독립적이므로 같은 정제 chunk에서 생성한 여러
archive가 공통 문서 테이블로 사용할 수 있습니다.

#### <code>documents.parquet</code> 전체 데이터 사전

27개 column은 archive·텍스트 관련 column 7개와, 펼쳐 놓은 문서 metadata
column 20개로 구성됩니다. 펼친 column은 형식이 지정된 필터링과 분석에
적합하고, <code>metadata_json</code>은 하나의 payload만 받는 시스템을 위해 같은
20개 필드를 간결한 JSON 객체로 저장합니다.

**Archive, 조인 및 텍스트 column (7개)**

| Column | Arrow 형식 | 의미 |
| --- | --- | --- |
| <code>row</code> | <code>int64</code> | Archive 생성 시 부여한 0부터 시작하는 행 번호입니다. 공개 vector 파일의 <code>point_id</code>와 같지만, 권장 조인 키는 <code>chunk_id</code>입니다. |
| <code>chunk_id</code> | string | 현재 chunk의 고정 식별자이자 모든 vector 파일과 공유하는 조인 키입니다. 현재 공개본에서는 <code>article_id</code>와도 같습니다. |
| <code>text_original</code> | string | 분할하지 않은 기사의 본문 또는 분할한 기사의 현재 본문 조각입니다. 기사 제목은 앞에 붙지 않습니다. |
| <code>text_for_embedding</code> | string | 모델이 실제로 embedding한 문서 입력문입니다. 기사 제목, 빈 줄, 현재 본문 chunk 순으로 구성하며 빈 부분은 제거합니다. |
| <code>text_preview</code> | string | 빠른 확인을 위한 <code>text_original</code>의 앞 800자입니다. |
| <code>text_for_embedding_preview</code> | string | <code>text_for_embedding</code>의 앞 800자입니다. |
| <code>metadata_json</code> | string (JSON) | 아래 20개 metadata 필드를 간결한 JSON으로 직렬화한 값입니다. 별도의 숨은 필드는 없습니다. |

**펼쳐 놓은 문서·역사 metadata (20개)**

| Metadata field | Arrow 형식 | 출처와 의미 |
| --- | --- | --- |
| <code>article_id</code> | string | 정규화된 기사/chunk 식별자입니다. 분할하지 않으면 원 기사 ID이고, 분할하면 <code>_partNNN</code> 접미사가 붙습니다. |
| <code>record_code</code> | string | 원본 XML과 파일명에서 실록 계열을 식별하는 짧은 코드입니다. 예: <code>waa</code>. |
| <code>record_title</code> | string | 실록 레코드/계열의 제목입니다. 원본 XML에서 가져오거나 내장된 record-code map으로 보완했습니다. |
| <code>article_title</code> | string | XML 서지 정보에서 추출한 기사 단위 제목입니다. |
| <code>date_raw</code> | string | XML의 <code>서기</code> 유형 <code>dateOccured</code>에 기록된 원래 서기 날짜입니다. <code>date</code> 속성을 우선하고 없으면 요소의 텍스트 값을 사용합니다. |
| <code>date</code> | string | <code>date_raw</code> 앞부분에서 정규화한 날짜로, 보통 <code>YYYY</code>, <code>YYYY-MM</code> 또는 <code>YYYY-MM-DD</code>입니다. |
| <code>year</code> | <code>int64</code> | <code>date</code>에서 추출한 네 자리 서기 연도입니다. |
| <code>reign_date</code> | string | <code>재위연도</code> 유형 XML 날짜 요소의 원문 값으로, 왕명과 재위년 등의 표현입니다. |
| <code>ganji</code> | string | <code>간지</code> 유형 XML 날짜 요소의 육십갑자 값입니다. 현재 전체 archive에서 null일 수 있는 유일한 metadata이며, 383,659행 중 250행이 null입니다. |
| <code>subjects</code> | <code>list&lt;string&gt;</code> | 기사 서지 정보의 <code>subjectClass</code> 요소에서 가져온 주제 분류 목록입니다. |
| <code>people</code> | <code>list&lt;string&gt;</code> | 유형이 <code>이름</code>인 XML <code>index</code> 요소의 표시 문자열 목록입니다. |
| <code>people_refs</code> | <code>list&lt;string&gt;</code> | 해당 이름 index의 <code>ref</code> 속성에서 가져온 원본 전거/참조 ID 목록입니다. |
| <code>people_sorts</code> | <code>list&lt;string&gt;</code> | 이름 index의 <code>sort</code> 속성에 들어 있던 원본 정규화·정렬용 값 목록입니다. |
| <code>has_saron</code> | <code>bool</code> | 기사에 유형이 <code>史論</code>인 <code>postScript</code> 요소가 있으면 <code>true</code>, 없으면 <code>false</code>입니다. |
| <code>source_file</code> | string | 원본 XML 파일의 파일명입니다. 로컬 절대경로는 저장하지 않습니다. |
| <code>record_title_source</code> | string | <code>record_title</code>의 출처입니다. 입력 metadata의 값을 유지했으면 <code>source</code>, record-code map으로 보완했으면 <code>code_map</code>입니다. |
| <code>original_article_id</code> | string | 긴 기사를 나누기 전의 원 기사 ID입니다. 한 원 기사에서 나온 모든 chunk가 같은 값을 공유합니다. |
| <code>chunk_index</code> | <code>int64</code> | 원 기사 안에서 현재 chunk의 위치이며 1부터 시작합니다. |
| <code>chunk_total</code> | <code>int64</code> | 원 기사에서 만들어진 전체 chunk 수입니다. |
| <code>chunking</code> | string | 청킹 방식입니다. 분할하지 않은 기사는 <code>article</code>, 문자 수와 overlap을 기준으로 나눈 긴 기사는 <code>split_by_char</code>입니다. |

현재 전체 archive의 문서 <code>metadata_json</code>에는 20개 key가 모든 행에
존재하며, <code>ganji</code>가 없을 때는 JSON <code>null</code>로 표현합니다. Vector
파일의 <code>metadata_json</code>은 이 20개 필드에 <code>chunk_id</code>를 추가한
DB 적재용 복사본이며 null인 필드는 제외합니다. 따라서 <code>ganji</code>가 없는
250개 vector 행에는 해당 key 자체가 없습니다. <code>people</code>,
<code>people_refs</code>, <code>people_sorts</code>는 각각 원본 순서를 유지하며 별도로
중복 제거했으므로, 세 목록의 같은 위치가 항상 한 사람의 1:1 묶음이라고
가정해서는 안 됩니다.

각 <code>*_vectors.parquet</code> 파일의 구조는 다음과 같습니다.

| Column | 형식 | 의미 |
| --- | --- | --- |
| <code>point_id</code> | <code>int64</code> | 0부터 시작하는 고정 행 번호 |
| <code>chunk_id</code> | string | 문서 테이블과 연결하는 조인 키 |
| <code>vector</code> | 고정 길이 <code>float32</code> 목록 | 밀집 embedding |
| <code>metadata_json</code> | string | DB 적재에 사용하는 간결한 JSON metadata |

<code>manifest.json</code>은 모델 식별 정보, vector 차원, distance metric,
정규화 정책, embedding 입력문 구성, 행 수 및 논리적 파일명을 기록합니다.
공개 manifest에는 로컬 경로, 인증 정보, 서비스 endpoint 또는 장비 진단 정보가
들어가면 안 됩니다.

### 코드와 데이터는 어디에 배포하는가?

실행 코드와 대용량 연구 artifact는 다음과 같이 분리합니다.

| 자료 | 배포 위치 | 버전 식별 방법 |
| --- | --- | --- |
| Archive 생성·검증 코드 | 현재 GitHub 저장소 | Git commit 또는 release tag |
| 생성된 문서·vector Parquet 파일 | [Hugging Face · KunhaKIM/AskSillok](https://huggingface.co/datasets/KunhaKIM/AskSillok) | Dataset commit 또는 release tag |
| Adapted embedding 모델 또는 LoRA adapter | [Hugging Face 모델 컬렉션](https://huggingface.co/collections/bde31/sillok-retrieval-6b1fa06fbd067548dbe32631) | Model commit 또는 release tag |

따라서 GitHub는 재현에 필요한 **코드 저장소**이고, dataset 저장소는 내려받아
사용하는 **연구 artifact 저장소**입니다. 아직 공개되지 않은 주소를 공개된
자료처럼 미리 적지 않습니다.

공개할 때는 모델 크기별 archive 하나를 독립적으로 검증할 수 있는 단위로
유지합니다.

~~~text
qwen3_06b/
  manifest.json
  documents.parquet
  base_vectors.parquet
  lora_vectors.parquet
  archive_checksums.json
~~~

한 모델 크기의 base vector와 adapted vector는 하나의
<code>documents.parquet</code>를 공유합니다. 서로 다른 모델 크기는 같은 dataset
저장소의 별도 하위 디렉터리에 둘 수 있습니다. 이렇게 하면 단순한
<code>chunk_id</code> 조인을 유지하면서 각 디렉터리를 독립적으로 내려받아 검증할
수 있습니다. Checksum은 공개할 data 파일이 모두 확정된 뒤에 생성합니다.

내부 작업용 archive를 그대로 upload해서는 안 됩니다. 배포용 디렉터리는 공개
코드로 새로 생성하거나 재변환하고, <code>validate_archive.py</code>를 통과하며,
<code>schema_version = 1.0.0</code>인 공개 manifest를 포함해야 합니다. 이렇게
해야 이전 형식의 manifest나 로컬 실행 정보가 공개 metadata에 섞이는 것을 막을
수 있습니다.

### 코드는 어떻게 작동하는가?

~~~text
기사 단위 JSONL
  -> code/prepare_chunks.py
  -> 정제된 chunk JSONL
  -> code/build_local_archive.py       (로컬 0.6B 또는 4B 모델)
     또는 code/build_api_archive.py    (8B embedding API)
  -> documents.parquet + vector Parquet 파일 + manifest.json
  -> code/validate_archive.py
  -> 연구자가 선택한 vector database로 적재
~~~

주요 스크립트의 역할은 다음과 같습니다.

| 스크립트 | 입력 | 출력 |
| --- | --- | --- |
| <code>prepare_chunks.py</code> | 기사 단위 JSONL | 정규화하고 분할한 chunk JSONL |
| <code>build_local_archive.py</code> | 정제 chunk, base 모델, 선택적 adapter | 범용 문서 및 vector Parquet |
| <code>build_api_archive.py</code> | 정제 chunk와 embedding API | 범용 문서 및 vector Parquet |
| <code>validate_archive.py</code> | 완성된 archive 디렉터리 | Schema, 행 순서, vector 및 개인정보 검사 결과 |
| <code>generate_checksums.py</code> | 최종 공개 파일 | 상대경로 기반 SHA-256 목록 |

기본 생성 과정에는 vector database가 필요하지 않습니다. 과거 0.6B와 4B
artifact 생성에 사용했던 Qdrant 코드는 생성 이력 확인을 위해
<code>code/provenance/legacy_qdrant/</code>에만 보존합니다.

### 실제 검색에서는 어떻게 사용하는가?

대상 vector database의 loader는 일반적으로 다음 작업을 수행합니다. 대상
시스템이 해당 vector 차원과 cosine 유사도 조건을 지원한다면 FAISS, Qdrant,
Milvus, pgvector 또는 S3 Vectors 등에 적재할 수 있습니다.

~~~text
*_vectors.parquet에서 한 행 읽기
  -> chunk_id를 database key로 사용
  -> vector를 float32로 저장
  -> metadata_json을 payload로 저장
~~~

질문을 검색할 때는 다음 흐름을 따릅니다.

~~~text
역사 질문
  -> 같은 model variant와 query instruction으로 질문 embedding
  -> query vector 정규화
  -> cosine 최근접 이웃 검색
  -> chunk_id 목록 반환
  -> documents.parquet와 chunk_id로 조인
  -> 실록 원문과 metadata 반환
  -> 필요한 경우 선택한 원문을 RAG 답변 생성기에 전달
~~~

Base 질문 vector는 base 문서 vector를 검색해야 하고 adapted 질문 vector는
해당 adapted 문서 vector를 검색해야 합니다. 서로 다른 encoder로 만든 질문과
문서 vector를 혼합하면 모델 비교가 성립하지 않습니다.

### 최소 코드 실행 절차

기록된 Python 환경을 설치합니다.

~~~bash
python -m venv .venv
python -m pip install -r requirements.txt
~~~

Chunk를 정제합니다.

~~~bash
python code/prepare_chunks.py \
  --input-dir external/source_chunks \
  --output-dir work/chunks \
  --max-chars 2000 \
  --overlap-chars 200 \
  --codes all
~~~

로컬 0.6B base archive를 생성합니다.

~~~bash
python code/build_local_archive.py \
  --chunks-dir work/chunks \
  --output-dir work/archive_06b \
  --archive-name sillok_qwen3_06b \
  --base-model Qwen/Qwen3-Embedding-0.6B \
  --model-revision MODEL_COMMIT \
  --expected-dimension 1024 \
  --variant base
~~~

생성 결과를 검증합니다.

~~~bash
python code/validate_archive.py work/archive_06b --sample-size 100
~~~

전체 명령과 수치 재현성 관련 설명은
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)를 참고하십시오.

### 저장소 구조

~~~text
code/          전처리, archive 생성, 검증 및 과거 생성 이력
configs/       공개한 모델 및 archive 설정값
schemas/       Manifest schema와 Parquet field 설명
docs/          코드 사용법, 수치 재현성 및 개인정보 보호 절차
~~~

### 이 코드 공개본에 포함된 것

| 자료 | 현재 포함 범위 |
| --- | --- |
| 범용 archive 코드 | 기사 JSONL 청킹, 로컬/API vector 생성, Parquet archive 구성, 검증 및 checksum 생성 스크립트 |
| 설정 파일 | Base 모델명, 차원, 입력문 구성, query instruction, 청킹 설정 및 예상 행 수 |
| Schema와 문서 | Manifest schema, Parquet field 설명, 전체 metadata 사전, 코드 사용법, 수치 재현성 설명 및 개인정보 보호 기준 |
| 과거 생성 이력 코드 | 이전 Qdrant 생성·변환 코드를 <code>code/provenance/legacy_qdrant/</code>에 격리해 보존. 범용 workflow에는 필요하지 않음 |
| 생성된 Parquet data | [Hugging Face · KunhaKIM/AskSillok](https://huggingface.co/datasets/KunhaKIM/AskSillok) |

### 라이선스

별도로 명시하지 않은 경우 이 디렉터리의 코드와 문서에는 Apache License 2.0을
적용합니다. 자세한 내용은 [LICENSE](../LICENSE)와 [NOTICE](../NOTICE)를
참고하십시오.

이 선언은 조선왕조실록 원문, 외부 모델 또는 생성된 vector dataset의 이용
조건을 Apache-2.0으로 변경하지 않습니다. 각각의 이용 조건은 관련 데이터 및
모델 문서에 기재합니다.

[Go to English](#english) · [맨 위로](#asksillok-portable-vector-archive)
