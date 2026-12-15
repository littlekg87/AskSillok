<a id="top"></a>

# AskSillok — AI Chatbot for the Joseon Annals

**조선왕조실록 AI 챗봇 · 실록 RAG | Korean history through source-based AI search**

Ask questions about Korean history. Explore the **Annals of the Joseon Dynasty** with AI and follow the cited records behind each answer.

조선왕조실록에 질문하고, 답변의 근거가 되는 실록 기사와 출처를 확인하세요.

**공동연구진 · Research team**

김근하 (Kunha Kim) · 이시헌 (Siheon Lee) · 박정희 (JeongHee Park) · 김병준 (Byungjun Kim) · 우동현 (Donghyun Woo)

## [🚀 Try AskSillok in English →](https://beta.asksillok.com/?lang=en) · [한국어로 시작하기 →](https://beta.asksillok.com/)

**Live service / 서비스 URL: [beta.asksillok.com](https://beta.asksillok.com/)** · Beta · English / 한국어

[English introduction](#service-english) · [한국어 서비스 소개](#service) · [English research documentation](#english) · [한국어 연구 문서](#korean)

## 연구 자료 안내 · Research resources

| 자료 / Resource | 공개 위치 / Where to find it |
|---|---|
| 학습·검증·시험 데이터 및 코드 / Training, validation and test data with code | [GitHub · Fine-tuning](https://github.com/littlekg87/AskSillok/tree/main/sillok-retrieval-finetune) · [벡터 생성·검증 / Archive tools](https://github.com/littlekg87/AskSillok/tree/main/vector_archive) |
| 전문가 평가 / Expert evaluation | [GitHub · 한국어 질문 50개, 검색 결과 4,000건, 익명 평점 40,000건 및 재현 코드 / 50 questions, 4,000 results, 40,000 ratings and analysis code](https://github.com/littlekg87/AskSillok/tree/main/expert_evaluation) |
| 실록 검색 모델 3종 / Three retrieval model repositories | [이시헌 Siheon Lee · Hugging Face collection](https://huggingface.co/collections/bde31/sillok-retrieval-6b1fa06fbd067548dbe32631) |
| 실록 문서·벡터·인명 색인 / Passages, embeddings and person indexes | [김근하 Kunha Kim · Hugging Face dataset · 11 Parquet files](https://huggingface.co/datasets/KunhaKIM/AskSillok/tree/main) |

| 모델 저장소 / Model repository | 벡터 차원 / Dimensions | 데이터 폴더 / Data folder | 전문가 평가 / Expert evaluation |
|---|---:|---|---|
| [sillok-retrieval-0.6B](https://huggingface.co/bde31/sillok-retrieval-0.6B) | 1,024 | [sillok_qwen3_06b](https://huggingface.co/datasets/KunhaKIM/AskSillok/tree/main/sillok_qwen3_06b) · 4 files | 포함 / Yes |
| [sillok-retrieval-4B](https://huggingface.co/bde31/sillok-retrieval-4B) | 2,560 | [sillok_qwen3_4b](https://huggingface.co/datasets/KunhaKIM/AskSillok/tree/main/sillok_qwen3_4b) · 4 files | 포함 / Yes |
| [sillok-retrieval-8B](https://huggingface.co/bde31/sillok-retrieval-8B) | 4,096 | [sillok_qwen3_8b](https://huggingface.co/datasets/KunhaKIM/AskSillok/tree/main/sillok_qwen3_8b) · 3 files | 미포함 / No |

각 폴더에는 같은 실록 구절 383,659개를 담은 문서 파일과 기본 모델 및 LoRA 모델로 각각 만든 벡터 파일이 있습니다. 0.6B와 4B 폴더에는 동일한 인명 색인도 들어 있습니다. [LoRA 어댑터 배포 링크와 체크섬](https://github.com/littlekg87/AskSillok/blob/main/sillok-retrieval-finetune/docs/models.md)

Each folder contains the same 383,659 passages and two sets of document vectors, one from the base encoder and one from its LoRA-adapted counterpart. The 0.6B and 4B folders also include identical copies of the person index. [LoRA adapter links and checksums](https://github.com/littlekg87/AskSillok/blob/main/sillok-retrieval-finetune/docs/models.md)

<a id="service-english"></a>

## Explore Korean history with AskSillok

AskSillok (Ask Sillok) is a **RAG-based AI chatbot for the Annals of the Joseon Dynasty**,
also known as the *Veritable Records of the Chosŏn Dynasty* or the *Joseon Wangjo Sillok* (조선왕조실록).
It connects natural-language questions about people, events, and institutions with historical records and source references.

### Start in English

1. **[Open the English interface](https://beta.asksillok.com/?lang=en).** No local installation or coding setup is needed to use the web service.
2. **Ask a historical question.** Use the examples below as starting points; include a person, reign, or event to make your question more specific.
3. **Read the answer and check its sources.** Review cited articles, select relevant records, and regenerate an answer using your selection.

> How did King Sejong respond to droughts?
>
> How were civil service examinations conducted in the Joseon Dynasty?
>
> What discussions about the Daedong tax system appear in the Annals?

You can switch between English and Korean using the language button at the top of the service.
The English interface helps you navigate the service; linked historical sources may still require Korean or Classical Chinese reading skills.
Check the cited records and their context before using an AI answer in research or a publication.

### How historical RAG works

**Retrieval-augmented generation (RAG)** first retrieves records relevant to a question, then uses those records as context for an AI-generated answer.
AskSillok applies this approach to Korean historical sources, bringing semantic search and source-based question answering to the Joseon Annals.

This repository provides the accompanying **historical RAG research reproducibility packages**:
Qwen3 embedding fine-tuning with LoRA, retrieval evaluation, and portable vector archives.
Students, researchers, and anyone curious about Korean history can start with the live service;
developers and digital humanities researchers can explore the code and methods below.

| What would you like to do? | Start here |
| --- | --- |
| Ask questions about Korean history | [Try AskSillok in English](https://beta.asksillok.com/?lang=en) |
| Reproduce embedding fine-tuning and retrieval evaluation | [Fine-tuning package](sillok-retrieval-finetune/README.md) |
| Build a portable Sillok vector archive | [Vector-archive package](vector_archive/README.md) |
| Consult the original source archive | [National Institute of Korean History: Annals archive](https://sillok.history.go.kr/) |

**Current coverage:** The Annals of Gojong and Sunjong are not yet included in the service's search corpus.
AskSillok is an independent research service using National Institute of Korean History data, not the official Annals website.

---

<a id="service"></a>

## 조선왕조실록 AI로 무엇을 할 수 있나요?

AskSillok(Ask Sillok)은 조선왕조실록 AI 검색과 질의응답을 위한 **RAG 기반 역사 챗봇**입니다.
자연어 질문으로 관련 사료를 찾고, 검색한 기록을 바탕으로 생성한 답변과 출처를 함께 살펴볼 수 있습니다.
한국어와 영어 인터페이스를 제공하며, [영어로 바로 시작](https://beta.asksillok.com/?lang=en)할 수도 있습니다.

- **자연어로 질문하기:** 궁금한 역사적 인물, 사건, 제도를 일상적인 문장으로 질문합니다.
- **관련 실록 기사 탐색하기:** 질문과 관련된 기록을 찾아 사료의 내용을 살펴봅니다.
- **답변의 근거 확인하기:** AI 답변과 함께 제시된 출처를 확인하며 해석의 근거를 검토합니다.

예를 들어 다음과 같은 질문으로 시작할 수 있습니다.

> 세종 때 가뭄에 어떻게 대응했나요?
>
> 조선에서는 과거 시험을 어떻게 운영했나요?
>
> 실록에는 대동법에 관한 어떤 논의가 기록되어 있나요?

AI 답변은 사료를 탐색하는 출발점입니다. 연구나 인용에 활용할 때에는 연결된 기사와 문맥을 직접 확인하세요.

현재 고종실록과 순종실록은 서비스 검색 대상에 포함되지 않습니다.
AskSillok은 국사편찬위원회 자료를 활용한 독립 연구 서비스이며 공식 실록 사이트는 아닙니다.

### 실록 RAG는 어떻게 작동하나요?

RAG(Retrieval-Augmented Generation, 검색 증강 생성)는 질문과 관련된 자료를 검색하고,
그 자료를 답변 생성의 근거로 사용하는 방식입니다. AskSillok의 실록 RAG는 조선왕조실록을
검색 대상으로 삼아 역사 질문과 사료를 연결합니다.

이 저장소는 서비스와 관련된 **역사 RAG 연구 재현 코드**를 공개합니다.
Qwen3 Embedding과 LoRA를 이용한 검색 모델 파인튜닝, 검색 성능 평가,
특정 벡터 데이터베이스에 종속되지 않는 벡터 아카이브 구축 방법을 제공합니다.
웹 서비스를 이용하려면 별도 개발 환경을 설치하지 않고 위 링크로 접속하면 됩니다.
공개 코드와 데이터의 정확한 제공 범위는 아래 연구 문서에서 확인할 수 있습니다.

| 하고 싶은 일 | 바로가기 |
| --- | --- |
| 조선왕조실록 AI 챗봇 사용 | [AskSillok 서비스 열기](https://beta.asksillok.com/) |
| 임베딩 파인튜닝 및 검색 평가 재현 | [파인튜닝 패키지](sillok-retrieval-finetune/README.md) |
| 실록 벡터 아카이브 구축 | [벡터 아카이브 패키지](vector_archive/README.md) |
| 원천 사료 확인 | [국사편찬위원회 조선왕조실록](https://sillok.history.go.kr/) |

---

<a id="korean"></a>

## 한국어

[Go to English](#english)

이 저장소는 조선왕조실록을 대상으로 한 역사 검색 연구의 재현 패키지 세 개를
함께 제공합니다. 각 패키지에서는 실록 자료를 활용한 임베딩 모델 미세조정,
기본 모델과 미세조정 모델의 벡터 아카이브 생성, 전문가 평점을 이용한
검색 성능과 평가자 간 일치도 분석을 재현할 수 있습니다.

이 저장소는 논문 *Fine-Tuned Embeddings in Historical RAG: Benchmark
Performance and Expert Evaluation on the Veritable Records of the Chosŏn
Dynasty*의 연구 재현을 지원합니다.

### 폴더 구성

| 폴더 | 역할 | 상세 문서 |
| --- | --- | --- |
| `sillok-retrieval-finetune/` | 제목–본문 학습 데이터셋을 구축하고, Qwen3 embedding 모델을 LoRA로 파인튜닝하며, 검색 평가를 재현합니다. | [파인튜닝 README 열기](sillok-retrieval-finetune/README.md) |
| `vector_archive/` | 검색용 chunk를 준비하고, FAISS·Qdrant·S3 Vectors 등 특정 DB에 종속되지 않는 Parquet vector archive를 생성·검증하고 checksum을 만듭니다. | [Vector archive README 열기](vector_archive/README.md) |
| `expert_evaluation/` | 한국어 질문 50개와 전문가 10명의 익명 평점 40,000건으로 검색 성능과 평가자 일치도를 재현합니다. | [전문가 평가 보충자료](expert_evaluation/README.md) |

### 학습과 벡터 생성은 어떻게 연결되는가?

```mermaid
flowchart TB
    XML["조선왕조실록 공식 XML<br/>(공공데이터포털에서 별도 다운로드)"]

    subgraph TRAIN["1. 실록 도메인에 맞는 embedding 모델 학습"]
        PAIR["기사 제목-본문 pair 추출"]
        SPLIT["train / dev / test 분할"]
        FT["Qwen3 Embedding + LoRA<br/>파인튜닝"]
        ADAPTER["도메인 적응<br/>LoRA adapter"]
        PAIR --> SPLIT --> FT --> ADAPTER
    end

    subgraph CORPUS["2. 실제 검색 대상 corpus 준비"]
        ARTICLE["기사 단위 JSONL"]
        CHUNK["검색용 chunk<br/>+ 역사 metadata"]
        ARTICLE --> CHUNK
    end

    XML --> PAIR
    XML --> ARTICLE

    subgraph ENCODE["3. 동일한 검색 chunk를 두 모델로 encoding"]
        BASE["Base Qwen3"]
        ADAPTED["Qwen3 + LoRA adapter"]
        BASE_VECTOR["base_vectors.parquet"]
        LORA_VECTOR["lora_vectors.parquet"]
        DOCUMENT["documents.parquet<br/>원문 + metadata"]
        BASE --> BASE_VECTOR
        ADAPTED --> LORA_VECTOR
    end

    CHUNK --> BASE
    CHUNK --> ADAPTED
    CHUNK --> DOCUMENT
    ADAPTER -. adapter 적용 .-> ADAPTED

    subgraph ARCHIVE["4. DB에 종속되지 않는 portable vector archive 생성"]
        PACKAGE["manifest.json<br/>documents.parquet<br/>base / LoRA vectors<br/>checksums"]
    end

    DOCUMENT --> PACKAGE
    BASE_VECTOR --> PACKAGE
    LORA_VECTOR --> PACKAGE
    PACKAGE --> DB["FAISS · Qdrant · S3 Vectors<br/>또는 다른 vector system"]
```

학습과 벡터 생성 패키지는 동일한 역사 원천 자료와 모델 계열을 사용하지만, 중간 데이터의
목적은 서로 다릅니다. 파인튜닝 패키지는 모델 학습과 평가를 위해 제목–본문
pair를 사용합니다. Vector archive 패키지는 이후 검색에 사용할 정제된 검색용
chunk를 embedding합니다. 따라서 파인튜닝의 `train/dev/test` 파일을 그대로
vector archive로 변환하는 구조는 아닙니다.

Portable archive는 문서 metadata와 vector를 Parquet 파일로 보관합니다. 따라서
서비스에 사용할 Vector DB 기술을 바꾸더라도, DB가 달라졌다는 이유만으로
embedding을 다시 생성할 필요가 없습니다.

### 현재 제공하는 항목

| 항목 | 제공 여부 |
| --- | --- |
| 파인튜닝·평가·데이터셋 구축 코드 | `sillok-retrieval-finetune/`에 포함 |
| 가공된 파인튜닝 split과 소규모 테스트 sample | `sillok-retrieval-finetune/data/`에 포함 |
| 파인튜닝한 LoRA adapter | 별도 배포하며 위치와 checksum은 [models.md](sillok-retrieval-finetune/docs/models.md)에 기록 |
| Vector archive 생성·검증 코드, schema, config 및 문서 | `vector_archive/`에 포함 |
| 조선왕조실록 원본 XML archive | 이 저장소에 포함하지 않으며 아래 공식 출처에서 다운로드 |
| 생성된 Parquet vector archive | 0.6B·4B·8B 전체 데이터 다운로드 · [Hugging Face · KunhaKIM/AskSillok](https://huggingface.co/datasets/KunhaKIM/AskSillok) |

### 원천 데이터

공통 원천 자료는 국사편찬위원회가 공개한 조선왕조실록 원문 XML입니다. 원본
XML archive는 이 저장소에 저장하지 않습니다.

- [공공데이터포털 데이터셋 15053647](https://www.data.go.kr/data/15053647/fileData.do)
- [조선왕조실록 공식 사이트](https://sillok.history.go.kr/)

사용한 정확한 원천 데이터 배포본, checksum, 변환 과정, schema, 모델 revision과
재현 명령은 각 하위 패키지 문서에 기록되어 있습니다. 모델 적응을 재현하려면
파인튜닝 패키지부터, 이식 가능한 vector archive 형식과 생성 과정을 확인하려면
vector archive 패키지부터 읽으면 됩니다.

### 라이선스

별도로 명시하지 않은 경우 이 저장소에서 직접 작성한 코드와 문서에는 Apache
License 2.0을 적용합니다. 자세한 내용은 [LICENSE](LICENSE)와
[NOTICE](NOTICE)를 참고하십시오.

이 라이선스는 조선왕조실록 원문, 외부 base model 또는 조선왕조실록에서 파생된
데이터셋의 이용 조건을 변경하지 않습니다. 각각의 이용 조건은 관련 하위 패키지
문서에 기재합니다. 이 저장소 밖에서 별도로 배포하는 파인튜닝 adapter에는 해당
배포물 안에 별도의 라이선스 파일을 포함해야 합니다.

[맨 위로 이동](#top) |
[Go to English](#english)

---

<a id="english"></a>

## English

[한국어로 이동](#korean)

This repository brings together three reproducibility packages for historical
retrieval research on the *Veritable Records of the Chosŏn Dynasty* (the
Sillok). They cover embedding model adaptation, construction of a portable
vector archive for base and adapted models, and analysis of retrieval quality
and agreement from expert ratings.

This repository accompanies the paper *Fine-Tuned Embeddings in Historical
RAG: Benchmark Performance and Expert Evaluation on the Veritable Records of
the Chosŏn Dynasty*.

### Repository layout

| Directory | Role | Documentation |
| --- | --- | --- |
| `sillok-retrieval-finetune/` | Builds the title–body training dataset, fine-tunes Qwen3 embedding models with LoRA, and reproduces retrieval evaluation. | [Open the fine-tuning README](sillok-retrieval-finetune/README.md) |
| `vector_archive/` | Prepares retrieval chunks and builds, validates, and checksums portable Parquet vector archives without binding them to FAISS, Qdrant, S3 Vectors, or another database. | [Open the vector-archive README](vector_archive/README.md) |
| `expert_evaluation/` | Reproduce retrieval metrics and agreement from 50 Korean questions and 40,000 anonymous ratings by ten historians. | [Expert evaluation supplement](expert_evaluation/README.md) |

### How training and vector generation fit together

```mermaid
flowchart TB
    XML["Official Sillok XML<br/>(downloaded separately)"]

    subgraph TRAIN["1. Train an embedding model for the Sillok domain"]
        PAIR["Extract title-body pairs"]
        SPLIT["Create train / dev / test splits"]
        FT["Fine-tune Qwen3 Embedding<br/>with LoRA"]
        ADAPTER["Domain-adapted<br/>LoRA adapter"]
        PAIR --> SPLIT --> FT --> ADAPTER
    end

    subgraph CORPUS["2. Prepare the corpus that will actually be searched"]
        ARTICLE["Article-level JSONL"]
        CHUNK["Retrieval chunks<br/>+ historical metadata"]
        ARTICLE --> CHUNK
    end

    XML --> PAIR
    XML --> ARTICLE

    subgraph ENCODE["3. Encode the same retrieval chunks with both models"]
        BASE["Base Qwen3"]
        ADAPTED["Qwen3 + LoRA adapter"]
        BASE_VECTOR["base_vectors.parquet"]
        LORA_VECTOR["lora_vectors.parquet"]
        DOCUMENT["documents.parquet<br/>text + metadata"]
        BASE --> BASE_VECTOR
        ADAPTED --> LORA_VECTOR
    end

    CHUNK --> BASE
    CHUNK --> ADAPTED
    CHUNK --> DOCUMENT
    ADAPTER -. adapter applied .-> ADAPTED

    subgraph ARCHIVE["4. Build a database-neutral portable vector archive"]
        PACKAGE["manifest.json<br/>documents.parquet<br/>base / LoRA vectors<br/>checksums"]
    end

    DOCUMENT --> PACKAGE
    BASE_VECTOR --> PACKAGE
    LORA_VECTOR --> PACKAGE
    PACKAGE --> DB["FAISS · Qdrant · S3 Vectors<br/>or another vector system"]
```

The training and vector packages share the same historical source and model family, but their
intermediate datasets have different purposes. The fine-tuning package uses
title–body pairs for model training and evaluation. The vector package embeds
prepared retrieval chunks for later search; it does not directly turn the
fine-tuning `train/dev/test` files into the vector archive.

The portable archive keeps document metadata and vectors in Parquet files so
that a researcher can choose or change the serving database without regenerating
the embeddings solely because the database technology changed.

### What is available here

| Item | Availability |
| --- | --- |
| Fine-tuning, evaluation, and dataset-build code | Included in `sillok-retrieval-finetune/` |
| Processed fine-tuning splits and small test samples | Included in `sillok-retrieval-finetune/data/` |
| Fine-tuned LoRA adapters | Distributed separately; locations and checksums are documented in [models.md](sillok-retrieval-finetune/docs/models.md) |
| Vector-archive builders, validators, schemas, configurations, and documentation | Included in `vector_archive/` |
| Original Sillok XML archive | Not redistributed here; download it from the official source below |
| Generated Parquet vector archive | Download the complete 0.6B, 4B and 8B archives · [Hugging Face · KunhaKIM/AskSillok](https://huggingface.co/datasets/KunhaKIM/AskSillok) |

### Source data

The common source is the original-text XML release published by the National
Institute of Korean History. The raw XML archive is not stored in this
repository.

- [Korean Public Data Portal dataset 15053647](https://www.data.go.kr/data/15053647/fileData.do)
- [Official Annals of the Joseon Dynasty website](https://sillok.history.go.kr/)

The exact source release, checksums, transformations, schemas, model revisions,
and reproduction commands are documented inside the relevant component rather
than duplicated here. Start with the fine-tuning package to reproduce model
adaptation, or with the vector-archive package to inspect and build the portable
archive format.

### License

Unless otherwise noted, the original source code and documentation in this
repository are licensed under the Apache License 2.0. See [LICENSE](LICENSE)
and [NOTICE](NOTICE).

This license does not relicense the original Sillok text, third-party base
models, or datasets derived from the Sillok. Their respective terms are
described in the component documentation. Fine-tuned adapters distributed
outside this repository must carry their own license files.

[Back to top](#top) |
[한국어로 이동](#korean)
