# AskSillok · Expert evaluation of historical retrieval

[English](#english) · [한국어](#한국어)

## English

Ten historians judged whether the retrieved Annals entries could support an answer to each of [50 Korean questions](data/questions.csv). Each saw the top 20 results from four encoders for each question. The 4,000 ranked items received 40,000 ratings. An article can appear more than once. The experiment measures retrieval relevance. It covers the Base and LoRA variants of Qwen3-Embedding 0.6B and 4B.

### Panel and study design

All ten evaluators hold doctorates in Korean history and specialize in the Joseon period. The panel includes two specialists each in socioeconomic, religious and political history, and one each in cultural, military, intellectual and diplomatic history. One co-author participated under the same blind protocol. Panel characteristics are reported in aggregate. Random rater codes preserve repeated observations within the study.

Two co-authors specializing in Joseon history devised the questions and categories. They narrowed 12–16 candidates per category to ten, limiting overlap in people and topics. They deliberately included difficult language gaps and easier lexical controls to test where adaptation might help. This purposive sample gives equal weight to each category. Its proportions do not estimate the distribution of user queries.

| IDs | Retrieval challenge |
|---|---|
| Q01 | Interpret concepts specific to Joseon institutions and society |
| Q02 | Connect modern Korean expressions to period vocabulary |
| Q03 | Satisfy multiple constraints such as date, person and event |
| Q04 | Locate an event anchored by a distinctive proper name |
| Q05 | Test direct lexical overlap as a control |

The search covered 383,659 passages from 380,010 articles, including articles used in training. Each encoder ranked passages by vector distance alone. We preserved the top 20 in order, including repeats. Random labels A–D concealed model identity for each evaluator and question. Evaluators saw titles, metadata and links to the official Annals. Distance values were hidden.

Evaluators could judge from the title or open the linked article when uncertain. An entry could provide evidence without answering the whole question. Ratings were 0 (irrelevant), 1 (partly relevant) or 2 (clearly relevant). The original Korean instructions appear below. Individual rationales were not collected.

### Reproduction

Run `python reproduce.py` from this directory with Python 3.9 or later. The script uses the standard library and regenerates the five CSVs in [results](results/) from the three [data files](data/). It requires neither model weights nor network access.

Join [results](data/retrieval_results.csv), [individual scores](data/expert_ratings.csv) and [means](results/mean_ratings.csv) on **question_id + model_name + rank**. Use `question_id` for question text and type. The official `article_id` comes from `sillok_url`. Use `chunk_id` for the [Hugging Face passage archive](https://huggingface.co/datasets/KunhaKIM/AskSillok). Each rater contributes once per slot. Keep repeated articles in their original positions.

* [Table 5 metrics](results/retrieval_metrics.csv) average [per-question values](results/by_question.csv) over 50 questions. Mean relevance averages the 20 slot means. P@1 tests whether the first mean is at least 1. MRR@20 uses the reciprocal rank of the first such hit, or zero. Below-1 share counts the fraction below that threshold.
* nDCG@10 uses linear slot means divided by log₂(rank + 1). For the ideal ranking, pool unique chunks across the four lists for each question. Average repeated scores within each rater, then across raters, and sort descending.
* [Ordinal Krippendorff’s α](results/inter_rater_agreement.csv) uses ten scores per ranked item. Category frequencies are recomputed for each question type. Overall α is 0.758.
* [Table 6 consistency](results/repeated_ratings.csv) groups repeated presentations by rater, question and official article ID. Among 5,630 groups, the maximum minus minimum rating was 0 in 4,905 groups, 1 in 552 and 2 in 173.

## 한국어

역사학자 10명이 [한국어 질문 50개](data/questions.csv)에 답할 때 검색된 실록 기사를 근거로 쓸 수 있는지 평가했습니다. Qwen3-Embedding 0.6B와 4B의 기본 모델과 실록으로 미세조정한 LoRA 모델을 비교했습니다. 질문마다 네 모델의 상위 20건을 각각 평가해 검색 결과 4,000건과 개별 평점 40,000건을 얻었습니다. 같은 기사가 여러 순위에 등장할 수 있습니다.

### 평가자 구성과 질문 설계

평가자 10명 모두 한국사 박사이며 조선시대사를 전공했습니다. 공동저자 1명도 동일한 블라인드 절차로 참여했습니다. 평가자별 익명 코드는 반복 평가 분석에 쓰이며, 학위와 세부 전공은 집단 단위로 공개합니다.

| 세부 전공 | 인원 |
|---|---:|
| 사회경제사 | 2 |
| 종교사 | 2 |
| 정치사 | 2 |
| 문화사 | 1 |
| 군사사 | 1 |
| 사상사 | 1 |
| 외교사 | 1 |

조선시대사를 연구하는 공동저자 두 명이 검색에 필요한 능력을 다섯 유형으로 나누고 한국어 질문을 작성했습니다. 유형별 후보 12~16개에서 인물과 주제의 중복을 줄여 각 10개를 골랐습니다. 추가 학습의 효과를 살펴보기 위해 현대어와 당대어의 차이가 큰 질문과 표현이 직접 겹치는 대조 질문을 함께 구성했습니다. 유형별 비중은 실험 설계에 따라 동일하게 정했습니다.

| 질문 번호 | 유형 | 선정 기준 |
|---|---|---|
| Q01 | 조선시대 특수 개념 | 조선의 제도와 사회에 특유한 개념을 이해해야 하는 질문 |
| Q02 | 현대어·당대어 불일치 | 현대 한국어 표현을 당대의 어휘와 연결해야 하는 질문 |
| Q03 | 복합 조건형 | 시기·인물·사건 등 여러 조건을 함께 충족해야 하는 질문 |
| Q04 | 고유명사 한정형 | 뚜렷한 고유명사를 단서로 특정 사건을 찾는 질문 |
| Q05 | 표면 일치 대조군 | 핵심어가 본문과 직접 겹치는 질문 |

### 평가 절차와 실제 화면의 판정 지침

검색 대상은 학습에 사용한 기사를 포함한 380,010건의 기사에서 만든 383,659개 문서 조각입니다. 각 모델이 벡터 거리순으로 반환한 상위 20건을 중복까지 그대로 제시했습니다. 평가자와 질문의 조합마다 모델을 A~D로 무작위 배정하고 거리 수치는 숨겼습니다. 평가자는 기사 제목, 메타데이터와 공식 실록 링크를 볼 수 있었습니다.

> 기사가 질문에 대한 완벽한 정답이 아니어도 괜찮습니다.
> 질문에 답변을 만들 때 근거로 활용할 만한 기사인지 판단해 주세요.
> 예를 들어 사화의 원인과 결과를 묻는 질문이라면, 꼭 원인과 결과를 직접 설명하는 기사만 고를 필요는 없습니다.
> 사화의 원인과 결과를 설명할 때 근거로 활용할 만한 기사라면 관련성이 있다고 판단하면 됩니다.
> 기사 제목만 보고 판단해도 괜찮습니다.
> 제목만으로 관련성을 판단하기 어려운 경우에는 실록 페이지를 새 탭으로 열어 기사 내용을 확인한 뒤 판정해 주세요.
> 각 기사는 0 무관, 1 부분적 관련, 2 명확히 적합 중 하나로 판정합니다.

개별 판단 사유는 수집하지 않았습니다.

### 데이터 연결과 통계 재현

이 폴더에서 Python 3.9 이상으로 `python reproduce.py`를 실행하면 표준 라이브러리만으로 [결과 파일 5개](results/)를 다시 만듭니다.

[검색 결과](data/retrieval_results.csv), [개별 평점](data/expert_ratings.csv), [평균 점수](results/mean_ratings.csv)는 **질문 번호(question_id)·모델명(model_name)·순위(rank)** 세 열로 연결합니다. 질문 문구와 유형은 질문 번호로 찾습니다. 공식 기사 링크에서 추출한 `article_id`는 기사 단위 분석에, `chunk_id`는 [Hugging Face 문서](https://huggingface.co/datasets/KunhaKIM/AskSillok)와의 연결에 사용합니다.

* [논문 표 5](results/retrieval_metrics.csv)는 [질문별 지표](results/by_question.csv)를 50개 질문에 걸쳐 평균한 값입니다. 순위마다 10명의 평균 평점을 구하고 상위 20건의 평균을 계산합니다. 평균 평점 1점 이상을 관련 기사로 보고, 첫 결과의 관련 여부(P@1), 첫 관련 순위의 역수(MRR@20, 없으면 0), 1점 미만 비율을 계산합니다.
* nDCG@10은 상위 10건의 순위별 평균 평점을 log₂(순위 + 1)로 나누어 합산하고 이상적인 순위의 합으로 나눕니다. 이상적인 순위는 질문별로 네 모델의 결과를 합친 뒤 같은 문서 조각에 대한 반복 평점을 평가자별로 먼저 평균하고, 다시 평가자 전체의 평균을 구해 내림차순으로 정합니다.
* [평가자 간 일치도](results/inter_rater_agreement.csv)는 질문·모델·순위 조합마다 평점 10개를 사용해 산출한 순서형 Krippendorff α입니다. 전체는 0.758이며 유형별로 점수 빈도를 새로 계산합니다.
* [논문 표 6](results/repeated_ratings.csv)은 동일 평가자가 같은 질문에서 같은 공식 기사를 여러 번 평가한 5,630묶음을 분석합니다. 최고점과 최저점 차이가 0점인 묶음은 4,905개, 1점은 552개, 2점은 173개입니다.
