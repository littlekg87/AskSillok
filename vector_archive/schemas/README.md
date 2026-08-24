# Archive schemas

[English](#english) | [한국어](#korean)

---

<a id="english"></a>

## English

[한국어로 이동](#korean)

The release uses database-neutral Apache Parquet files joined by `chunk_id`.
The filenames below describe one self-contained model-size archive. Generated
Parquet files are distributed separately from the GitHub code repository.

### Distribution unit

A publishable archive directory contains one `manifest.json`, one canonical
`documents.parquet`, one or more matching vector tables, and the final checksum
inventory. Base and adapted vectors of the same dimension share the document
table. Archives with different dimensions remain separate validation units,
even when they are hosted as subdirectories of the same dataset repository.

### `documents.parquet`

The canonical document table contains 27 columns:

- identifiers: `row`, `chunk_id`, `article_id`, `original_article_id`
- text: `text_original`, `text_for_embedding`, and bounded previews
- general metadata: `metadata_json`
- historical metadata: record, title, date, subject, person, and source fields
- chunk metadata: `chunk_index`, `chunk_total`, and `chunking`

`chunk_id` must be unique. `row` is a zero-based stable sequence.

### `*_vectors.parquet`

Each vector table contains:

| Column | Arrow type | Meaning |
| --- | --- | --- |
| `point_id` | `int64` | Zero-based sequence matching document order |
| `chunk_id` | `string` | Stable join key |
| `vector` | `fixed_size_list<float32>[dimension]` | Dense embedding |
| `metadata_json` | `string` | Compact JSON metadata for importers |

Every vector table must contain the same ordered `chunk_id` sequence as
`documents.parquet`. The dimension, distance metric, and normalization policy
are recorded in `manifest.json`.

### Manifest

`archive_manifest.schema.json` defines the public manifest. Paths in a public
manifest are logical file names only. Absolute paths, service endpoints,
authentication details, and device snapshots are forbidden.

[Back to the top](#archive-schemas) | [한국어로 이동](#korean)

---

<a id="korean"></a>

## 한국어

[Go to English](#english)

공개본은 `chunk_id`로 연결되는 DB 독립적 Apache Parquet 파일을 사용합니다.
아래 파일명은 하나의 모델 크기에 대응하는 독립적인 archive 하나를
설명합니다. 생성된 Parquet 파일은 GitHub 코드 저장소와 별도로 배포합니다.

### 배포 단위

공개 가능한 archive 디렉터리 하나에는 `manifest.json` 하나, canonical
`documents.parquet` 하나, 그에 대응하는 vector table 하나 이상과 최종
checksum 목록이 들어갑니다. 차원이 같은 base vector와 adapted vector는
document table을 공유합니다. 차원이 다른 archive는 같은 dataset 저장소의
하위 디렉터리로 제공하더라도 서로 독립된 검증 단위로 유지합니다.

### `documents.parquet`

Canonical document table은 다음 27개 column으로 구성됩니다.

- 식별자: `row`, `chunk_id`, `article_id`, `original_article_id`
- 텍스트: `text_original`, `text_for_embedding`, 길이가 제한된 preview
- 일반 metadata: `metadata_json`
- 역사 metadata: 실록, 제목, 날짜, 주제, 인물 및 원천 관련 field
- chunk metadata: `chunk_index`, `chunk_total`, `chunking`

`chunk_id`는 중복될 수 없습니다. `row`는 0부터 시작하는 안정적인 순번입니다.

### `*_vectors.parquet`

각 vector table은 다음 column을 포함합니다.

| Column | Arrow type | 의미 |
| --- | --- | --- |
| `point_id` | `int64` | document 순서와 일치하는 0부터 시작하는 순번 |
| `chunk_id` | `string` | 변하지 않는 join key |
| `vector` | `fixed_size_list<float32>[dimension]` | Dense embedding |
| `metadata_json` | `string` | Importer를 위한 간결한 JSON metadata |

모든 vector table은 `documents.parquet`와 동일한 순서의 `chunk_id`를 가져야
합니다. Vector 차원, 거리 metric과 정규화 정책은 `manifest.json`에
기록합니다.

### Manifest

`archive_manifest.schema.json`이 공개 manifest 형식을 정의합니다. 공개
manifest의 path에는 논리적인 파일명만 사용할 수 있습니다. 절대경로, service
endpoint, 인증 정보 및 device snapshot은 기록할 수 없습니다.

[맨 위로 이동](#archive-schemas) | [Go to English](#english)
