# Using the released code

## Publication boundary

This GitHub package releases the code needed to construct and validate a
portable archive. Generated Parquet artifacts are not part of the GitHub code
repository. Once a data release exists, it should be published as a versioned
Hugging Face Dataset and identified by an immutable dataset commit or release
tag.

## Input contract

`code/prepare_chunks.py` accepts a directory of article-level JSONL files. Each
input row contains an `id`, `text_original`, `text_for_embedding`, and a
`metadata` object. The input directory and all generated files are supplied at
runtime; host paths are not written to public manifests.

## Step 1: prepare chunks

```bash
python code/prepare_chunks.py \
  --input-dir external/source_chunks \
  --output-dir work/chunks \
  --max-chars 2000 \
  --overlap-chars 200 \
  --codes all
```

## Step 2A: build a local base-model archive

Use an immutable model commit as `MODEL_COMMIT`.

```bash
python code/build_local_archive.py \
  --chunks-dir work/chunks \
  --output-dir work/archive \
  --archive-name sillok_qwen3_06b \
  --base-model Qwen/Qwen3-Embedding-0.6B \
  --model-revision MODEL_COMMIT \
  --expected-dimension 1024 \
  --variant base
```

This writes `documents.parquet`, `base_vectors.parquet`, and `manifest.json`.
The builder also supports optional PEFT adapters through its documented command
line arguments. No vector database is created or required.

The Qdrant-based historical implementation remains under
`code/provenance/legacy_qdrant/` for provenance review only. Vector values
should be compared within a documented numerical tolerance across hardware.
Byte-for-byte Parquet identity is not guaranteed across PyArrow or compression
library versions.

## Step 2B: build a base-model archive through an embeddings API

Set `VECTOR_ARCHIVE_API_TOKEN` in the process environment. Pass the endpoint at
runtime; it is never written to the archive.

```bash
python code/build_api_archive.py \
  --chunks-dir work/chunks \
  --output-dir work/archive \
  --endpoint EMBEDDING_API_URL \
  --base-api-model BASE_MODEL_ALIAS \
  --base-model-id Qwen/Qwen3-Embedding-8B \
  --model-revision MODEL_COMMIT \
  --variant base
```

The API implements `POST /v1/embeddings` and returns indexed embedding objects
in an OpenAI-compatible response body. Provider health data, hardware state,
endpoint URLs, and authentication configuration are excluded from the archive.

## Step 3: validate

```bash
python code/validate_archive.py work/archive --sample-size 100
```

A valid archive returns `status: ok`. Exit code 2 means that the privacy scan
found a value requiring review.

## Step 4: generate an integrity inventory

```bash
python code/generate_checksums.py \
  work/archive \
  work/archive/archive_checksums.json
```

The inventory records paths relative to the selected input directory, byte
sizes, and SHA-256 values; it never records the local root path.

## Step 5: assemble a dataset release

Keep every model-size archive as a self-contained directory:

```text
qwen3_06b/
  manifest.json
  documents.parquet
  base_vectors.parquet
  lora_vectors.parquet
  archive_checksums.json
```

The base and adapted vectors for the same model size share one document table.
If several model sizes are published in one Hugging Face Dataset repository,
place these validation units in separate subdirectories such as `qwen3_06b/`,
`qwen3_4b/`, and `qwen3_8b/`.

Before upload, run the validator against each directory and generate its final
checksum inventory. Do not modify the files after creating the inventory. After
upload, record the immutable dataset commit or release tag in the paper and in
the GitHub README. A branch name such as `main` is not a stable research
reference.

Do not treat an older internal archive as release-ready merely because it has
the same Parquet filenames. Rebuild or re-export it with the released code and
require `schema_version: 1.0.0` plus a successful validator result before
distribution.

The code repository should not duplicate the Parquet artifacts. Likewise, the
dataset repository should link back to the exact GitHub code revision used to
generate the release.
