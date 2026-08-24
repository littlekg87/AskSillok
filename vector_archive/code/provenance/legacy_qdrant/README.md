# Legacy Qdrant provenance

[English](#english) | [한국어](#korean)

---

<a id="english"></a>

## English

[한국어로 이동](#korean)

These scripts preserve the historical 0.6B and 4B experiment path:

```text
prepared chunks -> local Qwen/LoRA -> Qdrant -> portable Parquet archive
```

Qdrant is not part of the public archive format and is not required by the
primary reproduction workflow. New reproductions should use
`code/build_local_archive.py`, which writes the same logical Parquet structure
directly.

The legacy exporter reads trusted local Qdrant SQLite storage and deserializes
stored points with `pickle`. Do not run it on an untrusted database directory.

Install the optional legacy dependency separately:

```bash
python -m pip install -r code/provenance/legacy_qdrant/requirements.txt
```

[Back to the top](#legacy-qdrant-provenance) | [한국어로 이동](#korean)

---

<a id="korean"></a>

## 한국어

[Go to English](#english)

이 script는 과거 0.6B 및 4B 실험에서 사용한 다음 경로를 보존합니다.

```text
준비된 chunk -> local Qwen/LoRA -> Qdrant -> portable Parquet archive
```

Qdrant는 공개 archive 형식의 일부가 아니며, 기본 재현 과정에도 필요하지
않습니다. 새로운 재현에서는 같은 논리적 Parquet 구조를 직접 생성하는
`code/build_local_archive.py`를 사용하십시오.

Legacy exporter는 신뢰할 수 있는 local Qdrant SQLite storage를 읽고 저장된
point를 `pickle`로 역직렬화합니다. 신뢰할 수 없는 database 디렉터리에는
실행하지 마십시오.

선택 사항인 legacy dependency는 다음과 같이 별도로 설치합니다.

```bash
python -m pip install -r code/provenance/legacy_qdrant/requirements.txt
```

[맨 위로 이동](#legacy-qdrant-provenance) | [Go to English](#english)
