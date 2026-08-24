# Privacy and sanitization policy

The public release contains only information required to reproduce or verify
the research artifact.

## Excluded information

- Personal names or account identifiers belonging to project participants
- Home-directory and absolute filesystem paths
- API keys, tokens, token-file locations, and authentication configuration
- Private or operational service endpoints
- Cloud profiles, bucket names, and internal database locations
- Host names, accelerator allocation, health responses, and device snapshots
- Temporary files, smoke-test directories, logs, and execution transcripts

Historical people named in the source corpus are scholarly content, not project
participant metadata. Their inclusion must still comply with the source-data
license and the documented research purpose.

## Information retained for science

- Source corpus identity, version, license, and checksum
- Preprocessing and chunking rules
- Exact model and adapter identifiers and revisions
- Embedding instructions, input-text construction, and maximum sequence length
- Vector dimension, type, normalization, and distance metric
- Stable `chunk_id` mapping and row counts
- Software versions and artifact checksums

## Validation

Run `code/validate_archive.py` against every archive before distribution. Also
review all Markdown, JSON, Python, and configuration files manually. Automated
scans reduce risk but do not prove that a release contains no sensitive
information.
