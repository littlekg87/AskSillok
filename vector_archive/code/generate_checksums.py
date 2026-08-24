"""Generate a path-safe JSON checksum inventory for released artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory(root: Path, patterns: list[str]) -> dict:
    paths: set[Path] = set()
    for pattern in patterns:
        paths.update(path for path in root.rglob(pattern) if path.is_file())
    files = []
    for path in sorted(paths, key=lambda item: item.relative_to(root).as_posix()):
        files.append(
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return {
        "algorithm": "SHA-256",
        "path_base": "release root",
        "files": files,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", help="Directory whose files will be inventoried.")
    parser.add_argument("output", help="Destination JSON file.")
    parser.add_argument(
        "--patterns",
        nargs="+",
        default=["*.parquet", "manifest.json"],
        help="Recursive glob patterns relative to root.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    output = Path(args.output)
    result = inventory(root, args.patterns)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(result['files'])} checksums to {output.name}")


if __name__ == "__main__":
    main()
