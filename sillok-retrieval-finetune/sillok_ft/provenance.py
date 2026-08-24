"""Provenance records written alongside every run.

Each run directory receives `run.json` (identity, code state, dataset
fingerprint, status) and `config_resolved.json` (the config after overlay merge
and overrides, plus how it was produced). Together they answer, months later,
which code and which data produced a given set of weights.

Only standard-library modules are used, so these records can be built and
inspected on a machine with no GPU stack installed.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

RUN_SCHEMA = "sillok-ft.run.v1"


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def capture_env() -> dict:
    """Record the GPU, driver, and library versions the run actually used."""
    env = {
        "gpu_name": None, "gpu_mem_total": None, "driver": None,
        "torch": None, "cuda": None, "transformers": None, "peft": None,
        "flash_attn": None, "python": sys.version.split()[0],
        "timestamp_iso": now_iso(),
    }
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"], text=True, timeout=5)
        name, mem, driver = [p.strip() for p in out.strip().splitlines()[0].split(",")]
        env["gpu_name"], env["gpu_mem_total"], env["driver"] = name, mem, driver
    except Exception:
        pass
    try:
        import torch
        env["torch"] = torch.__version__
        env["cuda"] = torch.version.cuda
        if env["gpu_name"] is None and torch.cuda.is_available():
            env["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    for module in ("transformers", "peft", "flash_attn"):
        try:
            env[module] = getattr(__import__(module), "__version__", "unknown")
        except Exception:
            env[module] = None
    return env


def capture_git(base_dir: Path | str) -> dict:
    """Record the commit the run was launched from, and whether it was dirty."""
    info = {"git_commit": None, "dirty": None, "branch": None}
    try:
        def git(args):
            return subprocess.check_output(
                ["git", *args], cwd=str(base_dir), text=True,
                stderr=subprocess.DEVNULL, timeout=5).strip()
        info["git_commit"] = git(["rev-parse", "HEAD"])
        info["dirty"] = bool(git(["status", "--porcelain"]))
        info["branch"] = git(["rev-parse", "--abbrev-ref", "HEAD"])
    except Exception:
        pass
    return info


def dataset_provenance(data_dir: Path | str, filenames: tuple[str, ...]) -> dict:
    """Fingerprint the data files a run read, by size and SHA-256."""
    directory = Path(data_dir)
    info = {"dir": str(directory), "present": directory.exists(), "files": {}}
    for name in filenames:
        path = directory / name
        if not path.exists():
            info["files"][name] = None
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        info["files"][name] = {"sha256": digest.hexdigest(),
                               "size_bytes": path.stat().st_size}
    return info


def write_config_resolved(out_dir: Path, cfg: dict, provenance: dict) -> Path:
    payload = dict(cfg)
    payload["_provenance"] = provenance
    path = Path(out_dir) / "config_resolved.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str),
                    encoding="utf-8")
    return path


def build_run_json(*, experiment: str, tag: str, run_id: str, cfg_sha8: str,
                   kind: str, seed, git: dict, dataset: dict, config_path: str,
                   base_file: str | None, override: str | None, out_dir: str,
                   started: str, ended: str | None, status: str) -> dict:
    return {
        "schema": RUN_SCHEMA,
        "experiment": experiment, "tag": tag, "run_id": run_id,
        "kind": kind, "cfg_sha8": cfg_sha8, "seed": seed,
        "code": git,
        "dataset": dataset,
        "config_path": config_path, "base_file": base_file, "override": override,
        "out_dir": out_dir,
        "started": started, "ended": ended, "status": status,
    }


def write_run_json(out_dir: Path, payload: dict) -> Path:
    path = Path(out_dir) / "run.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str),
                    encoding="utf-8")
    return path


def provenance_block(*, config_path: str, base_file: str | None, override: str | None,
                     run_id: str, cfg_sha8: str, git: dict, dataset: dict,
                     started: str) -> dict:
    return {
        "config_path": config_path, "base_file": base_file, "override": override,
        "run_id": run_id, "cfg_sha8": cfg_sha8,
        "code": git, "dataset": dataset, "started": started,
    }
