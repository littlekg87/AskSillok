"""Adapter snapshots, resumable checkpoints, and the adapter manifest.

A run writes three kinds of weight artifact:

`adapter/`                the adapter as it stood when training finished.
`adapters/step_NNNNNN/`   permanent snapshots taken every `save_every` steps,
                          which is what makes a per-checkpoint quality curve
                          possible after the fact.
`checkpoint/`             a single overwritten directory holding the adapter,
                          optimizer, scheduler, step counter, and RNG state.
                          It exists only to survive an interrupted run and is
                          deleted once training completes.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

ADAPTER_FILE = "adapter_model.safetensors"
MANIFEST_SCHEMA = "sillok-ft.adapter-manifest.v1"


# --------------------------------------------------------------------------
# RNG state
# --------------------------------------------------------------------------
def rng_state() -> dict:
    import random
    import numpy as np
    import torch
    state = {"python": random.getstate(),
             "numpy": np.random.get_state(),
             "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state) -> None:
    if not state:
        return
    import random
    import numpy as np
    import torch
    try:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        if state.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda"])
    except Exception as exc:
        print(f"[resume] could not fully restore RNG state, continuing: {exc}")


# --------------------------------------------------------------------------
# Snapshots and checkpoints
# --------------------------------------------------------------------------
def save_snapshot(model, out_dir: Path, step: int) -> Path:
    """Write a permanent adapter snapshot for `step`."""
    target = Path(out_dir) / "adapters" / f"step_{step:06d}"
    target.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(target))
    return target


def save_checkpoint(out_dir: Path, model, optimizer, scheduler, dataset,
                    step: int, stats: dict) -> None:
    """Overwrite the resume checkpoint.

    The trainer state is written to a temporary file and moved into place, so an
    interruption during the write leaves the previous checkpoint intact.
    """
    import torch
    ckpt = Path(out_dir) / "checkpoint"
    ckpt.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt / "adapter"))
    tmp = ckpt / "trainer_state.pt.tmp"
    torch.save({
        "step": step,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rng": rng_state(),
        "dataset_rng": dataset.rng.getstate(),
        "stats": stats,
    }, str(tmp))
    os.replace(str(tmp), str(ckpt / "trainer_state.pt"))


def load_checkpoint(out_dir: Path, model, optimizer, scheduler, dataset):
    """Restore a checkpoint if one exists. Returns `(step, stats)`, `(0, None)` if not."""
    import torch
    ckpt = Path(out_dir) / "checkpoint"
    state_file = ckpt / "trainer_state.pt"
    if not state_file.exists():
        return 0, None
    try:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        adapter = ckpt / "adapter" / ADAPTER_FILE
        if adapter.exists():
            set_peft_model_state_dict(model, load_file(str(adapter)))
        state = torch.load(str(state_file), map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        set_rng_state(state.get("rng"))
        if state.get("dataset_rng") is not None:
            try:
                dataset.rng.setstate(state["dataset_rng"])
            except Exception:
                pass
        return int(state["step"]), state.get("stats")
    except Exception as exc:
        print(f"[resume] checkpoint unreadable, starting from scratch: {exc}")
        return 0, None


def clear_checkpoint(out_dir: Path) -> None:
    ckpt = Path(out_dir) / "checkpoint"
    if ckpt.exists():
        shutil.rmtree(ckpt, ignore_errors=True)


# --------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------
def sha256_file(path: Path, chunk: int = 1 << 20) -> str | None:
    path = Path(path)
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _parse_step(name: str) -> int | None:
    if name.startswith("step_"):
        try:
            return int(name.split("_", 1)[1])
        except ValueError:
            return None
    return None


def _nearest_at_or_below(index: dict, step: int):
    keys = [k for k in index if k <= step]
    return index[max(keys)] if keys else None


def build_manifest(run_dir: Path | str, write: bool = True) -> dict:
    """Index every adapter in a run with the step, loss, and dev score it carries.

    This answers "which snapshot was the best one?" from metadata alone, without
    loading any weights.
    """
    run_dir = Path(run_dir)
    adapters_dir = run_dir / "adapters"

    step_index: dict[int, dict] = {}
    log_path = run_dir / "train_log.jsonl"
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except Exception:
                continue
            if "step" in record and "lr" in record:   # a step record, not a dev record
                step_index[int(record["step"])] = {
                    "lr": record.get("lr"), "loss": record.get("loss"),
                    "grad_norm": record.get("grad_norm")}

    metrics = {}
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            metrics = {}
    dev_index = {int(e["step"]): e.get("R@1")
                 for e in ((metrics.get("quality") or {}).get("dev_trajectory") or [])
                 if "step" in e}

    candidates = []
    if adapters_dir.exists():
        candidates += sorted(p for p in adapters_dir.glob("step_*") if p.is_dir())
    if (run_dir / "adapter").is_dir():
        candidates.append(run_dir / "adapter")

    entries = []
    for directory in candidates:
        step = _parse_step(directory.name)
        stats = step_index.get(step) if step is not None else None
        dev_r1 = dev_index.get(step) if step is not None else None
        if step is not None:
            if dev_r1 is None:
                dev_r1 = _nearest_at_or_below(dev_index, step)
            if stats is None:
                stats = _nearest_at_or_below(step_index, step)
        stats = stats or {}
        adapter_file = directory / ADAPTER_FILE
        entries.append({
            "name": directory.name,
            "step": step,
            "lr": stats.get("lr"),
            "loss": stats.get("loss"),
            "dev_R@1": dev_r1,
            "sha256": sha256_file(adapter_file),
            "path": str(directory.relative_to(run_dir)),
            "size_bytes": adapter_file.stat().st_size if adapter_file.exists() else None,
            "present": adapter_file.exists(),
        })

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "run_id": metrics.get("run_id"),
        "experiment": metrics.get("experiment"),
        "n": len(entries),
        "adapters": entries,
    }
    if write:
        adapters_dir.mkdir(parents=True, exist_ok=True)
        (adapters_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8")
    return manifest


def load_manifest(run_dir: Path | str) -> dict | None:
    path = Path(run_dir) / "adapters" / "manifest.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def best_adapter(manifest: dict, metric: str = "dev_R@1") -> dict | None:
    """The snapshot with the highest value of `metric`, or None if unscored."""
    scored = [a for a in manifest.get("adapters", [])
              if a.get(metric) is not None and a.get("step") is not None]
    return max(scored, key=lambda a: a[metric]) if scored else None
