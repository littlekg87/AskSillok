"""Config loading, validation, and run identity.

A config is a flat YAML mapping. An overlay may name a sibling file with `_base:`
and override individual keys; that is the only inheritance mechanism.

Run identity
------------
`run_id = "<experiment>-<tag>-<cfg_sha8>"` where `cfg_sha8` is a hash of the
resolved config with purely operational keys excluded. Two consequences:

* Re-running the same config resolves to the same output directory, so an
  interrupted run resumes instead of starting over.
* Changing any hyperparameter (seed included) yields a new directory, so runs
  can never silently overwrite each other.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

# Keys excluded from the config hash: they change where a run writes or how
# often it checkpoints, never the resulting weights.
HASH_EXCLUDE = frozenset({
    "out_dir", "tag", "experiment", "resume", "save_every", "kind",
})

# YAML 1.1 parses exponent literals without a decimal point (`6e-5`) as strings,
# which would silently feed a str to the optimizer. Force these to float.
NUMERIC_KEYS = frozenset({"lr", "tau", "weight_decay", "warmup_ratio", "grad_clip"})

REQUIRED_KEYS = (
    "model_name", "data_dir", "eval_dir",
    "dtype", "attn_impl", "grad_checkpoint",
    "lora_r", "lora_alpha", "lora_target", "use_rslora", "use_dora",
    "doc_seq", "query_seq", "eval_doc_seq",
    "lr", "weight_decay", "warmup_ratio", "grad_clip", "tau",
    "micro_batch", "grad_accum", "seed",
    "eval_every", "dev_eval_n",
)

DEFAULTS = {
    "epochs": 1.0,
    "train_steps": 0,      # > 0 overrides `epochs`
    "save_adapter": True,
    "save_every": 0,       # > 0 enables periodic snapshots + resumable checkpoints
    "resume": "auto",      # "auto" | "never"
    "kind": "train",
    "eval_query_n": 0,     # > 0 caps the final evaluation (smoke runs only)
    "eval_corpus_n": 0,
}


def load_config(config_path: str | Path, override: str | None = None) -> dict:
    """Resolve a config file into a plain dict.

    `override` is a comma-separated `key=value` list applied after the overlay
    merge. Each value is cast to the type of the value it replaces.
    """
    cfg_path = Path(config_path)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    if not cfg_path.exists():
        raise FileNotFoundError(f"config not found: {cfg_path}")

    overlay = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    base_name = overlay.pop("_base", None)
    if base_name:
        base_path = cfg_path.parent / base_name
        if not base_path.exists():
            raise FileNotFoundError(f"base config not found: {base_path}")
        cfg: dict = yaml.safe_load(base_path.read_text(encoding="utf-8")) or {}
        cfg.update(overlay)
    else:
        cfg = overlay

    for key, value in DEFAULTS.items():
        cfg.setdefault(key, value)

    if override:
        for pair in override.split(","):
            if not pair.strip():
                continue
            if "=" not in pair:
                raise ValueError(f"override must be key=value, got {pair!r}")
            key, value = pair.split("=", 1)
            key, value = key.strip(), value.strip()
            cfg[key] = _cast_like(cfg.get(key), value)

    coerce_numeric(cfg)
    return cfg


def coerce_numeric(cfg: dict) -> dict:
    """Cast NUMERIC_KEYS to float in place when YAML handed us a string."""
    for key in NUMERIC_KEYS:
        value = cfg.get(key)
        if isinstance(value, str):
            try:
                cfg[key] = float(value)
            except ValueError:
                pass
    return cfg


def _cast_like(current, value: str):
    if isinstance(current, bool):
        return value.lower() in ("1", "true", "yes", "on")
    if isinstance(current, int):
        try:
            return int(value)
        except ValueError:
            return float(value)
    if isinstance(current, float):
        return float(value)
    return value


def validate(cfg: dict) -> None:
    """Fail fast on a config that would crash mid-run or train the wrong thing."""
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise KeyError(f"config is missing required keys: {', '.join(missing)}")
    if int(cfg["micro_batch"]) < 1 or int(cfg["grad_accum"]) < 1:
        raise ValueError("micro_batch and grad_accum must both be >= 1")
    if float(cfg["tau"]) <= 0:
        raise ValueError("tau (InfoNCE temperature) must be > 0")
    if not 0.0 <= float(cfg["warmup_ratio"]) < 1.0:
        raise ValueError("warmup_ratio must be in [0, 1)")
    if int(cfg["train_steps"]) <= 0 and float(cfg["epochs"]) <= 0:
        raise ValueError("set either epochs > 0 or train_steps > 0")
    if not isinstance(cfg["lora_target"], (list, tuple)) or not cfg["lora_target"]:
        raise ValueError("lora_target must be a non-empty list of module names")


def cfg_hash(cfg: dict, exclude=HASH_EXCLUDE) -> str:
    """Stable 8-hex fingerprint of the hyperparameters that shape the weights."""
    payload = {k: v for k, v in cfg.items() if k not in exclude}
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:8]


def experiment_of(cfg: dict, config_path: str | Path | None = None) -> str:
    """Grouping key for a run: explicit `experiment:`, else the config filename."""
    if cfg.get("experiment"):
        return str(cfg["experiment"])
    return Path(config_path).stem if config_path else "run"


def tag_of(cfg: dict, config_path: str | Path | None = None) -> str:
    if cfg.get("tag"):
        return str(cfg["tag"])
    return Path(config_path).stem if config_path else "run"


def run_meta(cfg: dict, config_path: str | Path | None = None,
             base_dir: Path | str = REPO_ROOT) -> dict:
    """Resolve `{experiment, tag, cfg_sha8, run_id, out_dir}` for a config."""
    base_dir = Path(base_dir)
    experiment = experiment_of(cfg, config_path)
    tag = tag_of(cfg, config_path)
    sha8 = cfg_hash(cfg)
    rid = f"{experiment}-{tag}-{sha8}"
    if cfg.get("out_dir"):
        out = Path(cfg["out_dir"])
        if not out.is_absolute():
            out = base_dir / out
    else:
        out = base_dir / "runs" / experiment / rid
    return {"experiment": experiment, "tag": tag, "cfg_sha8": sha8,
            "run_id": rid, "out_dir": out}


def base_file_of(config_path: str | Path) -> str | None:
    """Absolute path of the `_base:` file an overlay merges, or None."""
    path = Path(config_path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    try:
        overlay = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return None
    base = overlay.get("_base")
    return str(path.parent / base) if base else None


def resolve_path(value: str | Path, base_dir: Path | str = REPO_ROOT) -> Path:
    """Interpret a config path relative to the repository root."""
    path = Path(value)
    return path if path.is_absolute() else Path(base_dir) / path
