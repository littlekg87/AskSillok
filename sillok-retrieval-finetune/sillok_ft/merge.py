#!/usr/bin/env python3
"""Fold a trained LoRA adapter into the base weights.

Training saves adapters only, but inference stacks such as vLLM, ONNX exporters,
and most serving runtimes expect a complete model directory rather than a PEFT
adapter. This produces one:

    python -m sillok_ft.merge --run runs/qwen3-4b/<run_id>
    python -m sillok_ft.merge --run runs/qwen3-4b/<run_id> --which step:600
    python -m sillok_ft.merge --adapter path/to/adapter --out merged/my-model

The adapter's own `adapter_config.json` is the source of truth for rank, alpha,
rsLoRA scaling, and target modules, so the merge cannot silently disagree with
how the adapter was trained.

After merging, the script re-encodes a fixed set of texts with the adapted model
and with the merged model and compares the embeddings. A correct merge is exact
up to the rounding of the storage dtype; a broken one is not close at all.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ADAPTER_FILE = "adapter_model.safetensors"

# Verification probes. The content does not matter beyond covering both sides of
# the task (Korean query text, Classical Chinese document text) and a plain
# ASCII control; what is checked is numerical agreement, not meaning.
PROBE_TEXTS = [
    "임금이 경연에 나아가 강하였다.",
    "사헌부에서 형벌이 지나치게 가혹하다고 아뢰었다.",
    "호조에서 올해의 전세 수납 실태를 보고하였다.",
    "○命禮曹擇入德興大院君廟展拜吉日。",
    "○時, 內外不通。 宣傳官閔震益, 請挺身出外, 傳命於諸道軍中。",
    "The quick brown fox jumps over the lazy dog.",
]


# --------------------------------------------------------------------------
# Path resolution (no torch required, so this half is unit-testable)
# --------------------------------------------------------------------------
def which_slug(which: str) -> str:
    """Turn a `--which` selector into a directory-name suffix."""
    value = (which or "final").strip()
    if value == "final":
        return "final"
    if value.startswith("step:"):
        digits = re.sub(r"\D", "", value.split(":", 1)[1] or "")
        return "step" + (str(int(digits)) if digits else "")
    if value == "best" or value.startswith("best:"):
        return "best"
    return re.sub(r"[^A-Za-z0-9]+", "-", value).strip("-") or "adapter"


def adapter_dir_for(run_dir: Path, which: str, manifest: dict | None = None) -> Path:
    """Resolve `--which` against a run directory.

    `final` is the adapter saved at the end of training, `step:N` a periodic
    snapshot, and `best[:metric]` the highest-scoring snapshot in the manifest.
    """
    run_dir = Path(run_dir)
    value = (which or "final").strip()
    if value == "final":
        return run_dir / "adapter"
    if value.startswith("step:"):
        step = int(re.sub(r"\D", "", value.split(":", 1)[1] or "") or "-1")
        return run_dir / "adapters" / f"step_{step:06d}"
    if value == "best" or value.startswith("best:"):
        metric = value.split(":", 1)[1] if ":" in value else "dev_R@1"
        if not manifest:
            raise ValueError(f"--which {value} needs adapters/manifest.json")
        scored = [a for a in manifest.get("adapters", [])
                  if a.get(metric) is not None and a.get("step") is not None]
        if not scored:
            raise ValueError(f"no snapshot in the manifest carries {metric!r}")
        return run_dir / max(scored, key=lambda a: a[metric])["path"]
    candidate = run_dir / "adapters" / value
    return candidate if candidate.exists() else run_dir / value


def read_base_id(adapter_dir: Path, override: str | None = None) -> str:
    """Base model id, from `--base` if given, else from the adapter's own config."""
    if override:
        return override
    config_path = Path(adapter_dir) / "adapter_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"{config_path} not found; is this an adapter directory?")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    base = config.get("base_model_name_or_path")
    if not base:
        raise ValueError(
            f"{config_path} has no base_model_name_or_path; pass --base explicitly.")
    return base


def default_out_dir(repo: Path, base_id: str, run_id: str, which: str) -> Path:
    base_name = base_id.rstrip("/").split("/")[-1]
    return Path(repo) / "merged" / f"{base_name}__{run_id}__{which_slug(which)}"


def sha256_of(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------
# Merge
# --------------------------------------------------------------------------
def _encode_probes(tokenizer, model, texts, max_seq, device):
    """Encode probes: no prefix, last-token pool, L2-normalized in fp32.

    Only used to compare the adapted model with the merged one, so the two
    are encoded identically; this is not the training-time cast order.
    """
    import torch
    import torch.nn.functional as F
    batch = tokenizer(texts, padding=True, truncation=True, max_length=max_seq,
                      return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**batch, output_hidden_states=False, use_cache=False)
    last_index = batch["attention_mask"].sum(-1) - 1
    hidden = out.last_hidden_state.float()
    pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), last_index]
    return F.normalize(pooled, dim=-1).cpu()


def merge(run_dir: Path | None, adapter_dir: Path, base_id: str, out_dir: Path, *,
          dtype_str: str = "bfloat16", device: str = "auto", attn: str = "eager",
          verify: bool = True, verify_threshold: float | None = None,
          strict: bool = False, max_seq: int = 512) -> dict:
    """Merge `adapter_dir` into `base_id` and save a standalone model to `out_dir`."""
    import torch
    from peft import PeftModel
    from transformers import AutoModel, AutoTokenizer

    dtype = getattr(torch, dtype_str)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if verify_threshold is None:
        # fp32 folds exactly; bf16/fp16 differ by rounding alone, on the order of
        # 1e-3 in cosine. A genuinely wrong merge lands far below either bound.
        verify_threshold = 0.9999 if dtype_str == "float32" else 0.997

    print(f"[merge] base={base_id} dtype={dtype_str} device={device}")
    print(f"[merge] adapter={adapter_dir}")
    tokenizer = AutoTokenizer.from_pretrained(base_id)
    base = AutoModel.from_pretrained(base_id, torch_dtype=dtype,
                                     attn_implementation=attn)
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model.eval().to(device)

    verification = None
    if verify:
        before = _encode_probes(tokenizer, model, PROBE_TEXTS, max_seq, device)

    print("[merge] merge_and_unload(safe_merge=True)")
    merged = model.merge_and_unload(safe_merge=True)
    merged.eval().to(device)

    if verify:
        after = _encode_probes(tokenizer, merged, PROBE_TEXTS, max_seq, device)
        cosine = (before * after).sum(-1)           # both sides are unit vectors
        max_abs_diff = (before - after).abs().max().item()
        verification = {
            "n_texts": len(PROBE_TEXTS),
            "cos_min": float(cosine.min()), "cos_mean": float(cosine.mean()),
            "max_abs_diff": float(max_abs_diff),
            "threshold": verify_threshold,
            "passed": bool(cosine.min() >= verify_threshold),
        }
        print(f"[verify] cos_min={verification['cos_min']:.6f} "
              f"cos_mean={verification['cos_mean']:.6f} "
              f"max|delta|={max_abs_diff:.2e} passed={verification['passed']}")
        if not verification["passed"] and strict:
            raise RuntimeError(
                f"merge verification failed: cos_min={verification['cos_min']:.6f} "
                f"< {verify_threshold}. Nothing was saved (--strict). Check the "
                f"peft version and the dtype.")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[merge] saving to {out_dir}")
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_dir))

    record = _provenance(run_dir, adapter_dir, base_id, out_dir, dtype_str, verification)
    (out_dir / "merge_provenance.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[merge] done: {', '.join(p.name for p in sorted(out_dir.iterdir()))}")
    return record


def _version(module: str) -> str:
    try:
        return __import__(module).__version__
    except Exception:
        return "unknown"


def _provenance(run_dir, adapter_dir, base_id, out_dir, dtype_str, verification) -> dict:
    adapter_dir = Path(adapter_dir)
    adapter_file = adapter_dir / ADAPTER_FILE
    adapter_config = {}
    try:
        raw = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
        adapter_config = {k: raw.get(k) for k in
                          ("r", "lora_alpha", "use_rslora", "use_dora",
                           "target_modules", "peft_type")}
    except Exception:
        pass
    try:
        from .provenance import capture_git
        git = capture_git(REPO_ROOT)
    except Exception:
        git = {}
    return {
        "schema": "sillok-ft.merge.v1",
        "created_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "base_model": base_id,
        "run": _relative(run_dir),
        "run_id": Path(run_dir).name if run_dir else None,
        "adapter_dir": _relative(adapter_dir),
        "adapter_sha256": sha256_of(adapter_file) if adapter_file.exists() else None,
        "adapter_config": adapter_config,
        "dtype": dtype_str,
        "versions": {"torch": _version("torch"),
                     "transformers": _version("transformers"),
                     "peft": _version("peft")},
        "git": git,
        "verify": verification,
        "out_dir": _relative(out_dir),
    }


def _relative(path) -> str | None:
    if path is None:
        return None
    path = Path(path)
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m sillok_ft.merge",
        description="Merge a LoRA adapter into its base model.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", help="a run directory; pick the adapter with --which")
    source.add_argument("--adapter", help="an adapter directory, used directly")
    parser.add_argument("--which", default="final",
                        help="final (default) | best[:metric] | step:<N> | <dir name>")
    parser.add_argument("--base", default=None,
                        help="base model id; defaults to the adapter's own config")
    parser.add_argument("--out", default=None, help="output directory")
    parser.add_argument("--dtype", default="bfloat16",
                        choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--attn", default="eager",
                        help="attention implementation for the verification pass")
    parser.add_argument("--no-verify", dest="verify", action="store_false",
                        help="skip the before/after embedding comparison")
    parser.add_argument("--verify-threshold", type=float, default=None,
                        help="minimum acceptable cosine (default: fp32 0.9999, else 0.997)")
    parser.add_argument("--strict", action="store_true",
                        help="refuse to save if verification fails")
    parser.add_argument("--max-seq", type=int, default=512,
                        help="max length for the verification encodings")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the resolved plan without loading torch")
    args = parser.parse_args(argv)

    if args.adapter:
        adapter_dir = Path(args.adapter)
        adapter_dir = adapter_dir if adapter_dir.is_absolute() else REPO_ROOT / adapter_dir
        run_dir = None
    else:
        run_dir = Path(args.run)
        run_dir = run_dir if run_dir.is_absolute() else REPO_ROOT / run_dir
        manifest = None
        if args.which.startswith("best"):
            from .checkpointing import load_manifest
            manifest = load_manifest(run_dir)
        adapter_dir = adapter_dir_for(run_dir, args.which, manifest)

    if not (adapter_dir / "adapter_config.json").exists():
        sys.exit(f"[error] {adapter_dir} has no adapter_config.json")

    base_id = read_base_id(adapter_dir, args.base)
    run_id = run_dir.name if run_dir else adapter_dir.name
    if args.out:
        out_dir = Path(args.out)
        out_dir = out_dir if out_dir.is_absolute() else REPO_ROOT / out_dir
    else:
        out_dir = default_out_dir(REPO_ROOT, base_id, run_id, args.which)

    print(f"[plan] adapter={_relative(adapter_dir)} which={args.which}")
    print(f"[plan] base={base_id} -> out={_relative(out_dir)} "
          f"(dtype={args.dtype}, verify={args.verify})")
    if args.dry_run:
        print("[plan] dry run, stopping before torch is loaded.")
        return 0

    if not (adapter_dir / ADAPTER_FILE).exists():
        sys.exit(f"[error] {adapter_dir / ADAPTER_FILE} not found")

    merge(run_dir, adapter_dir, base_id, out_dir,
          dtype_str=args.dtype, device=args.device, attn=args.attn,
          verify=args.verify, verify_threshold=args.verify_threshold,
          strict=args.strict, max_seq=args.max_seq)
    return 0


if __name__ == "__main__":
    sys.exit(main())
