"""Training curves for a finished (or in-progress) run.

Reads `train_log.jsonl` and writes PNGs plus `plot_data.json`, which holds the
exact series behind each figure so the plots can be redrawn or restyled later
without the original run.

    python -m sillok_ft.plots --run runs/qwen3-4b/<run_id>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # headless-safe: these run on training boxes
import matplotlib.pyplot as plt

DPI = 120
STEP_KEYS = ("step", "loss", "lr", "grad_norm", "step_time_s",
             "peak_mem_gb", "tokens_per_sec", "wall_elapsed_s")


def load_train_log(path: Path):
    """Split `train_log.jsonl` into step records and dev-evaluation records."""
    steps, dev = [], []
    if not path.exists():
        return steps, dev
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except Exception:
                continue
            if "dev_eval" in record:
                scores = record["dev_eval"]
                entry = {"step": record.get("step", scores.get("step"))}
                for key in ("R@1", "R@10", "MRR@10"):
                    if key in scores:
                        entry[key] = scores[key]
                dev.append(entry)
            elif "loss" in record:
                steps.append(record)
    return steps, dev


def load_metrics(run_dir: Path) -> dict:
    path = run_dir / "metrics.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _line_plot(xs, ys, xlabel, ylabel, title, out_png) -> bool:
    if not xs or not any(y is not None for y in ys):
        return False
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(xs, ys, lw=1.4, color="#1f77b4")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_run(run_dir: Path | str) -> dict:
    run_dir = Path(run_dir)
    metrics = load_metrics(run_dir)
    label = metrics.get("run_id", run_dir.name)
    steps, dev = load_train_log(run_dir / "train_log.jsonl")
    if not dev:
        dev = (metrics.get("quality") or {}).get("dev_trajectory") or []

    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    made = []
    step_axis = [r["step"] for r in steps]

    for key, ylabel, title, filename in (
            ("loss", "InfoNCE loss", "Training loss", "loss.png"),
            ("lr", "learning rate", "Learning-rate schedule", "lr.png"),
            ("grad_norm", "grad norm", "Gradient norm", "grad_norm.png"),
            ("step_time_s", "step time (s)", "Step time", "step_time.png")):
        if _line_plot(step_axis, [r.get(key) for r in steps], "step", ylabel,
                      f"{title} - {label}", plots_dir / filename):
            made.append(filename)

    if dev:
        dev_axis = [d["step"] for d in dev]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for key, marker, color in (("R@1", "o", "#1f77b4"),
                                    ("R@10", "s", "#2ca02c"),
                                    ("MRR@10", "^", "#ff7f0e")):
            values = [d.get(key) for d in dev]
            if any(v is not None for v in values):
                ax.plot(dev_axis, values, marker=marker, ms=4, lw=1.4,
                        label=key, color=color)
        ax.set_xlabel("step")
        ax.set_ylabel("dev metric")
        ax.set_title(f"Dev retrieval trajectory - {label}")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(plots_dir / "dev_retrieval.png", dpi=DPI, bbox_inches="tight")
        plt.close(fig)
        made.append("dev_retrieval.png")

    plot_data = {
        "run_id": label,
        "source": {"train_log": "train_log.jsonl", "metrics": "metrics.json"},
        "n_steps": len(steps),
        "n_dev_points": len(dev),
        "step_series": [{k: r.get(k) for k in STEP_KEYS} for r in steps],
        "dev_series": dev,
        "final_pool": {k: v for k, v
                       in ((metrics.get("quality") or {}).get("final_pool") or {}).items()
                       if k != "per_query_rank"},
    }
    (plots_dir / "plot_data.json").write_text(
        json.dumps(plot_data, ensure_ascii=False, indent=2), encoding="utf-8")
    made.append("plot_data.json")

    print(f"[plots] {len(steps)} steps, {len(dev)} dev points -> {plots_dir} "
          f"({', '.join(made)})")
    return {"plots_dir": str(plots_dir), "made": made}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m sillok_ft.plots",
        description="Plot training curves for a run.")
    parser.add_argument("--run", required=True, help="a run directory")
    args = parser.parse_args(argv)
    plot_run(Path(args.run))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
