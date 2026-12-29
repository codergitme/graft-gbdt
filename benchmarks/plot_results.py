#!/usr/bin/env python3
"""Generate publication-quality benchmark charts for graft-gbdt.

Reads benchmarks/results/benchmark_results.json and outputs:
  1. docs/assets/quality_comparison.png  — Accuracy/AUC (cls) & R²/RMSE (reg)
  2. docs/assets/scaling_benchmark.png   — Log-scale fit time vs dataset size N
  3. docs/assets/speed_vs_accuracy.png   — Pareto scatter (fit time vs AUC/Acc)

Usage:
  python3 benchmarks/plot_results.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_INPUT = Path(__file__).resolve().parent / "results" / "benchmark_results.json"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "assets"

# Clean, colorblind-friendly palette
MODEL_STYLE: dict[str, dict[str, Any]] = {
    "graft-gbdt (hist)": {"color": "#0F766E", "marker": "o", "ls": "-", "lw": 2.4, "zorder": 5},
    "graft-gbdt (lossguide)": {"color": "#14B8A6", "marker": "D", "ls": "--", "lw": 2.0, "zorder": 4},
    "graft-gbdt (exact)": {"color": "#0369A1", "marker": "s", "ls": ":", "lw": 1.9, "zorder": 4},
    "XGBoost (hist)": {"color": "#D97706", "marker": "^", "ls": "-", "lw": 2.1, "zorder": 3},
    "LightGBM": {"color": "#7C3AED", "marker": "v", "ls": "-", "lw": 2.1, "zorder": 3},
    "scikit-learn HGB": {"color": "#475569", "marker": "P", "ls": "-.", "lw": 1.9, "zorder": 2},
}

MODEL_ORDER = list(MODEL_STYLE.keys())


def _style_for(model: str) -> dict[str, Any]:
    return MODEL_STYLE.get(
        model, {"color": "#64748B", "marker": "o", "ls": "-", "lw": 1.8, "zorder": 2}
    )


def _setup_theme() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "-",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CBD5E1",
        }
    )


def _present_models(records: list[dict[str, Any]]) -> list[str]:
    seen = {r["model"] for r in records}
    ordered = [m for m in MODEL_ORDER if m in seen]
    extras = sorted(seen - set(ordered))
    return ordered + extras


def plot_quality_comparison(payload: dict[str, Any], out_path: Path) -> None:
    """Side-by-side quality comparison across core real-world & missing-value datasets."""
    records = [r for r in payload["results"] if not r.get("is_scaling", False)]
    models = _present_models(records)

    cls_datasets = [
        ("breast_cancer", "Breast Cancer\n(Accuracy)"),
        ("wine", "Wine\n(Accuracy)"),
        ("digits", "Digits\n(Accuracy)"),
        ("synth_cls_highdim", "Synth High-Dim\nN=10k, D=50"),
    ]
    auc_datasets = [
        ("breast_cancer", "Breast Cancer\n(ROC-AUC)"),
        ("wine", "Wine\n(Macro ROC-AUC)"),
        ("digits", "Digits\n(Macro ROC-AUC)"),
        ("synth_cls_highdim", "Synth High-Dim\nN=10k, D=50"),
    ]
    reg_datasets = [
        ("diabetes", "Diabetes\n(R²)"),
        ("synthetic_reg_missing", "Synth Reg 15% NaN\n(R²)"),
    ]
    rmse_datasets = [
        ("diabetes", "Diabetes\n(RMSE, lower is better)"),
        ("synthetic_reg_missing", "Synth Reg 15% NaN\n(RMSE, lower is better)"),
    ]

    lookup: dict[tuple[str, str], dict[str, Any]] = {
        (r["dataset"], r["model"]): r for r in records
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=160)
    panels = [
        (axes[0, 0], cls_datasets, "accuracy", "Classification Accuracy (↑ higher is better)", (0.8, 1.02)),
        (axes[0, 1], auc_datasets, "roc_auc", "Classification ROC-AUC (↑ higher is better)", (0.9, 1.015)),
        (axes[1, 0], reg_datasets, "r2", "Regression R² (↑ higher is better)", None),
        (axes[1, 1], rmse_datasets, "rmse", "Regression RMSE (↓ lower is better)", None),
    ]

    width = 0.82 / max(len(models), 1)
    for ax, ds_list, metric, title, ylim in panels:
        x = np.arange(len(ds_list))
        for i, model in enumerate(models):
            vals = []
            for ds_key, _ in ds_list:
                rec = lookup.get((ds_key, model))
                v = rec.get(metric) if rec else None
                vals.append(np.nan if v is None else float(v))
            offset = (i - (len(models) - 1) / 2.0) * width
            style = _style_for(model)
            bars = ax.bar(
                x + offset,
                vals,
                width=width * 0.92,
                color=style["color"],
                label=model,
                edgecolor="#FFFFFF",
                linewidth=0.5,
                zorder=3,
            )
            for b, v in zip(bars, vals):
                if not np.isnan(v) and len(models) <= 6:
                    fmt = f"{v:.3f}" if metric != "rmse" else f"{v:.1f}"
                    ax.text(
                        b.get_x() + b.get_width() / 2.0,
                        b.get_height(),
                        fmt,
                        ha="center",
                        va="bottom",
                        fontsize=5.8,
                        color="#334155",
                        rotation=90,
                    )

        ax.set_xticks(x)
        ax.set_xticklabels([label for _, label in ds_list], fontsize=9.5)
        ax.set_title(title, pad=10, color="#0F172A")
        ax.set_axisbelow(True)
        if ylim is not None:
            ax.set_ylim(*ylim)
        else:
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(ymin, ymax * 1.15 if ymax > 0 else ymax)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=min(len(models), 6),
        fontsize=9.2,
    )

    meta = payload.get("metadata", {})
    n_est = meta.get("hyperparameters", {}).get("n_estimators", "?")
    fig.suptitle(
        "graft-gbdt vs. Open-Source GBDTs — Quality Comparison",
        fontsize=14.5,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    fig.text(
        0.5,
        0.012,
        f"n_estimators={n_est}, max_depth=6, learning_rate=0.1, single-threaded (n_jobs=1), seed=42 | 80/20 train/test split",
        ha="center",
        fontsize=8.5,
        color="#64748B",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.90])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_scaling_benchmark(payload: dict[str, Any], out_path: Path) -> None:
    """Log-scale training time vs dataset size N."""
    records = [r for r in payload["results"] if r.get("is_scaling", False)]
    if not records:
        return
    models = _present_models(records)

    fig, ax = plt.subplots(figsize=(9.6, 5.8), dpi=160)

    all_sizes = sorted({int(r["n_samples"]) for r in records})
    for model in models:
        pts = sorted(
            [(int(r["n_samples"]), float(r["fit_time_s"])) for r in records if r["model"] == model],
            key=lambda t: t[0],
        )
        if not pts:
            continue
        xs, ys = zip(*pts)
        style = _style_for(model)
        ax.plot(
            xs,
            ys,
            label=model,
            color=style["color"],
            marker=style["marker"],
            linestyle=style["ls"],
            linewidth=style["lw"],
            markersize=7.5,
            zorder=style["zorder"],
        )
        # Direct end-point annotation for largest N with small vertical de-overlap
        dy_map = {
            "scikit-learn HGB": 6,
            "LightGBM": -7,
            "graft-gbdt (hist)": 2,
            "graft-gbdt (lossguide)": -3,
            "XGBoost (hist)": 3,
            "graft-gbdt (exact)": 0,
        }
        ax.annotate(
            f"{ys[-1]:.2f}s",
            (xs[-1], ys[-1]),
            textcoords="offset points",
            xytext=(7, dy_map.get(model, 0)),
            va="center",
            fontsize=8.2,
            color=style["color"],
            fontweight="bold",
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(all_sizes)
    ax.set_xticklabels([f"{n:,}" for n in all_sizes])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.FixedFormatter([f"{n:,}" for n in all_sizes]))
    ax.set_xlim(min(all_sizes) * 0.8, max(all_sizes) * 1.48)

    ax.set_xlabel("Dataset Size N (samples, 30 features, log scale)", labelpad=8)
    ax.set_ylabel("Training Time (seconds, log scale)", labelpad=8)
    ax.set_title("Training Time Scaling — Synthetic Binary Classification", fontsize=13.5, pad=12, color="#0F172A")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=min(len(models), 6),
        fontsize=8.5,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    meta = payload.get("metadata", {})
    n_est = meta.get("hyperparameters", {}).get("n_estimators", "?")
    cpu = meta.get("system", {}).get("cpu_model", "unknown CPU")
    fig.text(
        0.5,
        0.012,
        f"n_estimators={n_est}, max_depth=6, learning_rate=0.1, single-threaded (n_jobs=1) | CPU: {cpu}",
        ha="center",
        fontsize=8.0,
        color="#64748B",
    )
    fig.tight_layout(rect=[0, 0.055, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_speed_vs_accuracy(payload: dict[str, Any], out_path: Path) -> None:
    """Pareto scatter plot (fit time vs ROC-AUC) on the largest synthetic classification benchmark."""
    scaling_recs = [r for r in payload["results"] if r.get("is_scaling", False)]
    if not scaling_recs:
        return
    max_n = max(int(r["n_samples"]) for r in scaling_recs)
    records = [r for r in scaling_recs if int(r["n_samples"]) == max_n]

    fig, ax = plt.subplots(figsize=(9.6, 5.8), dpi=160)

    # Custom offsets so nearby C++ engines never overlap on screen
    offsets: dict[str, tuple[int, int, str]] = {
        "LightGBM": (-12, -26, "center"),
        "scikit-learn HGB": (18, 22, "center"),
        "XGBoost (hist)": (32, -22, "left"),
        "graft-gbdt (lossguide)": (-14, 16, "right"),
        "graft-gbdt (hist)": (0, -24, "center"),
    }

    for r in records:
        model = r["model"]
        style = _style_for(model)
        x = float(r["fit_time_s"])
        y = float(r["roc_auc"])
        ax.scatter(
            x,
            y,
            s=140,
            color=style["color"],
            marker=style["marker"],
            edgecolor="#FFFFFF",
            linewidth=1.4,
            zorder=style["zorder"] + 2,
            label=f"{model} (acc={r['accuracy']:.3f}, {x:.2f}s)",
        )
        dx, dy, ha = offsets.get(model, (8, 6, "left"))
        ax.annotate(
            model,
            (x, y),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color="#0F172A",
            arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 0.9, "shrinkA": 2, "shrinkB": 5},
        )

    ax.set_xscale("log")
    ax.set_xlabel("Fit Time (seconds, log scale — ← faster is better)", labelpad=8)
    ax.set_ylabel("ROC-AUC (↑ higher is better)", labelpad=8)
    ax.set_title(
        f"Speed vs. Quality Frontier — Synthetic Classification (N={max_n:,}, F=30)",
        fontsize=13,
        pad=12,
        color="#0F172A",
    )

    ys = [float(r["roc_auc"]) for r in records]
    margin = max((max(ys) - min(ys)) * 0.55, 0.0022)
    ax.set_ylim(min(ys) - margin, min(1.0005, max(ys) + margin))
    xs = [float(r["fit_time_s"]) for r in records]
    ax.set_xlim(min(xs) * 0.62, max(xs) * 1.95)

    ax.legend(loc="lower right", fontsize=8.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.text(
        0.5,
        0.015,
        "Top-left corner represents the ideal Pareto frontier (high ROC-AUC, low fit time). Single-threaded (n_jobs=1), seed=42.",
        ha="center",
        fontsize=8.2,
        color="#64748B",
    )
    fig.tight_layout(rect=[0, 0.035, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_training_time(payload: dict[str, Any], out_path: Path) -> None:
    """Grouped horizontal bar chart of exact wall-clock training time (log scale) across datasets."""
    all_records = payload["results"]
    target_models = [
        "graft-gbdt (hist)",
        "graft-gbdt (lossguide)",
        "XGBoost (hist)",
        "LightGBM",
        "scikit-learn HGB",
    ]
    present = {r["model"] for r in all_records}
    models = [m for m in target_models if m in present]

    # Show all 6 core datasets + largest scaling point (N=40k) for a clean 7-dataset view
    dataset_order = [
        ("breast_cancer", "Breast Cancer\n(N=569, D=30)"),
        ("wine", "Wine\n(N=178, D=13)"),
        ("digits", "Digits 10-cls\n(N=1,797, D=64)"),
        ("diabetes", "Diabetes\n(N=442, D=10)"),
        ("synthetic_reg_missing", "Synth Reg 15% NaN\n(N=3,000, D=20)"),
        ("synth_cls_highdim", "Synth High-Dim\n(N=10,000, D=50)"),
        ("synth_cls_n40000", "Synth Cls Large\n(N=40,000, D=30)"),
    ]
    present_ds = {r["dataset"] for r in all_records}
    datasets = [(k, lbl) for k, lbl in dataset_order if k in present_ds]
    if not datasets:
        return

    lookup: dict[tuple[str, str], dict[str, Any]] = {
        (r["dataset"], r["model"]): r for r in all_records
    }

    fig, ax = plt.subplots(figsize=(11.8, 7.6), dpi=160)
    y_base = np.arange(len(datasets))
    bar_h = 0.80 / max(len(models), 1)

    for i, model in enumerate(models):
        # Place graft-gbdt at the top of each group visually
        offset = ((len(models) - 1) / 2.0 - i) * bar_h
        vals = []
        for ds_key, _ in datasets:
            rec = lookup.get((ds_key, model))
            vals.append(np.nan if rec is None else float(rec["fit_time_s"]))

        style = _style_for(model)
        bars = ax.barh(
            y_base + offset,
            vals,
            height=bar_h * 0.90,
            color=style["color"],
            label=model,
            edgecolor="#FFFFFF",
            linewidth=0.5,
            zorder=3,
        )
        for b, v in zip(bars, vals):
            if np.isnan(v) or v <= 0:
                continue
            label_txt = f"{v:.3f}s" if v < 1.0 else f"{v:.2f}s"
            ax.text(
                v * 1.08,
                b.get_y() + b.get_height() / 2.0,
                label_txt,
                va="center",
                ha="left",
                fontsize=7.3,
                color="#1E293B",
                fontweight="bold" if model.startswith("graft-gbdt") else "normal",
            )

    ax.set_xscale("log")
    all_vals = [float(r["fit_time_s"]) for r in all_records if r["model"] in models and r["fit_time_s"] > 0]
    xmin = max(min(all_vals) * 0.5, 0.01)
    xmax = max(all_vals) * 2.6
    ax.set_xlim(xmin, xmax)
    ax.set_yticks(y_base)
    ax.set_yticklabels([lbl for _, lbl in datasets], fontsize=9.2)
    ax.invert_yaxis()
    ax.set_xlabel("Training Time (seconds, log scale — ← faster is better)", labelpad=8)
    ax.set_title(
        "Training Time Comparison Across 7 Datasets (Wall-Clock, Single-Threaded)",
        fontsize=13.5,
        pad=14,
        color="#0F172A",
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=min(len(models), 5),
        fontsize=9.0,
    )
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    meta = payload.get("metadata", {})
    n_est = meta.get("hyperparameters", {}).get("n_estimators", "?")
    cpu = meta.get("system", {}).get("cpu_model", "unknown CPU")
    fig.text(
        0.5,
        0.012,
        f"n_estimators={n_est}, max_depth=6, learning_rate=0.1, n_jobs=1, seed=42 | Median of 3 runs for fits <0.5s | CPU: {cpu}",
        ha="center",
        fontsize=8.1,
        color="#64748B",
    )
    fig.tight_layout(rect=[0, 0.045, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot graft-gbdt benchmark results.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path to benchmark_results.json.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory for PNGs.")
    args = parser.parse_args(argv)

    if not args.input.exists():
        print(f"Error: benchmark results not found at {args.input}", flush=True)
        return 1

    with open(args.input, "r", encoding="utf-8") as fh:
        payload = json.load(fh)

    _setup_theme()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    outputs = [
        ("training_time.png", plot_training_time),
        ("quality_comparison.png", plot_quality_comparison),
        ("scaling_benchmark.png", plot_scaling_benchmark),
        ("speed_vs_accuracy.png", plot_speed_vs_accuracy),
    ]
    for filename, fn in outputs:
        out_path = args.output_dir / filename
        fn(payload, out_path)
        print(f"Generated -> {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
