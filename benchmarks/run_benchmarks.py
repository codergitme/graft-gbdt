#!/usr/bin/env python3
"""Comprehensive open-source benchmark suite for graft-gbdt.

Compares graft-gbdt (hist, exact, and optional lossguide/leaf-wise) head-to-head
against XGBoost, LightGBM, and scikit-learn HistGradientBoosting across:
  1. Breast Cancer (binary classification)
  2. Wine (3-class classification)
  3. Digits (10-class classification)
  4. Diabetes (regression)
  5. Synthetic Classification Scaling (N in [1000, 5000, 15000, 40000], F=30)
  6. Synthetic Regression with Missing Values (15% NaN injected)

Note on fairness:
  All engines are evaluated with aligned hyperparameters (n_estimators=100,
  max_depth=6, learning_rate=0.1) and single-threaded execution (n_jobs=1 /
  OMP_NUM_THREADS=1) so algorithmic efficiency is compared on equal footing.

Usage:
  python3 benchmarks/run_benchmarks.py
  python3 benchmarks/run_benchmarks.py --quick
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable

# Enforce single-threaded BLAS/OpenMP before importing numeric libraries
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from sklearn.datasets import (
    load_breast_cancer,
    load_diabetes,
    load_digits,
    load_wine,
    make_classification,
    make_regression,
)
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split

# Optional baselines (handled gracefully if unavailable)
try:
    import xgboost as xgb
except ImportError:
    xgb = None  # type: ignore[assignment]

try:
    import lightgbm as lgb
except ImportError:
    lgb = None  # type: ignore[assignment]

try:
    from sklearn.ensemble import (
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
    )
except ImportError:
    HistGradientBoostingClassifier = None  # type: ignore[assignment]
    HistGradientBoostingRegressor = None  # type: ignore[assignment]

try:
    from graft_gbdt import GraftClassifier, GraftRegressor
except ImportError:
    # Allow running directly from repo root without editable install
    repo_src = Path(__file__).resolve().parent.parent / "src"
    if repo_src.exists():
        sys.path.insert(0, str(repo_src))
    from graft_gbdt import GraftClassifier, GraftRegressor


RANDOM_STATE = 42
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _get_cpu_info() -> str:
    """Return a concise CPU model string."""
    try:
        if platform.system() == "Linux":
            with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if "model name" in line:
                        return line.split(":", 1)[1].strip()
    except OSError:
        pass
    try:
        out = subprocess.check_output(["nproc"], text=True, stderr=subprocess.DEVNULL)
        return f"unknown ({out.strip()} cores)"
    except (OSError, subprocess.SubprocessError):
        return platform.processor() or "unknown"


def _get_ram_gb() -> float | None:
    """Return total system RAM in GiB."""
    try:
        if platform.system() == "Linux":
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024 * 1024), 2)
    except (OSError, ValueError):
        pass
    return None


def _pkg_version(name: str) -> str | None:
    try:
        mod = __import__(name)
        return getattr(mod, "__version__", "installed")
    except ImportError:
        return None


def collect_metadata(args: argparse.Namespace) -> dict[str, Any]:
    """Collect system, library, and benchmark configuration metadata."""
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "quick" if args.quick else "full",
        "single_threaded": True,
        "random_state": RANDOM_STATE,
        "hyperparameters": {
            "n_estimators": args.n_estimators,
            "max_depth": 6,
            "learning_rate": 0.1,
            "min_samples_leaf": 5,
            "reg_lambda": 1.0,
            "n_jobs": 1,
        },
        "system": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "cpu_model": _get_cpu_info(),
            "cpu_count": os.cpu_count(),
            "ram_gb": _get_ram_gb(),
        },
        "versions": {
            "graft_gbdt": _pkg_version("graft_gbdt"),
            "numpy": _pkg_version("numpy"),
            "scikit_learn": _pkg_version("sklearn"),
            "xgboost": _pkg_version("xgboost"),
            "lightgbm": _pkg_version("lightgbm"),
            "pandas": _pkg_version("pandas"),
            "matplotlib": _pkg_version("matplotlib"),
        },
    }


def _build_models(
    task: str,
    n_classes: int,
    n_estimators: int,
    include_exact: bool = True,
    include_lossguide: bool = True,
) -> list[tuple[str, Callable[[], Any]]]:
    """Return list of (model_label, factory_fn) aligned across engines."""
    models: list[tuple[str, Callable[[], Any]]] = []

    if task in ("binary", "multiclass"):
        models.append(
            (
                "graft-gbdt (hist)",
                lambda: GraftClassifier(
                    n_estimators=n_estimators,
                    learning_rate=0.1,
                    max_depth=6,
                    split_method="hist",
                    grow_policy="depthwise",
                    min_samples_leaf=5,
                    reg_lambda=1.0,
                    random_state=RANDOM_STATE,
                ),
            )
        )
        if include_lossguide:
            models.append(
                (
                    "graft-gbdt (lossguide)",
                    lambda: GraftClassifier(
                        n_estimators=n_estimators,
                        learning_rate=0.1,
                        max_depth=6,
                        num_leaves=31,
                        split_method="hist",
                        grow_policy="lossguide",
                        min_samples_leaf=5,
                        reg_lambda=1.0,
                        random_state=RANDOM_STATE,
                    ),
                )
            )
        if include_exact:
            models.append(
                (
                    "graft-gbdt (exact)",
                    lambda: GraftClassifier(
                        n_estimators=n_estimators,
                        learning_rate=0.1,
                        max_depth=6,
                        split_method="exact",
                        grow_policy="depthwise",
                        min_samples_leaf=5,
                        reg_lambda=1.0,
                        random_state=RANDOM_STATE,
                    ),
                )
            )
        if xgb is not None:
            eval_metric = "logloss" if task == "binary" else "mlogloss"
            models.append(
                (
                    "XGBoost (hist)",
                    lambda: xgb.XGBClassifier(
                        n_estimators=n_estimators,
                        learning_rate=0.1,
                        max_depth=6,
                        tree_method="hist",
                        reg_lambda=1.0,
                        n_jobs=1,
                        random_state=RANDOM_STATE,
                        eval_metric=eval_metric,
                        verbosity=0,
                    ),
                )
            )
        if lgb is not None:
            models.append(
                (
                    "LightGBM",
                    lambda: lgb.LGBMClassifier(
                        n_estimators=n_estimators,
                        learning_rate=0.1,
                        max_depth=6,
                        num_leaves=31,
                        min_child_samples=5,
                        reg_lambda=1.0,
                        n_jobs=1,
                        random_state=RANDOM_STATE,
                        verbose=-1,
                    ),
                )
            )
        if HistGradientBoostingClassifier is not None:
            models.append(
                (
                    "scikit-learn HGB",
                    lambda: HistGradientBoostingClassifier(
                        max_iter=n_estimators,
                        learning_rate=0.1,
                        max_depth=6,
                        min_samples_leaf=5,
                        l2_regularization=1.0,
                        early_stopping=False,
                        random_state=RANDOM_STATE,
                    ),
                )
            )
    else:
        models.append(
            (
                "graft-gbdt (hist)",
                lambda: GraftRegressor(
                    n_estimators=n_estimators,
                    learning_rate=0.1,
                    max_depth=6,
                    split_method="hist",
                    grow_policy="depthwise",
                    min_samples_leaf=5,
                    reg_lambda=1.0,
                    random_state=RANDOM_STATE,
                ),
            )
        )
        if include_lossguide:
            models.append(
                (
                    "graft-gbdt (lossguide)",
                    lambda: GraftRegressor(
                        n_estimators=n_estimators,
                        learning_rate=0.1,
                        max_depth=6,
                        num_leaves=31,
                        split_method="hist",
                        grow_policy="lossguide",
                        min_samples_leaf=5,
                        reg_lambda=1.0,
                        random_state=RANDOM_STATE,
                    ),
                )
            )
        if include_exact:
            models.append(
                (
                    "graft-gbdt (exact)",
                    lambda: GraftRegressor(
                        n_estimators=n_estimators,
                        learning_rate=0.1,
                        max_depth=6,
                        split_method="exact",
                        grow_policy="depthwise",
                        min_samples_leaf=5,
                        reg_lambda=1.0,
                        random_state=RANDOM_STATE,
                    ),
                )
            )
        if xgb is not None:
            models.append(
                (
                    "XGBoost (hist)",
                    lambda: xgb.XGBRegressor(
                        n_estimators=n_estimators,
                        learning_rate=0.1,
                        max_depth=6,
                        tree_method="hist",
                        reg_lambda=1.0,
                        n_jobs=1,
                        random_state=RANDOM_STATE,
                        verbosity=0,
                    ),
                )
            )
        if lgb is not None:
            models.append(
                (
                    "LightGBM",
                    lambda: lgb.LGBMRegressor(
                        n_estimators=n_estimators,
                        learning_rate=0.1,
                        max_depth=6,
                        num_leaves=31,
                        min_child_samples=5,
                        reg_lambda=1.0,
                        n_jobs=1,
                        random_state=RANDOM_STATE,
                        verbose=-1,
                    ),
                )
            )
        if HistGradientBoostingRegressor is not None:
            models.append(
                (
                    "scikit-learn HGB",
                    lambda: HistGradientBoostingRegressor(
                        max_iter=n_estimators,
                        learning_rate=0.1,
                        max_depth=6,
                        min_samples_leaf=5,
                        l2_regularization=1.0,
                        early_stopping=False,
                        random_state=RANDOM_STATE,
                    ),
                )
            )

    return models


def _inject_missing(X: np.ndarray, frac: float = 0.15, seed: int = RANDOM_STATE) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X_out = X.astype(np.float64, copy=True)
    mask = rng.random(X_out.shape) < frac
    X_out[mask] = np.nan
    return X_out


def _evaluate_model(
    model_name: str,
    factory: Callable[[], Any],
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    task: str,
    n_classes: int,
) -> dict[str, Any]:
    """Fit, time cleanly (without tracemalloc overhead), measure peak memory, and evaluate.

    For fast fits (< 0.5s), runs 3 repeats and reports the median wall-clock
    fit_time_s (plus fit_time_std_s and n_repeats) to eliminate timing noise.
    """
    gc.collect()
    model = factory()

    # 1. Clean wall-clock fit timing (no tracemalloc hook overhead)
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    first_fit_s = time.perf_counter() - t0
    fit_times = [first_fit_s]

    if first_fit_s < 0.5:
        for _ in range(2):
            gc.collect()
            rep_model = factory()
            tr0 = time.perf_counter()
            rep_model.fit(X_train, y_train)
            fit_times.append(time.perf_counter() - tr0)
            del rep_model

    fit_time_s = float(np.median(fit_times))
    fit_time_std_s = float(np.std(fit_times)) if len(fit_times) > 1 else 0.0
    n_repeats = len(fit_times)

    # 2. Clean wall-clock predict timing
    t_pred0 = time.perf_counter()
    y_pred = model.predict(X_test)
    pred_time_s = time.perf_counter() - t_pred0
    predict_time_ms_per_1k = (pred_time_s / max(len(X_test), 1)) * 1000.0 * 1000.0

    # 3. Separate peak Python memory measurement (tracemalloc adds ~4x overhead to Python loops)
    # Run a full fit under tracemalloc for small/medium datasets; for larger datasets measure the
    # lightweight predict path so total suite runtime stays well under 5 minutes.
    peak_bytes = 0
    if len(X_train) <= 1000 and not (model_name.startswith("graft-gbdt") and n_classes >= 10):
        gc.collect()
        mem_model = factory()
        tracemalloc.start()
        mem_model.fit(X_train, y_train)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        del mem_model
    else:
        gc.collect()
        tracemalloc.start()
        _ = model.predict(X_test[: min(200, len(X_test))])
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    record: dict[str, Any] = {
        "model": model_name,
        "task": task,
        "fit_time_s": round(fit_time_s, 5),
        "fit_time_std_s": round(fit_time_std_s, 5),
        "n_repeats": n_repeats,
        "predict_time_ms_per_1k": round(float(predict_time_ms_per_1k), 4),
        "peak_memory_mb": round(float(peak_bytes) / (1024 * 1024), 4),
        "accuracy": None,
        "roc_auc": None,
        "log_loss": None,
        "rmse": None,
        "r2": None,
    }

    if task in ("binary", "multiclass"):
        record["accuracy"] = round(float(accuracy_score(y_test, y_pred)), 5)
        y_proba = np.asarray(model.predict_proba(X_test), dtype=np.float64)
        # Clip probabilities slightly for numerical stability in log_loss
        y_proba_clipped = np.clip(y_proba, 1e-15, 1.0 - 1e-15)
        if task == "binary":
            pos_proba = y_proba_clipped[:, 1] if y_proba_clipped.ndim == 2 else y_proba_clipped
            record["roc_auc"] = round(float(roc_auc_score(y_test, pos_proba)), 5)
            record["log_loss"] = round(float(log_loss(y_test, pos_proba)), 5)
        else:
            row_sums = y_proba_clipped.sum(axis=1, keepdims=True)
            y_proba_norm = y_proba_clipped / np.where(row_sums > 0, row_sums, 1.0)
            record["roc_auc"] = round(
                float(roc_auc_score(y_test, y_proba_norm, multi_class="ovr", average="macro")),
                5,
            )
            record["log_loss"] = round(
                float(log_loss(y_test, y_proba_norm, labels=list(range(n_classes)))),
                5,
            )
    else:
        y_pred_f = np.asarray(y_pred, dtype=np.float64)
        record["rmse"] = round(float(root_mean_squared_error(y_test, y_pred_f)), 5)
        record["r2"] = round(float(r2_score(y_test, y_pred_f)), 5)

    return record


def _build_datasets(quick: bool) -> list[dict[str, Any]]:
    """Construct standard real-world and synthetic benchmark datasets."""
    datasets: list[dict[str, Any]] = []

    # 1. Breast Cancer (binary classification)
    bc = load_breast_cancer()
    datasets.append(
        {
            "name": "breast_cancer",
            "label": "Breast Cancer",
            "task": "binary",
            "n_classes": 2,
            "X": bc.data.astype(np.float64),
            "y": bc.target.astype(np.int64),
            "include_exact": True,
            "include_lossguide": True,
            "is_scaling": False,
            "has_missing": False,
        }
    )

    # 2. Wine (3-class classification)
    wine = load_wine()
    datasets.append(
        {
            "name": "wine",
            "label": "Wine",
            "task": "multiclass",
            "n_classes": 3,
            "X": wine.data.astype(np.float64),
            "y": wine.target.astype(np.int64),
            "include_exact": True,
            "include_lossguide": True,
            "is_scaling": False,
            "has_missing": False,
        }
    )

    # 3. Digits (10-class classification)
    digits = load_digits()
    datasets.append(
        {
            "name": "digits",
            "label": "Digits",
            "task": "multiclass",
            "n_classes": 10,
            "X": digits.data.astype(np.float64),
            "y": digits.target.astype(np.int64),
            "include_exact": True,
            "include_lossguide": True,
            "is_scaling": False,
            "has_missing": False,
        }
    )

    # 4. Diabetes (regression)
    diab = load_diabetes()
    datasets.append(
        {
            "name": "diabetes",
            "label": "Diabetes",
            "task": "regression",
            "n_classes": 0,
            "X": diab.data.astype(np.float64),
            "y": diab.target.astype(np.float64),
            "include_exact": True,
            "include_lossguide": True,
            "is_scaling": False,
            "has_missing": False,
        }
    )

    # 5. Synthetic Regression with Missing Values (15% NaN)
    n_miss = 1200 if quick else 3000
    X_miss, y_miss = make_regression(
        n_samples=n_miss,
        n_features=20,
        n_informative=12,
        noise=10.0,
        random_state=RANDOM_STATE,
    )
    X_miss = _inject_missing(X_miss, frac=0.15, seed=RANDOM_STATE)
    datasets.append(
        {
            "name": "synthetic_reg_missing",
            "label": "Synthetic Reg (15% NaN)",
            "task": "regression",
            "n_classes": 0,
            "X": X_miss,
            "y": y_miss.astype(np.float64),
            "include_exact": True,
            "include_lossguide": True,
            "is_scaling": False,
            "has_missing": True,
        }
    )

    # 6. Synthetic High-Dim Classification (N=10,000, D=50)
    n_hd = 2000 if quick else 10000
    X_hd, y_hd = make_classification(
        n_samples=n_hd,
        n_features=50,
        n_informative=25,
        n_redundant=10,
        n_clusters_per_class=2,
        class_sep=1.1,
        random_state=RANDOM_STATE,
    )
    datasets.append(
        {
            "name": "synth_cls_highdim",
            "label": f"Synth Cls High-Dim (N={n_hd:,}, D=50)",
            "task": "binary",
            "n_classes": 2,
            "n_samples_total": n_hd,
            "X": X_hd.astype(np.float64),
            "y": y_hd.astype(np.int64),
            "include_exact": False,
            "include_lossguide": True,
            "is_scaling": False,
            "has_missing": False,
        }
    )

    # 7. Synthetic Classification Scaling Curve
    sizes = [1000, 3000] if quick else [1000, 5000, 15000, 40000]
    for n_samples in sizes:
        X_s, y_s = make_classification(
            n_samples=n_samples,
            n_features=30,
            n_informative=15,
            n_redundant=5,
            n_clusters_per_class=2,
            class_sep=1.2,
            random_state=RANDOM_STATE,
        )
        # Skip exact on larger N to keep runtime practical; keep exact at N=1000
        include_exact = n_samples <= 1000
        datasets.append(
            {
                "name": f"synth_cls_n{n_samples}",
                "label": f"Synth Cls (N={n_samples:,})",
                "task": "binary",
                "n_classes": 2,
                "n_samples_total": n_samples,
                "X": X_s.astype(np.float64),
                "y": y_s.astype(np.int64),
                "include_exact": include_exact,
                "include_lossguide": True,
                "is_scaling": True,
                "has_missing": False,
            }
        )

    return datasets


def _format_row(r: dict[str, Any]) -> str:
    if r["task"] in ("binary", "multiclass"):
        q = f"acc={r['accuracy']:.4f} auc={r['roc_auc']:.4f} loss={r['log_loss']:.4f}"
    else:
        q = f"r2={r['r2']:.4f} rmse={r['rmse']:.3f}"
    rep_tag = f"(x{r['n_repeats']})" if r.get("n_repeats", 1) > 1 else "    "
    return (
        f"  {r['model']:<24s} | train={r['fit_time_s']:7.3f}s {rep_tag} | "
        f"{q:<38s} | pred={r['predict_time_ms_per_1k']:6.2f}ms/1k | "
        f"mem={r['peak_memory_mb']:5.2f}MB"
    )


def save_results(metadata: dict[str, Any], records: list[dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "benchmark_results.json"
    csv_path = out_dir / "benchmark_summary.csv"

    payload = {
        "metadata": metadata,
        "results": records,
    }
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    fieldnames = [
        "dataset",
        "dataset_label",
        "task",
        "n_samples",
        "n_train",
        "n_test",
        "n_features",
        "is_scaling",
        "has_missing",
        "model",
        "fit_time_s",
        "fit_time_std_s",
        "n_repeats",
        "accuracy",
        "roc_auc",
        "log_loss",
        "rmse",
        "r2",
        "predict_time_ms_per_1k",
        "peak_memory_mb",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec.get(k) for k in fieldnames})

    print(f"\nSaved JSON -> {json_path}")
    print(f"Saved CSV  -> {csv_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark graft-gbdt against open-source GBDTs.")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a smaller/faster benchmark suite for CI or smoke checks.",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=None,
        help="Number of boosting rounds (defaults to 100 full, 30 quick).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Directory to write benchmark_results.json and benchmark_summary.csv.",
    )
    args = parser.parse_args(argv)
    if args.n_estimators is None:
        args.n_estimators = 30 if args.quick else 100

    metadata = collect_metadata(args)
    print("=" * 96)
    print(f"graft-gbdt benchmark suite | mode={metadata['mode']} | n_estimators={args.n_estimators} | n_jobs=1")
    print(f"CPU: {metadata['system']['cpu_model']} ({metadata['system']['cpu_count']} cores) | RAM: {metadata['system']['ram_gb']} GiB")
    print("Versions:", ", ".join(f"{k}={v}" for k, v in metadata["versions"].items()))
    print("=" * 96)

    datasets = _build_datasets(quick=args.quick)
    all_records: list[dict[str, Any]] = []

    for ds in datasets:
        X, y = ds["X"], ds["y"]
        stratify = y if ds["task"] in ("binary", "multiclass") else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=stratify
        )
        print(
            f"\n[{ds['label']}] task={ds['task']} | n_train={len(X_train):,} "
            f"n_test={len(X_test):,} n_features={X.shape[1]}"
            + (" | 15% NaN" if ds["has_missing"] else "")
        )
        models = _build_models(
            task=ds["task"],
            n_classes=ds["n_classes"],
            n_estimators=args.n_estimators,
            include_exact=ds["include_exact"],
            include_lossguide=ds["include_lossguide"],
        )
        for model_name, factory in models:
            try:
                rec = _evaluate_model(
                    model_name=model_name,
                    factory=factory,
                    X_train=X_train,
                    X_test=X_test,
                    y_train=y_train,
                    y_test=y_test,
                    task=ds["task"],
                    n_classes=ds["n_classes"],
                )
            except Exception as exc:  # pragma: no cover - defensive logging
                print(f"  {model_name:<24s} | FAILED: {exc}")
                continue

            rec.update(
                {
                    "dataset": ds["name"],
                    "dataset_label": ds["label"],
                    "n_samples": ds.get("n_samples_total", len(X)),
                    "n_train": len(X_train),
                    "n_test": len(X_test),
                    "n_features": int(X.shape[1]),
                    "is_scaling": ds["is_scaling"],
                    "has_missing": ds["has_missing"],
                }
            )
            all_records.append(rec)
            print(_format_row(rec))

    save_results(metadata, all_records, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
