"""Command-line interface for graft-gbdt."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Sequence

import numpy as np


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _cmd_info(_args: argparse.Namespace) -> int:
    print(f"graft-gbdt {_pkg_version('graft-gbdt')}")
    print(f"Python:      {platform.python_version()}")
    print(f"Platform:    {platform.platform()}")
    print(f"NumPy:       {np.__version__}")
    print(f"CPU count:   {os.cpu_count()}")
    print("Optional packages:")
    for dist_name, label in [
        ("scikit-learn", "scikit-learn"),
        ("xgboost", "xgboost"),
        ("lightgbm", "lightgbm"),
        ("matplotlib", "matplotlib"),
        ("pandas", "pandas"),
    ]:
        print(f"  {label:<14} {_pkg_version(dist_name)}")
    return 0


def _load_csv(path: Path, target_col: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or target_col not in reader.fieldnames:
            raise ValueError(
                f"Target column {target_col!r} not found in {path}."
            )
        feature_names = [c for c in reader.fieldnames if c != target_col]
        rows_x: list[list[float]] = []
        rows_y: list[str] = []
        for row in reader:
            vals = []
            for col in feature_names:
                raw = row[col].strip()
                vals.append(float("nan") if raw == "" else float(raw))
            rows_x.append(vals)
            rows_y.append(row[target_col].strip())

    X = np.asarray(rows_x, dtype=np.float64)
    try:
        y = np.asarray([float(v) for v in rows_y], dtype=np.float64)
    except ValueError:
        classes = sorted(set(rows_y))
        mapping = {c: i for i, c in enumerate(classes)}
        y = np.asarray([mapping[v] for v in rows_y], dtype=np.int64)
    return X, y, feature_names


def _load_dataset(
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, list[str], str]:
    if args.csv:
        if not args.target:
            raise ValueError("--target is required when using --csv.")
        X, y, feature_names = _load_csv(Path(args.csv), args.target)
        if args.task == "auto":
            unique_vals = np.unique(y[~np.isnan(y)]) if np.issubdtype(y.dtype, np.floating) else np.unique(y)
            task = (
                "classification"
                if (np.issubdtype(y.dtype, np.integer) or len(unique_vals) <= 20)
                else "regression"
            )
        else:
            task = args.task
        return X, y, feature_names, task

    from sklearn import datasets

    if args.dataset == "breast_cancer":
        ds = datasets.load_breast_cancer()
        default_task = "classification"
    elif args.dataset == "wine":
        ds = datasets.load_wine()
        default_task = "classification"
    elif args.dataset == "digits":
        ds = datasets.load_digits()
        default_task = "classification"
    elif args.dataset == "diabetes":
        ds = datasets.load_diabetes()
        default_task = "regression"
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    X = np.asarray(ds.data, dtype=np.float64)
    y = np.asarray(ds.target)
    feature_names = [str(f) for f in ds.feature_names]
    task = default_task if args.task == "auto" else args.task
    return X, y, feature_names, task


def _train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)
    n = X.shape[0]
    indices = rng.permutation(n)
    n_test = max(1, int(round(n * test_size)))
    test_idx = indices[:n_test]
    train_idx = indices[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def _cmd_train(args: argparse.Namespace) -> int:
    from graft_gbdt import GraftClassifier, GraftRegressor

    X, y, feature_names, task = _load_dataset(args)
    X_train, X_test, y_train, y_test = _train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state
    )

    common_kwargs = dict(
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        grow_policy=args.grow_policy,
        split_method=args.split_method,
        random_state=args.random_state,
    )

    t0 = time.perf_counter()
    if task == "classification":
        model = GraftClassifier(**common_kwargs)
    else:
        model = GraftRegressor(**common_kwargs)
    model.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0

    print(f"Dataset:     {args.csv if args.csv else args.dataset}")
    print(f"Task:        {task}")
    print(f"Samples:     {len(X_train)} train / {len(X_test)} test ({X.shape[1]} features)")
    print(f"Fit time:    {elapsed:.3f}s")

    if task == "classification":
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        train_acc = float(np.mean(train_pred == y_train))
        test_acc = float(np.mean(test_pred == y_test))
        print(f"Train acc:   {train_acc:.4f}")
        print(f"Test acc:    {test_acc:.4f}")
    else:
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        train_rmse = float(np.sqrt(np.mean((train_pred - y_train) ** 2)))
        test_rmse = float(np.sqrt(np.mean((test_pred - y_test) ** 2)))
        ss_res = float(np.sum((y_test - test_pred) ** 2))
        ss_tot = float(np.sum((y_test - np.mean(y_test)) ** 2))
        test_r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        print(f"Train RMSE:  {train_rmse:.4f}")
        print(f"Test RMSE:   {test_rmse:.4f}")
        print(f"Test R^2:    {test_r2:.4f}")

    importances = np.asarray(model.feature_importances_, dtype=np.float64)
    top_k = min(args.top_k, len(feature_names))
    order = np.argsort(-importances)[:top_k]
    print(f"Top {top_k} features (gain):")
    for idx in order:
        print(f"  {feature_names[int(idx)]:<28} {importances[int(idx)]:.4f}")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(out_path))
        print(f"Saved model: {out_path}")

    return 0


def _find_benchmark_script() -> Path | None:
    candidates = [
        Path.cwd() / "benchmarks" / "run_benchmarks.py",
        Path(__file__).resolve().parents[2] / "benchmarks" / "run_benchmarks.py",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def _cmd_benchmark(args: argparse.Namespace) -> int:
    script = _find_benchmark_script()
    if script is None:
        print(
            "Error: benchmarks/run_benchmarks.py not found.",
            file=sys.stderr,
        )
        return 1
    cmd = [sys.executable, str(script), *args.extra]
    proc = subprocess.run(cmd, check=False)
    return int(proc.returncode)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="graft-gbdt",
        description="graft-gbdt: Gradient Boosted Decision Trees from scratch with NumPy.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_info = subparsers.add_parser(
        "info", help="Show package, system, and optional baseline versions."
    )
    p_info.set_defaults(func=_cmd_info)

    p_train = subparsers.add_parser(
        "train", help="Train a graft-gbdt model on a built-in dataset or CSV."
    )
    p_train.add_argument(
        "--dataset",
        choices=["breast_cancer", "wine", "digits", "diabetes"],
        default="breast_cancer",
        help="Built-in scikit-learn dataset (default: breast_cancer).",
    )
    p_train.add_argument("--csv", type=str, default=None, help="Path to a CSV file.")
    p_train.add_argument(
        "--target", type=str, default=None, help="Target column name for --csv."
    )
    p_train.add_argument(
        "--task",
        choices=["auto", "classification", "regression"],
        default="auto",
        help="Task type (default: auto).",
    )
    p_train.add_argument("--n-estimators", type=int, default=100)
    p_train.add_argument("--learning-rate", type=float, default=0.1)
    p_train.add_argument("--max-depth", type=int, default=6)
    p_train.add_argument(
        "--grow-policy", choices=["depthwise", "lossguide"], default="depthwise"
    )
    p_train.add_argument(
        "--split-method", choices=["hist", "exact"], default="hist"
    )
    p_train.add_argument("--test-size", type=float, default=0.2)
    p_train.add_argument("--random-state", type=int, default=42)
    p_train.add_argument("--top-k", type=int, default=10)
    p_train.add_argument(
        "--output", type=str, default=None, help="Optional path to save trained model."
    )
    p_train.set_defaults(func=_cmd_train)

    p_bench = subparsers.add_parser(
        "benchmark", help="Run benchmarks/run_benchmarks.py if available."
    )
    p_bench.add_argument(
        "extra", nargs=argparse.REMAINDER, help="Extra arguments forwarded to benchmark script."
    )
    p_bench.set_defaults(func=_cmd_benchmark)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
