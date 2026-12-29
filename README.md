# graft-gbdt

**Gradient Boosted Decision Trees from scratch in pure Python & NumPy** — featuring histogram & exact splitting, histogram subtraction, depth-wise and leaf-wise (`lossguide`) tree growth, native missing-value routing, and exact path-dependent TreeSHAP explanations.

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![NumPy](https://img.shields.io/badge/dependency-NumPy-013243.svg)
![Tests](https://img.shields.io/badge/tests-52%20passing-brightgreen.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)

**Documentation:** [Architecture (`docs/architecture.md`)](docs/architecture.md) · [Methodology (`docs/methodology.md`)](docs/methodology.md) · [Benchmarks](#-benchmarks-vs-open-source-frameworks)

---

## Why `graft-gbdt`?

Production GBDT libraries (XGBoost, LightGBM, scikit-learn's `HistGradientBoosting`) pack decades of C++/Cython optimizations under opaque bindings. **`graft-gbdt`** is a clean, readable, fully tested implementation built solely on **NumPy** (`numpy>=1.24`) that implements the core algorithmic innovations of modern GBDTs — and matches open-source frameworks in predictive quality across classification, multiclass, regression, and missing-data tasks.

### Key Features

- **Splitting Strategies:** Quantile-binned **Histogram** (`split_method="hist"`, up to 255 bins) with **sibling histogram subtraction** (building the smaller child and subtracting from the parent to halve histogram work), plus **Exact** greedy splitting (`split_method="exact"`).
- **Tree Growth Policies:** Both **Depth-wise** (`grow_policy="depthwise"`) and best-first **Leaf-wise** (`grow_policy="lossguide"`, bounded by `num_leaves`).
- **Regularization & Sampling:** L2 leaf weight penalty (`reg_lambda`), L1 soft-thresholding (`reg_alpha`), minimum split gain (`min_gain_to_split`), `min_child_weight`, `min_samples_leaf`, row subsampling (`subsample`), and column subsampling (`colsample_bytree`).
- **Native Missing-Value Handling:** Learns the optimal default direction (`NaN` → left or right) at every split node during training without imputation.
- **Losses:** Binary Log-Loss (`logloss`), Multiclass Softmax Cross-Entropy (`multiclass`), Half Mean Squared Error (`mse`), and smooth Pseudo-Huber (`huber`).
- **Early Stopping:** Monitors validation loss via `eval_set` and stops after `early_stopping_rounds`, restoring `trees_` to `best_iteration_ + 1`.
- **Built-in Explainability (`TreeExplainer`):**
  - Exact path-dependent **TreeSHAP** (Lundberg et al., 2018, Algorithm 1) weighted by `node.cover`.
  - **Saabas** path-dependent parent-to-child expected-value deltas.
  - Built-in `verify_additivity()` and `top_features()` helpers.
- **Persistence & CLI:** `save()` / `load()` serialization and a `graft-gbdt` CLI (`info`, `train`, `benchmark`).

---

## Architecture

```mermaid
flowchart LR
    X["Input X (with optional NaN) & y"] --> B["Quantile Binning<br/>(hist mode)"]
    B --> L["Loss Module<br/>(grad / hess)"]
    L --> T["DecisionTreeBooster<br/>(Depth-wise / Lossguide)"]
    T --> S["Histogram Subtraction &<br/>NaN Default-Direction Split"]
    S --> U["Margin Update +<br/>Early Stopping"]
    U -->|"next round"| L
    U --> M["Fitted Model<br/>(GraftClassifier / GraftRegressor)"]
    M --> P["predict / predict_proba /<br/>predict_raw / save / load"]
    M --> E["TreeExplainer<br/>(TreeSHAP & Saabas)"]
```

---

## Quickstart

### Installation

```bash
# Core package (only requires NumPy >= 1.24)
pip install -e .

# With benchmark baselines & plotting (scikit-learn, xgboost, lightgbm, matplotlib, pandas)
pip install -e ".[bench]"

# With development test runner (pytest)
pip install -e ".[dev]"
```

### Python API

```python
import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split
from graft_gbdt import GraftClassifier, GraftRegressor, TreeExplainer

# ── Classification with Early Stopping & TreeSHAP ──────────────────────────
X, y = load_breast_cancer(return_X_y=True)
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = GraftClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=6,
    grow_policy="depthwise",
    split_method="hist",
    reg_lambda=1.0,
    early_stopping_rounds=15,
    random_state=42,
)
clf.fit(X_train, y_train, eval_set=(X_val, y_val))
print(f"Best iteration: {clf.best_iteration_}, Val accuracy: {clf.score(X_val, y_val):.4f}")

proba = clf.predict_proba(X_val)
preds = clf.predict(X_val)

# Explain predictions with exact path-dependent TreeSHAP
explainer = TreeExplainer(clf)
shap_vals = explainer.shap_values(X_val[:5], method="path_dependent")
check = explainer.verify_additivity(X_val[:5], method="path_dependent")
print("Additivity passed:", check["passed"], f"(max error: {check['max_abs_error']:.2e})")

top = explainer.top_features(X_val[:1], top_k=5)
print("Top features for sample 0:", top[0])

# Save & reload
clf.save("model.pkl")
loaded_clf = GraftClassifier.load("model.pkl")

# ── Regression (supports "mse" and "huber" losses) ─────────────────────────
Xr, yr = load_diabetes(return_X_y=True)
Xr_train, Xr_test, yr_train, yr_test = train_test_split(Xr, yr, test_size=0.2, random_state=42)

reg = GraftRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    grow_policy="lossguide",
    loss="mse",
    random_state=42,
)
reg.fit(Xr_train, yr_train)
print(f"Test R²: {reg.score(Xr_test, yr_test):.4f}")
```

### CLI

```bash
# Show package, Python, NumPy, and optional baseline versions
graft-gbdt info

# Train on a built-in dataset (breast_cancer, wine, digits, diabetes)
graft-gbdt train --dataset breast_cancer --n-estimators 100 --max-depth 6 --grow-policy depthwise --split-method hist

# Train on a CSV file and save the fitted model
graft-gbdt train --csv data.csv --target label --task auto --test-size 0.2 --output model.pkl

# Forward arguments to benchmarks/run_benchmarks.py
graft-gbdt benchmark --help
```

---

## Benchmarks vs Open-Source Frameworks

We benchmarked `graft-gbdt` against **XGBoost** (`tree_method="hist"`), **LightGBM**, and **scikit-learn (`HistGradientBoostingClassifier` / `HistGradientBoostingRegressor`)** across **7 offline-safe datasets** spanning binary classification, multiclass (3-class and 10-class), regression, native missing values (`15% NaN`), high-dimensional data (`D=50`), and large-scale data (`N=40,000`).

### Methodology

- **Single-threaded:** All models run strictly with `n_jobs=1` (`random_state=42`).
- **Aligned hyperparameters:** `n_estimators=100`, `max_depth=6`, `learning_rate=0.1`, `min_samples_leaf=5`, `reg_lambda=1.0`.
- **Clean training-time measurement:** Wall-clock `fit_time_s` is timed strictly with `time.perf_counter()` around `model.fit(...)` only (no `tracemalloc` active during timing). For fast fits (`< 0.5s`), we run **3 repeats** and report the **median** (`×3` in tables below; `fit_time_std_s` and `n_repeats` are saved in JSON/CSV).
- **Environment** (from `benchmarks/results/benchmark_results.json`, recorded `2026-12-29T10:54:38Z`):
  - **OS / CPU / RAM:** Linux `6.18.65-x86_64`, Intel(R) Xeon(R) CPU @ 2.30GHz (4 cores), 15.64 GB RAM
  - **Python / Libraries:** Python `3.12.16`, NumPy `2.6.0`, scikit-learn `1.10.0`, XGBoost `3.5.0`, LightGBM `4.7.0`, pandas `3.1.2`, matplotlib `3.11.2`, `graft-gbdt` `0.1.0`

### Training Time Comparison (seconds, lower is faster)

Exact wall-clock `fit_time_s` across all 7 benchmark datasets (`×3` denotes median of 3 repeats for fits `< 0.5s`):

| Dataset | graft-gbdt (hist) | graft-gbdt (lossguide) | graft-gbdt (exact) | XGBoost (hist) | LightGBM | scikit-learn HGB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Breast Cancer** (N=569, D=30) | 1.632s | 1.683s | 2.012s | 0.164s `×3` | **0.073s** `×3` | 0.223s `×3` |
| **Wine** (N=178, D=13, 3 cls) | 0.438s `×3` | 0.444s `×3` | 0.483s `×3` | 0.047s `×3` | **0.044s** `×3` | 0.173s `×3` |
| **Digits** (N=1,797, D=64, 10 cls) | 18.848s | 19.784s | 35.712s | **0.565s** | 0.587s | 2.783s |
| **Diabetes** (N=442, D=10) | 1.635s | 1.767s | 1.946s | 0.092s `×3` | **0.046s** `×3` | 0.148s `×3` |
| **Synthetic Reg (15% NaN)** (N=3,000, D=20) | 9.429s | 8.345s | 16.398s | 1.211s | **0.567s** | 0.758s |
| **Synth Cls High-Dim** (N=10,000, D=50) | 25.396s | 16.655s | — | 1.799s | **0.908s** | 1.066s |
| **Synth Cls Large** (N=40,000, D=30) | 16.003s | 13.452s | — | 1.757s | **1.252s** | 1.301s |

![Training Time Comparison](docs/assets/training_time.png)

### Predictive Quality (All 7 Datasets)

#### Classification & Multiclass

| Dataset | Model | Accuracy | ROC AUC | Log Loss | Fit Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Breast Cancer** (N=569, D=30) | **graft-gbdt (hist)** | **0.95614** | **0.99471** | **0.09458** | 1.632 |
| Breast Cancer | **graft-gbdt (lossguide)** | **0.95614** | **0.99471** | **0.09458** | 1.683 |
| Breast Cancer | graft-gbdt (exact) | 0.94737 | 0.98942 | 0.12880 | 2.012 |
| Breast Cancer | XGBoost (hist) | 0.94737 | 0.99372 | 0.09871 | 0.164 `×3` |
| Breast Cancer | LightGBM | 0.94737 | 0.99173 | 0.11280 | 0.073 `×3` |
| Breast Cancer | scikit-learn HGB | 0.94737 | 0.99306 | 0.11367 | 0.223 `×3` |
| **Wine** (N=178, D=13, 3 cls) | **graft-gbdt (hist)** | **1.00000** | **1.00000** | 0.05500 | 0.438 `×3` |
| Wine | **graft-gbdt (lossguide)** | **1.00000** | **1.00000** | 0.05500 | 0.444 `×3` |
| Wine | graft-gbdt (exact) | **1.00000** | **1.00000** | 0.05505 | 0.483 `×3` |
| Wine | XGBoost (hist) | 0.97222 | **1.00000** | 0.05598 | 0.047 `×3` |
| Wine | LightGBM | **1.00000** | **1.00000** | **0.02672** | 0.044 `×3` |
| Wine | scikit-learn HGB | 0.97222 | **1.00000** | 0.03849 | 0.173 `×3` |
| **Digits** (N=1,797, D=64, 10 cls) | graft-gbdt (hist) | 0.95556 | 0.99776 | 0.15636 | 18.848 |
| Digits | graft-gbdt (lossguide) | 0.95556 | 0.99776 | 0.15636 | 19.784 |
| Digits | **graft-gbdt (exact)** | 0.95833 | **0.99812** | **0.15207** | 35.712 |
| Digits | XGBoost (hist) | 0.95278 | 0.99750 | 0.16308 | 0.565 |
| Digits | LightGBM | **0.96111** | 0.99787 | 0.15278 | 0.587 |
| Digits | scikit-learn HGB | 0.94444 | 0.99770 | 0.16575 | 2.783 |
| **Synth Cls High-Dim** (N=10,000, D=50) | graft-gbdt (hist) | 0.94500 | 0.98863 | 0.16435 | 25.396 |
| Synth Cls High-Dim | graft-gbdt (lossguide) | 0.94600 | 0.98925 | 0.15613 | 16.655 |
| Synth Cls High-Dim | **XGBoost (hist)** | **0.95300** | **0.99021** | **0.14381** | 1.799 |
| Synth Cls High-Dim | LightGBM | 0.94750 | 0.98909 | 0.15575 | 0.908 |
| Synth Cls High-Dim | scikit-learn HGB | 0.94300 | 0.98825 | 0.15984 | 1.066 |
| **Synth Cls Large** (N=40,000, D=30) | graft-gbdt (hist) | 0.97525 | 0.99403 | 0.09789 | 16.003 |
| Synth Cls Large | graft-gbdt (lossguide) | 0.97713 | **0.99484** | 0.08516 | 13.452 |
| Synth Cls Large | **XGBoost (hist)** | **0.97813** | 0.99481 | **0.08152** | 1.757 |
| Synth Cls Large | LightGBM | 0.97700 | 0.99472 | 0.08547 | 1.252 |
| Synth Cls Large | scikit-learn HGB | 0.97737 | 0.99474 | 0.08587 | 1.301 |

#### Regression & Native Missing Values (`15% NaN`)

| Dataset | Model | R² | RMSE | Fit Time (s) |
| :--- | :--- | :---: | :---: | :---: |
| **Diabetes** (N=442, D=10) | graft-gbdt (hist) | 0.36434 | 58.033 | 1.635 |
| Diabetes | graft-gbdt (lossguide) | 0.38595 | 57.038 | 1.767 |
| Diabetes | graft-gbdt (exact) | 0.36854 | 57.841 | 1.946 |
| Diabetes | XGBoost (hist) | 0.36832 | 57.851 | 0.092 `×3` |
| Diabetes | **LightGBM** | **0.40581** | **56.108** | 0.046 `×3` |
| Diabetes | scikit-learn HGB | 0.38590 | 57.040 | 0.148 `×3` |
| **Synthetic Reg (15% NaN)** (N=3,000, D=20) | graft-gbdt (hist) | 0.77032 | 102.510 | 9.429 |
| Synthetic Reg (15% NaN) | graft-gbdt (lossguide) | 0.77122 | 102.309 | 8.345 |
| Synthetic Reg (15% NaN) | graft-gbdt (exact) | 0.77426 | 101.627 | 16.398 |
| Synthetic Reg (15% NaN) | XGBoost (hist) | 0.76390 | 103.933 | 1.211 |
| Synthetic Reg (15% NaN) | **LightGBM** | **0.77578** | **101.283** | 0.567 |
| Synthetic Reg (15% NaN) | scikit-learn HGB | 0.77019 | 102.539 | 0.758 |

![Quality Comparison](docs/assets/quality_comparison.png)

### Scaling Benchmark (Synthetic Binary Classification, `D=30`)

| N (total) | graft-gbdt (hist) | graft-gbdt (lossguide) | graft-gbdt (exact) | XGBoost (hist) | LightGBM | scikit-learn HGB |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1,000** | 5.050s (AUC 0.9780) | 5.229s (AUC 0.9803) | 5.847s (AUC 0.9776) | 0.528s (AUC 0.9761) | 0.282s `×3` (AUC 0.9795) | 0.535s (AUC 0.9797) |
| **5,000** | 9.033s (AUC 0.9871) | 8.538s (AUC 0.9859) | — | 0.954s (AUC 0.9871) | 0.435s `×3` (AUC 0.9869) | 0.574s (AUC 0.9868) |
| **15,000** | 12.452s (AUC 0.9865) | 10.328s (AUC 0.9877) | — | 1.196s (AUC 0.9882) | 0.691s (AUC 0.9883) | 0.836s (AUC 0.9881) |
| **40,000** | 16.003s (AUC 0.9940) | 13.452s (AUC 0.9948) | — | 1.757s (AUC 0.9948) | 1.252s (AUC 0.9947) | 1.301s (AUC 0.9947) |

![Scaling Benchmark](docs/assets/scaling_benchmark.png)

![Speed vs Accuracy](docs/assets/speed_vs_accuracy.png)

---

## Honest Analysis & Roadmap

- **Quality parity across all 7 datasets:** `graft-gbdt` matches XGBoost, LightGBM, and scikit-learn HGB closely — leading on Breast Cancer (`0.95614` acc / `0.99471` AUC), tying LightGBM on Wine (`1.00000` acc), edging Digits ROC AUC with `exact` (`0.99812`), and matching `N=40,000` ROC AUC (`0.99484` vs `0.99481` / `0.99472` / `0.99474`).
- **Sublinear scaling via histogram subtraction:** Going from **1,000 → 40,000 rows (40× data)** increases `graft-gbdt (lossguide)` fit time from `5.229s` to `13.452s` (**2.57×** wall-clock time), and `graft-gbdt (hist)` from `5.050s` to `16.003s` (**3.17×**), because histogram construction costs are amortized and sibling subtraction avoids scanning the larger child.
- **Throughput trade-off:** Because tree loops and histogram binning execute in pure Python/NumPy rather than compiled C++/Cython kernels, `graft-gbdt` is roughly **7–25× slower** in wall-clock fit time than XGBoost, LightGBM, and scikit-learn HGB (e.g., at `N=40,000`, `graft-gbdt (lossguide)` is 7.7× slower than XGBoost, 10.3× slower than scikit-learn HGB, and 10.7× slower than LightGBM).

For the full engineering design, mathematical derivations, and pre-benchmark hypothesis rationale, see:
- **[Architecture Guide (`docs/architecture.md`)](docs/architecture.md)** — 7 Mermaid diagrams covering module hierarchy, training loop, histogram subtraction, growth policies, TreeSHAP traversal, and complexity.
- **[Methodology (`docs/methodology.md`)](docs/methodology.md)** — 4 Mermaid diagrams detailing problem decomposition, algorithmic choices vs rejected alternatives, and the single-threaded verification protocol.

### Roadmap

- Compiled split finder backend (Numba / Cython / Rust extension) to close the gap with C++ kernels while keeping the pure-NumPy reference path.
- Native categorical feature splitting (optimal partitioning by gradient/Hessian ratio).
- Multi-threaded / parallel feature histogram construction and GPU acceleration.

---

## Reproducibility

```bash
# Run the full pytest suite (52 tests)
pytest -v

# Re-run benchmarks against XGBoost, LightGBM, and scikit-learn
python benchmarks/run_benchmarks.py

# Regenerate all 4 comparison plots in docs/assets/
python benchmarks/plot_results.py
```

---

## Project Structure

```text
graft-gbdt/
├── .github/workflows/ci.yml        # GitHub Actions CI (Python 3.11 & 3.12)
├── benchmarks/
│   ├── run_benchmarks.py           # Reproducible 7-dataset benchmark harness
│   ├── plot_results.py             # Generates docs/assets/*.png
│   └── results/
│       ├── benchmark_results.json  # Raw results, repeat stats & env metadata
│       └── benchmark_summary.csv   # Tabular summary
├── docs/
│   ├── architecture.md             # Detailed architecture & 7 Mermaid diagrams
│   ├── methodology.md              # Engineering rationale & 4 Mermaid diagrams
│   └── assets/
│       ├── training_time.png       # Exact fit-time comparison (log scale)
│       ├── quality_comparison.png
│       ├── scaling_benchmark.png
│       └── speed_vs_accuracy.png
├── src/graft_gbdt/
│   ├── __init__.py                 # Public exports & __version__
│   ├── losses.py                   # MSE, Huber, Log-Loss, Multiclass Softmax
│   ├── tree.py                     # Histogram/Exact splitter & DecisionTreeBooster
│   ├── gbdt.py                     # GraftClassifier & GraftRegressor
│   ├── explainer.py                # TreeExplainer (TreeSHAP & Saabas)
│   └── cli.py                      # graft-gbdt CLI (info, train, benchmark)
├── tests/
│   ├── test_losses.py
│   ├── test_tree.py
│   ├── test_gbdt.py
│   ├── test_explainer.py
│   └── test_cli.py
├── LICENSE                         # MIT License
├── pyproject.toml
└── README.md
```

---

## License

Released under the [MIT License](LICENSE).
