# Engineering Methodology & Design Rationale

This document records the engineering reasoning, pre-benchmark hypotheses, algorithmic trade-offs, and verification protocol established **before** running benchmarks or claiming results for `graft-gbdt`.

---

## 1. Why Histogram GBDT from Scratch?

On structured tabular data, Gradient Boosted Decision Trees (XGBoost, LightGBM, scikit-learn `HistGradientBoosting`) remain consistently competitive with or superior to deep neural networks while requiring orders of magnitude less tuning and compute. Yet production GBDT libraries hide their core mechanics behind tens of thousands of lines of C++, OpenMP, and platform-specific SIMD code.

We chose to build `graft-gbdt` as a pure-Python + NumPy implementation with **zero compiled extensions** because:

1. **Algorithmic transparency:** Every mechanism that gives modern GBDTs their power — second-order Newton updates, quantile histograms, sibling histogram subtraction, native `NaN` default-direction learning, L1/L2 leaf regularization, and exact path-dependent TreeSHAP — can be read and verified in ~1,400 lines of clean Python.
2. **Faithful apples-to-apples study:** Rather than building a toy first-order stump booster, implementing the *same* algorithmic primitives as XGBoost/LightGBM allows a meaningful side-by-side comparison of predictive quality, scaling slope, and raw kernel speed.
3. **Self-contained reproducibility:** With `numpy>=1.24` as the only runtime dependency, any contributor can inspect, modify, test, and reproduce results on any CPU machine in seconds.

---

## 2. Scientific Workflow: Hypothesis to Verification

Before optimizing or plotting anything, we enforced a strict separation between design, correctness proofs, and comparative benchmarking.

```mermaid
flowchart LR
    P["1. Problem Framing (Tabular GBDT Core)"] --> H["2. Hypotheses (Quality / Scaling / Speed Gap)"]
    H --> D["3. Design Choices (Algorithms + Rejections)"]
    D --> I["4. Implementation (losses / tree / gbdt / explainer)"]
    I --> V["5. Correctness Proofs (Finite Diff / Additivity / Edge Cases)"]
    V --> B["6. Single-Threaded Benchmarks (Fixed Seeds + Aligned Params)"]
    B --> A["7. Honest Analysis (Compare Observations vs Hypotheses)"]
```

---

## 3. Problem Decomposition & Pre-Benchmark Hypotheses

Before running any benchmark script, we formulated explicit, falsifiable hypotheses:

| ID | Dimension | Pre-Benchmark Hypothesis | How We Test It |
|---|---|---|---|
| **H1** | Predictive Quality | With aligned hyperparameters (`n_estimators=100`, `max_depth=6`, `learning_rate=0.1`), `graft-gbdt` should match XGBoost, LightGBM, and scikit-learn HGB closely across binary, multiclass, and regression tasks (same underlying 2nd-order boosting math). | Accuracy, ROC-AUC, log-loss, RMSE, and R² on real sklearn datasets (`breast_cancer`, `wine`, `digits`, `diabetes`) and synthetic datasets. |
| **H2** | Missing-Value Handling | Native learned `default_left` routing should preserve regression quality under 15% injected `NaN` values on par with XGBoost/LightGBM/sklearn HGB without requiring external imputation. | Synthetic regression benchmark with 15% random `NaN` entries in both train and test splits. |
| **H3** | Scaling Slope | Pre-binning once into Fortran-ordered `int32` columns plus sibling histogram subtraction (`parent - smaller_child`) should yield strongly **sublinear** wall-clock time growth relative to dataset size `N`, because fixed Python per-node overhead dominates at small `N` while vectorized `np.bincount` scales linearly with `N`. | Scaling sweep on synthetic classification (`N = 1,000` to `40,000`, `D = 30`). |
| **H4** | Absolute Kernel Speed | Pure Python tree-control loops and per-node dictionary allocations will remain **significantly slower** (roughly an order of magnitude or more) than C++/Cython kernels in XGBoost, LightGBM, and scikit-learn HGB. | Single-threaded (`n_jobs=1`) wall-clock `fit_time_s` using `time.perf_counter()` with `tracemalloc` disabled during timing. |

---

## 4. Algorithmic Design Decisions & Alternatives Rejected

Every major component in `graft-gbdt` involved choosing one algorithmic design and deliberately rejecting simpler or heavier alternatives.

```mermaid
flowchart TD
    Root["graft-gbdt Design Decisions"]

    Root --> Opt["Optimization Order"]
    Opt --> OptYes["CHOSEN: 2nd-Order Newton (grad + hess)"]
    Opt --> OptNo["REJECTED: 1st-Order Gradient Only (slower convergence, no curvature weighting)"]

    Root --> Bin["Split Finding"]
    Bin --> BinYes["CHOSEN: Quantile Histogram + Exact Mode"]
    Bin --> BinNo["REJECTED: Uniform-Width Bins (wastes bins on skewed features)"]

    Root --> Sub["Child Histograms"]
    Sub --> SubYes["CHOSEN: Sibling Subtraction (parent - smaller)"]
    Sub --> SubNo["REJECTED: Rebuild Both Children (doubles bincount work)"]

    Root --> NaN["Missing Values"]
    NaN --> NaNYes["CHOSEN: Learned default_left per Split"]
    NaN --> NaNNo["REJECTED: Mean/Median Imputation (destroys informative missingness)"]

    Root --> Reg["Regularization"]
    Reg --> RegYes["CHOSEN: L1 Soft-Threshold + L2 Ridge Penalty"]
    Reg --> RegNo["REJECTED: Depth/Count Pruning Only (weaker bias-variance control)"]

    Root --> XAI["Explainability"]
    XAI --> XAIYes["CHOSEN: Exact TreeSHAP + Saabas"]
    XAI --> XAINo["REJECTED: Permutation/Kernel Approximation (noisy, slow, non-additive)"]
```

### Detailed Rationale by Choice

1. **Second-Order Newton Boosting vs. First-Order Gradient Boosting**
   - First-order GBDT computes leaf values via line search or unscaled gradient means, ignoring local curvature.
   - Using analytical gradients and diagonal Hessians yields closed-form Newton leaf weights `-T(G, alpha) / (H + lambda)` and unified split gains across MSE, Pseudo-Huber, binary logistic loss, and multiclass softmax.
   - **Trade-off:** Requires twice-differentiable losses; for Huber, we chose the smooth **Pseudo-Huber** formulation so the Hessian is strictly positive and continuous everywhere (unlike piecewise Huber whose second derivative drops to zero in the linear tails).

2. **Quantile Binning vs. Uniform-Width Binning**
   - Uniform bins collapse skewed distributions into a few occupied buckets while leaving most bins empty.
   - Computing unique midpoints when `len(unique) <= max_bins` and percentile quantiles otherwise preserves resolution where data density actually lives.
   - **Memory layout:** Storing `X_binned` in Fortran order (`order="F"`) makes per-feature column indexing contiguous for `np.bincount`.

3. **Sibling Histogram Subtraction**
   - At any split with sample counts `n_L <= n_R`, building the histogram only on the smaller child and computing `right_hist = parent_hist - left_hist` cuts the number of `np.bincount` passes by at least half (and much more on unbalanced `lossguide` splits).
   - **Memory discipline:** `cand.hist` is cleared immediately after creating children so parent histograms do not accumulate across the tree.

4. **Dual Growth Policies (`depthwise` & `lossguide`)**
   - `depthwise` (BFS `deque`) mimics XGBoost's default balanced tree growth.
   - `lossguide` (max-heap keyed by `(-gain, node_id)`) mimics LightGBM's leaf-wise growth, letting users trade balance for faster loss reduction on larger datasets.

5. **Native `NaN` Default-Direction Routing**
   - Assigning missing values to a dedicated histogram bin (`n_bins`) lets every split evaluate both `default_left=True` and `default_left=False` in the same vectorized pass.
   - Missingness becomes an informative signal rather than an artifact of preprocessing.

6. **Exact Path-Dependent TreeSHAP vs. Approximations**
   - Monte Carlo permutation SHAP is slow, stochastic, and violates exact additivity at finite sample budgets.
   - Implementing Lundberg et al. (2018) Algorithm 1 directly on `node.cover` weights guarantees deterministic, exact local additivity (`expected_value + sum(phi) == predict_raw(x)`).
   - **Key subtlety:** Because L2-regularized Newton leaf weights do not necessarily have zero cover-weighted mean per tree, `TreeExplainer.expected_value` explicitly includes `sum_t E[tree_t(X)]` while keeping the raw offset on `explainer.base_score_`.

---

## 5. Pre-Benchmark Expected Trade-Off Map

Before running benchmarks, we mapped the expected positioning of `graft-gbdt` relative to compiled open-source frameworks:

```mermaid
flowchart TD
    subgraph HighControl["High Transparency / Pure Python + NumPy"]
        G["graft-gbdt (hist / lossguide / exact)"]
    end

    subgraph Compiled["Compiled C++ / Cython Engines"]
        X["XGBoost (hist)"]
        L["LightGBM"]
        S["sklearn HistGradientBoosting"]
    end

    G -->|"Expected: Parity"| Q["Predictive Quality & NaN Handling"]
    X -->|"Baseline"| Q
    L -->|"Baseline"| Q
    S -->|"Baseline"| Q

    G -->|"Expected: Strong sublinear slope (small -> large N)"| SC["Histogram Scaling Behavior"]
    G -->|"Expected: Slower raw wall-clock (Python loop overhead)"| SP["Absolute Single-Thread Throughput"]
    X -->|"Expected: Fastest / Near-fastest"| SP
    L -->|"Expected: Fastest / Near-fastest"| SP
    S -->|"Expected: Fast (OpenMP/Cython)"| SP
```

---

## 6. Verification & Benchmarking Protocol

We designed verification in three independent layers so that benchmark numbers are never collected on mathematically incorrect code:

```mermaid
stateDiagram-v2
    [*] --> UnitMath: Analytical vs Finite-Diff Gradients
    UnitMath --> TreeInvariants: Exact vs Hist / NaN / Regularization
    TreeInvariants --> ModelInvariants: Probabilities / Early Stopping / Save-Load
    ModelInvariants --> ExplainabilityProofs: TreeSHAP & Saabas Additivity
    ExplainabilityProofs --> BenchGate: All pytest Checks Green
    BenchGate --> BenchmarkRun: Single-Threaded Aligned Suite
    BenchmarkRun --> [*]
```

### Correctness Layer (`tests/`)
- **Losses (`test_losses.py`):** Verify every analytical gradient and Hessian against central finite differences (`atol=1e-5`), plus `init_score`, `predict`, `loss_value`, and `get_loss` registry behavior.
- **Trees (`test_tree.py`):** Verify `exact` vs `hist` split finding, `depthwise` vs `lossguide`, L1/L2 shrinkage effects, native `NaN` routing, `colsample_bytree` determinism, and degenerate inputs (constant targets, single sample, all-`NaN` columns).
- **Estimators (`test_gbdt.py`):** Verify classification accuracy and regression R², probability normalization (`sum == 1`), `early_stopping_rounds` pruning `trees_` to `best_iteration_ + 1`, normalized `feature_importances_`, bit-exact `save`/`load` round-trips, and missing values in both train and test.
- **Explainer (`test_explainer.py`):** Verify local additivity for both `path_dependent` and `saabas` on regression, binary, and multiclass models, output shapes, and `top_features`.
- **CLI (`test_cli.py`):** Smoke-test `info` and `train` end-to-end.

### Fair Benchmarking Protocol (`benchmarks/run_benchmarks.py`)
To avoid apples-to-oranges comparisons:
1. **Single-threaded execution:** All libraries are configured to single-threaded mode (`n_jobs=1` / `n_threads=1` where applicable) so algorithmic efficiency is compared rather than thread-pool scaling.
2. **Aligned hyperparameters & fixed seed:** Same `random_state=42`, `n_estimators=100`, `max_depth=6`, and `learning_rate=0.1` across models.
3. **Uncontaminated wall-clock timing:** `fit_time_s` is measured with `time.perf_counter()` strictly around `model.fit(...)` with `tracemalloc` **disabled** (memory profiling runs separately so allocation hooks never distort pure-Python loop timing).
4. **Offline-safe, diverse dataset mix:** Binary classification, multiclass classification, regression, synthetic regression with 15% injected `NaN`, and synthetic classification scaling curves.

---

## 7. Connecting Hypotheses to Post-Benchmark Evaluation

This methodology intentionally separates pre-benchmark expectations from measured outputs:

- Live benchmark tables, exact timings, system metadata, and generated charts live exclusively in **`benchmarks/results/`**, **`docs/assets/`**, and **`README.md`**.
- When interpreting those results against **H1–H4**:
  - **H1 (Quality)** is confirmed when `graft-gbdt` tracks XGBoost, LightGBM, and scikit-learn HGB closely on Accuracy, ROC-AUC, R², and RMSE.
  - **H2 (Missing values)** is confirmed when `graft-gbdt` handles 15% `NaN` injection without collapsing relative to native-NaN baselines.
  - **H3 (Scaling)** is evaluated by comparing the time ratio from `N = 1,000` to `N = 40,000` against the `40x` growth in sample count.
  - **H4 (Raw speed)** frames the honest engineering roadmap: replacing the remaining Python loop over features/nodes with Numba, Cython, or Rust kernels while keeping the reference NumPy implementation intact for clarity.
