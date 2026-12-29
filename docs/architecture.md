# Architecture of `graft-gbdt`

This document provides a complete technical reference for the architecture, data structures, mathematical formulations, algorithms, and complexity characteristics of `graft-gbdt` (`v0.1.0`).

---

## 1. High-Level System Architecture

`graft-gbdt` is organized into five cohesive modules under `src/graft_gbdt/` with `numpy>=1.24` as the sole runtime dependency. The design separates differentiable loss evaluation, tree induction, boosting orchestration, post-hoc explainability, and the command-line interface.

```mermaid
flowchart LR
    CLI["cli.py (graft-gbdt CLI)"] --> GBDT["gbdt.py (_BaseGraft / GraftRegressor / GraftClassifier)"]
    User["Python API (graft_gbdt)"] --> GBDT
    User --> Exp["explainer.py (TreeExplainer)"]
    User --> Tree["tree.py (DecisionTreeBooster)"]

    GBDT --> Losses["losses.py (MSE / Huber / BinaryLogLoss / MulticlassLogLoss)"]
    GBDT --> Tree
    GBDT --> Pickle["Model Persistence (save / load via pickle)"]

    Tree --> Binning["Quantile Binning (compute_bin_edges / bin_features)"]
    Tree --> Hist["Histogram Engine (np.bincount + Subtraction)"]
    Tree --> Exact["Exact Greedy Splitter (mergesort + cumsum)"]

    Exp --> TreeNodes["TreeNode Graph (feature / threshold / default_left / cover / value)"]
    GBDT --> TreeNodes
    CLI --> Bench["benchmarks/run_benchmarks.py (optional subprocess)"]
```

### Public Exports (`src/graft_gbdt/__init__.py`)

| Symbol | Source Module | Role |
|---|---|---|
| `GraftClassifier` | `graft_gbdt.gbdt` | Binary and multiclass GBDT estimator |
| `GraftRegressor` | `graft_gbdt.gbdt` | Continuous-target GBDT estimator (`mse`, `huber`) |
| `DecisionTreeBooster` | `graft_gbdt.tree` | Single second-order boosted decision tree |
| `TreeExplainer` | `graft_gbdt.explainer` | Exact path-dependent TreeSHAP and Saabas attributions |
| `__version__` | `graft_gbdt` | Package version string (`"0.1.0"`) |

---

## 2. Class & Module Hierarchy

```mermaid
classDiagram
    class Loss {
        <<abstract>>
        +int n_outputs
        +init_score(y) ndarray
        +grad_hess(y, raw_pred) tuple
        +predict(raw_pred) ndarray
        +loss_value(y, raw_pred) float
    }

    class MSELoss {
        +int n_outputs = 1
        +init_score(y)
        +grad_hess(y, raw_pred)
        +predict(raw_pred)
        +loss_value(y, raw_pred)
    }

    class HuberLoss {
        +int n_outputs = 1
        +float delta
        +init_score(y)
        +grad_hess(y, raw_pred)
        +predict(raw_pred)
        +loss_value(y, raw_pred)
    }

    class BinaryLogLoss {
        +int n_outputs = 1
        +init_score(y)
        +grad_hess(y, raw_pred)
        +predict(raw_pred)
        +loss_value(y, raw_pred)
    }

    class MulticlassLogLoss {
        +int n_classes
        +int n_outputs
        +init_score(y)
        +grad_hess(y, raw_pred)
        +predict(raw_pred)
        +loss_value(y, raw_pred)
    }

    class TreeNode {
        +bool is_leaf
        +float value
        +int feature
        +float threshold
        +bool default_left
        +TreeNode left
        +TreeNode right
        +float gain
        +float cover
        +int node_id
    }

    class DecisionTreeBooster {
        +int max_depth
        +int num_leaves
        +str grow_policy
        +str split_method
        +int max_bins
        +float min_child_weight
        +int min_samples_leaf
        +float reg_lambda
        +float reg_alpha
        +float min_gain_to_split
        +float colsample_bytree
        +float learning_rate
        +TreeNode root
        +ndarray feature_gains_
        +ndarray feature_splits_
        +fit(X, grad, hess, bin_edges, ...)
        +predict(X) ndarray
        +predict_with_path(X) tuple
    }

    class _BaseGraft {
        +list trees_
        +ndarray base_score_
        +int n_features_in_
        +Loss loss_
        +list bin_edges_
        +dict evals_result_
        +int best_iteration_
        +ndarray feature_importances_
        +ndarray feature_importances_split_
        +predict_raw(X) ndarray
        +save(path)
        +load(path)
    }

    class GraftRegressor {
        +fit(X, y, eval_set)
        +predict(X) ndarray
        +score(X, y) float
    }

    class GraftClassifier {
        +ndarray classes_
        +int n_classes_
        +fit(X, y, eval_set)
        +predict_proba(X) ndarray
        +predict(X) ndarray
        +score(X, y) float
    }

    class TreeExplainer {
        +ndarray expected_value
        +ndarray base_score_
        +int n_features_in_
        +int n_outputs_
        +shap_values(X, method) ndarray
        +verify_additivity(X, atol, method) dict
        +top_features(X, feature_names, top_k, method) list
    }

    Loss <|-- MSELoss
    Loss <|-- HuberLoss
    Loss <|-- BinaryLogLoss
    Loss <|-- MulticlassLogLoss

    _BaseGraft <|-- GraftRegressor
    _BaseGraft <|-- GraftClassifier
    _BaseGraft o-- Loss : uses
    _BaseGraft o-- DecisionTreeBooster : "trees_[round][output]"
    DecisionTreeBooster o-- TreeNode : root
    TreeExplainer --> _BaseGraft : inspects
    TreeExplainer --> TreeNode : traverses
```

---

## 3. End-to-End Training Loop

`_BaseGraft._fit_boosting` orchestrates boosting rounds identically for regression, binary classification, and multiclass classification. When `split_method="hist"`, quantile bin edges and the Fortran-ordered integer matrix `X_binned` are computed **once** before the loop and shared across every tree in every round.

```mermaid
sequenceDiagram
    participant Caller as User / CLI
    participant Est as _BaseGraft
    participant Loss as Loss Object
    participant Bin as Binning Engine
    participant Tree as DecisionTreeBooster

    Caller->>Est: fit(X, y, eval_set)
    Est->>Loss: init_score(y_enc)
    Loss-->>Est: base_score_ [n_outputs]
    alt split_method == "hist"
        Est->>Bin: compute_bin_edges(X, max_bins)
        Bin-->>Est: bin_edges_
        Est->>Bin: bin_features(X, bin_edges_)
        Bin-->>Est: X_binned (Fortran int32), n_bins_per_feature
    end
    Est->>Est: raw_pred = tile(base_score_, n_samples)

    loop Round m = 0 .. n_estimators - 1
        Est->>Loss: grad_hess(y_enc, raw_pred)
        Loss-->>Est: grad, hess
        Est->>Est: Optional row subsample (without replacement)
        loop Output k = 0 .. n_outputs - 1
            Est->>Tree: fit(X, g_k, h_k, bin_edges_, X_binned, sample_indices)
            Note over Tree: Leaf values already include learning_rate
            Tree-->>Est: fitted tree (root, feature_gains_, feature_splits_)
            Est->>Tree: predict(X)
            Tree-->>Est: update
            Est->>Est: raw_pred[:, k] += update
            opt eval_set provided
                Est->>Tree: predict(X_val)
                Tree-->>Est: val_update
                Est->>Est: val_raw_pred[:, k] += val_update
            end
        end
        Est->>Loss: loss_value(y_enc, raw_pred)
        Loss-->>Est: evals_result_["train"]
        opt eval_set provided
            Est->>Loss: loss_value(y_val, val_raw_pred)
            Loss-->>Est: evals_result_["val"]
            Note over Est: Stop if no improvement > 1e-12 for early_stopping_rounds
        end
    end

    opt early_stopping_rounds triggered
        Est->>Est: trees_ = trees_[:best_iteration_ + 1]
    end
    Est->>Est: _compute_importances() (normalized gain & split counts)
    Est-->>Caller: fitted estimator
```

### Data Shapes Across Tasks

| Task | `n_outputs` | `base_score_` | `trees_` | `predict_raw(X)` | `shap_values(X)` |
|---|---|---|---|---|---|
| Regression (`mse`, `huber`) | `1` | `(1,)` | `[n_rounds][1]` | `(n_samples,)` | `(n_samples, n_features)` |
| Binary classification (`logloss`) | `1` | `(1,)` | `[n_rounds][1]` | `(n_samples,)` | `(n_samples, n_features)` |
| Multiclass classification (`multiclass`) | `K` | `(K,)` | `[n_rounds][K]` | `(n_samples, K)` | `(n_samples, K, n_features)` |

---

## 4. Histogram Construction, Sibling Subtraction & Native `NaN` Routing

In `split_method="hist"`, continuous features are digitized once into `int32` Fortran-contiguous columns (`order="F"`) so per-column slice gathering `X_binned[indices, f]` stays cache-friendly.

- Valid bins occupy indices `0 .. n_bins - 1`, where `n_bins = len(edges) + 1`.
- Missing values (`np.nan`) are mapped to the dedicated sentinel bin `n_bins`.
- `np.bincount(..., minlength=n_bins + 1)` accumulates gradient sum `G`, Hessian sum `H`, and sample count `C` for every bin in vectorized C loops.

```mermaid
flowchart TD
    Start["Parent Node (G, H, C histograms + sample indices)"] --> CheckStop{"Stop check: depth >= max_depth or n < 2*min_samples_leaf or H < 2*min_child_weight"}
    CheckStop -->|Yes| Leaf["Keep as Leaf (value = lr * -T(G, alpha) / (H + lambda))"]
    CheckStop -->|No| Scan["For each candidate feature f"]

    Scan --> CumSum["Prefix sums: g_l_base = cumsum(g_hist[:n_splits]), h_l_base, c_l_base"]
    CumSum --> Dir1["Direction 1 (default_left = True): add g_nan, h_nan, c_nan to left"]
    CumSum --> Dir2["Direction 2 (default_left = False, if c_nan > 0): add NaN stats to right"]
    Dir1 --> Gain["Vectorized gain check with min_child_weight and min_samples_leaf"]
    Dir2 --> Gain
    Gain --> Best{"Best gain > min_gain_to_split?"}
    Best -->|No| Leaf
    Best -->|Yes| Partition["Partition indices using chosen (feature, bin_idx, default_left)"]

    Partition --> SizeCmp{"len(left_idx) <= len(right_idx)?"}
    SizeCmp -->|Yes| BuildL["Build left_hist via np.bincount(left_idx)"]
    BuildL --> SubR["right_hist = parent_hist - left_hist"]
    SizeCmp -->|No| BuildR["Build right_hist via np.bincount(right_idx)"]
    BuildR --> SubL["left_hist = parent_hist - right_hist"]

    SubR --> Free["Free cand.hist reference immediately"]
    SubL --> Free
    Free --> EvalChildren["Evaluate left & right child split candidates"]
```

### Exact Greedy Splitting (`split_method="exact"`)

When `split_method="exact"`, `DecisionTreeBooster._best_split_exact` separates `np.nan` entries, sorts valid feature values with `np.argsort(..., kind="mergesort")`, evaluates cumulative gradient/Hessian sums strictly at boundaries where adjacent values differ (`v_sorted[:-1] != v_sorted[1:]`), and tests both `default_left=True` and `default_left=False`. Split thresholds are exact midpoints `0.5 * (v_sorted[sp] + v_sorted[sp + 1])`.

---

## 5. Growth Policies: Depth-Wise vs Leaf-Wise (`lossguide`)

Both policies enforce `max_depth`, `num_leaves`, `min_samples_leaf`, `min_child_weight`, and `min_gain_to_split`. They differ purely in the frontier data structure used to select the next split candidate.

```mermaid
flowchart TD
    subgraph DepthWise["grow_policy = 'depthwise' (BFS deque)"]
        DW0["Root (depth 0)"] --> DW1["Left (depth 1)"]
        DW0 --> DW2["Right (depth 1)"]
        DW1 --> DW3["LL (depth 2)"]
        DW1 --> DW4["LR (depth 2)"]
        DW2 --> DW5["RL (depth 2)"]
        DW2 --> DW6["RR (depth 2)"]
    end

    subgraph LossGuide["grow_policy = 'lossguide' (Max-Heap by gain)"]
        LG0["Root (pop 1st)"] --> LG1["Left (pop 2nd: higher gain)"]
        LG0 --> LG2["Right (remains leaf if lower gain)"]
        LG1 --> LG3["LL (pop 3rd: highest gain)"]
        LG1 --> LG4["LR (leaf)"]
        LG3 --> LG5["LLL (leaf)"]
        LG3 --> LG6["LLR (leaf)"]
    end
```

- **`depthwise`** (`collections.deque`): pops FIFO (`popleft()`), producing balanced trees up to `max_depth` while respecting `n_leaves < num_leaves`.
- **`lossguide`** (`heapq`): stores tuples `(-gain, node_id, cand)` to deterministically pop the leaf with the largest split gain, yielding asymmetric trees that focus capacity on high-residual regions.

---

## 6. Explainability Architecture (`TreeExplainer`)

`TreeExplainer` compiles each `DecisionTreeBooster` into a lightweight `_CompiledTree` storing the root reference and precomputed cover-weighted node expected values (`node_expected[id(node)]`).

```mermaid
flowchart TD
    Init["TreeExplainer(model)"] --> Compile["Compile each tree[k] into _CompiledTree"]
    Compile --> EV["Compute expected_value = base_score_ + sum(root expected values)"]
    EV --> Dispatch{"method"}

    Dispatch -->|"path_dependent"| TS["TreeSHAP Algorithm 1 (_treeshap_recurse)"]
    TS --> Extend["Extend path weights (m_d, m_z, m_o, m_w)"]
    Extend --> LeafCheck{"node.is_leaf?"}
    LeafCheck -->|Yes| UnwindSum["For i in 1..len(m)-1: phi[m_d[i]] += _unwound_path_sum * (o - z) * value"]
    LeafCheck -->|No| Split["Determine hot/cold branch (handles NaN via default_left)"]
    Split --> Repeat{"Feature already on path?"}
    Repeat -->|Yes| Unwind["Save (iz, io) and _unwind_path(m, k)"]
    Repeat -->|No| DefW["iz = 1.0, io = 1.0"]
    Unwind --> Recurse["Recurse hot (iz * h_frac, io) and cold (iz * c_frac, 0.0)"]
    DefW --> Recurse

    Dispatch -->|"saabas"| SB["Saabas Traversal (_saabas_sample)"]
    SB --> Delta["Follow sample path: phi[feature] += E[child] - E[parent]"]
```

### Additivity Sequence

```mermaid
sequenceDiagram
    participant User
    participant Exp as TreeExplainer
    participant Model as Graft Estimator

    User->>Exp: verify_additivity(X, atol=1e-5, method="path_dependent")
    Exp->>Exp: shap_values(X, method)
    Exp->>Model: predict_raw(X)
    Model-->>Exp: raw_pred
    Exp->>Exp: reconstructed = expected_value + sum(contrib, axis=-1)
    Exp->>Exp: abs_err = abs(reconstructed - raw_pred)
    Exp-->>User: {passed, max_abs_error, mean_abs_error, atol, method}
```

> **Note on `expected_value` vs `base_score_`:** `TreeExplainer` preserves the raw offset on `explainer.base_score_` and sets `explainer.expected_value = base_score_ + sum_t E[tree_t(X)]`, where `E[tree_t(X)]` is the cover-weighted expectation computed recursively from `node.cover`. Because Newton-regularized leaf weights do not generally have exact zero cover-weighted mean, including `sum_t E[tree_t(X)]` ensures exact local additivity to floating-point precision (`~1e-15` to `~1e-14` in practice).

---

## 7. Inference, Persistence & CLI

- **Vectorized Prediction (`DecisionTreeBooster.predict`)**: Uses an explicit DFS stack `[(node, idx)]` to route batches of row indices through each split simultaneously with NumPy boolean masks, supporting `np.nan` via `default_left`. Single-leaf trees short-circuit via `preds.fill(root.value)`.
- **Path Inspection (`predict_with_path`)**: Traverses sample-by-sample and returns both predictions and lists of visited `node_id`s.
- **Persistence (`save` / `load`)**: Serializes the complete estimator (including `trees_`, `base_score_`, `bin_edges_`, `loss_`, `evals_result_`, and `classes_`) via Python `pickle` with strict `isinstance(obj, cls)` validation on load.
- **CLI (`src/graft_gbdt/cli.py`)**: Built with `argparse` exposing:
  - `graft-gbdt info` — package, Python, platform, NumPy, CPU count, and optional baseline versions (`scikit-learn`, `xgboost`, `lightgbm`, `matplotlib`, `pandas`).
  - `graft-gbdt train` — fits `GraftClassifier` or `GraftRegressor` on built-in datasets (`breast_cancer`, `wine`, `digits`, `diabetes`) or `--csv`/`--target`, prints metrics and top-k gain feature importances, optionally writes `--output`.
  - `graft-gbdt benchmark` — locates and executes `benchmarks/run_benchmarks.py` with forwarded extra arguments.

---

## 8. Mathematical Formulations

### Second-Order Taylor Objective

At boosting round $m$, given current raw predictions $\hat{y}_i^{(m-1)}$, the additive tree $f_m$ minimizes the regularized second-order approximation:

$$\mathcal{L}^{(m)} \approx \sum_{i=1}^{n} \left[ g_i f_m(x_i) + \frac{1}{2} h_i f_m(x_i)^2 \right] + \Omega(f_m), \qquad \Omega(f) = \lambda \frac{1}{2} \sum_{j=1}^{T} w_j^2 + \alpha \sum_{j=1}^{T} |w_j|$$

where $g_i = \partial_{\hat{y}} \ell(y_i, \hat{y}_i)$ and $h_i = \partial_{\hat{y}}^2 \ell(y_i, \hat{y}_i)$.

### L1 Soft-Thresholding & Optimal Leaf Weight

Define the L1 soft-thresholding operator `_soft_threshold(G, alpha)`:

$$T(G, \alpha) = \begin{cases} G - \alpha & \text{if } G > \alpha \\ G + \alpha & \text{if } G < -\alpha \\ 0 & \text{if } |G| \le \alpha \end{cases}$$

For a leaf containing aggregated gradient $G = \sum_{i \in I_j} g_i$ and Hessian $H = \sum_{i \in I_j} h_i$:

- **Node score** (`_calc_score`): $\displaystyle S(G, H) = \frac{T(G, \alpha)^2}{H + \lambda + \epsilon}$, where $\epsilon = 10^{-12}$
- **Optimal leaf weight** (`_calc_leaf_weight`): $\displaystyle w_j^* = -\frac{T(G, \alpha)}{H + \lambda + \epsilon}$
- **Stored leaf value** (`_make_leaf`): $\displaystyle v_j = \eta \cdot w_j^*$, where $\eta$ is `learning_rate`
- **Split gain**: $\displaystyle \text{Gain} = \frac{1}{2} \left[ S(G_L, H_L) + S(G_R, H_R) - S(G, H) \right]$

### Loss Functions (`src/graft_gbdt/losses.py`)

| Loss (`get_loss` key) | Objective $\ell(y, f)$ | Gradient $g$ | Hessian $h$ | `init_score(y)` | `predict(f)` |
|---|---|---|---|---|---|
| `MSELoss` (`"mse"`) | $\frac{1}{2}(f - y)^2$ | $f - y$ | $1$ | $\text{mean}(y)$ | $f$ |
| `HuberLoss` (`"huber"`) | $\delta^2\left(\sqrt{1 + (r/\delta)^2} - 1\right)$, $r = f - y$ | $\dfrac{r}{\sqrt{1 + (r/\delta)^2}}$ | $\dfrac{1}{\left(1 + (r/\delta)^2\right)^{3/2}}$ | $\text{median}(y)$ | $f$ |
| `BinaryLogLoss` (`"logloss"`) | $\log(1 + e^f) - yf$ | $\sigma(f) - y$ | $\max(\sigma(f)(1 - \sigma(f)), 10^{-12})$ | $\log\dfrac{\bar{p}}{1 - \bar{p}}$ | $\sigma(f)$ |
| `MulticlassLogLoss` (`"multiclass"`) | $-\log p_y$, $p = \text{softmax}(f)$ | $p_k - \mathbb{I}[k = y]$ | $\max(p_k(1 - p_k), 10^{-12})$ | $\log \bar{p} - \text{mean}(\log \bar{p})$ | $\text{softmax}(f)$ |

---

## 9. Complexity Analysis

Let $N$ = training samples, $D$ = features, $B$ = `max_bins`, $T$ = `n_estimators`, $K$ = `n_outputs`, $L$ = leaves per tree, and $d$ = `max_depth`.

| Component | Time Complexity | Memory Footprint | Notes |
|---|---|---|---|
| Quantile binning (once per fit) | $O(D \cdot N \log N)$ | $O(N \cdot D)$ (`int32`, Fortran order) | Amortized across all $T \cdot K$ trees |
| Histogram build (no subtraction) | $O(N \cdot D)$ per depth level | $O(L \cdot D \cdot B)$ | Uses vectorized `np.bincount` |
| Histogram build (with subtraction) | Build smaller child only; $O(D \cdot B)$ subtract | $O(\text{frontier} \cdot D \cdot B)$ | Parent hist freed immediately in `_apply_split` |
| Split scan from histogram | $O(D \cdot B)$ per node | $O(B)$ temporary arrays | Vectorized `np.cumsum` |
| Exact greedy split scan | $O(N \cdot D \log N)$ at root (per tree) | $O(N)$ per feature sort | `mergesort` on valid (non-NaN) values |
| Depth-wise vs Leaf-wise | Same asymptotic work for equal $L$ | Queue $O(2^d)$ vs Heap $O(L)$ | `lossguide` expands highest-gain frontier first |
| Vectorized tree `predict(X)` | $O(N \cdot d)$ per tree | $O(N)$ index masks | Batched DFS stack routing |
| `TreeExplainer` (`saabas`) | $O(N_{\text{exp}} \cdot T \cdot K \cdot d)$ | $O(T \cdot K \cdot L)$ compiled nodes | Single path traversal per sample/tree |
| `TreeExplainer` (`path_dependent`) | $O(N_{\text{exp}} \cdot T \cdot K \cdot L \cdot d^2)$ | $O(T \cdot K \cdot L + d)$ recursion | Exact TreeSHAP Algorithm 1 |
