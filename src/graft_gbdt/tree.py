"""Decision tree booster with vectorized histogram/exact splitting and native NaN handling."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
from typing import Optional

import numpy as np


@dataclass
class TreeNode:
    """A single node in a boosted decision tree."""

    is_leaf: bool
    value: float = 0.0
    feature: int = -1
    threshold: float = 0.0
    default_left: bool = True
    left: Optional["TreeNode"] = None
    right: Optional["TreeNode"] = None
    gain: float = 0.0
    cover: float = 0.0
    node_id: int = 0


def _soft_threshold(g: np.ndarray | float, alpha: float) -> np.ndarray | float:
    """L1 soft-thresholding operator T(g, alpha)."""
    if alpha <= 0.0:
        return g
    if np.ndim(g) == 0:
        gv = float(g)
        if gv > alpha:
            return gv - alpha
        if gv < -alpha:
            return gv + alpha
        return 0.0
    return np.where(g > alpha, g - alpha, np.where(g < -alpha, g + alpha, 0.0))


def _calc_score(g: np.ndarray | float, h: np.ndarray | float, reg_lambda: float, reg_alpha: float) -> np.ndarray | float:
    """Regularized node score: T(G, alpha)^2 / (H + lambda)."""
    t = _soft_threshold(g, reg_alpha)
    return (t * t) / (h + reg_lambda + 1e-12)


def _calc_leaf_weight(g: float, h: float, reg_lambda: float, reg_alpha: float) -> float:
    """Optimal Newton leaf weight: -T(G, alpha) / (H + lambda)."""
    t = float(_soft_threshold(g, reg_alpha))
    return -t / (h + reg_lambda + 1e-12)


def compute_bin_edges(X: np.ndarray, max_bins: int = 255) -> list[np.ndarray]:
    """Compute per-feature split thresholds for histogram binning.

    Returns a list of 1D float64 arrays of strictly increasing thresholds.
    """
    n_features = X.shape[1]
    edges: list[np.ndarray] = []
    max_bins = max(2, int(max_bins))

    for f in range(n_features):
        col = X[:, f]
        valid = col[~np.isnan(col)]
        if valid.size <= 1:
            edges.append(np.empty(0, dtype=np.float64))
            continue

        uniq = np.unique(valid)
        if uniq.size <= 1:
            edges.append(np.empty(0, dtype=np.float64))
            continue

        if uniq.size <= max_bins:
            # Midpoints between unique sorted values
            edges.append(0.5 * (uniq[:-1] + uniq[1:]))
        else:
            percentiles = np.linspace(0.0, 100.0, max_bins + 1)[1:-1]
            quantiles = np.percentile(valid, percentiles)
            quantiles = np.unique(quantiles)
            # Exclude edge equal to max value so right child isn't always empty
            quantiles = quantiles[quantiles < uniq[-1]]
            edges.append(quantiles.astype(np.float64))

    return edges


def bin_features(X: np.ndarray, bin_edges: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Digitize feature matrix into Fortran-ordered integer bin indices.

    Valid bins are ``0 .. n_bins - 1`` where ``n_bins = len(edges) + 1``.
    Missing values (``np.nan``) are placed in bin index ``n_bins``.
    """
    n_samples, n_features = X.shape
    X_binned = np.empty((n_samples, n_features), dtype=np.int32, order="F")
    n_bins_per_feature = np.empty(n_features, dtype=np.int32)

    for f in range(n_features):
        edges = bin_edges[f]
        n_bins = edges.size + 1
        n_bins_per_feature[f] = n_bins
        col = X[:, f]
        if edges.size == 0:
            bins = np.zeros(n_samples, dtype=np.int32)
        else:
            # searchsorted(side='left') places values <= edge[k] in bin k
            bins = np.searchsorted(edges, col, side="left").astype(np.int32)
        nan_mask = np.isnan(col)
        if np.any(nan_mask):
            bins[nan_mask] = n_bins
        X_binned[:, f] = bins

    return X_binned, n_bins_per_feature


class _SplitCandidate:
    """Internal representation of a pending split for tree growth."""

    __slots__ = (
        "node",
        "indices",
        "depth",
        "g_sum",
        "h_sum",
        "feature",
        "threshold",
        "bin_idx",
        "default_left",
        "gain",
        "hist",
    )

    def __init__(
        self,
        node: TreeNode,
        indices: np.ndarray,
        depth: int,
        g_sum: float,
        h_sum: float,
        feature: int = -1,
        threshold: float = 0.0,
        bin_idx: int = -1,
        default_left: bool = True,
        gain: float = -1.0,
        hist: Optional[dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    ) -> None:
        self.node = node
        self.indices = indices
        self.depth = depth
        self.g_sum = g_sum
        self.h_sum = h_sum
        self.feature = feature
        self.threshold = threshold
        self.bin_idx = bin_idx
        self.default_left = default_left
        self.gain = gain
        self.hist = hist


class DecisionTreeBooster:
    """Single second-order gradient boosted decision tree.

    Supports histogram (``"hist"``) and exact (``"exact"``) split finding,
    depth-wise (``"depthwise"``) and leaf-wise (``"lossguide"``) tree growth,
    L1/L2 leaf regularization, column subsampling, and native ``np.nan``
    missing-value routing learned per split.
    """

    def __init__(
        self,
        max_depth: int = 6,
        num_leaves: int = 31,
        grow_policy: str = "depthwise",
        split_method: str = "hist",
        max_bins: int = 255,
        min_child_weight: float = 1.0,
        min_samples_leaf: int = 5,
        reg_lambda: float = 1.0,
        reg_alpha: float = 0.0,
        min_gain_to_split: float = 0.0,
        colsample_bytree: float = 1.0,
        learning_rate: float = 0.1,
        random_state: Optional[int] = None,
    ) -> None:
        if grow_policy not in ("depthwise", "lossguide"):
            raise ValueError(f"grow_policy must be 'depthwise' or 'lossguide', got {grow_policy!r}")
        if split_method not in ("hist", "exact"):
            raise ValueError(f"split_method must be 'hist' or 'exact', got {split_method!r}")

        self.max_depth = int(max_depth)
        self.num_leaves = int(num_leaves)
        self.grow_policy = grow_policy
        self.split_method = split_method
        self.max_bins = int(max_bins)
        self.min_child_weight = float(min_child_weight)
        self.min_samples_leaf = int(min_samples_leaf)
        self.reg_lambda = float(reg_lambda)
        self.reg_alpha = float(reg_alpha)
        self.min_gain_to_split = float(min_gain_to_split)
        self.colsample_bytree = float(colsample_bytree)
        self.learning_rate = float(learning_rate)
        self.random_state = random_state

        self.root: Optional[TreeNode] = None
        self.feature_gains_: Optional[np.ndarray] = None
        self.feature_splits_: Optional[np.ndarray] = None
        self.n_features_in_: int = 0
        self._node_counter: int = 0

    def _new_node_id(self) -> int:
        nid = self._node_counter
        self._node_counter += 1
        return nid

    def _make_leaf(self, g_sum: float, h_sum: float) -> TreeNode:
        weight = _calc_leaf_weight(g_sum, h_sum, self.reg_lambda, self.reg_alpha)
        return TreeNode(
            is_leaf=True,
            value=self.learning_rate * weight,
            cover=float(h_sum),
            node_id=self._new_node_id(),
        )

    def _build_node_histograms(
        self,
        X_binned: np.ndarray,
        n_bins_per_feature: np.ndarray,
        grad: np.ndarray,
        hess: np.ndarray,
        indices: np.ndarray,
        features: np.ndarray,
    ) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Build (G, H, C) histograms for all candidate features on a node."""
        g_sub = grad[indices]
        h_sub = hess[indices]
        hist: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for f_int in features:
            f = int(f_int)
            nb = int(n_bins_per_feature[f])
            if nb <= 1:
                continue
            bins = X_binned[indices, f]
            minlen = nb + 1  # extra bin at index nb holds NaNs
            g_hist = np.bincount(bins, weights=g_sub, minlength=minlen)
            h_hist = np.bincount(bins, weights=h_sub, minlength=minlen)
            c_hist = np.bincount(bins, minlength=minlen)
            hist[f] = (g_hist, h_hist, c_hist)
        return hist

    def _subtract_histograms(
        self,
        parent_hist: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
        child_hist: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    ) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Compute sibling histogram via parent - child subtraction."""
        sib: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for f, (pg, ph, pc) in parent_hist.items():
            cg, ch, cc = child_hist[f]
            sib[f] = (pg - cg, ph - ch, pc - cc)
        return sib

    def _best_split_from_hist(
        self,
        hist: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
        bin_edges: list[np.ndarray],
        g_total: float,
        h_total: float,
        n_total: int,
    ) -> tuple[int, float, int, bool, float]:
        """Find best split across all features from precomputed histograms."""
        parent_score = float(_calc_score(g_total, h_total, self.reg_lambda, self.reg_alpha))
        best_gain = self.min_gain_to_split
        best_feature = -1
        best_threshold = 0.0
        best_bin_idx = -1
        best_default_left = True

        min_cw = self.min_child_weight
        min_sl = self.min_samples_leaf
        lam = self.reg_lambda
        alpha = self.reg_alpha

        for f, (g_hist, h_hist, c_hist) in hist.items():
            edges = bin_edges[f]
            n_splits = edges.size
            if n_splits == 0:
                continue

            g_nan = g_hist[n_splits + 1]
            h_nan = h_hist[n_splits + 1]
            c_nan = c_hist[n_splits + 1]

            # Cumulative sums over bins 0 .. n_splits - 1 (valid left splits)
            g_l_base = np.cumsum(g_hist[:n_splits])
            h_l_base = np.cumsum(h_hist[:n_splits])
            c_l_base = np.cumsum(c_hist[:n_splits])

            g_r_base = g_total - g_nan - g_l_base
            h_r_base = h_total - h_nan - h_l_base
            c_r_base = n_total - c_nan - c_l_base

            # Direction 1: NaNs go left
            g_l = g_l_base + g_nan
            h_l = h_l_base + h_nan
            c_l = c_l_base + c_nan
            valid_1 = (h_l >= min_cw) & (h_r_base >= min_cw) & (c_l >= min_sl) & (c_r_base >= min_sl)
            if np.any(valid_1):
                gains_1 = 0.5 * (
                    _calc_score(g_l[valid_1], h_l[valid_1], lam, alpha)
                    + _calc_score(g_r_base[valid_1], h_r_base[valid_1], lam, alpha)
                    - parent_score
                )
                local_idx = int(np.argmax(gains_1))
                g1 = float(gains_1[local_idx])
                if g1 > best_gain:
                    orig_idx = int(np.flatnonzero(valid_1)[local_idx])
                    best_gain = g1
                    best_feature = f
                    best_bin_idx = orig_idx
                    best_threshold = float(edges[orig_idx])
                    best_default_left = True

            # Direction 2: NaNs go right (only needed if there are missing values)
            if c_nan > 0:
                g_r = g_r_base + g_nan
                h_r = h_r_base + h_nan
                c_r = c_r_base + c_nan
                valid_2 = (h_l_base >= min_cw) & (h_r >= min_cw) & (c_l_base >= min_sl) & (c_r >= min_sl)
                if np.any(valid_2):
                    gains_2 = 0.5 * (
                        _calc_score(g_l_base[valid_2], h_l_base[valid_2], lam, alpha)
                        + _calc_score(g_r[valid_2], h_r[valid_2], lam, alpha)
                        - parent_score
                    )
                    local_idx = int(np.argmax(gains_2))
                    g2 = float(gains_2[local_idx])
                    if g2 > best_gain:
                        orig_idx = int(np.flatnonzero(valid_2)[local_idx])
                        best_gain = g2
                        best_feature = f
                        best_bin_idx = orig_idx
                        best_threshold = float(edges[orig_idx])
                        best_default_left = False

        return best_feature, best_threshold, best_bin_idx, best_default_left, best_gain

    def _best_split_exact(
        self,
        X: np.ndarray,
        grad: np.ndarray,
        hess: np.ndarray,
        indices: np.ndarray,
        features: np.ndarray,
        g_total: float,
        h_total: float,
    ) -> tuple[int, float, int, bool, float]:
        """Exact greedy split finding with native NaN direction learning."""
        parent_score = float(_calc_score(g_total, h_total, self.reg_lambda, self.reg_alpha))
        best_gain = self.min_gain_to_split
        best_feature = -1
        best_threshold = 0.0
        best_default_left = True

        n_total = indices.size
        min_cw = self.min_child_weight
        min_sl = self.min_samples_leaf
        lam = self.reg_lambda
        alpha = self.reg_alpha

        g_sub = grad[indices]
        h_sub = hess[indices]

        for f_int in features:
            f = int(f_int)
            vals = X[indices, f]
            nan_mask = np.isnan(vals)
            has_nan = bool(np.any(nan_mask))

            if has_nan:
                g_nan = float(np.sum(g_sub[nan_mask]))
                h_nan = float(np.sum(h_sub[nan_mask]))
                c_nan = int(np.sum(nan_mask))
                valid_mask = ~nan_mask
                v_valid = vals[valid_mask]
                g_valid = g_sub[valid_mask]
                h_valid = h_sub[valid_mask]
            else:
                g_nan = 0.0
                h_nan = 0.0
                c_nan = 0
                v_valid = vals
                g_valid = g_sub
                h_valid = h_sub

            if v_valid.size < 2:
                continue

            order = np.argsort(v_valid, kind="mergesort")
            v_sorted = v_valid[order]
            diff = v_sorted[:-1] != v_sorted[1:]
            if not np.any(diff):
                continue

            g_sorted = g_valid[order]
            h_sorted = h_valid[order]
            split_pos = np.flatnonzero(diff)

            g_l_base = np.cumsum(g_sorted)[split_pos]
            h_l_base = np.cumsum(h_sorted)[split_pos]
            c_l_base = split_pos + 1

            g_r_base = g_total - g_nan - g_l_base
            h_r_base = h_total - h_nan - h_l_base
            c_r_base = n_total - c_nan - c_l_base

            # Direction 1: NaNs go left
            g_l = g_l_base + g_nan
            h_l = h_l_base + h_nan
            c_l = c_l_base + c_nan
            valid_1 = (h_l >= min_cw) & (h_r_base >= min_cw) & (c_l >= min_sl) & (c_r_base >= min_sl)
            if np.any(valid_1):
                gains_1 = 0.5 * (
                    _calc_score(g_l[valid_1], h_l[valid_1], lam, alpha)
                    + _calc_score(g_r_base[valid_1], h_r_base[valid_1], lam, alpha)
                    - parent_score
                )
                local_idx = int(np.argmax(gains_1))
                g1 = float(gains_1[local_idx])
                if g1 > best_gain:
                    sp = int(split_pos[np.flatnonzero(valid_1)[local_idx]])
                    best_gain = g1
                    best_feature = f
                    best_threshold = float(0.5 * (v_sorted[sp] + v_sorted[sp + 1]))
                    best_default_left = True

            # Direction 2: NaNs go right
            if has_nan:
                g_r = g_r_base + g_nan
                h_r = h_r_base + h_nan
                c_r = c_r_base + c_nan
                valid_2 = (h_l_base >= min_cw) & (h_r >= min_cw) & (c_l_base >= min_sl) & (c_r >= min_sl)
                if np.any(valid_2):
                    gains_2 = 0.5 * (
                        _calc_score(g_l_base[valid_2], h_l_base[valid_2], lam, alpha)
                        + _calc_score(g_r[valid_2], h_r[valid_2], lam, alpha)
                        - parent_score
                    )
                    local_idx = int(np.argmax(gains_2))
                    g2 = float(gains_2[local_idx])
                    if g2 > best_gain:
                        sp = int(split_pos[np.flatnonzero(valid_2)[local_idx]])
                        best_gain = g2
                        best_feature = f
                        best_threshold = float(0.5 * (v_sorted[sp] + v_sorted[sp + 1]))
                        best_default_left = False

        return best_feature, best_threshold, -1, best_default_left, best_gain

    def _partition_indices(
        self,
        X: np.ndarray,
        X_binned: Optional[np.ndarray],
        n_bins_per_feature: Optional[np.ndarray],
        cand: _SplitCandidate,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Split sample indices according to the chosen split candidate."""
        idx = cand.indices
        if X_binned is not None and cand.bin_idx >= 0 and n_bins_per_feature is not None:
            bins = X_binned[idx, cand.feature]
            nb = int(n_bins_per_feature[cand.feature])
            go_left = bins <= cand.bin_idx
            if cand.default_left:
                go_left = go_left | (bins == nb)
        else:
            vals = X[idx, cand.feature]
            go_left = vals <= cand.threshold
            if cand.default_left:
                go_left = go_left | np.isnan(vals)
        return idx[go_left], idx[~go_left]

    def _evaluate_candidate(
        self,
        node: TreeNode,
        indices: np.ndarray,
        depth: int,
        g_sum: float,
        h_sum: float,
        X: np.ndarray,
        grad: np.ndarray,
        hess: np.ndarray,
        features: np.ndarray,
        bin_edges: Optional[list[np.ndarray]],
        X_binned: Optional[np.ndarray],
        n_bins_per_feature: Optional[np.ndarray],
        precomputed_hist: Optional[dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    ) -> _SplitCandidate:
        cand = _SplitCandidate(node, indices, depth, g_sum, h_sum, hist=precomputed_hist)

        # Stopping checks
        if (
            depth >= self.max_depth
            or indices.size < 2 * self.min_samples_leaf
            or h_sum < 2.0 * self.min_child_weight
        ):
            return cand

        if self.split_method == "hist" and X_binned is not None and bin_edges is not None and n_bins_per_feature is not None:
            if precomputed_hist is None:
                precomputed_hist = self._build_node_histograms(
                    X_binned, n_bins_per_feature, grad, hess, indices, features
                )
                cand.hist = precomputed_hist
            feat, thresh, bin_idx, default_left, gain = self._best_split_from_hist(
                precomputed_hist, bin_edges, g_sum, h_sum, int(indices.size)
            )
        else:
            feat, thresh, bin_idx, default_left, gain = self._best_split_exact(
                X, grad, hess, indices, features, g_sum, h_sum
            )

        cand.feature = feat
        cand.threshold = thresh
        cand.bin_idx = bin_idx
        cand.default_left = default_left
        cand.gain = gain
        return cand

    def _apply_split(
        self,
        cand: _SplitCandidate,
        X: np.ndarray,
        grad: np.ndarray,
        hess: np.ndarray,
        features: np.ndarray,
        bin_edges: Optional[list[np.ndarray]],
        X_binned: Optional[np.ndarray],
        n_bins_per_feature: Optional[np.ndarray],
    ) -> tuple[_SplitCandidate, _SplitCandidate]:
        """Turn a leaf candidate into an internal split and return child candidates."""
        left_idx, right_idx = self._partition_indices(X, X_binned, n_bins_per_feature, cand)

        g_left = float(np.sum(grad[left_idx]))
        h_left = float(np.sum(hess[left_idx]))
        g_right = cand.g_sum - g_left
        h_right = cand.h_sum - h_left

        left_node = self._make_leaf(g_left, h_left)
        right_node = self._make_leaf(g_right, h_right)

        node = cand.node
        node.is_leaf = False
        node.feature = cand.feature
        node.threshold = cand.threshold
        node.default_left = cand.default_left
        node.gain = cand.gain
        node.left = left_node
        node.right = right_node

        self.feature_gains_[cand.feature] += cand.gain
        self.feature_splits_[cand.feature] += 1.0

        left_hist = None
        right_hist = None
        if (
            self.split_method == "hist"
            and cand.hist is not None
            and X_binned is not None
            and n_bins_per_feature is not None
            and cand.depth + 1 < self.max_depth
        ):
            # Histogram subtraction: compute smaller child directly, subtract for larger
            if left_idx.size <= right_idx.size:
                left_hist = self._build_node_histograms(
                    X_binned, n_bins_per_feature, grad, hess, left_idx, features
                )
                right_hist = self._subtract_histograms(cand.hist, left_hist)
            else:
                right_hist = self._build_node_histograms(
                    X_binned, n_bins_per_feature, grad, hess, right_idx, features
                )
                left_hist = self._subtract_histograms(cand.hist, right_hist)

        # Free parent histogram reference immediately
        cand.hist = None

        left_cand = self._evaluate_candidate(
            left_node, left_idx, cand.depth + 1, g_left, h_left,
            X, grad, hess, features, bin_edges, X_binned, n_bins_per_feature,
            precomputed_hist=left_hist,
        )
        right_cand = self._evaluate_candidate(
            right_node, right_idx, cand.depth + 1, g_right, h_right,
            X, grad, hess, features, bin_edges, X_binned, n_bins_per_feature,
            precomputed_hist=right_hist,
        )
        return left_cand, right_cand

    def fit(
        self,
        X: np.ndarray,
        grad: np.ndarray,
        hess: np.ndarray,
        bin_edges: Optional[list[np.ndarray]] = None,
        *,
        X_binned: Optional[np.ndarray] = None,
        n_bins_per_feature: Optional[np.ndarray] = None,
        sample_indices: Optional[np.ndarray] = None,
    ) -> "DecisionTreeBooster":
        """Fit a single decision tree to first- and second-order gradients."""
        X = np.asarray(X, dtype=np.float64)
        grad = np.asarray(grad, dtype=np.float64)
        hess = np.asarray(hess, dtype=np.float64)
        n_samples, n_features = X.shape

        self.n_features_in_ = n_features
        self.feature_gains_ = np.zeros(n_features, dtype=np.float64)
        self.feature_splits_ = np.zeros(n_features, dtype=np.float64)
        self._node_counter = 0

        if sample_indices is None:
            indices = np.arange(n_samples, dtype=np.intp)
        else:
            indices = np.asarray(sample_indices, dtype=np.intp)

        g_total = float(np.sum(grad[indices]))
        h_total = float(np.sum(hess[indices]))
        self.root = self._make_leaf(g_total, h_total)

        if (
            self.max_depth <= 0
            or self.num_leaves <= 1
            or indices.size < 2 * self.min_samples_leaf
            or h_total < 2.0 * self.min_child_weight
        ):
            return self

        # Column subsampling
        rng = np.random.default_rng(self.random_state)
        if 0.0 < self.colsample_bytree < 1.0:
            k = max(1, int(round(self.colsample_bytree * n_features)))
            features = np.sort(rng.choice(n_features, size=k, replace=False))
        else:
            features = np.arange(n_features, dtype=np.intp)

        # Prepare histogram bins if requested
        if self.split_method == "hist":
            if bin_edges is None:
                bin_edges = compute_bin_edges(X, max_bins=self.max_bins)
            if X_binned is None or n_bins_per_feature is None:
                X_binned, n_bins_per_feature = bin_features(X, bin_edges)
        else:
            X_binned = None
            n_bins_per_feature = None

        root_cand = self._evaluate_candidate(
            self.root, indices, 0, g_total, h_total,
            X, grad, hess, features, bin_edges, X_binned, n_bins_per_feature,
        )

        n_leaves = 1
        if self.grow_policy == "depthwise":
            queue: deque[_SplitCandidate] = deque()
            if root_cand.feature >= 0 and root_cand.gain > self.min_gain_to_split:
                queue.append(root_cand)
            while queue and n_leaves < self.num_leaves:
                cand = queue.popleft()
                left_c, right_c = self._apply_split(
                    cand, X, grad, hess, features, bin_edges, X_binned, n_bins_per_feature
                )
                n_leaves += 1
                if left_c.feature >= 0 and left_c.gain > self.min_gain_to_split:
                    queue.append(left_c)
                if right_c.feature >= 0 and right_c.gain > self.min_gain_to_split:
                    queue.append(right_c)
        else:
            # lossguide (leaf-wise) max-heap keyed by (-gain, node_id)
            heap: list[tuple[float, int, _SplitCandidate]] = []
            if root_cand.feature >= 0 and root_cand.gain > self.min_gain_to_split:
                heapq.heappush(heap, (-root_cand.gain, root_cand.node.node_id, root_cand))
            while heap and n_leaves < self.num_leaves:
                _, _, cand = heapq.heappop(heap)
                left_c, right_c = self._apply_split(
                    cand, X, grad, hess, features, bin_edges, X_binned, n_bins_per_feature
                )
                n_leaves += 1
                if left_c.feature >= 0 and left_c.gain > self.min_gain_to_split:
                    heapq.heappush(heap, (-left_c.gain, left_c.node.node_id, left_c))
                if right_c.feature >= 0 and right_c.gain > self.min_gain_to_split:
                    heapq.heappush(heap, (-right_c.gain, right_c.node.node_id, right_c))

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict leaf values for all rows in X using vectorized tree routing."""
        if self.root is None:
            raise RuntimeError("DecisionTreeBooster must be fitted before calling predict().")
        X = np.asarray(X, dtype=np.float64)
        n_samples = X.shape[0]
        preds = np.empty(n_samples, dtype=np.float64)
        if n_samples == 0:
            return preds

        if self.root.is_leaf:
            preds.fill(self.root.value)
            return preds

        stack: list[tuple[TreeNode, np.ndarray]] = [(self.root, np.arange(n_samples, dtype=np.intp))]
        while stack:
            node, idx = stack.pop()
            if idx.size == 0:
                continue
            if node.is_leaf:
                preds[idx] = node.value
                continue
            vals = X[idx, node.feature]
            go_left = vals <= node.threshold
            if node.default_left:
                go_left = go_left | np.isnan(vals)
            # node.right and node.left are always non-None for internal nodes
            stack.append((node.right, idx[~go_left]))  # type: ignore[arg-type]
            stack.append((node.left, idx[go_left]))  # type: ignore[arg-type]

        return preds

    def predict_with_path(self, X: np.ndarray) -> tuple[np.ndarray, list[list[int]]]:
        """Predict leaf values and record visited node_ids for each sample."""
        if self.root is None:
            raise RuntimeError("DecisionTreeBooster must be fitted before calling predict_with_path().")
        X = np.asarray(X, dtype=np.float64)
        n_samples = X.shape[0]
        preds = np.empty(n_samples, dtype=np.float64)
        paths: list[list[int]] = [[] for _ in range(n_samples)]
        if n_samples == 0:
            return preds, paths

        for i in range(n_samples):
            node = self.root
            path = paths[i]
            while not node.is_leaf:
                path.append(node.node_id)
                val = X[i, node.feature]
                if np.isnan(val):
                    go_left = node.default_left
                else:
                    go_left = val <= node.threshold
                node = node.left if go_left else node.right  # type: ignore[assignment]
            path.append(node.node_id)
            preds[i] = node.value

        return preds, paths
