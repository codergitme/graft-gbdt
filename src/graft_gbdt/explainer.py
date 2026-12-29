"""Tree explainability for graft-gbdt models.

Implements:
- Exact path-dependent TreeSHAP (Lundberg et al., 2018, Algorithm 1) using
  node cover weights recorded during tree construction.
- Saabas-style path-dependent feature attribution (exact parent-to-child
  expected-value deltas along the decision path).

Both methods satisfy local additivity:
    expected_value + sum(shap_values[i]) == predict_raw(X)[i]
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def _node_expected_value(node: Any) -> float:
    """Recursively compute cover-weighted expected value of a tree node."""
    if node.is_leaf:
        return float(node.value)
    left_c = float(node.left.cover) if node.left is not None else 0.0
    right_c = float(node.right.cover) if node.right is not None else 0.0
    total_c = left_c + right_c
    if total_c <= 0.0:
        return float(node.value)
    left_v = _node_expected_value(node.left) if node.left is not None else 0.0
    right_v = _node_expected_value(node.right) if node.right is not None else 0.0
    return (left_c * left_v + right_c * right_v) / total_c


class _CompiledTree:
    """Lightweight pre-compiled representation of a DecisionTreeBooster."""

    __slots__ = ("root", "expected_value", "scale", "node_expected")

    def __init__(self, tree: Any) -> None:
        self.root = tree.root
        # Support both conventions: leaf values already scaled by learning_rate
        # (standard) or unscaled. Check whether tree exposes learning_rate_applied.
        self.scale = 1.0
        self.node_expected: dict[int, float] = {}
        self.expected_value = self._compute_expected(self.root)

    def _compute_expected(self, node: Any) -> float:
        if node.is_leaf:
            val = float(node.value) * self.scale
            self.node_expected[id(node)] = val
            return val
        left_c = float(node.left.cover) if node.left is not None else 0.0
        right_c = float(node.right.cover) if node.right is not None else 0.0
        total_c = left_c + right_c
        left_v = self._compute_expected(node.left) if node.left is not None else 0.0
        right_v = self._compute_expected(node.right) if node.right is not None else 0.0
        if total_c <= 0.0:
            val = float(node.value) * self.scale
        else:
            val = (left_c * left_v + right_c * right_v) / total_c
        self.node_expected[id(node)] = val
        return val


def _extend_path(
    m_d: list[int],
    m_z: list[float],
    m_o: list[float],
    m_w: list[float],
    pz: float,
    po: float,
    pi: int,
) -> tuple[list[int], list[float], list[float], list[float]]:
    """Extend a TreeSHAP path with one additional feature decision."""
    depth = len(m_d)
    new_d = m_d + [pi]
    new_z = m_z + [pz]
    new_o = m_o + [po]
    new_w = m_w + [1.0 if depth == 0 else 0.0]

    for i in range(depth - 1, -1, -1):
        new_w[i + 1] += po * new_w[i] * (i + 1) / (depth + 1)
        new_w[i] = pz * new_w[i] * (depth - i) / (depth + 1)

    return new_d, new_z, new_o, new_w


def _unwind_path(
    m_d: list[int],
    m_z: list[float],
    m_o: list[float],
    m_w: list[float],
    i: int,
) -> tuple[list[int], list[float], list[float], list[float]]:
    """Remove index i from a TreeSHAP path and restore exact weights."""
    depth = len(m_d) - 1
    n = m_w[depth]

    new_d = m_d[:i] + m_d[i + 1 :]
    new_z = m_z[:i] + m_z[i + 1 :]
    new_o = m_o[:i] + m_o[i + 1 :]
    new_w = list(m_w[:depth])

    one_i = m_o[i]
    zero_i = m_z[i]

    for j in range(depth - 1, -1, -1):
        if one_i != 0.0:
            t = new_w[j]
            new_w[j] = n * (depth + 1) / ((j + 1) * one_i)
            n = t - new_w[j] * zero_i * (depth - j) / (depth + 1)
        else:
            new_w[j] = (new_w[j] * (depth + 1)) / (zero_i * (depth - j))

    return new_d, new_z, new_o, new_w


def _unwound_path_sum(
    m_z: list[float],
    m_o: list[float],
    m_w: list[float],
    i: int,
) -> float:
    """Compute sum of weights after unwinding index i (without allocating lists)."""
    depth = len(m_w) - 1
    total = 0.0
    one_i = m_o[i]
    zero_i = m_z[i]

    if one_i != 0.0:
        n = m_w[depth]
        for j in range(depth - 1, -1, -1):
            w_j = n * (depth + 1) / ((j + 1) * one_i)
            total += w_j
            n = m_w[j] - w_j * zero_i * (depth - j) / (depth + 1)
    else:
        for j in range(depth - 1, -1, -1):
            total += (m_w[j] * (depth + 1)) / (zero_i * (depth - j))

    return total


def _treeshap_recurse(
    node: Any,
    x: np.ndarray,
    m_d: list[int],
    m_z: list[float],
    m_o: list[float],
    m_w: list[float],
    pz: float,
    po: float,
    pi: int,
    phi: np.ndarray,
    scale: float,
) -> None:
    """Recursive implementation of TreeSHAP Algorithm 1 (path_dependent)."""
    m_d, m_z, m_o, m_w = _extend_path(m_d, m_z, m_o, m_w, pz, po, pi)

    if node.is_leaf:
        leaf_val = float(node.value) * scale
        for i in range(1, len(m_d)):
            w = _unwound_path_sum(m_z, m_o, m_w, i)
            phi[m_d[i]] += w * (m_o[i] - m_z[i]) * leaf_val
        return

    feat = int(node.feature)
    val = x[feat]
    if np.isnan(val):
        go_left = bool(node.default_left)
    else:
        go_left = val <= node.threshold

    hot = node.left if go_left else node.right
    cold = node.right if go_left else node.left

    hot_cover = float(hot.cover) if hot is not None else 0.0
    cold_cover = float(cold.cover) if cold is not None else 0.0
    total_cover = hot_cover + cold_cover
    if total_cover <= 0.0:
        # Degenerate zero-cover split: follow the active branch directly.
        if hot is not None:
            _treeshap_recurse(
                hot, x, m_d, m_z, m_o, m_w, 1.0, 1.0, feat, phi, scale
            )
        return

    iz = 1.0
    io = 1.0
    for k in range(1, len(m_d)):
        if m_d[k] == feat:
            iz = m_z[k]
            io = m_o[k]
            m_d, m_z, m_o, m_w = _unwind_path(m_d, m_z, m_o, m_w, k)
            break

    hot_frac = hot_cover / total_cover
    cold_frac = cold_cover / total_cover

    if hot is not None:
        _treeshap_recurse(
            hot,
            x,
            m_d,
            m_z,
            m_o,
            m_w,
            iz * hot_frac,
            io,
            feat,
            phi,
            scale,
        )
    if cold is not None and cold_frac > 0.0:
        _treeshap_recurse(
            cold,
            x,
            m_d,
            m_z,
            m_o,
            m_w,
            iz * cold_frac,
            0.0,
            feat,
            phi,
            scale,
        )


def _saabas_sample(tree: _CompiledTree, x: np.ndarray, phi: np.ndarray) -> None:
    """Accumulate Saabas parent-to-child expected-value deltas for one sample."""
    node = tree.root
    node_expected = tree.node_expected
    while not node.is_leaf:
        feat = int(node.feature)
        val = x[feat]
        if np.isnan(val):
            go_left = bool(node.default_left)
        else:
            go_left = val <= node.threshold
        child = node.left if go_left else node.right
        if child is None:
            break
        phi[feat] += node_expected[id(child)] - node_expected[id(node)]
        node = child


class TreeExplainer:
    """Fast local feature attribution for fitted graft-gbdt models.

    Parameters
    ----------
    model : GraftRegressor or GraftClassifier
        A fitted graft-gbdt model exposing ``trees_``, ``base_score_``,
        ``n_features_in_``, and ``predict_raw(X)``.

    Attributes
    ----------
    expected_value : np.ndarray
        Baseline expected raw prediction with shape ``(n_outputs,)``,
        equal to ``base_score_`` plus the sum of cover-weighted root
        expected values across all boosting rounds.
    base_score_ : np.ndarray
        Original ``model.base_score_`` copied as a 1D float64 array.
    """

    def __init__(self, model: Any) -> None:
        if not hasattr(model, "trees_") or not hasattr(model, "base_score_"):
            raise ValueError(
                "model must be a fitted graft-gbdt estimator with 'trees_' and 'base_score_'."
            )
        self.model = model
        self.n_features_in_ = int(model.n_features_in_)
        self.base_score_ = np.asarray(model.base_score_, dtype=np.float64).copy().ravel()
        self.n_outputs_ = int(self.base_score_.shape[0])

        # Compile trees per output index for fast repeated attribution calls.
        self._compiled_trees: list[list[_CompiledTree]] = [
            [] for _ in range(self.n_outputs_)
        ]
        for round_trees in model.trees_:
            for k in range(self.n_outputs_):
                self._compiled_trees[k].append(_CompiledTree(round_trees[k]))

        tree_ev = np.array(
            [sum(ct.expected_value for ct in trees_k) for trees_k in self._compiled_trees],
            dtype=np.float64,
        )
        self.expected_value: np.ndarray = self.base_score_ + tree_ev

    def _validate_input(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array for X, got shape {arr.shape}.")
        if arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {arr.shape[1]}."
            )
        return arr

    def shap_values(
        self, X: np.ndarray, method: str = "path_dependent"
    ) -> np.ndarray:
        """Compute local feature attributions for samples in ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input samples to explain. Missing values (``np.nan``) are supported.
        method : {"path_dependent", "saabas"}, default="path_dependent"
            Attribution algorithm:
            - ``"path_dependent"``: exact TreeSHAP (Lundberg et al., Algorithm 1)
              weighted by ``node.cover``.
            - ``"saabas"``: exact path-dependent parent-to-child deltas.

        Returns
        -------
        np.ndarray
            Shape ``(n_samples, n_features)`` for regression / binary models,
            or ``(n_samples, n_classes, n_features)`` for multiclass models.
        """
        if method not in ("path_dependent", "saabas"):
            raise ValueError(
                f"Unknown method {method!r}. Expected 'path_dependent' or 'saabas'."
            )

        X_arr = self._validate_input(X)
        n_samples = X_arr.shape[0]
        n_features = self.n_features_in_

        contribs = np.zeros(
            (n_samples, self.n_outputs_, n_features), dtype=np.float64
        )

        if method == "path_dependent":
            for k in range(self.n_outputs_):
                trees_k = self._compiled_trees[k]
                for i in range(n_samples):
                    x_i = X_arr[i]
                    phi_ik = contribs[i, k]
                    for ct in trees_k:
                        _treeshap_recurse(
                            ct.root,
                            x_i,
                            [],
                            [],
                            [],
                            [],
                            1.0,
                            1.0,
                            -1,
                            phi_ik,
                            ct.scale,
                        )
        else:
            for k in range(self.n_outputs_):
                trees_k = self._compiled_trees[k]
                for i in range(n_samples):
                    x_i = X_arr[i]
                    phi_ik = contribs[i, k]
                    for ct in trees_k:
                        _saabas_sample(ct, x_i, phi_ik)

        if self.n_outputs_ == 1:
            return contribs[:, 0, :]
        return contribs

    def verify_additivity(
        self, X: np.ndarray, atol: float = 1e-5, method: str = "path_dependent"
    ) -> dict[str, Any]:
        """Verify local additivity: ``expected_value + sum(contrib) ≈ predict_raw(X)``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input samples to verify.
        atol : float, default=1e-5
            Maximum allowed absolute error.
        method : {"path_dependent", "saabas"}, default="path_dependent"
            Attribution method to verify.

        Returns
        -------
        dict
            Dictionary with keys ``passed``, ``max_abs_error``,
            ``mean_abs_error``, ``atol``, and ``method``.
        """
        X_arr = self._validate_input(X)
        contrib = self.shap_values(X_arr, method=method)
        raw_pred = np.asarray(self.model.predict_raw(X_arr), dtype=np.float64)

        if self.n_outputs_ == 1:
            reconstructed = float(self.expected_value[0]) + contrib.sum(axis=-1)
            raw_pred = raw_pred.reshape(-1)
        else:
            reconstructed = self.expected_value.reshape(1, -1) + contrib.sum(axis=-1)

        abs_err = np.abs(reconstructed - raw_pred)
        max_err = float(np.max(abs_err)) if abs_err.size else 0.0
        mean_err = float(np.mean(abs_err)) if abs_err.size else 0.0
        return {
            "passed": bool(max_err <= atol),
            "max_abs_error": max_err,
            "mean_abs_error": mean_err,
            "atol": float(atol),
            "method": method,
        }

    def top_features(
        self,
        X: np.ndarray,
        feature_names: Sequence[str] | None = None,
        top_k: int = 5,
        method: str = "path_dependent",
    ) -> list[list[tuple[str, float]]]:
        """Return the top-k contributing features per sample ordered by ``|value|``.

        For multiclass models, explanations correspond to each sample's
        highest-scoring predicted class.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input samples.
        feature_names : sequence of str or None, default=None
            Optional feature names of length ``n_features_in_``.
        top_k : int, default=5
            Number of top features to return per sample.
        method : {"path_dependent", "saabas"}, default="path_dependent"
            Attribution method to use.

        Returns
        -------
        list[list[tuple[str, float]]]
            Outer list has length ``n_samples``; each inner list contains
            ``(feature_name, contribution)`` tuples sorted by descending
            absolute contribution.
        """
        X_arr = self._validate_input(X)
        if feature_names is None:
            names = [f"feature_{i}" for i in range(self.n_features_in_)]
        else:
            names = list(feature_names)
            if len(names) != self.n_features_in_:
                raise ValueError(
                    f"Expected {self.n_features_in_} feature names, got {len(names)}."
                )

        contrib = self.shap_values(X_arr, method=method)
        k = max(0, min(int(top_k), self.n_features_in_))

        if self.n_outputs_ > 1:
            raw_pred = np.asarray(self.model.predict_raw(X_arr), dtype=np.float64)
            pred_cls = np.argmax(raw_pred, axis=1)
            sample_contribs = contrib[np.arange(X_arr.shape[0]), pred_cls, :]
        else:
            sample_contribs = contrib

        results: list[list[tuple[str, float]]] = []
        for i in range(X_arr.shape[0]):
            row = sample_contribs[i]
            order = np.argsort(-np.abs(row))[:k]
            results.append([(names[int(idx)], float(row[idx])) for idx in order])
        return results
