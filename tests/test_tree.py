"""Tests for graft_gbdt.tree (DecisionTreeBooster)."""

from __future__ import annotations

import numpy as np
import pytest

from graft_gbdt.tree import DecisionTreeBooster, TreeNode


def _make_regression_data(n: int = 200, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    y = 3.0 * X[:, 0] - 2.0 * (X[:, 1] > 0).astype(float) + 0.5 * X[:, 2] + rng.normal(scale=0.1, size=n)
    # MSE gradient = pred - y (with pred=0 -> -y), hess = 1
    grad = -y
    hess = np.ones(n, dtype=np.float64)
    return X, y, grad, hess


class TestDecisionTreeBooster:
    @pytest.mark.parametrize("split_method", ["hist", "exact"])
    @pytest.mark.parametrize("grow_policy", ["depthwise", "lossguide"])
    def test_fit_predict_reduces_error(self, split_method: str, grow_policy: str):
        X, y, grad, hess = _make_regression_data()
        tree = DecisionTreeBooster(
            max_depth=4,
            num_leaves=15,
            split_method=split_method,
            grow_policy=grow_policy,
            learning_rate=1.0,
            reg_lambda=1.0,
            min_samples_leaf=5,
            random_state=42,
        )
        tree.fit(X, grad, hess)
        pred = tree.predict(X)
        assert pred.shape == (X.shape[0],)
        assert isinstance(tree.root, TreeNode)
        # Single tree with lr=1 should substantially reduce MSE relative to zero prediction
        assert np.mean((y - pred) ** 2) < 0.35 * np.mean(y ** 2)

    def test_exact_vs_hist_close_predictions(self):
        X, y, grad, hess = _make_regression_data(n=300, seed=7)
        t_exact = DecisionTreeBooster(
            max_depth=4, split_method="exact", learning_rate=1.0, reg_lambda=1.0, random_state=0
        ).fit(X, grad, hess)
        t_hist = DecisionTreeBooster(
            max_depth=4, split_method="hist", max_bins=255, learning_rate=1.0, reg_lambda=1.0, random_state=0
        ).fit(X, grad, hess)

        p_exact = t_exact.predict(X)
        p_hist = t_hist.predict(X)
        corr = np.corrcoef(p_exact, p_hist)[0, 1]
        assert corr > 0.98

    def test_l2_regularization_shrinks_predictions(self):
        X, y, grad, hess = _make_regression_data(n=150, seed=3)
        t_low = DecisionTreeBooster(
            max_depth=3, reg_lambda=0.01, learning_rate=1.0, random_state=0
        ).fit(X, grad, hess)
        t_high = DecisionTreeBooster(
            max_depth=3, reg_lambda=50.0, learning_rate=1.0, random_state=0
        ).fit(X, grad, hess)

        assert np.linalg.norm(t_high.predict(X)) < np.linalg.norm(t_low.predict(X))

    def test_l1_regularization_shrinks_and_sparsifies(self):
        X, y, grad, hess = _make_regression_data(n=150, seed=5)
        t_none = DecisionTreeBooster(
            max_depth=3, reg_alpha=0.0, reg_lambda=1.0, learning_rate=1.0, random_state=0
        ).fit(X, grad, hess)
        t_alpha = DecisionTreeBooster(
            max_depth=3, reg_alpha=10.0, reg_lambda=1.0, learning_rate=1.0, random_state=0
        ).fit(X, grad, hess)

        assert np.linalg.norm(t_alpha.predict(X)) < np.linalg.norm(t_none.predict(X))

    @pytest.mark.parametrize("split_method", ["hist", "exact"])
    def test_missing_value_native_routing(self, split_method: str):
        rng = np.random.default_rng(11)
        n = 200
        x = rng.normal(size=(n, 2))
        y = np.where(x[:, 0] > 0, 5.0, -5.0)
        # Make missing values systematically belong to the positive class (right child)
        nan_mask = rng.random(n) < 0.2
        x_nan = x.copy()
        x_nan[nan_mask, 0] = np.nan
        y[nan_mask] = 5.0

        tree = DecisionTreeBooster(
            max_depth=2,
            split_method=split_method,
            learning_rate=1.0,
            reg_lambda=0.1,
            min_samples_leaf=5,
            random_state=0,
        ).fit(x_nan, -y, np.ones(n))

        pred = tree.predict(x_nan)
        assert np.isfinite(pred).all()
        # Missing values should be routed toward the +5.0 side
        assert np.mean(pred[nan_mask]) > 2.0
        # Test prediction on an all-NaN row also works cleanly
        pred_all_nan = tree.predict(np.array([[np.nan, np.nan]]))
        assert pred_all_nan.shape == (1,)
        assert np.isfinite(pred_all_nan).all()

    def test_colsample_bytree_reproducibility(self):
        X, y, grad, hess = _make_regression_data(n=200, seed=19)
        t1 = DecisionTreeBooster(
            max_depth=4, colsample_bytree=0.4, learning_rate=0.5, random_state=123
        ).fit(X, grad, hess)
        t2 = DecisionTreeBooster(
            max_depth=4, colsample_bytree=0.4, learning_rate=0.5, random_state=123
        ).fit(X, grad, hess)
        assert np.array_equal(t1.predict(X), t2.predict(X))

    def test_constant_and_edge_case_arrays(self):
        # Constant feature values
        X_const = np.ones((20, 3))
        grad = np.zeros(20)
        hess = np.ones(20)
        tree = DecisionTreeBooster(max_depth=4, min_samples_leaf=2).fit(X_const, grad, hess)
        assert tree.root.is_leaf
        assert np.allclose(tree.predict(X_const), 0.0)

        # Single sample
        X_one = np.array([[1.0, 2.0]])
        tree_one = DecisionTreeBooster(max_depth=3, min_samples_leaf=1, min_child_weight=0.1).fit(
            X_one, np.array([-2.0]), np.array([1.0])
        )
        assert tree_one.root.is_leaf
        pred_one = tree_one.predict(X_one)
        assert pred_one.shape == (1,)
        assert np.isfinite(pred_one).all()

        # All NaN features
        X_nan = np.full((15, 2), np.nan)
        tree_nan = DecisionTreeBooster(max_depth=3, min_samples_leaf=2).fit(
            X_nan, np.linspace(-1, 1, 15), np.ones(15)
        )
        assert tree_nan.root.is_leaf
        assert np.isfinite(tree_nan.predict(X_nan)).all()

    def test_feature_gains_and_splits_exposed(self):
        X, y, grad, hess = _make_regression_data(n=200, seed=42)
        tree = DecisionTreeBooster(max_depth=3, learning_rate=0.5).fit(X, grad, hess)
        assert hasattr(tree, "feature_gains_")
        assert hasattr(tree, "feature_splits_")
        assert tree.feature_gains_.shape == (X.shape[1],)
        assert tree.feature_splits_.shape == (X.shape[1],)
        assert np.all(tree.feature_gains_ >= 0.0)
        assert np.all(tree.feature_splits_ >= 0)
        assert np.sum(tree.feature_splits_) > 0
