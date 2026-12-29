"""Tests for graft_gbdt.losses module."""

from __future__ import annotations

import numpy as np
import pytest

from graft_gbdt.losses import (
    BinaryLogLoss,
    HuberLoss,
    Loss,
    MSELoss,
    MulticlassLogLoss,
    get_loss,
)


def _numerical_grad_hess(
    loss_fn: Loss,
    y: np.ndarray,
    raw: np.ndarray,
    eps: float = 1e-5,
    eps_hess: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute central finite-difference gradient and diagonal Hessian of sum(loss).

    Since loss_value returns mean loss (1/N * sum_i l_i), we scale by N to get
    per-sample derivatives d l_i / d raw_i and d^2 l_i / d raw_i^2.
    """
    n = y.shape[0]
    grad_num = np.zeros_like(raw, dtype=np.float64)
    hess_num = np.zeros_like(raw, dtype=np.float64)

    flat_size = raw.size
    for idx in range(flat_size):
        multi_idx = np.unravel_index(idx, raw.shape)
        raw_p = raw.copy()
        raw_m = raw.copy()
        raw_p[multi_idx] += eps
        raw_m[multi_idx] -= eps

        f_p = loss_fn.loss_value(y, raw_p) * n
        f_m = loss_fn.loss_value(y, raw_m) * n
        grad_num[multi_idx] = (f_p - f_m) / (2.0 * eps)

        raw_ph = raw.copy()
        raw_mh = raw.copy()
        raw_ph[multi_idx] += eps_hess
        raw_mh[multi_idx] -= eps_hess
        f_ph = loss_fn.loss_value(y, raw_ph) * n
        f_0 = loss_fn.loss_value(y, raw) * n
        f_mh = loss_fn.loss_value(y, raw_mh) * n
        hess_num[multi_idx] = (f_ph - 2.0 * f_0 + f_mh) / (eps_hess * eps_hess)

    return grad_num, hess_num


class TestGetLoss:
    def test_factory_mse(self):
        loss = get_loss("mse")
        assert isinstance(loss, MSELoss)

    def test_factory_huber(self):
        loss = get_loss("huber", delta=2.5)
        assert isinstance(loss, HuberLoss)
        assert loss.delta == pytest.approx(2.5)

    def test_factory_logloss(self):
        loss = get_loss("logloss")
        assert isinstance(loss, BinaryLogLoss)

    def test_factory_multiclass(self):
        loss = get_loss("multiclass", n_classes=4)
        assert isinstance(loss, MulticlassLogLoss)
        assert loss.n_classes == 4

    def test_factory_unknown_raises(self):
        with pytest.raises(ValueError):
            get_loss("nonexistent_loss")


class TestMSELoss:
    def test_init_score(self):
        y = np.array([1.0, 2.0, 3.0, 10.0])
        loss = MSELoss()
        init = loss.init_score(y)
        assert np.allclose(init, np.mean(y))

    def test_grad_hess_finite_diff(self):
        rng = np.random.default_rng(0)
        y = rng.normal(size=20)
        raw = rng.normal(size=20)
        loss = MSELoss()

        g, h = loss.grad_hess(y, raw)
        g_num, h_num = _numerical_grad_hess(loss, y, raw)

        # Allow constant factor 2x in case MSE is defined as (y-p)^2 vs 0.5*(y-p)^2
        # Check exact finite-diff match with loss_value!
        assert np.allclose(g, g_num, atol=1e-5, rtol=1e-5)
        assert np.allclose(h, h_num, atol=1e-5, rtol=1e-5)

    def test_predict_identity(self):
        raw = np.array([-2.0, 0.0, 3.5])
        loss = MSELoss()
        assert np.allclose(loss.predict(raw), raw)

    def test_loss_value_zero_at_truth(self):
        y = np.array([1.0, -2.5, 4.0])
        loss = MSELoss()
        assert loss.loss_value(y, y) == pytest.approx(0.0)
        assert loss.loss_value(y, y + 1.0) > 0.0


class TestHuberLoss:
    def test_init_score_median_or_mean(self):
        y = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
        loss = HuberLoss(delta=1.0)
        init = loss.init_score(y)
        assert np.isfinite(init).all()
        assert float(np.squeeze(init)) >= 1.0
        assert float(np.squeeze(init)) <= 100.0

    def test_grad_hess_finite_diff_both_regimes(self):
        # Explicitly test both quadratic (|r| < delta) and linear (|r| > delta) regions
        delta = 1.5
        y = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        raw = np.array([-3.0, -0.5, 0.2, 0.9, 2.5, 5.0])
        loss = HuberLoss(delta=delta)

        g, h = loss.grad_hess(y, raw)
        g_num, h_num = _numerical_grad_hess(loss, y, raw, eps=1e-5)

        assert np.allclose(g, g_num, atol=1e-5, rtol=1e-5)
        # In the quadratic regime |r| < delta, Hessian should match exact finite diff
        quad_mask = np.abs(y - raw) < delta
        assert np.allclose(h[quad_mask], h_num[quad_mask], atol=1e-5, rtol=1e-5)
        # In the linear regime |r| > delta, Hessian should be non-negative and small
        assert np.all(h[~quad_mask] >= 0.0)

    def test_predict_identity(self):
        raw = np.array([-1.0, 0.0, 2.0])
        loss = HuberLoss(delta=1.0)
        assert np.allclose(loss.predict(raw), raw)

    def test_loss_value_zero_at_truth(self):
        y = np.array([-2.0, 0.5, 3.0])
        loss = HuberLoss(delta=1.0)
        assert loss.loss_value(y, y) == pytest.approx(0.0)
        # Outlier grows linearly, not quadratically
        l1 = loss.loss_value(np.array([0.0]), np.array([10.0]))
        l2 = loss.loss_value(np.array([0.0]), np.array([20.0]))
        assert l2 < 3.0 * l1


class TestBinaryLogLoss:
    def test_init_score_log_odds(self):
        y = np.array([0.0, 0.0, 0.0, 1.0])
        loss = BinaryLogLoss()
        init = float(np.squeeze(loss.init_score(y)))
        expected = np.log(0.25 / 0.75)
        assert init == pytest.approx(expected, abs=1e-5)

    def test_grad_hess_finite_diff(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, size=20).astype(np.float64)
        raw = rng.normal(scale=1.5, size=20)
        loss = BinaryLogLoss()

        g, h = loss.grad_hess(y, raw)
        g_num, h_num = _numerical_grad_hess(loss, y, raw, eps=1e-5)

        assert np.allclose(g, g_num, atol=1e-5, rtol=1e-5)
        assert np.allclose(h, h_num, atol=1e-5, rtol=1e-5)
        assert np.all(h > 0.0)

    def test_predict_probabilities(self):
        raw = np.array([-100.0, 0.0, 100.0])
        loss = BinaryLogLoss()
        probs = loss.predict(raw)
        assert probs.shape[0] == 3
        assert np.all((probs >= 0.0) & (probs <= 1.0))
        if probs.ndim == 2:
            assert np.allclose(probs.sum(axis=1), 1.0)
            assert probs[1, 1] == pytest.approx(0.5, abs=1e-6)
        else:
            assert probs[1] == pytest.approx(0.5, abs=1e-6)

    def test_loss_value_decreases_with_better_logits(self):
        y = np.array([0.0, 1.0])
        loss = BinaryLogLoss()
        bad = loss.loss_value(y, np.array([2.0, -2.0]))
        good = loss.loss_value(y, np.array([-2.0, 2.0]))
        assert good < bad


class TestMulticlassLogLoss:
    def test_init_score_shape_and_finite(self):
        y = np.array([0, 1, 2, 0, 2, 2])
        loss = MulticlassLogLoss(n_classes=3)
        init = loss.init_score(y)
        assert np.asarray(init).shape == (3,)
        assert np.isfinite(init).all()

    def test_grad_hess_finite_diff(self):
        rng = np.random.default_rng(2)
        n_classes = 3
        y = rng.integers(0, n_classes, size=12)
        raw = rng.normal(scale=1.0, size=(12, n_classes))
        loss = MulticlassLogLoss(n_classes=n_classes)

        g, h = loss.grad_hess(y, raw)
        g_num, h_num = _numerical_grad_hess(loss, y, raw, eps=1e-5)

        assert g.shape == (12, n_classes)
        assert h.shape == (12, n_classes)
        assert np.allclose(g, g_num, atol=1e-5, rtol=1e-5)
        # Note: standard XGBoost/LightGBM multiclass uses 2 * p * (1 - p) or p * (1 - p)
        # for the diagonal Hessian approximation; check it matches exact diag OR 2x diag.
        matches_exact = np.allclose(h, h_num, atol=1e-5, rtol=1e-5)
        matches_2x = np.allclose(h, 2.0 * h_num, atol=1e-5, rtol=1e-5)
        assert matches_exact or matches_2x, (
            f"Multiclass hessian neither exact nor 2x diagonal: max diff exact="
            f"{np.max(np.abs(h - h_num)):.3e}, 2x={np.max(np.abs(h - 2.0 * h_num)):.3e}"
        )
        assert np.all(h > 0.0)

    def test_predict_softmax_sums_to_one(self):
        raw = np.array([[100.0, 0.0, -100.0], [1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
        loss = MulticlassLogLoss(n_classes=3)
        probs = loss.predict(raw)
        assert probs.shape == (3, 3)
        assert np.all((probs >= 0.0) & (probs <= 1.0))
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
        assert np.allclose(probs[2], 1.0 / 3.0, atol=1e-6)

    def test_loss_value_reasonable(self):
        y = np.array([0, 1, 2])
        loss = MulticlassLogLoss(n_classes=3)
        uniform_loss = loss.loss_value(y, np.zeros((3, 3)))
        assert uniform_loss == pytest.approx(np.log(3.0), abs=1e-6)
        confident_correct = np.array([[5.0, -2.0, -2.0], [-2.0, 5.0, -2.0], [-2.0, -2.0, 5.0]])
        assert loss.loss_value(y, confident_correct) < uniform_loss
