"""Loss functions for graft-gbdt with analytical gradients and Hessians."""

from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    out = np.empty_like(x, dtype=np.float64)
    pos = x >= 0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-np.clip(x[pos], -500.0, 500.0)))
    exp_x = np.exp(np.clip(x[neg], -500.0, 500.0))
    out[neg] = exp_x / (1.0 + exp_x)
    return out


def _softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    shifted = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(np.clip(shifted, -500.0, 500.0))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


class Loss(ABC):
    """Abstract base class for twice-differentiable boosting losses."""

    n_outputs: int = 1

    @abstractmethod
    def init_score(self, y: np.ndarray) -> np.ndarray:
        """Return initial raw prediction offset of shape (n_outputs,)."""

    @abstractmethod
    def grad_hess(self, y: np.ndarray, raw_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return first and second derivatives w.r.t. raw_pred."""

    @abstractmethod
    def predict(self, raw_pred: np.ndarray) -> np.ndarray:
        """Transform raw margin predictions to target/probability space."""

    @abstractmethod
    def loss_value(self, y: np.ndarray, raw_pred: np.ndarray) -> float:
        """Compute scalar mean loss over samples."""


class MSELoss(Loss):
    """Half Mean Squared Error loss: L(y, f) = 0.5 * (f - y)^2."""

    n_outputs: int = 1

    def init_score(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64)
        return np.array([float(np.mean(y))], dtype=np.float64)

    def grad_hess(self, y: np.ndarray, raw_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y = np.asarray(y, dtype=np.float64)
        raw_pred = np.asarray(raw_pred, dtype=np.float64)
        grad = raw_pred - y
        hess = np.ones_like(grad, dtype=np.float64)
        return grad, hess

    def predict(self, raw_pred: np.ndarray) -> np.ndarray:
        return np.asarray(raw_pred, dtype=np.float64)

    def loss_value(self, y: np.ndarray, raw_pred: np.ndarray) -> float:
        y = np.asarray(y, dtype=np.float64)
        raw_pred = np.asarray(raw_pred, dtype=np.float64)
        diff = raw_pred - y
        return float(0.5 * np.mean(diff * diff))


class HuberLoss(Loss):
    """Smooth Pseudo-Huber loss: L(r) = delta^2 * (sqrt(1 + (r/delta)^2) - 1).

    Twice-differentiable everywhere with strictly positive Hessian, behaving
    like MSE for small residuals and like MAE for large outliers.
    """

    n_outputs: int = 1

    def __init__(self, delta: float = 1.0) -> None:
        if delta <= 0:
            raise ValueError(f"delta must be positive, got {delta}")
        self.delta = float(delta)

    def init_score(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64)
        return np.array([float(np.median(y))], dtype=np.float64)

    def grad_hess(self, y: np.ndarray, raw_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y = np.asarray(y, dtype=np.float64)
        raw_pred = np.asarray(raw_pred, dtype=np.float64)
        r = raw_pred - y
        t = r / self.delta
        denom = np.sqrt(1.0 + t * t)
        grad = r / denom
        hess = 1.0 / (denom * denom * denom)
        return grad, hess

    def predict(self, raw_pred: np.ndarray) -> np.ndarray:
        return np.asarray(raw_pred, dtype=np.float64)

    def loss_value(self, y: np.ndarray, raw_pred: np.ndarray) -> float:
        y = np.asarray(y, dtype=np.float64)
        raw_pred = np.asarray(raw_pred, dtype=np.float64)
        r = raw_pred - y
        d2 = self.delta * self.delta
        return float(np.mean(d2 * (np.sqrt(1.0 + (r / self.delta) ** 2) - 1.0)))


class BinaryLogLoss(Loss):
    """Binary cross-entropy (logistic) loss on log-odds margins."""

    n_outputs: int = 1

    def init_score(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64)
        p = float(np.clip(np.mean(y), 1e-6, 1.0 - 1e-6))
        return np.array([np.log(p / (1.0 - p))], dtype=np.float64)

    def grad_hess(self, y: np.ndarray, raw_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y = np.asarray(y, dtype=np.float64)
        raw_pred = np.asarray(raw_pred, dtype=np.float64)
        p = _sigmoid(raw_pred)
        grad = p - y
        hess = np.maximum(p * (1.0 - p), 1e-12)
        return grad, hess

    def predict(self, raw_pred: np.ndarray) -> np.ndarray:
        return _sigmoid(np.asarray(raw_pred, dtype=np.float64))

    def loss_value(self, y: np.ndarray, raw_pred: np.ndarray) -> float:
        y = np.asarray(y, dtype=np.float64)
        raw_pred = np.asarray(raw_pred, dtype=np.float64)
        return float(np.mean(np.logaddexp(0.0, raw_pred) - y * raw_pred))


class MulticlassLogLoss(Loss):
    """Multiclass softmax cross-entropy loss.

    Expects integer class labels in [0, n_classes - 1] and raw_pred of shape
    (n_samples, n_classes). Returns exact diagonal Hessians p_k * (1 - p_k).
    """

    def __init__(self, n_classes: int) -> None:
        if n_classes < 2:
            raise ValueError(f"n_classes must be >= 2, got {n_classes}")
        self.n_classes = int(n_classes)
        self.n_outputs = int(n_classes)

    def init_score(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=np.int64)
        counts = np.bincount(y, minlength=self.n_classes).astype(np.float64)
        probs = np.clip(counts / max(counts.sum(), 1.0), 1e-6, 1.0)
        log_probs = np.log(probs)
        log_probs -= np.mean(log_probs)
        return log_probs

    def grad_hess(self, y: np.ndarray, raw_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y = np.asarray(y, dtype=np.int64)
        raw_pred = np.asarray(raw_pred, dtype=np.float64)
        p = _softmax(raw_pred)
        grad = p.copy()
        grad[np.arange(y.shape[0]), y] -= 1.0
        hess = np.maximum(p * (1.0 - p), 1e-12)
        return grad, hess

    def predict(self, raw_pred: np.ndarray) -> np.ndarray:
        return _softmax(np.asarray(raw_pred, dtype=np.float64))

    def loss_value(self, y: np.ndarray, raw_pred: np.ndarray) -> float:
        y = np.asarray(y, dtype=np.int64)
        raw_pred = np.asarray(raw_pred, dtype=np.float64)
        shifted = raw_pred - np.max(raw_pred, axis=1, keepdims=True)
        log_sum_exp = np.log(np.sum(np.exp(np.clip(shifted, -500.0, 500.0)), axis=1))
        nll = log_sum_exp - shifted[np.arange(y.shape[0]), y]
        return float(np.mean(nll))


_LOSS_REGISTRY: dict[str, type[Loss]] = {
    "mse": MSELoss,
    "huber": HuberLoss,
    "logloss": BinaryLogLoss,
    "multiclass": MulticlassLogLoss,
}


def get_loss(name: str, **kwargs) -> Loss:
    """Instantiate a loss function by name.

    Supported names: ``"mse"``, ``"huber"``, ``"logloss"``, ``"multiclass"``.
    """
    key = name.lower().strip()
    if key not in _LOSS_REGISTRY:
        supported = ", ".join(sorted(_LOSS_REGISTRY))
        raise ValueError(f"Unknown loss {name!r}. Supported losses: {supported}")
    return _LOSS_REGISTRY[key](**kwargs)
