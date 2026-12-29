"""High-level Gradient Boosted Decision Tree estimators (regressor & classifier)."""

from __future__ import annotations

from pathlib import Path
import pickle
from typing import Optional

import numpy as np

from .losses import Loss, get_loss
from .tree import DecisionTreeBooster, bin_features, compute_bin_edges


class _BaseGraft:
    """Base class for GraftRegressor and GraftClassifier."""

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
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
        subsample: float = 1.0,
        colsample_bytree: float = 1.0,
        loss: Optional[str] = None,
        early_stopping_rounds: Optional[int] = None,
        random_state: Optional[int] = 42,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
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
        self.subsample = float(subsample)
        self.colsample_bytree = float(colsample_bytree)
        self.loss = loss
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state

        # Fitted attributes
        self.trees_: list[list[DecisionTreeBooster]] = []
        self.base_score_: Optional[np.ndarray] = None
        self.n_features_in_: int = 0
        self.loss_: Optional[Loss] = None
        self.bin_edges_: Optional[list[np.ndarray]] = None
        self.evals_result_: dict[str, list[float]] = {}
        self.best_iteration_: int = 0
        self.feature_importances_: Optional[np.ndarray] = None
        self.feature_importances_split_: Optional[np.ndarray] = None

    def _unpack_eval_set(
        self, eval_set: Optional[tuple[np.ndarray, np.ndarray] | list[tuple[np.ndarray, np.ndarray]]]
    ) -> Optional[tuple[np.ndarray, np.ndarray]]:
        if eval_set is None:
            return None
        if isinstance(eval_set, list):
            if len(eval_set) == 0:
                return None
            return eval_set[0]
        return eval_set

    def _compute_importances(self) -> None:
        gains = np.zeros(self.n_features_in_, dtype=np.float64)
        splits = np.zeros(self.n_features_in_, dtype=np.float64)
        for round_trees in self.trees_:
            for tree in round_trees:
                if tree.feature_gains_ is not None:
                    gains += tree.feature_gains_
                if tree.feature_splits_ is not None:
                    splits += tree.feature_splits_
        gain_total = gains.sum()
        split_total = splits.sum()
        self.feature_importances_ = gains / gain_total if gain_total > 0 else gains
        self.feature_importances_split_ = splits / split_total if split_total > 0 else splits

    def _fit_boosting(
        self,
        X: np.ndarray,
        y_enc: np.ndarray,
        loss_obj: Loss,
        eval_set_enc: Optional[tuple[np.ndarray, np.ndarray]] = None,
    ) -> None:
        n_samples, n_features = X.shape
        n_outputs = loss_obj.n_outputs

        self.loss_ = loss_obj
        self.n_features_in_ = n_features
        self.base_score_ = loss_obj.init_score(y_enc)
        self.trees_ = []
        self.evals_result_ = {"train": []}

        rng = np.random.default_rng(self.random_state)

        # Precompute histogram bins once for the entire boosting run
        if self.split_method == "hist":
            self.bin_edges_ = compute_bin_edges(X, max_bins=self.max_bins)
            X_binned, n_bins_per_feature = bin_features(X, self.bin_edges_)
        else:
            self.bin_edges_ = None
            X_binned = None
            n_bins_per_feature = None

        if n_outputs == 1:
            raw_pred = np.full(n_samples, self.base_score_[0], dtype=np.float64)
        else:
            raw_pred = np.tile(self.base_score_, (n_samples, 1)).astype(np.float64)

        has_val = eval_set_enc is not None
        if has_val:
            X_val, y_val = eval_set_enc
            X_val = np.asarray(X_val, dtype=np.float64)
            self.evals_result_["val"] = []
            if n_outputs == 1:
                val_raw_pred = np.full(X_val.shape[0], self.base_score_[0], dtype=np.float64)
            else:
                val_raw_pred = np.tile(self.base_score_, (X_val.shape[0], 1)).astype(np.float64)
        else:
            X_val = None
            y_val = None
            val_raw_pred = None

        best_val_loss = float("inf")
        best_iter = 0
        rounds_without_improve = 0

        for m in range(self.n_estimators):
            grad, hess = loss_obj.grad_hess(y_enc, raw_pred)

            if 0.0 < self.subsample < 1.0:
                sub_size = max(1, int(round(self.subsample * n_samples)))
                sample_idx = rng.choice(n_samples, size=sub_size, replace=False)
            else:
                sample_idx = None

            round_trees: list[DecisionTreeBooster] = []
            for k in range(n_outputs):
                tree_seed = int(rng.integers(0, 2**31 - 1))
                tree = DecisionTreeBooster(
                    max_depth=self.max_depth,
                    num_leaves=self.num_leaves,
                    grow_policy=self.grow_policy,
                    split_method=self.split_method,
                    max_bins=self.max_bins,
                    min_child_weight=self.min_child_weight,
                    min_samples_leaf=self.min_samples_leaf,
                    reg_lambda=self.reg_lambda,
                    reg_alpha=self.reg_alpha,
                    min_gain_to_split=self.min_gain_to_split,
                    colsample_bytree=self.colsample_bytree,
                    learning_rate=self.learning_rate,
                    random_state=tree_seed,
                )
                g_k = grad if n_outputs == 1 else grad[:, k]
                h_k = hess if n_outputs == 1 else hess[:, k]
                tree.fit(
                    X,
                    g_k,
                    h_k,
                    bin_edges=self.bin_edges_,
                    X_binned=X_binned,
                    n_bins_per_feature=n_bins_per_feature,
                    sample_indices=sample_idx,
                )
                update = tree.predict(X)
                if n_outputs == 1:
                    raw_pred += update
                else:
                    raw_pred[:, k] += update

                if has_val and X_val is not None and val_raw_pred is not None:
                    val_update = tree.predict(X_val)
                    if n_outputs == 1:
                        val_raw_pred += val_update
                    else:
                        val_raw_pred[:, k] += val_update

                round_trees.append(tree)

            self.trees_.append(round_trees)
            train_loss = loss_obj.loss_value(y_enc, raw_pred)
            self.evals_result_["train"].append(train_loss)

            if has_val and y_val is not None and val_raw_pred is not None:
                val_loss = loss_obj.loss_value(y_val, val_raw_pred)
                self.evals_result_["val"].append(val_loss)
                if val_loss < best_val_loss - 1e-12:
                    best_val_loss = val_loss
                    best_iter = m
                    rounds_without_improve = 0
                else:
                    rounds_without_improve += 1
                    if (
                        self.early_stopping_rounds is not None
                        and rounds_without_improve >= self.early_stopping_rounds
                    ):
                        break
            else:
                best_iter = m

        self.best_iteration_ = best_iter
        if has_val and self.early_stopping_rounds is not None:
            self.trees_ = self.trees_[: best_iter + 1]

        self._compute_importances()

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        """Return raw margin predictions before applying inverse link function.

        Shape is ``(n_samples,)`` for regression/binary classification and
        ``(n_samples, n_classes)`` for multiclass classification.
        """
        if self.base_score_ is None or self.loss_ is None:
            raise RuntimeError("Model must be fitted before calling predict_raw().")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        n_samples = X.shape[0]
        n_outputs = self.base_score_.shape[0]

        if n_outputs == 1:
            raw = np.full(n_samples, self.base_score_[0], dtype=np.float64)
            for round_trees in self.trees_:
                raw += round_trees[0].predict(X)
            return raw

        raw = np.tile(self.base_score_, (n_samples, 1)).astype(np.float64)
        for round_trees in self.trees_:
            for k in range(n_outputs):
                raw[:, k] += round_trees[k].predict(X)
        return raw

    def save(self, path: str | Path) -> None:
        """Serialize fitted estimator to disk using pickle."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as fh:
            pickle.dump(self, fh)

    @classmethod
    def load(cls, path: str | Path) -> "_BaseGraft":
        """Load a serialized estimator from disk."""
        with Path(path).open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected instance of {cls.__name__}, got {type(obj).__name__}")
        return obj


class GraftRegressor(_BaseGraft):
    """Gradient Boosted Decision Tree regressor."""

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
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
        subsample: float = 1.0,
        colsample_bytree: float = 1.0,
        loss: str = "mse",
        early_stopping_rounds: Optional[int] = None,
        random_state: Optional[int] = 42,
    ) -> None:
        super().__init__(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            num_leaves=num_leaves,
            grow_policy=grow_policy,
            split_method=split_method,
            max_bins=max_bins,
            min_child_weight=min_child_weight,
            min_samples_leaf=min_samples_leaf,
            reg_lambda=reg_lambda,
            reg_alpha=reg_alpha,
            min_gain_to_split=min_gain_to_split,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            loss=loss,
            early_stopping_rounds=early_stopping_rounds,
            random_state=random_state,
        )

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        eval_set: Optional[tuple[np.ndarray, np.ndarray] | list[tuple[np.ndarray, np.ndarray]]] = None,
    ) -> "GraftRegressor":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        loss_name = self.loss or "mse"
        loss_obj = get_loss(loss_name)

        unpacked = self._unpack_eval_set(eval_set)
        eval_enc = None
        if unpacked is not None:
            X_val, y_val = unpacked
            eval_enc = (np.asarray(X_val, dtype=np.float64), np.asarray(y_val, dtype=np.float64))

        self._fit_boosting(X, y, loss_obj, eval_set_enc=eval_enc)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict continuous target values."""
        return self.predict_raw(X)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return the coefficient of determination R^2 of the prediction."""
        y = np.asarray(y, dtype=np.float64)
        y_pred = self.predict(X)
        ss_res = float(np.sum((y - y_pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        if ss_tot == 0.0:
            return 1.0 if ss_res == 0.0 else 0.0
        return 1.0 - ss_res / ss_tot


class GraftClassifier(_BaseGraft):
    """Gradient Boosted Decision Tree classifier (binary & multiclass)."""

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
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
        subsample: float = 1.0,
        colsample_bytree: float = 1.0,
        loss: Optional[str] = None,
        early_stopping_rounds: Optional[int] = None,
        random_state: Optional[int] = 42,
    ) -> None:
        super().__init__(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            num_leaves=num_leaves,
            grow_policy=grow_policy,
            split_method=split_method,
            max_bins=max_bins,
            min_child_weight=min_child_weight,
            min_samples_leaf=min_samples_leaf,
            reg_lambda=reg_lambda,
            reg_alpha=reg_alpha,
            min_gain_to_split=min_gain_to_split,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            loss=loss,
            early_stopping_rounds=early_stopping_rounds,
            random_state=random_state,
        )
        self.classes_: Optional[np.ndarray] = None
        self.n_classes_: int = 0

    def _encode_labels(self, y: np.ndarray) -> np.ndarray:
        assert self.classes_ is not None
        return np.searchsorted(self.classes_, y)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        eval_set: Optional[tuple[np.ndarray, np.ndarray] | list[tuple[np.ndarray, np.ndarray]]] = None,
    ) -> "GraftClassifier":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.n_classes_ = int(self.classes_.shape[0])
        if self.n_classes_ < 2:
            raise ValueError(f"GraftClassifier requires at least 2 classes, got {self.n_classes_}")

        if self.n_classes_ == 2:
            loss_name = self.loss or "logloss"
            loss_obj = get_loss(loss_name)
            y_enc = self._encode_labels(y).astype(np.float64)
        else:
            loss_name = self.loss or "multiclass"
            loss_obj = get_loss(loss_name, n_classes=self.n_classes_)
            y_enc = self._encode_labels(y).astype(np.int64)

        unpacked = self._unpack_eval_set(eval_set)
        eval_enc = None
        if unpacked is not None:
            X_val, y_val = unpacked
            y_val_arr = self._encode_labels(np.asarray(y_val))
            if self.n_classes_ == 2:
                y_val_arr = y_val_arr.astype(np.float64)
            else:
                y_val_arr = y_val_arr.astype(np.int64)
            eval_enc = (np.asarray(X_val, dtype=np.float64), y_val_arr)

        self._fit_boosting(X, y_enc, loss_obj, eval_set_enc=eval_enc)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities of shape (n_samples, n_classes)."""
        if self.loss_ is None:
            raise RuntimeError("GraftClassifier must be fitted before calling predict_proba().")
        raw = self.predict_raw(X)
        if self.n_classes_ == 2:
            p1 = self.loss_.predict(raw)
            return np.column_stack([1.0 - p1, p1])
        return self.loss_.predict(raw)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        if self.classes_ is None:
            raise RuntimeError("GraftClassifier must be fitted before calling predict().")
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return classification accuracy on the given test data and labels."""
        y = np.asarray(y)
        return float(np.mean(self.predict(X) == y))
