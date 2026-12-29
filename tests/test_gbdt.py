"""Tests for graft_gbdt.gbdt (GraftRegressor and GraftClassifier)."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine
from sklearn.model_selection import train_test_split

from graft_gbdt.gbdt import GraftClassifier, GraftRegressor


class TestGraftRegressor:
    def test_mse_diabetes_r2(self):
        data = load_diabetes()
        X_tr, X_te, y_tr, y_te = train_test_split(
            data.data, data.target, test_size=0.2, random_state=42
        )
        model = GraftRegressor(
            n_estimators=80,
            learning_rate=0.05,
            max_depth=4,
            loss="mse",
            random_state=42,
        )
        model.fit(X_tr, y_tr)
        preds = model.predict(X_te)
        assert preds.shape == y_te.shape
        r2 = model.score(X_te, y_te)
        assert r2 > 0.35

        # Feature importances sum to 1
        assert model.feature_importances_.shape == (X_tr.shape[1],)
        assert np.isclose(model.feature_importances_.sum(), 1.0, atol=1e-6)
        assert np.all(model.feature_importances_ >= 0.0)

        # predict_raw shape
        assert model.predict_raw(X_te).shape == (X_te.shape[0],)

    def test_huber_regression(self):
        data = load_diabetes()
        X_tr, X_te, y_tr, y_te = train_test_split(
            data.data, data.target, test_size=0.2, random_state=42
        )
        model = GraftRegressor(
            n_estimators=80,
            learning_rate=0.1,
            max_depth=4,
            loss="huber",
            random_state=42,
        )
        model.fit(X_tr, y_tr)
        r2 = model.score(X_te, y_te)
        assert r2 > 0.25

    def test_early_stopping_with_eval_set(self):
        data = load_diabetes()
        X_tr, X_te, y_tr, y_te = train_test_split(
            data.data, data.target, test_size=0.25, random_state=42
        )
        model = GraftRegressor(
            n_estimators=200,
            learning_rate=0.15,
            max_depth=5,
            early_stopping_rounds=10,
            random_state=42,
        )
        model.fit(X_tr, y_tr, eval_set=(X_te, y_te))
        assert "train" in model.evals_result_
        assert "val" in model.evals_result_
        assert model.best_iteration_ is not None
        assert 1 <= len(model.trees_) <= 200
        assert len(model.evals_result_["val"]) >= len(model.trees_)

    def test_save_load_roundtrip_bit_exact(self, tmp_path):
        data = load_diabetes()
        X_tr, X_te, y_tr, _ = train_test_split(
            data.data, data.target, test_size=0.2, random_state=42
        )
        model = GraftRegressor(n_estimators=25, max_depth=3, random_state=42).fit(X_tr, y_tr)
        path = tmp_path / "reg_model.pkl"
        model.save(path)
        loaded = GraftRegressor.load(path)

        assert np.array_equal(model.predict(X_te), loaded.predict(X_te))
        assert np.array_equal(model.predict_raw(X_te), loaded.predict_raw(X_te))

    def test_missing_values_train_and_test(self):
        rng = np.random.default_rng(42)
        data = load_diabetes()
        X = data.data.copy()
        mask = rng.random(X.shape) < 0.15
        X[mask] = np.nan
        X_tr, X_te, y_tr, y_te = train_test_split(X, data.target, test_size=0.2, random_state=42)

        model = GraftRegressor(n_estimators=50, learning_rate=0.08, max_depth=4, random_state=42)
        model.fit(X_tr, y_tr)
        preds = model.predict(X_te)
        assert np.isfinite(preds).all()
        assert model.score(X_te, y_te) > 0.15


class TestGraftClassifier:
    def test_binary_breast_cancer(self):
        data = load_breast_cancer()
        X_tr, X_te, y_tr, y_te = train_test_split(
            data.data, data.target, test_size=0.2, stratify=data.target, random_state=42
        )
        model = GraftClassifier(
            n_estimators=60,
            learning_rate=0.1,
            max_depth=4,
            random_state=42,
        )
        model.fit(X_tr, y_tr)
        acc = model.score(X_te, y_te)
        assert acc > 0.90

        proba = model.predict_proba(X_te)
        assert proba.shape == (X_te.shape[0], 2)
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
        assert np.all((proba >= 0.0) & (proba <= 1.0))

        raw = model.predict_raw(X_te)
        assert raw.shape == (X_te.shape[0],)
        assert model.n_classes_ == 2
        assert np.array_equal(model.classes_, np.array([0, 1]))
        assert np.isclose(model.feature_importances_.sum(), 1.0, atol=1e-6)

    def test_multiclass_wine(self):
        data = load_wine()
        X_tr, X_te, y_tr, y_te = train_test_split(
            data.data, data.target, test_size=0.25, stratify=data.target, random_state=42
        )
        model = GraftClassifier(
            n_estimators=60,
            learning_rate=0.1,
            max_depth=3,
            random_state=42,
        )
        model.fit(X_tr, y_tr)
        acc = model.score(X_te, y_te)
        assert acc > 0.88

        proba = model.predict_proba(X_te)
        assert proba.shape == (X_te.shape[0], 3)
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)

        raw = model.predict_raw(X_te)
        assert raw.shape == (X_te.shape[0], 3)
        assert model.n_classes_ == 3

    def test_classifier_save_load_bit_exact(self, tmp_path):
        data = load_breast_cancer()
        X_tr, X_te, y_tr, _ = train_test_split(
            data.data, data.target, test_size=0.2, random_state=42
        )
        model = GraftClassifier(n_estimators=20, max_depth=3, random_state=42).fit(X_tr, y_tr)
        path = tmp_path / "cls_model.pkl"
        model.save(path)
        loaded = GraftClassifier.load(path)

        assert np.array_equal(model.predict(X_te), loaded.predict(X_te))
        assert np.array_equal(model.predict_proba(X_te), loaded.predict_proba(X_te))

    def test_classifier_missing_values(self):
        rng = np.random.default_rng(7)
        data = load_breast_cancer()
        X = data.data.copy()
        X[rng.random(X.shape) < 0.15] = np.nan
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, data.target, test_size=0.2, stratify=data.target, random_state=42
        )
        model = GraftClassifier(n_estimators=50, learning_rate=0.1, max_depth=4, random_state=42)
        model.fit(X_tr, y_tr)
        proba = model.predict_proba(X_te)
        assert np.isfinite(proba).all()
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
        assert model.score(X_te, y_te) > 0.85
