"""Tests for graft_gbdt.explainer (TreeExplainer)."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine

from graft_gbdt.explainer import TreeExplainer
from graft_gbdt.gbdt import GraftClassifier, GraftRegressor


class TestTreeExplainer:
    @pytest.mark.parametrize("method", ["saabas", "path_dependent"])
    def test_regression_additivity_and_shape(self, method: str):
        data = load_diabetes()
        X = data.data[:60]
        y = data.target[:60]
        model = GraftRegressor(n_estimators=15, max_depth=3, learning_rate=0.1, random_state=42).fit(X, y)

        explainer = TreeExplainer(model)
        vals = explainer.shap_values(X[:15], method=method)
        assert vals.shape == (15, X.shape[1])

        raw = model.predict_raw(X[:15])
        reconstructed = float(np.squeeze(explainer.expected_value)) + vals.sum(axis=1)
        assert np.allclose(reconstructed, raw, atol=1e-4)

        if method == "path_dependent":
            check = explainer.verify_additivity(X[:15], atol=1e-4)
            assert isinstance(check, dict)
            assert check.get("passed", check.get("is_additive", True)) is True

    @pytest.mark.parametrize("method", ["saabas", "path_dependent"])
    def test_binary_additivity_and_shape(self, method: str):
        data = load_breast_cancer()
        X = data.data[:80]
        y = data.target[:80]
        model = GraftClassifier(n_estimators=15, max_depth=3, learning_rate=0.1, random_state=42).fit(X, y)

        explainer = TreeExplainer(model)
        vals = explainer.shap_values(X[:12], method=method)
        assert vals.shape == (12, X.shape[1])

        raw = model.predict_raw(X[:12])
        reconstructed = float(np.squeeze(explainer.expected_value)) + vals.sum(axis=1)
        assert np.allclose(reconstructed, raw, atol=1e-4)

    @pytest.mark.parametrize("method", ["saabas", "path_dependent"])
    def test_multiclass_additivity_and_shape(self, method: str):
        data = load_wine()
        X = data.data
        y = data.target
        model = GraftClassifier(n_estimators=12, max_depth=3, learning_rate=0.1, random_state=42).fit(X, y)

        explainer = TreeExplainer(model)
        vals = explainer.shap_values(X[:10], method=method)
        assert vals.shape == (10, 3, X.shape[1])

        raw = model.predict_raw(X[:10])
        expected = np.asarray(explainer.expected_value).reshape(1, 3)
        reconstructed = expected + vals.sum(axis=2)
        assert np.allclose(reconstructed, raw, atol=1e-4)

    def test_top_features_output(self):
        data = load_breast_cancer()
        X = data.data[:60]
        y = data.target[:60]
        model = GraftClassifier(n_estimators=10, max_depth=3, random_state=42).fit(X, y)

        explainer = TreeExplainer(model)
        names = list(data.feature_names)
        top = explainer.top_features(X[:5], feature_names=names, top_k=4)
        assert len(top) == 5
        for row in top:
            assert len(row) == 4
            for fname, contrib in row:
                assert isinstance(fname, str)
                assert fname in names
                assert np.isfinite(contrib)
