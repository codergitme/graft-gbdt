"""Smoke tests for graft_gbdt.cli."""

from __future__ import annotations

from graft_gbdt.cli import main


class TestCLI:
    def test_info_command(self, capsys):
        rc = main(["info"])
        assert rc in (0, None)
        out = capsys.readouterr().out
        assert len(out.strip()) > 0
        assert "graft" in out.lower() or "python" in out.lower() or "numpy" in out.lower()

    def test_train_breast_cancer_smoke(self, capsys, tmp_path):
        out_model = tmp_path / "cli_model.pkl"
        rc = main(
            [
                "train",
                "--dataset",
                "breast_cancer",
                "--n-estimators",
                "10",
                "--max-depth",
                "3",
                "--output",
                str(out_model),
            ]
        )
        assert rc in (0, None)
        assert out_model.exists()
        out = capsys.readouterr().out
        assert len(out.strip()) > 0

    def test_train_diabetes_smoke(self, capsys):
        rc = main(
            [
                "train",
                "--dataset",
                "diabetes",
                "--n-estimators",
                "10",
                "--max-depth",
                "3",
            ]
        )
        assert rc in (0, None)
        out = capsys.readouterr().out
        assert len(out.strip()) > 0
