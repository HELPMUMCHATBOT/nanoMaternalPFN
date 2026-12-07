"""Regression: isolated E4 CPU profiling must never initialize XGBoost CUDA."""

import sys
import types

import numpy as np

from scripts.experiments.predictors import ClassSafeXGBoost


def test_xgboost_explicit_cpu_in_isolated_profile(monkeypatch):
    captured = {}

    class StubXGBClassifier:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def fit(self, x, y):
            captured["encoded_labels"] = np.unique(y).tolist()
            return self

    monkeypatch.setitem(
        sys.modules, "xgboost", types.SimpleNamespace(XGBClassifier=StubXGBClassifier)
    )
    monkeypatch.setenv("NMPFN_EVAL_DEVICE", "cpu")
    model = ClassSafeXGBoost()
    model.fit(np.arange(24, dtype=np.float32).reshape(6, 4), np.array([2, 2, 5, 5, 2, 5]))
    assert captured["tree_method"] == "hist"
    assert captured["device"] == "cpu"
    assert captured["encoded_labels"] == [0, 1]
    assert model.classes_.tolist() == [2, 5]


def test_xgboost_selects_gpu_only_when_explicit(monkeypatch):
    captured = {}

    class StubXGBClassifier:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def fit(self, x, y):
            return self

    monkeypatch.setitem(
        sys.modules, "xgboost", types.SimpleNamespace(XGBClassifier=StubXGBClassifier)
    )
    monkeypatch.setenv("NMPFN_EVAL_DEVICE", "cuda")
    ClassSafeXGBoost().fit(
        np.arange(24, dtype=np.float32).reshape(6, 4), np.array([0, 0, 1, 1, 0, 1])
    )
    assert captured["device"] == "cuda"


def test_real_xgboost_pipeline_in_gpu_hidden_subprocess():
    """Real CPU library test; synthetic labels here are software fixtures, not evidence."""
    import importlib.util
    import os
    import subprocess
    import textwrap

    import pytest

    if importlib.util.find_spec("xgboost") is None:
        pytest.skip("Install xgboost to run the real CPU integration test")
    snippet = textwrap.dedent("""
        import numpy as np
        from scripts.experiments.predictors import build_classical
        import xgboost
        X = np.array([[0.,1.],[1.,3.],[2.,4.],[3.,5.],[4.,6.],
                      [5.,7.],[6.,8.],[7.,9.]],dtype=np.float32)
        y = np.array([2, 5, 2, 5, 2, 5, 2, 5])
        model, _ = build_classical('xgboost')
        model.fit(X, y)
        assert model.named_steps['est'].model_.get_booster().num_boosted_rounds() == 200
        assert model.named_steps['est'].model_.get_params()['device'] == 'cpu'
        assert model.named_steps['est'].classes_.tolist() == [2, 5]
        print('PASS real XGBoost CPU pipeline', xgboost.__version__)
    """)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["NMPFN_EVAL_DEVICE"] = "cpu"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", snippet], env=env, text=True, capture_output=True, timeout=120
    )
    assert proc.returncode == 0, (
        "Real CPU XGBoost integration failed:\n" + proc.stdout + "\n" + proc.stderr
    )
