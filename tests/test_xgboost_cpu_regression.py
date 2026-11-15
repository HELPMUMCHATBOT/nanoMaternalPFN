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
    monkeypatch.setitem(sys.modules, "xgboost", types.SimpleNamespace(XGBClassifier=StubXGBClassifier))
    monkeypatch.setenv("NMPFN_EVAL_DEVICE", "cpu")
    model = ClassSafeXGBoost()
    model.fit(np.arange(24, dtype=np.float32).reshape(6, 4),
              np.array([2, 2, 5, 5, 2, 5]))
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
    monkeypatch.setitem(sys.modules, "xgboost", types.SimpleNamespace(XGBClassifier=StubXGBClassifier))
    monkeypatch.setenv("NMPFN_EVAL_DEVICE", "cuda")
    ClassSafeXGBoost().fit(np.arange(24, dtype=np.float32).reshape(6, 4),
                           np.array([0, 0, 1, 1, 0, 1]))
    assert captured["device"] == "cuda"
