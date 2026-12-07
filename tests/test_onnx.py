"""Check full-context ONNX inference on an input other than the tracing example."""

import numpy as np
import pytest
import torch

from nanomaternalpfn.edgebench.export_onnx import export
from nanomaternalpfn.model import ModelConfig, NanoMaternalPFN


def test_onnx_cpu_logits_match_pytorch(tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    torch.manual_seed(41)
    config = ModelConfig(d_model=16, n_heads=2, n_layers=1, mlp_hidden=32, architecture="pre_ln_v2")
    model = NanoMaternalPFN(config).eval()
    path = export(model, tmp_path / "test.onnx", n_context=4, n_query=1, n_features=2)
    x = torch.tensor([[[1.0, 2.0], [0.0, 2.0], [0.5, float("nan")], [1.0, 3.0], [0.5, 2.0]]])
    y = torch.tensor([[1, 0, 0, 1]])
    with torch.no_grad():
        expected = model(x, y).numpy()
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (actual,) = session.run(["logits"], {"x": x.numpy(), "y_train": y.numpy()})
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
