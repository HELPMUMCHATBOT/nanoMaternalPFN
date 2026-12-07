"""Model-only fixture tests: tensor identity is not file-byte identity."""

from __future__ import annotations

import io

import pytest

from scripts.experiments.audit_e2_reference_weights import audit_versions


def make_checkpoint(torch, value, *, step=500):
    stream = io.BytesIO()
    torch.save(
        {
            "state_dict": {"weight": torch.tensor([value, 2.0])},
            "config": {"hidden_dim": 16},
            "step": step,
            "validation_loss": 0.5,
        },
        stream,
    )
    return stream.getvalue()


def test_tensor_audit_detects_different_trained_values():
    torch = pytest.importorskip("torch")
    result = audit_versions(make_checkpoint(torch, 1.0), make_checkpoint(torch, 3.0))
    assert result["same_state_dict_tensors"] is False
    assert result["different_tensor_count"] == 1
    assert result["different_tensor_keys"] == ["weight"]


def test_tensor_audit_detects_metadata_only_change():
    torch = pytest.importorskip("torch")
    result = audit_versions(
        make_checkpoint(torch, 1.0, step=500), make_checkpoint(torch, 1.0, step=1000)
    )
    assert result["same_state_dict_tensors"] is True
    assert result["different_checkpoint_metadata_keys"] == ["step"]
