"""Read-only E2 local provenance comparisons with software-only fixtures."""

import io

import torch

from scripts.experiments.inspect_local_e2_reference import audit_local_bytes


def blob(weight, step):
    v = {
        "state_dict": {"weight": torch.tensor([weight])},
        "step": step,
        "validation_loss": 0.5,
        "factor_spec": {"synthetic_fixture": True},
    }
    f = io.BytesIO()
    torch.save(v, f)
    return f.getvalue()


def test_local_tensors_identical_despite_different_bytes_not_assumed():
    # Model-only fixtures; these are not research model weights.
    original, third, local = blob(1.0, 3750), blob(2.0, 1500), blob(2.0, 2000)
    # audit_local_bytes requires real immutable original/third SHA sentinels.
    import hashlib
    from unittest.mock import patch

    from scripts.experiments import inspect_local_e2_reference as module

    with (
        patch.object(module, "ORIGINAL_SHA", hashlib.sha256(original).hexdigest()),
        patch.object(module, "STALE_SHA", hashlib.sha256(third).hexdigest()),
    ):
        report = audit_local_bytes(local, original, third)
    assert report["local_tensor_equal_to_original"] is False
    assert report["local_tensor_equal_to_attempt3"] is True
    assert report["local_is_attempt3_exact_bytes"] is False
    assert report["local_selected_best_step"] == 2000
