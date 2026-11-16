"""Test original SageMaker model archive provenance check without AWS access."""
import io
import json
import tarfile

import pytest

from scripts.experiments.audit_e2_training_origin import (
    check_archive, OLD_SHA, NEW_SHA
)
from scripts.experiments.training_matrix import make_matrix


def test_original_training_archive_requires_all_three_files(tmp_path):
    archive = tmp_path / "model.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        blob = b"{}"
        info = tarfile.TarInfo("E2_reference/COMPLETE.json")
        info.size = len(blob)
        tar.addfile(info, io.BytesIO(blob))
    with pytest.raises(ValueError, match="missing evidence"):
        check_archive(archive)


def test_original_training_archive_reports_cryptographic_comparison(tmp_path):
    torch = pytest.importorskip("torch")
    case = next(c for c in make_matrix() if c["id"] == "E2_reference")
    cfg = {**case["factors"], "family": "nanomaternalpfn_controlled"}
    done = {
        "steps_completed": 5000,
        "best_synthetic_validation_step": 3750,
        "best_synthetic_validation_loss": .5831276106182486,
    }
    model = {
        "state_dict": {"weight": torch.tensor([1.0])},
        "variant": "controlled_experiment_v2",
        "factor_spec": cfg,
        "step": 3750,
        "validation_loss": .5831276106182486,
        "full_budget_completed": True,
        "total_training_steps": 5000,
    }
    buffer = io.BytesIO()
    torch.save(model, buffer)
    files = {
        "E2_reference/best.inference.pt": buffer.getvalue(),
        "E2_reference/CONFIG.json": json.dumps(cfg).encode(),
        "E2_reference/COMPLETE.json": json.dumps(done).encode(),
    }
    archive = tmp_path / "model.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, blob in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(blob)
            tar.addfile(info, io.BytesIO(blob))
    report = check_archive(archive)
    assert report["checkpoint_integrity"]["valid"] is True
    assert report["original_training_model_sha256"] not in (OLD_SHA, NEW_SHA)
