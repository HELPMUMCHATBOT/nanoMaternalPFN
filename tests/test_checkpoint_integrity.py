"""Strict software-only tests: a completion marker cannot validate stale weights."""

import json

import pytest

from scripts.experiments.checkpoint_integrity import (
    CheckpointIntegrityError,
    validate_case_checkpoint,
)
from scripts.experiments.training_matrix import make_matrix


def checkpoint_fixture(
    tmp_path,
    step=3750,
    loss=0.5831276106182486,
    total_steps=5000,
    completed=True,
    match_factors=True,
):
    torch = pytest.importorskip("torch")
    case = next(c for c in make_matrix() if c["id"] == "E2_reference")
    folder = tmp_path / "E2_reference"
    folder.mkdir()
    cfg = {
        **case["factors"],
        "family": "nanomaternalpfn_controlled",
        "tier": "tiny",
        "seed": 20261107,
    }
    (folder / "CONFIG.json").write_text(json.dumps(cfg))
    (folder / "COMPLETE.json").write_text(
        json.dumps(
            {
                "steps_completed": total_steps,
                "best_synthetic_validation_step": 3750,
                "best_synthetic_validation_loss": 0.5831276106182486,
            }
        )
    )
    torch.save(
        {
            "variant": "controlled_experiment_v2",
            "factor_spec": cfg if match_factors else {**cfg, "seed": 0},
            "state_dict": {"weight": torch.tensor([1.0])},
            "step": step,
            "validation_loss": loss,
            "full_budget_completed": completed,
            "total_training_steps": total_steps,
        },
        folder / "best.inference.pt",
    )
    return case, folder


def test_completed_reference_is_valid(tmp_path):
    case, folder = checkpoint_fixture(tmp_path)
    result = validate_case_checkpoint(case, folder)
    assert result["valid"] is True
    assert result["selected_best_step"] == 3750


@pytest.mark.parametrize(
    "override,expected_message",
    [
        ({"step": 1500}, "best checkpoint step"),
        ({"loss": 0.6518833403630803}, "validation loss"),
        ({"completed": False}, "full_budget_completed"),
        ({"match_factors": False}, "factor_spec"),
    ],
)
def test_stale_or_incomplete_checkpoint_fails(tmp_path, override, expected_message):
    case, folder = checkpoint_fixture(tmp_path, **override)
    with pytest.raises(CheckpointIntegrityError, match=expected_message):
        validate_case_checkpoint(case, folder)
