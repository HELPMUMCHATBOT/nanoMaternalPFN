"""Fail-closed integrity checks for the completed E2/E7/E11 training matrix.

The COMPLETE.json marker is insufficient evidence by itself. On 16 Nov 2026
we observed a stale E2_reference best.inference.pt (step=1500) paired with
a completed training manifest whose selected best was step=3750. Reject
mismatches BEFORE uploading inputs or incurring any SageMaker evaluation cost.

Model-only data are loaded with weights_only=True. No clinical data is needed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path


class CheckpointIntegrityError(RuntimeError):
    pass


def validate_case_checkpoint(case: dict, folder: Path) -> dict:
    """Verify the on-disk *model* is the completed, selected checkpoint.

    This cannot prove origin authenticity on its own: compare against the
    original completed training job artifact for a cryptographic origin check.
    """
    import torch

    folder = Path(folder)
    label = case["id"]
    try:
        cfg = json.loads((folder / "CONFIG.json").read_text())
        done = json.loads((folder / "COMPLETE.json").read_text())
        checkpoint_file = folder / "best.inference.pt"
        checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        raise CheckpointIntegrityError(
            f"{label}: missing or unreadable training evidence: {exc}"
        ) from exc

    factors = case["factors"]
    for key, expected in factors.items():
        if cfg.get(key) != expected:
            raise CheckpointIntegrityError(
                f"{label}: CONFIG.json disagrees with prescribed factor {key}"
            )
    steps = factors["steps"]
    if done.get("steps_completed") != steps:
        raise CheckpointIntegrityError(f"{label}: COMPLETE.json does not confirm {steps} steps")
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("state_dict"), dict):
        raise CheckpointIntegrityError(f"{label}: missing inference state_dict")
    if not checkpoint["state_dict"]:
        raise CheckpointIntegrityError(f"{label}: empty model state_dict")
    if checkpoint.get("variant") != "controlled_experiment_v2":
        raise CheckpointIntegrityError(f"{label}: unexpected checkpoint variant")
    if checkpoint.get("factor_spec") != cfg:
        raise CheckpointIntegrityError(f"{label}: model factor_spec differs from CONFIG.json")
    if checkpoint.get("full_budget_completed") is not True:
        raise CheckpointIntegrityError(
            f"{label}: best checkpoint lacks the post-training full_budget_completed=True marker"
        )
    if checkpoint.get("total_training_steps") != steps:
        raise CheckpointIntegrityError(
            f"{label}: best checkpoint does not attest {steps} training steps"
        )
    if checkpoint.get("step") != done.get("best_synthetic_validation_step"):
        raise CheckpointIntegrityError(
            f"{label}: best checkpoint step {checkpoint.get('step')} disagrees with "
            f"COMPLETE.json best step {done.get('best_synthetic_validation_step')}"
        )
    try:
        stored_loss = float(checkpoint.get("validation_loss"))
        completed_loss = float(done["best_synthetic_validation_loss"])
    except (ValueError, TypeError, KeyError) as exc:
        raise CheckpointIntegrityError(f"{label}: missing synthetic validation loss") from exc
    if (
        not math.isfinite(stored_loss)
        or not math.isfinite(completed_loss)
        or not math.isclose(stored_loss, completed_loss, rel_tol=1e-10, abs_tol=1e-12)
    ):
        raise CheckpointIntegrityError(
            f"{label}: checkpoint validation loss {stored_loss} disagrees with "
            f"COMPLETE.json best loss {completed_loss}"
        )
    return {
        "case": label,
        "valid": True,
        "completed_steps": steps,
        "selected_best_step": checkpoint["step"],
        "selected_synthetic_loss": completed_loss,
        "state_tensor_count": len(checkpoint["state_dict"]),
    }


def validate_full_matrix(training_dir: Path) -> list[dict]:
    from .training_matrix import make_matrix

    return [
        validate_case_checkpoint(case, Path(training_dir) / case["id"]) for case in make_matrix()
    ]
