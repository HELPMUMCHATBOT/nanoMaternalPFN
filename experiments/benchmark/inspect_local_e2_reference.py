#!/usr/bin/env python3
"""Read-only provenance diagnostic for an unexpected local E2 reference checkpoint.

Compares actual local tensors and metadata with both the verified original
SageMaker training artifact and the distinct attempt-3 evaluation checkpoint.
It does not overwrite any file, alter AWS resources or download clinical data.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

from .audit_e2_reference_weights import DEFAULT_PREFIX, MODEL, audit_versions, remote_bytes
from .checkpoint_integrity import (
    CheckpointIntegrityError,
    validate_case_checkpoint,
)
from .restore_e2_training_origin import (
    ORIGINAL_SHA,
    REL_MODEL,
    REPO,
    STALE_SHA,
    source_from_training_job,
)
from .training_matrix import make_matrix

BUCKET = "sagemaker-us-east-1-355119164071"
ATTEMPT3 = "2f2eb15373fb53fccd65e60f9b193a5764f46b9597d068134a19acda844ef131"


def audit_local_bytes(local: bytes, original: bytes, attempt3: bytes) -> dict:
    original_comparison = audit_versions(original, local, before_expected=ORIGINAL_SHA)
    third_comparison = audit_versions(attempt3, local, before_expected=STALE_SHA)
    report = {
        "local_sha256": hashlib.sha256(local).hexdigest(),
        "local_is_original_exact_bytes": original_comparison["same_model_file_bytes"],
        "local_is_attempt3_exact_bytes": third_comparison["same_model_file_bytes"],
        "local_tensor_equal_to_original": original_comparison["same_state_dict_tensors"],
        "local_tensor_equal_to_attempt3": third_comparison["same_state_dict_tensors"],
        "local_changed_tensors_vs_original": original_comparison["different_tensor_count"],
        "local_changed_tensors_vs_attempt3": third_comparison["different_tensor_count"],
        "local_selected_best_step": original_comparison["after_best_step"],
        "local_synthetic_validation_loss": original_comparison["after_validation_loss"],
        "local_changed_checkpoint_metadata_vs_original": original_comparison[
            "different_checkpoint_metadata_keys"
        ],
    }
    return report


def inspect_local(local_file: Path, original: bytes, attempt3: bytes) -> dict:
    if local_file.is_symlink() or not local_file.is_file():
        raise RuntimeError("Local E2 model is missing or symlinked")
    before_stat = local_file.stat()
    if before_stat.st_size > 20_000_000:
        raise RuntimeError("Local E2 model exceeds the bounded 20 MB inspection limit")
    local = local_file.read_bytes()
    after_stat = local_file.stat()
    if (before_stat.st_mtime_ns, before_stat.st_size, before_stat.st_ino) != (
        after_stat.st_mtime_ns,
        after_stat.st_size,
        after_stat.st_ino,
    ):
        raise RuntimeError("Local E2 model changed during read; stop other writers and retry")
    report = audit_local_bytes(local, original, attempt3)
    report["local_size_bytes"] = len(local)
    report["local_modified_utc"] = dt.datetime.fromtimestamp(
        before_stat.st_mtime, tz=dt.timezone.utc
    ).isoformat()
    case = next(case for case in make_matrix() if case["id"] == "E2_reference")
    try:
        result = validate_case_checkpoint(case, local_file.parent)
        report["local_checkpoint_completion_metadata_consistent"] = True
        report["local_checkpoint_integrity"] = result
    except (CheckpointIntegrityError, OSError, ValueError) as exc:
        report["local_checkpoint_completion_metadata_consistent"] = False
        report["local_checkpoint_integrity_error"] = str(exc)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bucket", default=BUCKET)
    p.add_argument("--region", default="us-east-1")
    args = p.parse_args()
    import boto3

    original, origin_report = source_from_training_job(
        region=args.region, job_name="nmpfn-e2-reference-20261115-023418"
    )
    client = boto3.Session(region_name=args.region).client("s3")
    attempt3 = remote_bytes(client, args.bucket, DEFAULT_PREFIX, ATTEMPT3, MODEL)
    if hashlib.sha256(attempt3).hexdigest() != STALE_SHA:
        raise RuntimeError("Attempt 3 checkpoint no longer matches its frozen provenance")
    result = inspect_local(REPO / REL_MODEL, original, attempt3)
    result["authoritative_original_sha256"] = origin_report["original_training_model_sha256"]
    result["attempt3_sha256"] = STALE_SHA
    result["read_only"] = True
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
