#!/usr/bin/env python3
"""Verify the authoritative E2_reference model in the original completed training job.

This reads a single completed SageMaker model artifact and compares its
best.inference.pt to both evaluation-input versions. Default is audit-only:
no research checkpoints or AWS objects are modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from .checkpoint_integrity import validate_case_checkpoint
from .training_matrix import make_matrix

DEFAULT_JOB = "nmpfn-e2-reference-20261115-023418"
OLD_SHA = "ae3e99908c9f9e0ec1fe6dff217780809b4e9d2ac5c22578785da92bde906088"
NEW_SHA = "e63a70c7bea330aa214630f3edcc2b2525164a8fed7dcfc9d7bc868de40f9f93"
FILENAMES = {
    "E2_reference/best.inference.pt",
    "E2_reference/CONFIG.json",
    "E2_reference/COMPLETE.json",
}


def check_archive(tarball: Path) -> dict:
    """Inspect only three exact controlled-training files from the archive."""
    with tempfile.TemporaryDirectory(prefix="e2-origin-audit-") as temporary:
        folder = Path(temporary) / "E2_reference"
        folder.mkdir()
        found = set()
        with tarfile.open(tarball, "r:gz") as archive:
            for member in archive:
                if member.name not in FILENAMES:
                    continue
                if not member.isfile() or member.size > 20_000_000 or member.name in found:
                    raise ValueError("Unsafe or duplicate original training archive member")
                fp = archive.extractfile(member)
                if fp is None:
                    raise ValueError("Cannot extract training member: " + member.name)
                (folder / Path(member.name).name).write_bytes(fp.read())
                found.add(member.name)
        if found != FILENAMES:
            raise ValueError(
                "Original completed training job missing evidence: " + repr(FILENAMES - found)
            )
        model_bytes = (folder / "best.inference.pt").read_bytes()
        sha = hashlib.sha256(model_bytes).hexdigest()
        case = next(c for c in make_matrix() if c["id"] == "E2_reference")
        verification = validate_case_checkpoint(case, folder)
        return {
            "original_training_model_sha256": sha,
            "matches_evaluation_attempt_1_and_2": sha == OLD_SHA,
            "matches_evaluation_attempt_3": sha == NEW_SHA,
            "checkpoint_integrity": verification,
        }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job-name", default=DEFAULT_JOB)
    p.add_argument("--region", default="us-east-1")
    args = p.parse_args()
    import boto3

    session = boto3.Session(region_name=args.region)
    sm = session.client("sagemaker")
    job = sm.describe_training_job(TrainingJobName=args.job_name)
    if job["TrainingJobStatus"] != "Completed":
        raise RuntimeError("Original SageMaker training job did not complete")
    uri = job["ModelArtifacts"]["S3ModelArtifacts"]
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.endswith("/model.tar.gz"):
        raise ValueError("Original model artifact is not a SageMaker s3 model.tar.gz")
    with tempfile.TemporaryDirectory(prefix="e2-training-origin-") as temporary:
        artifact = Path(temporary) / "model.tar.gz"
        session.client("s3").download_file(parsed.netloc, parsed.path.lstrip("/"), str(artifact))
        report = check_archive(artifact)
    print(
        json.dumps(
            {
                "job_name": args.job_name,
                "training_job_status": "Completed",
                "original_model_artifact": uri,
                **report,
            },
            indent=2,
        )
    )
    print("READ-ONLY original-training provenance audit complete.")


if __name__ == "__main__":
    main()
