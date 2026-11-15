#!/usr/bin/env python3
"""Retrieve a completed SageMaker retrospective evaluation without altering frozen training.

Saves AWS's original signed artifact (local bytes, SHA256), then extracts
verification and phase results into a separate local folder. Source checkpoint
paths in the measured provenance remain the AWS execution paths; they are NOT
silently rewritten or represented as a locally re-executed evaluation.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tarfile
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from .common import sha256, write_json


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job-file", type=Path, default=Path("artifacts/results/e1_e12/aws_full_evaluation_job.json"))
    p.add_argument("--output", type=Path, default=Path("artifacts/results/e1_e12/aws_evaluation_received"))
    a = p.parse_args()
    if not a.job_file.is_file():
        raise FileNotFoundError(f"No recorded AWS evaluation submission: {a.job_file}")
    job = json.loads(a.job_file.read_text())
    import boto3
    session = boto3.Session(region_name=job["region"])
    sm = session.client("sagemaker")
    detail = sm.describe_training_job(TrainingJobName=job["job_name"])
    if detail["TrainingJobStatus"] != "Completed":
        raise RuntimeError(f"Evaluation not completed: {detail['TrainingJobStatus']}, reason={detail.get('FailureReason')}")
    uri = detail.get("ModelArtifacts", {}).get("S3ModelArtifacts")
    parsed = urlparse(uri or "")
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.endswith("model.tar.gz"):
        raise RuntimeError("Completed AWS evaluation has no expected model tarball")
    a.output.mkdir(parents=True, exist_ok=True)
    archive_path = a.output / "model.tar.gz"
    if not archive_path.exists():
        session.client("s3").download_file(parsed.netloc, parsed.path.lstrip("/"), str(archive_path))
    extracted = a.output / "measured"
    if extracted.exists() and any(extracted.iterdir()):
        raise RuntimeError("Refusing to overwrite existing measured evaluation artifacts")
    extracted.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as tar:
        for item in tar:
            relative = Path(item.name)
            if not item.isfile() or relative.is_absolute() or ".." in relative.parts:
                raise RuntimeError(f"Unsafe evaluation artifact entry: {item.name}")
            target = extracted / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(item)
            if source is None:
                raise RuntimeError(f"Unreadable model archive member {item.name}")
            with target.open("wb") as output:
                shutil.copyfileobj(source, output)
    provenance = extracted / "AWS_EVALUATION_PROVENANCE.json"
    summary = extracted / "VERIFIED_EVIDENCE_SUMMARY.json"
    if not provenance.is_file() or not summary.is_file():
        raise RuntimeError("AWS output lacks verification and complete provenance")
    observed = json.loads(summary.read_text()).get("observed_evidence_status", {})
    expected = ("E2", "E3", "E4", "E5", "E6", "E7", "E8", "E10", "E11")
    if any(observed.get(k, {}).get("status") != "measured_verified" for k in expected):
        raise RuntimeError("AWS campaign artifact does not verify all retrospective phases")
    meta = json.loads(provenance.read_text())
    if meta.get("input_fingerprint_sha256") != job["fingerprint_sha256"]:
        raise RuntimeError("Different frozen input fingerprint than submitted")
    write_json(a.output / "RECEIPT.json", {
        "sagemaker_job": job["job_name"],
        "training_job_status": "Completed",
        "model_archive_s3": uri,
        "model_archive_sha256": sha256(archive_path),
        "input_fingerprint_sha256": meta["input_fingerprint_sha256"],
        "verified_phases": list(expected),
        "original_aws_execution_paths_preserved": True,
        "clinical_data_should_not_be_committed_to_public_git": True,
    })
    print("RETRIEVED VERIFIED FULL AWS EVALUATION", job["job_name"])
    print("Research output:", extracted)
    print("Artifact SHA256:", sha256(archive_path))


if __name__ == "__main__":
    main()
