#!/usr/bin/env python3
"""Retrieve the completed private SageMaker retrospective evaluation.

Retain the original AWS model.tar.gz unchanged, safely extract regular files
and directories, validate nine measured research phases and frozen-input
provenance, and only then publish the extracted folder. A failed extraction
leaves no partial measured tree, and a rerun never overwrites verified data.

All model execution paths in original AWS provenance are preserved.
Patient-level outputs remain private and must NOT enter a public Git repo.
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

REQUIRED = ("E2", "E3", "E4", "E5", "E6", "E7", "E8", "E10", "E11")
MAX_MEMBER_BYTES = 5_000_000_000
MAX_TOTAL_BYTES = 20_000_000_000
MAX_MEMBERS = 250_000


def _safe_tar_path(member: tarfile.TarInfo) -> Path | None:
    """Allow ordinary directories/files, never links, devices or traversal."""
    if not (member.isdir() or member.isfile()):
        raise RuntimeError(f"Unsafe evaluation artifact entry: {member.name}")
    name = member.name
    if not name or name.startswith("/") or "\\" in name or "\x00" in name:
        raise RuntimeError(f"Unsafe evaluation artifact path: {name!r}")
    # Tar archives sometimes use an explicit current-directory prefix.
    while name.startswith("./"):
        name = name[2:]
    name = name.rstrip("/") if member.isdir() else name
    if member.isdir() and name in ("", "."):
        return None
    parts = name.split("/")
    if (any(part in ("", ".", "..") for part in parts)
            or ":" in parts[0]):
        raise RuntimeError(f"Unsafe evaluation artifact path: {member.name!r}")
    if member.size < 0 or member.size > MAX_MEMBER_BYTES:
        raise RuntimeError(f"Unreasonable evaluation member size: {member.name}")
    return Path(*parts)


def extract_evaluation_archive(archive_path: Path, destination: Path) -> dict:
    """Extract into a NEW, empty folder without following any archive links.

    Folder contents are deliberately left uncommitted to the final results
    location until validation of the research evidence succeeds.
    """
    if destination.exists() or destination.is_symlink():
        raise RuntimeError("Refusing to extract into an existing directory")
    destination.mkdir(parents=True)
    seen = {}
    member_count = 0
    total_size = 0
    file_count = 0
    directory_count = 0
    with tarfile.open(archive_path, mode="r:gz") as tar:
        for member in tar:
            member_count += 1
            if member_count > MAX_MEMBERS:
                raise RuntimeError("Too many evaluation archive members")
            relative = _safe_tar_path(member)
            if relative is None:
                continue
            key = relative.as_posix()
            kind = "directory" if member.isdir() else "file"
            if key in seen:
                if kind == seen[key] == "directory":
                    continue
                raise RuntimeError(f"Duplicate/conflicting archive member: {member.name}")
            seen[key] = kind
            target = destination / relative
            if kind == "directory":
                target.mkdir(parents=True, exist_ok=True)
                directory_count += 1
                continue
            total_size += member.size
            if total_size > MAX_TOTAL_BYTES:
                raise RuntimeError("Evaluation archive extracted data exceeds size limit")
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() or target.is_symlink():
                raise RuntimeError(f"Duplicate/conflicting extracted file: {member.name}")
            source = tar.extractfile(member)
            if source is None:
                raise RuntimeError(f"Unreadable model archive member: {member.name}")
            with source, target.open("xb") as output:
                shutil.copyfileobj(source, output)
            file_count += 1
    return {
        "regular_files_extracted": file_count,
        "explicit_directories_extracted": directory_count,
        "total_extracted_bytes": total_size,
    }


def verify_measured_results(extracted: Path, expected_fingerprint: str) -> dict:
    provenance = extracted / "AWS_EVALUATION_PROVENANCE.json"
    summary = extracted / "VERIFIED_EVIDENCE_SUMMARY.json"
    if not provenance.is_file() or not summary.is_file():
        raise RuntimeError("AWS output lacks verification and complete provenance")
    observed = json.loads(summary.read_text()).get("observed_evidence_status", {})
    missing = [name for name in REQUIRED
               if observed.get(name, {}).get("status") != "measured_verified"]
    if missing:
        raise RuntimeError("AWS campaign artifact does not verify retrospective phases: "
                           + ", ".join(missing))
    meta = json.loads(provenance.read_text())
    if not meta.get("completed") or meta.get("input_fingerprint_sha256") != expected_fingerprint:
        raise RuntimeError("AWS evaluation provenance is incomplete or has a different frozen input fingerprint")
    verified = meta.get("verified_experiments", [])
    if any(name not in verified for name in REQUIRED):
        raise RuntimeError("AWS evaluation provenance lacks a required verified phase")
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job-file", type=Path,
                   default=Path("artifacts/results/e1_e12/aws_full_evaluation_job.json"))
    p.add_argument("--output", type=Path,
                   default=Path("artifacts/results/e1_e12/aws_evaluation_received"))
    args = p.parse_args()
    if not args.job_file.is_file():
        raise FileNotFoundError(f"No recorded AWS evaluation submission: {args.job_file}")
    job = json.loads(args.job_file.read_text())
    import boto3
    session = boto3.Session(region_name=job["region"])
    sm = session.client("sagemaker")
    detail = sm.describe_training_job(TrainingJobName=job["job_name"])
    if detail["TrainingJobStatus"] != "Completed":
        raise RuntimeError(f"Evaluation not completed: {detail['TrainingJobStatus']}, "
                           f"reason={detail.get('FailureReason')}")
    uri = detail.get("ModelArtifacts", {}).get("S3ModelArtifacts")
    parsed = urlparse(uri or "")
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.endswith("/model.tar.gz"):
        raise RuntimeError("Completed AWS evaluation has no expected model tarball")

    if args.output.is_symlink():
        raise RuntimeError("Refusing to use a symlinked evaluation output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    archive_path = args.output / "model.tar.gz"
    if archive_path.is_symlink():
        raise RuntimeError("Refusing to reuse a symlinked AWS model archive")
    if not archive_path.exists():
        # A successful first download can be reused after a failed extraction.
        session.client("s3").download_file(
            parsed.netloc, parsed.path.lstrip("/"), str(archive_path))
    extracted = args.output / "measured"
    if extracted.is_symlink() or (extracted.exists() and
                                 (not extracted.is_dir() or any(extracted.iterdir()))):
        raise RuntimeError("Refusing to overwrite existing measured evaluation artifacts")
    # The previous downloader accidentally created a completely empty
    # 'measured' directory before rejecting a normal tar directory entry.
    # Do not remove it until AFTER the replacement has passed validation.
    with tempfile.TemporaryDirectory(prefix=".measured-extract-", dir=args.output) as tmp:
        staging = Path(tmp) / "staging"
        extraction_stats = extract_evaluation_archive(archive_path, staging)
        meta = verify_measured_results(staging, job["fingerprint_sha256"])
        if extracted.exists():
            if extracted.is_symlink() or not extracted.is_dir() or any(extracted.iterdir()):
                raise RuntimeError("Refusing to replace changed measured output")
            extracted.rmdir()
        staging.rename(extracted)

    write_json(args.output / "RECEIPT.json", {
        "sagemaker_job": job["job_name"],
        "training_job_status": "Completed",
        "model_archive_s3": uri,
        "model_archive_sha256": sha256(archive_path),
        "input_fingerprint_sha256": meta["input_fingerprint_sha256"],
        "verified_phases": list(REQUIRED),
        "extraction": extraction_stats,
        "original_aws_execution_paths_preserved": True,
        "clinical_data_should_not_be_committed_to_public_git": True,
    })
    print("RETRIEVED VERIFIED FULL AWS EVALUATION", job["job_name"])
    print("Research output:", extracted)
    print("Artifact SHA256:", sha256(archive_path))


if __name__ == "__main__":
    main()
