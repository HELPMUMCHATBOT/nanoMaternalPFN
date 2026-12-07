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
import uuid
from datetime import datetime, timezone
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
    if any(part in ("", ".", "..") for part in parts) or ":" in parts[0]:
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
    missing = [
        name for name in REQUIRED if observed.get(name, {}).get("status") != "measured_verified"
    ]
    if missing:
        raise RuntimeError(
            "AWS campaign artifact does not verify retrospective phases: " + ", ".join(missing)
        )
    meta = json.loads(provenance.read_text())
    if not meta.get("completed") or meta.get("input_fingerprint_sha256") != expected_fingerprint:
        raise RuntimeError(
            "AWS evaluation provenance is incomplete or has a different frozen input fingerprint"
        )
    verified = meta.get("verified_experiments", [])
    if any(name not in verified for name in REQUIRED):
        raise RuntimeError("AWS evaluation provenance lacks a required verified phase")
    return meta


def publish_verified_extraction(
    staging: Path, extracted: Path, *, recover_partial: bool = False
) -> Path | None:
    """Install a verified extraction; preserve any earlier partial extraction.

    This is invoked only AFTER both evidence and fingerprint validation.
    The existing 'measured' tree is never deleted and any nonempty tree is
    moved to a unique sibling path, only with explicit --recover-partial.
    A failed final rename restores the old location.
    """
    if staging.is_symlink() or not staging.is_dir():
        raise RuntimeError("Verified staging folder is missing or symlinked")
    if extracted.is_symlink():
        raise RuntimeError("Refusing to replace symlinked measured output")
    backup = None
    if extracted.exists():
        if not extracted.is_dir():
            raise RuntimeError("Refusing to overwrite non-directory measured output")
        if any(extracted.iterdir()):
            if not recover_partial:
                raise RuntimeError(
                    "Existing measured evaluation artifacts are not empty. "
                    "Rerun aws-eval-download --recover-partial to preserve the "
                    "previous extraction under a separate backup folder."
                )
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            backup = extracted.parent / f"measured.partial.{stamp}.{uuid.uuid4().hex[:12]}"
            if backup.exists() or backup.is_symlink():
                raise RuntimeError("Recovery backup path already exists")
            extracted.rename(backup)
        else:
            # Previous downloader left an empty folder. Safe to discard only
            # that empty folder, never a folder containing user artifacts.
            extracted.rmdir()
    try:
        staging.rename(extracted)
    except Exception:
        if backup is not None and not extracted.exists() and backup.exists():
            backup.rename(extracted)
        raise
    return backup


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--job-file",
        type=Path,
        default=Path("artifacts/results/e1_e12/aws_full_evaluation_job.json"),
    )
    p.add_argument(
        "--output", type=Path, default=Path("artifacts/results/e1_e12/aws_evaluation_received")
    )
    p.add_argument(
        "--recover-partial",
        action="store_true",
        help="Preserve a previous partial measured folder under a unique backup; "
        "install only after verified fresh extraction",
    )
    args = p.parse_args()
    if not args.job_file.is_file():
        raise FileNotFoundError(f"No recorded AWS evaluation submission: {args.job_file}")
    job = json.loads(args.job_file.read_text())
    import boto3

    session = boto3.Session(region_name=job["region"])
    sm = session.client("sagemaker")
    detail = sm.describe_training_job(TrainingJobName=job["job_name"])
    if detail["TrainingJobStatus"] != "Completed":
        raise RuntimeError(
            f"Evaluation not completed: {detail['TrainingJobStatus']}, "
            f"reason={detail.get('FailureReason')}"
        )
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
            parsed.netloc, parsed.path.lstrip("/"), str(archive_path)
        )
    extracted = args.output / "measured"
    # The first downloader could leave a nonempty partial 'measured' tree.
    # A recover operation keeps its exact bytes in a unique sibling folder,
    # but only after the new extraction has passed all research checks.
    with tempfile.TemporaryDirectory(prefix=".measured-extract-", dir=args.output) as tmp:
        staging = Path(tmp) / "staging"
        extraction_stats = extract_evaluation_archive(archive_path, staging)
        meta = verify_measured_results(staging, job["fingerprint_sha256"])
        backup = publish_verified_extraction(
            staging, extracted, recover_partial=args.recover_partial
        )

    write_json(
        args.output / "RECEIPT.json",
        {
            "sagemaker_job": job["job_name"],
            "training_job_status": "Completed",
            "model_archive_s3": uri,
            "model_archive_sha256": sha256(archive_path),
            "input_fingerprint_sha256": meta["input_fingerprint_sha256"],
            "verified_phases": list(REQUIRED),
            "extraction": extraction_stats,
            "previous_partial_extraction_backup": str(backup) if backup else None,
            "original_aws_execution_paths_preserved": True,
            "clinical_data_should_not_be_committed_to_public_git": True,
        },
    )
    print("RETRIEVED VERIFIED FULL AWS EVALUATION", job["job_name"])
    print("Research output:", extracted)
    if backup is not None:
        print("PRESERVED PREVIOUS PARTIAL EXTRACTION:", backup)
    print("Artifact SHA256:", sha256(archive_path))


if __name__ == "__main__":
    main()
