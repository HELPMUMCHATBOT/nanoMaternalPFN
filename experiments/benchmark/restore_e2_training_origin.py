#!/usr/bin/env python3
"""Restore ONLY the authentic E2_reference model from its completed AWS training job.

The 2026-11-16 audit established that:
  * Original completed training model: ae3e99908c9f... (best step 3750).
  * Prior mismatched model:          e63a70c7bea3... (step 1500).
  * Additional local variant:        5d3408708a0a... (step 1750).

A third local variant was observed after the earlier dry-run. The operator
must explicitly supply its audited SHA via --expected-local-sha; the exact
local bytes are backed up before the authoritative model is restored.
  * Eight frozen clinical datasets and 59 other staging files are unchanged.

Default mode is read-only. Explicit --apply takes an immutable backup of the
stale file, atomically replaces only the local E2_reference/best.inference.pt,
checks the entire 11-model matrix, and requires the EXACT original 60-file
evaluation fingerprint. On failure, the backed-up model is restored.

No AWS files, private clinical datasets, or model training jobs are altered.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from .audit_e2_training_origin import DEFAULT_JOB, check_archive
from .checkpoint_integrity import validate_full_matrix
from .submit_aws_full_evaluation import verified_inputs

REPO = Path(__file__).resolve().parents[2]
REL_MODEL = Path("artifacts/results/e1_e12/training/E2_reference/best.inference.pt")
REL_TRAINING = Path("artifacts/results/e1_e12/training")
BACKUPS = Path("artifacts/results/e1_e12/provenance_backups/E2_reference")
ORIGINAL_SHA = "ae3e99908c9f9e0ec1fe6dff217780809b4e9d2ac5c22578785da92bde906088"
STALE_SHA = "e63a70c7bea330aa214630f3edcc2b2525164a8fed7dcfc9d7bc868de40f9f93"
ORIGINAL_INPUT_FINGERPRINT = "5fbccbefb2861a6c347f0898a2ae7cd074088820dabc46d745901d0fb6e3cba2"


def digest_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fd:
        for piece in iter(lambda: fd.read(1024 * 1024), b""):
            h.update(piece)
    return h.hexdigest()


def atomic_write_bytes(destination: Path, content: bytes) -> None:
    """Replace a single model file atomically on the same filesystem."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".e2-restore-", suffix=".tmp", dir=str(destination.parent))
    try:
        with os.fdopen(fd, "wb") as fp:
            fp.write(content)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(name, destination)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def restore_local(
    target: Path,
    backup_dir: Path,
    original: bytes,
    *,
    apply: bool = False,
    expected_original: str = ORIGINAL_SHA,
    expected_stale: str = STALE_SHA,
) -> dict:
    """Explicit, non-destructive replacement of one known stale model file.

    A source with a different SHA and a local file with an unexpected SHA both
    cause a hard refusal. The immutable backup is never overwritten.
    """
    original_sha = digest_bytes(original)
    if original_sha != expected_original:
        raise RuntimeError("Original SageMaker model checksum does not match authoritative SHA256")
    if not target.is_file() or target.is_symlink():
        raise RuntimeError("Local E2 reference model missing or symlinked; refusing restoration")
    # Capture exactly the inspected bytes. Never create a backup from a later
    # potentially changed file version.
    before = target.stat()
    local_bytes = target.read_bytes()
    after = target.stat()
    if (before.st_mtime_ns, before.st_size, before.st_ino) != (
        after.st_mtime_ns,
        after.st_size,
        after.st_ino,
    ):
        raise RuntimeError("Local E2 model changed during read; stop writers and retry")
    local_sha = digest_bytes(local_bytes)
    if local_sha == original_sha:
        return {"status": "already_authentic", "local_sha256": local_sha}
    if len(expected_stale) != 64 or any(c not in "0123456789abcdef" for c in expected_stale):
        raise RuntimeError("Expected local checkpoint SHA must be 64 lowercase hex characters")
    if local_sha != expected_stale:
        raise RuntimeError(f"Unexpected local E2 reference SHA256: {local_sha}; refusing overwrite")
    backup = backup_dir / f"best.inference.{local_sha}.pt"
    result = {
        "status": "would_restore",
        "local_sha256": local_sha,
        "authentic_sha256": original_sha,
        "backup_path": str(backup),
    }
    if not apply:
        return result
    backup_dir.mkdir(parents=True, exist_ok=True)
    if backup.is_symlink():
        raise RuntimeError("E2 backup is a symlink; refusing restoration")
    if backup.exists():
        if digest_file(backup) != local_sha:
            raise RuntimeError("Existing E2 backup path has conflicting bytes")
    else:
        atomic_write_bytes(backup, local_bytes)
        if digest_file(backup) != local_sha:
            raise RuntimeError("E2 backup verification failed")
    # Best-effort concurrency check: stop any process syncing or writing
    # checkpoints before invoking this command.
    if target.is_symlink() or digest_file(target) != local_sha:
        raise RuntimeError(
            "Local E2 checkpoint changed since snapshot; backup preserved; refusing overwrite"
        )
    atomic_write_bytes(target, original)
    if digest_file(target) != original_sha:
        atomic_write_bytes(target, backup.read_bytes())
        raise RuntimeError("Restored E2 model checksum verification failed; rolled back")
    result["status"] = "restored_pending_full_matrix_audit"
    return result


def source_from_training_job(*, region: str, job_name: str) -> tuple[bytes, dict]:
    import boto3

    session = boto3.Session(region_name=region)
    sm = session.client("sagemaker")
    job = sm.describe_training_job(TrainingJobName=job_name)
    if job["TrainingJobStatus"] != "Completed":
        raise RuntimeError("Original training job has not completed")
    url = urlparse(job["ModelArtifacts"]["S3ModelArtifacts"])
    if url.scheme != "s3" or not url.netloc or not url.path.endswith("/model.tar.gz"):
        raise RuntimeError("Original SageMaker model archive location invalid")
    with tempfile.TemporaryDirectory(prefix="nmpfn-authentic-e2-") as temp:
        tarball = Path(temp) / "model.tar.gz"
        session.client("s3").download_file(url.netloc, url.path.lstrip("/"), str(tarball))
        original_report = check_archive(tarball)
        if not original_report["checkpoint_integrity"]["valid"]:
            raise RuntimeError("Authoritative training artifact failed checkpoint integrity")
        if original_report["original_training_model_sha256"] != ORIGINAL_SHA:
            raise RuntimeError(
                "Original SageMaker training job does not contain expected E2 checkpoint"
            )
        with tarfile.open(tarball, "r:gz") as archive:
            member = archive.getmember("E2_reference/best.inference.pt")
            if not member.isfile() or member.size > 20_000_000:
                raise RuntimeError("Unexpected original E2 model entry")
            source = archive.extractfile(member)
            if source is None:
                raise RuntimeError("Cannot read original model entry")
            model = source.read()
        if digest_bytes(model) != ORIGINAL_SHA:
            raise RuntimeError("Original training archive contents changed between reads")
        return model, {
            "origin_job": job_name,
            "origin_artifact": job["ModelArtifacts"]["S3ModelArtifacts"],
            **original_report,
        }


def input_fingerprint(repo: Path) -> tuple[str, int]:
    files = verified_inputs(repo)
    checksums = {key: digest_file(path) for key, path in sorted(files.items())}
    return (hashlib.sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest(), len(files))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--apply", action="store_true", help="Explicitly restore one backed-up E2 model")
    p.add_argument(
        "--expected-local-sha",
        default=STALE_SHA,
        help=(
            "Exact SHA256 from read-only audit of local checkpoint; refuses any other local version"
        ),
    )
    p.add_argument("--job-name", default=DEFAULT_JOB)
    p.add_argument("--region", default="us-east-1")
    args = p.parse_args()
    if args.job_name != DEFAULT_JOB:
        raise RuntimeError("Refusing to use a different origin training job")
    target = REPO / REL_MODEL
    backup_dir = REPO / BACKUPS
    model, source = source_from_training_job(region=args.region, job_name=args.job_name)
    # Both CONFIG.json and COMPLETE.json stay unchanged, which is correct:
    # the authoritative model matches their completed synthetic training run.
    result = restore_local(
        target, backup_dir, model, apply=args.apply, expected_stale=args.expected_local_sha
    )
    if not args.apply and result["status"] == "would_restore":
        print(json.dumps({"mode": "DRY_RUN", **result, "origin_job": DEFAULT_JOB}, indent=2))
        print(
            "To restore after review: repeat with --apply and "
            "the same --expected-local-sha; no data was changed."
        )
        return
    try:
        complete_matrix = validate_full_matrix(REPO / REL_TRAINING)
        fingerprint, nfiles = input_fingerprint(REPO)
        if fingerprint != ORIGINAL_INPUT_FINGERPRINT or nfiles != 60:
            raise RuntimeError(f"Unexpected 60-file post-restoration fingerprint: {fingerprint}")
    except Exception:
        if result["status"] == "restored_pending_full_matrix_audit":
            backup = Path(result["backup_path"])
            atomic_write_bytes(target, backup.read_bytes())
            print(
                "RESTORATION ROLLED BACK: full-matrix integrity or frozen-input fingerprint failed",
                flush=True,
            )
        raise
    result.update(
        {
            "status": "authentic_and_fingerprint_verified",
            "origin_job": DEFAULT_JOB,
            "original_training_sha256": source["original_training_model_sha256"],
            "all_controlled_models_verified": len(complete_matrix),
            "staged_file_count": nfiles,
            "input_fingerprint_sha256": fingerprint,
            "local_only": True,
        }
    )
    print(json.dumps(result, indent=2))
    print("E2 reference checkpoint is authentic; no SageMaker job was submitted.", flush=True)


if __name__ == "__main__":
    main()
