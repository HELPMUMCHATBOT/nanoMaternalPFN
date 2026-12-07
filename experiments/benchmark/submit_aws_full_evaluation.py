#!/usr/bin/env python3
"""Package frozen research evidence and submit ONE complete retrospective AWS evaluation.

No training is launched. Default is a no-charge local preflight; --submit
--confirm-billing are both required for a SageMaker evaluation job.
Source clinical records and prediction files stay in the user's private S3 bucket.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
from pathlib import Path

from .common import load_frozen, sha256, write_json
from .run_complete_study import TASKS, check_existing, trained_groups
from .training_matrix import make_matrix

REPO = Path(__file__).resolve().parents[2]
TRAINING = Path("artifacts/results/e1_e12/training")
MANIFESTS = Path("artifacts/manifests")
V1 = Path("artifacts/results/aws_full_pretrain")
V2 = Path("artifacts/results/aws_v2_pretrain")


def verified_inputs(repo: Path) -> dict:
    """Only expected, frozen sources/checkpoints; never upload the entire workspace."""
    manifest_dir, training_dir = repo / MANIFESTS, repo / TRAINING
    preflight = check_existing(manifest_dir, repo / V1, repo / V2)
    if not preflight["ready"]:
        raise RuntimeError(
            "Missing real frozen inputs or pretrained experts: " + repr(preflight["missing"])
        )
    groups, missing = trained_groups(training_dir, require_all=True)
    if missing or not all(groups[k] for k in ("E2", "E7", "E11")):
        raise RuntimeError("All controlled model checkpoints must be downloaded from AWS")
    files = {}
    for name in TASKS:
        manifest = manifest_dir / (name + ".json")
        load_frozen(
            manifest
        )  # freeze/overlap and hash verification, not a heuristic presence check
        for path in (manifest, manifest.with_suffix(".npz")):
            files[str(path.relative_to(repo))] = path
    for dirname in (V1, V2):
        for checkpoint in sorted((repo / dirname).glob("*.best.inference.pt")):
            files[str(checkpoint.relative_to(repo))] = checkpoint
    for case in make_matrix():
        folder = training_dir / case["id"]
        for filename in ("CONFIG.json", "COMPLETE.json", "best.inference.pt"):
            path = folder / filename
            if not path.is_file():
                raise RuntimeError(f"Missing controlled checkpoint evidence: {path}")
            files[str(Path("checkpoint_training") / case["id"] / filename)] = path
        if case["id"] == "E11_long_pretraining":
            for step in (5000, 10000, 20000):
                name = f"step{step}.inference.pt"
                path = folder / name
                if not path.is_file():
                    raise RuntimeError(f"Missing E11 long-run intermediate checkpoint: {path}")
                files[str(Path("checkpoint_training") / case["id"] / name)] = path
    return files


def stage_input_archive(repo: Path, dest: Path) -> dict:
    files = verified_inputs(repo)
    checksums = {name: sha256(path) for name, path in sorted(files.items())}
    fingerprint = hashlib.sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest()
    manifest = {
        "file_sha256": checksums,
        "fingerprint_sha256": fingerprint,
        "purpose": "frozen eight-task real retrospective evaluation",
        "not_external_validation": True,
        "not_prospective_clinical_data": True,
    }
    with tempfile.TemporaryDirectory(prefix="nmpfn-stage-") as tmp:
        path = Path(tmp) / "EVAL_INPUT_MANIFEST.json"
        write_json(path, manifest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(dest, "w:gz") as archive:
            archive.add(path, arcname=path.name, recursive=False)
            for name, source in sorted(files.items()):
                archive.add(source, arcname=name, recursive=False)
    return {
        "input_files": len(files),
        "input_fingerprint_sha256": fingerprint,
        "compressed_input_bytes": dest.stat().st_size,
    }


def stage_source(repo: Path, dest: Path) -> None:
    source = repo / "src/nanomaternalpfn"
    if not (source / "model.py").is_file():
        raise RuntimeError("Source code missing; run in nanoMaternalPFN repository")
    shutil.copytree(
        source, dest / "src/nanomaternalpfn", ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    for init in ("scripts/__init__.py", "scripts/experiments/__init__.py"):
        path = repo / init
        destination = dest / init
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    for path in sorted((repo / "scripts/experiments").glob("*.py")):
        if path.name == "__init__.py":
            continue
        relative = path.relative_to(repo)
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    (dest / "requirements.txt").write_text(
        "numpy>=1.26,<2\nscipy>=1.11,<2\npandas>=2,<3\nscikit-learn>=1.4,<2\n"
        "h5py>=3.9,<4\npsutil>=5.9\nxgboost>=2,<4\nlightgbm>=4,<5\n"
        "tabpfn==9.2.0\nonnx>=1.16\nonnxruntime>=1.18\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role-arn", default=os.environ.get("SAGEMAKER_ROLE_ARN"))
    parser.add_argument("--bucket", default=os.environ.get("SAGEMAKER_BUCKET"))
    parser.add_argument("--region", default=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"))
    parser.add_argument("--instance-type", default="ml.g5.2xlarge")
    parser.add_argument("--prefix", default="nanomaternalpfn/e1_e12_full/evaluation")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--confirm-billing", action="store_true")
    args = parser.parse_args()
    if Path.cwd().resolve() != REPO.resolve():
        raise SystemExit("Run from the nanoMaternalPFN repository root")
    files = verified_inputs(REPO)
    digest = hashlib.sha256(
        json.dumps(
            {key: sha256(value) for key, value in sorted(files.items())}, sort_keys=True
        ).encode()
    ).hexdigest()
    overview = {
        "ready": True,
        "frozen_tasks": len(TASKS),
        "controlled_training_models": len(make_matrix()),
        "input_file_count": len(files),
        "fingerprint_sha256": digest,
        "billable_job_requested": args.submit,
        "instance_type": args.instance_type,
        "region": args.region,
        "evaluation": ["E2", "E3", "E4", "E5", "E6", "E7", "E8", "E10", "E11"],
        "not_performed": ["E1 independent cohort", "E9 physical ARM", "E12 prospective study"],
    }
    print(json.dumps(overview, indent=2), flush=True)
    if not args.submit:
        print("DRY RUN. This command has not uploaded clinical records or launched AWS jobs.")
        return
    if not args.confirm_billing:
        raise SystemExit("AWS evaluation requires BOTH --submit and --confirm-billing")
    if not args.role_arn or not args.bucket:
        raise SystemExit("Set SAGEMAKER_ROLE_ARN and SAGEMAKER_BUCKET before submitting")
    import boto3
    from sagemaker.pytorch import PyTorch
    from sagemaker.session import Session

    session = boto3.Session(region_name=args.region)
    sm = session.client("sagemaker")
    s3 = session.client("s3")
    s3.head_bucket(Bucket=args.bucket)
    prefix = args.prefix.strip("/")
    # Prevent accidentally scheduling duplicate costly runs of the same frozen snapshot.
    existing = sm.list_training_jobs(
        NameContains="nmpfn-eval-", SortBy="CreationTime", SortOrder="Descending", MaxResults=100
    )
    for job in existing.get("TrainingJobSummaries", []):
        if job["TrainingJobStatus"] in ("InProgress", "Stopping"):
            raise RuntimeError("An evaluation job is already active: " + job["TrainingJobName"])
    with tempfile.TemporaryDirectory(prefix="nmpfn-eval-submit-") as tmp:
        root = Path(tmp)
        archive = root / "research.tar.gz"
        input_metadata = stage_input_archive(REPO, archive)
        source = root / "source"
        stage_source(REPO, source)
        key = f"{prefix}/inputs/{digest}/research.tar.gz"
        s3.upload_file(str(archive), args.bucket, key)
        print("UPLOADED VERIFIED PRIVATE EVALUATION INPUT", json.dumps(input_metadata), flush=True)
        estimator = PyTorch(
            entry_point="scripts/experiments/evaluate_sagemaker.py",
            source_dir=str(source),
            framework_version="2.5.1",
            py_version="py311",
            role=args.role_arn,
            instance_type=args.instance_type,
            instance_count=1,
            volume_size=150,
            max_run=172800,
            checkpoint_s3_uri=f"s3://{args.bucket}/{prefix}/checkpoints/{digest}/",
            checkpoint_local_path="/opt/ml/checkpoints",
            output_path=f"s3://{args.bucket}/{prefix}/outputs/",
            environment={"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"},
            sagemaker_session=Session(boto_session=session),
            disable_profiler=True,
        )
        import datetime as dt

        job_name = "nmpfn-eval-" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
        estimator.fit(
            {"research": f"s3://{args.bucket}/{key}"}, wait=False, logs=False, job_name=job_name
        )
        receipt = {
            "job_name": job_name,
            "region": args.region,
            "fingerprint_sha256": digest,
            "input_s3": f"s3://{args.bucket}/{key}",
            "checkpoint_s3_prefix": f"s3://{args.bucket}/{prefix}/checkpoints/{digest}/",
            "status": "submitted",
        }
        write_json(REPO / "artifacts/results/e1_e12/aws_full_evaluation_job.json", receipt)
        print("SUBMITTED BILLABLE AWS FULL EVALUATION", job_name, flush=True)
        print("SageMaker runs independently of this Mac after successful submission.", flush=True)


if __name__ == "__main__":
    main()
