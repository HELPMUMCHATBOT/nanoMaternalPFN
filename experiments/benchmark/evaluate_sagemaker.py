#!/usr/bin/env python3
"""SageMaker entrypoint for the complete retrospective E2-E11 evaluation.

Works only with the exact frozen inputs staged by submit_aws_full_evaluation.
E1 independent external validation, E9 physical-device results, and E12
prospective clinical study are deliberately not claimed or synthesized.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(CODE_ROOT / "src"))
from scripts.experiments.common import sha256, write_json  # noqa: E402

REQUIRED_VERIFIED = ("E2", "E3", "E4", "E5", "E6", "E7", "E8", "E10", "E11")


def extract_verified(archive_path: Path, destination: Path) -> dict:
    """Reject links/path traversal and verify every exact staged input digest."""
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive:
            relative = Path(member.name)
            if (
                not member.isfile()
                or relative.is_absolute()
                or ".." in relative.parts
                or member.size > 5_000_000_000
            ):
                raise RuntimeError(f"Unsafe research archive entry: {member.name}")
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            if source is None:
                raise RuntimeError(f"Missing archive member bytes: {member.name}")
            with target.open("wb") as out:
                shutil.copyfileobj(source, out)
    marker = destination / "EVAL_INPUT_MANIFEST.json"
    if not marker.is_file():
        raise RuntimeError("Staged research inputs lack provenance manifest")
    report = json.loads(marker.read_text())
    expected = report.get("file_sha256", {})
    if not expected:
        raise RuntimeError("Empty research input manifest")
    for filename, digest in expected.items():
        rel = Path(filename)
        if rel.is_absolute() or ".." in rel.parts:
            raise RuntimeError("Unsafe path in research manifest")
        actual = destination / rel
        if not actual.is_file() or sha256(actual) != digest:
            raise RuntimeError(f"Research input SHA256 mismatch: {filename}")
    return report


def populate_checkpoint_tree(staged: Path, checkpoints: Path) -> None:
    """Preserve SageMaker-resumed output; refuse conflicting checkpoint bytes."""
    source = staged / "checkpoint_training"
    if not source.is_dir():
        raise RuntimeError("No controlled model checkpoint inputs")
    for artifact in sorted(source.rglob("*")):
        if not artifact.is_file():
            continue
        target = checkpoints / "training" / artifact.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if sha256(target) != sha256(artifact):
                raise RuntimeError(f"Conflicting resumed checkpoint: {target}")
        else:
            shutil.copy2(artifact, target)


def main() -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Evaluation job requested A10G CUDA; no actual CUDA device available")
    channel = Path(os.environ.get("SM_CHANNEL_RESEARCH", "/opt/ml/input/data/research"))
    archives = sorted(channel.glob("*.tar.gz"))
    if len(archives) != 1:
        raise RuntimeError(f"Expected exactly one immutable research input archive in {channel}")
    workspace = Path("/opt/ml/research_workspace")
    if workspace.exists():
        raise RuntimeError("Refusing nonempty research workspace")
    input_meta = extract_verified(archives[0], workspace)
    ckpt_dir = Path(os.environ.get("SM_CHECKPOINT_DIR", "/opt/ml/checkpoints"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    populate_checkpoint_tree(workspace, ckpt_dir)
    output_link = workspace / "artifacts/results/e1_e12"
    output_link.parent.mkdir(parents=True, exist_ok=True)
    if output_link.exists() or output_link.is_symlink():
        raise RuntimeError("Unexpected pre-existing evaluation output path")
    output_link.symlink_to(ckpt_dir, target_is_directory=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(CODE_ROOT / "src"), str(CODE_ROOT), env.get("PYTHONPATH", "")]
    )
    env["NMPFN_EVAL_DEVICE"] = "cuda"
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    # Keep the GPU-enabled xgboost wheel for existing E3 results.
    # Use a verified matching-version official CPU-only wheel solely for
    # E4's isolated xgboost subprocess, where CUDA visibility is disabled.
    from scripts.experiments.cpu_xgboost import prepare_cpu_overlay

    overlay = Path("/opt/ml/e4_cpu_xgboost")
    cpu_build = prepare_cpu_overlay(overlay)
    env["NMPFN_CPU_XGBOOST_OVERLAY"] = str(overlay)
    write_json(ckpt_dir / "E4_CPU_XGBOOST_RUNTIME.json", cpu_build)
    # Fail before the long retrospective sweep if the exact isolated CPU
    # benchmark path cannot fit XGBoost on the frozen, hash-checked context.
    # This uses the study's real frozen data, not fabricated clinical records.
    cpu_env = env.copy()
    cpu_env["CUDA_VISIBLE_DEVICES"] = ""
    cpu_env["NMPFN_EVAL_DEVICE"] = "cpu"
    cpu_env["OMP_NUM_THREADS"] = "1"
    cpu_env["MKL_NUM_THREADS"] = "1"
    from scripts.experiments.cpu_xgboost import cpu_overlay_env

    cpu_env = cpu_overlay_env(cpu_env, overlay)
    cpu_probe = [
        sys.executable,
        "-m",
        "scripts.experiments.profile_matched",
        "--manifest",
        "artifacts/manifests/uci_maternal_risk.json",
        "--context",
        "16",
        "--method",
        "xgboost",
        "--warmup",
        "1",
        "--repeats",
        "10",
        "--out",
        "artifacts/results/e1_e12/E4_preflight_xgboost.json",
    ]
    print("VERIFY REAL FROZEN XGBOOST CPU BENCHMARK FIRST", flush=True)
    subprocess.run(cpu_probe, check=True, cwd=workspace, env=cpu_env)
    print("PASS: real frozen XGBoost CPU benchmark", flush=True)
    cmd = [
        sys.executable,
        "-m",
        "scripts.experiments.run_complete_study",
        "--phase",
        "evaluate",
        "--require-controlled",
        "--quantize",
        "--n-search",
        "8",
        "--patient-bootstraps",
        "2000",
        "--profile-repeats",
        "100",
    ]
    print("START FULL RETROSPECTIVE AWS EVALUATION", flush=True)
    subprocess.run(cmd, check=True, cwd=workspace, env=env)

    summary_file = ckpt_dir / "VERIFIED_EVIDENCE_SUMMARY.json"
    if not summary_file.is_file():
        raise RuntimeError("Missing completed measured evidence summary")
    summary = json.loads(summary_file.read_text())
    status = summary.get("observed_evidence_status", {})
    missing = [
        phase
        for phase in REQUIRED_VERIFIED
        if status.get(phase, {}).get("status") != "measured_verified"
    ]
    if missing:
        raise RuntimeError("Missing verified full experiment phases: " + ", ".join(missing))
    write_json(
        ckpt_dir / "AWS_EVALUATION_PROVENANCE.json",
        {
            "completed": True,
            "input_fingerprint_sha256": input_meta["fingerprint_sha256"],
            "input_file_sha256": input_meta["file_sha256"],
            "gpu_available": True,
            "gpu_name": torch.cuda.get_device_name(0),
            "cpu_profile_claim": "E4 isolated x86 SageMaker CPU benchmark only",
            "not_claimed": [
                "E1 independent external validation",
                "E9 physical ARM/Android deployment",
                "E12 prospective clinical outcome study",
            ],
            "verified_experiments": list(REQUIRED_VERIFIED),
        },
    )
    model_dir = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    model_dir.mkdir(parents=True, exist_ok=True)
    # SageMaker compresses /opt/ml/model after success. The checkpoint directory
    # is also mirrored to the private S3 checkpoint prefix during long jobs.
    for child in sorted(ckpt_dir.iterdir()):
        dest = model_dir / child.name
        if child.is_dir():
            shutil.copytree(child, dest, symlinks=False)
        elif child.is_file():
            shutil.copy2(child, dest)
    print("FULL AWS EVALUATION VERIFIED: " + ", ".join(REQUIRED_VERIFIED), flush=True)


if __name__ == "__main__":
    main()
