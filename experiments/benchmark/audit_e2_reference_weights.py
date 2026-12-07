#!/usr/bin/env python3
"""Audit both versioned E2 reference checkpoints without altering S3 or local files.

The full evaluation fingerprints changed even though all frozen clinical
datasets and 59/60 files were identical. Compare trusted, model-only 1-2 MiB
checkpoint objects and synthetic-training metadata, rather than assuming
different .pt SHA256 values imply different learned weights.

No patients, manifests, predictions, or clinical source tables are retrieved.
Only aggregated tensor-comparison diagnostics are printed, never weight arrays.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

DEFAULT_PREFIX = "nanomaternalpfn/e1_e12_full/evaluation/checkpoints"
CASE = "training/E2_reference"
MODEL = "best.inference.pt"
METADATA = ("CONFIG.json", "COMPLETE.json")
MAX_MODEL_BYTES = 20_000_000


def validate_digest(digest: str) -> str:
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Expected 64-character lowercase SHA256")
    return digest


def remote_bytes(s3, bucket: str, prefix: str, fingerprint: str, name: str) -> bytes:
    fingerprint = validate_digest(fingerprint)
    if name not in (MODEL, *METADATA):
        raise ValueError("Unexpected remote checkpoint artifact")
    key = "/".join([prefix.strip("/"), fingerprint, CASE, name])
    response = s3.get_object(Bucket=bucket, Key=key)
    content = response["Body"].read(MAX_MODEL_BYTES + 1)
    if len(content) > MAX_MODEL_BYTES:
        raise ValueError("Checkpoint exceeds bounded audit read")
    return content


def audit_versions(
    before_model: bytes,
    after_model: bytes,
    before_expected: str | None = None,
    after_expected: str | None = None,
) -> dict:
    import torch

    before_sha = hashlib.sha256(before_model).hexdigest()
    after_sha = hashlib.sha256(after_model).hexdigest()
    if before_expected is not None and before_sha != validate_digest(before_expected):
        raise ValueError(f"Earlier E2 checkpoint SHA256 does not match provenance: {before_sha}")
    if after_expected is not None and after_sha != validate_digest(after_expected):
        raise ValueError(f"Later E2 checkpoint SHA256 does not match provenance: {after_sha}")

    old = torch.load(io.BytesIO(before_model), map_location="cpu", weights_only=True)
    new = torch.load(io.BytesIO(after_model), map_location="cpu", weights_only=True)
    for name, checkpoint in (("before", old), ("after", new)):
        if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("state_dict"), dict):
            raise ValueError(f"{name}: not an expected weights-only PFN model checkpoint")
    a, b = old["state_dict"], new["state_dict"]
    shared = set(a) & set(b)
    changed = []
    for key in sorted(shared):
        x, y = a[key], b[key]
        if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
            raise ValueError("Unexpected non-tensor model state item")
        if x.shape != y.shape or x.dtype != y.dtype or not torch.equal(x, y):
            changed.append(key)
    old_meta = {k: v for k, v in old.items() if k != "state_dict"}
    new_meta = {k: v for k, v in new.items() if k != "state_dict"}
    # These checkpoint metadata fields are JSON-compatible in the controlled
    # training writer. Comparing canonical JSON avoids tensor values in output.
    changed_meta = [
        k
        for k in sorted(set(old_meta) | set(new_meta))
        if json.dumps(old_meta.get(k), sort_keys=True, default=str)
        != json.dumps(new_meta.get(k), sort_keys=True, default=str)
    ]
    tensor_equal = not changed and set(a) == set(b)
    return {
        "before_model_sha256": before_sha,
        "after_model_sha256": after_sha,
        "same_model_file_bytes": before_sha == after_sha,
        "same_state_dict_tensors": tensor_equal,
        "before_tensor_count": len(a),
        "after_tensor_count": len(b),
        "different_tensor_count": len(changed) + len(set(a) ^ set(b)),
        "different_tensor_keys": changed + sorted(set(a) ^ set(b)),
        "different_checkpoint_metadata_keys": changed_meta,
        "before_best_step": old_meta.get("step"),
        "after_best_step": new_meta.get("step"),
        "before_validation_loss": old_meta.get("validation_loss"),
        "after_validation_loss": new_meta.get("validation_loss"),
        "interpretation": (
            (
                "Identical learned tensor values; investigate "
                "metadata/serialization and retain original provenance"
            )
            if tensor_equal
            else (
                "Different trained tensors: separate model variants; "
                "do not mix previous predictions with new weights"
            )
        ),
    }


def run_audit(
    s3, bucket: str, before: str, after: str, prefix: str, before_sha: str, after_sha: str
) -> dict:
    old = remote_bytes(s3, bucket, prefix, before, MODEL)
    new = remote_bytes(s3, bucket, prefix, after, MODEL)
    outcome = audit_versions(old, new, before_sha, after_sha)
    metadata = {}
    for name in METADATA:
        a = json.loads(remote_bytes(s3, bucket, prefix, before, name))
        b = json.loads(remote_bytes(s3, bucket, prefix, after, name))
        metadata[name] = {
            "identical": a == b,
            "different_keys": [key for key in sorted(set(a) | set(b)) if a.get(key) != b.get(key)],
        }
    outcome["synthetic_training_metadata"] = metadata
    return outcome


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bucket", required=True)
    p.add_argument("--before", required=True)
    p.add_argument("--after", required=True)
    p.add_argument("--before-sha", required=True)
    p.add_argument("--after-sha", required=True)
    p.add_argument("--region", default="us-east-1")
    p.add_argument("--prefix", default=DEFAULT_PREFIX)
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional local JSON report path; no model bytes are saved",
    )
    args = p.parse_args()
    import boto3

    s3 = boto3.Session(region_name=args.region).client("s3")
    result = run_audit(
        s3, args.bucket, args.before, args.after, args.prefix, args.before_sha, args.after_sha
    )
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("Read-only E2 checkpoint audit completed; no model or clinical data modified.")


if __name__ == "__main__":
    main()
