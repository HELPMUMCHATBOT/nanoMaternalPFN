#!/usr/bin/env python3
"""Compare immutable AWS retrospective evaluation input manifests without datasets.

The SageMaker input tarball stores EVAL_INPUT_MANIFEST.json as its first member.
Read only a short S3 byte range, extract that JSON alone, and compare every
SHA256. This does not download or print patient records, predictions or weights.

Usage:
  python -m scripts.experiments.compare_aws_eval_inputs \
      --bucket YOUR_PRIVATE_BUCKET --before FIRST_HASH --after SECOND_HASH
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile

DEFAULT_PREFIX = "nanomaternalpfn/e1_e12_full/evaluation/inputs"


def _validate_fingerprint(value: str) -> str:
    if len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
        raise ValueError("Expected a 64-character lowercase SHA256 fingerprint")
    return value


def _verify_manifest(raw: dict, fingerprint: str) -> dict[str, str]:
    checksums = raw.get("file_sha256")
    if not isinstance(checksums, dict) or not checksums:
        raise ValueError("Research tarball lacks the file SHA256 map")
    if raw.get("fingerprint_sha256") != fingerprint:
        raise ValueError("Research input manifest fingerprint differs from requested S3 prefix")
    computed = hashlib.sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest()
    if computed != fingerprint:
        raise ValueError("Research input file SHA256 map does not match frozen fingerprint")
    return checksums


def fetch_hash_map(
    s3, bucket: str, fingerprint: str, prefix: str = DEFAULT_PREFIX
) -> dict[str, str]:
    fingerprint = _validate_fingerprint(fingerprint)
    key = f"{prefix.strip('/')}/{fingerprint}/research.tar.gz"
    # The manifest is written first; 64 KiB generally suffices. Increase the
    # range only if necessary; never download the entire research bundle.
    for nbytes in (65536, 262144, 1048576, 4194304):
        response = s3.get_object(Bucket=bucket, Key=key, Range=f"bytes=0-{nbytes - 1}")
        fragment = response["Body"].read()
        try:
            with tarfile.open(fileobj=io.BytesIO(fragment), mode="r|gz") as tar:
                first = next(iter(tar), None)
                if first is None or first.name != "EVAL_INPUT_MANIFEST.json" or not first.isfile():
                    raise ValueError("Research manifest is not the first archive member")
                if first.size > 1048576:
                    raise ValueError("Unusually large input manifest")
                source = tar.extractfile(first)
                if source is None:
                    raise ValueError("Cannot read research manifest")
                manifest = json.load(source)
                return _verify_manifest(manifest, fingerprint)
        except (EOFError, tarfile.ReadError) as exc:
            if nbytes == 4194304:
                raise RuntimeError(
                    "Could not read manifest from the first 4 MiB of the archive"
                ) from exc
    raise RuntimeError("Could not retrieve research manifest")


def classify(path: str) -> str:
    if path.startswith("artifacts/manifests/"):
        return "FROZEN_CLINICAL_DATA_OR_MANIFEST"
    if path.startswith("artifacts/results/aws_"):
        return "PRETRAINED_EXPERT_WEIGHT"
    if path.startswith("checkpoint_training/"):
        return "CONTROLLED_TRAINING_CHECKPOINT_OR_METADATA"
    return "OTHER"


def compare_maps(before: dict[str, str], after: dict[str, str]) -> dict:
    names = set(before) | set(after)
    changes = []
    for name in sorted(names):
        old, new = before.get(name), after.get(name)
        if old != new:
            changes.append(
                {
                    "path": name,
                    "kind": classify(name),
                    "state": "added" if old is None else ("removed" if new is None else "changed"),
                    "before_sha256": old,
                    "after_sha256": new,
                }
            )
    return {
        "before_file_count": len(before),
        "after_file_count": len(after),
        "unchanged_file_count": len(names) - len(changes),
        "changed_file_count": len(changes),
        "changes": changes,
        "same_frozen_clinical_inputs": all(
            row["kind"] != "FROZEN_CLINICAL_DATA_OR_MANIFEST" for row in changes
        ),
        "same_pretrained_and_controlled_inputs": all(
            row["kind"]
            not in ("PRETRAINED_EXPERT_WEIGHT", "CONTROLLED_TRAINING_CHECKPOINT_OR_METADATA")
            for row in changes
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--before", required=True, help="Earlier frozen input fingerprint")
    parser.add_argument("--after", required=True, help="Current frozen input fingerprint")
    parser.add_argument("--prefix", default=DEFAULT_PREFIX)
    parser.add_argument("--region", default="us-east-1")
    args = parser.parse_args()
    import boto3

    s3 = boto3.Session(region_name=args.region).client("s3")
    old = fetch_hash_map(s3, args.bucket, args.before, args.prefix)
    new = fetch_hash_map(s3, args.bucket, args.after, args.prefix)
    print(json.dumps(compare_maps(old, new), indent=2))
    print("Read-only audit completed; no research data was modified.")


if __name__ == "__main__":
    main()
