"""AWS evaluation staging contracts (synthetic test bytes, never clinical results)."""

import hashlib
import json
import tarfile
from pathlib import Path

import pytest

from scripts.experiments.common import sha256, write_json
from scripts.experiments.evaluate_sagemaker import extract_verified
from scripts.experiments.submit_aws_full_evaluation import stage_source


def build_archive(path, content):
    temp = path.parent / "source.txt"
    temp.write_bytes(content)
    manifest = path.parent / "EVAL_INPUT_MANIFEST.json"
    digests = {"frozen/example.txt": sha256(temp)}
    fingerprint = hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()
    write_json(manifest, {"file_sha256": digests, "fingerprint_sha256": fingerprint})
    with tarfile.open(path, "w:gz") as archive:
        archive.add(manifest, arcname="EVAL_INPUT_MANIFEST.json")
        archive.add(temp, arcname="frozen/example.txt")
    return fingerprint


def test_extract_verified_research_archive(tmp_path):
    archive = tmp_path / "fixture.tar.gz"
    fingerprint = build_archive(archive, b"test-only bytes")
    out = tmp_path / "recovered"
    report = extract_verified(archive, out)
    assert report["fingerprint_sha256"] == fingerprint
    assert (out / "frozen/example.txt").read_bytes() == b"test-only bytes"


def test_frozen_archive_does_not_allow_unsafe_entries(tmp_path):
    archive = tmp_path / "unsafe.tar.gz"
    test = tmp_path / "text"
    test.write_text("test-only")
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(test, arcname="../outside.txt")
    with pytest.raises(RuntimeError, match="Unsafe research archive"):
        extract_verified(archive, tmp_path / "output")


def test_staged_code_contains_evaluator(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    dest = tmp_path / "source"
    stage_source(repo, dest)
    assert (dest / "scripts/experiments/evaluate_sagemaker.py").is_file()
    assert (dest / "src/nanomaternalpfn/model.py").is_file()
    requirements = (dest / "requirements.txt").read_text()
    assert "onnxruntime" in requirements and "tabpfn==9.2.0" in requirements
