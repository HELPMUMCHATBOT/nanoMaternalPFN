"""Synthetic fixtures for safe, retryable retrospective AWS artifact extraction.

No clinical data and no AWS credentials are required.
"""
import io
import json
import tarfile

import pytest

from scripts.experiments.download_aws_full_evaluation import (
    extract_evaluation_archive, verify_measured_results, REQUIRED
)


def archive_fixture(path, entries):
    with tarfile.open(path, "w:gz") as archive:
        for name, kind, data in entries:
            info = tarfile.TarInfo(name)
            if kind == "dir":
                info.type = tarfile.DIRTYPE
                info.size = 0
                archive.addfile(info)
            elif kind == "file":
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
            elif kind == "symlink":
                info.type = tarfile.SYMTYPE
                info.linkname = "../outside"
                archive.addfile(info)
            elif kind == "hardlink":
                info.type = tarfile.LNKTYPE
                info.linkname = "../outside"
                archive.addfile(info)
            else:
                raise AssertionError(kind)


def test_root_and_normal_directory_members_are_accepted(tmp_path):
    archive = tmp_path / "model.tar.gz"
    archive_fixture(archive, [
        (".", "dir", None),
        ("E2", "dir", None),
        ("E2/conditions", "dir", None),
        ("E2/conditions/summary.json", "file", b'{"verified":true}'),
        ("VERIFIED_EVIDENCE_SUMMARY.json", "file",
         json.dumps({"observed_evidence_status": {
             p: {"status": "measured_verified"} for p in REQUIRED
         }}).encode()),
        ("AWS_EVALUATION_PROVENANCE.json", "file",
         json.dumps({"completed": True, "input_fingerprint_sha256": "fixture-hash",
                     "verified_experiments": list(REQUIRED)}).encode())
    ])
    staging = tmp_path / "staging"
    stats = extract_evaluation_archive(archive, staging)
    assert (staging / "E2/conditions/summary.json").read_bytes() == b'{"verified":true}'
    assert stats["regular_files_extracted"] == 3
    assert stats["explicit_directories_extracted"] == 2
    assert verify_measured_results(staging, "fixture-hash")["completed"] is True


@pytest.mark.parametrize("name,kind", [
    ("../escape", "file"),
    ("/absolute.txt", "file"),
    ("E2/../../escape", "file"),
    ("E2//doubled.txt", "file"),
    ("E2/./dotted.txt", "file"),
    ("E2/badlink", "symlink"),
    ("E2/badlink", "hardlink"),
])
def test_unsafe_entries_rejected(tmp_path, name, kind):
    archive = tmp_path / "bad.tar.gz"
    archive_fixture(archive, [(name, kind, b"bad")])
    with pytest.raises(RuntimeError, match="Unsafe"):
        extract_evaluation_archive(archive, tmp_path / "result")
    assert not (tmp_path / "escape").exists()


def test_duplicate_file_rejected(tmp_path):
    archive = tmp_path / "duplicate.tar.gz"
    archive_fixture(archive, [
        ("E2/out.json", "file", b"first"),
        ("E2/out.json", "file", b"replacement")
    ])
    with pytest.raises(RuntimeError, match="Duplicate"):
        extract_evaluation_archive(archive, tmp_path / "result")


def test_extraction_never_reuses_existing_destination(tmp_path):
    archive = tmp_path / "model.tar.gz"
    archive_fixture(archive, [("E2/a", "file", b"value")])
    output = tmp_path / "result"
    output.mkdir()
    (output / "existing").write_text("do not modify")
    with pytest.raises(RuntimeError, match="existing directory"):
        extract_evaluation_archive(archive, output)
    assert (output / "existing").read_text() == "do not modify"


def test_incomplete_verification_rejected(tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "VERIFIED_EVIDENCE_SUMMARY.json").write_text(
        json.dumps({"observed_evidence_status": {
            "E2": {"status": "measured_verified"}}}))
    (staging / "AWS_EVALUATION_PROVENANCE.json").write_text(
        json.dumps({"completed": True, "input_fingerprint_sha256": "fixture-hash",
                    "verified_experiments": list(REQUIRED)}))
    with pytest.raises(RuntimeError, match="does not verify retrospective phases"):
        verify_measured_results(staging, "fixture-hash")


def test_different_fingerprint_rejected(tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "VERIFIED_EVIDENCE_SUMMARY.json").write_text(
        json.dumps({"observed_evidence_status": {
            p: {"status": "measured_verified"} for p in REQUIRED
        }}))
    (staging / "AWS_EVALUATION_PROVENANCE.json").write_text(
        json.dumps({"completed": True, "input_fingerprint_sha256": "wrong",
                    "verified_experiments": list(REQUIRED)}))
    with pytest.raises(RuntimeError, match="fingerprint"):
        verify_measured_results(staging, "expected")
