"""Offline tests for the immutable AWS input-inventory comparison."""

import hashlib
import io
import json
import tarfile

from scripts.experiments.compare_aws_eval_inputs import (
    _verify_manifest,
    compare_maps,
    fetch_hash_map,
)


def test_compare_maps_reports_weights_not_frozen_clinical_changes():
    before = {
        "artifacts/manifests/a.npz": "aaa",
        "checkpoint_training/E2_reference/CONFIG.json": "bbb",
    }
    after = dict(before)
    after["checkpoint_training/E2_reference/CONFIG.json"] = "ccc"
    result = compare_maps(before, after)
    assert result["changed_file_count"] == 1
    assert result["same_frozen_clinical_inputs"] is True
    assert result["same_pretrained_and_controlled_inputs"] is False


def test_compare_maps_identifies_frozen_dataset_change():
    before = {"artifacts/manifests/a.npz": "aaa"}
    after = {"artifacts/manifests/a.npz": "bbb"}
    result = compare_maps(before, after)
    assert not result["same_frozen_clinical_inputs"]
    assert result["changes"][0]["kind"] == "FROZEN_CLINICAL_DATA_OR_MANIFEST"


def test_manifest_hash_validation():
    hashes = {"artifacts/manifests/a.json": "badcafe"}
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    assert (
        _verify_manifest({"file_sha256": hashes, "fingerprint_sha256": fingerprint}, fingerprint)
        == hashes
    )


def test_read_first_s3_tar_member_without_private_data():
    hashes = {"artifacts/manifests/test.npz": "test-checksum"}
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as tar:
        blob = json.dumps({"file_sha256": hashes, "fingerprint_sha256": fingerprint}).encode()
        info = tarfile.TarInfo("EVAL_INPUT_MANIFEST.json")
        info.size = len(blob)
        tar.addfile(info, io.BytesIO(blob))
        data_info = tarfile.TarInfo("artifacts/manifests/test.npz")
        data_info.size = 128
        tar.addfile(data_info, io.BytesIO(b"x" * 128))
    data = stream.getvalue()

    class FakeS3:
        def get_object(self, **kwargs):
            return {"Body": io.BytesIO(data)}

    assert fetch_hash_map(FakeS3(), "unused-test-bucket", fingerprint) == hashes
