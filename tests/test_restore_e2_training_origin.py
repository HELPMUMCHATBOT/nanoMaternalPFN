"""Software fixtures for conservative E2 recovery, with no AWS or clinical data."""

from pathlib import Path

import pytest

from scripts.experiments.restore_e2_training_origin import (
    digest_file,
    restore_local,
)


def test_default_restoration_dry_run_preserves_stale_model(tmp_path):
    src, target = b"valid-training-fixture", tmp_path / "model.pt"
    target.write_bytes(b"stale-training-fixture")
    from hashlib import sha256

    old = sha256(target.read_bytes()).hexdigest()
    original = sha256(src).hexdigest()
    report = restore_local(
        target,
        tmp_path / "backups",
        src,
        apply=False,
        expected_stale=old,
        expected_original=original,
    )
    assert report["status"] == "would_restore"
    assert target.read_bytes() == b"stale-training-fixture"
    assert not (tmp_path / "backups").exists()


def test_restoration_preserves_exact_stale_bytes(tmp_path):
    from hashlib import sha256

    src, stale = b"valid-training-fixture", b"stale-training-fixture"
    target = tmp_path / "model.pt"
    target.write_bytes(stale)
    old = sha256(stale).hexdigest()
    original = sha256(src).hexdigest()
    backup = tmp_path / "backups"
    result = restore_local(
        target, backup, src, apply=True, expected_stale=old, expected_original=original
    )
    assert target.read_bytes() == src
    assert Path(result["backup_path"]).read_bytes() == stale
    assert digest_file(target) == original
    again = restore_local(
        target, backup, src, apply=True, expected_stale=old, expected_original=original
    )
    assert again["status"] == "already_authentic"


def test_unexpected_local_hash_fails_without_touching_file(tmp_path):
    target = tmp_path / "model.pt"
    target.write_bytes(b"unexpected-version")
    with pytest.raises(RuntimeError, match="Unexpected local E2"):
        restore_local(
            target,
            tmp_path / "backups",
            b"authentic",
            apply=True,
            expected_original=__import__("hashlib").sha256(b"authentic").hexdigest(),
            expected_stale=__import__("hashlib").sha256(b"stale").hexdigest(),
        )
    assert target.read_bytes() == b"unexpected-version"
    assert not (tmp_path / "backups").exists()


def test_third_audited_version_requires_exact_sha_and_is_preserved(tmp_path):
    from hashlib import sha256

    original, third = b"verified-sagemaker-test-bytes", b"unexpected-third-model-bytes"
    path = tmp_path / "best.inference.pt"
    path.write_bytes(third)
    third_sha = sha256(third).hexdigest()
    original_sha = sha256(original).hexdigest()
    backup_dir = tmp_path / "immutable_backups"

    with pytest.raises(RuntimeError, match="Unexpected local E2"):
        restore_local(
            path,
            backup_dir,
            original,
            apply=True,
            expected_original=original_sha,
            expected_stale=sha256(b"old-second-version").hexdigest(),
        )
    assert path.read_bytes() == third
    assert not backup_dir.exists()

    dry = restore_local(
        path,
        backup_dir,
        original,
        apply=False,
        expected_original=original_sha,
        expected_stale=third_sha,
    )
    assert dry["status"] == "would_restore"
    assert not backup_dir.exists()

    applied = restore_local(
        path,
        backup_dir,
        original,
        apply=True,
        expected_original=original_sha,
        expected_stale=third_sha,
    )
    assert applied["status"] == "restored_pending_full_matrix_audit"
    assert path.read_bytes() == original
    assert Path(applied["backup_path"]).read_bytes() == third
