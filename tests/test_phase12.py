"""Phase 1/2 unit tests; synthetic fixtures are never clinical evidence."""

import numpy as np
import pandas as pd
import pytest
import torch

from nanomaternalpfn.data.open_sources import SOURCES, _birthwt, _gestation_weeks
from nanomaternalpfn.priors.hdf5_replay import HDF5TaskReplay, create_replay
from nanomaternalpfn.train_replay import train_replay


def test_variable_replay_resume_and_class_masks(tmp_path):
    path = tmp_path / "prior.h5"
    first = create_replay(
        path,
        num_tables=12,
        seed=9,
        min_rows=33,
        max_rows=65,
        min_features=5,
        max_features=10,
        limit=5,
    )
    assert first["completed"] == 5 and not first["fully_generated"]
    with pytest.raises(ValueError, match="Partial"):
        HDF5TaskReplay(path)
    done = create_replay(
        path, num_tables=12, seed=9, min_rows=33, max_rows=65, min_features=5, max_features=10
    )
    assert done["fully_generated"] and len(done["sha256"]) == 64
    with HDF5TaskReplay(path) as replay:
        x, y, n_ctx, c = replay.sample_batch(
            np.random.default_rng(2), batch_size=2, context_budgets=(16, 32), query_rows=4
        )
        assert x.shape[0] == 2 and x.shape[1] == n_ctx + 4 and x.shape[2] >= 5
        assert int(y.max()) < c
        assert len(replay) == 12


def test_training_resume_and_safe_inference_checkpoint(tmp_path):
    torch.set_num_threads(1)
    replay = tmp_path / "prior.h5"
    create_replay(
        replay, num_tables=20, seed=13, min_rows=24, max_rows=40, min_features=5, max_features=8
    )
    out = tmp_path / "model.pt"
    first = train_replay(replay, out, steps=1, batch_size=2, max_context=16, seed=15, save_every=1)
    assert first["step"] == 1 and np.isfinite(first["loss_last"])
    result = train_replay(
        replay, out, steps=3, batch_size=2, max_context=16, seed=15, resume=True, save_every=1
    )
    assert result["step"] == 3 and np.isfinite(result["loss_last"])
    state = torch.load(out, map_location="cpu", weights_only=False)
    assert len(state["losses"]) == 3 and state["synthetic_only"]
    inference = torch.load(
        out.with_name(out.stem + ".inference.pt"), map_location="cpu", weights_only=True
    )
    assert inference["step"] == 3 and "state_dict" in inference


def test_prevent_post_outcome_birthweight_leakage(tmp_path):
    d = pd.DataFrame(
        {
            "rownames": [1, 2],
            "low": [0, 1],
            "age": [25, 19],
            "lwt": [124, 95],
            "race": [1, 2],
            "smoke": [0, 1],
            "ptl": [0, 2],
            "ht": [0, 1],
            "ui": [0, 1],
            "ftv": [2, 0],
            "bwt": [3000, 1450],
        }
    )
    path = tmp_path / "birthwt.csv"
    d.to_csv(path, index=False)
    x, y = _birthwt(path)
    assert not {"low", "bwt", "rownames"}.intersection(x)
    assert list(y) == [0, 1]


def test_physionet_gestation_and_governance():
    assert _gestation_weeks("12,3") == pytest.approx(12 + 3 / 7)
    assert np.isnan(_gestation_weeks(""))
    assert all("numom2b" not in n and "dhs" not in n for n in SOURCES)
    assert SOURCES["vat_gdm"].cohort == SOURCES["vat_delivery"].cohort
    assert SOURCES["pima_diabetes"].tier == "nonmaternal_control"


def test_missing_real_dataset_not_fabricated():
    from nanomaternalpfn.data.open_sources import get_open_task

    with pytest.raises(KeyError, match="Unavailable/unverified"):
        get_open_task("fake_maternal_cohort")


def test_unique_profile_context_sampling(tmp_path):
    import numpy as np

    from nanomaternalpfn.data.deduplicate import profile_groups
    from nanomaternalpfn.data.freeze_splits import freeze

    x = np.arange(300, dtype=float).reshape(75, 4)
    x = np.concatenate([x, x[:25], x[:25]], axis=0)
    y = np.arange(len(x)) % 2
    result = freeze(x, y, tmp_path / "unique.json", budgets=(16, 32, 64, 128), n_seeds=2)
    assert "128" not in result["context_draws"]
    for budget, draws in result["context_draws"].items():
        for draw in draws:
            assert len(set(profile_groups(x)[draw])) == int(budget)
    assert result["split_schema"] == "group_safe_unique_context_v2"


def test_effective_batch_accumulation_and_resume_contract(tmp_path):
    """Four tables/update with two microbatches, including checkpoint provenance."""
    torch.set_num_threads(1)
    prior = tmp_path / "accumulation.h5"
    create_replay(
        prior, num_tables=24, seed=61, min_rows=24, max_rows=40, min_features=5, max_features=8
    )
    output = tmp_path / "accumulated.pt"
    run = train_replay(
        prior,
        output,
        steps=1,
        batch_size=4,
        microbatch_size=2,
        max_context=16,
        seed=62,
        save_every=1,
    )
    assert run["effective_batch_size"] == 4
    assert run["microbatch_size"] == 2
    assert run["gradient_accumulation_steps"] == 2
    assert run["task_presentations"] == 4
    ckpt = torch.load(output, map_location="cpu", weights_only=False)
    assert ckpt["task_presentations"] == 4
    assert ckpt["gradient_accumulation_steps"] == 2
    run2 = train_replay(
        prior,
        output,
        steps=2,
        batch_size=4,
        microbatch_size=2,
        max_context=16,
        seed=62,
        save_every=1,
        resume=True,
    )
    assert run2["task_presentations"] == 8
    with pytest.raises(ValueError, match="microbatch_size"):
        train_replay(
            prior,
            output,
            steps=3,
            batch_size=4,
            microbatch_size=1,
            max_context=16,
            seed=62,
            resume=True,
        )
    with pytest.raises(ValueError, match="microbatch_size"):
        train_replay(
            prior, output, steps=1, batch_size=4, microbatch_size=3, max_context=16, seed=62
        )


def test_heldout_validation_history_best_checkpoint_and_resume(tmp_path):
    """Synthetic holdout is separate; validation runs every two optimizer steps."""
    torch.set_num_threads(1)
    train = tmp_path / "train.h5"
    heldout = tmp_path / "heldout.h5"
    create_replay(
        train, num_tables=24, seed=141, min_rows=24, max_rows=40, min_features=5, max_features=8
    )
    create_replay(
        heldout, num_tables=24, seed=142, min_rows=24, max_rows=40, min_features=5, max_features=8
    )
    ckpt = tmp_path / "model.pt"
    result = train_replay(
        train,
        ckpt,
        steps=2,
        batch_size=4,
        microbatch_size=2,
        max_context=16,
        seed=143,
        save_every=2,
        validation_path=heldout,
        validate_every=2,
        validation_batches_per_context=1,
        validation_batch_size=2,
    )
    assert result["task_presentations"] == 8
    assert len(result["validation_history"]) == 1
    assert result["validation_history"][0]["step"] == 2
    assert result["best_validation_step"] == 2
    assert np.isfinite(result["best_validation_loss"])
    assert ckpt.with_name("model.best.inference.pt").exists()
    assert ckpt.with_name("model.step00002.inference.pt").exists()
    result2 = train_replay(
        train,
        ckpt,
        steps=4,
        batch_size=4,
        microbatch_size=2,
        max_context=16,
        seed=143,
        save_every=2,
        validation_path=heldout,
        validate_every=2,
        validation_batches_per_context=1,
        validation_batch_size=2,
        resume=True,
    )
    assert [m["step"] for m in result2["validation_history"]] == [2, 4]
    assert len(result2["validation_history"]) == 2
    with pytest.raises(ValueError, match="validation archive"):
        train_replay(
            train,
            ckpt,
            steps=5,
            batch_size=4,
            microbatch_size=2,
            max_context=16,
            seed=143,
            resume=True,
        )
