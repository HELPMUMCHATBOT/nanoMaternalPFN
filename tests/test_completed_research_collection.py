"""No-AWS regression checks for complete C1-C6 artifact collection."""
import ast
import importlib.util
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def test_collector_compiles_without_aws():
    path=ROOT/"scripts"/"29_collect_completed_c1_c6.py"
    assert path.exists()
    compile(path.read_text(),str(path),"exec")


def test_provenance_requirements_are_explicit():
    path=ROOT/"scripts"/"29_collect_completed_c1_c6.py"
    text=path.read_text()
    for required in (
        "measured_synthetic_training.json","distillation_measured.json",
        "common_probe_ranking.json","real_data_all_draws.csv",
        "all_stages_complete","cluster_bootstrap_ci_lower_95",
        "training_trajectory_id",
    ):
        assert required in text


def test_collector_import_and_s3_split():
    path=ROOT/"scripts"/"29_collect_completed_c1_c6.py"
    spec=importlib.util.spec_from_file_location("measured_collector",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.split_s3("s3://a-bucket/a/path/model.tar.gz")==(
        "a-bucket","a/path/model.tar.gz"
    )
    assert len(module.EXPECTED_DATASETS)==8
    assert len(set(module.COHORT_BY_TASK.values()))==7
