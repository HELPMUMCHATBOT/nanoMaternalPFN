#!/usr/bin/env python3
"""Export a research-review bundle from the verified AWS campaign WITHOUT clinical rows.

The archived model, frozen .npz cohorts, raw per-patient predictions, model
weights and ONNX graphs remain local/private. Only allowlisted aggregate or
per-context-draw metrics are exported. This is suitable for a scientific
statistical review, NOT automatic public release: check organizational policy
before sharing even aggregate results.

Run:
  python -m scripts.experiments.export_verified_review_bundle

The source must be the completed, downloaded and verified 2026-11-16 AWS job.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import zipfile
from pathlib import Path

JOB = "nmpfn-eval-20261116-164544"
FINGERPRINT = "5fbccbefb2861a6c347f0898a2ae7cd074088820dabc46d745901d0fb6e3cba2"
PHASES = ("E2", "E3", "E4", "E5", "E6", "E7", "E8", "E10", "E11")
PREDICTION_PHASES = ("E2", "E3", "E5", "E6", "E7", "E8", "E11")
METRICS = ("auroc", "accuracy", "brier", "ece15")
TIMING = ("p50_ms", "p95_ms", "p99_ms", "n_repeats")
PROFILE_FIELDS = (
    "method",
    "dataset",
    "context",
    "query_rows",
    "features",
    "warmup",
    "repeats",
    "device",
    "architecture",
    "cpu_count",
    "model_load_ms",
    "context_fit_ms",
    "query_p50_ms",
    "query_p95_ms",
    "query_p99_ms",
    "query_mean_ms",
    "initial_process_rss_mb",
    "rss_after_context_fit_and_warmup_mb",
    "observed_rss_peak_mb",
    "observed_rss_increment_mb",
    "checkpoint_total_mb",
    "mobile_device_validated",
)
E5_FIELDS = (
    "n_patients",
    "n_events",
    "observed_paired_auroc_difference",
    "patient_bootstrap_ci",
    "bootstrap_valid_replicates",
    "calibration_slope_model_a",
    "calibration_intercept_model_a",
    "brier_model_a",
    "brier_model_b",
    "scope",
)
REPO = Path(__file__).resolve().parents[2]
DEFAULT_RECEIVED = REPO / "artifacts/results/e1_e12/aws_evaluation_received"
DEFAULT_OUTPUT = REPO / "artifacts/results/e1_e12/nmpfn_verified_metrics_review.zip"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def object_subset(value: dict, keys) -> dict:
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    result = {key: value[key] for key in keys if key in value}
    # Eliminate invalid numeric artifacts rather than export fabricated values.
    for key, entry in result.items():
        if isinstance(entry, float) and not math.isfinite(entry):
            raise ValueError(f"Non-finite research metric in {key}")
    return result


def get_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as fp:
        data = json.load(fp)
    if not isinstance(data, dict):
        raise ValueError(f"Expected object in {path}")
    return data


def jsonlines(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Required measured research journal missing: {path}")
    with path.open(encoding="utf-8") as fp:
        out = [json.loads(line) for line in fp if line.strip()]
    if any(not isinstance(row, dict) for row in out):
        raise ValueError(f"Unexpected measured research journal row: {path}")
    return out


def require_verified(received: Path) -> tuple[Path, dict, dict]:
    root = received / "measured"
    receipt = get_json(received / "RECEIPT.json")
    summary = get_json(root / "VERIFIED_EVIDENCE_SUMMARY.json")
    provenance = get_json(root / "AWS_EVALUATION_PROVENANCE.json")
    if (
        receipt.get("sagemaker_job") != JOB
        or receipt.get("training_job_status") != "Completed"
        or receipt.get("input_fingerprint_sha256") != FINGERPRINT
        or provenance.get("input_fingerprint_sha256") != FINGERPRINT
        or not provenance.get("completed")
    ):
        raise ValueError("Downloaded AWS artifact does not match the completed frozen campaign")
    statuses = summary.get("observed_evidence_status", {})
    if any(statuses.get(p, {}).get("status") != "measured_verified" for p in PHASES):
        raise ValueError("Research evidence is not verified for all nine phases")
    if any(p not in provenance.get("verified_experiments", []) for p in PHASES):
        raise ValueError("Research provenance omits a required phase")
    return root, receipt, statuses


def assemble_review(received: Path) -> tuple[dict[str, bytes], dict]:
    root, receipt, statuses = require_verified(received)
    entries: dict[str, bytes] = {}
    counts: dict[str, int] = {}

    def store(name: str, value) -> None:
        entries[name] = (
            json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
        ).encode("utf-8")

    for phase in PREDICTION_PHASES:
        raw = jsonlines(root / phase / "measured_draws.jsonl")
        cleaned = []
        for row in raw:
            if row.get("experiment") != phase:
                raise ValueError(f"Unexpected experiment in {phase} journal")
            cleaned.append(
                {
                    **object_subset(
                        row,
                        (
                            "experiment",
                            "dataset",
                            "source_cohort",
                            "method",
                            "context",
                            "draw_seed",
                            "condition",
                            "n_test",
                            "n_context_used",
                        ),
                    ),
                    "metrics": object_subset(row.get("metrics", {}), METRICS),
                }
            )
        expected = statuses[phase]["n_draw_conditions"]
        if len(cleaned) != expected:
            raise ValueError(f"{phase}: expected {expected} measured draws, found {len(cleaned)}")
        store(f"metrics/{phase}_draws.json", cleaned)
        counts[phase] = len(cleaned)

    e4 = []
    for profile in sorted((root / "E4").glob("*_c*/matched_cpu.json")):
        data = get_json(profile)
        if not data.get("matched_protocol") or not data.get("method_results"):
            raise ValueError(f"E4 missing matched protocol: {profile}")
        for row in data["method_results"]:
            e4.append(object_subset(row, PROFILE_FIELDS))
    profile_count = len(list((root / "E4").glob("*_c*/matched_cpu.json")))
    if profile_count != statuses["E4"]["profiles"]:
        raise ValueError(
            f"E4: expected {statuses['E4']['profiles']} CPU profiles, got {profile_count}"
        )
    store("metrics/E4_matched_cpu_profiles.json", e4)
    counts["E4_profiles"] = profile_count
    counts["E4_method_profiles"] = len(e4)

    e10 = []
    for row in jsonlines(root / "E10" / "real_quantized_draws.jsonl"):
        e10.append(
            {
                **object_subset(
                    row,
                    (
                        "dataset",
                        "context",
                        "seed",
                        "n_real_patients",
                        "n_context",
                        "fp32_graph_size_mb",
                        "int8_graph_size_mb",
                        "max_abs_probability_difference",
                        "actual_heldout_real_source",
                        "android_energy_measured",
                    ),
                ),
                "fp32": object_subset(row.get("fp32", {}), METRICS),
                "int8": object_subset(row.get("int8", {}), METRICS),
                "fp32_timing": object_subset(row.get("fp32_timing", {}), TIMING),
                "int8_timing": object_subset(row.get("int8_timing", {}), TIMING),
            }
        )
    if len(e10) != statuses["E10"]["draws"]:
        raise ValueError("E10: measured quantized draw count differs from evidence summary")
    store("metrics/E10_quantized_draws.json", e10)
    counts["E10"] = len(e10)

    # E5's analysis output already aggregates within patients for each
    # context draw. Drop calibration bins (which can contain tiny cell counts),
    # raw probabilities, patient row IDs and local prediction paths.
    e5 = []
    for row in jsonlines(root / "E5" / "patient_analysis" / "real_patient_analysis.jsonl"):
        e5.append(
            {
                **object_subset(row, ("task", "context", "seed", "model_a", "model_b")),
                "patient_analysis": object_subset(row.get("patient_analysis", {}), E5_FIELDS),
            }
        )
    if not e5:
        raise ValueError("E5: no completed patient-comparison aggregates")
    store("metrics/E5_aggregate_paired_patient_comparisons.json", e5)
    counts["E5_patient_comparisons"] = len(e5)

    store(
        "audit/AWS_EVALUATION_RECEIPT.json",
        object_subset(
            receipt,
            (
                "sagemaker_job",
                "training_job_status",
                "model_archive_sha256",
                "input_fingerprint_sha256",
                "verified_phases",
                "original_aws_execution_paths_preserved",
            ),
        ),
    )
    store(
        "audit/VERIFIED_EVIDENCE_SUMMARY.json",
        {"observed_evidence_status": statuses, "code_does_not_equal_experiment_completion": True},
    )
    entries["README.txt"] = (
        "nanoMaternalPFN — verified AWS retrospective research review\n"
        "Source: original completed SageMaker job, frozen SHA256 campaign.\n"
        "This ZIP contains ONLY aggregated or per-context-draw scores,\n"
        "per-method CPU performance summaries, and provenance checks.\n"
        "It intentionally EXCLUDES private clinical cohorts, row-level labels,\n"
        "patient predictions, model weights, ONNX graphs, and absolute host paths.\n\n"
        "Research scope: E2 E3 E4 E5 E6 E7 E8 E10 E11, eight frozen tasks.\n"
        "E1 external cohort, E9 native physical ARM, and E12 prospective study\n"
        "were NOT completed and must not be described as completed.\n"
        "Repeated context draws on the same frozen test patients are NOT\n"
        "independent clinical cohorts; aggregate or cluster uncertainty by\n"
        "underlying cohort/task rather than treating all draws as independent.\n"
        "E4 hardware is SageMaker x86 CPU, NOT Android/ARM device performance.\n"
        "E10 fixed-shape ONNX graph tracing warnings warrant shape audits.\n"
        "Patient-level bootstrap results here are existing aggregated outputs;\n"
        "independent patient-level reanalysis requires restricted source files.\n"
        "Review organizational disclosure policies before sharing this ZIP.\n"
    ).encode()
    manifest = {
        "research_job": JOB,
        "research_input_fingerprint": FINGERPRINT,
        "archive_sha256": receipt.get("model_archive_sha256"),
        "phase_counts": counts,
        "entry_sha256": {name: digest(blob) for name, blob in sorted(entries.items())},
        "excluded_private_data": True,
        "independent_patient_level_reanalysis_performed": False,
    }
    store("REVIEW_BUNDLE_MANIFEST.json", manifest)
    return entries, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--received", type=Path, default=DEFAULT_RECEIVED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing review bundle: {args.output}")
    entries, manifest = assemble_review(args.received)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=8) as z:
        for name, blob in sorted(entries.items()):
            z.writestr(name, blob)
    print(
        json.dumps(
            {
                "review_bundle_path": str(args.output),
                "review_bundle_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                "phase_counts": manifest["phase_counts"],
                "entries": len(entries),
                "private_patient_level_data_included": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
