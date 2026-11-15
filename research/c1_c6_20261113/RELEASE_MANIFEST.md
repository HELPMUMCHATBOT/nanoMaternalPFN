# C1-C6 completed measured study — artifact manifest

**Status:** AWS job completed successfully on 15 November 2026. Results are an exploratory retrospective eight-task benchmark, **not independent clinical superiority validation**.

- Repository: `HELPMUMCHATBOT/nanoMaternalPFN`
- Branch: `research/c1-c6-improvements`
- SageMaker job: `nanomaternalpfn-allc1c6-20261113-135846`
- Instance: `ml.g6.2xlarge` (NVIDIA L4)
- Training started: 13 November 2026 16:57 WAT
- Job completed: 15 November 2026 03:05 WAT
- Actual job runtime: ~34.14 h
- Training trajectories: **40**; measured budget snapshots: **160**
- C4 student distillation: **25,000 completed steps**
- Clinical evaluation: **10,736 method-draw records**; 16 methods; 8 prediction tasks; 7 independent source cohorts
- All 128 task-by-method cells have recorded evaluations

## Verified source archives

| Archive | SHA-256 |
|---|---|
| `c1_c6_completed_20261113_COMPLETE_MEASURED_BUNDLE.zip` | `95506fb2945979d0b2e093b82379bd16f39cd57271d40ed2fec46c4f9e928568` |
| `nanoMaternalPFN_C1_C6_Independently_Recomputed_Analysis.zip` | `37b557e93a79cdb01d2e53af05694413b6fa71cadc7e92086a8749031f3b2976` |

These ZIPs include the measured output, provenance and independently recomputed research results, respectively. Their bytes are kept under `archives/` when published by `scripts/30_publish_completed_c1_c6_artifacts.py`.

## Key individual binary checksums

| File | SHA-256 |
|---|---|
| `report/nanoMaternalPFN_C1_C6_Full_Measured_Report.pdf` | `d5617ab73683ef5b81d0c7a8fea2f8430c25c3dadb222484e30942ab82792750` |
| `models/distilled_tiny.best.inference.pt` | `6e87a59ab15c8b229b51de0c25948358b315529d786d5693bd44161b527aec47` |
| `models/v3_selected_tiny.best.inference.pt` | `e79b26252019e8f24a5b14647f6b744e7ffc745b65a9c08f312f38f89dfd1670` |

**Naming caveat:** the file called `v3_selected_tiny.best.inference.pt` is an actually selected **v2 prior** model, with 70% maternal task mixing, 25,000 steps, linear feature encoding and robust normalization. The filename alone must **not** be interpreted as a v3 model.

## Repository layout

- `README.md`: detailed source-grounded analysis and 16-method clinical leaderboard
- `measured/real_data_all_draws.csv`: all 10,736 primary measured evaluation rows, exact original bytes
- `measured/real_data_summary.csv`: original aggregated clinical benchmark
- `measured/measured_synthetic_training.json`: full measured factorial training records
- `measured/common_probe_ranking.json`: all 160 synthetic common-probe losses
- `measured/distillation_measured.json`: student optimizer completion, teacher provenance, validation loss history
- `measured/phase_status.json`, `measured/runtime_versions.json`: job completion and environment
- `analysis/`: companion audit, measured summaries, source-cohort bootstrap table and coverage
- `tables/`: 14 independently recomputed statistical tables and integrity summaries
- `figures/`: five output figures from the analysis
- `report/`: both the full human-readable PDF and Markdown
- `scripts/recompute_analysis.py`: code that generates recomputed analysis from the extracted original data
- `models/`: selected standalone Tiny and distilled student checkpoints
- `sagemaker_model.tar.gz`, `sagemaker_output.tar.gz`: original AWS result tarballs
- `archives/`: both original complete ZIP archives

All binary/archive assets are uploaded from the user's verified local files using `scripts/30_publish_completed_c1_c6_artifacts.py` because the GitHub text connector cannot ingest local binary paths directly. The machine running that script must have both ZIP files downloaded.

## Critical findings

- Best eight-task macro AUROC: three-expert Adaptive Tiny **0.7075** vs TabPFN v2 Default **0.7001**.
- Seven-source-cohort paired AUROC advantage: **+0.00355**, exploratory cluster-bootstrap interval **[-0.0200, +0.0314]**; no statistical superiority established.
- TabPFN v2 Default achieved higher macro accuracy and better Brier/ECE15.
- Three-expert gains were concentrated in small labeled contexts; this is not a universal clinical improvement.
- All 40 matched trajectories had better *synthetic common-probe loss* at 25,000 vs 2,500 optimizer steps.
- Mixed maternal/generic synthetic priors performed better on the selected synthetic probe distribution than the endpoints.
- C2 robust prior, C3 gated representation, and C4 single-model student did not show consistent aggregate clinical superiority.

The benchmark has only seven independent source cohorts (VAT GDM and VAT delivery share one); external patient-level uncertainty, subgroup safety, and prospective generalization are **not established**. Do not use these models for clinical diagnosis, triage or treatment.
