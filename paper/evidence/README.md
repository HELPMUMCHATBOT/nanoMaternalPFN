# Evaluation evidence

[Paper and figures](../README.md) · [Reproduction guide](../../docs/REPRODUCE.md) · [Release checksums](RELEASE_ASSETS.md)

## Focused comparison

The [focused directory](focused/) contains task-level metrics aggregated by context budget, plus the exact matched x86-64 profiles and receipts. The Tiny
Generic accuracy metrics come from its ONNX replays and were independently
verified against PyTorch on all 471 draws. Tiny Mix70 and TabPFN are PyTorch
replays. The support prevalence vector is computed from the labeled context
for each draw. The [ONNX parity table](focused/onnx_parity_by_draw.csv)
reports a count and summary metrics for each of the 471 matched draws.

| Evidence | File |
|---|---|
| AUROC, accuracy, Brier score and ECE15 by task and context | [Matched x86 metrics](focused/x86_metrics_by_task_budget.csv) |
| Paired AUROC differences and cohort-level sensitivity | [Generic](focused/x86_paired_sensitivity.json) · [Mix70](focused/mix70_paired_summary.json) |
| Runtime and memory | [TabPFN and ONNX profiles](focused/matched_x86_profiles.csv) · [Tiny PyTorch profiles](focused/tiny_pytorch_profiles.csv) |
| Probability quality relative to the context-fitted baseline | [Task-level Brier comparison](focused/support_prevalence_brier_by_task.csv) |
| ONNX parity and artifact identity | [Parity summary](focused/onnx_parity_summary.json) · [Export receipt](focused/export_receipt.json) |

## Review and development archive

| Archive | Contents |
|---|---|
| [Original supplement](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN/releases/download/paper-evidence-v1/original.zip) | Full task and context results, classical comparators, paired uncertainty, controlled training, prior and duration studies, robustness, CPU measurements, replay provenance and developmental routing experiments |
| [Matched follow-up](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN/releases/download/paper-evidence-v1/followup.zip) | arm64 estimator-count, setup, tuning, calibration, weighting and paired predictor reruns |
| [Comparators and profiles](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN/releases/download/paper-evidence-v1/review-5-7.zip) | Duplicate-profile audit, weighted sensitivity, CatBoost, tree-split ablations and one-view TabSwift |
| [Hard-label control](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN/releases/download/paper-evidence-v1/review-8.zip) | First gated Tiny training and objective comparison and its verification |
| [Training and synthetic sensitivity](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN/releases/download/paper-evidence-v1/training-sensitivity.zip) | Same-GPU multi-seed distillation, both teachers, checkpoint probe reranking and threshold/missingness factorial |
| [Joint corruption](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN/releases/download/paper-evidence-v1/joint-corruption.zip) | Clean, context-only, query-only and joint perturbations, with the verification receipt |
| [Desktop and Android preparation](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN/releases/download/paper-evidence-v1/desktop-and-android.zip) | Earlier gated Tiny desktop cold-start and Android package build receipts |
| [US external pilot](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN/releases/download/paper-evidence-v1/external-natality.zip) | Natality 2023 retrospective metrics and receipts |
| [Nigerian cohort evaluation](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN/releases/download/paper-evidence-v1/nigeria-family.zip) | Recovered Tiny/Base evaluation results, comparators, subgroup summaries, configuration and provenance |
| [Fixed Nigerian DHS comparison](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN/releases/download/paper-evidence-v1/nigeria-dhs-2018.zip) | Locked protocol, survey transfer metrics and site-study requirements |
| [Small pilot](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN/releases/download/paper-evidence-v1/small-pilot.zip) | Training and evaluation source, selected step, configuration and retrospective summary |
| [Public transfer pilot](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN/releases/download/paper-evidence-v1/public-tabular-transfer.zip) | TabArena, BeyondArena, TALENT, TabZilla and scalar MulTaBench pilot metrics, coverage, scripts and run receipts. Includes the capability boundaries for ScoringBench and native multimodality. |
| [Review runners](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN/releases/download/paper-evidence-v1/review-runners.zip) | Recovery and verification scripts for the earlier estimator, classical and distillation follow-ups |
| [Development figures](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN/releases/download/paper-evidence-v1/development-figures.zip) | Earlier paper and appendix figures, including training, ensembles, robustness and deployment plots |

The archive index gives the file count and SHA-256 digest for each public ZIP. The entries labeled research archive identify the original study packages. Archive
payloads contain code, aggregate tables, manifests and figures. Private run
locations were parameterized where applicable.

The public files report draw-, task- or cohort-level summaries. The ONNX parity CSV reports the maximum absolute probability difference and changes in aggregate metrics per draw. Individual predictions and patient records stay in their approved research locations.

Public Nigerian cohort packages omit subgroup splits for cohort and endpoint pairs with an event, non-event, or total count below 10 in a reported subgroup. Complementary subgroup cells are also omitted. Overall estimates are retained where their own counts meet the threshold. Per-draw class counts in selected reference receipts were removed, and the recovery script uses a bucket placeholder. Hashes inside original receipts refer to the original artifacts. The archive inventory contains the public file hashes.

The [Nigerian cohort release notes](Nigerian_Cohort_Source_Provenance.md) identify the original public datasets and the aggregation applied to the release copies.
