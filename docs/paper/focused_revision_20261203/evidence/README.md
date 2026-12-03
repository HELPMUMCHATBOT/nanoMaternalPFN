# Evaluation evidence

## Focused comparison

The [focused directory](focused/) contains task-level metrics aggregated by context budget, plus the exact matched x86-64 profiles and receipts. The Tiny
Generic accuracy metrics come from its ONNX replays and were independently
verified against PyTorch on all 471 draws. Tiny Mix70 and TabPFN are PyTorch
replays. The support prevalence vector is computed from the labeled context
for each draw.

## Review and development archive

| Archive | Contents |
|---|---|
| Original supplement (research archive) | Full task and context results, classical comparators, paired uncertainty, controlled training, prior and duration studies, robustness, CPU measurements, replay provenance and developmental routing experiments |
| Matched follow-up (research archive) | arm64 estimator-count, setup, tuning, calibration, weighting and paired predictor reruns |
| Comparators and profiles (research archive) | Duplicate-profile audit, weighted sensitivity, CatBoost, tree-split ablations and one-view TabSwift |
| Hard-label control (research archive) | First gated Tiny training and objective comparison and its verification |
| Training and synthetic sensitivity (research archive) | Same-GPU multi-seed distillation, both teachers, checkpoint probe reranking and threshold/missingness factorial |
| Joint corruption (research archive) | Clean, context-only, query-only and joint perturbations, with the verification receipt |
| [Desktop and Android preparation](review-archive/desktop-and-android.zip) | Earlier gated Tiny desktop cold-start and Android package build receipts |
| [US external pilot](review-archive/external-natality.zip) | Natality 2023 retrospective metrics and receipts |
| Nigerian cohort evaluation (research archive) | Recovered Tiny/Base evaluation results, comparators, subgroup summaries, configuration and provenance |
| [Fixed Nigerian DHS comparison](review-archive/nigeria-dhs-2018.zip) | Locked protocol, survey transfer metrics and site-study requirements |
| Small pilot (research archive) | Training and evaluation source, selected step, configuration and retrospective summary |
| [Public transfer pilot](review-archive/public-tabular-transfer.zip) | TabArena, BeyondArena, TALENT, TabZilla and scalar MulTaBench pilot metrics, coverage, scripts and run receipts. Includes the capability boundaries for ScoringBench and native multimodality. |
| Review runners (research archive) | Recovery and verification scripts for the earlier estimator, classical and distillation follow-ups |
| [Development figures](review-archive/development-figures.zip) | Earlier paper and appendix figures, including training, ensembles, robustness and deployment plots |

The archive index gives the file count and SHA-256 digest for each public ZIP. The entries labeled research archive identify the original study packages. Archive
payloads contain code, aggregate tables, manifests and figures. Private run
locations were parameterized where applicable.

The public branch uses task- or cohort-level outcome summaries. The detailed draw-level
parity records and granular outcome diagnostics remain in the original research packages.
