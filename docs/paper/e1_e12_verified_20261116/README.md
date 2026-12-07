# nanoMaternalPFN: verified E1–E12 retrospective research evidence (16 November 2026)

**Status:** nine retrospectively measured and verified phases: **E2, E3, E4, E5, E6, E7, E8, E10, E11**. The SageMaker evaluation `nmpfn-eval-20261116-164544` completed successfully. The archive's frozen input fingerprint is `5fbccbefb2861a6c347f0898a2ae7cd074088820dabc46d745901d0fb6e3cba2`.

**Not completed:** E1 independent external cohort validation; E9 physical ARM/Android validation; E12 prospective clinical study. Do not imply these happened.

## Research papers — two evidence packages

- **Paper 1: Architecture, synthetic-prior design and retrospective clinical transfer.** [Evidence brief](PAPER_1_EVIDENCE_BRIEF.md) · [Seven-figure overview](P1_FIGURE_OVERVIEW.png) · [Paper 1 figures ZIP](packages/nmpfn_paper1_figures.zip).
- **Paper 2: x86 CPU serving efficiency and fixed-shape INT8 quantization.** [Evidence brief](PAPER_2_EVIDENCE_BRIEF.md) · [Six-figure overview](P2_FIGURE_OVERVIEW.png) · [Paper 2 figures ZIP](packages/nmpfn_paper2_figures.zip).

Each figure is committed separately as a high-resolution **PNG** and editable **SVG** in [`figures/`](figures/). See the briefs for captions and how to place figures in the two manuscripts.

## Data, statistics and reproducibility

- [Full statistical report](STATISTICAL_REPORT.md) — effect sizes, 95% source-cohort bootstrap intervals, exact seven-cohort sign-flip tests, 16-contrast Holm adjustment, assumptions and limitations.
- [Tables](tables/) — 12 CSV tables including per-source and per-task paired effects, E4 CPU profiles, E5 aggregate patient-bootstrap comparison summaries, and E10 quantization effects.
- [Reproducibility instructions](HOW_TO_REPRODUCE.md) and [analysis source](nmpfn_papers_analysis.py).
- [Reproducible provenance](PROVENANCE.json).
- [Complete statistical package (two original-byte parts)](packages/REASSEMBLE_FULL_PACKAGE.md) and [source metrics-only review ZIP](packages/nmpfn_verified_metrics_review.zip).

### Key findings (exploratory, retrospective)

- Tiny mixture vs official TabPFN v2: AUROC **−1.07 percentage points**, 95% source-cohort bootstrap interval **−2.87 to +1.25**; no across-source superiority established.
- E4 matched x86 CPU: source-cohort-equal TabPFN v2 / tiny-mixture p50 latency ratio **93.6×** (exploratory cohort-bootstrap interval **90.0×–97.3×**). Logistic and tree baselines are faster than tiny mixture in the measured profiles.
- E10: fixed-shape INT8 ONNX graph files were **64.7% smaller** at the median of 34 distinct graph pairs; latency advantages depend on context size. These are **not** physical Android/ARM, energy, or unrestricted-shape measurements.
- **None** of the 16 exploratory AUROC model contrasts met the 0.05 threshold after Holm familywise correction. Repeated context draws sharing the same patients are **not** independent clinical cohorts.

## Provenance and boundaries

Verified source review ZIP SHA256: `b642bf0d531f1ff0145b7d191e0d6e9de769690d5ba70fc55e9a511d394c7f0c`.

Verified completed AWS evaluation model archive SHA256: `2c2ad9b24427e514f9deec32ef7f4c0aa7f289b7d37d8f485fdd913820e69160`.

This directory intentionally includes **derived aggregate/per-context metrics only**, not frozen patient-level cohorts, individual prediction arrays, pretrained model checkpoints, or ONNX graphs. The figures and statistics are research evidence, **not clinical validation, medical-device clearance or evidence of prospective treatment benefit**. All files are published on this branch for research review, not as finalized peer-reviewed conclusions.
