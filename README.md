<div align="center">

# nanoMaternalPFN

### A family of lightweight, resource-efficient tabular foundation models for maternal and perinatal health prediction

**Synthetic pretraining · In-context learning · Context-adaptive experts · Reproducible evaluation · CPU-efficient inference**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-334155)](pyproject.toml)
[![Research status](https://img.shields.io/badge/Status-Research%20only-475569)](#research-scope-and-safety)
[![Evidence](https://img.shields.io/badge/Verified%20phases-9%20of%2012-334155)](#experiment-status)
[![Research tracks](https://img.shields.io/badge/Paper%20tracks-2-475569)](#research-papers)

[Overview](#overview) · [Quick start](#quick-start) · [Models](#model-family) · [Benchmark](#evaluation-suite) · [Results](#measured-results) · [Reproduce](#reproducibility) · [Documentation](#documentation)

</div>

> [!IMPORTANT]
> **Research software, not a clinical decision system.** nanoMaternalPFN is for methodological research and retrospective evaluation. The repository does not establish clinical safety, independently confirmed generalization, regulatory clearance, prospective patient benefit, or Android deployment readiness. Do not use its predictions for diagnosis, triage, or treatment.

## Overview

`nanoMaternalPFN` explores a practical question: **how much useful tabular in-context learning can be retained in a small pretrained model, especially when labeled maternal and perinatal data are limited?**

The project implements a family of **prior-data fitted networks (PFNs)**. Instead of updating neural-network weights for each downstream table, a pretrained PFN conditions on a small labeled **context set** to predict unseen **query rows**. The research combines a missingness-aware, alternating feature/patient-attention architecture with generic and maternal-informed synthetic task distributions and context-only expert selection.

This repository is both a **model research codebase** and an **evidence-linked experimental record**. It includes model/training implementations, dataset freezing and leakage safeguards, classical and TabPFN comparators, the E1–E12 experiment framework, statistical audits, and publication-quality figures. The newer verified analyses are based on a completed SageMaker evaluation of **eight retrospective prediction tasks from seven underlying source cohorts**.

| Research snapshot | Verified scope |
|:--|:--|
| **8 prediction tasks** | Maternal, perinatal, fetal, and one nonmaternal metabolic transfer-control task |
| **7 source cohorts** | VAT gestational-diabetes and delivery labels share one original cohort |
| **9 measured experiment phases** | E2, E3, E4, E5, E6, E7, E8, E10, and E11 |
| **13 research figures** | Seven for model/transfer research, six for CPU/quantization research; PNG and SVG |
| **12 statistical CSV tables** | Paired effects, source-cohort uncertainty, CPU profiles, robustness, and quantization |
| **2 distinct manuscript tracks** | Model family and retrospective transfer; CPU inference and shape-specific INT8 |

**Start with the [verified evidence package](docs/paper/e1_e12_verified_20261116/README.md)** for the most recent analysis. For the earlier model-family manuscript and 13-configuration benchmark, see the [selected manuscript draft](docs/paper/SELECTED_SUBMISSION_DRAFT.md). These are **different evidence snapshots** and their numbers should not be pooled without matching configurations, tasks, and statistical protocols.

## Quick start

### 1. Install the research code

```bash
git clone --branch research/e1-e12-complete-experiment-suite \
  https://github.com/HELPMUMCHATBOT/nanoMaternalPFN.git
cd nanoMaternalPFN

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[test]" matplotlib pillow

# Software correctness tests; not clinical performance measurements
python -m pytest -q tests/test_core.py
```

Requires **Python 3.10+**. For full benchmark tooling, optionally install `python -m pip install -e ".[paper,edge,test]" matplotlib`. The paper extras include larger third-party model dependencies; check the environment and available compute before enabling them.

### 2. Reproduce the published statistical figures without training

The verified metrics-only input ZIP is already committed to this research branch. Recreate the reported plots, tables, and statistical audit without requiring original patient rows or final model checkpoints:

```bash
python docs/paper/e1_e12_verified_20261116/nmpfn_papers_analysis.py \
  --input docs/paper/e1_e12_verified_20261116/packages/nmpfn_verified_metrics_review.zip \
  --output artifacts/results/reproduced_e1_e12
```

This reproduces the **analysis of existing verified measurements**; it does **not** re-execute SageMaker training, independently validate clinical outcomes, or regenerate patient-level predictions. See the [reproduction instructions](docs/paper/e1_e12_verified_20261116/HOW_TO_REPRODUCE.md) and [input provenance](docs/paper/e1_e12_verified_20261116/PROVENANCE.json).

### 3. Check whether a full experiment can run

```bash
sh scripts/experiments/run_full_research.sh check
sh scripts/experiments/run_full_research.sh status
```

These checks inspect the required frozen clinical source manifests, model checkpoints, and experimental outputs; missing restricted inputs are reported rather than replaced with generated clinical examples. See [running full research](#running-new-experiments) before launching any billable work.

## Model family

The project supports multiple sizes and pretraining distributions under a common implementation. **Model size**, **training prior**, and **inference composition** are separate design choices, not interchangeable benchmark labels.

| Architecture | Layers | Width | Attention heads | MLP width | Parameters* | Research role |
|:--|--:|--:|--:|--:|--:|:--|
| **Tiny** | 3 | 96 | 4 | 192 | **356,547** | Primary compact-model investigation |
| **Small** | 4 | 128 | 4 | 256 | 829,827 | Intermediate architecture option |
| **Base** | 6 | 192 | 6 | 384 | 2,750,403 | Higher-capacity comparison |

*Parameter counts refer to the present three-class architecture implementation, including the target encoder and classifier head; not every option has a released research checkpoint. Source: [`model.py`](src/nanomaternalpfn/model.py) and [model configurations](configs/model/).*

### Predictor variants

| Dimension | Options | Research question |
|:--|:--|:--|
| **Synthetic prior** | Generic; maternal-informed mixture | Do domain-shaped synthetic tasks improve transfer, and for which outcomes? |
| **Model generation** | Historical v1; v2; controlled E2 ablations | Which architectural or training decisions affect predictive behavior? |
| **Inference** | Standalone; two-expert adaptive; three-expert adaptive | Does context-only model selection outperform a single fixed checkpoint? |
| **Precision and export** | PyTorch; shape-specific ONNX FP32/INT8 | How do size and latency change with numerical precision and context length? |

A **standalone Tiny ONNX model** and a **three-expert Tiny PyTorch selector** are different predictors with different storage, fitting, and inference costs. Their best predictive and runtime numbers must not be combined as though measured on the same implementation.

## Architecture and learning mechanism

<p align="center">
  <img src="assets/architecture.png" alt="nanoMaternalPFN architecture: feature and context-restricted patient attention for tabular in-context prediction" width="850">
</p>

A new task contains a labeled context set `(X_context, y_context)` and unlabeled query rows `X_query`. nanoMaternalPFN processes these as a table of feature cells and outputs a predictive distribution over query classes:

1. **Context-only preprocessing.** Standardization and imputation statistics are derived from labeled context observations rather than the held-out query labels.
2. **Missingness-aware encoding.** Observed values and missing-value indicators are represented explicitly in feature-cell embeddings.
3. **Feature attention.** Tokens interact across features within the tabular representation.
4. **Context-restricted patient attention.** Labeled context rows provide keys/values; query labels cannot leak into context representations or other queries.
5. **Query prediction.** A classifier head returns logits/probabilities without per-dataset neural-weight optimization.
6. **Optional expert routing.** A selector evaluates pretrained experts using folds of the **labeled context only**, then combines query predictions.

The PFN and attention backbone builds on established tabular foundation-model research; the project does not claim to invent the general PFN concept. See [implementation](src/nanomaternalpfn/model.py), [classifier](src/nanomaternalpfn/classifier.py), [adaptive classifier](src/nanomaternalpfn/adaptive_classifier.py), and [model card](docs/model_card.md).

### Synthetic pretraining

Pretraining uses generated task distributions; real held-out clinical evaluation rows are **not used to update pretrained neural weights**. The synthetic-prior system includes generic structural task families and exploratory maternal-shaped relationships (such as nonlinear metabolic/physiological effects, missingness mechanisms, and varied outcome prevalence).

Two complete synthetic-prior archives were generated and validated in the earlier preparation phase:

| Archive | Tasks | Composition | Evidence |
|:--|--:|:--|:--|
| `generic_prior_200k.h5` | 200,000 | Generic synthetic tables | [SHA-256 manifest](artifacts/manifests/full_synthetic_priors_400k.json) |
| `maternal_mixture_prior_200k.h5` | 200,000 | 140,083 maternal-shaped + 59,917 generic | [SHA-256 manifest](artifacts/manifests/full_synthetic_priors_400k.json) |

Each source HDF5 archive was 3,095,890,480 bytes. Large HDF5 files and pretrained checkpoint binaries are **not** committed here. The later controlled E2/E7/E11 training experiments are documented separately in their evaluation evidence.

Relevant implementations: [generic prior](src/nanomaternalpfn/priors/generic_scm.py), [maternal prior](src/nanomaternalpfn/priors/maternal_scm.py), [HDF5 replay components](src/nanomaternalpfn/priors/hdf5_replay.py), [pretraining configuration](configs/pretraining/study_2x2.yaml), and [controlled training matrix](scripts/experiments/training_matrix.py).

## Evaluation suite

### Eight tasks, seven source cohorts

The frozen retrospective portfolio covers heterogeneous endpoints rather than one interchangeable clinical target. The two VAT outcomes share the same participants.

| Task | Dataset / source family | Research interpretation |
|:--|:--|:--|
| Maternal risk | UCI Maternal Health Risk | Risk-category **proxy**; not adjudicated prospective morbidity |
| Gestational diabetes | PhysioNet maternal VAT | Small maternal metabolic outcome cohort |
| Delivery outcome | **Same** PhysioNet maternal VAT cohort | Separate endpoint; **not** another independent source |
| Low birth weight | MASS `birthwt` | Birth-weight classification; prevent target-derived predictor leakage |
| Fetal status | UCI Cardiotocography | Multiclass fetal-status classification |
| Diabetes | Pima / OpenML | **Nonmaternal** metabolic transfer control |
| Term / preterm birth | PhysioNet TPEHG | Pregnancy-outcome prediction using audited tabular inputs |
| Cord acidemia | CTU-UHB | Intrapartum fetal outcome; predictor-timing restrictions apply |

**Read the [dataset provenance and exclusion register](docs/DATASET_PORTFOLIO.md)** and [benchmark protocol](docs/experiments/E1_E12_PROTOCOL.md) before treating any of these task labels as clinically equivalent. Data source eligibility, patient separation, licensing, outcome timing, and duplicate records are part of the experimental contract.

### Evaluation design

- **Labeled context budgets:** 16, 32, 64, 128, 256, and 512 where a task supports the budget; not every dataset supports every context size.
- **Comparators:** Logistic Regression, Random Forest, XGBoost, LightGBM, official TabPFN v2 variants, and nanoMaternalPFN standalone/adaptive configurations.
- **Predictive measures:** AUROC, Brier score, ECE15, and accuracy. Lower Brier/ECE15 is preferable; higher AUROC/accuracy is preferable.
- **Pairing:** Compare the same dataset, eligible context size, draw seed, and condition where available; do not treat repeated context draws as independent patients.
- **Across-source uncertainty:** Group the VAT outcomes together, yielding **seven** independent source clusters for exploratory bootstrap/sign-flip analysis.
- **Baseline distinction:** The older manuscript used recorded fixed baseline configurations; E3's tuned-classical evaluation is a **separate** experiment arm and should not be casually pooled with the earlier results.

For the original frozen benchmark aggregation, valid draws are first averaged within task/context cells, then across eligible contexts within tasks, with equal weight across eight tasks. The newer audited comparisons additionally report source-cohort-equal effects and cluster uncertainty. See [full statistical methods](docs/paper/e1_e12_verified_20261116/STATISTICAL_REPORT.md), [benchmark fairness](docs/paper/BENCHMARK_FAIRNESS.md), and [older evidence protocol](docs/paper/REPRODUCE.md).

## Measured results

The repository contains **two chronological measurement snapshots**. Each is useful, but they answer different questions. The tables below intentionally label their provenance.

### A. Original model-family benchmark — 13 November 2026 manuscript archive

The initial full retrospective comparison reported the following **equal-task macro** results over eligible contexts. This is the historical v1/v2/adaptive evidence snapshot, not the later controlled experiment's source-level comparison table.

| Predictor | AUROC ↑ | Brier ↓ | ECE15 ↓ | Accuracy ↑ |
|:--|--:|--:|--:|--:|
| **Adaptive Tiny — three experts** | **0.7073** | 0.3358 | 0.1048 | 0.7703 |
| Tiny Generic v2 | 0.7028 | 0.3423 | 0.1153 | 0.7584 |
| Official TabPFN v2 Default | 0.6992 | **0.3165** | **0.0930** | **0.7864** |
| Adaptive Tiny — two experts | 0.6983 | 0.3434 | 0.1057 | 0.7645 |
| Adaptive Base — two experts | 0.6950 | 0.3385 | 0.0975 | 0.7670 |
| Tiny Maternal Mixture v2 | 0.6916 | 0.3504 | 0.1182 | 0.7602 |
| Random Forest | 0.6892 | 0.3335 | 0.1093 | 0.7668 |
| Logistic Regression | 0.6803 | 0.3468 | 0.1221 | 0.7680 |
| XGBoost | 0.6632 | 0.3940 | 0.1646 | 0.7472 |
| LightGBM | 0.6085 | 0.3652 | 0.1075 | 0.7562 |

The observed three-expert Tiny / TabPFN v2 Default paired AUROC difference was **+0.0080**, with a seven-source exploratory 95% interval **[−0.0189, +0.0321]** and exact source-level sign-flip `p = 0.578`. This **does not establish superiority or equivalence**. The comparator had better aggregate Brier, ECE15, and accuracy under these recorded configurations.

At context sizes **16–64**, the same archive reported **0.6955** macro AUROC for three-expert Tiny versus **0.6839** for TabPFN v2 Default, again an exploratory observation rather than a confirmatory result.

**Source:** [selected model-family manuscript](docs/paper/SELECTED_SUBMISSION_DRAFT.md) and [original evidence reconstruction](docs/paper/REPRODUCE.md). Both are research drafts, not peer-reviewed publication records.

### B. Verified controlled retrospective follow-up — 16 November 2026

The later SageMaker evaluation `nmpfn-eval-20261116-164544` produced measured E2, E3, E4, E5, E6, E7, E8, E10, and E11 evidence. The independently checkable **metrics-only package** and provenance are committed in [`e1_e12_verified_20261116/`](docs/paper/e1_e12_verified_20261116/).

| Research question | Observed source-cohort-equal result | Interpretation |
|:--|:--|:--|
| Tiny Mixture vs official TabPFN v2 (E5) | **−1.07 AUROC pp**, 95% interval [−2.87, +1.25] | Competitive observations, **not** demonstrated superiority |
| 100% vs 70% maternal prior (E7) | **−4.33 pp**, interval [−6.54, −2.17] | Non-monotonic prior response; Holm-adjusted `p = 0.50` |
| CV-softmax vs uniform expert weights (E6) | **+0.12 pp**, interval [−0.06, +0.36] | Small observed difference |
| 20,000 vs 5,000 training steps (E11) | **+0.86 pp**, interval [−1.62, +3.16] | Longer training did not establish consistent gains |

**None of the 16 exploratory AUROC contrasts survived Holm familywise correction** at 0.05. These uncertainty intervals resample seven source cohorts; repeated contexts and draw seeds are not new clinical populations. The source ZIP also contains **906 existing aggregate binary patient-bootstrap comparisons**, but not the individual prediction arrays needed to independently recompute those patient-level analyses.

**Source:** [verified statistical report](docs/paper/e1_e12_verified_20261116/STATISTICAL_REPORT.md), [paired effects](docs/paper/e1_e12_verified_20261116/tables/all_paired_contrasts.csv), [task effects](docs/paper/e1_e12_verified_20261116/tables/paired_effects_by_task.csv), and [source-cohort effects](docs/paper/e1_e12_verified_20261116/tables/paired_effects_by_source_cohort.csv).

### C. Matched CPU inference and fixed-shape quantization

**E4 — matched x86 CPU single-query benchmark.** Across 34 matched task/context profiles with nine evaluated methods, the TabPFN v2 / Tiny Mixture **p50 latency ratio was 93.6×** in the source-cohort-equal analysis (exploratory 95% interval **90.0×–97.3×**). Individual method profile medians were approximately **11.6 ms** for Tiny Mixture, **1,212 ms** for TabPFN v2, and **0.57 ms** for XGBoost. Thus, Tiny was much faster than the tested TabPFN configuration, **not** faster than every classical estimator.

**E10 — real held-out draws, fixed-shape ONNX.** INT8 graph files were **64.7% smaller at the median** of 34 distinct FP32/INT8 graph pairs. The source-cohort-equal AUROC change (INT8 minus FP32) was **+0.030 percentage points**, 95% interval **[−0.061, +0.162]**. This does not prove clinical equivalence or translate directly into equal reductions in runtime RAM.

The speed effect depends on labeled-context length:

| Context rows | INT8 / FP32 p50 latency | Reading |
|--:|--:|:--|
| 16 | 1.036× | INT8 slower |
| 32 | 1.057× | INT8 slower |
| 64 | 1.019× | Approximately similar; slight observed slowdown |
| 128 | 0.952× | INT8 faster |
| 256 | 0.945× | INT8 faster |
| 512 | 0.933× | INT8 faster in only two contributing source cohorts |

*Ratios below 1 favor INT8. These are experimental x86 CPU and shape-specific export findings—not Android/ARM, cold-start, battery, energy, unrestricted dynamic-shape, or device-grade memory measurements. E4 process RSS samples are not proven allocator high-water marks.*

<p align="center">
  <a href="docs/paper/e1_e12_verified_20261116/figures/P2_F05_int8_context_latency_crossover.png">
    <img src="docs/paper/e1_e12_verified_20261116/figures/P2_F05_int8_context_latency_crossover.png" alt="Measured INT8 versus FP32 CPU latency crossover by labeled-context length" width="780">
  </a>
</p>

**Source:** [Paper 2 evidence brief](docs/paper/e1_e12_verified_20261116/PAPER_2_EVIDENCE_BRIEF.md), [CPU matched profiles](docs/paper/e1_e12_verified_20261116/tables/cpu_method_profiles.csv), [context crossover table](docs/paper/e1_e12_verified_20261116/tables/int8_context_crossover.csv), and [unique ONNX graph sizes](docs/paper/e1_e12_verified_20261116/tables/unique_onnx_graph_sizes.csv).

## Research papers

The repository supports **two distinct research manuscripts**, currently **drafts / evidence packages rather than announced accepted publications**.

| Track | Focus | Direct evidence |
|:--|:--|:--|
| **Paper 1 — Model family and transfer** | Architecture, synthetic-prior composition, context-only expert routing, low-data prediction, robustness, and training budgets | [Paper 1 brief](docs/paper/e1_e12_verified_20261116/PAPER_1_EVIDENCE_BRIEF.md) · [statistical audit](docs/paper/e1_e12_verified_20261116/STATISTICAL_REPORT.md) |
| **Paper 2 — CPU systems and quantization** | Matched CPU latency, process-memory observations, ONNX model sizes, FP32/INT8 precision, and context-length-dependent speed crossover | [Paper 2 brief](docs/paper/e1_e12_verified_20261116/PAPER_2_EVIDENCE_BRIEF.md) · [CPU/INT8 tables](docs/paper/e1_e12_verified_20261116/tables/) |

### Research figure gallery

The two overview sheets are linked to individual source figures. All **13 figures** are versioned as high-resolution PNG and editable SVG; there is no need to reconstruct them from lower-quality screenshots.

| **Paper 1: clinical transfer and model design** | **Paper 2: CPU inference and quantization** |
|:--:|:--:|
| <a href="docs/paper/e1_e12_verified_20261116/P1_FIGURE_OVERVIEW.png"><img src="docs/paper/e1_e12_verified_20261116/P1_FIGURE_OVERVIEW.png" alt="Seven-figure overview of architecture, transfer, synthetic-prior mixing and robustness results" width="430"></a> | <a href="docs/paper/e1_e12_verified_20261116/P2_FIGURE_OVERVIEW.png"><img src="docs/paper/e1_e12_verified_20261116/P2_FIGURE_OVERVIEW.png" alt="Six-figure overview of CPU latency, memory and quantization trade-offs" width="430"></a> |
| [Seven figures and captions](docs/paper/e1_e12_verified_20261116/PAPER_1_EVIDENCE_BRIEF.md) | [Six figures and captions](docs/paper/e1_e12_verified_20261116/PAPER_2_EVIDENCE_BRIEF.md) |

Selected direct figures:

| Figure | What it shows | PNG |
|:--|:--|:--|
| P1_F01 | Seven-source paired AUROC transfer forest | [View](docs/paper/e1_e12_verified_20261116/figures/P1_F01_clinical_transfer_forest.png) |
| P1_F02 | Task-level matched AUROC comparisons | [View](docs/paper/e1_e12_verified_20261116/figures/P1_F02_task_level_paired_auroc.png) |
| P1_F04 | Non-monotonic maternal-prior fraction response | [View](docs/paper/e1_e12_verified_20261116/figures/P1_F04_maternal_fraction_response.png) |
| P1_F05 | Context-only expert routing contrasts | [View](docs/paper/e1_e12_verified_20261116/figures/P1_F05_expert_routing_forest.png) |
| P1_F06 | Training steps and context-size response curves | [View](docs/paper/e1_e12_verified_20261116/figures/P1_F06_training_steps_context_curves.png) |
| P1_F07 | Retrospective synthetic robustness stress tests | [View](docs/paper/e1_e12_verified_20261116/figures/P1_F07_robustness_stress_forest.png) |
| P2_F01 | CPU latency empirical cumulative distribution | [View](docs/paper/e1_e12_verified_20261116/figures/P2_F01_cpu_latency_ecdf.png) |
| P2_F03 | CPU latency against observed process RSS | [View](docs/paper/e1_e12_verified_20261116/figures/P2_F03_cpu_latency_rss_tradeoff.png) |
| P2_F04 | Paired INT8/FP32 query latency | [View](docs/paper/e1_e12_verified_20261116/figures/P2_F04_int8_fp32_paired_latency.png) |
| P2_F05 | INT8 latency crossover by context size | [View](docs/paper/e1_e12_verified_20261116/figures/P2_F05_int8_context_latency_crossover.png) |
| P2_F06 | ONNX graph compression and accuracy changes | [View](docs/paper/e1_e12_verified_20261116/figures/P2_F06_compression_accuracy_scatter.png) |

For every figure, the matching `.svg` file in [the figure directory](docs/paper/e1_e12_verified_20261116/figures/) is the editable vector version. See also the [metrics-only review ZIP](docs/paper/e1_e12_verified_20261116/packages/nmpfn_verified_metrics_review.zip) and [reproduction instructions](docs/paper/e1_e12_verified_20261116/HOW_TO_REPRODUCE.md).

## Experiment status

The E1–E12 names represent **twelve research questions**, not twelve automatically completed studies. Current status is grounded in the 16 November retrospective package; see the dated [evidence manifest](docs/paper/e1_e12_verified_20261116/README.md).

| Phase | Research question | Evidence status |
|:--|:--|:--|
| **E1** | Independent external cohort validation | **Not conducted** — new source and model freeze needed |
| **E2** | Controlled architecture/augmentation ablations | **Measured** — retrospective SageMaker study |
| **E3** | Tuned classical-model evaluation | **Measured** — keep separate from original fixed-baseline arm |
| **E4** | Matched x86 CPU profiling | **Measured** — not physical ARM |
| **E5** | Held-out prediction and calibration analysis | **Measured aggregate evidence** — restricted patient-level arrays not published |
| **E6** | Context-only expert selection and routing | **Measured** — exploratory contrasts |
| **E7** | Maternal/generic synthetic-prior fractions | **Measured** — 0/25/50/70/100% arms |
| **E8** | Missingness, noise and class-balance stress | **Measured synthetic perturbations** — not real hospital transport |
| **E9** | Native ARM/Android performance and energy | **Not conducted** |
| **E10** | Fixed-shape ONNX FP32/INT8 study | **Measured** — x86 CPU, restricted shapes |
| **E11** | 5k/10k/20k training-budget comparisons | **Measured** — exploratory transfer effects |
| **E12** | Prospective clinical utility and patient outcomes | **Not conducted** — ethics, sites and outcome collection required |

This classification supersedes the older, **13 November** [execution-status document](docs/experiments/EVIDENCE_STATUS.md), which described many experiment runners before the later SageMaker evaluation finished. Do not mistake a successfully unit-tested runner for scientific evidence.

## Reproducibility

### Frozen statistical evidence

| Artifact | Location / verification |
|:--|:--|
| Verified metrics-only ZIP | [`nmpfn_verified_metrics_review.zip`](docs/paper/e1_e12_verified_20261116/packages/nmpfn_verified_metrics_review.zip) |
| Metrics ZIP SHA-256 | `b642bf0d531f1ff0145b7d191e0d6e9de769690d5ba70fc55e9a511d394c7f0c` |
| Frozen evaluation input fingerprint | `5fbccbefb2861a6c347f0898a2ae7cd074088820dabc46d745901d0fb6e3cba2` |
| Source SageMaker evaluation | `nmpfn-eval-20261116-164544` |
| Original source model archive SHA-256 | `2c2ad9b24427e514f9deec32ef7f4c0aa7f289b7d37d8f485fdd913820e69160` |
| Analysis script | [`nmpfn_papers_analysis.py`](docs/paper/e1_e12_verified_20261116/nmpfn_papers_analysis.py) |
| Reproduction guide | [`HOW_TO_REPRODUCE.md`](docs/paper/e1_e12_verified_20261116/HOW_TO_REPRODUCE.md) |
| Full statistical report | [`STATISTICAL_REPORT.md`](docs/paper/e1_e12_verified_20261116/STATISTICAL_REPORT.md) |
| Input/evidence metadata | [`PROVENANCE.json`](docs/paper/e1_e12_verified_20261116/PROVENANCE.json) |

The analysis checks the committed input manifest and expected source fingerprint; it uses **only derived aggregates and per-context-draw metrics**. It cannot reconstruct individual patient records, re-evaluate unreleased model weights, or independently recompute withheld patient-level prediction arrays.

For the **original** 13 November model-family manuscript, a **different frozen ZIP and checksum** are recorded in [`docs/paper/REPRODUCE.md`](docs/paper/REPRODUCE.md). Do not substitute the newer metrics-only ZIP for that archive or silently combine their reported estimates.

### Running new experiments

The repository also contains executable research infrastructure. Unlike statistical reproduction, a full run requires the genuine original frozen `.json` + `.npz` dataset pairs, research checkpoints, verified source integrity, appropriate compute, and relevant permissions.

**Read the complete [execution guide](docs/experiments/RUN_COMPLETE_RESEARCH.md) before launching any job.**

```bash
# Inspect available inputs and recorded evidence: no AWS GPU launch
sh scripts/experiments/run_full_research.sh check
sh scripts/experiments/run_full_research.sh status

# Inspect the configured AWS training plan: does not submit a job
sh scripts/experiments/run_full_research.sh aws-plan
```

The explicit `aws-submit` and `aws-eval-submit` actions **launch billable SageMaker work**; neither is part of the Quick Start. Actual external validation (E1), physical ARM/Android measurement (E9), and prospective clinical research (E12) require new resources and evidence beyond historical files.

Source guides: [full experiment protocol](docs/experiments/E1_E12_PROTOCOL.md), [AWS/full-run procedure](docs/experiments/RUN_COMPLETE_RESEARCH.md), [clinical prospective governance draft](docs/experiments/PROSPECTIVE_CLINICAL_PROTOCOL.md), and [clinical reporting audit](docs/paper/CLINICAL_REPORTING_AUDIT.md).

## Repository structure

```text
nanoMaternalPFN/
├── README.md                          Research overview and navigation
├── pyproject.toml                     Python package and optional dependencies
├── assets/                            Architecture and reference images
├── configs/
│   ├── model/                         Tiny, Small, Base architecture configs
│   ├── prior/                         Generic and maternal task priors
│   ├── pretraining/                   Synthetic pretraining study configs
│   └── benchmark/                     Frozen benchmark configurations
├── src/nanomaternalpfn/
│   ├── model.py                       Alternating feature/patient-attention PFN
│   ├── classifier.py                  In-context prediction interface
│   ├── adaptive_classifier.py         Context-only expert weighting
│   ├── priors/                        Generators, corruption and HDF5 utilities
│   ├── data/                          Source registry and group-safe freezing
│   ├── evaluation/                    Metrics, baselines and uncertainty tools
│   └── edgebench/                     CPU profiling, ONNX and edge research
├── scripts/
│   ├── experiments/                   E1–E12 training/evaluation/AWS tools
│   └── paper/                         Original paper analysis and figures
├── docs/
│   ├── experiments/                   Protocol, execution, evidence status
│   ├── paper/                         Manuscripts, audits and verified bundle
│   ├── model_card.md                  Model description and restrictions
│   └── DATASET_PORTFOLIO.md          Source eligibility and data provenance
├── tests/                             Software and integrity regression tests
└── artifacts/
    └── manifests/                     Committed non-patient data provenance
```

**Not included in the public tree:** raw patient-level tables, direct patient predictions, governed clinical records, final pretrained binary checkpoints, the large synthetic HDF5 archives, and AWS credentials. See [data governance](#research-scope-and-safety).

## Documentation

| Read this | For |
|:--|:--|
| [Model card](docs/model_card.md) | Architecture, use restrictions, and model behavior |
| [Dataset portfolio](docs/DATASET_PORTFOLIO.md) | Dataset sources, exclusions, leakage risks, licenses |
| [E1–E12 protocol](docs/experiments/E1_E12_PROTOCOL.md) | Scientific controls and experiment definitions |
| [Full experiment execution](docs/experiments/RUN_COMPLETE_RESEARCH.md) | Real-input requirements, AWS planning, gated execution |
| [Verified research package](docs/paper/e1_e12_verified_20261116/README.md) | Newest nine-phase evidence, figures, tables, provenance |
| [Statistical audit](docs/paper/e1_e12_verified_20261116/STATISTICAL_REPORT.md) | Source-level effects, intervals, multiple-testing corrections |
| [Original selected manuscript](docs/paper/SELECTED_SUBMISSION_DRAFT.md) | Earlier family-of-models paper and benchmark |
| [Research reproducibility](docs/paper/REPRODUCE.md) | Original benchmark ZIP contract and scripts |
| [Clinical reporting audit](docs/paper/CLINICAL_REPORTING_AUDIT.md) | Reporting boundaries and scientific limitations |
| [TRIPOD+AI checklist](docs/TRIPOD_AI_checklist.md) | Clinical prediction reporting considerations |
| [PROBAST+AI audit](docs/PROBAST_AI_audit.md) | Risk-of-bias assessment |

## Research scope and safety

- **Research, not clinical deployment.** The project does not support autonomous patient triage, treatment, referral, or medical-device claims.
- **Synthetic training is not clinical validation.** Pretraining tasks can use synthetic records; all clinical evaluation claims must be tied to real sourced and correctly frozen records.
- **Retrospective source limits matter.** Eight tasks are only seven underlying source cohorts. Repeated draws are not independent patients, and tests were previously inspected during model development.
- **What was not measured:** An independent external validation cohort (E1), a native ARM/Android device or battery (E9), or prospective patient outcomes (E12).
- **Privacy and publication:** Public evidence is aggregate/per-draw only. Respect source licenses, data agreements, IRB/governance requirements, and organizational release approvals before sharing anything beyond the reviewed package.
- **Interpret results at their exact scope.** Observed metric rankings do not imply proven superiority, calibration equivalence, prospective usefulness, or reliable operation on untested hardware.

## Citation, licensing and acknowledgements

**Citation.** No finalized peer-reviewed nanoMaternalPFN publication, DOI, or canonical BibTeX entry is declared in this repository. Until publication details are confirmed, cite the [repository URL](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN) and the exact commit/evidence ZIP checksum used in your study. The [manuscript draft](docs/paper/SELECTED_SUBMISSION_DRAFT.md) is not a publication record.

**License.** A project-wide software license has not yet been declared. Do **not** assume the repository, pretrained checkpoints, third-party libraries, or datasets can be freely redistributed. Third-party code and datasets retain their own license and access terms.

**Foundations and reporting references:** [TabPFN (Nature 2025)](https://www.nature.com/articles/s41586-024-08328-6), [nanoTabPFN](https://github.com/automl/nanoTabPFN), and [TRIPOD+AI](https://www.tripod-statement.org/). The README's navigation and research-documentation presentation take inspiration from [MedARC nanopath](https://github.com/MedARC-AI/nanopath) and [Medmarks](https://github.com/MedARC-AI/medmarks); this is a formatting reference, not a claim of shared experimental methodology.

---

<div align="center">

**nanoMaternalPFN · HelpMum research · Research-only software**

[Back to top](#nanomaternalpfn) · [Verified results](docs/paper/e1_e12_verified_20261116/README.md) · [Paper 1](docs/paper/e1_e12_verified_20261116/PAPER_1_EVIDENCE_BRIEF.md) · [Paper 2](docs/paper/e1_e12_verified_20261116/PAPER_2_EVIDENCE_BRIEF.md)

</div>
