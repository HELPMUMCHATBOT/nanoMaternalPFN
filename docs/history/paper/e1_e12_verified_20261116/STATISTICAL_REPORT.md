# nanoMaternalPFN — Verified Retrospective Research Statistical Audit

**Source:** verified review ZIP `nmpfn_verified_metrics_review.zip`  
**ZIP SHA256:** `b642bf0d531f1ff0145b7d191e0d6e9de769690d5ba70fc55e9a511d394c7f0c`  
**SageMaker evaluation:** `nmpfn-eval-20261116-164544`  
**Frozen input SHA256:** `5fbccbefb2861a6c347f0898a2ae7cd074088820dabc46d745901d0fb6e3cba2`  
**Source archive SHA256:** `2c2ad9b24427e514f9deec32ef7f4c0aa7f289b7d37d8f485fdd913820e69160`  
**Scope:** Eight frozen retrospective tasks across seven source cohorts; nine measured phases E2, E3, E4, E5, E6, E7, E8, E10, E11. 

## Executive findings

1. **Transfer comparison:** Tiny mixture versus official TabPFN v2: -1.07 pp [95% cluster interval -2.87, +1.25; exact sign-flip p=0.3750; Holm-adjusted p=1.0000]. Tiny generic versus TabPFN v2: -0.33 pp [95% cluster interval -3.25, +2.76; exact sign-flip p=0.7969; Holm-adjusted p=1.0000]. Neither establishes superiority across source cohorts; source-cohort intervals span zero.
2. **Maternal-prior mixing:** 0% versus 70%: +1.18 pp [95% cluster interval -2.02, +3.74; exact sign-flip p=0.4688; Holm-adjusted p=1.0000]. 100% versus 70%: -4.33 pp [95% cluster interval -6.54, -2.17; exact sign-flip p=0.0312; Holm-adjusted p=0.5000]. The response is not monotone; more maternal-prior examples do **not** uniformly improve retrospective performance.
3. **Expert routing:** Context CV softmax versus uniform weighting: +0.12 pp [95% cluster interval -0.06, +0.36; exact sign-flip p=0.4219; Holm-adjusted p=1.0000]. The mean difference is small; do not claim meaningful routing gains on these tasks.
4. **Training duration:** 20,000 versus 5,000 training steps: +0.86 pp [95% cluster interval -1.62, +3.16; exact sign-flip p=0.5156; Holm-adjusted p=1.0000]. Training longer does not establish consistent AUROC superiority.
5. **CPU efficiency (E4):** Matched TabPFN v2 to tiny-mixture p50 latency ratio, geometric source-cohort mean **93.6×** [95% cohort bootstrap 90.0×–97.3×]; median of 34 paired task/context ratios **93.6×**. CPU profile medians are about 11.6 ms for tiny mixture, 1212 ms for TabPFN v2, and 0.57 ms for XGBoost. Baseline tree/linear models can be faster than tiny PFN on the same x86 CPU; this is NOT a universal fastest-model claim.
6. **Quantization:** Across **34 distinct fixed-shape ONNX graph pairs**, median file-size reduction is **64.7%** (range 61.3–64.8%). Across **671 paired context draws**, source-cohort-equal AUROC change (INT8 − FP32) is **+0.030 percentage points** (95% cohort bootstrap -0.061 to +0.162). Overall geometric source-cohort-equal p50 latency ratio INT8/FP32 is **1.012** (95% bootstrap 0.993–1.030). Quantization is **not** uniformly faster: performance crosses over with context size (Fig. P2_F05).
7. **Robustness:** At Gaussian noise with SD = 0.25 times the context feature SD, source-cohort-equal AUROC change relative to clean is -0.37 pp for tiny mixture and -2.19 pp for TabPFN v2; these are controlled synthetic stress conditions, not new clinical cohorts.

## Scientific interpretation and inference unit

- **Independent sampling units for across-source uncertainty:** Seven *source cohorts*, not 29,000+ context draws and not eight independent clinical cohorts. VAT gestational diabetes and VAT delivery are grouped into one underlying source cohort.
- **Paired effects:** Merge identical dataset × context × draw seed × condition. Within each dataset, mean the paired draw deltas; average outcomes/tasks within each source; then take an unweighted mean across the seven source cohorts. Higher AUROC and accuracy are better; lower Brier and ECE are better. Positive reported effects favor the first method.
- **Intervals:** 20,000 deterministic nonparametric resamples of the seven source-cohort-level effects (percentile 95% intervals). Such intervals with seven sources are exploratory and sensitive to cohort mix; they are **not** patient-level, external-population, or regulatory-validity intervals.
- **Hypothesis diagnostics:** Exact two-sided sign-flip permutation distribution over the seven paired source-cohort effects. For the **16 exploratory AUROC model contrasts**, Holm-adjusted p-values are calculated (no preregistered familywise primary endpoint). No causal or definitive superiority claims are licensed by post hoc significance searching.
- **E5 paired patient bootstrap:** The ZIP contains **906** existing aggregate patient-bootstrap analyses (binary outcomes only); **87** individual 95% intervals exclude zero. Those comparisons reuse held-out patients across context draws and are **not 87 independent clinical discoveries**. The aggregate ZIP does not permit regeneration or independent auditing of individual patient-level bootstrap replicates.
- **Multiclass E5:** There are no binary patient-bootstrap analyses for UCI maternal risk and cardiotocography; the scored draw-level multiclass AUROCs remain available.
- **E3 vs E5:** Hyperparameter-tuned classical models (E3) and PFN comparisons (E5) belong to different evaluation arms. Do not casually pool raw draws across arms as independent studies or claim cross-method randomized comparisons.
- **E4 scope:** Real SageMaker **x86_64 CPU** single-query benchmarking with warmed model and 100 repeated query calls per method/profile. Observed process RSS snapshots are **not** peak allocator high-water; context-fit/model-load time is separate from single-query latency. No physical ARM/Android battery or native RAM results were measured.
- **E10 scope:** ONNX CPU inference; shape-specific model exports and tracing warnings mean that fixed-shape graphs should not be presented as dynamically shape-general. Graph size is measured at distinct dataset/context graph pairs, not independent per-seed duplicates. A same-draw AUROC change near zero does not establish equivalence within a prespecified clinical margin.
- **E1 / E9 / E12 were not executed:** There is no independently recruited external validation cohort, no native ARM physical device, and no prospective clinical outcome study.
- **Privacy:** This report and figures are made only from allowlisted aggregate and per-context-draw metrics; no clinical rows, raw patient predictions, or model weights were loaded. Review company disclosure rules before putting these findings into a public GitHub repository.

## Primary AUROC contrasts (positive favors model A)

| Phase | Model A | Model B | Effect, pp | 95% cluster interval, pp | Exact sign-flip p | Holm p (16 AUROC contrasts) | Cohorts |
|---|---|---|---:|---|---:|---:|---:|
| E2 | E2_postln | E2_reference | -1.372 | [-2.832, -0.061] | 0.1250 | 1.0000 | 7 |
| E2 | E2_no_class_aug | E2_reference | -2.408 | [-4.924, -0.349] | 0.1094 | 1.0000 | 7 |
| E2 | E2_no_sign_aug | E2_reference | -1.330 | [-2.424, -0.096] | 0.1094 | 1.0000 | 7 |
| E2 | E2_no_missing_indicator | E2_reference | +0.088 | [-1.695, +1.817] | 0.9219 | 1.0000 | 7 |
| E2 | E2_cosine | E2_reference | +1.094 | [-0.168, +2.346] | 0.1562 | 1.0000 | 7 |
| E5 | tiny_generic | tabpfn_v2_default | -0.328 | [-3.251, +2.765] | 0.7969 | 1.0000 | 7 |
| E5 | tiny_mixture | tabpfn_v2_default | -1.070 | [-2.867, +1.252] | 0.3750 | 1.0000 | 7 |
| E6 | context_cv_softmax | uniform | +0.123 | [-0.062, +0.358] | 0.4219 | 1.0000 | 7 |
| E6 | context_cv_softmax | context_cv_winner | +0.770 | [+0.434, +1.053] | 0.0312 | 0.5000 | 7 |
| E6 | context_cv_softmax | fixed_v2_mixture | +1.420 | [+0.662, +2.107] | 0.0312 | 0.5000 | 7 |
| E7 | E7_maternal_000 | E7_maternal_070_reference | +1.182 | [-2.019, +3.736] | 0.4688 | 1.0000 | 7 |
| E7 | E7_maternal_025 | E7_maternal_070_reference | +1.106 | [-1.569, +3.485] | 0.4375 | 1.0000 | 7 |
| E7 | E7_maternal_050 | E7_maternal_070_reference | +1.215 | [-1.531, +3.803] | 0.4219 | 1.0000 | 7 |
| E7 | E7_maternal_100 | E7_maternal_070_reference | -4.328 | [-6.541, -2.167] | 0.0312 | 0.5000 | 7 |
| E11 | E11_step10000 | E11_step5000 | +0.570 | [-0.951, +2.472] | 0.6719 | 1.0000 | 7 |
| E11 | E11_step20000 | E11_step5000 | +0.856 | [-1.618, +3.156] | 0.5156 | 1.0000 | 7 |

## Quantization crossover by context

| Context | Paired draws | INT8/FP32 p50 geometric ratio | 95% cohort bootstrap interval | % of draws where INT8 was faster |
|---:|---:|---:|---|---:|
| 16 | 152 | 1.036 | [1.023, 1.051] | 3.3% |
| 32 | 159 | 1.057 | [1.051, 1.064] | 1.3% |
| 64 | 160 | 1.019 | [0.984, 1.048] | 26.2% |
| 128 | 100 | 0.952 | [0.939, 0.965] | 100.0% |
| 256 | 60 | 0.945 | [0.932, 0.957] | 100.0% |
| 512 | 40 | 0.933 | not estimated (2 cohorts) | 100.0% |

## Figures

**Paper 1 — Architecture, maternal-prior mixing and retrospective transfer**

- P1_F01: paired cross-cohort AUROC transfer forest with 95% cohort resampling intervals.
- P1_F02: eight-task model comparison with paired dots (VAT outcomes share a source).
- P1_F03: controlled training-arm forest.
- P1_F04: maternal-prior ratio response across seven source cohorts.
- P1_F05: context-only expert routing forest.
- P1_F06: training-step budget versus context-size learning curves.
- P1_F07: robustness to synthetic missingness/noise/class imbalance, cohort-level intervals.

**Paper 2 — CPU efficiency and shape-specific ONNX compression**

- P2_F01: ECDF of matched CPU latency across profiles.
- P2_F02: CPU matched paired TabPFN v2 versus tiny-mixture latency.
- P2_F03: observed CPU latency–RSS trade-off.
- P2_F04: INT8 versus FP32 paired p50 latency scatter.
- P2_F05: context-dependent INT8 latency crossover.
- P2_F06: model-size compression versus AUROC change for 34 graph pairs.

All plots are supplied as 260-dpi PNG and editable vector SVG. Supplementary CSV tables contain paired cohort and task effects, all four scoring metrics, and per-draw **metric differences** (not patient records or original per-patient predictions).

## Suggested paper claims (appropriately limited)

**Paper 1:** *Controlled Synthetic-Prior Design and Retrospective Clinical Transfer in Small Tabular Prior-Data-Fitted Networks*. Emphasize 11 completed controlled training arms, paired retrospective comparisons over seven source cohorts, heterogeneous rather than monotonic prior-mixing effects, and absence of independently recruited external validation.

**Paper 2:** *CPU Inference and Shape-Specific INT8 Quantization Trade-offs for Compact Tabular Prior-Data-Fitted Networks*. Emphasize genuine x86 CPU matched benchmarking, model-size reduction, context-dependent speed crossover, and limits of offline ONNX evidence. Do not claim validated ARM/Android deployment or clinical safety.

## Reproducibility

The full code is included as `nmpfn_papers_analysis.py` in the analysis ZIP. Rerunning it against the exact SHA256-verified input ZIP regenerates the tables, figures, and report. Reporting, inferential tests and plots do not require raw clinical records.
