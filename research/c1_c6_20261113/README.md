# nanoMaternalPFN C1-C6: Full Measured Research Analysis
**Evaluation of context-only experts, synthetic priors, Tiny architecture, distillation, training budget and maternal-task mixing**

**Analysis date:** 15 November 2026. **Source:** user-provided completed SageMaker research bundle. **Evidence standard:** measured observations only; exploratory retrospective evidence.

## 1. Executive conclusion

The complete SageMaker job finished successfully and the supplied model and output archives match their recorded SHA-256 hashes. The six experimental directions were implemented and measured. The best new configuration on the eight prediction tasks is the **three-expert Adaptive Tiny**, with **macro AUROC 0.7075**, compared with **0.7001** for **TabPFN v2 Default**. The apparent eight-task gain is +0.00739, but its **seven-source-cohort-weighted paired gain is +0.00355 (95% descriptive cluster bootstrap interval -0.0200 to +0.0314)**, because the two VAT tasks share one source cohort. A seven-cohort sign-flip reference yields p = 0.844, interpreted as exploratory rather than a confirmatory randomized test. There is **no established clinical superiority**.

The 3-expert result is not an all-metric win: macro accuracy **0.7705** versus **0.7868**, Brier **0.3355** versus **0.3158**, and ECE15 **0.1045** versus **0.0910** all favor TabPFN v2 Default. The three-expert option shows the clearest AUROC advantage at labeled-context sizes 16-64; larger-context comparisons favor TabPFN on the available (different) subset of tasks.

The v3 robust maternal prior, gated Tiny encoder, and student distillation did **not** establish a consistent aggregate improvement. Longer pretraining has the most consistent **synthetic** support: 25,000 steps improved common-probe log loss relative to 2,500 steps for **40/40** matched training trajectories. Intermediate maternal/generic task mixes also outperformed either pure source on the chosen synthetic probes.

## 2. Data integrity and execution provenance

- AWS job: `nanomaternalpfn-allc1c6-20261113-135846`; training instance: **NVIDIA L4 (`ml.g6.2xlarge`)**; runtime: **34.14 hours**, from 13 November 16:57 WAT to 15 November 03:05 WAT.
- All recorded SageMaker phases are complete. Output and model tarball SHA-256 digests independently match the included provenance file.
- Synthetic factorial: **40 actual training trajectories**, four recorded budget snapshots each, giving **160 measured configurations**, not 160 independent training histories. Total trajectory wall time recorded in snapshots: **31.54 hours**, not a separate inference metric.
- Distillation: **25,000 optimizer steps**, **800,000 synthetic task presentations** and 100 held-out synthetic validation records at 250-step intervals.
- Clinical benchmark: **10,736 method-draw rows**, **16 methods**, **671 matched context draws per method**, eight prediction tasks drawn from seven source cohorts. All 128 task-by-method cells have records; AUROC scores and recorded times are finite.
- Software and hardware: PyTorch 2.5.1+cu124, CUDA 12.4, NVIDIA L4, TabPFN Python package 9.2.0, XGBoost 3.2.0, LightGBM 4.7.0 (as reported by the measurement bundle).

## 3. Complete clinical benchmark: all 16 methods

These are **equal-weight eight-task macro means**. Higher AUROC and accuracy are better; lower Brier and ECE15 are better. `fit_ms` and `predict_ms` are task-averaged measurements from the frozen study, not independent edge-device benchmarks.

| Method | AUROC | Accuracy | Brier | ECE15 | Fit ms | Predict ms |
|---|---:|---:|---:|---:|---:|---:|
| Adaptive Tiny (3 experts) | 0.7075 | 0.7705 | 0.3355 | 0.1045 | 36.6 | 31.9 |
| Adaptive Tiny (4 experts) | 0.7056 | 0.7707 | 0.3365 | 0.1068 | 48.1 | 42.3 |
| Adaptive Base (4 experts) | 0.7035 | 0.7773 | 0.3278 | 0.0977 | 89.8 | 92.0 |
| Adaptive Base (3 experts) | 0.7035 | 0.7764 | 0.3291 | 0.1024 | 68.1 | 69.2 |
| TabPFN v2 Default | 0.7001 | 0.7868 | 0.3158 | 0.0910 | 53.1 | 154.6 |
| Adaptive Tiny (2 experts) | 0.6984 | 0.7646 | 0.3431 | 0.1054 | 25.0 | 21.0 |
| Adaptive Base (2 experts) | 0.6952 | 0.7670 | 0.3382 | 0.0972 | 45.4 | 45.9 |
| TabPFN v2 Single | 0.6949 | 0.7832 | 0.3213 | 0.0964 | 32.6 | 23.1 |
| Original Tiny mixture | 0.6918 | 0.7603 | 0.3502 | 0.1181 | 0.3 | 10.9 |
| Original Base mixture | 0.6913 | 0.7591 | 0.3432 | 0.1100 | 0.6 | 23.3 |
| Random forest | 0.6898 | 0.7669 | 0.3332 | 0.1092 | 153.8 | 7.2 |
| Distilled Tiny student | 0.6841 | 0.7581 | 0.3554 | 0.1212 | 0.3 | 11.3 |
| Logistic regression | 0.6808 | 0.7682 | 0.3464 | 0.1219 | 3.0 | 0.5 |
| Selected single Tiny* | 0.6796 | 0.7643 | 0.3512 | 0.1163 | 0.3 | 11.0 |
| XGBoost | 0.6630 | 0.7466 | 0.3951 | 0.1657 | 26.1 | 0.9 |
| LightGBM | 0.6094 | 0.7561 | 0.3652 | 0.1078 | 15.0 | 2.3 |

**Interpretation:** Ranking discrimination, thresholded accuracy and probability calibration are different objectives. The new 3-expert Tiny is the top point estimate for AUROC, but TabPFN v2 Default has the best macro accuracy, Brier and ECE15 among these two primary contenders. The class distributions and number of classes differ across tasks; do not interpret the global Brier score as patient-level calibration validation.

## 4. Paired AUROC effects, uncertainty and source-cohort dependence

For each method comparison, match every observation by (task, context size, seed), average draw differences within each task, combine VAT GDM + VAT Delivery within one VAT cohort, and then average seven source-cohort effects. Bootstrap intervals resample these **seven cohort-level effects**, with 10,000 draws in the published bundle and 10,000 independently recomputed for the below table. The intervals are **descriptive**, not external-validation confidence intervals.

| Paired AUROC contrast | 8-task mean delta | 7-cohort mean delta | Descriptive 95% interval | Cohorts won |
|---|---:|---:|---:|---:|
| Adaptive Tiny (3 experts) - TabPFN v2 Default | +0.0074 | +0.0036 | [-0.0200, +0.0314] | 3/7 |
| Adaptive Tiny (3 experts) - Adaptive Tiny (2 experts) | +0.0091 | +0.0077 | [-0.0010, +0.0150] | 6/7 |
| Adaptive Tiny (4 experts) - Adaptive Tiny (3 experts) | -0.0019 | -0.0028 | [-0.0089, +0.0028] | 4/7 |
| Adaptive Base (3 experts) - TabPFN v2 Default | +0.0034 | +0.0030 | [-0.0151, +0.0278] | 4/7 |
| Adaptive Base (4 experts) - TabPFN v2 Default | +0.0034 | +0.0031 | [-0.0150, +0.0282] | 4/7 |
| Distilled Tiny student - TabPFN v2 Default | -0.0160 | -0.0193 | [-0.0506, +0.0223] | 2/7 |
| Selected single Tiny* - TabPFN v2 Default | -0.0206 | -0.0193 | [-0.0520, +0.0268] | 1/7 |

The primary contrast has a leave-one-cohort-out effect range of **-0.0075 to +0.0109**. Thus the direction depends on which cohort is represented. The two-sided exact sign-flip reference p = **0.8438** for the seven cohort effects; because model selection and clinical-data inspection were iterative, this **is not a preregistered p-value**. No formal noninferiority or equivalence margin was prespecified.

A key distinction: simply subtracting 0.7075 - 0.7001 gives **+0.0074** in eight-task macro AUROC; that double-weights the VAT source. Equal weighting across the seven source cohorts yields only **+0.0036**. They are both descriptive but answer different weighting questions.

## 5. Per-task heterogeneity

| Prediction task | 3-expert Tiny | TabPFN Default | AUROC difference |
|---|---:|---:|---:|
| cardiotocography | 0.8980 | 0.9195 | -0.0215 |
| ctu_cord_acidemia | 0.5550 | 0.5496 | +0.0054 |
| low_birth_weight | 0.7469 | 0.6770 | +0.0699 |
| pima_diabetes | 0.8217 | 0.8291 | -0.0074 |
| tpehg_preterm | 0.5344 | 0.5497 | -0.0153 |
| uci_maternal_risk | 0.7748 | 0.8153 | -0.0405 |
| vat_delivery | 0.6176 | 0.5769 | +0.0407 |
| vat_gdm | 0.7117 | 0.6838 | +0.0279 |

The 3-expert method wins in **four of eight tasks**: low birth weight, VAT Delivery, VAT GDM, and CTU Cord Acidemia. It loses in four: cardiotocography, Pima Diabetes, TPEHG Preterm, and UCI Maternal Risk. After merging the VAT endpoints, it wins only **three of seven source cohorts**. CTU cord acidemia (AUROC 0.5550) and TPEHG preterm (0.5344) remain close to chance on this benchmark; clinical readiness cannot be inferred from the global mean.

## 6. Context size and the C1 low-context hypothesis

| Context n | Distinct tasks at n | 3-expert Tiny AUROC | TabPFN Default AUROC | Delta |
|---|---:|---:|---:|---:|
| 16 | 8 | 0.6632 | 0.6543 | +0.0089 |
| 32 | 8 | 0.7017 | 0.6861 | +0.0156 |
| 64 | 8 | 0.7216 | 0.7096 | +0.0119 |
| 128 | 5 | 0.7787 | 0.7907 | -0.0120 |
| 256 | 3 | 0.8617 | 0.8953 | -0.0336 |
| 512 | 2 | 0.8948 | 0.9247 | -0.0299 |

Across labeled contexts **16/32/64**, all eight tasks contribute: equal-task AUROC gain is **+0.0120**; seven-cohort effect **+0.0088** with descriptive interval **[-0.0127, +0.0345]**. At contexts 128+, only five tasks have data; the pooled source-cohort difference is **-0.0144** on that different subset. The six-row context table is **not a common-eight-task longitudinal curve**, because larger-context tasks drop out.

## 7. C1: Frozen multi-expert adaptive selection

Three Tiny experts outperform the original two-expert Adaptive Tiny in eight-task AUROC by **+0.0091**, and by **+0.0077** across source cohorts (descriptive 95% cluster interval **-0.0010 to +0.0150**). Six of seven source cohorts favor the 3-expert variant over the 2-expert variant. The fourth Tiny expert does not improve overall AUROC: **0.7056** versus **0.7075**, with four-versus-three cohort effect **-0.0029** (interval **-0.0089 to +0.0028**). Three- and four-expert Base variants score around **0.7035** AUROC and do not outperform three-expert Tiny on this eight-task aggregate. All expert weights are selected from labeled context-only cross-validation; however, the bundle does **not** include per-context expert-weight diagnostics, so we cannot explain the selected weights on individual clinical tasks.

## 8. C2/C3/C5/C6: Full synthetic factorial findings

All 160 configurations were evaluated on the same two held-out **synthetic** common probes (v2 and v3_robust, each with 70% maternal task mixture). The outcome is held-out probe log loss; **lower is better**. These are paired factor comparisons across different trained configurations, using one prespecified training-seed assignment, not repeated independent training replications or clinical AUROC effects.

| Matched synthetic contrast | Mean change in log loss | Favor first condition | Pairs |
|---|---:|---:|---:|
| C2: v3 robust SCM - v2 SCM | +0.00116 | 32/80 | 80 |
| C3: gated encoder - linear | +0.00043 | 43/80 | 80 |
| C3: robust normalization - standard | +0.00136 | 30/80 | 80 |
| C5: 25k steps - 5k steps | -0.01736 | 38/40 | 40 |
| C5: 25k steps - 2.5k steps | -0.02485 | 40/40 | 40 |
| C6: 50% maternal - 0% | -0.05084 | 32/32 | 32 |
| C6: 50% maternal - 100% | -0.05017 | 32/32 | 32 |
| C6: 70% maternal - 50% | +0.00196 | 13/32 | 32 |

**C2 interpretation:** The robust synthetic prior differs from the v2 prior by +0.00116 log-loss on average (worse; 32/80 matched pairs favor robust). This does not measure clinical v3 superiority. **C3 interpretation:** Gating yields +0.00043 on average (worse, although 43/80 pairs favor gated), while robust context normalization yields +0.00136 on average (worse, although it helps in 30/80 pairs). No consistent main-effect gain appears. **C5:** 25k steps improve mean common-probe log loss by -0.02485 vs 2.5k in all 40 matched trajectories, and by -0.01736 vs 5k in 38/40. **C6:** 50% maternal is -0.05084 vs pure generic and -0.05017 vs pure maternal, each in all 32 matched pairs; 70% is slightly worse on average (+0.00196) than 50%, although it contains the single top-ranked configuration. These mixture results are conditional on a synthetic validation distribution that itself contains 70% maternal tasks.

### The actually selected single Tiny checkpoint (important naming correction)

The configuration selected by lowest common-probe loss is **v2 prior**, **70% maternal mixture**, **25,000 steps**, **linear feature encoder**, and **robust context normalization**, with common-probe log loss **0.622509**. The runner nevertheless saved that checkpoint under the filename `v3_selected_tiny.best.inference.pt`. **The filename is misleading: this selected checkpoint is not trained on the v3 robust SCM.** The second-ranked candidate is also v2 (50% maternal, linear encoder, robust normalization, 25k steps). These two separately trained v2 candidates served as the frozen distillation teachers.

## 9. C4: 25,000-step distilled Tiny student

The student uses a gated Tiny representation with robust context normalization, **366,147 parameters**, and is stored as a **1.49 MB** serialized checkpoint. Student validation attained its best recorded synthetic loss **0.5560 at step 17,500**; loss at the final step was **0.5638**. The best-validation checkpoint was used for clinical evaluation; the training process completed all 25,000 requested steps.

The student attains **0.6841 macro AUROC**, compared with **0.6796** for the selected single Tiny checkpoint, **0.6918** for the original Tiny mixture, **0.7075** for three-expert Adaptive Tiny, and **0.7001** for TabPFN v2 Default. Thus distillation did **not** preserve the best ensemble AUROC or beat the original Tiny mixture on the aggregate. The student is a real single-checkpoint model; the three-expert adaptive method is not, and its deployment footprint cannot be equated with the student checkpoint size.

## 10. Resource efficiency measured inside this benchmark

| Model | Fit ms | Full test-set predict ms | Peak PyTorch GPU allocation MB |
|---|---:|---:|---:|
| Adaptive Tiny (3 experts) | 36.6 | 31.9 | 20.7 |
| Adaptive Tiny (4 experts) | 48.1 | 42.3 | 22.1 |
| Adaptive Tiny (2 experts) | 25.0 | 21.0 | 19.3 |
| TabPFN v2 Default | 53.1 | 154.6 | 75.2 |
| TabPFN v2 Single | 32.6 | 23.1 | 75.2 |
| Original Tiny mixture | 0.3 | 10.9 | 17.8 |
| Selected single Tiny* | 0.3 | 11.0 | 17.8 |
| Distilled Tiny student | 0.3 | 11.3 | 17.9 |

In the matched study, three-expert Tiny averages **31.9 ms** for a full held-out test-set prediction, versus **154.6 ms** for TabPFN v2 Default (about **4.85x** lower measured wall time in this protocol). Its fit time is **36.6 vs 53.1 ms**. However, these are **per-task-averaged query-set timings**, not per-patient latency, and the methods may implement different internal ensembles. The recorded PyTorch GPU peak allocations are operation-specific and **not total serving VRAM**. The selected single Tiny checkpoint is **1.45 MB / 356,547 parameters**; the distilled Tiny student is **1.49 MB / 366,147 parameters**. The full three-expert adaptive checkpoint footprint was not included in the output bundle and is not measured here.

## 11. Statistical and clinical interpretation limits

1. **Exploratory retrospective performance.** These real clinical datasets had previously been inspected during model development; selection of the best of multiple variants here is not a locked prospective confirmatory test. The observed top ranking is susceptible to selection bias and multiple comparisons.
2. **Only seven independent source cohorts.** Repeated context draws and multiple clinical endpoints from VAT are correlated. Cluster-bootstrap uncertainty is sensitive to the seven source cohorts; it does not estimate uncertainty for new patients or new hospitals.
3. **No patient-level paired predictions in the ZIP.** Raw records include per-draw aggregate metrics, not individual ground-truth labels and predicted probabilities. Therefore patient-level DeLong confidence intervals, patient-level subgroup safety audit, calibration curves or decision-curve analysis cannot be reconstructed faithfully from this bundle.
4. **No proof of clinical safety or calibration equivalence.** Default TabPFN v2 is better calibrated in reported ECE15 and Brier averages. Weak CTU and preterm discrimination indicates clinically important heterogeneity, not a universally deployable model.
5. **Synthetic prior results are not real-data causal ablations.** The factorial holds many parameters matched and uses common synthetic probes, but models were not repeatedly retrained over independent seeds and only the synthetic-selected single Tiny entered the eight-task clinical benchmark.
6. **Context sizes differ by task.** Four/eight tasks may be missing above n=64, so improvements across context budgets cannot be interpreted without balancing task coverage.
7. **No noninferiority margin was prespecified.** A difference close to zero or a broad interval crossing zero cannot be interpreted as equality, equivalence or noninferiority.

## 12. Evidence-aligned research claims

**Supported:** "In an exploratory eight-task, seven-source-cohort benchmark, a context-only three-expert nanoMaternalPFN Tiny ensemble achieved the highest measured macro AUROC (0.7075), compared with TabPFN v2 Default (0.7001), with source-cohort paired difference +0.0036 (descriptive 95% bootstrap interval -0.0200 to +0.0314). Relative AUROC gains were concentrated in the low-context setting; default TabPFN v2 achieved better macro accuracy, Brier and ECE15."

**Also supported:** "On common held-out synthetic probes, extending pretraining from 2,500 to 25,000 optimizer steps improved loss for all 40 matched training trajectories, while mixed maternal/generic priors outperformed pure-prior endpoints on the evaluated synthetic mixture."

**Not supported:** "nanoMaternalPFN significantly or consistently beats TabPFN v2 across clinical settings"; "the robust v3 SCM made the best clinical model"; "a 1.45 MB model achieved the three-expert AUROC"; "the distilled student matched its teacher"; "calibration is better than TabPFN"; "independent confirmatory superiority was demonstrated".

## 13. Recommendation and next evidence gate

Freeze this completed C1-C6 experiment as an exploratory comparative study. Present the three-expert Tiny as the leading **AUROC-oriented low-context research configuration**, with its calibration and dataset-level weaknesses in the abstract and limitations. Keep the standalone Tiny student as a separate efficiency candidate (not an equivalent-accuracy replacement). Do **not** claim clinical superiority until a prespecified, genuinely independent evaluation including calibration and relevant maternal-safety subgroup analysis confirms the effect. Preserve the frozen test-set protocol, checksum manifest, training trajectories, all raw draws and model files as the reproducibility record. No additional AWS training is required to describe the completed measurements reported here.

## Reproducibility appendix: data and recomputation

- Original artifacts: `measured/real_data_all_draws.csv`, `measured/measured_synthetic_training.json`, `measured/common_probe_ranking.json`, `measured/distillation_measured.json`, `models/*.pt` and the S3 provenance JSON included in the uploaded ZIP.
- Recomputed files: `00_recomputed_integrity_and_summary.json` through `13_student_distillation_loss_history.csv`, plus figures and `recompute_analysis.py`, included in the downloadable derived-data ZIP.
- Descriptive paired intervals here use 10,000 cluster bootstrap draws with a deterministic contrast-specific seed. Exact sign-flip references enumerate all 2^7 cluster sign assignments; they are not adjusted for post-selection multiple testing. Use independent cohort bootstrap only as an exploratory stability check.
- No synthetic or clinical score was imputed, forecast or substituted for a missing model result. All 10,736 raw draw records have been reprocessed independently from the source bundle.
