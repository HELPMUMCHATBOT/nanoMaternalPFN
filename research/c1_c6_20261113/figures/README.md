# nanoMaternalPFN C1–C6 | Publication-style research figures

**Source:** Measured SageMaker job `nanomaternalpfn-allc1c6-20261113-135846`, with 10,736 real-world evaluation rows, 160 synthetic configuration/budget observations, and 100 held-out distillation loss records.

**All eight figures below are committed as SVG vector files**, visible directly in GitHub and editable in vector-graphics applications. No pie charts or bar charts.

## Figure 1. Paired source-cohort forest plot

![Figure 1: Paired source-cohort forest plot](./01_paired_auroc_effects.svg)

*Seven-source-cohort paired AUROC differences; descriptive 95% cluster bootstrap.* [Open standalone vector figure](./01_paired_auroc_effects.svg).

## Figure 2. Clinical task heterogeneity

![Figure 2: Clinical task heterogeneity](./02_dataset_effects.svg)

*Signed eight-task AUROC differences versus TabPFN v2 Default.* [Open standalone vector figure](./02_dataset_effects.svg).

## Figure 3. Labeled-context scaling

![Figure 3: Labeled-context scaling](./03_context_size_curves.svg)

*AUROC response and explicit changing task coverage at large contexts.* [Open standalone vector figure](./03_context_size_curves.svg).

## Figure 4. Performance–latency trade-off

![Figure 4: Performance–latency trade-off](./04_latency_tradeoff.svg)

*Equal-cohort macro AUROC versus L4 full test-set prediction time.* [Open standalone vector figure](./04_latency_tradeoff.svg).

## Figure 5. Discrimination and calibration

![Figure 5: Discrimination and calibration](./05_discrimination_calibration.svg)

*Four metrics: AUROC, accuracy, Brier, ECE15.* [Open standalone vector figure](./05_discrimination_calibration.svg).

## Figure 6. Synthetic prior mixture and step budgets

![Figure 6: Synthetic prior mixture and step budgets](./06_synthetic_budget_mixture.svg)

*160 configuration-budget observations grouped by training steps and maternal-prior fraction.* [Open standalone vector figure](./06_synthetic_budget_mixture.svg).

## Figure 7. Matched v2 versus robust-v3 prior

![Figure 7: Matched v2 versus robust-v3 prior](./07_robust_prior_matched.svg)

*80 matched synthetic configurations, evaluated on common probes.* [Open standalone vector figure](./07_robust_prior_matched.svg).

## Figure 8. Distillation convergence

![Figure 8: Distillation convergence](./08_distillation_convergence.svg)

*100 validation records across 25,000 student optimizer steps.* [Open standalone vector figure](./08_distillation_convergence.svg).

## Reproduction and interpretation

- [Measured raw draw records](../measured/real_data_all_draws.csv); [complete eight-task retrospective report](../README.md).
- [Paired cluster-bootstrap contrasts](../tables/06_paired_cluster_bootstrap_and_signflip.csv), [per-task mean differences](../tables/07_auroc_dataset_differences.csv), and [context-level means](../analysis/context_measured_leaderboard.csv).
- [160 synthetic model-budget observations](../tables/10_full_160_candidate_common_probe_ranking.csv) and [distillation loss history](../tables/13_student_distillation_loss_history.csv).
- The paired forest intervals are **descriptive** across seven source cohorts, **not confirmatory clinical confidence intervals**. VAT GDM and VAT Delivery share one cohort.
- Above 64 labeled examples, context curves are averages of **different subsets of tasks**.
- L4 runtime is measured full-test-set GPU inference, not edge/mobile or per-patient latency.
- Synthetic priors were compared using synthetic common-probe losses, not causal effects on clinical outcomes.
- For a complete downloadable set of publication-resolution PNG and vector PDFs plus plotting source, see the companion `nanomaternal_research_figures_v2.zip` shared in the research conversation.

