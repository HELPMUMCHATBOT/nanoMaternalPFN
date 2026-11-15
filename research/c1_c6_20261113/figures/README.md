# nanoMaternalPFN C1–C6 | Publication-quality research figures

These are the full 300-DPI Matplotlib plots, NOT the simplified hand-drawn SVG approximations.
GitHub embeds each high-resolution PNG for reliable display; vector PDF and SVG are linked.
All results are retrospective/exploratory and must not be interpreted as clinical superiority.

## Figure 1. Paired source-cohort AUROC effects

![Paired source-cohort AUROC effects](./01_paired_auroc_effects.png)

[300-DPI PNG](./01_paired_auroc_effects.png) | [Vector PDF](./01_paired_auroc_effects.pdf) | [Editable SVG](./01_paired_auroc_effects.svg)

## Figure 2. Clinical task heterogeneity

![Clinical task heterogeneity](./02_dataset_effects.png)

[300-DPI PNG](./02_dataset_effects.png) | [Vector PDF](./02_dataset_effects.pdf) | [Editable SVG](./02_dataset_effects.svg)

## Figure 3. Labeled-context performance

![Labeled-context performance](./03_context_size_curves.png)

[300-DPI PNG](./03_context_size_curves.png) | [Vector PDF](./03_context_size_curves.pdf) | [Editable SVG](./03_context_size_curves.svg)

## Figure 4. Inference-quality versus latency

![Inference-quality versus latency](./04_latency_tradeoff.png)

[300-DPI PNG](./04_latency_tradeoff.png) | [Vector PDF](./04_latency_tradeoff.pdf) | [Editable SVG](./04_latency_tradeoff.svg)

## Figure 5. Discrimination and calibration

![Discrimination and calibration](./05_discrimination_calibration.png)

[300-DPI PNG](./05_discrimination_calibration.png) | [Vector PDF](./05_discrimination_calibration.pdf) | [Editable SVG](./05_discrimination_calibration.svg)

## Figure 6. Training-budget and prior-mixture sweep

![Training-budget and prior-mixture sweep](./06_synthetic_budget_mixture.png)

[300-DPI PNG](./06_synthetic_budget_mixture.png) | [Vector PDF](./06_synthetic_budget_mixture.pdf) | [Editable SVG](./06_synthetic_budget_mixture.svg)

## Figure 7. Matched synthetic prior ablation

![Matched synthetic prior ablation](./07_robust_prior_matched.png)

[300-DPI PNG](./07_robust_prior_matched.png) | [Vector PDF](./07_robust_prior_matched.pdf) | [Editable SVG](./07_robust_prior_matched.svg)

## Figure 8. Student distillation learning curves

![Student distillation learning curves](./08_distillation_convergence.png)

[300-DPI PNG](./08_distillation_convergence.png) | [Vector PDF](./08_distillation_convergence.pdf) | [Editable SVG](./08_distillation_convergence.svg)

## Provenance and caveats

- 10,736 observed method/draw evaluations, 16 methods, 8 tasks and 7 source cohorts.
- Paired bootstrap intervals are descriptive across seven source cohorts, not confirmatory clinical intervals.
- Context-size coverage changes above 64; the population of tasks is not constant.
- Inference timings are measured full test-set predictions on L4, not single-patient/mobile latency.
- The so-called v3_selected_tiny checkpoint was selected from a v2 prior.
- Reproduce with: python scripts/31_render_c1_c6_figures.py
