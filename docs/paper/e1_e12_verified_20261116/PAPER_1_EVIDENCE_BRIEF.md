# Paper 1 — Architecture, synthetic prior mixtures and retrospective transfer

**Working title:** Controlled Synthetic-Prior Design and Retrospective Clinical Transfer in Small Tabular Prior-Data-Fitted Networks

**Study basis:** Completed SageMaker E2, E5, E6, E7, E8 and E11 studies on the same frozen clinical tasks. The 8 tasks represent 7 underlying source cohorts, because VAT GDM and VAT Delivery are two outcomes from the same source. This is *not* an independent external-validation study. All statistics below were calculated from the verified, metrics-only research ZIP for SageMaker job `nmpfn-eval-20261116-164544`.

## Results-oriented abstract draft

**Background.** Small prior-data-fitted tabular networks are potential alternatives to larger pretrained tabular foundation models, but their synthetic-prior design choices and robustness in clinical tabular tasks require controlled evaluation. **Methods.** We analyzed completed controlled training comparisons and frozen retrospective evaluations over eight maternal/health-related tabular prediction tasks from seven source cohorts. Comparisons matched dataset, context length and context draw; repeated draws over the same held-out participants were aggregated within task and source cohort. We report unweighted source-cohort effects, percentile source-cohort bootstrap intervals, and exploratory exact sign-flip tests with Holm correction for 16 AUROC model comparisons. **Results.** Tiny mixture minus official TabPFN v2 AUROC averaged **−1.07 percentage points** (95% source-cohort bootstrap interval **−2.87 to +1.25**), and tiny generic minus TabPFN v2 averaged **−0.33 points** (−3.25 to +2.76). The response to maternal-prior fraction was non-monotonic: the 0%-prior arm exceeded the 70%-reference by **+1.18 points** (−2.02 to +3.74), while the 100%-prior arm differed by **−4.33 points** (−6.54 to −2.17), but this latter exploratory comparison did not survive Holm adjustment (adjusted p=0.50). Context CV softmax routing exceeded uniform weighting by only **+0.12 points** (−0.06 to +0.36). **Conclusions.** Synthetic-prior choices produced heterogeneous retrospective effects across sources. This study provides controlled comparisons, not established predictive superiority or independently validated clinical utility.

## Evidentiary claims that the data support

1. **Controlled training arms** (E2): architecture/augmentation/schedule variants differ from the reference, but not one of the five AUROC arm comparisons survived familywise adjustment across the 16 exploratory contrasts. The concise description should be *observed transfer heterogeneity*, not mechanistically proven ablations of unrelated factors.
2. **Transfer to previously examined tasks** (E5): neither tiny generic nor tiny mixture has demonstrated across-source AUROC superiority to TabPFN v2. Both approaches have task-specific strengths and weaknesses. The primary comparator uses precisely matched context draws, with source-cohort rather than context-draw uncertainty.
3. **Patient bootstrap** (E5): the 906 provided aggregate binary outcome comparisons summarize bootstrap intervals computed from held-out patient predictions. Eighty-seven intervals exclude zero individually, but these are dependent repeated analyses and **not 87 independent discoveries**. The metrics-only bundle cannot independently recompute the original patient-level resamples.
4. **Context-only expert routing** (E6): CV-softmax versus uniform effect is small (+0.12 AUROC pp). CV-softmax exceeds the winner and fixed-mixture baselines by +0.77 and +1.42 pp, respectively, in exploratory source-equal means (both nominal sign-flip p=0.03125; both Holm p=0.50). Do not confuse routing differences with randomized clinical intervention effects.
5. **Maternal-prior proportions** (E7): no monotonic benefit of more maternal-prior examples. At the 100% mixture, lower retrospective AUROC was observed than for the 70% reference. This is not proof the 100% setting is inherently worse for every source/task.
6. **Retrospective stress tests** (E8): Gaussian noise with amplitude 0.25 times each context feature standard deviation lowered source-equal AUROC by about 0.37 points for tiny mixture and 2.19 points for TabPFN v2 relative to each method's clean score; these are artificial perturbations of frozen data, not a new clinical distribution.
7. **Training budget** (E11): 20,000 vs 5,000 steps had an exploratory source-equal mean difference of +0.86 AUROC points (95% cluster interval −1.62 to +3.16), not proof of consistent gains with longer pretraining.

## Paper 1 figure plan

| Main-figure ID | Figure | Scientific function |
|---|---|---|
| P1_F01 | Transfer forest, tiny vs TabPFN v2 | Primary non-superiority finding with seven-cohort uncertainty |
| P1_F02 | Task-level paired AUROC | Displays task heterogeneity and prevents misleading pooled claims |
| P1_F03 | Controlled training-arm forest | Shows effects of alternative synthetic pretraining specifications |
| P1_F04 | Maternal-prior fraction response | Demonstrates non-monotonic relationship across source cohorts |
| P1_F05 | Context routing forest | Contrasts CV-softmax versus fixed, uniform and winner rules |
| P1_F06 | Training budget × context | Summarizes budget/context scaling behavior |
| P1_F07 | Retrospective stress response | Compares missingness, noise and minority-class stress |

## Limitations and disclosure boundary

This evidence uses previously examined frozen retrospective test sources and repeated context draws on the same participants; none of E1 independent source validation, E9 physical ARM deployment, or E12 prospective clinical validation was completed. AUROC uncertainty across seven source cohorts does not substitute for clinical population-level confidence, independent model selection freeze, calibration assessment on new cohorts, or prospectively validated clinical outcomes. No novelty priority over prior publications is claimed without literature review. All report/figure sharing requires compliance with the organization's research disclosure and data governance rules.
