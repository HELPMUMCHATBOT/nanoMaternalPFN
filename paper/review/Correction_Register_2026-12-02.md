# nanoMaternalPFN review and correction register

Updated 2 December 2026. The register covers the comments shared for the nanoMaternalPFN manuscript and the follow-up work they prompted. Repeated requests appear once. A completed experiment can yield an inconclusive result. The later DHS 2018 transfer result is in its own verified package, which postdates the compiled integrated preprints.

## Reviews received

| Review received | Main feedback |
|---|---|
| Short colleague message shared in chat | The manuscript was rich in benchmark results and empirical numbers and gave too little evidence about why the results occurred. |
| Colleague’s pre-submission peer review and revision plan, nine pages | Asked for a clearer use case, fair lightweight PFN comparisons, diagnosis of prior and calibration behavior, comparison with classical models, better cohort coverage, hardware evidence, and removal of submission artifacts. It assessed that draft at 4/10 for flagship ML main tracks, 5/10 for healthcare ML venues, and 7/10 for workshops. |
| Detailed conference-style review | Recognized efficiency, statistical hygiene, and reproducibility. Raised weaknesses in novelty, estimator-count comparability, calibration, adaptive setup costs, statistical power, provenance, and synthetic and distillation controls. Included section-by-section mathematical, numerical, and editorial corrections. |

Colleague’s PDF (review archive) · Detailed conference-style review (review archive)

## Major framing, comparisons, and calibration

| Review point | Corrections and evidence | Status |
|---|---|---|
| Benchmark-heavy narrative with insufficient explanation | Added concrete explanations supported by tree split diagnostics, support-fold setup timings, probe re-ranking, and the same-hardware distillation crossover. Marked proposed causes of residual calibration and simulator mismatch as hypotheses. | Revised and measured. Some mechanisms remain unresolved. |
| Unclear practical case for nanoMaternalPFN | Positioned standalone Tiny as a resource-efficient option worth evaluating for ranking at 16–64 labels. Reported accuracy, probability quality, and the conditions where a classical model is preferable. Distinguished models that reuse a frozen checkpoint from adaptive pools. | Revised |
| Preserve existing strengths | Retained cohort grouping, probability metrics, reproducible split and archive checks, and separate setup and warmed-query times. Kept the observed effects of class permutation, feature sign flips, normalization, and pure maternal pretraining visible as ablation findings. | Preserved |
| Incremental novelty relative to TabPFN, nanoTabPFN, Mitra, and CV ensembles | Framed the contribution around the empirical behavior of compact PFNs, maternal-prior mixtures, and discrimination, calibration, and cost trade-offs. Qualified claims for the feature gate and native missingness indicator. | Revised |
| Classical ML results were buried or overstated | Brought the matched classical comparison into the main text. On the 440 common 16–64-label draws, Tiny Generic AUROC was 0.6944 versus 0.6812 for tuned random forest. Random forest had better observed accuracy, Brier, and calibration error. Documented the logistic baseline and larger-context limits. | Revised and reanalyzed |
| Tuned prediction and fixed-setting timing were conflated | Distinguished the tuned accuracy experiment from the fixed-configuration timing run. Labeled full search-space sizes separately from the eight sampled configurations. Corrected classical imputation from median to mean. | Revised |
| Need paired estimates versus tuned classical models | Published paired AUROC, accuracy, Brier, and ECE contrasts with exploratory source intervals on 640 common draws and 440 at 16–64 labels. Archived draw keys and counts were used for matching. | Reanalyzed |
| 93.6× compared one Tiny with TabPFN Default on automatic estimator count | Logged eight fitted estimators for Default and one in the matched arm. On arm64, one-estimator TabPFN had 0.165× the Default warmed p50 and −0.47 percentage points AUROC. Tiny Generic had 0.091× the one-estimator p50, with an uncertain AUROC difference. | Measured on arm64. Matched x86-64 replication remains open. |
| Missing lightweight row-wise comparator | Evaluated the official TabSwift checkpoint with one inference view on 671 frozen draws and 102 matched CPU profiles. It scored 0.7037 AUROC, with uncertain AUROC differences versus both Tiny checkpoints. TabSwift had better observed probability metrics. Tiny warmed p50 was about 0.28× TabSwift at 16–64 labels. Reported the opposite timing direction at 512 labels on two settings. | Measured on arm64. Separate nanoTabPFN and TabPFN v1 CPU reruns were not conducted. |
| CatBoost was missing | Added CatBoost on the 640 common draws. AUROC was 0.6883, with an advantage over the rerun original XGBoost and LightGBM grids and a 1.52 pp deficit versus random forest. | Measured |
| Boosted trees appeared unable to split at low context sizes | Compared original and split-permissive settings. XGBoost and LightGBM improved AUROC by 4.69 and 5.57 pp at 16–64 labels. Their unsplit fit rates fell from 59.8% to 4.6% and 24.7% to 2.0%. ECE15 rose by 3.09 and 11.90 pp. | Measured |
| Standalone Tiny probability calibration was weak | Added fixed-task ECE curves, reliability-bin summaries, and signed confidence-gap data. On the fixed set through 512 labels, Tiny Mixture AUROC rose from 0.7726 to 0.8815 while ECE rose from 0.1213 to 0.1492. TabPFN Default ECE fell from 0.1051 to 0.0454. | Reanalyzed. Cause remains unresolved. |
| Cheap standalone recalibration had not been tested | Fit a temperature on out-of-fold support predictions only. Tiny Mixture ECE15 fell by 1.15 pp with an interval spanning zero. Accuracy was preserved. The Generic and Mixture setup ratios were 4.88× and 4.71×, with little warmed-query change. | Measured. A reliable calibration fix was not established. |
| Why the maternal prior impaired AUROC | Distinguished the standalone checkpoint comparison from the controlled prior sweep. Reported the −4.33 pp pure-maternal AUROC contrast and the opposite accuracy, Brier, and ECE pattern at 70%. Discussed feature mismatch and reduced diversity as competing explanations. | Partly addressed. No dedicated simulator-aligned task split or controlled decomposition of those causes. |
| Why uniform averaging helped and CV helped little | Added same-wrapper nested-pool contrasts, expert disagreement and error-recovery diagnostics, and context setup versus warmed-query estimates. The earlier three-expert weighting gain of +0.12 pp over uniform had an interval spanning zero. | Measured with bounded interpretation |
| Two- and three-expert historical setup times used different wrappers | Documented wrapper and temperature-setting differences. Held those settings fixed in new comparisons. Under uniform weighting, adding the third and fourth expert raised warmed p50 by 52% and 32%. | Measured on arm64 |
| Uniform weighting setup was estimated instead of measured | Profiled uniform and CV rules in the same wrapper. Raw CV setup was 5.17×, 5.08×, and 5.18× uniform setup for two, three, and four experts. Warmed-query ratios were close to one. | Measured on arm64 |
| Aggregation and temperature settings changed together across ensemble panels | Reported equal-source and historical equal-task summaries with their settings. Added six equal-source, temperature-on versus temperature-off comparisons holding the pool and weights fixed. ECE15 point estimates favored scaling, with all intervals crossing zero. | Corrected and measured |
| Distillation and pool-size results mixed historical summary conventions | Documented the earlier eight-task macro and seven-source summaries as separate protocols. Added matched seven-source pool and distillation comparisons. | Corrected and measured |

## Cohort, inference, robustness, and training corrections

| Review point | Corrections and evidence | Status |
|---|---|---|
| Only seven sources and low statistical resolution | Kept the source as the unit of analysis and made the exact-test floor explicit. With seven sources, the minimum raw two-sided sign-flip p-value is 2/128. The 16-way Holm floor is 0.25. Reported uncertainty and limits on equivalence claims. | Clarified. The nested reanalysis and smaller confirmatory hypothesis family suggested in review were not run. New retrospective cohorts were reported as separate evaluations. |
| Shared cohort and reused query records | Preserved the grouping of two PhysioNet maternal VAT outcomes into one source and documented repeated context draws over fixed query partitions. | Clarified |
| Context-budget curves change their task mix | Added fixed-task curves and tables for ceilings of 64, 128, 256, and 512 labels. Explained declining task coverage and the changing binary versus multiclass Brier composition. | Reanalyzed |
| Dated, small, or nonclinical tasks | Identified MASS birthwt as historical (59 held-out rows), PhysioNet VAT as a small shared cohort (40 held-out rows per endpoint in the frozen tables), UCI risk as a derived proxy, and Pima as a nonmaternal control. Added separate modern retrospective evaluations. | Revised and extended |
| Duplicate predictor rows and discordant labels | Audited all eight tasks. UCI Maternal Health Risk had 1,014 rows, 416 profiles, and 35 discordant profiles. CTU–UHB had 552 rows, 176 profiles, and 36 discordant profiles. Added matched row-weighted and profile-weighted results, retaining all labels within each profile. Explained uniform within-profile support sampling and limits of inferring patient identity. | Audited and measured |
| CTU–UHB header-only predictors were weak | Described observed near-chance discrimination as specific to the retained headers. | Clarified |
| Robustness only perturbed queries | Ran clean, context-only, query-only, and joint arms for missingness and Gaussian noise on 671 frozen draws. At 25% missingness, additionally corrupting context reduced AUROC by 1.28, 0.46, and 1.08 pp for Tiny Generic, Tiny Mixture, and TabPFN Default. | Measured. The causal explanation for model differences remains open. |
| Minority thinning averages included unchanged draws | Added the estimates for 595 actively thinned draws alongside all 640 eligible draws. | Reanalyzed |
| Discrimination obscured probability-quality trade-offs | Discussed the 70% prior’s best observed accuracy, Brier, and ECE in the controlled sweep. Reported opposing metrics at 20,000 updates and under the cosine schedule, including +0.86 pp AUROC and −4.55 pp accuracy at 20,000 updates. | Revised |
| Distillation was confounded by gate, scaling, replay, and selection step | Added a hard-label-only gated control under the same architecture, normalization, replay and training rule. Reported the initial L4/A10G difference and fixed it in a three-pair A10G replication. The replicated selected-checkpoint AUROC difference was −0.85 pp and the fixed-final difference +0.24 pp. | Measured |
| Original student comparison omitted the probability side of the trade-off | Added Brier, ECE15, and log loss on the same frozen draws. The later replication reported −1.52 pp ECE15 at selected steps and −0.05 pp at the fixed final step. | Measured |
| Both frozen teachers were not characterized | Identified their 70% and 50% maternal fractions and shared 25,000-update recipe. Scored both on 671 frozen draws. Teacher 2 minus Teacher 1 AUROC was +0.62 pp with a 95% interval of −0.99 to +2.30 pp. | Documented and measured |
| Fixed 70% synthetic probes could bias selection | Rescored 160 checkpoints on generic-only, 50%, 70%, and maternal-only populations on a common schedule and reproduced the original 70% losses to numerical precision. The old winner ranked 43rd, 25th, and 18th on generic-only, balanced, and maternal-only probes, and 11th on a schedule-matched 70% rerun. | Measured |
| Whole-table thresholds couple support and query | Documented thresholding before row selection and the target rather than exact realized class shares. Tested independent thresholds using extra synthetic calibration rows in a 2×2 ablation. | Documented and measured with one seed |
| Score-linked BMI missingness could encode post-noise label information | Documented dependence on the noisy score. Shuffled masks while preserving missing counts and crossed that change with separate thresholds. Recomputed the interaction as the difference of the two conditional effects. | Measured with one seed. Noise-free score conditioning is untested. |
| Archive replay and online pretraining differ structurally | Specified the minimum-bounded replay width, uniform online width draw, ordered truncation of narrow simulated tables, replay subset sampling from wider tables, and computation of labels from the full generated variables. | Documented. Randomized online base-column selection and variable ternary thresholds were suggestions. |
| Sign flipping reverses physiological directions | Explained the trade-off between retaining directional priors and learning polarity from support labels. | Clarified |
| “Messy” simulator family was described as having extra noise | Described it as an equal-weight risk composite and reserved extra corruption for the robust generator. | Corrected |
| Pressure offsets and clipping were underspecified | Added zero-mean Gaussian offsets with SDs 3 and 2 and explained why the configured outer clipping is inactive for the sigmoid range. | Corrected |
| Small architecture was advertised without being evaluated | Trained a separately labeled 829,827-parameter Small pilot. Completed 1,500 updates and selected 1,250 on synthetic validation. Evaluated all five existing Nigerian endpoints at 64 labels. AUROC ranged 0.499–0.614. | Measured for the new pilot. Historical Small weights and a controlled size sweep remain unavailable. |

## External evaluation and deployment follow-ups

| Review point | Corrections and evidence | Status |
|---|---|---|
| Need larger external retrospective data | Added a U.S. 2023 Natality pilot on 12,000 records and 822 events. Gated Tiny AUROC was 0.542 versus 0.496 for logistic regression, and Brier was 0.122 versus 0.077. Documented the use of one 64-label historical context. | Measured |
| Need deeper Nigerian model family coverage | Recovered eight original Tiny/Base checkpoints and measured six adaptive configurations on five endpoints from four Nigerian cohorts. Evaluated 20 draws at each of 16, 32, and 64 labels. Distinguished external comparator coverage by budget and endpoint-specific exploratory winners. | Measured |
| Confirm an exploratory Nigerian AUROC finding with a fixed model | Locked Tiny v1 Mixture, random forest, low birth weight, and the shared 64-record Kaduna context. Evaluated the previously unused 2018 DHS two-zone survey subset, 788 births and 39 events. Weighted AUROC was 0.480 versus 0.506, difference −0.026 [−0.188, +0.132]. | Secondary survey test completed. Timestamped hospital-registry confirmation remains open. |
| ONNX FP32/INT8 was mentioned without documented results | Added the archived fixed-shape results with prediction effects, graph sizes, CPU latency and the context-dependent timing crossover. | Reported |
| No desktop process cold start | Ran a fresh-process x86-64 pilot for gated Tiny on two synthetic fixtures. Median first prediction was approximately 1.02 s at both budgets. | Measured for the pilot |
| Missing native ARM or mobile evidence | Completed matched arm64 Mac measurements, built and signed an ARM64 Android APK, and tested ONNX numerical agreement on desktop. | Partial. Vivo cold start, warmed inference, energy, and native memory measurements remain open. |
| Exact CPU model and clock settings | Documented the legacy x86-64 logical CPU count, the matched arm64 host and single-thread protocol, and the named AMD EPYC 9V74 used for the separate cold-start pilot. | Partial. Original profiling CPU SKU and clocks remain unverified. |
| Scope of clinical claims | Kept claims retrospective and marked the direct limitations of clinical calibration and generalization. At the author’s direction, prospective clinical validation was removed from the current work plan. | Current scope |

## Specific numerical, notation, and editorial corrections

| Review point | Correction |
|---|---|
| Conflicting 93.6× statistics in abstract, Figure 1, Figure 7, introduction, and conclusion | Distinguished paired source-weighted geometric mean 93.5927×, paired median 93.5517×, and the ratio of method medians about 104.05×. Both paired summaries round to 93.6×. Figure 1 labels method medians and Figure 7 identifies its paired median. |
| “Points” in AUROC confidence intervals | Standardized the introductory softmax comparison to percentage points. |
| Single-query attention derivation | Stated that n = N + 1 and therefore nN = N² + N for one query. |
| Six references contained usage notes | Moved dataset or software usage out of the Chudáček, Fele-Žorž, ONNX Runtime, OpenML, Rocha, and Venables–Ripley references into Methods or appendix prose. |
| “Standard” versus “v2” probe naming | Defined standard (v2) in prose and retained concise standard/robust figure labels. |
| Feature gate hidden width was implicit | Added 2 → D → D with GELU and the 9,600-parameter increase at Tiny width 96. |
| Readout width and normalization counts were implicit | Added D → 2D → 3, the per-block count 12D² + 17D, and the non-affine v2 final norm explaining matching v1 and v2 counts. |
| Unobserved support class handling | Documented observed-class remapping, logit slicing, and subsequent global class alignment with zero padding. |
| Zero-padding could interfere with temperature scaling | Specified calibration on observed classes first, with global zero padding after scaling. |
| Ambiguous CV folds and uniform fallback | Defined the smallest count over observed classes only, capped folds at four, and stated the fallback for a singleton observed class. |
| Feature all-missing in support and observed in query | Specified zero center and scale 10⁻³ under standard scaling and 1 under robust scaling. The observed query indicator stays observed and the value is clipped after scaling. |
| Stray inline repository anchor labels | Formatted as explicit parenthetical links with code/evidence destinations. |
| D, d, and p were used inconsistently | Standardized D for embedding width and d for feature count, including the classical search table. |
| Prose said mean and variance | Corrected to mean and regularized standard deviation. |
| Figure 4 and Equation 10 gate notation | Defined the projected feature embedding and grouped the gate argument correctly. |
| Unnumbered model size table and inconsistent headings | Numbered and captioned the table and aligned its column headings with Appendix B. |
| Controlled and factorial mixture grids confused | Stated that one used 25% and the other 30% at the intermediate grid point. |
| TabPFN package version looked transposed | Checked the pinned code. Package version is 9.2.0 and selected checkpoint generation is ModelVersion.V2. |
| Local K symbol overloaded | Defined K as class count within Appendix F and outside that scope as the indicated number of folds. |
| Exponential notation and Bernoulli terms | Standardized exponential parentheses and defined the multiplication of independent Bernoulli and exponential draws. |
| Gaussian projection scale unspecified | Specified independent unscaled standard-normal entries. |
| Glucose masking only when d ≥ 6 | Clarified the BMI conditioning column must also be retained. |
| Robust-generator site subscript undefined | Defined the row-level simulated site index. |
| 671 matched draws arithmetic unclear | Documented 680 candidates and nine excluded single-class draws. |
| Random forest naming varied | Standardized singular naming in prose and tables. |
| Main timing table displayed a subset | Added the cross-reference to all nine timed methods. |
| MASS target name looked like an adjective | Formatted `low` as a code column name. |
| OpenML date inconsistent | Standardized n.d. |
| Table B.2 headings broke across lines | Shortened and adjusted headings for legibility. |
| Table D.12 looked like a missing table | Corrected caption punctuation and pointed to the companion CSV containing all 306 profile rows. |
| Tiny Generic low-context AUROC discrepancy | Reconciled to −0.03 pp against TabPFN v2. |
| Missingness ablation interval discrepancy | Reconciled to +0.09 pp with interval [−1.69, +1.82]. |
| CV softmax versus fixed mixture discrepancy | Reconciled to +1.42 pp [ +0.66, +2.11]. |
| 50% versus 70% maternal prior discrepancy | Reconciled to +1.21 pp, with raw exact p = 0.4219. |
| Fourth-expert equal-source drop could not be read from an equal-task table | Added the source-weighted figures underlying −0.28 pp and identified the different equal-task estimate. |
| Common-probe loss rounded differently in different places | Standardized the reduction magnitude to 0.02485. |
| Brier and ECE benefit signs and precision | Defined the displayed difference as reference minus configuration, multiplied by 100, and made the tabular precision consistent. |
| Verify seed and date strings in reproduction paths | Checked the 20261107 frozen split seed convention, the 20261116 evidence release path, the pinned code revision, and existing archive receipts. |
| “Unverified per arm” training entries | Distinguished configured, completed, and selected steps. Added evidence for identifiable checkpoints, including the 3,750-update reference and first controls at 17,500 and 8,750 selected updates, plus the recorded replicated runs. |
| Missing provenance hashes and package revision | Verified the frozen-input fingerprint, original Tiny/Base weight hashes, and available replay artifacts. Legacy MASS snapshot revision, some original checkpoint or archive details, and historical hardware configuration are tracked as unresolved. |
| Provisional author details and references | Compiled both versions under Jeremiah Adepoju, Independent researcher, with HelpMum Africa acknowledged. Both versions have 65 resolved references. New data citations were verified and inherited entries were spot-checked. |

## Evidence packages

- Integrated ICML and NeurIPS revision with reviewer response, source, and provenance (review archive)
- Verified later distillation, teacher, probe, and generator experiments (review archive)
- Joint context and query corruption results (review archive)
- Original Tiny/Base Nigerian family evaluation (review archive)
- Fixed Nigeria DHS comparison and reproduction code (review archive)
