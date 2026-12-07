# nanoMaternalPFN response to the detailed conference-style review

This register follows the last attached review, *Pasted text(20261124-102927).txt*, in its original section order. The attachment is one continuous line of text, so each response identifies the review topic and the manuscript location. Both ICML and NeurIPS versions contain the revisions described below, including the matched estimator, adaptation, profile-weighting, comparator, and distillation follow-ups.

**Revised** means a change is in both manuscript sources. **Reanalyzed** means the revised results were computed from the verified archived metrics. **Clarified** means the wording now distinguishes what the existing experiment can establish. **Open** identifies an empirical result or provenance fact that requires additional inputs. Numerical changes came from the recorded contrasts and full-precision values.

## High-level summary and assessment

| Review point | Response and disposition |
|---|---|
| Efficiency is the clearest practical contribution | **Revised.** The abstract defines the 93.6× number as a source-cohort-weighted geometric mean of paired warmed CPU query ratios for TabPFN v2 Default with automatic estimator selection versus Tiny Maternal Mixture. Figure 1 still plots each method's median. |
| Small context and domain priors are useful research questions | **Revised.** The main text quantifies the observed low-context ranking comparison and the conflicting probability metrics in the prior sweep. It treats simulator mismatch and loss of task diversity as hypotheses. The manuscript distinguishes the results of a single checkpoint from those of an adaptive expert pool. |
| Reproducibility and evaluation hygiene | **Preserved.** Frozen split grouping, matched draws, source-cohort aggregation, all four quality metrics, timing phases, and archive digests remain visible. |
| Incremental novelty relative to TabPFN, nanoTabPFN, Mitra, and context-only ensembling | **Revised.** The introduction frames the contribution as empirical evidence about compact PFNs, domain-informed training mixes, and practical trade-offs. §4.4 and Table D.5 show observed ablation effects and uncertainty without attributing superiority to the gate or missingness indicator. |
| Missing lightweight and strong classical baseline comparisons | **Measured.** The revision includes audited one-estimator TabPFN v2, CatBoost, and one-view TabSwift. The new tree and row-wise comparisons are in §4.7 and Appendix D.7. |
| Standalone calibration and adaptive setup costs | **Resolved on the tested Mac.** Both standalone temperature contrasts and the same-wrapper setup and warmed timing comparisons are now in §4.6 and Appendix D.6. The original tuned-classical comparison remains separate. |
| Test resolution and synthetic/distillation confounds | **Revised.** The power ceiling is explicit. The results describe the comparison of complete checkpoints and limit probe rankings to their synthetic validation distribution. |

## Problem framing, preliminaries, related work, and deployment scope

| Review point | Response and disposition |
|---|---|
| Abstract, Figures 1 and 7, Introduction, and Conclusion use several latency summaries | **Revised.** The raw median of 34 paired ratios is 93.5517×. The cohort-weighted geometric mean of those paired ratios is 93.5927×. Both round to 93.6×. The quotient of the two overall method medians is approximately 104.05×, a distinct aggregation. Figure 7 labels the paired median and the caption distinguishes it from the geometric mean. Figure 1's caption identifies its plotted method medians and the headline geometric ratio. |
| AUROC interval units | **Revised.** The introductory softmax comparison uses percentage points. |
| Single-query attention algebra | **Revised.** §2 states that \(n=N+1\) for a single query and gives the corresponding \(N^2+N=nN\) interpretation. |
| Editorial notes embedded in six references | **Revised.** The Chudáček, Fele-Žorž, ONNX Runtime, OpenML, Rocha, and Venables–Ripley entries retain bibliographic information. Source-specific uses belong to the dataset and implementation descriptions. |
| Standard versus v2 probe | **Revised.** The prose introduces the standard (v2) generator and the robust probe. Figure C.2 retains the short standard and robust axis labels. |

## Model architecture, ensembling, and implementation

| Review point | Response and disposition |
|---|---|
| Gate width, nonlinearity, and parameter increase | **Revised and verified in code.** The gated branch uses shared affine maps \(2\to D\to D\) with GELU. At \(D=96\), it adds 9,600 parameters. §3.1 and Appendix B specify the widths. |
| Decoder width and v1/v2 parameter count | **Revised and verified in code.** The readout maps \(D\to 2D\to 3\) for the reported configurations. The v2 final normalization is non-affine. Appendix B gives the block count formula. |
| Class absent from a support draw | **Revised and verified in code.** The standalone wrapper remaps observed labels to contiguous indices and slices the logits before softmax. The evaluator aligns those probabilities to the task ordering and pads absent classes with zeros. |
| Temperature scaling versus zero-padding | **Revised and verified in code.** The calibrated ensemble operates on observed-class probabilities. Global class padding happens after prediction. This avoids treating an absent class as a clipped positive probability during the temperature transform. |
| Observed versus absent class counts in CV | **Revised and verified in code.** The fold minimum is over positive class counts. A singleton observed class leaves insufficient labels for stratified CV and triggers fallback. |
| Entire feature absent from support but observed in query | **Revised and verified in code.** Standard scaling uses center 0 and scale \(10^{-3}\). Robust scaling uses center 0 and scale 1. An observed query value retains its observed indicator and goes through scaling and clipping. |
| Repository anchor labels after paragraphs | **Revised.** Trailing code and evidence links are formatted as parenthetical source references and retain their destinations. |
| Embedding width and feature-count notation | **Revised.** §2 and §3 use \(D\) for embedding width. The classical search table uses \(d\) for the number of input features. |
| Variance versus standard deviation | **Revised.** The wording follows the implementation's regularized standard deviation. |
| Figure 4 gate symbol and grouping | **Revised.** The caption defines the projected feature embedding, and Equation 10 groups the gate argument. |
| Unnumbered architecture table and inconsistent column headings | **Revised.** The architecture table has a numbered caption and concise headers. Existing main table references follow the new numbering. Small is identified as a defined configuration without a reported evaluated checkpoint. |

## Pretraining, synthetic priors, and distillation

| Review point | Response and disposition |
|---|---|
| Distillation changes architecture, scaling, data archive, and selection step | **Measured.** Appendix D.8 preserves the earlier different-GPU pair. The later same-A10G replication pairs three seeds, fixes the replay, recipe, and 25,000-update budget, and evaluates both validation-selected and fixed-final checkpoints. The selected-checkpoint discrimination–calibration trade-off weakens or changes direction at the fixed final update. |
| Identify both frozen teachers | **Revised.** The archived first two distinct trajectories both use the standard v2 generator, a linear encoder, robust scaling, and 25,000 updates. Their maternal fractions are 70% and 50%, with mean synthetic probe losses 0.62251 and 0.62399. |
| Teacher and student probability metrics | **Measured.** Both frozen teachers were scored on the same 671 draws with source-level aggregation. The report gives AUROC, accuracy, Brier, ECE15, and log loss, with intervals spanning zero for their paired differences. |
| Fixed 70% common probes and retrospective transfer | **Measured.** We rescored all 160 checkpoints on generic-only, 50%, 70%, and maternal-only probes with a common scoring schedule. Rankings depend on probe mixture and draw schedule. |
| Effective widths during replay versus online generation | **Revised.** Appendix F.5 distinguishes the minimum-bounded replay width from the online uniform-width draw. |
| Ordered truncation versus replay subsampling | **Revised.** Narrow generated maternal tables retain the first \(d\) base variables before permutation, while replay can choose a subset from wider stored tables. The label score uses the full generated variables. |
| Whole-table thresholding and finite-sample support–query coupling | **Measured in a single-seed sensitivity study.** One arm estimates thresholds from separate simulated calibration rows. The original recipe and its coupling are documented in Appendix F.5. |
| “Noisy data” family uses the same noise parameters | **Revised.** The manuscript calls it the equal-weight composite family. The extra corruption belongs to the separate robust generator. |
| BMI missingness conditioned on post-noise score | **Measured in a single-seed sensitivity study.** Shuffling preserves the mask count while breaking dependence on the noisy score. The resulting corrected 2×2 interaction is reported. A mask conditioned on the noise-free score is a distinct untested mechanism. |
| Sign flips reverse physiological tails | **Revised.** Appendix F.5 explains the trade-off between preserving tail direction and training the model to infer polarity from the support labels. |
| Unspecified site offset distribution and clipping | **Revised and verified in code.** The pressure offsets are zero-mean Gaussian with standard deviations 3 and 2. The outer probability clipping is inactive for the implemented sigmoid range and is kept in the formula for reproducibility. |
| Training completion versus selected checkpoint steps | **Clarified and open.** Table B.4 distinguishes configured, completed, and selected updates. The 3,750-update controlled reference, 17,500-update distilled student, and 8,750-update hard-label student are identified. Recovering the remaining arm-level selection metadata or comparing every arm at a common saved step requires original logs or binaries. |
| File digests, MASS revision, and split fingerprint | **Clarified and open.** Available archive-level digests and published model digests remain in the manuscript. The Point 8 supplement includes the verified frozen-input fingerprint, both selected student checkpoint digests, and the training and validation replay digests from the original recipe. The retained metrics archive lacks the frozen split files themselves, the exact MASS revision, and some individual checkpoint and probe digests. |
| Factorial prior grid versus controlled grid | **Revised.** §4.2 explicitly gives 30% in the factorial grid and 25% in the controlled retrospective grid. |
| TabPFN package version may be a typo | **Verified in the pinned launcher.** It literally installs \`tabpfn==9.2.0\` and selects the model generation with \`ModelVersion.V2\`. The revision distinguishes the two. The old evaluator's full environment receipt would provide an additional check. |
| \(K\), exponential arguments, and sampler notation | **Revised.** The appendix clarifies the local class-count notation, independent Bernoulli-times-exponential factors, and the unscaled independent Gaussian projection. The site index and why glucose masking needs retained BMI are explained. |

## Benchmark protocol, inference, and hardware

| Review point | Response and disposition |
|---|---|
| Exact-test and multiplicity resolution | **Revised.** With seven sources, \(p_{\min}=2/128\), and 16-way Holm adjustment gives \(p_{\mathrm{adj,min}}=0.25\). §4.1 and Appendix B.5 explain why adjusted values do not establish equivalence. Draw-level tests would require assumptions about repeated contexts and reused held-out records. More draws cannot substitute for independent sources in this source-level test. |
| Default TabPFN and single-estimator parity | **Measured.** The matched rerun confirms eight and one fitted estimators, respectively. One-estimator AUROC was 0.47 points lower and warmed p50 was 0.165 times the default on arm64 macOS. Original x86-64 profiles do not provide this same estimator-count contrast. |
| Tuned classical prediction versus fixed-configuration timing | **Revised.** Main table captions and Appendix B.4 distinguish the experiments. The search table labels full grid sizes separately from the eight candidates evaluated. Code inspection also corrected the classical preprocessing description from median to mean imputation. Fixed constructor settings and the selected fit are documented. |
| Standalone calibration degrades at higher budgets | **Reanalyzed.** Figure D.8 gives fixed task sets through 128 and 512 labels. With fixed tasks through 512, Tiny Mixture's AUROC rises from 0.7726 to 0.8815 while ECE rises from 0.1213 to 0.1492. The corresponding TabPFN v2 Default ECE falls from 0.1051 to 0.0454. |
| Paired calibration and other contrasts against classical models | **Reanalyzed.** The supplement includes paired effects and source-resampled 95% intervals for AUROC, accuracy, Brier, and ECE on the 640 common draws and the 440-draw 16–64 subset. Matching was verified from released draw keys and counts. Row-level predictions or manifests are required for independent row-by-row identity verification. |
| Standalone temperature or Platt scaling | **Matched temperature experiment added.** We fit temperatures on support folds only. Mixture ECE15 fell by 1.15 points with a 95% interval spanning zero. Both checkpoints retained their accuracy. Setup ratios were 4.88 and 4.71 for Generic and Mixture. §4.6 and Appendix D.6 report the aggregate estimates and paired timings. |
| Task drop-off and Brier composition | **Reanalyzed.** Fixed curves control task membership, and the supplement gives fixed sets ending at 64, 128, 256, and 512. The manuscript notes differing class counts and does not identify task dropout as the sole cause of the variable-coverage curve. |
| Lightweight row-token PFN and CatBoost omissions | **Measured on frozen draws.** We added CatBoost on 640 common classical draws, directly tested split constraints on 440 small-context draws, and compared one-view TabSwift with both Tiny checkpoints on 671 draws with 102 same-host CPU profiles. |
| Duplicate profiles and discordant labels | **Audited and measured.** Across the original encoded feature rows, the UCI risk task contains 35 discordant profiles and CTU–UHB contains 36. The paired same-prediction row/profile analysis is in §4.7 and Appendix D.7. Predictor equality does not establish participant identity. |
| Header-only CTU–UHB task | **Revised.** The Results flag near-chance observed discrimination and the restricted baseline predictors. The data do not establish a universal performance ceiling for that task. |
| Four conflicting AUROC entries | **Revised from full-precision CSVs.** Low-context Tiny Generic vs. TabPFN v2 −0.03 pp, missingness contrast +0.09 pp [−1.69, +1.82], CV softmax vs. fixed mixture +1.42 pp [+0.66, +2.11], and 50% vs. 70% prior +1.21 pp. The last row’s raw exact test is 0.4219, also corrected in Table D.3. |
| Candidate draws, baseline naming, omitted timing rows, and dataset column labels | **Revised.** §4.1 shows 680 candidate draws minus nine single-class draws. The presentation standardizes random forest, cross-references all nine timed methods, and formats \`low\` as a column name. |
| OpenML date, B.2 column typography, and supplemental CPU data pointer | **Revised.** OpenML uses n.d. consistently, the configuration table has a short heading, and Table D.12 uses format-consistent punctuation and references the actual companion CSV, where all 306 rows live. |
| Exact CPU model and resolved clock/platform settings | **Hardware limits documented.** Archived rows identify an eight-logical-CPU x86-64 host. The new receipt identifies arm64 macOS 26.7 and ten logical CPUs, with one computation thread per profile. Processor SKU and clock behavior remain unverified. |
| ONNX and hardware motivation | **Partially measured.** The separate x86-64 desktop process pilot includes startup and first prediction on two synthetic fixtures. The signed ARM64 Android APK passed desktop parity. Comparative x86-64 measurements, physical-phone latency, and energy are pending. |

## Ablations, ensemble comparisons, and robustness

| Review point | Response and disposition |
|---|---|
| Two- versus three-expert setup time and wrapper confounding | **Measured with a common wrapper.** Both pool-size increments now have paired costs with weighting and temperature held fixed. With raw uniform averaging, the third expert increased warmed p50 by 52% and the fourth by 32%. Original x86-64 results still describe their historical implementations. |
| Uniform weighting setup estimate and relative benefit | **Measured with a common wrapper.** Raw CV setup was 5.17, 5.08, and 5.18 times raw uniform setup for 2, 3, and 4 experts on the Mac. The warmed p50 ratios were close to 1. Companion tables include expert disagreement and error recovery. |
| Maternal-prior metric divergence | **Revised.** §4.4 states that the 70% arm had the best observed accuracy, Brier, and ECE in the controlled sweep while several alternatives had higher observed AUROC. It distinguishes the sweep from the standalone release comparison. |
| Longer training and cosine schedule metrics | **Revised.** The main text reports the −4.55 pp accuracy change at 20,000 updates despite +0.86 pp AUROC and describes the opposite probability-metric direction under the cosine schedule. |
| Source and task weighting in ensemble figures | **Controlled calibration comparison added.** Appendix D.6 compares the same nested pools and weighting rules with scaling on and off, weighting sources equally. The original panels summarize their original protocols. ECE15 point estimates favored scaling in all six matched comparisons, and all six intervals included zero. |
| Query-only Gaussian noise and missingness | **Measured.** The later four-arm study pairs clean, context-only, query-only and joint perturbations on 671 frozen draws. Its source-level intervals describe within-model contrasts. |
| Minority thinning on actively modified draws | **Reanalyzed.** Alongside the 640 eligible draws, Appendix D.5 reports the restricted 595-draw effects, using the recorded context lengths to identify changed contexts. |
| Source-weighted fourth-expert effect, numerical precision, and loss units | **Revised.** Appendix D.4 points to the exact equal-source figures underlying −0.28 pp. The synthetic probe loss reduction is given to the same precision where discussed, and Brier/ECE signs are defined as reference minus configuration times 100. |

## Remaining inputs and experiments

Experiments 1–8 and all four later training/probe follow-ups are measured. We also completed the joint corruption test, Nigerian and U.S. retrospective evaluations, and a separate new Small training pilot. Independent confirmation on a fresh Nigerian cohort and prospective clinical validation remain pending. The comparative x86-64 and phone measurements also remain pending.

The two preprints use the supplied byline Jeremiah Adepoju, Independent researcher, and retain the HelpMum Africa acknowledgment. The new dataset citations were checked against the source records. The inherited bibliography was checked for duplicate keys and in-text citations, with selected publication records spot-checked. See the provenance ledger for the remaining historical source and release details.

## Evidence used

- Verified metrics archive, including the matched classical, standalone, robustness, and ONNX records.
- Numerical companion CSVs for full-precision contrasts, probe rankings, ensemble aggregation, and latency.
- Pinned evaluation, model, classifier, split, and profiler code at revision \`bd6041e72b9aaa9ee3e9ed7b26b285ec1977c433\`.
- Gated encoder, robust generator, and release manifest at revision \`5c51a4feab33cfd64cdf7abf0d12b491faa2c9d3\`.

- Matched follow-up tables in the evidence directory, including the 671-draw predictions, the 612-profile arm64 Mac timing summaries, and the host receipt.

## Response text for experiments 1–4

We added an 18-configuration follow-up that evaluates 671 matched draws from eight retrospective tasks and seven source cohorts. The accompanying single-thread CPU benchmark consists of 612 profiles on one arm64 Mac. The manuscript reports the original x86-64 results in their own setting and identifies the hardware for every new timing claim. Follow-up intervals are exploratory percentile bootstrap intervals over seven source cohorts without multiplicity adjustment.

1. **Matched TabPFN v2 comparator.** We now verify the fitted estimator counts. The default used eight and the explicit setting used one on every fit. Moving to one estimator reduced AUROC by 0.47 percentage points (95% interval −0.64 to −0.32). The warmed p50 ratio was 0.165 (0.161 to 0.169), and the context setup ratio was 0.746 (0.705 to 0.782). Tiny Generic used 0.091 times the warmed p50 of one-estimator TabPFN. Its AUROC difference was uncertain (+0.17 points, −2.76 to +3.28), while its accuracy was lower by 2.63 points and its ECE15 higher by 2.14 points.
2. **Standalone calibration.** We estimated one temperature exclusively from out-of-fold labeled support predictions, with the original checkpoint and query rows fixed. Accuracy was identical before and after scaling. Tiny Mixture's ECE15 fell by 1.15 points (−4.13 to +0.71). Its Brier score and log loss also decreased on the point estimates, with intervals spanning zero. Tiny Generic showed mixed probability changes. The paired setup ratios were 4.88 (3.31 to 7.30) for Generic and 4.71 (3.13 to 7.26) for Mixture. The corresponding warmed p50 ratios were 1.002 and 0.969.
3. **Adaptive weighting and pool size.** A single wrapper now compares uniform averaging and CV weighting on the same nested pools. With temperature disabled, the paired setup ratios were 5.17, 5.08, and 5.18 for two, three, and four experts, with warmed p50 ratios of 1.010, 0.988, and 1.015. CV weighting changed AUROC by +0.39, +0.12, and +0.04 points. The intervals for the latter two pools spanned zero. Under uniform averaging, adding v2 Generic as the third expert increased AUROC by 0.96 points (0.01 to 1.68) and warmed p50 by 52%. The discrimination interval spanned zero on the 16–64-label subset. Adding v1 Generic as the fourth expert changed AUROC by −0.16 points (−0.71 to +0.34) and increased warmed p50 by 32%. The supplement records expert disagreement and error recovery on matched queries.
4. **Temperature on versus off for each ensemble.** All six paired comparisons preserved accuracy and had lower observed ECE15 and log loss, with all corresponding intervals spanning zero. Under uniform weights, calibration required a support cross-fitting pass and increased setup by factors of 5.11–5.30. Under CV weighting, calibration reused the support-fold predictions and setup ratios were 1.00–1.03. Warmed p50 ratios were 0.996–1.018 across these six comparisons.

The main text reports the estimated differences, and Appendix D.6 documents the full protocol and absolute results. The desktop cold-start pilot has since been measured. Matched x86-64 replication and target-device latency and energy remain pending.

## Response text for experiments 5–7

5. **Duplicate profiles and conflicting labels.** We audited the actual frozen data across all eight tasks. UCI Maternal Health Risk had 1,014 rows, 416 distinct profiles, and 35 discordant profiles. CTU–UHB had 552 rows, 176 distinct profiles, and 36 discordant profiles. Assigning unit total weight to each held-out profile retained every label within the profile. The all-budget AUROC contrasts of Tiny Generic and Tiny Mixture versus TabPFN v2 Default changed from −0.31 to −0.57 points and from −1.06 to −0.49 points, respectively. All four exploratory intervals included zero. On CTU–UHB the observed Tiny Mixture contrast shifted from −1.90 to +0.95 points, illustrating why task-level results are reported separately.
6. **CatBoost and small-context tree constraints.** On 640 matched draws CatBoost achieved AUROC 0.6883, ahead of the rerun original XGBoost and LightGBM grids and 1.52 points below the archived random forest reference (95% exploratory interval −2.17 to −0.88 on the same keys). On 440 draws at 16–64 labels the split-permissive policies raised AUROC by 4.69 and 5.57 points for XGBoost and LightGBM. Their ECE15 increased by 3.09 and 11.90 points, respectively. Over candidate-fold fits, mean unsplit fractions fell from 59.8% to 4.6% and 24.7% to 2.0%. The added diagnostics support a split-capacity explanation for the original small-context results, while the calibration changes show the cost of relaxing those constraints.
7. **Direct row-wise PFN comparator.** The official TabSwift checkpoint was evaluated with one inference view on the same 671 draws as both Tiny checkpoints. TabSwift AUROC was 0.7037, with Tiny Generic higher by 0.29 points and Tiny Mixture lower by 0.45 points. Both paired intervals span zero. TabSwift had higher observed accuracy and lower Brier and calibration error. Across 102 matched profiles on one arm64 Mac, Tiny Generic had 0.372 times TabSwift's warmed p50 overall and 0.277 times its warmed p50 at 16–64 labels. Tiny Mixture's corresponding ratios were 0.379 and 0.285. Both Tiny checkpoints had lower p50 in every one of the 24 small-context settings. The paired aggregate at 512 labels favored TabSwift across two settings. The appendix identifies preprocessing, software versions, and the one-view inference protocol.

The timing and predictive intervals for these comparisons resample seven source cohorts in the full scope and are exploratory without multiplicity correction. The large-budget subsets cover fewer tasks.


## Response text for experiment 8

8. **Hard-label control for distillation.** We trained the same gated Tiny architecture with hard-label cross-entropy on the verified original replay. The architecture, normalization, training and validation data, optimizer, seed, 25,000-update budget, and selection rule were held fixed. The distilled and hard-label checkpoints were selected at updates 17,500 and 8,750. On 671 paired draws from seven source cohorts, the respective AUROCs were 0.6908 and 0.6978, a difference of −0.70 percentage points (exploratory 95% interval −2.68 to +1.23). Distillation decreased the observed Brier score by 0.0251 (−0.0349 to −0.0101 for distilled minus hard label), ECE15 by 2.49 percentage points (−4.38 to −0.71), and log loss by 0.0309 (−0.0435 to −0.0135). The same probability-metric pattern held on the 471 draws with 16–64 labels. Both students were evaluated on the same CPU with matched frozen draws and the same training-revision inference code. The distilled run used an L4 and the hard-label run used an A10G. The main text and Appendix D.8 describe the observed differences and the limits of attribution with one run per objective on different GPUs.

## Additional retrospective and phase-two evidence

| Item | Disposition |
|---|---|
| Original Tiny/Base family on Nigerian outcomes | Eight digest-matched weights and six adaptive pools scored across four cohorts, five endpoints, three support budgets, and 20 frozen draws. The endpoint-specific AUROC leaders at 64 labels were chosen after scoring. The probability results often favored the prevalence comparator. |
| New Small checkpoint | One CPU-trained 829,827-parameter checkpoint selected on fixed synthetic validation. Evaluated separately at 64 labels on the same five Nigerian endpoints. The historical Small weights were not recovered, so the new pilot carries its own recipe and digest. |
| Prospective and fresh-cohort confirmation | The candidate checkpoint, 64-row historical context, forest, endpoint, and analysis are documented before accessing fresh data. The scoring and temporal guards were tested with synthetic queries. No participating site or authorized fresh cohort has been established here. |
| Clinical interpretation | The new results are external retrospective evidence with explicit split designs and calibration summaries. There are no prospective clinical performance or utility results. |

The aggregate evidence and source programs are packaged with the venue manuscripts. Patient-level assessment data and historical weight files remain separate inputs.
