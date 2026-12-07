# Restructure log

Local preflight, 7 December 2026. Remote archive verification pending.

| Branch | Tip | Files | Planned archive tag |
|---|---|---:|---|
| feat/aws-complete-paper-benchmark | 6a3a7b865dec32d77347028edbe1fd8e1551562f | 101 | archive/feat-aws-complete-paper-benchmark-20261207 |
| feat/paper-completion-baselines-v2 | 6e7a400b2d8d716e883df675c62c151b8630195b | 88 | archive/feat-paper-completion-baselines-v2-20261207 |
| fix/compact-sagemaker-source-v2 | e00a40220033dcb04c8301ffb54a0d427380863d | 82 | archive/fix-compact-sagemaker-source-v2-20261207 |
| main | 6a3a7b865dec32d77347028edbe1fd8e1551562f | 101 | archive/main-20261207 |
| nanomaternalpfn-v2-unified | 2292b5f38e3283c9f598edd18fe6c13c4e9c11ad | 81 | archive/nanomaternalpfn-v2-unified-20261207 |
| research/c1-c6-improvements | 5c51a4feab33cfd64cdf7abf0d12b491faa2c9d3 | 164 | archive/research-c1-c6-improvements-20261207 |
| research/e1-e12-complete-experiment-suite | bd6041e72b9aaa9ee3e9ed7b26b285ec1977c433 | 243 | archive/research-e1-e12-complete-experiment-suite-20261207 |
| research/focused-paper-revision-20261203 | 9cee0ee0c228c715e027be3dcddb447ea075cbe5 | 315 | archive/research-focused-paper-revision-20261203-20261207 |
| research/gemini-g1-g20-paper-release | 6a3a7b865dec32d77347028edbe1fd8e1551562f | 101 | archive/research-gemini-g1-g20-paper-release-20261207 |
| research/gemini-g1-g20-verified-paper-20261113 | 0a9ba5618fa707a57c1e382f3671a48fa27abdd2 | 109 | archive/research-gemini-g1-g20-verified-paper-20261113-20261207 |
| research/p1-p15-paper-evidence-audit | 431a6d6a29e70b547f4faa35724e171860f6a9e8 | 134 | archive/research-p1-p15-paper-evidence-audit-20261207 |

## Largest reachable blobs

| Bytes | Object | Path |
|---:|---|---|
| 2134652 | 454e2414e5ca836d3f73d2aee93e3605ca943aa0 | docs/paper/e1_e12_verified_20261116/packages/nmpfn_paper1_figures.zip |
| 2012678 | 9a4735ed9632db8ff765ca9caefd9c4d557027d7 | docs/paper/e1_e12_verified_20261116/packages/nmpfn_complete_statistical_review_figures.zip.part02 |
| 2012677 | b1adf74fa4c09b2dad6c744534cc1759aa57dfdc | docs/paper/e1_e12_verified_20261116/packages/nmpfn_complete_statistical_review_figures.zip.part01 |
| 1919851 | d0318ea21ec268c9a28a02dcdf62df9636614044 | research/c1_c6_20261113/measured/real_data_all_draws.csv |
| 1784913 | 231437a8b0aa91eced8ba518835549e8fa156aaa | docs/paper/e1_e12_verified_20261116/packages/nmpfn_paper2_figures.zip |
| 1187079 | d01a3511cc8201f4ea30e194d542a0d893f829d7 | docs/paper/e1_e12_verified_20261116/packages/nmpfn_verified_metrics_review.zip |
| 914381 | ec04a598a3baf68b8f922d0092e8528dedb855fe | docs/paper/e1_e12_verified_20261116/P1_FIGURE_OVERVIEW.png |
| 812631 | 24ce156f98efc5a85dab9b72019be1aa6acd3221 | docs/paper/focused_revision_20261203/evidence/review-archive/training-sensitivity.zip |
| 729653 | 745df8760c82b7f4fcf97b8ab2b97b8d257d9054 | docs/paper/e1_e12_verified_20261116/P2_FIGURE_OVERVIEW.png |
| 591097 | 626a8895630dcf5dc2dc5a36c34dc457edb5571e | docs/paper/focused_revision_20261203/evidence/review-archive/development-figures.zip |
| 473356 | d436baa8c78ad6a4a4b0ad7bc871b5ee753f5f7c | assets/architecture.png |
| 468562 | 73397dc3d3a5f5dff9dc469f579a056915bda3be | docs/paper/focused_revision_20261203/evidence/review-archive/nigeria-family.zip |
| 453925 | e4a40d54b709af8583896e49ece920d572ea2203 | docs/paper/focused_revision_20261203/preprints/neurips.pdf |
| 434013 | 955d6ac9bf2c070ee32d3acfaf531f0ad1bd2f6e | docs/paper/focused_revision_20261203/preprints/icml.pdf |
| 351886 | a4e73ff426895fec56122a1b444bbaa7523878d3 | research/c1_c6_20261113/figures/06_synthetic_budget_mixture.png |
| 339985 | 600612dc019bcdd7de9a4888d2d9d338f3934e8e | research/c1_c6_20261113/figures/03_context_size_curves.png |
| 332109 | 28a4eb856246aa9db0ec5c706c9b762cce301053 | research/c1_c6_20261113/measured/real_data_summary.csv |
| 306879 | c6a3314b3668710732d3fcacda2f84a9b0bb1097 | research/c1_c6_20261113/figures/08_distillation_convergence.png |
| 284193 | 477c3be20eff44653023217ce0b74ea981b94dc3 | docs/paper/e1_e12_verified_20261116/figures/P1_F02_task_level_paired_auroc.png |
| 244097 | bb611043c9cb87ada911cfb0c4ee9740495ee03a | research/c1_c6_20261113/figures/07_robust_prior_matched.png |

## Verification

- Reachable blobs checked for credential signatures: 549. Candidate locations: 0. This check does not cover all secret formats or split archive contents.
- Existing source tags: 0. Local mirror integrity: git fsck --full passed.
- Baseline tests could not collect: pytest absent; dependency installation timed out fetching torch. Local mirror size: 20 MiB. All 11 annotated archive tags exist locally. Remote verification pending.

Owner confirmed public archive, Apache-2.0 and the HelpMumAfrica/nanoMaternalPFN Hugging Face destination.

## Remote verification, 7 December 2026

All 11 annotated tags match in both repositories. All six pull-request snapshots match. One live archive branch has advanced beyond its snapshot. Release and restructure paused under Phase 1.

| Branch | Tagged snapshot | Source tip | Archive tip |
|---|---|---|---|
| feat/aws-complete-paper-benchmark | 6a3a7b865dec32d77347028edbe1fd8e1551562f | 6a3a7b865dec32d77347028edbe1fd8e1551562f | 6a3a7b865dec32d77347028edbe1fd8e1551562f |
| feat/paper-completion-baselines-v2 | 6e7a400b2d8d716e883df675c62c151b8630195b | 6e7a400b2d8d716e883df675c62c151b8630195b | 6e7a400b2d8d716e883df675c62c151b8630195b |
| fix/compact-sagemaker-source-v2 | e00a40220033dcb04c8301ffb54a0d427380863d | e00a40220033dcb04c8301ffb54a0d427380863d | e00a40220033dcb04c8301ffb54a0d427380863d |
| main | 6a3a7b865dec32d77347028edbe1fd8e1551562f | 6a3a7b865dec32d77347028edbe1fd8e1551562f | 6a3a7b865dec32d77347028edbe1fd8e1551562f |
| nanomaternalpfn-v2-unified | 2292b5f38e3283c9f598edd18fe6c13c4e9c11ad | 2292b5f38e3283c9f598edd18fe6c13c4e9c11ad | 2292b5f38e3283c9f598edd18fe6c13c4e9c11ad |
| research/c1-c6-improvements | 5c51a4feab33cfd64cdf7abf0d12b491faa2c9d3 | 5c51a4feab33cfd64cdf7abf0d12b491faa2c9d3 | a80c871b0923d5a8dd508029fc3c9eae690e0d20 |
| research/e1-e12-complete-experiment-suite | bd6041e72b9aaa9ee3e9ed7b26b285ec1977c433 | bd6041e72b9aaa9ee3e9ed7b26b285ec1977c433 | bd6041e72b9aaa9ee3e9ed7b26b285ec1977c433 |
| research/focused-paper-revision-20261203 | 9cee0ee0c228c715e027be3dcddb447ea075cbe5 | 9cee0ee0c228c715e027be3dcddb447ea075cbe5 | 9cee0ee0c228c715e027be3dcddb447ea075cbe5 |
| research/gemini-g1-g20-paper-release | 6a3a7b865dec32d77347028edbe1fd8e1551562f | 6a3a7b865dec32d77347028edbe1fd8e1551562f | 6a3a7b865dec32d77347028edbe1fd8e1551562f |
| research/gemini-g1-g20-verified-paper-20261113 | 0a9ba5618fa707a57c1e382f3671a48fa27abdd2 | 0a9ba5618fa707a57c1e382f3671a48fa27abdd2 | 0a9ba5618fa707a57c1e382f3671a48fa27abdd2 |
| research/p1-p15-paper-evidence-audit | 431a6d6a29e70b547f4faa35724e171860f6a9e8 | 431a6d6a29e70b547f4faa35724e171860f6a9e8 | 431a6d6a29e70b547f4faa35724e171860f6a9e8 |

The owner approved the one advanced archive branch. The annotated tags are the authoritative archive baseline. The archive index lives on docs/archive-index at commit 39ce4bb74e5880850f3b3c929d579258374f7cd7. The original branch tips and the six pull-request snapshots stay recoverable.

The research-archive-20261207 release records the branch/tag table. The paper-evidence-v1 release holds 20 files and a checksums file. The publishing workflow verified the upload by downloading the files again. The reconstructed split package matches its original SHA-256.

The baseline GitHub Actions CI passed before the file moves (run 47839888741). The local wheel build and aggregate checks for 471 draws and 24 settings passed. The final December 7 PDF is included verbatim. The source build currently corresponds to December 3.

## Draft pull request verification

[Pull request 4](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN/pull/4) targets main. At the initial restructure commit, both Python matrix jobs passed the tests, wheel build and clean-install smoke test. The Python 3.10 suite recorded 104 passes and one skip. The paper workflow compiled the three December 3 wrappers and checked the logs for unresolved references. After formatting, Ruff 0.11.13 passed locally. Historical report literals retain their original line breaks. The vendored upstream implementation is unchanged.

The 315 source paths comprise 197 moves, 95 retained paths, 21 release inputs and two empty markers kept only in the archive. The reviewed tree contains no dangling symbolic links or files larger than 1 MB. Legacy runner links are intentional to support the archived AWS commands.

Both v2 Tiny checkpoints are 1,449,354 bytes. The Tiny Generic ONNX graph is 1,523,543 bytes. Their SHA-256 digests match the paper receipts. A public Hub commit and verification of downloads are still pending.

## Final software verification

At commit `6c1a3cc3b53b7d5a50d480e805ccf5f4e2839ac7`, the [Python matrix](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN/actions/runs/47843732352), [lint](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN/actions/runs/47843732302) and [paper build](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN/actions/runs/47843732301) passed. Before restructuring, the suite had 103 passes and one skip. The final Python 3.12 suite had 105 passes and one skip, including the new README and ONNX tests. CI verified wheel installation and compiled all three December 3 paper wrappers.

All 49 retained or moved CSV and JSON files matched their original bytes. The SHA-256 of the final December 7 PDF matches the supplied file: `9afa12ea75d8e53caeae0c476693bc2e1af7f07ef73663ce627af320511ba4c8`. The paper index identifies all seven final figures by page. The v6 LaTeX source and public weights remain pending.
