# Manuscript revision provenance

| Study | Evidence in this package | Scope |
|---|---|---|
| Original benchmark and review points 1–8 | `evidence/original`, `evidence/followup`, `evidence/review-5-7`, `evidence/review-8`, `runner` | Earlier frozen comparisons and arm64 timing. The recorded input fingerprint is `5fbccbefb2861a6c347f0898a2ae7cd074088820dabc46d745901d0fb6e3cba2`. The original evaluation source revision is `bd6041e72b9aaa9ee3e9ed7b26b285ec1977c433`. |
| Repeated distillation and probe/generator checks | `evidence/nanoMaternalPFN_Four_Followups_Verified_2026-11-28.zip` | Three paired A10G seeds, both teachers, all 160 candidates on four probe populations, and the single-seed generator sensitivity experiment. Use the corrected generator interaction CSV in this package. |
| Joint perturbation experiment | `evidence/nanoMaternalPFN_Joint_Corruption_Verified_2026-12-01.zip` | Matched 671 draws. Paired intervals compare perturbation arms within model. |
| Nigerian retrospective extension | `evidence/nanoMaternalPFN_Nigeria_Tiny_Base_Family_Evaluation_2026-12-02.zip` | The eight checkpoint digests match the frozen evaluation input manifest. The recorded provenance distinguishes each checkpoint from its ensemble use. Report 64-label leaders as exploratory and budget-specific. |
| U.S. and hardware pilots | `evidence/external-natality` and `evidence/desktop-and-android` | U.S. Natality holdout, cold-start synthetic fixtures in a named x86-64 host, and desktop parity for the packaged APK. No physical-phone results. |
| Small online pilot | `../small` | New checkpoint, keyed training receipt, synthetic-only selection, new scoring tables at 64 labels and execution receipts. This is a separate pilot. |
| Prospective and fresh-cohort plans | `../validation` | Candidate model and context digests, fixed comparison, and tested local runner. Registry approval, site activation, and fresh results remain pending. |

## Original Small search

The original weights ZIP has four Tiny and four Base checkpoint files. We reviewed all ten available branch READMEs as well as the prior source manifest and C1–C6 evidence README. The project documentation specifies Small's dimensions. The searched standard checkpoint paths returned no artifact. The original research branch identifies the metrics release as a metrics-only package. This is limited to the supplied archive and repository evidence available here. Private historical storage outside the recovered artifacts was not inspected.

## Bibliography and byline

Both venue variants contain 65 distinct references, each cited in the text. Both LaTeX builds resolve citations, figures and tables. The five new data references were checked against their source records. Selected inherited references were checked against their primary record, including the UCI task releases, TabSwift, TabICL, TabDPT, Mitra, TALENT, the PhysioNet VAT release, the clinical TabPFN comparison, and TRIPOD+AI. Unused entries were pruned and relevant method citations connected to their uses. This is a source spot-check, not a publisher-by-publisher verification of all inherited entries.

The preprints use Jeremiah Adepoju, Independent researcher, from the previously supplied author information. The affiliation is separate from the HelpMum Africa support acknowledgment. A correspondence address was not supplied. The ICML preprint wrapper omits an otherwise mandatory placeholder error for a missing correspondence address.

## Remaining historical records

The exact original benchmark x86-64 processor SKU and clock settings, original Rdatasets/MASS repository revision, and certain legacy checkpoint selections or environment receipts remain unverified. The documented original input fingerprint, archive digests, matched replays, and checkpoint hashes support the comparisons tied to those records. The new pilot and context lock each have independent receipts. The source archives package aggregate metrics and reproducibility code. The authorized original upstream data and the original model archive are separately acquired inputs.
