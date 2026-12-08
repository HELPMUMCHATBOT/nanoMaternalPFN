# Manuscript, figures and evidence

[Repository home](../README.md) · [Reproduction guide](../docs/REPRODUCE.md) · [Evaluation evidence](evidence/README.md)

## Read the v7 preprint

| Format | Pages | SHA-256 |
|---|---:|---|
| [ICML v7](preprints/nanoMaternalPFN_ICML_v7.pdf) | 20 | `915f9cda1a173e676da458852018db77ca4e7da33f2be51cb53a348300299417` |
| [NeurIPS v7](preprints/nanoMaternalPFN_NeurIPS_v7.pdf) | 22 | `210a1167b5ec746a2b94653568b08254f1252c32e5527ecce392252c76d3028f` |

The [ICML v6 PDF](preprints/nanoMaternalPFN_ICML_v6.pdf) is an earlier revision. The checked-in LaTeX wrappers build the December 3 revision. The v7 source bundle is pending.

## Figures in v7

| Figure | Subject | ICML page | NeurIPS page |
|---|---|---:|---:|
| 1 | Discrimination and inference cost at 16–64 labels | [3](preprints/nanoMaternalPFN_ICML_v7.pdf#page=3) | [2](preprints/nanoMaternalPFN_NeurIPS_v7.pdf#page=2) |
| 2 | Attention patterns for tabular in-context learning | [3](preprints/nanoMaternalPFN_ICML_v7.pdf#page=3) | [4](preprints/nanoMaternalPFN_NeurIPS_v7.pdf#page=4) |
| 3 | Overview of nanoMaternalPFN | [5](preprints/nanoMaternalPFN_ICML_v7.pdf#page=5) | [5](preprints/nanoMaternalPFN_NeurIPS_v7.pdf#page=5) |
| 4 | Information flow through one nanoMaternalPFN block | [12](preprints/nanoMaternalPFN_ICML_v7.pdf#page=12) | [13](preprints/nanoMaternalPFN_NeurIPS_v7.pdf#page=13) |
| 5 | Task-level Brier skill against context-fitted class frequencies | [14](preprints/nanoMaternalPFN_ICML_v7.pdf#page=14) | [15](preprints/nanoMaternalPFN_NeurIPS_v7.pdf#page=15) |
| 6 | Development results by labeled-context budget | [15](preprints/nanoMaternalPFN_ICML_v7.pdf#page=15) | [16](preprints/nanoMaternalPFN_NeurIPS_v7.pdf#page=16) |
| 7 | Controlled synthetic-prior sweep | [16](preprints/nanoMaternalPFN_ICML_v7.pdf#page=16) | [17](preprints/nanoMaternalPFN_NeurIPS_v7.pdf#page=17) |

The [archived development plots](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN-research-archive/tree/a80c871b0923d5a8dd508029fc3c9eae690e0d20/research/c1_c6_20261113/figures) include the later measured-figure revision.

## December 3 manuscript and review revision

The 3 December 2026 revision uses one manuscript body with NeurIPS and ICML preprint wrappers. The main comparison uses the two original Tiny v2 checkpoints and the same one-estimator TabPFN v2 configuration for the x86-64 predictive and cost studies. The development experiments and responses remain accessible through the review archive.

| Material | Location |
|---|---|
| NeurIPS and ICML source | [NeurIPS](neurips.tex) · [ICML](icml.tex) · [Anonymous NeurIPS](neurips_review.tex) · [Shared sections](sections/) · [NeurIPS PDF](preprints/neurips.pdf) · [ICML PDF](preprints/icml.pdf) |
| Figure files | [Current figures](figures/) · [Development figures](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN/releases/download/paper-evidence-v1/development-figures.zip) |
| Headline numbers, checkpoints and task and context metrics | [Focused evidence](evidence/focused/) · [Claims ledger](review/December_03_Claims_and_Changes.md) |
| Original comments and correction coverage | [Correction register](review/Correction_Register_2026-12-02.md) · [Detailed response](review/Reviewer_Response_2026-12-02.md) |
| Earlier follow-ups and later transfer studies | [Archive index](evidence/README.md) · [Archive checksums](evidence/review-archive/inventory.csv) |

## Build and verify the 3 December revision

From this directory, run the Python script to check task and context metrics covering 471 matched draws, verify
the source-level intervals, match the 24 profile settings, and optionally regenerate the
figure files with `--figures`. The script needs NumPy and Matplotlib.

~~~sh
python scripts/build_results.py
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build/neurips neurips.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build/icml icml.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build/neurips_review neurips_review.tex
~~~

The frozen arrays and original checkpoints are required to reproduce inference.
The artifact hashes and summary tables support verification of the paper figures.
The correction register indexes the earlier run packages. Some detailed packages
remain in the research archive because this branch is public.
