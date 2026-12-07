# Paper versions

[Final ICML v6 PDF, 7 December 2026](preprints/nanoMaternalPFN_ICML_v6.pdf). The LaTeX wrappers below build the 3 December revision. Final v6 source is pending.

# nanoMaternalPFN manuscript and review revision

The 3 December 2026 revision uses one manuscript body with NeurIPS and ICML preprint wrappers. The main comparison uses the two original Tiny v2 checkpoints and the same one-estimator TabPFN v2 configuration for the x86-64 predictive and cost studies. The development experiments and responses remain accessible through the review archive.

| Material | Location |
|---|---|
| NeurIPS and ICML source | [NeurIPS](neurips.tex) · [ICML](icml.tex) · [Shared sections](sections/) · [NeurIPS PDF](preprints/neurips.pdf) · [ICML PDF](preprints/icml.pdf) |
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
~~~

The frozen arrays and original checkpoints are required to reproduce inference.
The artifact hashes and summary tables support verification of the paper figures.
The correction register indexes the earlier run packages. Some detailed packages
remain in the research archive because this branch is public.
