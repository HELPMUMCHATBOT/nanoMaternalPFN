# Reproduction

From the repository root, install Python 3.10 or later and run `python -m pip install -e ".[paper,data,edge,dev]"`. Use TeX Live with latexmk for manuscript builds.

1. Run `python paper/scripts/build_results.py` to verify the matched aggregate results without editing evidence. Run `make figures` to regenerate the two plots supported by that script.
2. Run `make paper` for the three December 3 source builds. The supplied v7 ICML and NeurIPS PDFs, their hashes and figure pages are listed in [the paper index](../paper/README.md).
3. To acquire original data, consult the [source register](data_card.md) and `python experiments/runners/01_acquire_open_sources.py --help`. Regenerating the exact original predictions requires the frozen input arrays and their recorded hashes, the two Tiny v2 weights, and the exact single-estimator TabPFN baseline. Aggregate CSVs cannot reconstruct patient rows.
4. Run `python scripts/train.py --help` for synthetic training options. `python scripts/evaluate.py --help` describes the historical development runner. Its broader comparison and settings differ from the headline replay. The [evidence index](../paper/evidence/README.md) identifies the replay packages and profiling receipts.
