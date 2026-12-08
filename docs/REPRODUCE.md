# Reproduction

From the repository root, install Python 3.10 or later and run `python -m pip install -e ".[paper,data,edge,dev]"`.

1. Run `python results/scripts/build_results.py` to verify the matched aggregate results against the evidence files. Run `make figures` to regenerate the result figures from the same files.
2. To acquire original data, consult the [data card](data_card.md) and `python experiments/runners/01_acquire_open_sources.py --help`. Regenerating the exact original predictions requires the frozen input arrays and their recorded hashes, the two Tiny v2 weights, and the exact single-estimator TabPFN baseline. Aggregate CSVs cannot reconstruct patient rows.
3. Run `python scripts/train.py --help` for synthetic training options. `python scripts/evaluate.py --help` describes the development evaluation runner, whose comparison and settings differ from the headline replay. The [evidence index](../results/evidence/README.md) identifies the replay packages and profiling receipts.
4. With the draw-level prediction files, `python results/scripts/drawlevel_figures.py --help` builds the task-level forest plot and reliability diagrams.
