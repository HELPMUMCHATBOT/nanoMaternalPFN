# Results

| Path | Contents |
|---|---|
| [`evidence/focused/`](evidence/focused/) | Matched x86-64 comparison: task and budget metrics for 471 draws, paired intervals, CPU profiles for 24 settings, ONNX parity |
| [`evidence/development/`](evidence/development/) | Development-run scores by context budget and the paired contrasts for the training ablations and prior sweep |
| [`evidence/review-archive/`](evidence/review-archive/) | Checksums of the supplemental packages attached to the `paper-evidence-v1` release |
| [`figures/`](figures/) | Result figures as PDF and SVG |
| [`scripts/`](scripts/) | `build_results.py` checks the headline numbers; `publication_figures.py` regenerates the checked-in result figures; `drawlevel_figures.py` draws the task-level and reliability figures from draw-level predictions; `predict_onnx.py` runs the ONNX model |

Run from this folder:

```sh
python scripts/build_results.py
python scripts/publication_figures.py
```

Both scripts read only files under `evidence/` and need NumPy and Matplotlib.
