# nanoMaternalPFN

![nanoMaternalPFN. Lightweight tabular foundation models for maternal and perinatal health prediction.](assets/readme-banner.svg)

[![Tests](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-17634f)](pyproject.toml)
[![Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-17634f)](LICENSE)

[ICML v7](paper/preprints/nanoMaternalPFN_ICML_v7.pdf) · [NeurIPS v7](paper/preprints/nanoMaternalPFN_NeurIPS_v7.pdf) · [Quickstart](#quickstart) · [Architecture](#architecture) · [Results](#matched-benchmark) · [Reproduction](docs/REPRODUCE.md) · [Documentation](docs/README.md)

nanoMaternalPFN studies how much predictive discrimination a compact tabular model retains when it has only a few dozen labeled examples and runs on a CPU. The models learn from synthetic tasks during pretraining and use labeled examples as context at inference, with frozen weights.

**Start here**

| If you want to… | Go to |
|---|---|
| Run model inference | [Quickstart](#quickstart) and [checkpoint inventory](#model-family) |
| Check a reported number | [Matched benchmark](#matched-benchmark) and [evidence index](paper/evidence/README.md) |
| Rebuild the paper or figures | [Paper and figure index](paper/README.md) |
| Revisit a development experiment | [Experiment runners](experiments/README.md) and [research archive](#research-archive) |

## Quickstart

Clone the repository and install the package in a Python 3.10+ environment.

```bash
git clone https://github.com/HELPMUMCHATBOT/nanoMaternalPFN.git
cd nanoMaternalPFN
python -m pip install -e .
```

Check the bundled aggregate results without the model weights or original data:

```bash
python -m pip install matplotlib
python paper/scripts/build_results.py
```

For inference, place the verified Tiny Generic v2 checkpoint at `checkpoints/tiny_generic.best.inference.pt` or set `NANOMATERNALPFN_CHECKPOINT_DIR` to its directory. The example uses synthetic data.

```python
import numpy as np
from nanomaternalpfn import NanoMaternalPFNClassifier, load_checkpoint

checkpoint = load_checkpoint("nanoMaternalPFN-Tiny-Generic-v2")
model = NanoMaternalPFNClassifier(checkpoint)
X = np.array([[0., 1.], [1., 0.], [1., 1.], [0., 0.]])
y = np.array([0, 1, 1, 0])
model.fit(X, y)
probabilities = model.predict_proba([[0.5, 1.]])
print(probabilities)
```

Use the `edge` extra for ONNX tools, `paper` for benchmark comparators and plots, `data` for data acquisition, and `dev` for tests and linting. The [reproduction guide](docs/REPRODUCE.md) links to the full installation and experiment instructions.

## Architecture

[![nanoMaternalPFN architecture showing input encoding, the alternating-attention backbone, and the standalone classifier readout](assets/architecture-v7.png)](paper/preprints/nanoMaternalPFN_ICML_v7.pdf#page=5)

*Model architecture from Figure 3 of the ICML v7 preprint.*

## Matched benchmark

The paper compares both Tiny v2 checkpoints with single-estimator TabPFN v2 on eight retrospective tasks from seven source cohorts. The primary analysis covers 471 matched draws with 16–64 labeled records.

![Paired AUROC differences and warmed single-query CPU latency](paper/figures/performance-and-cpu.svg)

| Checkpoint | AUROC difference vs TabPFN v2 | Cohort-level 95% CI |
|---|---:|---:|
| Tiny Generic v2 | +0.41 pp | −3.42 to +4.23 pp |
| Tiny Mix70 v2 | −0.05 pp | −2.54 to +2.43 pp |

The analysis found no detectable AUROC difference. TabPFN v2 had higher observed accuracy and lower Brier score and ECE15. The maternal-prior sweep gave no improvement that survived multiplicity adjustment.

| Matched x86-64 CPU runtime | First prediction | Warmed single-query latency | Peak memory |
|---|---:|---:|---:|
| TabPFN v2, PyTorch | 3.22 s | 66.38 ms | 527 MiB |
| Tiny Generic v2, PyTorch | 1.20 s | 6.01 ms | 283 MiB |
| Tiny Generic v2, ONNX Runtime | 0.34 s | 4.39 ms | 121 MiB |

The ONNX replay preserved predicted labels across all 471 matched draws. See the [task and context results](paper/evidence/focused/x86_metrics_by_task_budget.csv), [CPU evidence](paper/evidence/README.md#focused-comparison), and [ONNX parity summary](paper/evidence/focused/onnx_parity_summary.json).

## Model family

| Size | Parameters | Role in the paper |
|---|---:|---|
| Tiny | 356,547 | Two v2 checkpoints in the matched benchmark |
| Small | 829,827 | Separately trained pilot |
| Base | 2,750,403 | Larger family configuration |

| Tiny v2 checkpoint | Synthetic training tasks | PyTorch size | SHA-256 prefix |
|---|---|---:|---|
| `nanoMaternalPFN-Tiny-Generic-v2` | Generic prior | 1.45 MB | `439b4cbd` |
| `nanoMaternalPFN-Tiny-Mix70-v2` | Mixture with 70% maternal-informed tasks | 1.45 MB | `9925caf0` |

Public weight downloads are pending. The [model card](docs/model_card.md) records the full checkpoint hashes and intended use. The [data card](docs/data_card.md) lists all eight evaluation tasks and their sources.

**Research use only.** On three retrospective endpoints all three evaluated models had worse Brier scores than a constant fitted to the labeled context. Clinical decisions and individual risk estimation require independent validation.

## Repository layout

| Path | Contents |
|---|---|
| [`src/nanomaternalpfn`](src/nanomaternalpfn/) | Model, classifier, synthetic priors and evaluation utilities |
| [`configs`](configs/) | Model, prior, pretraining and benchmark settings |
| [`scripts`](scripts/) | Training, evaluation, export and profiling entry points |
| [`experiments`](experiments/) | Frozen-draw evaluation, training and SageMaker runners |
| [`paper`](paper/) | Preprints, figure index, available LaTeX and evidence |
| [`docs`](docs/) | Reproduction, data and model cards, and archival records |
| [`tests`](tests/) | Package, ONNX parity and reproduction checks |

## Research archive

The original research branches are available through permanent archive tags. The evidence release includes supplemental result tables, figures, run receipts and SHA-256 checksums. [Archived branch index](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN-research-archive/tree/docs/archive-index) · [Evidence release](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN/releases/tag/paper-evidence-v1)

## Citation

```bibtex
@article{nanoMaternalPFN2026,
  title = {nanoMaternalPFN: A Family of Efficient Lightweight Tabular Foundation Models for Maternal and Perinatal Health Prediction},
  author = {Jeremiah Adepoju and Thanni Adewuyi and Qahhar Okenla and Sandra Oko-Oba and Lily Aimas-Love and Ephraim Usani and Azeemah Bayero and Abiodun Adereni},
  year = {2026}
}
```

## Licence and acknowledgments

Apache-2.0. HelpMum Africa supported the work. The core includes code from nanoTabPFN. See [NOTICE](NOTICE).
