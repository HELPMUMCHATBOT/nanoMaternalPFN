# nanoMaternalPFN: A Family of Efficient Lightweight Tabular Foundation Models for Maternal and Perinatal Health Prediction

[![Tests](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN/actions/workflows/tests.yml/badge.svg)](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN/actions/workflows/tests.yml) · Apache-2.0 · Python 3.10+ · [ICML paper](paper/preprints/nanoMaternalPFN_ICML_v7.pdf) · [NeurIPS paper](paper/preprints/nanoMaternalPFN_NeurIPS_v7.pdf)

nanoMaternalPFN is a family of lightweight prior-fitted networks for research on few-label maternal and perinatal classification. Pretrained weights stay frozen during prediction.

## Install

`python -m pip install -e .`

| Extra | Use |
|---|---|
| edge | ONNX inference and CPU profiling |
| pretrain | Synthetic replay training |
| paper | Benchmark comparators and plots |
| data | Public dataset acquisition |
| hub | Checkpoint downloads |
| dev | Tests, lint and packaging |
| all | All optional dependencies |

## Quickstart

Place the verified Tiny Generic v2 weights at `checkpoints/tiny_generic.best.inference.pt` or set `NANOMATERNALPFN_CHECKPOINT_DIR` to their directory. The example uses synthetic input.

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

## Checkpoints

| Checkpoint | Parameters | Prior | SHA-256 prefix | PyTorch file | Download |
|---|---:|---|---|---|---|
| nanoMaternalPFN-Tiny-Generic-v2 | 356,547 | Generic | 439b4cbd | 1.45 MB | Publication pending |
| nanoMaternalPFN-Tiny-Mix70-v2 | 356,547 | 70% maternal-informed tasks | 9925caf0 | 1.45 MB | Publication pending |

## Results

Eight retrospective tasks from seven source cohorts, 16–64 labeled records, 471 matched draws, single-estimator TabPFN v2 as comparator.

AUROC difference: Tiny Generic +0.41 pp (cohort-level 95% CI −3.42 to +4.23); Tiny Mix70 −0.05 pp (−2.54 to +2.43). No detectable AUROC difference. TabPFN v2 had higher observed accuracy and lower Brier score and ECE15.

x86-64 CPU, PyTorch, one thread: warmed latency 6.01 ms vs 66.38 ms; first prediction 1.20 s vs 3.22 s; peak memory 283 MiB vs 527 MiB. ONNX Runtime: 0.34 s, 121 MiB, predicted labels unchanged.

The maternal-prior sweep gave no improvement that survived multiplicity adjustment.

## Reproduction

[Reproduction instructions](docs/REPRODUCE.md) · [Manuscript and builds](paper/README.md)

## Repository layout

| Directory | Contents |
|---|---|
| src/nanomaternalpfn | Installable library |
| configs | Model, prior, training and evaluation settings |
| scripts | Command-line entry points and compatibility links |
| experiments | Benchmark, training and SageMaker runners |
| paper | Manuscript, figures and evidence |
| docs | Model card, data card, history and maintenance records |
| tests | Tests and small fixtures |

## Intended use

Research use only. The paper evaluates retrospective prediction. On three endpoints all three tested models had worse Brier scores than a context-fitted constant. Clinical decisions and individual risk estimation require independent validation.

## Archive

[Branch and tag index](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN-research-archive/tree/docs/archive-index) · [Evidence release](https://github.com/HELPMUMCHATBOT/nanoMaternalPFN/releases/tag/paper-evidence-v1)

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
