# nanoMaternalPFN model card

Tiny has 356,547 parameters, Small has 829,827 and Base has 2,750,403. The matched comparison evaluates the two Tiny v2 checkpoints. Small was a separately trained pilot.

Training uses synthetic tables. At inference the classifier conditions on labeled support examples. The intended use is few-label tabular classification research. Clinical decision support, individual risk estimation and deployment without validation are outside this evaluation.

Eight retrospective tasks from seven source cohorts, 16–64 labeled records, 471 matched draws, single-estimator TabPFN v2 as comparator.

AUROC difference: Tiny Generic +0.41 pp (cohort-level 95% CI −3.42 to +4.23); Tiny Mix70 −0.05 pp (−2.54 to +2.43). No detectable AUROC difference. TabPFN v2 had higher observed accuracy and lower Brier score and ECE15.

x86-64 CPU, PyTorch, one thread: warmed latency 6.01 ms vs 66.38 ms; first prediction 1.20 s vs 3.22 s; peak memory 283 MiB vs 527 MiB. ONNX Runtime: 0.34 s, 121 MiB, predicted labels unchanged.

The maternal-prior sweep gave no improvement that survived multiplicity adjustment.

Tiny Generic v2 SHA-256: `439b4cbdc752ffd4e8370361fe6689d2c9aa0a56ff79d7b9abfdafff594be381`. Tiny Mix70 v2 SHA-256: `9925caf0c78c88ab34e89826bae669fd6342c234ce1c4fc2ae29494576ca640b`. Synthetic priors encode simulation assumptions. The evidence covers one matched x86-64 host and seven retrospective cohorts.
