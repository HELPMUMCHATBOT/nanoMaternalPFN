# Experiment runners

Run commands from the repository root. The [reproduction guide](../docs/REPRODUCE.md) lists the required inputs and the [evidence index](../results/evidence/README.md) links to completed runs.

| Directory | Use it for | Start with |
|---|---|---|
| [`benchmark/`](benchmark/) | Frozen-draw comparisons, matched CPU profiling and controlled training | [Benchmark folder](benchmark/) |
| [`runners/`](runners/) | Data acquisition, synthetic training, baseline evaluation and CPU profiling | [Data-acquisition runner](runners/01_acquire_open_sources.py) · [Evaluation runner](runners/18_run_complete_benchmark.py) |
| [`sagemaker/`](sagemaker/) | AWS training and benchmark entry points | [SageMaker guide](../docs/SAGEMAKER_G5_AND_OPEN_COHORTS.md) |
| [`analysis/`](analysis/) | Statistics, report generation and evidence-bundle verification | [Evidence verification runner](analysis/run_paper_evidence.py) |
| [`archive/`](archive/) | Supplemental studies and historical runners | [Archived experiment index](archive/README.md) |

To check the bundled aggregate evidence, run `python results/scripts/build_results.py`. To inspect an experiment runner's configuration before starting a run, use its `--help` option.
