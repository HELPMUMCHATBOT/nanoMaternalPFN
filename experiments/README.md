# Experiment runners

Run commands from the repository root. The [reproduction guide](../docs/REPRODUCE.md) lists the required inputs and the [evidence index](../paper/evidence/README.md) links to completed runs.

| Directory | Use it for | Start with |
|---|---|---|
| [`benchmark/`](benchmark/) | Frozen-draw comparisons, matched CPU profiling and controlled training | [Evaluation protocol](../docs/experiment_protocol.md) |
| [`runners/`](runners/) | Data acquisition, synthetic training, baseline evaluation and CPU profiling | [Data-acquisition runner](runners/01_acquire_open_sources.py) · [Evaluation runner](runners/18_run_complete_benchmark.py) |
| [`sagemaker/`](sagemaker/) | AWS training and benchmark entry points | [AWS benchmark guide](../docs/COMPLETE_AWS_PAPER_BENCHMARK.md) |
| [`paper/`](paper/) | Earlier report and figure generators | [Evidence verification runner](paper/run_paper_evidence.py) |
| [`archive/`](archive/) | Supplemental studies and historical runners | [Archived experiment index](archive/README.md) |

To check the paper's bundled aggregate evidence, run `python paper/scripts/build_results.py`. To inspect an experiment runner's configuration before starting a run, use its `--help` option.
