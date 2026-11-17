# Paper 2 — Matched CPU serving efficiency and shape-specific ONNX quantization

**Working title:** CPU Inference and Shape-Specific INT8 Quantization Trade-offs for Compact Tabular Prior-Data-Fitted Networks

**Study basis:** Completed E4 matched x86 CPU profiling and E10 real held-out context-draw ONNX FP32-versus-INT8 comparisons, plus contextual accuracy findings from E5. E4 contains 34 matched task/context profiles for 9 methods (306 method profiles). E10 contains 671 matched context draws across 34 unique dataset/context graph pairs. E9 physical ARM was *not* performed.

## Results-oriented abstract draft

**Background.** Clinical tabular systems can face CPU, memory and model-storage constraints, but compact PFNs must be evaluated against both larger foundation models and inexpensive classical baselines. **Methods.** We analyzed 34 matched x86 CPU task/context configurations, with nine methods executed under the same single-query timing protocol. Separately, FP32 and dynamically quantized INT8 ONNX graphs were evaluated in 671 matched real held-out context draws. Paired timing ratios were summarized within source cohorts rather than treating repeated context draws as independent patients. **Results.** In matched CPU profiles, the median TabPFN v2/tiny-mixture p50 latency ratio was **93.6×**; the geometric source-cohort-equal ratio was **93.6×** (exploratory bootstrap interval **90.0×–97.3×**). However, measured median logistic/XGBoost/LightGBM single-query latencies were lower than tiny-mixture latency. Across 34 distinct fixed-shape ONNX graph pairs, INT8 reduced graph file size by a median **64.7%**. Source-cohort-equal AUROC change was **+0.030 percentage points** (95% bootstrap interval −0.061 to +0.162), which does not demonstrate clinical equivalence. INT8 was slower at contexts 16–32 (latency ratios >1) and faster at contexts 128–512 (ratios <1); at context 512, only two source cohorts contributed, precluding a useful across-cohort interval. **Conclusions.** Compact PFNs have a large measured serving-latency advantage over TabPFN v2 on the tested x86 CPU conditions, whereas quantization creates a context-dependent speed/storage trade-off. Findings should not be extrapolated to ARM battery consumption or unrestricted input shape handling.

## Core claims and limitations

- **Matched CPU speed:** Per-profile tiny mixture p50 median ≈11.6 ms; TabPFN v2 ≈1,212 ms; XGBoost ≈0.57 ms. The tiny model is faster than TabPFN v2 but not faster than inexpensive classical estimators on this hardware. The baseline composition and evaluation/protocol must be described in the paper.
- **Memory observations:** The median observed process RSS increment is ~362 MB for tiny mixture and ~551 MB for TabPFN v2. These are samples of resident memory *after* context fitting and warmup, not true peak RAM or model-card memory. The x86 process snapshots do not establish mobile memory budgets.
- **ONNX graph size:** A median 64.7% decrease in fixed-shape graph file size is a measured on-disk saving. It is not evidence of the same percentage reduction in runtime resident RAM.
- **Accuracy at quantization:** Mean source-cohort-equal AUROC change +0.030 percentage points, with interval spanning small losses and gains. Without a prespecified noninferiority/equivalence margin and independent cohort, neither noninferiority nor safety has been demonstrated.
- **Context-dependent speed:** Geometric source-cohort INT8/FP32 p50 latency ratios were approximately 1.036 at context 16, 1.057 at 32, 1.019 at 64, 0.952 at 128, 0.945 at 256, and 0.933 at 512 (512 estimated from only two source cohorts). Values below 1 favor INT8; at small contexts, quantization can hurt latency.
- **Shape tracing:** The E10 export is explicitly shape-specific and produced tracing warnings in the evaluation logs. Dynamic input-length support, graph portability, and execution-provider behavior must be tested separately before deployment promises.
- **ARM not measured:** No physical ARM/Android device, energy benchmark or battery life results exist in this evidence. The second manuscript must not imply these results are measured.

## Paper 2 figure plan

| Main-figure ID | Figure | Scientific function |
|---|---|---|
| P2_F01 | CPU latency ECDF | Displays all 34 configurations without arbitrary bar-chart aggregation |
| P2_F02 | Matched TabPFN v2 vs tiny latency scatter | Shows paired speed advantage and context dependence |
| P2_F03 | CPU latency versus process RSS | Highlights performance/memory trade-offs and classical baselines |
| P2_F04 | INT8 vs FP32 p50 scatter | Makes cross-context speed parity and reversals visible |
| P2_F05 | Quantization speed crossover vs context | Best key result for optimizing conditional quantization strategy |
| P2_F06 | Compression vs AUROC change | Shows 34 distinct model graph pairs, avoids 671-fold pseudoreplication of graph size |

## Suggested engineering implications

A context-aware serving or export policy could select FP32 for shorter contexts and INT8 for longer contexts, subject to further shape, CPU, workload and precision verification. This is a **hypothesis** motivated by the measured crossover, not an implemented, validated policy. A portable device benchmark requires E9 native CPU process, startup/cold-run latency, thermal and energy measurements, and memory high-water capture.

**Disclosure boundary:** derived metrics are aggregate/per-draw summaries. Keep actual frozen patient datasets, individual predictions and model weights in private storage. Confirm internal research release permissions before posting the figures, results or script to a public repository.
