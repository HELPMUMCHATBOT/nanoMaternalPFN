# Reproduce statistics and figures from the metrics-only research ZIP

Requires Python 3.10+ with `numpy`, `pandas`, `matplotlib`, and Pillow (only for optional overview contact sheets).

```bash
python -m pip install numpy pandas matplotlib pillow
python nmpfn_papers_analysis.py \
  --input /path/to/nmpfn_verified_metrics_review.zip \
  --output /path/to/new/output_directory
```

The source ZIP SHA256 must be `b642bf0d531f1ff0145b7d191e0d6e9de769690d5ba70fc55e9a511d394c7f0c` for strict reproducibility. The script checks the internal manifest SHA256 values, input fingerprint, experimental counts, and repeated-draw keys. It writes 13 journal figures twice (PNG and editable SVG), 12 CSV analysis tables, the method/limitations report, and a provenance JSON. Only aggregate/per-draw metrics are loaded; no clinical rows are needed.

**Caution:** These are exploratory retrospective analyses over only seven source cohorts. Twenty thousand *source-cohort* bootstrap resamples per contrast do not create 20,000 independent subjects. Model-comparison p-values are exact cohort-level sign flips; Holm correction is across the 16 AUROC contrasts, not across every possible metric/plot. Source-cohort uncertainty must not be interpreted as prospective clinical validity.
