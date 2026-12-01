# `src/visualization`

Plots and tables for AF, \(R^2\), IQS, and error-region inspection (paper figures / QC).

## Overview

| Script | Role |
|--------|------|
| `compare_af_imputed_vs_wgs.py` | AF imputed vs WGS (+ log–log plot) |
| `r2_comparison*.py` / `r2_delta_focus_with_ginc.py` | \(R^2\) tool vs GINC (debug) |
| `IQS_*.py` | IQS box / violin / delta plots |
| `exp_c_paper_figures.py` | **Exp C paper pack** Fig C1–C5 + Table C1 / MAF Δ (TSV+LaTeX) → `results/exp_c/` |
| `inspect_imputation_errors.py` / `inspect_error_regions.py` | Local error windows |
| `statistic.py` / `count_error_direction*.py` | Aux summaries |

## Prerequisites

```bash
export DATA_ROOT="${DATA_ROOT:-../../data}"
# matplotlib / pandas / numpy from project env
```

## Quick start — AF comparison

```bash
cd src
python visualization/compare_af_imputed_vs_wgs.py \
  --imputed "$DATA_ROOT/HGDP/output/imputing/beagle/beagle/HGDP_chr7_50Kb_OMNI_missing.imputed.vcf.gz" \
  --wgs "$DATA_ROOT/HGDP/gnomad.genomes.v3.1.2.hgdp_tgp.chr7_for_phasing_imputation.vcf.gz" \
  --region chr7:101548413-105629677 \
  --out "$DATA_ROOT/HGDP/output/imputing/beagle/beagle/af_comparison.csv" \
  --plot "$DATA_ROOT/HGDP/output/imputing/beagle/beagle/af_loglog_plot.png"
```

GINC-refined VCF (same region):

```bash
python visualization/compare_af_imputed_vs_wgs.py \
  --imputed "$DATA_ROOT/HGDP/output/imputing/gip/beagle/beagle/HGDP_chr7_50Kb_OMNI_missing.imputed_AF.vcf.gz" \
  --wgs "$DATA_ROOT/HGDP/gnomad.genomes.v3.1.2.hgdp_tgp.chr7_for_phasing_imputation.vcf.gz" \
  --region chr7:101548413-105629677 \
  --out "$DATA_ROOT/HGDP/output/imputing/gip/beagle/beagle/af_comparison.csv" \
  --plot "$DATA_ROOT/HGDP/output/imputing/gip/beagle/beagle/af_loglog_plot.png"
```

## Notes

- Prefer writing figures under `results/exp_c/` (paper vs debug) or next to the scored VCF; keep region / cohort in the filename.
- Metric scripts that need Job C TSVs usually consume outputs of `evaluation.sh` or `compare_imputed_gt_r2.py`.

## Related

- Evaluation: [`../evaluation.sh`](../evaluation.sh)
- Baselines: [`../../docs/baselines/README.md`](../../docs/baselines/README.md)
- Root: [`../../README.md`](../../README.md)
