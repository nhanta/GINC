#!/bin/bash
# End-to-end GINC on a small slice of Experiment B, on CPU (about 8 minutes on
# 4 cores): donor selection, Prefer-DS decode and softblend export of a
# Beagle 5.5/Beagle callset, then scoring of GINC and of the Beagle baseline
# against WGS truth.
#   bash examples/expB_mini/run_example.sh          (from the repository root)
# Needs bcftools and the Python environment of README.md.
# Output: examples/expB_mini/out/ (summary.txt holds the result table).
set -euo pipefail
EX="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${EX}/../.." && pwd)"
D="${EX}/data"
OUT="${OUT:-${EX}/out}"
NAME=HGDP_chr7_mini.imputed

export CUDA_VISIBLE_DEVICES="" GINC_NUM_GPUS=0
CHIP="${D}/chip.vcf.gz" PANEL="${D}/panel.vcf.gz" TOOL_VCF="${D}/${NAME}.vcf.gz" \
MAP="${D}/genetic_map.txt" IMPUTER=beagle PHASER=beagle CHUNK=20000 BLOCKS=1 \
OUT="${OUT}" NAME="${NAME}" bash "${REPO}/src/run_ginc.sh"

echo "=== Scoring GINC and the Beagle baseline against WGS truth"
cp -L "${D}/${NAME}.vcf.gz" "${OUT}/data/${NAME}.baseline.vcf.gz"
export GINC_BENCH_DEVICE=numpy GINC_BENCH_METRIC_BASIS=dosage
cd "${REPO}/src"
bash evaluation.sh -wgs_vcf "${D}/wgs_truth.vcf.gz" -ginc_vcf "${OUT}/data/ginc/${NAME}.imputed.vcf.gz" > "${OUT}/eval_ginc.log" 2>&1
bash evaluation.sh -wgs_vcf "${D}/wgs_truth.vcf.gz" -ginc_vcf "${OUT}/data/${NAME}.baseline.vcf.gz" > "${OUT}/eval_baseline.log" 2>&1
python3 "${EX}/summarize.py" "${OUT}/data/${NAME}.baseline.vcf.gz_per_variant_results.txt" \
  "${OUT}/data/ginc/${NAME}.imputed.vcf.gz_per_variant_results.txt" | tee "${OUT}/summary.txt"
