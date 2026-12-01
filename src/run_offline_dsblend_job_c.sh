#!/bin/bash
# Offline DS reblend + Job C (login node; no live ginc/*.hap touched).
#
# Required env: ALPHA_DST
# Optional: ALPHA_SRC (default 0.5), SOURCE_VCF, TEMPLATE_VCF, OUT_TAG, QC_CELLS,
#   GINC_DATA_PATH, GINC_DATA_NAME, GINC_CHIP_PATH, BEAGLE_IMPUTED_VCF, GINC_WGS_VCF
#
# Example (after live softblend export):
#   cd src
#   ALPHA_DST=0.15 OUT_TAG=a015_live_21571758 QC_CELLS=5191916 \
#     bash run_offline_dsblend_job_c.sh
#
# Override live export VCF explicitly:
#   SOURCE_VCF=../data/GAsP_chr19/beagle/beagle/ginc/GAsP_chr19_10kb_omni_filled_tags.imputed.imputed.vcf.gz \
#     ALPHA_DST=0.15 OUT_TAG=a015_live_21571758 bash run_offline_dsblend_job_c.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

if [[ -z "${ALPHA_DST:-}" ]]; then
  echo "ERROR: set ALPHA_DST (target dosage-blend α)" >&2
  exit 2
fi

ALPHA_SRC="${ALPHA_SRC:-0.5}"
DATA_PATH="${GINC_DATA_PATH:-../data/GAsP_chr19/beagle/beagle/}"
DATA_NAME="${GINC_DATA_NAME:-GAsP_chr19_10kb_omni_filled_tags.imputed}"
CHIP_PATH="${GINC_CHIP_PATH:-../data/GAsP_chr19/GAsP_chr19_10kb_omni_filled_tags_masked.vcf.gz}"
TEMPLATE_VCF="${TEMPLATE_VCF:-${BEAGLE_IMPUTED_VCF:-${DATA_PATH%/}/${DATA_NAME}.vcf.gz}}"
SOURCE_VCF="${SOURCE_VCF:-${DATA_PATH%/}/ginc/${DATA_NAME}.imputed.vcf.gz}"

_alpha_tag() {
  python3 - "$1" <<'PY'
import sys
print(f"a{int(round(float(sys.argv[1]) * 100)):03d}")
PY
}
OUT_TAG="${OUT_TAG:-$(_alpha_tag "${ALPHA_DST}")}"

OUT_DIR="${DATA_PATH%/}/ginc_offline_dsblend_${OUT_TAG}"
RAW_VCF="${OUT_DIR}/${DATA_NAME}.imputed.vcf"
GINC_VCF="${RAW_VCF}.gz"
JOB_C_DIR="${DATA_PATH%/}/mlm_job_c_r2_offline_dsblend_${OUT_TAG}"
LOG="${ROOT}/logs/job_c_offline_dsblend_${OUT_TAG}.out"

for req in "${TEMPLATE_VCF}" "${SOURCE_VCF}"; do
  if [[ ! -f "${req}" ]]; then
    echo "ERROR: missing input VCF: ${req}" >&2
    exit 2
  fi
done

mkdir -p "${OUT_DIR}" "${JOB_C_DIR}"
echo "=== offline DS-blend Job C tag=${OUT_TAG} alpha ${ALPHA_SRC}->${ALPHA_DST} ===" | tee "${LOG}"
echo "  template=${TEMPLATE_VCF}" | tee -a "${LOG}"
echo "  source=${SOURCE_VCF}" | tee -a "${LOG}"
echo "  out=${GINC_VCF}" | tee -a "${LOG}"

python3 "${ROOT}/ginc/reblend_ds_vcf.py" \
  --template-vcf "${TEMPLATE_VCF}" \
  --source-vcf "${SOURCE_VCF}" \
  --output-vcf "${RAW_VCF}" \
  --alpha-src "${ALPHA_SRC}" \
  --alpha-dst "${ALPHA_DST}" \
  2>&1 | tee -a "${LOG}"

bgzip -f "${RAW_VCF}"
bcftools index -f "${GINC_VCF}"

export GINC_JOB_C_BP_WINDOWS="${GINC_JOB_C_BP_WINDOWS:-0}"
if [[ -n "${QC_CELLS:-}" ]]; then
  export GINC_EXPORT_QC_CELLS="${QC_CELLS}"
fi

set +e
bash "${ROOT}/run_mlm_job_c_r2.sh" \
  -data_path "${DATA_PATH}" \
  -data_name "${DATA_NAME}" \
  -chip_path "${CHIP_PATH}" \
  -ginc_imputed_vcf "${GINC_VCF}" \
  -beagle_imputed_vcf "${TEMPLATE_VCF}" \
  -output_dir "${JOB_C_DIR}" \
  2>&1 | tee -a "${LOG}"
job_c_rc=${PIPESTATUS[0]}
set -e

_rare_go="$(grep -E '^JOB_C_RARE_GO=' "${LOG}" | tail -n1 | cut -d= -f2- || true)"
echo "JOB_C_RARE_GO=${_rare_go:-UNKNOWN}" | tee -a "${LOG}"
exit "${job_c_rc}"
