#!/bin/bash
# Offline hap reblend + patch_vcf_gt + Job C (login node; no live ginc/*.hap touched).
#
# Required env: ALPHA_DST
# Optional: ALPHA_SRC (default 0.5), BEAGLE_HAP, SOURCE_HAP, SOURCE_DOSE_HAP, QC_MASK_HAP,
#   OUT_TAG, QC_CELLS, GINC_DATA_PATH, GINC_DATA_NAME, GINC_CHIP_PATH,
#   BEAGLE_IMPUTED_VCF, GINC_WGS_VCF, GINC_TRAIN_POS_WINDOW
#
# Example (after live softblend export 21571758):
#   cd src
#   ALPHA_DST=0.15 OUT_TAG=hapblend_a015_21571758 QC_CELLS=5191916 \
#     bash run_offline_hapblend_job_c.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

if [[ -z "${ALPHA_DST:-}" ]]; then
  echo "ERROR: set ALPHA_DST (target export blend α)" >&2
  exit 2
fi

ALPHA_SRC="${ALPHA_SRC:-0.5}"
DATA_PATH="${GINC_DATA_PATH:-../data/GAsP_chr19/beagle/beagle/}"
DATA_NAME="${GINC_DATA_NAME:-GAsP_chr19_10kb_omni_filled_tags.imputed}"
CHIP_PATH="${GINC_CHIP_PATH:-../data/GAsP_chr19/GAsP_chr19_10kb_omni_filled_tags_masked.vcf.gz}"
TEMPLATE_VCF="${TEMPLATE_VCF:-${BEAGLE_IMPUTED_VCF:-${DATA_PATH%/}/${DATA_NAME}.vcf.gz}}"
LEGEND="${LEGEND:-${DATA_PATH%/}/${DATA_NAME}.legend.gz}"
BEAGLE_HAP="${BEAGLE_HAP:-${DATA_PATH%/}/${DATA_NAME}.hap}"
SOURCE_PREFIX="${SOURCE_PREFIX:-${DATA_PATH%/}/ginc/${DATA_NAME}.imputed}"
SOURCE_HAP="${SOURCE_HAP:-${SOURCE_PREFIX}.hap}"
SOURCE_DOSE_HAP="${SOURCE_DOSE_HAP:-${SOURCE_PREFIX}.dose.hap}"
QC_MASK_HAP="${QC_MASK_HAP:-${SOURCE_PREFIX}.qc_mask.hap}"
TRAIN_REGION="${GINC_TRAIN_POS_WINDOW:-chr19:240677-1432169}"

_alpha_tag() {
  python3 - "$1" <<'PY'
import sys
print(f"a{int(round(float(sys.argv[1]) * 100)):03d}")
PY
}
OUT_TAG="${OUT_TAG:-hapblend_$(_alpha_tag "${ALPHA_DST}")_live_21571758}"

OUT_DIR="${DATA_PATH%/}/ginc_offline_${OUT_TAG}"
JOB_C_DIR="${DATA_PATH%/}/mlm_job_c_r2_offline_${OUT_TAG}"
LOG="${ROOT}/logs/job_c_offline_${OUT_TAG}.out"
SIDEcar_PREFIX="${OUT_DIR}/${DATA_NAME}.imputed"
OUT_HAP="${SIDEcar_PREFIX}.hap"
OUT_DOSE="${SIDEcar_PREFIX}.dose.hap"
OUT_QC="${SIDEcar_PREFIX}.qc_mask.hap"
RAW_VCF="${OUT_DIR}/${DATA_NAME}.imputed.vcf"
GINC_VCF="${RAW_VCF}.gz"

for req in "${BEAGLE_HAP}" "${SOURCE_HAP}" "${SOURCE_DOSE_HAP}" "${QC_MASK_HAP}" \
           "${TEMPLATE_VCF}" "${LEGEND}"; do
  if [[ ! -f "${req}" ]]; then
    echo "ERROR: missing input: ${req}" >&2
    exit 2
  fi
done

mkdir -p "${OUT_DIR}" "${JOB_C_DIR}"
echo "=== offline hap-blend + patch Job C tag=${OUT_TAG} alpha ${ALPHA_SRC}->${ALPHA_DST} ===" | tee "${LOG}"
echo "  beagle_hap=${BEAGLE_HAP}" | tee -a "${LOG}"
echo "  source_hap=${SOURCE_HAP}" | tee -a "${LOG}"
echo "  source_dose=${SOURCE_DOSE_HAP}" | tee -a "${LOG}"
echo "  qc_mask=${QC_MASK_HAP}" | tee -a "${LOG}"
echo "  out=${OUT_DIR}" | tee -a "${LOG}"

python3 "${ROOT}/ginc/reblend_export_hap.py" \
  --beagle-hap "${BEAGLE_HAP}" \
  --source-hap "${SOURCE_HAP}" \
  --source-dose-hap "${SOURCE_DOSE_HAP}" \
  --qc-mask "${QC_MASK_HAP}" \
  --output-hap "${OUT_HAP}" \
  --output-dose-hap "${OUT_DOSE}" \
  --output-qc-mask "${OUT_QC}" \
  --alpha-src "${ALPHA_SRC}" \
  --alpha-dst "${ALPHA_DST}" \
  2>&1 | tee -a "${LOG}"

EXPORT_TEMPLATE="${OUT_DIR}/${DATA_NAME}.export_template.vcf.gz"
if [[ ! -f "${EXPORT_TEMPLATE}" ]]; then
  if [[ ! -f "${TEMPLATE_VCF}.tbi" && ! -f "${TEMPLATE_VCF}.csi" ]]; then
    bcftools index -t "${TEMPLATE_VCF}"
  fi
  echo "- Export template: bcftools view -r ${TRAIN_REGION} ${TEMPLATE_VCF}" | tee -a "${LOG}"
  bcftools view -r "${TRAIN_REGION}" -Oz -o "${EXPORT_TEMPLATE}" "${TEMPLATE_VCF}"
  bcftools index -t "${EXPORT_TEMPLATE}" || true
fi

echo "- patch_vcf_gt dosage-blend=${ALPHA_DST} dosage-qc-only" | tee -a "${LOG}"
python3 "${ROOT}/ginc/patch_vcf_gt.py" \
  --template-vcf "${EXPORT_TEMPLATE}" \
  --legend "${LEGEND}" \
  --imputed-hap "${OUT_HAP}" \
  --dosage-hap "${OUT_DOSE}" \
  --qc-mask "${OUT_QC}" \
  --dosage-blend "${ALPHA_DST}" \
  --dosage-qc-only \
  --output-vcf "${RAW_VCF}" \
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
