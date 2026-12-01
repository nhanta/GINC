#!/bin/bash
# Offline softblend ablation / α reblend for paper_boost60.
# Does NOT touch live ginc/*.hap or results/exp_*/tables.
# Wraps existing src/ginc/reblend_export_hap.py + patch_vcf_gt.py + run_mlm_job_c_r2.sh.
#
# Required: CELL=exp_b_beagle_beagle|exp_c_impute_beagle  ALPHA_DST=0.0
# Optional: ALPHA_SRC (defaults per cell), OUT_ROOT
set -euo pipefail
# Script lives at src/paper_boost60/; repo root is two levels up.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SRC="${ROOT}/src"
BOOST="${ROOT}/results/paper_boost60"
OUT_ROOT="${OUT_ROOT:-${BOOST}/ablation}"
mkdir -p "${OUT_ROOT}" "${BOOST}/logs" "${ROOT}/logs/paper_boost60"

CELL="${CELL:?set CELL}"
ALPHA_DST="${ALPHA_DST:?set ALPHA_DST}"

case "${CELL}" in
  exp_b_beagle_beagle)
    ALPHA_SRC="${ALPHA_SRC:-0.5}"
    DATA_PATH="${ROOT}/data/HGDP/beagle/beagle"
    DATA_NAME="HGDP_chr7_50Kb_OMNI_missing.imputed"
    CHIP_PATH="${ROOT}/data/HGDP/HGDP_chr7_50Kb_OMNI_missing.vcf.gz"
    TRAIN_REGION="${GINC_TRAIN_POS_WINDOW:-chr7:101548413-105629677}"
    ;;
  exp_c_impute_beagle)
    ALPHA_SRC="${ALPHA_SRC:-0.12}"
    DATA_PATH="${ROOT}/data/GAsP_chr19/impute/beagle"
    DATA_NAME="GAsP_chr19_10kb_omni_filled_tags.imputed"
    CHIP_PATH="${ROOT}/data/GAsP_chr19/GAsP_chr19_10kb_omni_filled_tags_masked.vcf.gz"
    TRAIN_REGION="${GINC_TRAIN_POS_WINDOW:-chr19:240677-1432169}"
    ;;
  *)
    echo "ERROR: unknown CELL=${CELL}" >&2
    exit 2
    ;;
esac

_alpha_tag() {
  python3 - "$1" <<'PY'
import sys
print(f"a{int(round(float(sys.argv[1]) * 1000)):04d}")
PY
}

TAG="${CELL}_src$(_alpha_tag "${ALPHA_SRC}")_dst$(_alpha_tag "${ALPHA_DST}")"
OUT_DIR="${OUT_ROOT}/${TAG}"
JOB_C_DIR="${OUT_ROOT}/${TAG}_job_c"
LOG="${BOOST}/logs/${TAG}.out"
TEMPLATE_VCF="${DATA_PATH}/${DATA_NAME}.vcf.gz"
LEGEND="${DATA_PATH}/${DATA_NAME}.legend.gz"
BEAGLE_HAP="${DATA_PATH}/${DATA_NAME}.hap"
SOURCE_PREFIX="${DATA_PATH}/ginc/${DATA_NAME}.imputed"
SOURCE_HAP="${SOURCE_PREFIX}.hap"
SOURCE_DOSE_HAP="${SOURCE_PREFIX}.dose.hap"
QC_MASK_HAP="${SOURCE_PREFIX}.qc_mask.hap"
SIDE_PREFIX="${OUT_DIR}/${DATA_NAME}.imputed"
OUT_HAP="${SIDE_PREFIX}.hap"
OUT_DOSE="${SIDE_PREFIX}.dose.hap"
OUT_QC="${SIDE_PREFIX}.qc_mask.hap"
RAW_VCF="${OUT_DIR}/${DATA_NAME}.imputed.vcf"
GINC_VCF="${RAW_VCF}.gz"

for req in "${BEAGLE_HAP}" "${SOURCE_HAP}" "${SOURCE_DOSE_HAP}" "${QC_MASK_HAP}" \
           "${TEMPLATE_VCF}" "${LEGEND}"; do
  if [[ ! -f "${req}" ]]; then
    echo "ERROR: missing input: ${req}" >&2
    exit 2
  fi
done
if [[ -z "${CHIP_PATH}" || ! -f "${CHIP_PATH}" ]]; then
  echo "ERROR: chip masked VCF not found for ${CELL}" >&2
  exit 2
fi

mkdir -p "${OUT_DIR}" "${JOB_C_DIR}"
{
  echo "=== paper_boost60 ablation ${TAG} ==="
  echo "alpha ${ALPHA_SRC}->${ALPHA_DST}"
  echo "data_path=${DATA_PATH}"
  echo "out=${OUT_DIR}"
} | tee "${LOG}"

python3 "${SRC}/ginc/reblend_export_hap.py" \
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
    bcftools index -t "${TEMPLATE_VCF}" || bcftools index -c "${TEMPLATE_VCF}" || true
  fi
  echo "- Export template region ${TRAIN_REGION}" | tee -a "${LOG}"
  bcftools view -r "${TRAIN_REGION}" -Oz -o "${EXPORT_TEMPLATE}" "${TEMPLATE_VCF}"
  bcftools index -t "${EXPORT_TEMPLATE}" 2>/dev/null || bcftools index -c "${EXPORT_TEMPLATE}" || true
fi

python3 "${SRC}/ginc/patch_vcf_gt.py" \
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
bcftools index -f "${GINC_VCF}" || bcftools index -c -f "${GINC_VCF}"

export GINC_JOB_C_BP_WINDOWS="${GINC_JOB_C_BP_WINDOWS:-0}"
# I8: propagate qc hap cell count from Patch GT OK so Job C does not UNKNOWN_QC.
if [[ -z "${GINC_EXPORT_QC_CELLS:-}" ]]; then
  _qc_hap="$(grep -Eo '[0-9]+ qc hap cells' "${LOG}" | tail -n1 | grep -Eo '^[0-9]+' || true)"
  if [[ -n "${_qc_hap}" ]]; then
    export GINC_EXPORT_QC_CELLS="${_qc_hap}"
  fi
fi
set +e
bash "${SRC}/run_mlm_job_c_r2.sh" \
  -data_path "${DATA_PATH}/" \
  -data_name "${DATA_NAME}" \
  -chip_path "${CHIP_PATH}" \
  -ginc_imputed_vcf "${GINC_VCF}" \
  -beagle_imputed_vcf "${TEMPLATE_VCF}" \
  -output_dir "${JOB_C_DIR}" \
  2>&1 | tee -a "${LOG}"
job_c_rc=${PIPESTATUS[0]}
set -e
echo "job_c_rc=${job_c_rc}" | tee -a "${LOG}"
exit "${job_c_rc}"
