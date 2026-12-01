#!/bin/bash
# Refine one imputed callset with GINC, with the settings of the paper (no MLM).
#
#   CHIP=<target chip VCF, panel sites, untyped set to missing>  \
#   PANEL=<reference panel VCF on the same sites>                  \
#   TOOL_VCF=<callset of the classical imputer>                    \
#   MAP=<genetic map: chr pos cM rate>                             \
#   IMPUTER=beagle|impute|minimac  PHASER=beagle|eagle|shapeit     \
#   OUT=<output directory>  [CHUNK=20000]  [BLOCKS=1]  [NAME=...]  \
#   bash src/run_ginc.sh
#
# Writes OUT/data/ginc/<NAME>.imputed.vcf.gz: the tool callset with GINC alleles
# blended in on the refine set (typed loci and all other cells unchanged).
# Uses all visible GPUs; set CUDA_VISIBLE_DEVICES="" and GINC_NUM_GPUS=0 for CPU.
#
# The paper decodes once per experiment, on the Beagle-phased callset, and reuses
# that decode for the other imputer/phaser pairs (Section 3.2):
#   SAVE_DECODE=1        keep the donor sets and Prefer-DS alleles in OUT/checkpoints
#   DECODE_FROM=<OUT>    reuse them from an earlier run; only softblend export runs
# CHUNK is the number of panel sites per genomic chunk (paper: A 26000, B 20000,
# C 25000, D 20000); BLOCKS is the resulting number of chunks.
set -euo pipefail
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for v in CHIP PANEL TOOL_VCF MAP IMPUTER PHASER OUT; do
  [[ -n "${!v:-}" ]] || { echo "ERROR: set ${v} (see the header of $0)" >&2; exit 2; }
done
abspath() { (cd "$(dirname "$1")" && echo "$(pwd)/$(basename "$1")"); }
CHIP=$(abspath "${CHIP}"); PANEL=$(abspath "${PANEL}"); TOOL_VCF=$(abspath "${TOOL_VCF}"); MAP=$(abspath "${MAP}")
mkdir -p "${OUT}"; OUT=$(cd "${OUT}" && pwd)
NAME="${NAME:-$(basename "${TOOL_VCF}" .vcf.gz)}"
CHUNK="${CHUNK:-20000}"; BLOCKS="${BLOCKS:-1}"
case "${IMPUTER}" in beagle|impute|minimac) ;; *) echo "ERROR: IMPUTER=${IMPUTER}" >&2; exit 2 ;; esac

rm -rf "${OUT}/data" "${OUT}/checkpoints"
mkdir -p "${OUT}/data/ginc" "${OUT}/checkpoints"
CACHE_LOAD=0; CACHE_SAVE=0
if [[ -n "${DECODE_FROM:-}" ]]; then
  DECODE_FROM=$(cd "${DECODE_FROM}" && pwd)
  n=0
  for f in "${DECODE_FROM}"/checkpoints/pbwt_rsml_block_*.pt "${DECODE_FROM}"/checkpoints/ls_hap_ginc_block_*.pt; do
    [[ -f "$f" ]] && { cp -p "$f" "${OUT}/checkpoints/"; n=$((n + 1)); }
  done
  [[ ${n} -ge 2 ]] || { echo "ERROR: no saved decode in ${DECODE_FROM}/checkpoints (run it with SAVE_DECODE=1)" >&2; exit 2; }
  CACHE_LOAD=1
elif [[ "${SAVE_DECODE:-0}" == 1 ]]; then
  CACHE_SAVE=1
fi
# GINC reads the tool callset as <data dir>/<NAME>.vcf.gz and writes <data dir>/ginc/.
ln -s "${TOOL_VCF}" "${OUT}/data/${NAME}.vcf.gz"
for ext in tbi csi; do [[ -f "${TOOL_VCF}.${ext}" ]] && ln -s "${TOOL_VCF}.${ext}" "${OUT}/data/${NAME}.vcf.gz.${ext}"; done

# Process the whole span of the chip. Without this, the launcher picks a window
# from the file names (a 3 Mb span for names it does not recognise).
WINDOW=$(bcftools query -f '%CHROM\t%POS\n' "${CHIP}" | awk 'NR==1{c=$1; s=$2} {e=$2} END{print c ":" s "-" e}')

cat > "${OUT}/run.env" <<EOF
export GINC_TRAIN_POS_WINDOW=${WINDOW}
export GINC_DATA_PATH="${OUT}/data/"
export GINC_DATA_NAME="${NAME}"
export GINC_CHIP_PATH="${CHIP}"
export GINC_REF_PANEL="${PANEL}"
export GINC_GENETIC_MAP="${MAP}"
export BEAGLE_IMPUTED_VCF="${TOOL_VCF}"
export GINC_IMPUTE_VCF="${TOOL_VCF}"
export GINC_IMPUTE_TOOL=${IMPUTER}
export GINC_EXPORT_IMPUTER=${IMPUTER}
export GINC_EXPORT_PHASER=${PHASER}
export GINC_MLM_CKPT_DIR="${OUT}/checkpoints"
export GINC_CHUNK_SIZE=${CHUNK}
export GINC_MLM_EXPECT_BLOCKS=${BLOCKS}
$(grep '^export ' "${SRC}/ginc_core_settings.env")
export GINC_PBWT_CACHE_LOAD=${CACHE_LOAD}
export GINC_LS_HAP_CACHE_LOAD=${CACHE_LOAD}
export GINC_PBWT_CACHE_SAVE=${CACHE_SAVE}
export GINC_LS_HAP_CACHE_SAVE=${CACHE_SAVE}
EOF

export GINC_IDEAL_ENV_FILE="${OUT}/run.env"
cd "${SRC}"
echo "=== GINC: ${NAME} (${IMPUTER}/${PHASER}); log ${OUT}/ginc.log"
bash job_submit_ideal_train.sh > "${OUT}/ginc.log" 2>&1 || { tail -40 "${OUT}/ginc.log" >&2; exit 1; }
ls -l "${OUT}/data/ginc/${NAME}.imputed.vcf.gz"
