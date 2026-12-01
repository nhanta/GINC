#!/bin/bash
# Shadow tree for the hybrid emission gate. Writes only under
# results/paper_boost60/hybrid_emit/<CELL>/<ARM>/, never data/*/ginc or results/exp_*.
#   CELL=exp_b_beagle_beagle|exp_c_impute_beagle
#   ARM=a0_nomlm|a1_ls_chip|a1_fulld|a2_gauss_fixed|a2_sigma0707|a3_gauss_prior
#       |a2_s0707_newA|a2_s05_newA|a2_s035_newA|a2_s025_newA
# *_newA: X-hat from the retrained Stage A (embed_af, true epochs) through its
# own MLM head, Gaussian emission at a fixed sigma; no Stage B ckpt is linked
# or trained. Needs one retrained ckpt per block of the cell.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CELL="${CELL:?set CELL}"; ARM="${ARM:?set ARM}"

case "${CELL}" in
  exp_b_beagle_beagle)
    PROD="${ROOT}/data/HGDP/beagle/beagle"; CKPT_SRC="${ROOT}/src/ginc_checkpoints_hgdp"
    NAME=HGDP_chr7_50Kb_OMNI_missing.imputed; DATASET=hgdp; TOOL=beagle; PHASER=beagle
    CHIP=../data/HGDP/HGDP_chr7_50Kb_OMNI_missing.vcf.gz
    REF=../data/HGDP/ref_HGDP_chr7_50Kb_OMNI.vcf.gz
    WGS=../data/HGDP/HGDP_chr7_50Kb.vcf.gz; MAP=../data/HGDP/sub_gen_map_chr7.txt
    TOOL_VCF=../data/HGDP/beagle/beagle/${NAME}.vcf.gz
    CHUNK=20000; BLOCKS=3; CHROM=chr7 ;;
  exp_c_impute_beagle)
    PROD="${ROOT}/data/GAsP_chr19/impute/beagle"; CKPT_SRC="${ROOT}/src/ginc_checkpoints"
    NAME=GAsP_chr19_10kb_omni_filled_tags.imputed; DATASET=gasp; TOOL=impute; PHASER=beagle
    CHIP=../data/GAsP_chr19/GAsP_chr19_10kb_omni_filled_tags_masked.vcf.gz
    REF=../data/GAsP_chr19/Ref_GAsP_chr19_10kb_omni_filled_tags.vcf.gz
    WGS=../data/GAsP_chr19/GAsP_chr19_10kb.vcf.gz; MAP=../data/GAsP_chr19/GAsP_gen_map_chr19_10kb_omni.txt
    TOOL_VCF=../data/GAsP_chr19/impute/beagle/${NAME}.vcf.gz
    CHUNK=25000; BLOCKS=1; CHROM=chr19 ;;
  *) echo "ERROR: unknown CELL ${CELL}" >&2; exit 2 ;;
esac

SIGMA=4
A1_ONLY=0
NOMLM=0
PBWTC=0
case "${ARM}" in
  # No network: chip-first PBWT + LS, PBWT recomputed so the run is timed.
  a0_nomlm)       CHIP_HMM=1; EMIT=off;         SMODE=fixed; NOMLM=1 ;;
  # Same, but load the production PBWT cache instead of recomputing donors.
  a0_nomlm_pbwtc) CHIP_HMM=1; EMIT=off;         SMODE=fixed; NOMLM=1; PBWTC=1 ;;
  a1_ls_chip)     CHIP_HMM=1; EMIT=off;         SMODE=fixed ;;
  a1_fulld)       CHIP_HMM=0; EMIT=off;         SMODE=fixed ;;
  a2_gauss_fixed) CHIP_HMM=0; EMIT=gauss_fixed; SMODE=fixed ;;
  a2_sigma0707)   CHIP_HMM=0; EMIT=gauss_fixed; SMODE=fixed; SIGMA=0.707 ;;
  a3_gauss_prior) CHIP_HMM=0; EMIT=gauss_prior; SMODE=calibrated ;;
  a2_s0707_newA)  CHIP_HMM=0; EMIT=gauss_fixed; SMODE=fixed; SIGMA=0.707; A1_ONLY=1 ;;
  a2_s05_newA)    CHIP_HMM=0; EMIT=gauss_fixed; SMODE=fixed; SIGMA=0.5;   A1_ONLY=1 ;;
  a2_s035_newA)   CHIP_HMM=0; EMIT=gauss_fixed; SMODE=fixed; SIGMA=0.35;  A1_ONLY=1 ;;
  a2_s025_newA)   CHIP_HMM=0; EMIT=gauss_fixed; SMODE=fixed; SIGMA=0.25;  A1_ONLY=1 ;;
  *) echo "ERROR: unknown ARM ${ARM}" >&2; exit 2 ;;
esac
shopt -s nullglob
# Block keys come from the production PBWT caches (one per core block).
KEYS=()
for f in "${CKPT_SRC}"/pbwt_rsml_block_*.pt; do k="${f##*_block_}"; KEYS+=("${k%.pt}"); done
[[ ${#KEYS[@]} == "${BLOCKS}" ]] || { echo "ERROR: ${#KEYS[@]} pbwt blocks, expected ${BLOCKS}" >&2; exit 2; }
if [[ "${A1_ONLY}" == 1 ]]; then
  NEW_A1_DIR="${ROOT}/results/paper_boost60/stage_a_retrain/${CELL}_embed_af"
  for k in "${KEYS[@]}"; do
    [[ -f "${NEW_A1_DIR}/mlm_pretrain_block_${k}.pt" ]] || { echo "ERROR: missing ${NEW_A1_DIR}/mlm_pretrain_block_${k}.pt" >&2; exit 2; }
  done
fi

BASE="${ROOT}/results/paper_boost60/hybrid_emit/${CELL}/${ARM}"
SHADOW="${BASE}/data"; CK="${BASE}/checkpoints"
XHAT_DUMP=""
# One dump path per run, so single-block cells only (the diag reads block 0).
if [[ "${BLOCKS}" == 1 && ( "${ARM}" == a2_sigma0707 || "${ARM}" == a2_s0707_newA ) ]]; then
  XHAT_DUMP="${BASE}/xhat_block0.pt"
fi
# A run may ask for a dump path; "{D}" in it gives one file per block.
XHAT_DUMP="${GINC_XHAT_DUMP_REQUEST:-${XHAT_DUMP}}"
mkdir -p "${SHADOW}/ginc" "${CK}"
[[ -L "${SHADOW}/ginc" ]] && { echo "ERROR: ginc is a symlink" >&2; exit 2; }

for f in chip_data.hap chip_data.legend.gz chip_data.samples ref_panel.hap ref_panel.legend.gz ref_panel.samples \
         "${NAME}.hap" "${NAME}.legend.gz" "${NAME}.samples" "${NAME}.vcf.gz" "${NAME}.vcf.gz.tbi" "${NAME}.aligned_gen_map.txt"; do
  [[ -e "${PROD}/${f}" ]] || { echo "ERROR: missing ${PROD}/${f}" >&2; exit 2; }
  ln -sfn "${PROD}/${f}" "${SHADOW}/${f}"
done
# Reuse Stage A, Stage B and PBWT. Never link ls_hap: the arm must decode.
if [[ "${NOMLM}" == 1 ]]; then
  # Nothing linked: no MLM ckpt, no PBWT cache (it is recomputed, not saved).
  rm -f "${CK}"/mlm_pretrain_block_*.pt "${CK}"/mlm_finetune_block_*.pt "${CK}"/pbwt_rsml_block_*.pt
  if [[ "${PBWTC}" == 1 ]]; then
    for f in "${CKPT_SRC}"/pbwt_rsml_block_*.pt; do ln -sfn "${f}" "${CK}/$(basename "${f}")"; done
  fi
elif [[ "${A1_ONLY}" == 1 ]]; then
  # New Stage A only; no Stage B ckpt in the shadow, so it cannot be loaded.
  rm -f "${CK}"/mlm_pretrain_block_*.pt "${CK}"/mlm_finetune_block_*.pt
  for k in "${KEYS[@]}"; do ln -sfn "${NEW_A1_DIR}/mlm_pretrain_block_${k}.pt" "${CK}/mlm_pretrain_block_${k}.pt"; done
  for f in "${CKPT_SRC}"/pbwt_rsml_block_*.pt; do ln -sfn "${f}" "${CK}/$(basename "${f}")"; done
else
  for f in "${CKPT_SRC}"/mlm_pretrain_block_*.pt "${CKPT_SRC}"/mlm_finetune_block_*.pt "${CKPT_SRC}"/pbwt_rsml_block_*.pt; do
    ln -sfn "${f}" "${CK}/$(basename "${f}")"
  done
fi
SKIP_FT=1; [[ "${A1_ONLY}" == 1 ]] && SKIP_FT=0
PBWT_LOAD=1; LSHAP_SAVE=1; CHIP_FIRST=0
[[ "${NOMLM}" == 1 ]] && { PBWT_LOAD=0; LSHAP_SAVE=0; CHIP_FIRST=1; }
[[ "${PBWTC}" == 1 ]] && PBWT_LOAD=1

cat > "${BASE}/run.env" <<EOF
export GINC_DATASET=${DATASET}
export GINC_DATA_PATH="../results/paper_boost60/hybrid_emit/${CELL}/${ARM}/data/"
export GINC_DATA_NAME="${NAME}"
export GINC_CHIP_PATH="${CHIP}"
export GINC_REF_PANEL="${REF}"
export GINC_WGS_VCF="${WGS}"
export GINC_GENETIC_MAP="${MAP}"
export BEAGLE_IMPUTED_VCF="${TOOL_VCF}"
export GINC_IMPUTE_VCF="${TOOL_VCF}"
export GINC_IMPUTE_TOOL=${TOOL}
export GINC_EXPORT_PHASER=${PHASER}
export GINC_EXPORT_IMPUTER=${TOOL}
export GINC_MLM_CKPT_DIR="../results/paper_boost60/hybrid_emit/${CELL}/${ARM}/checkpoints"
export GINC_CHUNK_SIZE=${CHUNK}
export GINC_MLM_EXPECT_BLOCKS=${BLOCKS}
# Production Stage B: ste_hard + P-head, so p_head is trained.
export GINC_MLM_PHEAD_BCE_SCALE=1
export GINC_MLM_THEORY_LSUP=0
export GINC_DONOR_SHARPEN=ste_hard
export GINC_TRAIN_SHARPEN=ste_hard
export GINC_HMM_CONSTRAINT_ENABLED=0
export GINC_MLM_SKIP_PRETRAIN=1
export GINC_MLM_SKIP_FINETUNE=${SKIP_FT}
export GINC_MLM_SKIP_FINETUNE_ALL=${SKIP_FT}
export GINC_MLM_A1_ONLY=${A1_ONLY}
export GINC_IDEAL_FAST=1
export GINC_IDEAL_FAST_EMIT=1
export GINC_IDEAL_FAST_WIDE=0
export GINC_PBWT_CACHE_LOAD=${PBWT_LOAD}
export GINC_PBWT_CACHE_SAVE=0
export GINC_PBWT_CACHE_DIR="\${GINC_MLM_CKPT_DIR}"
export GINC_LS_HAP_CACHE_LOAD=0
export GINC_LS_HAP_CACHE_SAVE=${LSHAP_SAVE}
export GINC_MLM_CHIP_FIRST_LS_REQUEST=${CHIP_FIRST}
export GINC_LS_HAP_CACHE_DIR="\${GINC_MLM_CKPT_DIR}"
export GINC_LS_CHIP_HMM=${CHIP_HMM}
export GINC_LS_HYBRID_EMIT=${EMIT}
export GINC_LS_HYBRID_SIGMA=${SIGMA}
export GINC_LS_HYBRID_XHAT_DUMP="${XHAT_DUMP}"
export GINC_LS_HYBRID_SIGMA_MODE=${SMODE}
export GINC_IDEAL_REFINE_QC_EXPORT=1
export GINC_REFINE_BLEND_SCHEDULE=1
export GINC_REFINE_EXPORT_BLEND=0.5
export GINC_REFINE_EXPORT_MODE=blend
export GINC_REFINE_EXPORT_MAF_MAX=0
export GINC_HAP_QC_MASK_MODE=tool_topk
export GINC_HAP_QC_THEORY_BETA=0.25
export GINC_REFINE_BLEND_ALPHA_LOW=0.12
export GINC_REFINE_BLEND_ALPHA_MID=0.25
export GINC_REFINE_BLEND_ALPHA_HIGH_BEAGLE=0.50
export GINC_REFINE_BLEND_ALPHA_MILD=0.12
export GINC_REFINE_BLEND_ALPHA_HIGH_M=0.9
export GINC_REFINE_Q_EXPAND=1
export GINC_REFINE_MISMATCH_THRESH=0.02
export GINC_REFINE_MISMATCH_TIGHTEN_Q=1
export GINC_RUN_EVAL=0
export GINC_MLM_RUN_JOB_C=0
export GINC_EVAL_CHROM=${CHROM}
EOF
echo "OK ${BASE}"
