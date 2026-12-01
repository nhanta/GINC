#!/bin/bash
# Ideal TRAIN lean + multi-GPU (classic chunk workers by default).
#
# Parallel modes (GINC_IDEAL_PARALLEL_MODE):
#   chunk (default) — like classic -chunk_size + -num_gpus=N:
#     one GPU process per SNP chunk; PBWT+A1/B1+LS independent; main.py merges.
#     AGREE/LS forced 1 (avoid OOM). chunk_size >= n_loci → 1 block ≈ FAST mono.
#   shard — one process + GINC_PBWT_AGREE_GPUS / GINC_LS_FB_GPUS = N (intra-chunk).
#
#   N = min(GINC_IDEAL_MGPU_WANT, Slurm GPUs). 0 GPU → CPU fallback.
# Does NOT auto-source logs/ideal_train.env.
#
#   cd .../GINC/src
#   sbatch job_submit_ideal_train_mgpu.sh
#   GINC_CHUNK_SIZE=5000 GINC_IDEAL_MGPU_WANT=4 sbatch --gres=gpu:4 ...
#   GINC_IDEAL_FULL_PANEL=1 sbatch --gres=gpu:4 --time=06:00:00 ...  # full chrom chunks
#   GINC_IDEAL_PARALLEL_MODE=shard sbatch --gres=gpu:4 ...            # old AGREE/LS shard
#
# Multi-dataset: export distinct GINC_DATA_PATH + GINC_MLM_CKPT_DIR per job
# (see ginc/README Exp A–E). Wrapper flock is per data_path — parallel OK.
#
#SBATCH --account=def-miktiger
#SBATCH -J GINC_IdealTrain_HGDP
#SBATCH -o logs/ginc_ideal_train_mgpu_%j.out
#SBATCH -e logs/ginc_ideal_train_mgpu_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
# HGDP full panel, chunk_size=20000 → 3 chunks serial on 1 GPU; train A1/B1 + SAVE caches.
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#
set -euo pipefail
export PYTHONUNBUFFERED=1

if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/job_submit_ideal_impute.sh" ]]; then
  ROOT="${SLURM_SUBMIT_DIR}"
elif [[ -n "${GINC_SRC:-}" && -f "${GINC_SRC}/job_submit_ideal_impute.sh" ]]; then
  ROOT="${GINC_SRC}"
else
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
cd "${ROOT}"

# Optional explicit recipe only (never auto-pick logs/ideal_train.env).
# job_submit_ideal_impute.sh otherwise sources logs/ideal_train.env (emit-only
# mild_d: SKIP A1/B1 + rare_slots) and would clobber this lean TRAIN recipe.
if [[ -n "${GINC_IDEAL_ENV_FILE:-}" && -f "${GINC_IDEAL_ENV_FILE}" && "${GINC_IDEAL_ENV_FILE}" != /dev/null ]]; then
  echo "=== Ideal TRAIN mGPU: sourcing env file ${GINC_IDEAL_ENV_FILE} ==="
  # shellcheck disable=SC1090
  source "${GINC_IDEAL_ENV_FILE}"
fi
# Sentinel: ideal_impute skips auto ideal_train.env when this path is set & exists.
export GINC_IDEAL_ENV_FILE="${GINC_IDEAL_ENV_FILE:-/dev/null}"

# =============================================================================
# Dataset — bật ĐÚNG MỘT khối (export …). Các khối khác để comment.
# Env đã set trước sbatch vẫn thắng (dùng ${VAR:-default}).
# =============================================================================
# --- GAsP chr19 ---
# export GINC_DATA_PATH="${GINC_DATA_PATH:-../data/GAsP_chr19/beagle/eagle/}"
# export GINC_DATA_NAME="${GINC_DATA_NAME:-GAsP_chr19_10kb_omni_filled_tags.imputed}"
# export GINC_CHIP_PATH="${GINC_CHIP_PATH:-../data/GAsP_chr19/GAsP_chr19_10kb_omni_filled_tags_masked.vcf.gz}"
# export GINC_REF_PANEL="${GINC_REF_PANEL:-../data/GAsP_chr19/Ref_GAsP_chr19_10kb_omni_filled_tags.vcf.gz}"
# export GINC_GENETIC_MAP="${GINC_GENETIC_MAP:-../data/GAsP_chr19/GAsP_gen_map_chr19_10kb_omni.txt}"
# export GINC_WGS_VCF="${GINC_WGS_VCF:-../data/GAsP_chr19/GAsP_chr19_10kb.vcf.gz}"
# export BEAGLE_IMPUTED_VCF="${BEAGLE_IMPUTED_VCF:-../data/GAsP_chr19/beagle/eagle/GAsP_chr19_10kb_omni_filled_tags.imputed.vcf.gz}"
# export GINC_JOB_C_BP_WINDOWS="${GINC_JOB_C_BP_WINDOWS:-0}"

# --- HGDP chr7 (active; matches job_submit.sh paths) ---
export GINC_DATA_PATH="${GINC_DATA_PATH:-../data/HGDP/beagle/beagle/}"
export GINC_DATA_NAME="${GINC_DATA_NAME:-HGDP_chr7_50Kb_OMNI_missing.imputed}"
export GINC_CHIP_PATH="${GINC_CHIP_PATH:-../data/HGDP/HGDP_chr7_50Kb_OMNI_missing.vcf.gz}"
export GINC_REF_PANEL="${GINC_REF_PANEL:-../data/HGDP/ref_HGDP_chr7_50Kb_OMNI.vcf.gz}"
export GINC_GENETIC_MAP="${GINC_GENETIC_MAP:-../data/HGDP/sub_gen_map_chr7.txt}"
# Optional Job C truth (file may be absent → disable Job C R²).
export GINC_WGS_VCF="${GINC_WGS_VCF:-}"
export BEAGLE_IMPUTED_VCF="${BEAGLE_IMPUTED_VCF:-../data/HGDP/beagle/beagle/HGDP_chr7_50Kb_OMNI_missing.imputed.vcf.gz}"
export GINC_JOB_C_BP_WINDOWS="${GINC_JOB_C_BP_WINDOWS:-0}"
# No HGDP WGS in tree → skip Job C path preflight / R².
export GINC_MLM_RUN_JOB_C="${GINC_MLM_RUN_JOB_C:-0}"
export GINC_RUN_EVAL="${GINC_RUN_EVAL:-0}"
# Keep A1/B1 + PBWT/LS caches separate from GAsP.
export GINC_MLM_CKPT_DIR="${GINC_MLM_CKPT_DIR:-./ginc_checkpoints_hgdp}"

# --- HLA_TAPAS MHC ---
# export GINC_DATA_PATH=../data/HLA_TAPAS/beagle/beagle/
# export GINC_DATA_NAME=chr6_MHC_20kb_omni.imputed
# export GINC_CHIP_PATH=../data/HLA_TAPAS/sub_target.vcf.gz
# export GINC_REF_PANEL=../data/HLA_TAPAS/sub_reference_panel.vcf.gz
# export GINC_GENETIC_MAP=../data/HLA_TAPAS/chr6_MHC_20kb_gen_map.txt
# export GINC_WGS_VCF=
# export BEAGLE_IMPUTED_VCF=
# export GINC_JOB_C_BP_WINDOWS=0

# --- 1KGP MHC ---
# export GINC_DATA_PATH=../data/1KGP/beagle/beagle/
# export GINC_DATA_NAME=1KGP_MHC_omni.imputed
# export GINC_CHIP_PATH=../data/1KGP/sub_target.vcf.gz
# export GINC_REF_PANEL=../data/1KGP/sub_reference_panel.vcf.gz
# export GINC_GENETIC_MAP=../data/genetic_map_hg38_withX.txt
# export GINC_WGS_VCF=
# export BEAGLE_IMPUTED_VCF=
# export GINC_JOB_C_BP_WINDOWS=0

# --- GAsP chr20 ---
# export GINC_DATA_PATH=../data/GAsP/beagle/beagle/
# export GINC_DATA_NAME=GAsP_chr20_20kb_omni_filled_tags.imputed
# export GINC_CHIP_PATH=../data/GAsP/GAsP_chr20_20kb_omni_filled_tags_masked.vcf.gz
# export GINC_REF_PANEL=../data/GAsP/Ref_GAsP_chr20_20kb_omni_filled_tags.vcf.gz
# export GINC_GENETIC_MAP=../data/GAsP/GAsP_gen_map_chr20_20kb_omni.txt
# export GINC_WGS_VCF=
# export BEAGLE_IMPUTED_VCF=
# export GINC_JOB_C_BP_WINDOWS=0

echo "=== Dataset DATA=${GINC_DATA_PATH} NAME=${GINC_DATA_NAME} CHIP=${GINC_CHIP_PATH} ==="

# Fail fast on login/compute before long Ideal setup (avoid fairshare burn).
_fail=0
if [[ ! -d "${GINC_DATA_PATH}" ]]; then
  echo "ERROR: GINC_DATA_PATH missing: ${GINC_DATA_PATH}" >&2
  echo "  Exp C Alliance: ../data/GAsP_chr19/beagle/beagle/" >&2
  _fail=1
fi
_target="${GINC_DATA_PATH%/}/${GINC_DATA_NAME}.vcf.gz"
if [[ ! -f "${_target}" ]]; then
  echo "ERROR: target imputed VCF missing: ${_target}" >&2
  _fail=1
fi
if [[ ! -f "${GINC_CHIP_PATH}" ]]; then
  echo "ERROR: CHIP missing: ${GINC_CHIP_PATH}" >&2
  _fail=1
fi
if [[ ! -f "${GINC_REF_PANEL}" ]]; then
  echo "ERROR: REF missing: ${GINC_REF_PANEL}" >&2
  _fail=1
fi
if [[ ! -f "${GINC_GENETIC_MAP}" ]]; then
  echo "ERROR: MAP missing: ${GINC_GENETIC_MAP}" >&2
  _fail=1
fi
if [[ -n "${BEAGLE_IMPUTED_VCF:-}" && ! -f "${BEAGLE_IMPUTED_VCF}" ]]; then
  echo "ERROR: BEAGLE_IMPUTED_VCF missing: ${BEAGLE_IMPUTED_VCF}" >&2
  _fail=1
fi
if [[ "${GINC_MLM_RUN_JOB_C:-0}" == "1" ]]; then
  if [[ -z "${GINC_WGS_VCF:-}" ]]; then
    echo "ERROR: GINC_WGS_VCF empty but GINC_MLM_RUN_JOB_C=1" >&2
    _fail=1
  elif [[ ! -f "${GINC_WGS_VCF}" ]]; then
    echo "ERROR: WGS missing (Job C on): ${GINC_WGS_VCF}" >&2
    _fail=1
  fi
fi
if [[ "${_fail}" -ne 0 ]]; then
  echo "ERROR: train_mgpu path preflight failed — fix exports before sbatch/queue." >&2
  exit 2
fi
unset _fail _target || true

# --- Lean rare cover (cheap RAM/time; override via env before sbatch) ---
# Keep LOCAL_UNION=0 + GENETIC_LD=0. Rare cover via inject + chip_agree slots;
# K_MAX=64. Changing these invalidates pbwt_rsml / ls_hap caches.
export GINC_PBWT_LOCAL_UNION="${GINC_PBWT_LOCAL_UNION:-0}"
export GINC_PBWT_RARE_INJECT="${GINC_PBWT_RARE_INJECT:-1}"
export GINC_IDEAL_FAST_K_MAX="${GINC_IDEAL_FAST_K_MAX:-64}"
# Prefer-DS mono *inside* each chunk (classic chunk path; not genetic LD subblocks).
export GINC_PBWT_GENETIC_LD_SUBBLOCKS="${GINC_PBWT_GENETIC_LD_SUBBLOCKS:-0}"
export GINC_PBWT_CHIP_AGREE_RARE_SLOTS="${GINC_PBWT_CHIP_AGREE_RARE_SLOTS:-16}"
export GINC_LS_RARE_STATE_SLOTS="${GINC_LS_RARE_STATE_SLOTS:-16}"

export GINC_IDEAL_DIRECT_IMPUTE="${GINC_IDEAL_DIRECT_IMPUTE:-0}"
if [[ "${GINC_IDEAL_DIRECT_IMPUTE}" == "1" ]]; then
  export GINC_IDEAL_REFINE_QC_EXPORT=0
  export GINC_REFINE_EXPORT_BLEND=0
  export GINC_REFINE_BLEND_SCHEDULE=0
  echo "=== Ideal TRAIN mGPU: direct-impute (no refine-qc / softblend) ==="
else
  export GINC_IDEAL_REFINE_QC_EXPORT="${GINC_IDEAL_REFINE_QC_EXPORT:-1}"
  # α/Q policy v2.1 (same as HGDP emit) — all Exp A–E train+emit / export.
  export GINC_REFINE_BLEND_SCHEDULE="${GINC_REFINE_BLEND_SCHEDULE:-1}"
  export GINC_REFINE_BLEND_ALPHA_MILD="${GINC_REFINE_BLEND_ALPHA_MILD:-0.12}"
  export GINC_REFINE_BLEND_ALPHA_HIGH_M="${GINC_REFINE_BLEND_ALPHA_HIGH_M:-0.9}"
  export GINC_REFINE_EXPORT_BLEND="${GINC_REFINE_EXPORT_BLEND:-0.5}"
  export GINC_REFINE_EXPORT_MODE="${GINC_REFINE_EXPORT_MODE:-blend}"
fi
export GINC_REFINE_BLEND_WEAK_MAF_MIN="${GINC_REFINE_BLEND_WEAK_MAF_MIN:-0}"
export GINC_REFINE_BLEND_WEAK_MAF_SOURCE="${GINC_REFINE_BLEND_WEAK_MAF_SOURCE:-min}"
export GINC_REFINE_Q_EXPAND="${GINC_REFINE_Q_EXPAND:-1}"
# Legacy DR2_* kept for R²-usability (MIN_FRAC); GATE/THRESH ignored.
export GINC_REFINE_BLEND_DR2_GATE="${GINC_REFINE_BLEND_DR2_GATE:-0}"
export GINC_REFINE_BLEND_DR2_THRESH="${GINC_REFINE_BLEND_DR2_THRESH:-0.5}"
export GINC_REFINE_BLEND_DR2_MIN_FRAC="${GINC_REFINE_BLEND_DR2_MIN_FRAC:-0.01}"
export GINC_REFINE_MISMATCH_THRESH="${GINC_REFINE_MISMATCH_THRESH:-0.02}"
export GINC_REFINE_MISMATCH_TIGHTEN_Q="${GINC_REFINE_MISMATCH_TIGHTEN_Q:-1}"
export GINC_REFINE_MISMATCH_Q_BETA="${GINC_REFINE_MISMATCH_Q_BETA:-0.12}"
# Legacy SITE_CHANGE_* kept for shell/env sync; emit ignores site-budget.
export GINC_REFINE_SITE_CHANGE_CAP="${GINC_REFINE_SITE_CHANGE_CAP:-0.30}"
export GINC_REFINE_SITE_CHANGE_TRIGGER="${GINC_REFINE_SITE_CHANGE_TRIGGER:-0.30}"
export GINC_REFINE_SITE_CHANGE_PROTECT_RARE="${GINC_REFINE_SITE_CHANGE_PROTECT_RARE:-1}"
export GINC_REFINE_SITE_CHANGE_ALPHA_MILD="${GINC_REFINE_SITE_CHANGE_ALPHA_MILD:-0.12}"
# GAsP_af0 = only high-M ∧ no R²; else schedule name is v2.1.
export GINC_HAP_QC_MASK_MODE="${GINC_HAP_QC_MASK_MODE:-tool_topk}"
export GINC_HAP_QC_THEORY_BETA="${GINC_HAP_QC_THEORY_BETA:-0.25}"

# Force retrain A1/B1 (do not inherit SKIP from a prior shell / env file).
export GINC_MLM_SKIP_PRETRAIN="${GINC_MLM_SKIP_PRETRAIN:-0}"
export GINC_MLM_SKIP_FINETUNE="${GINC_MLM_SKIP_FINETUNE:-0}"
# Do not re-default Job C here — HGDP block above sets RUN_JOB_C=0 (no WGS).

# Ideal FAST emit path (Bước 1). FAST aligns K_CHOSEN=K_MAX (lean default 64).
export GINC_IDEAL_FAST=1
export GINC_IDEAL_FAST_EMIT=1
export GINC_IDEAL_FAST_WIDE=0
export GINC_MLM_CHIP_FIRST_LS=0

# Classic SNP chunk size (main.py); HGDP n_loci≈52926 → 3 chunks @ 20000.
export GINC_CHUNK_SIZE="${GINC_CHUNK_SIZE:-20000}"
# Full chromosome (no smoke TRAIN_POS shrink).
export GINC_IDEAL_FULL_PANEL="${GINC_IDEAL_FULL_PANEL:-1}"
export GINC_MLM_SMOKE="${GINC_MLM_SMOKE:-0}"
# 3 chunks → gate expect 3 (job_submit_mlm default 5 would false-fail).
export GINC_MLM_EXPECT_BLOCKS="${GINC_MLM_EXPECT_BLOCKS:-3}"

# 1 GPU: serial chunks (AGREE/LS = 1 inside each chunk).
if [[ -z "${GINC_IDEAL_MGPU_WANT:-}" && -n "${GINC_NUM_GPUS:-}" ]]; then
  export GINC_IDEAL_MGPU_WANT="${GINC_NUM_GPUS}"
fi
export GINC_IDEAL_MGPU_WANT="${GINC_IDEAL_MGPU_WANT:-1}"
unset GINC_NUM_GPUS || true

# shellcheck source=ginc_slurm_gpus.sh
source "${ROOT}/ginc_slurm_gpus.sh"
_mode="$(printf '%s' "${GINC_IDEAL_PARALLEL_MODE:-chunk}" | tr '[:upper:]' '[:lower:]')"
export GINC_IDEAL_PARALLEL_MODE="${_mode}"
case "${_mode}" in
  shard)
    unset GINC_IDEAL_CHUNK_PARALLEL || true
    ginc_export_ideal_mgpu_shard
    ;;
  chunk|*)
    export GINC_IDEAL_CHUNK_PARALLEL=1
    ginc_export_ideal_chunk_mgpu
    ;;
esac
unset _mode || true

export GINC_MLM_EVAL_BATCH_SIZE="${GINC_MLM_EVAL_BATCH_SIZE:-32}"
export GINC_LS_FB_BATCH="${GINC_LS_FB_BATCH:-4}"
export GINC_PBWT_GATHER_BATCH="${GINC_PBWT_GATHER_BATCH:-16}"
export GINC_LS_RARE_UNCOV_RESCUE="${GINC_LS_RARE_UNCOV_RESCUE:-0}"
export GINC_MLM_DIAGNOSE_GATE="${GINC_MLM_DIAGNOSE_GATE:-0}"
export GINC_MLM_LOG_EVERY="${GINC_MLM_LOG_EVERY:-1}"

# Persist PBWT R_sml + Prefer-DS GINC hap for later tool softblend-only exports.
export GINC_PBWT_CACHE_SAVE="${GINC_PBWT_CACHE_SAVE:-1}"
export GINC_PBWT_CACHE_LOAD="${GINC_PBWT_CACHE_LOAD:-0}"
export GINC_PBWT_CACHE_DIR="${GINC_PBWT_CACHE_DIR:-${GINC_MLM_CKPT_DIR:-./ginc_checkpoints}}"
export GINC_LS_HAP_CACHE_SAVE="${GINC_LS_HAP_CACHE_SAVE:-1}"
export GINC_LS_HAP_CACHE_LOAD="${GINC_LS_HAP_CACHE_LOAD:-0}"
export GINC_LS_HAP_CACHE_DIR="${GINC_LS_HAP_CACHE_DIR:-${GINC_PBWT_CACHE_DIR}}"

echo "=== Ideal TRAIN mGPU cwd=${ROOT} mode=${GINC_IDEAL_PARALLEL_MODE} want=${GINC_IDEAL_MGPU_WANT} NUM_GPUS=${GINC_NUM_GPUS} AGREE=${GINC_PBWT_AGREE_GPUS:-} LS_FB=${GINC_LS_FB_GPUS:-} chunk_size=${GINC_CHUNK_SIZE} FULL=${GINC_IDEAL_FULL_PANEL:-1} PBWT_CACHE_SAVE=${GINC_PBWT_CACHE_SAVE} LS_HAP_SAVE=${GINC_LS_HAP_CACHE_SAVE} ==="
echo "=== Recipe: K_MAX=${GINC_IDEAL_FAST_K_MAX} LOCAL_UNION=${GINC_PBWT_LOCAL_UNION} INJECT=${GINC_PBWT_RARE_INJECT} schedule=${GINC_REFINE_BLEND_SCHEDULE} blend_fallback=${GINC_REFINE_EXPORT_BLEND} mode=${GINC_REFINE_EXPORT_MODE} hap_qc=${GINC_HAP_QC_MASK_MODE} beta=${GINC_HAP_QC_THEORY_BETA} SKIP_A1=${GINC_MLM_SKIP_PRETRAIN} SKIP_B1=${GINC_MLM_SKIP_FINETUNE} JobC=${GINC_MLM_RUN_JOB_C} ==="

# Let Ideal FAST re-apply genetic_ld=0 / K=K_MAX from GINC_IDEAL_FAST_K_MAX.
unset GINC_PBWT_GENETIC_LD_SUBBLOCKS || true
unset GINC_PBWT_K_CHOSEN || true
unset GINC_PBWT_LD_MERGE_K_MAX || true
export GINC_IDEAL_FAST=1
export GINC_IDEAL_FAST_EMIT=1
export GINC_IDEAL_FAST_WIDE=0
export GINC_MLM_CHIP_FIRST_LS=0

exec bash "${ROOT}/job_submit_ideal_impute.sh"
