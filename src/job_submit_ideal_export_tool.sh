#!/bin/bash
# Ideal emit-only: reuse A1/B1 (+ cached PBWT R_sml) and only change tool
# template softblend on Q (Beagle / Minimac / Impute5 / …).
#
# Prerequisites (same chunk ld_start as train):
#   ginc_checkpoints/mlm_pretrain_block_*.pt
#   ginc_checkpoints/mlm_finetune_block_*.pt
#   ginc_checkpoints/pbwt_rsml_block_*.pt   # after one train/emit with CACHE_SAVE=1
#
#   cd .../GINC/src
#   # Minimac example:
#   export BEAGLE_IMPUTED_VCF=../data/.../minimac.imputed.vcf.gz
#   export GINC_IMPUTE_VCF="${BEAGLE_IMPUTED_VCF}"
#   export GINC_IMPUTE_TOOL=minimac
#   sbatch job_submit_ideal_export_tool.sh
#
#   # IMPUTE:
#   export BEAGLE_IMPUTED_VCF=../data/.../impute.imputed.vcf.gz
#   export GINC_IMPUTE_VCF="${BEAGLE_IMPUTED_VCF}"
#   export GINC_IMPUTE_TOOL=impute
#   sbatch job_submit_ideal_export_tool.sh
#
#   # Impute5 (legacy name → use impute):
#   export GINC_IMPUTE_TOOL=impute
#   sbatch job_submit_ideal_export_tool.sh
#
#SBATCH --account=def-miktiger
#SBATCH -J GINC_IdealExportTool
#SBATCH -o logs/ginc_ideal_export_tool_%j.out
#SBATCH -e logs/ginc_ideal_export_tool_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
# Emit-only (cache LOAD + softblend): GAsP ~24G/8min; HGDP ≥128G (96G OOM’d).
# Loop overrides via sbatch --mem/--time (HGDP default 128G / 2h; GAsP/MHC can lower).
#SBATCH --mem=128G
#SBATCH --time=02:00:00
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

if [[ -n "${GINC_IDEAL_ENV_FILE:-}" && -f "${GINC_IDEAL_ENV_FILE}" && "${GINC_IDEAL_ENV_FILE}" != /dev/null ]]; then
  echo "=== Ideal export-tool: sourcing ${GINC_IDEAL_ENV_FILE} ==="
  # shellcheck disable=SC1090
  source "${GINC_IDEAL_ENV_FILE}"
fi
# Avoid auto-sourcing logs/ideal_train.env (rare_slots / mismatched recipe).
export GINC_IDEAL_ENV_FILE="${GINC_IDEAL_ENV_FILE:-/dev/null}"

# Dataset defaults (same as train_mgpu HGDP; override via env / loop).
export GINC_DATA_PATH="${GINC_DATA_PATH:-../data/HGDP/beagle/beagle/}"
export GINC_DATA_NAME="${GINC_DATA_NAME:-HGDP_chr7_50Kb_OMNI_missing.imputed}"
export GINC_CHIP_PATH="${GINC_CHIP_PATH:-../data/HGDP/HGDP_chr7_50Kb_OMNI_missing.vcf.gz}"
export GINC_REF_PANEL="${GINC_REF_PANEL:-../data/HGDP/ref_HGDP_chr7_50Kb_OMNI.vcf.gz}"
export GINC_GENETIC_MAP="${GINC_GENETIC_MAP:-../data/HGDP/sub_gen_map_chr7.txt}"
export GINC_WGS_VCF="${GINC_WGS_VCF:-}"
export GINC_JOB_C_BP_WINDOWS="${GINC_JOB_C_BP_WINDOWS:-0}"
# Post-emit eval: experiment region (explicit EVAL or TRAIN_POS), not Job C core.
# Leave unset here so ideal_impute / evaluation.sh can fall back to TRAIN_POS.
export GINC_MLM_CKPT_DIR="${GINC_MLM_CKPT_DIR:-./ginc_checkpoints_hgdp}"
# HGDP has no WGS truth in-tree; keep Job C off unless operator sets WGS.
export GINC_MLM_RUN_JOB_C="${GINC_MLM_RUN_JOB_C:-0}"
# Prefer parent/loop value; default off only when unset (HGDP wrapper sets 1).
export GINC_RUN_EVAL="${GINC_RUN_EVAL:-0}"
if [[ "${GINC_RUN_EVAL}" == "1" && -z "${GINC_WGS_VCF:-}" ]]; then
  echo "WARNING: GINC_RUN_EVAL=1 but GINC_WGS_VCF empty — eval will be skipped." >&2
fi

# Tool imputed VCF for softblend base (REQUIRED for a real tool swap).
if [[ -z "${BEAGLE_IMPUTED_VCF:-}${GINC_IMPUTE_VCF:-}" ]]; then
  echo "ERROR: set BEAGLE_IMPUTED_VCF or GINC_IMPUTE_VCF to the tool imputed VCF" >&2
  echo "  (Minimac / Impute5 / Beagle path)." >&2
  exit 2
fi
if [[ -z "${BEAGLE_IMPUTED_VCF:-}" && -n "${GINC_IMPUTE_VCF:-}" ]]; then
  export BEAGLE_IMPUTED_VCF="${GINC_IMPUTE_VCF}"
fi
if [[ -z "${GINC_IMPUTE_VCF:-}" && -n "${BEAGLE_IMPUTED_VCF:-}" ]]; then
  export GINC_IMPUTE_VCF="${BEAGLE_IMPUTED_VCF}"
fi
export GINC_IMPUTE_TOOL="${GINC_IMPUTE_TOOL:-auto}"

# Softblend / refine-qc export only.
export GINC_MLM_SKIP_PRETRAIN=1
export GINC_MLM_SKIP_FINETUNE=1
export GINC_IDEAL_REFINE_QC_EXPORT=1
# Dual schedule: low-M=v2.1 Q-band; flat mean_s_Q→α_mild; high-M+R²=α·DR2;
# high-M no-R²=soft budget + α_mild. Off: SCHEDULE=0.
export GINC_REFINE_BLEND_SCHEDULE="${GINC_REFINE_BLEND_SCHEDULE:-1}"
export GINC_REFINE_EXPORT_BLEND="${GINC_REFINE_EXPORT_BLEND:-0.5}"
export GINC_REFINE_EXPORT_MODE="${GINC_REFINE_EXPORT_MODE:-blend}"
export GINC_REFINE_EXPORT_MAF_MAX="${GINC_REFINE_EXPORT_MAF_MAX:-0}"
export GINC_REFINE_BLEND_ALPHA_LOW="${GINC_REFINE_BLEND_ALPHA_LOW:-0.12}"
export GINC_REFINE_BLEND_ALPHA_MID="${GINC_REFINE_BLEND_ALPHA_MID:-0.25}"
export GINC_REFINE_BLEND_ALPHA_HIGH_BEAGLE="${GINC_REFINE_BLEND_ALPHA_HIGH_BEAGLE:-0.50}"
export GINC_REFINE_BLEND_ALPHA_MILD="${GINC_REFINE_BLEND_ALPHA_MILD:-${GINC_REFINE_SITE_CHANGE_ALPHA_MILD:-0.12}}"
export GINC_REFINE_BLEND_WEAK_MAF_MIN="${GINC_REFINE_BLEND_WEAK_MAF_MIN:-0}"
export GINC_REFINE_BLEND_WEAK_MAF_MAX="${GINC_REFINE_BLEND_WEAK_MAF_MAX:-0}"
export GINC_REFINE_BLEND_WEAK_MAF_SOURCE="${GINC_REFINE_BLEND_WEAK_MAF_SOURCE:-min}"
export GINC_REFINE_Q_EXPAND="${GINC_REFINE_Q_EXPAND:-1}"
export GINC_REFINE_Q_EXPAND_BETA="${GINC_REFINE_Q_EXPAND_BETA:-0.20}"
export GINC_REFINE_Q_EXPAND_Q_MAX="${GINC_REFINE_Q_EXPAND_Q_MAX:-0.12}"
export GINC_REFINE_BLEND_DR2_GATE="${GINC_REFINE_BLEND_DR2_GATE:-0}"
export GINC_REFINE_BLEND_DR2_THRESH="${GINC_REFINE_BLEND_DR2_THRESH:-0.5}"
export GINC_REFINE_BLEND_DR2_MIN_FRAC="${GINC_REFINE_BLEND_DR2_MIN_FRAC:-0.01}"
export GINC_REFINE_MISMATCH_THRESH="${GINC_REFINE_MISMATCH_THRESH:-0.02}"
export GINC_REFINE_MISMATCH_TIGHTEN_Q="${GINC_REFINE_MISMATCH_TIGHTEN_Q:-1}"
export GINC_REFINE_MISMATCH_Q_BETA="${GINC_REFINE_MISMATCH_Q_BETA:-0.12}"
export GINC_REFINE_SITE_CHANGE_CAP="${GINC_REFINE_SITE_CHANGE_CAP:-0.30}"
export GINC_REFINE_SITE_CHANGE_TRIGGER="${GINC_REFINE_SITE_CHANGE_TRIGGER:-0.30}"
export GINC_REFINE_SITE_CHANGE_EPS="${GINC_REFINE_SITE_CHANGE_EPS:-0.05}"
export GINC_REFINE_SITE_CHANGE_PROTECT_RARE="${GINC_REFINE_SITE_CHANGE_PROTECT_RARE:-1}"
export GINC_REFINE_SITE_CHANGE_PROTECT_MAF="${GINC_REFINE_SITE_CHANGE_PROTECT_MAF:-0.01}"
export GINC_REFINE_SITE_CHANGE_SKIP_FLOOR="${GINC_REFINE_SITE_CHANGE_SKIP_FLOOR:-1}"
export GINC_REFINE_SITE_CHANGE_ALPHA_PRE_Q="${GINC_REFINE_SITE_CHANGE_ALPHA_PRE_Q:-1}"
export GINC_REFINE_FLAT_S_Q_SHRINK_S_TARGET="${GINC_REFINE_FLAT_S_Q_SHRINK_S_TARGET:-0.9}"
export GINC_HAP_QC_MASK_MODE="${GINC_HAP_QC_MASK_MODE:-tool_topk}"
export GINC_HAP_QC_THEORY_BETA="${GINC_HAP_QC_THEORY_BETA:-0.25}"

# Same lean rare-cover knobs as train_mgpu (must match cached R_sml recipe).
# INJECT=1, K_MAX=64, RARE_SLOTS=16, LS_RARE_STATE_SLOTS=16; UNION/GENETIC_LD off.
# Stale cache from other K / inject=0: delete pbwt_rsml_block_*.pt + ls_hap_ginc_block_*.pt
# or one rebuild with CACHE_LOAD=0 CACHE_SAVE=1 (and LS hap equivalents).
export GINC_PBWT_LOCAL_UNION="${GINC_PBWT_LOCAL_UNION:-0}"
export GINC_PBWT_RARE_INJECT="${GINC_PBWT_RARE_INJECT:-1}"
export GINC_IDEAL_FAST_K_MAX="${GINC_IDEAL_FAST_K_MAX:-64}"
export GINC_PBWT_CHIP_AGREE_RARE_SLOTS="${GINC_PBWT_CHIP_AGREE_RARE_SLOTS:-16}"
export GINC_LS_RARE_STATE_SLOTS="${GINC_LS_RARE_STATE_SLOTS:-16}"
# Must match train_mgpu HGDP default (20000 → 3 chunks @ ~52926 loci).
export GINC_CHUNK_SIZE="${GINC_CHUNK_SIZE:-20000}"
export GINC_IDEAL_FULL_PANEL="${GINC_IDEAL_FULL_PANEL:-1}"
export GINC_MLM_SMOKE="${GINC_MLM_SMOKE:-0}"

export GINC_IDEAL_FAST=1
export GINC_IDEAL_FAST_EMIT=1
export GINC_IDEAL_FAST_WIDE=0
export GINC_MLM_CHIP_FIRST_LS=0
export GINC_MLM_RUN_JOB_C="${GINC_MLM_RUN_JOB_C:-1}"
export GINC_MLM_DIAGNOSE_GATE=0

# Load PBWT + LS hap caches; do not overwrite unless operator asks.
export GINC_PBWT_CACHE_LOAD="${GINC_PBWT_CACHE_LOAD:-1}"
export GINC_PBWT_CACHE_SAVE="${GINC_PBWT_CACHE_SAVE:-0}"
export GINC_PBWT_CACHE_DIR="${GINC_PBWT_CACHE_DIR:-${GINC_MLM_CKPT_DIR:-./ginc_checkpoints}}"
export GINC_LS_HAP_CACHE_LOAD="${GINC_LS_HAP_CACHE_LOAD:-1}"
export GINC_LS_HAP_CACHE_SAVE="${GINC_LS_HAP_CACHE_SAVE:-0}"
export GINC_LS_HAP_CACHE_DIR="${GINC_LS_HAP_CACHE_DIR:-${GINC_PBWT_CACHE_DIR}}"

# shellcheck source=ginc_slurm_gpus.sh
source "${ROOT}/ginc_slurm_gpus.sh"
ginc_export_num_gpus
export GINC_PBWT_AGREE_GPUS="${GINC_PBWT_AGREE_GPUS:-1}"
export GINC_LS_FB_GPUS="${GINC_LS_FB_GPUS:-1}"

_ckpt_dir="${GINC_MLM_CKPT_DIR:-./ginc_checkpoints}"
_n_ft="$(find "${_ckpt_dir}" -maxdepth 1 -name 'mlm_finetune_block_*.pt' 2>/dev/null | wc -l | tr -d ' ')"
_n_a1="$(find "${_ckpt_dir}" -maxdepth 1 -name 'mlm_pretrain_block_*.pt' 2>/dev/null | wc -l | tr -d ' ')"
if [[ "${_n_ft}" -lt 1 || "${_n_a1}" -lt 1 ]]; then
  echo "ERROR: need mlm_pretrain_block_*.pt and mlm_finetune_block_*.pt under ${_ckpt_dir}" >&2
  exit 2
fi
_n_pbwt="$(find "${_ckpt_dir}" -maxdepth 1 -name 'pbwt_rsml_block_*.pt' 2>/dev/null | wc -l | tr -d ' ')"
_n_ls="$(find "${_ckpt_dir}" -maxdepth 1 -name 'ls_hap_ginc_block_*.pt' 2>/dev/null | wc -l | tr -d ' ')"
if [[ "${_n_pbwt}" -lt 1 ]]; then
  echo "WARNING: no pbwt_rsml_block_*.pt yet — PBWT will recompute (set CACHE_SAVE=1 on train)." >&2
fi
if [[ "${_n_ls}" -lt 1 ]]; then
  echo "WARNING: no ls_hap_ginc_block_*.pt yet — Prefer-DS LS will recompute then SAVE if enabled." >&2
fi
echo "=== Export-tool SKIP train ckpts a1=${_n_a1} b1=${_n_ft} pbwt=${_n_pbwt} ls_hap=${_n_ls} ==="
echo "=== Tool VCF=${BEAGLE_IMPUTED_VCF} impute_tool=${GINC_IMPUTE_TOOL} schedule=${GINC_REFINE_BLEND_SCHEDULE} dr2_gate=${GINC_REFINE_BLEND_DR2_GATE:-0} dr2_thresh=${GINC_REFINE_BLEND_DR2_THRESH:-0.5} blend_fallback=${GINC_REFINE_EXPORT_BLEND} mode=${GINC_REFINE_EXPORT_MODE} ==="
echo "=== Cache LOAD pbwt=${GINC_PBWT_CACHE_LOAD} ls_hap=${GINC_LS_HAP_CACHE_LOAD} dir=${GINC_PBWT_CACHE_DIR} ==="

unset GINC_PBWT_GENETIC_LD_SUBBLOCKS || true
unset GINC_PBWT_K_CHOSEN || true
unset GINC_PBWT_LD_MERGE_K_MAX || true
export GINC_IDEAL_FAST=1
export GINC_IDEAL_FAST_EMIT=1
export GINC_IDEAL_FAST_WIDE=0
export GINC_MLM_CHIP_FIRST_LS=0

exec bash "${ROOT}/job_submit_ideal_impute.sh"
