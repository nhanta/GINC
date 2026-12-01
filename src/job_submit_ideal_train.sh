#!/bin/bash
# Bước 1 — Ideal MLM train + emit (sau khi dừng Bước 0 FAST Prefer-DS).
#
# Locked stack (lean rare cover product default):
#   PBWT: genetic_ld=0 mono, LOCAL_UNION=0, INJECT=1, rare_slots=16, K=K_max=64
#   A1/B1: smoke epochs=8/8, mask m2@0.90, freeze last2, chip_only=1
#   Decode: ls_gamma soft + CHIP_HMM bridge; MLM_EMIT=1; RARE_EMIT=0
#   Rare LS: UNCOV_FILL=0, rescue=1, depth/slots=16, carrier_ibd=0, blend=0
#   Off: CHIP_FIRST_LS, FAST_WIDE, SKIP_PRETRAIN (unless A1 ckpts already match)
#
# Walltime: train short + Prefer-DS LS (~1–2h) → 8h (không dùng 2h FAST-only).
#
# Rare Job C note (env only; do not hardcode in this file):
#   Lean product: LOCAL_UNION=0 + INJECT=1 + CHIP_AGREE_RARE_SLOTS=16.
#   Opt-in GINC_PBWT_LOCAL_UNION=1 → inject defaults off (storeRare path).
#   K_max=768 needs ≥256G (21326436 OOM@256G on D=15k). Default FAST K_max=64.
#   B1 donor_score K must match R K — mismatched SKIP is refused + A1 reload.
#
#   cd .../GINC/src && sbatch job_submit_ideal_train.sh
#
#SBATCH --account=def-miktiger
#SBATCH -J GINC_IdealTrain
#SBATCH -o logs/ginc_ideal_train_%j.out
#SBATCH -e logs/ginc_ideal_train_%j.err
# Lean GPU for queue; Ideal TRAIN emit+rare_hmm peak ~133G (21303595 OOM at 128G).
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
# Prefer-DS LS × LD chunks + A1/B1 emit; host-f16 emit OK; keep ≥256G for rare_hmm.
# 8h: full B1 retrain+inject+Job C fits (21313585~3h w/ SKIP; 4h too tight if retrain).
# Override longer only if needed: sbatch --time=12:00:00 ...
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#
set -euo pipefail
export PYTHONUNBUFFERED=1
# Resolve ROOT early so drop-in env files under src/logs/ work for PD jobs
# that re-read this script from shared FS at start.
if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/job_submit_ideal_impute.sh" ]]; then
  ROOT="${SLURM_SUBMIT_DIR}"
elif [[ -n "${GINC_SRC:-}" && -f "${GINC_SRC}/job_submit_ideal_impute.sh" ]]; then
  ROOT="${GINC_SRC}"
else
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
# Optional env recipe (Round5 Rare-Emit A/B, etc.):
#   1) GINC_IDEAL_ENV_FILE=path  OR
#   2) drop-in ${ROOT}/logs/ideal_train.env (operator-owned; remove when done)
# No knob values hard-coded in this script.
_env_file="${GINC_IDEAL_ENV_FILE:-}"
if [[ -z "${_env_file}" && -f "${ROOT}/logs/ideal_train.env" ]]; then
  _env_file="${ROOT}/logs/ideal_train.env"
fi
if [[ -n "${_env_file}" && -f "${_env_file}" ]]; then
  echo "=== Ideal TRAIN: sourcing env file ${_env_file} ==="
  # shellcheck disable=SC1090
  source "${_env_file}"
fi
unset _env_file || true
export GINC_IDEAL_FAST=1
export GINC_IDEAL_FAST_EMIT=1
export GINC_IDEAL_FAST_WIDE=0
export GINC_MLM_CHIP_FIRST_LS="${GINC_MLM_CHIP_FIRST_LS_REQUEST:-0}"
# Match --gres / CUDA_VISIBLE_DEVICES (override: export GINC_NUM_GPUS=N before sbatch).
# shellcheck source=ginc_slurm_gpus.sh
source "${ROOT}/ginc_slurm_gpus.sh"
ginc_export_num_gpus
export GINC_PBWT_AGREE_GPUS="${GINC_PBWT_AGREE_GPUS:-1}"
export GINC_LS_FB_GPUS="${GINC_LS_FB_GPUS:-1}"
# GPU N×K×D emit fixed (host f16); larger eval batch OK for Ideal TRAIN.
export GINC_MLM_EVAL_BATCH_SIZE="${GINC_MLM_EVAL_BATCH_SIZE:-32}"
export GINC_LS_FB_BATCH="${GINC_LS_FB_BATCH:-4}"
export GINC_PBWT_GATHER_BATCH="${GINC_PBWT_GATHER_BATCH:-16}"
# Rescue-on with fill=0 still risks post-LS work; keep Ideal default but allow override.
export GINC_LS_RARE_UNCOV_RESCUE="${GINC_LS_RARE_UNCOV_RESCUE:-0}"
# Avoid duplicate full LS FB after export decode (hung 21217575 @ diagnose).
export GINC_MLM_DIAGNOSE_GATE="${GINC_MLM_DIAGNOSE_GATE:-0}"
# Smoke epochs=8: log every epoch (default mlm_log_every=50 hid ep 2..8).
export GINC_MLM_LOG_EVERY="${GINC_MLM_LOG_EVERY:-1}"
# Reuse A1 when matching pretrain ckpt exists (TIMEOUT 21253975 left block_0).
# Force full A1: GINC_MLM_SKIP_PRETRAIN=0 sbatch job_submit_ideal_train.sh
_ckpt_dir="${GINC_MLM_CKPT_DIR:-./ginc_checkpoints}"
if [[ "${GINC_MLM_SKIP_PRETRAIN:-auto}" == "0" ]]; then
  unset GINC_MLM_SKIP_PRETRAIN || true
elif [[ "${GINC_MLM_SKIP_PRETRAIN:-auto}" == "1" ]]; then
  export GINC_MLM_SKIP_PRETRAIN=1
elif [[ -f "${_ckpt_dir}/mlm_pretrain_block_0.pt" ]]; then
  export GINC_MLM_SKIP_PRETRAIN=1
  echo "=== Ideal TRAIN: auto SKIP_PRETRAIN=1 (found ${_ckpt_dir}/mlm_pretrain_block_0.pt) ==="
else
  unset GINC_MLM_SKIP_PRETRAIN || true
fi
unset _ckpt_dir || true
# Emit-retry: reuse B1 when finetune ckpt exists (TIMEOUT 21253975 after B1 save).
# Force retrain B1: GINC_MLM_SKIP_FINETUNE=0 sbatch ...
export GINC_MLM_SKIP_FINETUNE="${GINC_MLM_SKIP_FINETUNE:-auto}"
cd "${ROOT}"
echo "=== Ideal TRAIN (Bước 1) cwd=${ROOT} FAST=1 EMIT=1 WIDE=0 CHIP_FIRST=0 ==="
echo "=== Ideal rare knobs: INJECT=${GINC_PBWT_RARE_INJECT:-0} K_MAX=${GINC_IDEAL_FAST_K_MAX:-} SKIP_FT=${GINC_MLM_SKIP_FINETUNE:-auto} COVER_BUMP=${GINC_PBWT_COVER_AUTO_BUMP:-0} gamma_boost=${GINC_LS_RARE_CARRIER_GAMMA_BOOST:-1} gamma_floor=${GINC_LS_RARE_CARRIER_GAMMA_FLOOR:-0} max_frac=${GINC_LS_RARE_CARRIER_GAMMA_MAX_FRAC:-0} chip_agree_min=${GINC_LS_RARE_CARRIER_CHIP_AGREE_MIN:-0} rare_carrier_scale=${GINC_LS_MLM_EMIT_RARE_CARRIER_SCALE:-0} ==="
unset GINC_PBWT_GENETIC_LD_SUBBLOCKS || true
unset GINC_PBWT_K_CHOSEN || true
unset GINC_PBWT_LD_MERGE_K_MAX || true
export GINC_IDEAL_FAST=1
export GINC_IDEAL_FAST_EMIT=1
export GINC_IDEAL_FAST_WIDE=0
export GINC_MLM_CHIP_FIRST_LS="${GINC_MLM_CHIP_FIRST_LS_REQUEST:-0}"
exec bash "${ROOT}/job_submit_ideal_impute.sh"
