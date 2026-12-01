#!/bin/bash
#SBATCH --account=def-miktiger
#SBATCH -J GINC_MLM
#SBATCH -o logs/ginc_mlm_%j.out
#SBATCH -e logs/ginc_mlm_%j.err
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --ntasks=1
#
# MLM Phase-1: A1 pretrain → B1 finetune (same GAsP chr19 args as job_submit.sh).
# Pattern matches job_submit.sh: stay under SLURM_SUBMIT_DIR (never cd to BASH_SOURCE
# spool copy — that broke job 19937681).
#
#   cd src && sbatch job_submit_mlm.sh
#   GINC_MLM_SMOKE=1 sbatch job_submit_mlm.sh
#   GINC_MLM_SKIP_PRETRAIN=1 sbatch job_submit_mlm.sh   # B1 only (A1 ckpts already exist)
#
# Override if needed: export GINC_SRC=/path/to/GINC/src

set -euo pipefail
set -x
export PYTHONUNBUFFERED=1
echo "=== GINC MLM Phase-1 submit (set -u safe LD_LIBRARY_PATH) ==="
echo "=== MLM start jobid=${SLURM_JOB_ID:-local} pwd=$(pwd) SUBMIT=${SLURM_SUBMIT_DIR:-unset} ===" >&2

# Writable logs only (avoid spool Permission denied if cwd wrong).
if [[ -n "${SLURM_SUBMIT_DIR:-}" && -w "${SLURM_SUBMIT_DIR}" ]]; then
  mkdir -p "${SLURM_SUBMIT_DIR}/logs"
elif [[ -w "$(pwd)" ]]; then
  mkdir -p logs
else
  echo "WARNING: cannot mkdir logs in pwd=$(pwd); continuing" >&2
fi

# Alliance (Rorqual) modules; elsewhere the current environment is used.
if command -v module >/dev/null 2>&1; then
  module purge
  module load StdEnv/2023
  module load python/3.10
  module load cuda/12.2
  module load bcftools plink beagle
fi

echo "--- GPU Debug Info ---"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=compute_cap,name,driver_version --format=csv || echo "nvidia-smi failed: running without a GPU"
else
  echo "nvidia-smi not found: running without a GPU"
fi
echo "--- module python torch probe (before venv) ---"
python -c "import torch; print(f'Torch CUDA available: {torch.cuda.is_available()}'); print(f'Device: {torch.cuda.get_device_name(0)}' if torch.cuda.is_available() else 'No GPU detected')"
echo "----------------------"

export CUDA_HOME="${EBROOTCUDA:-}"
export PATH="${CUDA_HOME}/bin:${PATH:-}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"

# GINC_VENV: activate script of the Python environment. Without it, the
# Rorqual default is used when present, else the Python already on PATH.
VENV_PATH="${GINC_VENV:-/home/nhanta/links/projects/def-miktiger/nhanta/ginc_env/bin/activate}"
echo "--- activating venv: ${VENV_PATH} ---"
if [ -f "$VENV_PATH" ]; then
  # shellcheck disable=SC1090
  source "$VENV_PATH"
  echo "Environment activated: $VENV_PATH"
  which python
  python -c "import sys; print('venv python:', sys.executable)"
elif [[ -n "${GINC_VENV:-}" ]]; then
  echo "ERROR: Virtualenv not found at $VENV_PATH" >&2
  exit 1
else
  echo "No venv at $VENV_PATH; using $(command -v python3)"
fi

# Same cwd model as job_submit.sh: Slurm starts in SLURM_SUBMIT_DIR.
# Never use dirname(BASH_SOURCE) — that is the spool copy on this cluster.
if [[ -n "${GINC_SRC:-}" && -f "${GINC_SRC}/ginc/ginc.py" ]]; then
  cd "${GINC_SRC}"
elif [[ -f ginc/ginc.py ]]; then
  :
elif [[ -f src/ginc/ginc.py ]]; then
  cd src
else
  echo "ERROR: ginc/ginc.py not found (pwd=$(pwd) SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-unset})" >&2
  echo "Hint: cd src && sbatch job_submit_mlm.sh   OR   export GINC_SRC=/path/to/GINC/src" >&2
  exit 1
fi
echo "--- pwd=$(pwd) SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-unset} ---"

# Dataset layout matches job_submit.sh refine; override with GINC_DATA_PATH /
# GINC_DATA_NAME / GINC_CHIP_PATH / GINC_REF_PANEL / GINC_GENETIC_MAP.
DATA_PATH="${GINC_DATA_PATH:-../data/GAsP_chr19/beagle/beagle/}"
DATA_NAME="${GINC_DATA_NAME:-GAsP_chr19_10kb_omni_filled_tags.imputed}"
CHIP_PATH="${GINC_CHIP_PATH:-../data/GAsP_chr19/GAsP_chr19_10kb_omni_filled_tags_masked.vcf.gz}"
REF_PANEL="${GINC_REF_PANEL:-../data/GAsP_chr19/Ref_GAsP_chr19_10kb_omni_filled_tags.vcf.gz}"
GENETIC_MAP="${GINC_GENETIC_MAP:-../data/GAsP_chr19/GAsP_gen_map_chr19_10kb_omni.txt}"

if [[ "${GINC_MLM_SMOKE:-0}" == "1" ]]; then
  export GINC_MLM_PRETRAIN_EPOCHS="${GINC_MLM_PRETRAIN_EPOCHS:-20}"
  export GINC_MLM_FINETUNE_EPOCHS="${GINC_MLM_FINETUNE_EPOCHS:-20}"
  echo "GINC_MLM_SMOKE=1 — epochs pretrain=${GINC_MLM_PRETRAIN_EPOCHS} finetune=${GINC_MLM_FINETUNE_EPOCHS}"
fi
export GINC_MLM_PRETRAIN_EPOCHS="${GINC_MLM_PRETRAIN_EPOCHS:-500}"
export GINC_MLM_FINETUNE_EPOCHS="${GINC_MLM_FINETUNE_EPOCHS:-500}"
export GINC_MLM_SEQ_LEN="${GINC_MLM_SEQ_LEN:-256}"
export GINC_MLM_STRIDE="${GINC_MLM_STRIDE:-128}"
# Span M0 at 40% did not match B1 chip context (hybrid stuck ~copy). M2: sparse
# observe, rest [MASK] — same occupancy as OMNI chip. Re-run A1 (do not SKIP).
export GINC_MLM_MASK_SCHEME="${GINC_MLM_MASK_SCHEME:-m2}"
export GINC_MLM_MASK_FRAC="${GINC_MLM_MASK_FRAC:-0.90}"
export GINC_MLM_MASK_SPAN="${GINC_MLM_MASK_SPAN:-0}"
export GINC_MLM_GAP_LOSS_POW="${GINC_MLM_GAP_LOSS_POW:-0}"
# Ideal-Impute one-switch: GINC_IDEAL_IMPUTE=1 → ls_gamma decode (map FB→γ).
if [[ "${GINC_IDEAL_IMPUTE:-0}" == "1" ]]; then
  export GINC_MLM_DONOR_EVAL_MODE="${GINC_MLM_DONOR_EVAL_MODE:-ls_gamma}"
  if [[ -z "${GINC_MLM_DECODE_MODE:-}" || "${GINC_MLM_DECODE_MODE}" == "auto" ]]; then
    export GINC_MLM_DECODE_MODE="ls_gamma"
  fi
  export GINC_MLM_CHIP_ONLY_TARGET="${GINC_MLM_CHIP_ONLY_TARGET:-1}"
  # MLM head must feed LS emission (agree_only would zero f_θ scores).
  export GINC_MLM_DONOR_EVAL_AGREE_ONLY="${GINC_MLM_DONOR_EVAL_AGREE_ONLY:-0}"
  # Chip-first Ideal product: soft Prefer-DS, MLM emit off (chip emit only).
  # job_submit_ideal_impute.sh sets these first; keep same defaults if IDEAL=1
  # is used via this script alone (do not resurrect rare_map + emit=1).
  export GINC_LS_MLM_EMIT_SCALE="${GINC_LS_MLM_EMIT_SCALE:-0}"
  # Chip-agree heuristics drown rare donors in emission — keep f_θ pure.
  export GINC_MLM_DONOR_AGREE_SCALE="${GINC_MLM_DONOR_AGREE_SCALE:-0}"
  export GINC_MLM_DONOR_AGREE_WINDOW_SCALE="${GINC_MLM_DONOR_AGREE_WINDOW_SCALE:-0}"
  export GINC_MLM_DONOR_LOCAL_SCALE="${GINC_MLM_DONOR_LOCAL_SCALE:-0}"
  export GINC_LS_DECODE_MODE="${GINC_LS_DECODE_MODE:-soft}"
  echo "Ideal-Impute: donor_eval=${GINC_MLM_DONOR_EVAL_MODE} decode=${GINC_MLM_DECODE_MODE} agree_only=${GINC_MLM_DONOR_EVAL_AGREE_ONLY} mlm_emit=${GINC_LS_MLM_EMIT_SCALE} ls_decode=${GINC_LS_DECODE_MODE} uncov_fill=${GINC_LS_RARE_UNCOV_FILL:-0} carrier_ibd_emit=${GINC_LS_RARE_CARRIER_IBD_EMIT_SCALE:-0} inject=${GINC_PBWT_RARE_INJECT:-0} k=${GINC_PBWT_K_CHOSEN:-} train_pos=${GINC_TRAIN_POS_WINDOW:-full}"
else
  export GINC_MLM_DONOR_EVAL_MODE="${GINC_MLM_DONOR_EVAL_MODE:-piecewise_chip}"
fi
# Override: GINC_MLM_DONOR_EVAL_MODE=ls_gamma and/or GINC_MLM_DECODE_MODE=ls_gamma
# auto: A1 P-head first; piecewise/STE copy if P-head NO-GO (design §4).
export GINC_MLM_DECODE_MODE="${GINC_MLM_DECODE_MODE:-auto}"
# 0 = all B1 windows per epoch. A1 is a separate knob (default 1). All-window
# A1 raised MLM holdout but hybrid missed GATE on the 1-break product test.
export GINC_MLM_WINDOWS_PER_EPOCH="${GINC_MLM_WINDOWS_PER_EPOCH:-0}"
export GINC_MLM_PRETRAIN_WINDOWS_PER_EPOCH="${GINC_MLM_PRETRAIN_WINDOWS_PER_EPOCH:-1}"
# Product: impute-from-chip. Override =0 for imputed+qc refine ablation.
export GINC_MLM_CHIP_ONLY_TARGET="${GINC_MLM_CHIP_ONLY_TARGET:-1}"
export GINC_MLM_FREEZE_MODE="${GINC_MLM_FREEZE_MODE:-last2}"
export GINC_MLM_PHEAD_SWITCH_CONF="${GINC_MLM_PHEAD_SWITCH_CONF:-0.4}"
export GINC_MLM_CHIP_DROPOUT="${GINC_MLM_CHIP_DROPOUT:-0}"
export GINC_MLM_DISAGREE_GAP_MULT="${GINC_MLM_DISAGREE_GAP_MULT:-3}"
export GINC_MLM_CKPT_DIR="${GINC_MLM_CKPT_DIR:-./ginc_checkpoints}"
export GINC_MLM_RUN_JOB_C="${GINC_MLM_RUN_JOB_C:-0}"
export GINC_MLM_DIAGNOSE_GATE="${GINC_MLM_DIAGNOSE_GATE:-1}"
export GINC_MLM_EXPORT_MAX_ERR="${GINC_MLM_EXPORT_MAX_ERR:-0.01}"
export GINC_MLM_EXPORT_MIN_ACCEPT_FRAC="${GINC_MLM_EXPORT_MIN_ACCEPT_FRAC:-0.50}"
# Ideal smoke TRAIN_POS often 1 chunk; wrapper may set EXPECT_BLOCKS=1.
# Full GAsP chrom without window keeps cluster default 5.
if [[ -n "${GINC_TRAIN_POS_WINDOW:-}" && "${GINC_TRAIN_POS_WINDOW}" != "0" ]]; then
  export GINC_MLM_EXPECT_BLOCKS="${GINC_MLM_EXPECT_BLOCKS:-1}"
else
  export GINC_MLM_EXPECT_BLOCKS="${GINC_MLM_EXPECT_BLOCKS:-5}"
fi

echo "=== MLM env (effective) ==="
# Include HMM_* so Ideal constraint ablation (ENABLED/MU) is visible in logs.
env | grep -E '^GINC_(MLM_|LS_|PBWT_|IDEAL_|JOB_C_|HMM_|CHUNK_|TRAIN_|DECODE_|REFINE_)' | sort || true

# Same dataset args as job_submit.sh refine default.
# Ideal-Impute: keep -clusters in sync with GINC_PBWT_K_CHOSEN (TopK / HMM K).
CLUSTERS="${GINC_PBWT_K_CHOSEN:-128}"
# Match --gres / CUDA_VISIBLE_DEVICES (override: export GINC_NUM_GPUS=N).
# Explicit 0 + GINC_NUM_CPUS → CPU-only (-num_cpus). Ideal mGPU wrappers set
# GINC_NUM_GPUS=1 and shard via GINC_PBWT_AGREE_GPUS / GINC_LS_FB_GPUS.
# shellcheck source=ginc_slurm_gpus.sh
source "$(pwd)/ginc_slurm_gpus.sh"
ginc_export_num_gpus
NUM_GPUS="${GINC_NUM_GPUS}"
NUM_CPUS="${GINC_NUM_CPUS:-0}"
GINC_ARGS=(
  -data_path "${DATA_PATH}"
  -ref_panel "${REF_PANEL}"
  -chip_path "${CHIP_PATH}"
  -genetic_map "${GENETIC_MAP}"
  -data_name "${DATA_NAME}"
  -batch_size 100
  -hint_rate 0.7
  -chunk_size "${GINC_CHUNK_SIZE:-5000}"
  -alpha 100
  -num_gpus "${NUM_GPUS}"
  -clusters "${CLUSTERS}"
  -iterations 500
  -ref_map_blend 0
  -mode infer
)
if [[ -n "${NUM_CPUS}" && "${NUM_CPUS}" -gt 0 ]]; then
  GINC_ARGS+=(-num_cpus "${NUM_CPUS}")
fi
echo "=== GINC clusters/K=${CLUSTERS} (GINC_PBWT_K_CHOSEN) num_gpus=${NUM_GPUS} num_cpus=${NUM_CPUS:-0} chunk_size=${GINC_CHUNK_SIZE:-5000} AGREE=${GINC_PBWT_AGREE_GPUS:-} LS_FB=${GINC_LS_FB_GPUS:-} ==="
# Ideal option-1: Mode-I stays infer, but load Beagle GP/DS for tool_topk QC.
if [[ "${GINC_IDEAL_DIRECT_IMPUTE:-0}" == "1" ]]; then
  echo "=== Ideal direct-impute: skip tool -impute_vcf (GINC fills missing only) ==="
elif [[ "${GINC_IDEAL_REFINE_QC_EXPORT:-0}" == "1" ]]; then
  _beagle_vcf="${BEAGLE_IMPUTED_VCF:-}"
  if [[ -z "${_beagle_vcf}" ]]; then
    _beagle_vcf="${GINC_IMPUTE_VCF:-}"
  fi
  _sus_sidecar="${GINC_IMPUTE_CONFIDENCE:-}"
  if [[ -z "${_sus_sidecar}" && -n "${DATA_PATH:-}" && -n "${DATA_NAME:-}" ]]; then
    _cand="${DATA_PATH%/}/${DATA_NAME}.suspicion.hap"
    if [[ -f "${_cand}" ]]; then
      _sus_sidecar="${_cand}"
    fi
  fi
  if [[ -n "${_sus_sidecar}" && -f "${_sus_sidecar}" ]]; then
    GINC_ARGS+=(-impute_confidence "${_sus_sidecar}")
    echo "=== Ideal refine-qc: -impute_confidence ${_sus_sidecar} (cached tool suspicion) ==="
  elif [[ -n "${_beagle_vcf}" && -f "${_beagle_vcf}" ]]; then
    GINC_ARGS+=(-impute_vcf "${_beagle_vcf}" -impute_tool "${GINC_IMPUTE_TOOL:-beagle}")
    echo "=== Ideal refine-qc: -impute_vcf ${_beagle_vcf} (tool confidence for hap_qc) ==="
  else
    echo "WARNING: Ideal refine-qc export on but Beagle VCF/sidecar missing; QC falls back to diff_topk" >&2
  fi
  unset _beagle_vcf _sus_sidecar _cand || true
fi
if [[ -n "${GINC_TRAIN_POS_WINDOW:-}" ]]; then
  GINC_ARGS+=(-force_hap_convert)
  echo "=== TRAIN_POS_WINDOW=${GINC_TRAIN_POS_WINDOW} → -force_hap_convert ==="
fi

# Ideal chip-first: emit_scale≈0 → PBWT+LS only (skip A1 + ckpt verify).
_emit="${GINC_LS_MLM_EMIT_SCALE:-0}"
if [[ "${GINC_IDEAL_IMPUTE:-0}" == "1" ]] && [[ "${_emit}" == "0" || "${_emit}" == "0.0" ]]; then
  export GINC_MLM_CHIP_FIRST_LS="${GINC_MLM_CHIP_FIRST_LS:-1}"
fi
if [[ "${GINC_MLM_CHIP_FIRST_LS:-0}" == "1" ]]; then
  export GINC_MLM_SKIP_PRETRAIN=1
  echo "=== A1 skipped (chip-first LS; emit=${_emit}; epochs unused) ==="
  echo "Ideal chip-first LS: GINC_MLM_CHIP_FIRST_LS=1 — PBWT TopK + LS only"
  if [[ -z "${GINC_TRAIN_POS_WINDOW:-}" ]]; then
    echo "WARNING: TRAIN_POS unset — full panel B1 (need Ideal walltime >=8h; see job 21017628)"
  else
    echo "TRAIN_POS_WINDOW=${GINC_TRAIN_POS_WINDOW}"
  fi
elif [[ "${GINC_MLM_SKIP_PRETRAIN:-0}" == "1" ]]; then
  echo "=== A1 MLM pretrain skipped (GINC_MLM_SKIP_PRETRAIN=1) ==="
  echo "WARNING: M2 A1 (scheme=${GINC_MLM_MASK_SCHEME} mask_frac=${GINC_MLM_MASK_FRAC}) needs new ckpts; old 15% i.i.d. or span-40% A1 will not fill chip gaps."
else
  echo "=== A1 MLM pretrain epochs=${GINC_MLM_PRETRAIN_EPOCHS} seq_len=${GINC_MLM_SEQ_LEN} ==="
  bash run_mlm_phase1.sh pretrain -- "${GINC_ARGS[@]}"
fi

if [[ "${GINC_MLM_CHIP_FIRST_LS:-0}" == "1" ]]; then
  echo "=== B1 chip-first: PBWT TopK + LS gamma (no donor-head train) ==="
else
  echo "=== B1 MLM finetune epochs=${GINC_MLM_FINETUNE_EPOCHS} eval=${GINC_MLM_DONOR_EVAL_MODE} decode=${GINC_MLM_DECODE_MODE} ==="
fi
bash run_mlm_phase1.sh finetune -- "${GINC_ARGS[@]}"

echo "Job ${SLURM_JOB_ID:-local} finished at $(date)"
