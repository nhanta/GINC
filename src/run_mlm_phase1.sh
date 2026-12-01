#!/bin/bash
# MLM Phase-1 wrapper — does NOT edit ginc.sh.
# Sets env for A1 or B1 then execs the existing ginc.sh CLI.
#
# Examples:
#   # Cluster (recommended): same GAsP args as job_submit.sh refine
#   cd src && sbatch job_submit_mlm.sh
#
#   # A1 pretrain manually
#   bash run_mlm_phase1.sh pretrain -- \
#     -data_path ../data/HGDP/beagle/beagle/ \
#     -ref_panel ../data/HGDP/ref_HGDP_chr7_50Kb_OMNI.vcf.gz \
#     ...remaining ginc.sh flags...
#
#   # B1 finetune (ckpt auto; product: chip-only -mode infer)
#   GINC_MLM_CKPT=./ginc_checkpoints/mlm_pretrain_block_0.pt \
#     bash run_mlm_phase1.sh finetune -- <ginc.sh args>
#   # Ablation refine (imputed+qc): GINC_MLM_CHIP_ONLY_TARGET=0
#
# Epochs: set GINC_MLM_PRETRAIN_EPOCHS / GINC_MLM_FINETUNE_EPOCHS (do not use 5000 as MLM epochs).

set -euo pipefail
PHASE="${1:-}"
shift || true

if [[ "$PHASE" != "pretrain" && "$PHASE" != "finetune" ]]; then
  echo "Usage: $0 pretrain|finetune -- <ginc.sh args...>" >&2
  exit 2
fi

if [[ "${1:-}" == "--" ]]; then
  shift
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export GINC_MLM_PHASE="$PHASE"
export GINC_GENERATOR_KIND="${GINC_GENERATOR_KIND:-locus_mlm}"
export GINC_MLM_SEQ_LEN="${GINC_MLM_SEQ_LEN:-256}"
export GINC_MLM_STRIDE="${GINC_MLM_STRIDE:-128}"
# Product defaults match job_submit_mlm.sh (M2 chip-density A1).
export GINC_MLM_MASK_SCHEME="${GINC_MLM_MASK_SCHEME:-m2}"
export GINC_MLM_MASK_FRAC="${GINC_MLM_MASK_FRAC:-0.90}"
export GINC_MLM_PRETRAIN_WINDOWS_PER_EPOCH="${GINC_MLM_PRETRAIN_WINDOWS_PER_EPOCH:-1}"
# B1 product: chip-only infer (impute-from-chip). Set =0 for imputed+qc refine ablation.
export GINC_MLM_CHIP_ONLY_TARGET="${GINC_MLM_CHIP_ONLY_TARGET:-1}"
if [[ "$PHASE" == "finetune" ]]; then
  export GINC_MLM_FREEZE_MODE="${GINC_MLM_FREEZE_MODE:-last2}"
  # Product Ideal B1 = soft + theory L_sup. Honor either pre-set DONOR or TRAIN.
  # Legacy STE+P-head: THEORY_LSUP=0 TRAIN_SHARPEN=ste_hard PHEAD_BCE_SCALE=1.
  if [[ -z "${GINC_DONOR_SHARPEN:-}" && -z "${GINC_TRAIN_SHARPEN:-}" ]]; then
    export GINC_DONOR_SHARPEN=soft
    export GINC_TRAIN_SHARPEN=soft
  elif [[ -n "${GINC_DONOR_SHARPEN:-}" && -z "${GINC_TRAIN_SHARPEN:-}" ]]; then
    export GINC_TRAIN_SHARPEN="${GINC_DONOR_SHARPEN}"
  elif [[ -z "${GINC_DONOR_SHARPEN:-}" && -n "${GINC_TRAIN_SHARPEN:-}" ]]; then
    export GINC_DONOR_SHARPEN="${GINC_TRAIN_SHARPEN}"
  fi
  export GINC_MLM_THEORY_LSUP="${GINC_MLM_THEORY_LSUP:-1}"
  export GINC_MLM_PHEAD_BCE_SCALE="${GINC_MLM_PHEAD_BCE_SCALE:-0}"
  export GINC_HMM_CONSTRAINT_ENABLED="${GINC_HMM_CONSTRAINT_ENABLED:-0}"
  export GINC_MLM_DECODE_MODE="${GINC_MLM_DECODE_MODE:-auto}"
else
  # Pretrain / other phases: donor sharpen off unless caller set it.
  export GINC_DONOR_SHARPEN="${GINC_DONOR_SHARPEN:-off}"
fi

echo "MLM wrapper: phase=$GINC_MLM_PHASE seq_len=$GINC_MLM_SEQ_LEN freeze=${GINC_MLM_FREEZE_MODE:-n/a}"
echo "Forwarding to ginc.sh with $# args"

if [[ "$PHASE" == "finetune" ]]; then
  # Strip any -mode from forwarded args; choose refine vs infer from chip-only flag.
  filtered=()
  skip_next=0
  for arg in "$@"; do
    if [[ "$skip_next" -eq 1 ]]; then
      skip_next=0
      continue
    fi
    if [[ "$arg" == "-mode" ]]; then
      skip_next=1
      continue
    fi
    filtered+=("$arg")
  done
  if [[ "${GINC_MLM_CHIP_ONLY_TARGET}" == "1" ]]; then
    echo "MLM B1: forcing ginc.sh -mode infer (chip-only; no Beagle template)"
    exec bash "$SCRIPT_DIR/ginc.sh" "${filtered[@]}" -mode infer
  fi
  echo "MLM B1: forcing ginc.sh -mode refine (imputed hap + qc_mask like MLP refine)"
  exec bash "$SCRIPT_DIR/ginc.sh" "${filtered[@]}" -mode refine
fi

exec bash "$SCRIPT_DIR/ginc.sh" "$@"
