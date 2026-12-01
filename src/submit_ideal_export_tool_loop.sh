#!/bin/bash
# Softblend emit for every tool layout under DATA_ROOT
# (reuse A1/B1 + pbwt_rsml_* + ls_hap_ginc_*; LOAD only).
#
# Default: all 9 imputer×phaser pairs (beagle|minimac|impute × beagle|eagle|shapeit).
# Optional skip: GINC_EXPORT_SKIP_PAIRS="beagle/beagle"   # space-separated
#
# MODE (GINC_EXPORT_LOOP_MODE):
#   serial   (default) — one sbatch, 1×GPU, run pairs one-by-one (~3h GAsP / ~6h HGDP).
#   parallel — legacy: one sbatch per pair (up to 9 GPUs at once).
#
#   cd .../GINC/src
#   # HGDP (serial 1 GPU ~6h):
#   GINC_EXPORT_DATA_ROOT=../data/HGDP \
#   GINC_DATA_NAME=HGDP_chr7_50Kb_OMNI_missing.imputed \
#   GINC_CHIP_PATH=../data/HGDP/HGDP_chr7_50Kb_OMNI_missing.vcf.gz \
#   GINC_REF_PANEL=../data/HGDP/ref_HGDP_chr7_50Kb_OMNI.vcf.gz \
#   GINC_GENETIC_MAP=../data/HGDP/sub_gen_map_chr7.txt \
#   GINC_MLM_CKPT_DIR=./ginc_checkpoints_hgdp \
#   GINC_CHUNK_SIZE=20000 \
#   GINC_EXPORT_MEM=128G \
#   GINC_EXPORT_TIME=06:00:00 \
#   bash submit_ideal_export_tool_loop.sh
#
#   # GAsP: GINC_EXPORT_MEM=64G GINC_EXPORT_TIME=03:00:00
#   # Old 9-way parallel: GINC_EXPORT_LOOP_MODE=parallel GINC_EXPORT_TIME=02:00:00
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

DATA_ROOT="${GINC_EXPORT_DATA_ROOT:-../data/HGDP}"
NAME="${GINC_DATA_NAME:-HGDP_chr7_50Kb_OMNI_missing.imputed}"
VCF_NAME="${NAME}.vcf.gz"

# Shared dataset knobs (forwarded into each sbatch / serial job).
CHIP="${GINC_CHIP_PATH:-../data/HGDP/HGDP_chr7_50Kb_OMNI_missing.vcf.gz}"
REF="${GINC_REF_PANEL:-../data/HGDP/ref_HGDP_chr7_50Kb_OMNI.vcf.gz}"
MAP="${GINC_GENETIC_MAP:-../data/HGDP/sub_gen_map_chr7.txt}"
WGS="${GINC_WGS_VCF:-}"
CKPT="${GINC_MLM_CKPT_DIR:-./ginc_checkpoints_hgdp}"
CHUNK="${GINC_CHUNK_SIZE:-20000}"

# Pairs to skip — space-separated "imputer/phaser". Empty = export all 9.
SKIP_PAIRS="${GINC_EXPORT_SKIP_PAIRS:-}"

# Optional: only these pairs (override full scan). Example:
#   GINC_EXPORT_ONLY_PAIRS="minimac/beagle minimac/eagle impute/shapeit"
ONLY_PAIRS="${GINC_EXPORT_ONLY_PAIRS:-}"

# serial = 1 GPU sequential (default); parallel = one job per pair.
MODE="${GINC_EXPORT_LOOP_MODE:-serial}"

# Emit-only (LOAD A1/B1+PBWT+LS). HGDP: 96G OOM’d ~95 GiB → default 128G.
# Serial wall: ~9×(10–30 min) → default 06:00:00 (override for GAsP ~03:00:00).
# Parallel per-pair wall kept via MODE=parallel + shorter TIME.
DRY="${GINC_EXPORT_LOOP_DRY:-0}"
MEM="${GINC_EXPORT_MEM:-128G}"
if [[ "${MODE}" == "parallel" ]]; then
  TIME="${GINC_EXPORT_TIME:-02:00:00}"
else
  TIME="${GINC_EXPORT_TIME:-06:00:00}"
fi
GRES="${GINC_EXPORT_GRES:-gpu:1}"

_pairs=()
if [[ -n "${ONLY_PAIRS}" ]]; then
  # shellcheck disable=SC2206
  _pairs=(${ONLY_PAIRS})
else
  for imputer in beagle minimac impute; do
    for phaser in beagle eagle shapeit; do
      _pairs+=("${imputer}/${phaser}")
    done
  done
fi

_should_skip() {
  local p="$1" s
  for s in ${SKIP_PAIRS}; do
    [[ "${p}" == "${s}" ]] && return 0
  done
  return 1
}

echo "=== Export-tool loop ROOT=${ROOT} DATA_ROOT=${DATA_ROOT} NAME=${NAME} CHUNK=${CHUNK} CKPT=${CKPT} MODE=${MODE} SKIP='${SKIP_PAIRS}' DRY=${DRY} MEM=${MEM} TIME=${TIME} ==="

# Resolve refine knobs once (same for serial job env / each parallel sbatch).
# Do NOT put comma-containing values into sbatch --export=ALL,K=V — Slurm
# splits on commas; use --export=ALL after exporting into this shell.
_sched="${GINC_REFINE_BLEND_SCHEDULE:-1}"
_blend="${GINC_REFINE_EXPORT_BLEND:-0.5}"
_mode="${GINC_REFINE_EXPORT_MODE:-blend}"
_maf_max="${GINC_REFINE_EXPORT_MAF_MAX:-0}"
_a_low="${GINC_REFINE_BLEND_ALPHA_LOW:-0.12}"
_a_mid="${GINC_REFINE_BLEND_ALPHA_MID:-0.25}"
_a_high="${GINC_REFINE_BLEND_ALPHA_HIGH_BEAGLE:-0.50}"
_a_mild="${GINC_REFINE_BLEND_ALPHA_MILD:-${GINC_REFINE_SITE_CHANGE_ALPHA_MILD:-0.12}}"
_wmaf_min="${GINC_REFINE_BLEND_WEAK_MAF_MIN:-0}"
_wmaf_max="${GINC_REFINE_BLEND_WEAK_MAF_MAX:-0}"
_wmaf_src="${GINC_REFINE_BLEND_WEAK_MAF_SOURCE:-min}"
_qexp="${GINC_REFINE_Q_EXPAND:-1}"
_qexp_b="${GINC_REFINE_Q_EXPAND_BETA:-0.20}"
_qexp_q="${GINC_REFINE_Q_EXPAND_Q_MAX:-0.12}"
_hap_qc="${GINC_HAP_QC_MASK_MODE:-tool_topk}"
_dr2_gate="${GINC_REFINE_BLEND_DR2_GATE:-0}"
_dr2_thr="${GINC_REFINE_BLEND_DR2_THRESH:-0.5}"
_dr2_frac="${GINC_REFINE_BLEND_DR2_MIN_FRAC:-0.01}"
_mismatch_thr="${GINC_REFINE_MISMATCH_THRESH:-0.02}"
_mismatch_tq="${GINC_REFINE_MISMATCH_TIGHTEN_Q:-1}"
_mismatch_qbeta="${GINC_REFINE_MISMATCH_Q_BETA:-0.12}"
_sb_cap="${GINC_REFINE_SITE_CHANGE_CAP:-0.30}"
_sb_trig="${GINC_REFINE_SITE_CHANGE_TRIGGER:-0.30}"
_sb_eps="${GINC_REFINE_SITE_CHANGE_EPS:-0.05}"
_sb_prot="${GINC_REFINE_SITE_CHANGE_PROTECT_RARE:-1}"
_sb_pmaf="${GINC_REFINE_SITE_CHANGE_PROTECT_MAF:-0.01}"
_sb_skip="${GINC_REFINE_SITE_CHANGE_SKIP_FLOOR:-1}"
_sb_preq="${GINC_REFINE_SITE_CHANGE_ALPHA_PRE_Q:-1}"
_flat_stgt="${GINC_REFINE_FLAT_S_Q_SHRINK_S_TARGET:-0.9}"
_job_c="${GINC_MLM_RUN_JOB_C:-0}"
_eval="${GINC_RUN_EVAL:-0}"

_export_shared_knobs() {
  export GINC_EXPORT_DATA_ROOT="${DATA_ROOT}"
  export GINC_DATA_NAME="${NAME}"
  export GINC_CHIP_PATH="${CHIP}"
  export GINC_REF_PANEL="${REF}"
  export GINC_GENETIC_MAP="${MAP}"
  export GINC_WGS_VCF="${WGS}"
  export GINC_MLM_CKPT_DIR="${CKPT}"
  export GINC_CHUNK_SIZE="${CHUNK}"
  export GINC_IDEAL_FULL_PANEL=1
  export GINC_MLM_SMOKE=0
  export GINC_MLM_SKIP_PRETRAIN=1
  export GINC_MLM_SKIP_FINETUNE=1
  export GINC_PBWT_CACHE_LOAD=1
  export GINC_PBWT_CACHE_SAVE=0
  export GINC_LS_HAP_CACHE_LOAD=1
  export GINC_LS_HAP_CACHE_SAVE=0
  export GINC_IDEAL_REFINE_QC_EXPORT=1
  export GINC_REFINE_BLEND_SCHEDULE="${_sched}"
  export GINC_REFINE_EXPORT_BLEND="${_blend}"
  export GINC_REFINE_EXPORT_MODE="${_mode}"
  export GINC_REFINE_EXPORT_MAF_MAX="${_maf_max}"
  export GINC_REFINE_BLEND_ALPHA_LOW="${_a_low}"
  export GINC_REFINE_BLEND_ALPHA_MID="${_a_mid}"
  export GINC_REFINE_BLEND_ALPHA_HIGH_BEAGLE="${_a_high}"
  export GINC_REFINE_BLEND_ALPHA_MILD="${_a_mild}"
  export GINC_REFINE_BLEND_WEAK_MAF_MIN="${_wmaf_min}"
  export GINC_REFINE_BLEND_WEAK_MAF_MAX="${_wmaf_max}"
  export GINC_REFINE_BLEND_WEAK_MAF_SOURCE="${_wmaf_src}"
  export GINC_REFINE_Q_EXPAND="${_qexp}"
  export GINC_REFINE_Q_EXPAND_BETA="${_qexp_b}"
  export GINC_REFINE_Q_EXPAND_Q_MAX="${_qexp_q}"
  export GINC_REFINE_BLEND_DR2_GATE="${_dr2_gate}"
  export GINC_REFINE_BLEND_DR2_THRESH="${_dr2_thr}"
  export GINC_REFINE_BLEND_DR2_MIN_FRAC="${_dr2_frac}"
  export GINC_REFINE_MISMATCH_THRESH="${_mismatch_thr}"
  export GINC_REFINE_MISMATCH_TIGHTEN_Q="${_mismatch_tq}"
  export GINC_REFINE_MISMATCH_Q_BETA="${_mismatch_qbeta}"
  export GINC_REFINE_SITE_CHANGE_CAP="${_sb_cap}"
  export GINC_REFINE_SITE_CHANGE_TRIGGER="${_sb_trig}"
  export GINC_REFINE_SITE_CHANGE_EPS="${_sb_eps}"
  export GINC_REFINE_SITE_CHANGE_PROTECT_RARE="${_sb_prot}"
  export GINC_REFINE_SITE_CHANGE_PROTECT_MAF="${_sb_pmaf}"
  export GINC_REFINE_SITE_CHANGE_SKIP_FLOOR="${_sb_skip}"
  export GINC_REFINE_SITE_CHANGE_ALPHA_PRE_Q="${_sb_preq}"
  export GINC_REFINE_FLAT_S_Q_SHRINK_S_TARGET="${_flat_stgt}"
  export GINC_HAP_QC_MASK_MODE="${_hap_qc}"
  export GINC_MLM_RUN_JOB_C="${_job_c}"
  export GINC_RUN_EVAL="${_eval}"
  export GINC_IDEAL_DATA_LOCK=0
}

_run_pairs=()
_n_skip=0
_n_miss=0
for pair in "${_pairs[@]}"; do
  if _should_skip "${pair}"; then
    echo "SKIP (done): ${pair}"
    _n_skip=$((_n_skip + 1))
    continue
  fi
  out_dir="${DATA_ROOT}/${pair}"
  vcf="${out_dir}/${VCF_NAME}"
  if [[ ! -f "${vcf}" ]]; then
    echo "MISS (no VCF): ${vcf}"
    _n_miss=$((_n_miss + 1))
    continue
  fi
  _run_pairs+=("${pair}")
done

if [[ "${#_run_pairs[@]}" -eq 0 ]]; then
  echo "=== Loop done submit=0 skip=${_n_skip} miss=${_n_miss} (nothing to run) ==="
  exit 0
fi

if [[ "${DRY}" == "1" ]]; then
  echo "DRY: would run MODE=${MODE} pairs=${_run_pairs[*]}"
  echo "=== Loop done submit=${#_run_pairs[@]} skip=${_n_skip} miss=${_n_miss} DRY=1 ==="
  exit 0
fi

_export_shared_knobs

if [[ "${MODE}" == "parallel" ]]; then
  _n_ok=0
  for pair in "${_run_pairs[@]}"; do
    out_dir="${DATA_ROOT}/${pair}"
    vcf="${out_dir}/${VCF_NAME}"
    imputer="${pair%%/*}"
    phaser="${pair##*/}"
    case "${imputer}" in
      minimac) tool=minimac ;;
      impute) tool=impute ;;
      beagle) tool=beagle ;;
      *) tool=auto ;;
    esac
    export GINC_DATA_PATH="${out_dir}/"
    export BEAGLE_IMPUTED_VCF="${vcf}"
    export GINC_IMPUTE_VCF="${vcf}"
    export GINC_IMPUTE_TOOL="${tool}"
    export GINC_EXPORT_PHASER="${phaser}"
    export GINC_EXPORT_IMPUTER="${imputer}"
    sbatch --export=ALL --mem="${MEM}" --time="${TIME}" --gres="${GRES}" \
      -J "GINC_Exp_${imputer}_${phaser}" \
      "${ROOT}/job_submit_ideal_export_tool.sh"
    _n_ok=$((_n_ok + 1))
  done
  echo "=== Loop done MODE=parallel submit=${_n_ok} skip=${_n_skip} miss=${_n_miss} ==="
  exit 0
fi

# serial (default): one GPU job walks all pairs.
export GINC_EXPORT_PAIR_LIST="${_run_pairs[*]}"
echo "SERIAL pairs (${#_run_pairs[@]}): ${GINC_EXPORT_PAIR_LIST}"
sbatch --export=ALL --mem="${MEM}" --time="${TIME}" --gres="${GRES}" \
  -J "GINC_Exp_export_serial" \
  "${ROOT}/job_submit_ideal_export_serial.sh"
echo "=== Loop done MODE=serial submit=1 pairs=${#_run_pairs[@]} skip=${_n_skip} miss=${_n_miss} MEM=${MEM} TIME=${TIME} ==="
