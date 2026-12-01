#!/bin/bash
# One GPU: softblend-emit all pairs in GINC_EXPORT_PAIR_LIST sequentially.
# Submitted by submit_ideal_export_tool_loop.sh (MODE=serial, default).
#
# Wall estimate (~10–30 min/pair): GAsP/MHC ~9×15–20 min → ~3h; HGDP ~9×30 min → ~5–6h.
# Override: GINC_EXPORT_MEM / GINC_EXPORT_TIME on the sbatch line from the loop.
#
#SBATCH --account=def-miktiger
#SBATCH -J GINC_Exp_export_serial
#SBATCH -o logs/ginc_ideal_export_serial_%j.out
#SBATCH -e logs/ginc_ideal_export_serial_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#
set -euo pipefail
export PYTHONUNBUFFERED=1

if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/job_submit_ideal_export_tool.sh" ]]; then
  ROOT="${SLURM_SUBMIT_DIR}"
elif [[ -n "${GINC_SRC:-}" && -f "${GINC_SRC}/job_submit_ideal_export_tool.sh" ]]; then
  ROOT="${GINC_SRC}"
else
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
cd "${ROOT}"
mkdir -p logs

DATA_ROOT="${GINC_EXPORT_DATA_ROOT:-../data/HGDP}"
NAME="${GINC_DATA_NAME:-HGDP_chr7_50Kb_OMNI_missing.imputed}"
VCF_NAME="${NAME}.vcf.gz"
PAIR_LIST="${GINC_EXPORT_PAIR_LIST:-}"

if [[ -z "${PAIR_LIST}" ]]; then
  echo "ERROR: GINC_EXPORT_PAIR_LIST empty (loop should set beagle/beagle …)" >&2
  exit 2
fi

echo "=== Serial export ROOT=${ROOT} DATA_ROOT=${DATA_ROOT} NAME=${NAME} ==="
echo "=== pairs: ${PAIR_LIST} ==="
echo "=== job=${SLURM_JOB_ID:-local} host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset} ==="

_n_ok=0
_n_fail=0
_failed=()
# shellcheck disable=SC2086
for pair in ${PAIR_LIST}; do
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

  if [[ ! -f "${vcf}" ]]; then
    echo "=== SKIP miss VCF: ${vcf} ===" >&2
    _n_fail=$((_n_fail + 1))
    _failed+=("${pair}:miss_vcf")
    continue
  fi

  echo ""
  echo "========== SERIAL pair=${pair} tool=${tool} =========="
  export GINC_DATA_PATH="${out_dir}/"
  export GINC_EXPORT_DATA_ROOT="${DATA_ROOT}"
  export GINC_DATA_NAME="${NAME}"
  export BEAGLE_IMPUTED_VCF="${vcf}"
  export GINC_IMPUTE_VCF="${vcf}"
  export GINC_IMPUTE_TOOL="${tool}"
  export GINC_EXPORT_PHASER="${phaser}"
  export GINC_EXPORT_IMPUTER="${imputer}"
  # Nested bash: #SBATCH lines in export_tool are comments (not re-submitted).
  set +e
  bash "${ROOT}/job_submit_ideal_export_tool.sh"
  _rc=$?
  set -e
  if [[ "${_rc}" -eq 0 ]]; then
    echo "========== OK pair=${pair} =========="
    _n_ok=$((_n_ok + 1))
  else
    echo "========== FAIL pair=${pair} rc=${_rc} ==========" >&2
    _n_fail=$((_n_fail + 1))
    _failed+=("${pair}:rc=${_rc}")
  fi
done

echo ""
echo "=== Serial export done ok=${_n_ok} fail=${_n_fail} failed='${_failed[*]:-}' ==="
if [[ "${_n_fail}" -gt 0 ]]; then
  exit 1
fi
exit 0
