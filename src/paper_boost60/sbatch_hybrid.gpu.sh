#!/bin/bash
#SBATCH --account=def-miktiger
#SBATCH -J hybrid_emit
#SBATCH -o /home/nhanta/links/projects/def-miktiger/nhanta/GINC/logs/paper_boost60/hybrid_%x_%j.out
#SBATCH -e /home/nhanta/links/projects/def-miktiger/nhanta/GINC/logs/paper_boost60/hybrid_%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
# sbatch --export=ALL,CELL=...,ARM=... src/paper_boost60/sbatch_hybrid.gpu.sh
set -euo pipefail
# Cleanup worktree: code from GINC_clean; data, checkpoints and the retrained
# MLM reach it through symlinks to the main tree. Shadow output stays here.
ROOT="/home/nhanta/links/projects/def-miktiger/nhanta/GINC_clean"
CELL="${CELL:?set CELL}"; ARM="${ARM:?set ARM}"
export CELL ARM
# COV=1: line coverage of main.py into <shadow>/coverage (see ginc.sh).
if [[ "${COV:-0}" == 1 ]]; then
  export COV_DIR="${ROOT}/results/paper_boost60/hybrid_emit/${CELL}/${ARM}/coverage"
  mkdir -p "${COV_DIR}"
  export GINC_COVERAGE_RC="${ROOT}/covhook/coveragerc" GINC_COVERAGE_LIB="${ROOT}/.covlib"
fi
mkdir -p "${ROOT}/logs/paper_boost60"
bash "${ROOT}/src/paper_boost60/prepare_hybrid_shadow.sh"
ENV_FILE="${ROOT}/results/paper_boost60/hybrid_emit/${CELL}/${ARM}/run.env"
set -a; source "${ENV_FILE}"; set +a
case "${GINC_DATA_PATH}" in
  *hybrid_emit*) ;;
  *) echo "ERROR: data path outside shadow: ${GINC_DATA_PATH}" >&2; exit 2 ;;
esac
if ls "${ROOT}/results/paper_boost60/hybrid_emit/${CELL}/${ARM}/checkpoints"/ls_hap_* >/dev/null 2>&1; then
  echo "WARNING: ls_hap present in shadow; cache load stays off" >&2
fi
export GINC_IDEAL_ENV_FILE="${ENV_FILE}"
echo "$(date -Is) JOB=${SLURM_JOB_ID:-local} CELL=${CELL} ARM=${ARM}" >> "${ROOT}/results/paper_boost60/hybrid_emit/JOB_IDS.txt"
cd "${ROOT}/src"
if [[ "${ARM}" == a0_nomlm* ]]; then
  export PYTHONUNBUFFERED=1
  bash "${ROOT}/src/job_submit_ideal_train.sh" 2>&1 \
    | awk '{ print strftime("[%Y-%m-%d %H:%M:%S]"), $0; fflush() }'
else
  bash "${ROOT}/src/job_submit_ideal_train.sh"
fi
