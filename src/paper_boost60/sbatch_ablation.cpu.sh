#!/bin/bash
#SBATCH --account=def-miktiger
#SBATCH -J boost60_ablation
#SBATCH -o /home/nhanta/links/projects/def-miktiger/nhanta/GINC/logs/paper_boost60/ablation_%j.out
#SBATCH -e /home/nhanta/links/projects/def-miktiger/nhanta/GINC/logs/paper_boost60/ablation_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --ntasks=1
# CPU-only offline reblend + Job C (no GPU; short wall for rorqual PD).
# Submit:
#   CELL=exp_c_impute_beagle ALPHA_DST=0.0 sbatch --export=ALL src/paper_boost60/sbatch_ablation.cpu.sh
#   CELL=exp_b_beagle_beagle ALPHA_DST=0.0 sbatch --export=ALL src/paper_boost60/sbatch_ablation.cpu.sh
#   CELL=exp_c_impute_beagle ALPHA_DST=0.25 sbatch --export=ALL ...
set -euo pipefail
ROOT="/home/nhanta/links/projects/def-miktiger/nhanta/GINC"
module load StdEnv/2023 gcc/12.3 bcftools 2>/dev/null || true
# Prefer project venv if present
if [[ -f /home/nhanta/links/projects/def-miktiger/nhanta/ginc_env/bin/activate ]]; then
  # shellcheck disable=SC1091
  source /home/nhanta/links/projects/def-miktiger/nhanta/ginc_env/bin/activate
fi
export CELL="${CELL:?}"
export ALPHA_DST="${ALPHA_DST:?}"
export ALPHA_SRC="${ALPHA_SRC:-}"
bash "${ROOT}/src/paper_boost60/run_ablation_reblend_job_c.sh"
