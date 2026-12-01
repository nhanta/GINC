#!/bin/bash
#SBATCH --account=def-miktiger
#SBATCH -J lean_beagle_bb
#SBATCH -o /home/nhanta/links/projects/def-miktiger/nhanta/GINC/logs/paper_boost60/classical_bb_%j.out
#SBATCH -e /home/nhanta/links/projects/def-miktiger/nhanta/GINC/logs/paper_boost60/classical_bb_%j.err
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
# Lean classical Beagle×Beagle timing → results/paper_boost60/runtime/ only.
set -euo pipefail
ROOT="/home/nhanta/links/projects/def-miktiger/nhanta/GINC"
mkdir -p "${ROOT}/logs/paper_boost60" "${ROOT}/results/paper_boost60/runtime"
export NTHREADS="${SLURM_CPUS_PER_TASK:-16}"
bash "${ROOT}/src/paper_boost60/run_classical_beagle_bb.sh"
