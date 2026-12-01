#!/bin/bash
#SBATCH --account=def-miktiger
#SBATCH -J hybrid_eval
#SBATCH -o /home/nhanta/links/projects/def-miktiger/nhanta/GINC/logs/paper_boost60/hybrid_eval_%j.out
#SBATCH -e /home/nhanta/links/projects/def-miktiger/nhanta/GINC/logs/paper_boost60/hybrid_eval_%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --ntasks=1
set -euo pipefail
ROOT="/home/nhanta/links/projects/def-miktiger/nhanta/GINC_clean"
CELL="${CELL:?set CELL}"; ARM="${ARM:?set ARM}"
case "${CELL}" in
  exp_b_beagle_beagle) NAME=HGDP_chr7_50Kb_OMNI_missing.imputed; WGS=data/HGDP/HGDP_chr7_50Kb.vcf.gz; CH=chr7; WIN=chr7:101548413-105629677 ;;
  exp_c_impute_beagle) NAME=GAsP_chr19_10kb_omni_filled_tags.imputed; WGS=data/GAsP_chr19/GAsP_chr19_10kb.vcf.gz; CH=chr19; WIN=chr19:240677-1432169 ;;
esac
G="${ROOT}/results/paper_boost60/hybrid_emit/${CELL}/${ARM}/data/ginc"
[[ -f "${G}/${NAME}.imputed.vcf.gz" ]] || { echo "ERROR: missing shadow VCF" >&2; exit 2; }
module purge; module load StdEnv/2023 python/3.10 bcftools
source "${GINC_VENV:-/home/nhanta/links/projects/def-miktiger/nhanta/ginc_env/bin/activate}"
export GINC_BENCH_DEVICE=numpy GINC_BENCH_METRIC_BASIS=dosage GINC_EVAL_BP_WINDOWS="${WIN}"
cd "${ROOT}/src"
bash evaluation.sh -wgs_vcf "${ROOT}/${WGS}" -ginc_dir "${G}" -data_name "${NAME}" -chromosome "${CH}"
python "${ROOT}/src/paper_boost60/summarize_hybrid.py"
