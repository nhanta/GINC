#!/bin/bash
#SBATCH --account=def-miktiger
#SBATCH -J diag_xhat
#SBATCH -o /home/nhanta/links/projects/def-miktiger/nhanta/GINC/logs/paper_boost60/diag_xhat_%j.out
#SBATCH -e /home/nhanta/links/projects/def-miktiger/nhanta/GINC/logs/paper_boost60/diag_xhat_%j.err
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
# Exp C only; reads the X-hat saved by ARM (default a2_sigma0707).
set -euo pipefail
ROOT="/home/nhanta/links/projects/def-miktiger/nhanta/GINC"
module purge; module load StdEnv/2023 python/3.10 bcftools
source "${GINC_VENV:-/home/nhanta/links/projects/def-miktiger/nhanta/ginc_env/bin/activate}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "${ROOT}"
B=results/paper_boost60/hybrid_emit/exp_c_impute_beagle
ARM="${ARM:-a2_sigma0707}"
NAME=GAsP_chr19_10kb_omni_filled_tags.imputed
SUF=.vcf.gz_per_variant_results.txt
python src/paper_boost60/diagnose_xhat.py \
  --xhat "${B}/${ARM}/xhat_block0.pt" \
  --masked data/GAsP_chr19/GAsP_chr19_10kb_omni_filled_tags_masked.vcf.gz \
  --wgs data/GAsP_chr19/GAsP_chr19_10kb.vcf.gz \
  --variants "${B}/a1_fulld/data/ginc/${NAME}.imputed${SUF}" \
  --tool-variants "data/GAsP_chr19/impute/beagle/${NAME}${SUF}" \
  --out "${B}/${ARM}/xhat_diagnosis.tsv"
