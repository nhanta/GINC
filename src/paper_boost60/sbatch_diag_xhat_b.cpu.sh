#!/bin/bash
#SBATCH --account=def-miktiger
#SBATCH -J diag_xhat_b
#SBATCH -o /home/nhanta/links/projects/def-miktiger/nhanta/GINC/logs/paper_boost60/diag_xhat_b_%j.out
#SBATCH -e /home/nhanta/links/projects/def-miktiger/nhanta/GINC/logs/paper_boost60/diag_xhat_b_%j.err
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
# Exp B (3 blocks): assemble the per-block X-hat dumps of ARM, then score them
# against WGS truth with diagnose_xhat.py. X-hat does not depend on sigma.
set -euo pipefail
ROOT="/home/nhanta/links/projects/def-miktiger/nhanta/GINC"
module purge; module load StdEnv/2023 python/3.10 bcftools
source "${GINC_VENV:-/home/nhanta/links/projects/def-miktiger/nhanta/ginc_env/bin/activate}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "${ROOT}"
B=results/paper_boost60/hybrid_emit/exp_b_beagle_beagle
ARM="${ARM:-a2_s035_newA}"
NAME=HGDP_chr7_50Kb_OMNI_missing.imputed
SUF=.vcf.gz_per_variant_results.txt
# Blocks of Exp B (chunk 20000, buffer 20000, D=52926), from the hybrid log:
#   block 0     load [0,40000)      core [0,20000)
#   block 20000 load [0,52926)      core [20000,40000)
#   block 40000 load [20000,52926)  core [40000,52926)
python src/paper_boost60/diagnose_xhat_blocks.py \
  --block "${B}/${ARM}/xhat_D40000.pt:0:0:20000" \
  --block "${B}/${ARM}/xhat_D52926.pt:0:20000:40000" \
  --block "${B}/${ARM}/xhat_D32926.pt:20000:40000:52926" \
  --n-sites 52926 --out "${B}/${ARM}/xhat_full.pt"
python src/paper_boost60/diagnose_xhat.py \
  --xhat "${B}/${ARM}/xhat_full.pt" \
  --masked data/HGDP/HGDP_chr7_50Kb_OMNI_missing.vcf.gz \
  --wgs data/HGDP/HGDP_chr7_50Kb.vcf.gz \
  --variants "${B}/a1_ls_chip/data/ginc/${NAME}.imputed${SUF}" \
  --tool-variants "data/HGDP/beagle/beagle/${NAME}${SUF}" \
  --out "${B}/${ARM}/xhat_diagnosis.tsv"
# The per-block dumps are no longer needed once the full matrix exists.
rm -f "${B}/${ARM}"/xhat_D*.pt
