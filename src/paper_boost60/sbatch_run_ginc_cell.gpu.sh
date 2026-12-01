#!/bin/bash
#SBATCH --account=def-miktiger
#SBATCH -J rg_cell
#SBATCH -o /home/nhanta/links/projects/def-miktiger/nhanta/GINC/logs/paper_boost60/rgcell_%x_%j.out
#SBATCH -e /home/nhanta/links/projects/def-miktiger/nhanta/GINC/logs/paper_boost60/rgcell_%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
# Reviewer-path check: src/run_ginc.sh on the full inputs of one paper callset,
# from the cleaned tree, then the VCF body md5 against the production export.
#   sbatch --mem=.. --time=.. --export=ALL,CELL=a_beagle_beagle src/paper_boost60/sbatch_run_ginc_cell.gpu.sh
set -euo pipefail
G=/home/nhanta/links/projects/def-miktiger/nhanta/GINC
C=${G}_clean
CELL="${CELL:?set CELL}"
case "${CELL}" in
  a_beagle_beagle)
    ROOTD=$G/data/1KGP/output_MHC/imputing; PAIR=beagle/beagle; NAME=1KGP_MHC_omni.imputed
    CHIP=$G/data/1KGP/1KGP_MHC_omni_masked.vcf.gz; PANEL=$G/data/1KGP/sub_reference_panel.vcf.gz
    MAP=$G/data/1KGP/sub_gen_map_chr6_MHC_omni.txt; CHUNK=26000; BLOCKS=1 ;;
  b_beagle_beagle)
    ROOTD=$G/data/HGDP; PAIR=beagle/beagle; NAME=HGDP_chr7_50Kb_OMNI_missing.imputed
    CHIP=$G/data/HGDP/HGDP_chr7_50Kb_OMNI_missing.vcf.gz; PANEL=$G/data/HGDP/ref_HGDP_chr7_50Kb_OMNI.vcf.gz
    MAP=$G/data/HGDP/sub_gen_map_chr7.txt; CHUNK=20000; BLOCKS=3 ;;
  c_impute_beagle)
    ROOTD=$G/data/GAsP_chr19; PAIR=impute/beagle; NAME=GAsP_chr19_10kb_omni_filled_tags.imputed
    CHIP=$G/data/GAsP_chr19/GAsP_chr19_10kb_omni_filled_tags_masked.vcf.gz; PANEL=$G/data/GAsP_chr19/Ref_GAsP_chr19_10kb_omni_filled_tags.vcf.gz
    MAP=$G/data/GAsP_chr19/GAsP_gen_map_chr19_10kb_omni.txt; CHUNK=25000; BLOCKS=1 ;;
  d_impute_beagle|d_beagle_beagle_save|d_impute_eagle_from)
    ROOTD=$G/data/GAsP/output_omni/imputing; PAIR=impute/beagle; NAME=GAsP_chr20_20kb_omni_filled_tags.imputed
    CHIP=$G/data/GAsP/GAsP_chr20_20kb_omni_filled_tags_masked.vcf.gz; PANEL=$G/data/GAsP/Ref_GAsP_chr20_20kb_omni_filled_tags.vcf.gz
    MAP=$G/data/GAsP/GAsP_gen_map_chr20_20kb_omni.txt; CHUNK=20000; BLOCKS=1 ;;
  *) echo "ERROR: unknown CELL ${CELL}" >&2; exit 2 ;;
esac
# Two-step protocol check on Experiment D: decode on Beagle/Beagle and save it,
# then export IMPUTE5/Eagle from that saved decode.
case "${CELL}" in
  d_beagle_beagle_save) PAIR=beagle/beagle; export SAVE_DECODE=1 ;;
  d_impute_eagle_from)  PAIR=impute/eagle;  export DECODE_FROM=$C/results/paper_boost60/run_ginc_check/d_beagle_beagle_save ;;
esac
module load StdEnv/2023 python/3.10 bcftools >/dev/null 2>&1 || true
source /lustre09/project/6005082/nhanta/ginc_env/bin/activate
OUT=$C/results/paper_boost60/run_ginc_check/${CELL}
echo "$(date -Is) JOB=${SLURM_JOB_ID:-local} CELL=${CELL}" >> $C/results/paper_boost60/run_ginc_check/JOB_IDS.txt
CHIP=$CHIP PANEL=$PANEL TOOL_VCF=$ROOTD/$PAIR/$NAME.vcf.gz MAP=$MAP \
IMPUTER=${PAIR%%/*} PHASER=${PAIR##*/} CHUNK=$CHUNK BLOCKS=$BLOCKS NAME=$NAME OUT=$OUT \
  bash $C/src/run_ginc.sh
new=$(zcat $OUT/data/ginc/$NAME.imputed.vcf.gz | grep -v '^#' | md5sum | cut -c1-32)
prod=$(zcat $ROOTD/$PAIR/ginc/$NAME.imputed.vcf.gz | grep -v '^#' | md5sum | cut -c1-32)
echo "CELL=${CELL} new=${new} production=${prod} $([[ $new == $prod ]] && echo IDENTICAL || echo DIFFERENT)" | tee $OUT/md5_vs_production.txt
