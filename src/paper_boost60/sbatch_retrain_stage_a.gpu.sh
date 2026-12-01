#!/bin/bash
#SBATCH --account=def-miktiger
#SBATCH -J stageA_retrain
#SBATCH -o /home/nhanta/links/projects/def-miktiger/nhanta/GINC/logs/paper_boost60/stageA_%x_%j.out
#SBATCH -e /home/nhanta/links/projects/def-miktiger/nhanta/GINC/logs/paper_boost60/stageA_%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
# Retrain Stage A with true epochs on one cell's panel, then probe old vs new ckpt.
# Writes only to results/paper_boost60/stage_a_retrain/<CELL>[_<LOCUS_MODE>]/.
#   sbatch --export=ALL,CELL=exp_c_impute_beagle,LOCUS_MODE=embed_af src/paper_boost60/sbatch_retrain_stage_a.gpu.sh
#   sbatch --export=ALL,CELL=exp_b_beagle_beagle,BLOCK=20000,LOCUS_MODE=embed_af ...
# LOCUS_MODE: off (window position only) | embed | af | embed_af (see LocusAlleleMLM).
# BLOCK is the core start (ckpt key). The model sees the block's load window,
# as in the pipeline (main.py chunk_load_window, buffer = chunk size).
set -euo pipefail
ROOT="/home/nhanta/links/projects/def-miktiger/nhanta/GINC"
CELL="${CELL:?set CELL}"
BLOCK="${BLOCK:-0}"
case "${CELL}" in
  exp_c_impute_beagle)
    HAP=data/GAsP_chr19/impute/beagle/ref_panel.hap
    MASKED=data/GAsP_chr19/GAsP_chr19_10kb_omni_filled_tags_masked.vcf.gz
    OLD=src/ginc_checkpoints/mlm_pretrain_block_0.pt
    # 1030 / 24267 chip sites visible.
    EVAL_FRACS=0.955,0.9
    case "${BLOCK}" in 0) LO=0; HI=24267 ;; *) echo "ERROR: bad BLOCK ${BLOCK}" >&2; exit 2 ;; esac ;;
  exp_b_beagle_beagle)
    HAP=data/HGDP/beagle/beagle/ref_panel.hap
    MASKED=data/HGDP/HGDP_chr7_50Kb_OMNI_missing.vcf.gz
    OLD=src/ginc_checkpoints_hgdp/mlm_pretrain_block_${BLOCK}.pt
    # 2655 / 52926 chip sites visible.
    EVAL_FRACS=0.95,0.9
    # Load windows from hybrid_hy_a_a1_ls_chip_25386266.out (chunk 20000).
    case "${BLOCK}" in
      0)     LO=0;     HI=40000 ;;
      20000) LO=0;     HI=52926 ;;
      40000) LO=20000; HI=52926 ;;
      *) echo "ERROR: bad BLOCK ${BLOCK}" >&2; exit 2 ;;
    esac ;;
  *) echo "ERROR: unknown CELL ${CELL}" >&2; exit 2 ;;
esac
LOCUS_MODE="${LOCUS_MODE:-off}"
case "${LOCUS_MODE}" in
  off) MODE_SUFFIX="" ;;
  embed|af|embed_af) MODE_SUFFIX="_${LOCUS_MODE}" ;;
  *) echo "ERROR: unknown LOCUS_MODE ${LOCUS_MODE}" >&2; exit 2 ;;
esac
OUT="results/paper_boost60/stage_a_retrain/${CELL}${MODE_SUFFIX}${OUT_SUFFIX:-}"
if [ -e "${OUT}/mlm_pretrain_block_${BLOCK}.pt" ]; then
  echo "ERROR: ${OUT}/mlm_pretrain_block_${BLOCK}.pt exists; set OUT_SUFFIX" >&2; exit 2
fi
module purge; module load StdEnv/2023 python/3.10 bcftools
source "${GINC_VENV:-/home/nhanta/links/projects/def-miktiger/nhanta/ginc_env/bin/activate}"
for v in $(compgen -e | grep '^GINC_'); do unset "$v"; done
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
# Same encoder and masking as production Stage A; true epochs; unweighted CE.
export GINC_MLM_MASK_SCHEME=m2 GINC_MLM_MASK_FRAC=0.9 GINC_MLM_SEQ_LEN=256 GINC_MLM_STRIDE=128
export GINC_MLM_D_MODEL=256 GINC_MLM_NHEAD=8 GINC_MLM_LAYERS=4 GINC_MLM_FFN=1024 GINC_MLM_DROPOUT=0.1
export GINC_MLM_REF_HOLDOUT_FRAC=0.1
export GINC_MLM_LOCUS_MODE="${LOCUS_MODE}"
export GINC_MLM_PRETRAIN_FULL_EPOCHS="${FULL_EPOCHS:-60}" GINC_MLM_PRETRAIN_BATCH=128
export GINC_MLM_PRETRAIN_PATIENCE=4 GINC_MLM_PRETRAIN_EVAL_WINDOWS=48
# First fraction picks the best epoch: the cell's chip mask density.
export GINC_MLM_PRETRAIN_EVAL_MASK_FRACS="${EVAL_FRACS}"
export GINC_MLM_LR=3e-4 GINC_MLM_GAP_LOSS_POW=0 GINC_MLM_RARE_LOSS_POW=0
cd "${ROOT}"
mkdir -p logs/paper_boost60 "${OUT}"
git -C "${ROOT}" log -1 --format='commit %h %s'
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "$(date -Is) JOB=${SLURM_JOB_ID:-local} CELL=${CELL} BLOCK=${BLOCK} LOAD=[${LO},${HI}) LOCUS_MODE=${LOCUS_MODE}" >> "${OUT}/JOB_IDS.txt"
case "${SMOKE_ARGS:-}" in
  *--max-sites*) RANGE_ARGS="--ld-start ${BLOCK}" ;;
  *) RANGE_ARGS="--site-lo ${LO} --site-hi ${HI} --ld-start ${BLOCK}" ;;
esac
python src/paper_boost60/retrain_stage_a.py --hap "${HAP}" --out-dir "${OUT}" ${RANGE_ARGS} ${SMOKE_ARGS:-}
# Probe needs the full panel (locus count must match), so skip it on --max-sites smokes.
case "${SMOKE_ARGS:-}" in
  *--max-sites*) echo "probe skipped (max-sites smoke)" ;;
  *) python src/paper_boost60/probe_stage_a.py --hap "${HAP}" --masked "${MASKED}" \
       --site-lo "${LO}" --site-hi "${HI}"        --ckpt "${OLD}" --ckpt "${OUT}/mlm_pretrain_block_${BLOCK}.pt" ;;
esac
