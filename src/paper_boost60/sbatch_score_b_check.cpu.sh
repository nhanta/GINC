#!/bin/bash
#SBATCH --account=def-miktiger
#SBATCH -J rg_bscore
#SBATCH -o /home/nhanta/links/projects/def-miktiger/nhanta/GINC/logs/paper_boost60/rg_bscore_%j.out
#SBATCH -e /home/nhanta/links/projects/def-miktiger/nhanta/GINC/logs/paper_boost60/rg_bscore_%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:45:00
set -euo pipefail
G=/home/nhanta/links/projects/def-miktiger/nhanta/GINC
C=${G}_clean
NAME=HGDP_chr7_50Kb_OMNI_missing.imputed
D=$C/results/paper_boost60/run_ginc_check/b_beagle_beagle/data/ginc
module load StdEnv/2023 python/3.10 bcftools >/dev/null 2>&1 || true
source /lustre09/project/6005082/nhanta/ginc_env/bin/activate
export GINC_BENCH_DEVICE=numpy GINC_BENCH_METRIC_BASIS=dosage GINC_EVAL_BP_WINDOWS=chr7:101548413-105629677
cd $C/src
bash evaluation.sh -wgs_vcf $G/data/HGDP/HGDP_chr7_50Kb.vcf.gz -ginc_vcf $D/$NAME.imputed.vcf.gz
BASE=$G/data/HGDP/beagle/beagle/$NAME.vcf.gz_per_variant_results.txt
echo "== check: summarize.py on the earlier a0_nomlm run (expect +6.331/+7.236/+4.832)"
python $C/examples/expB_mini/summarize.py $BASE $G/results/paper_boost60/hybrid_emit/exp_b_beagle_beagle/a0_nomlm/data/ginc/$NAME.imputed.vcf.gz_per_variant_results.txt
echo "== check: summarize.py on the production export"
python $C/examples/expB_mini/summarize.py $BASE $G/data/HGDP/beagle/beagle/ginc/$NAME.imputed.vcf.gz_per_variant_results.txt || true
echo "== new run_ginc.sh output"
python $C/examples/expB_mini/summarize.py $BASE $D/$NAME.imputed.vcf.gz_per_variant_results.txt | tee $C/results/paper_boost60/run_ginc_check/b_beagle_beagle/summary.txt
