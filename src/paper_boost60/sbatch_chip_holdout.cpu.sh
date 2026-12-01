#!/bin/bash
#SBATCH --account=def-miktiger
#SBATCH -J chip_holdout
#SBATCH -o /home/nhanta/links/projects/def-miktiger/nhanta/GINC/logs/paper_boost60/chip_holdout_%j.out
#SBATCH -e /home/nhanta/links/projects/def-miktiger/nhanta/GINC/logs/paper_boost60/chip_holdout_%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
# Score the production Prefer-DS decode caches on the 20% held-out typed loci
# of Experiments A-D (no WGS truth used). Read-only on the caches and chips.
set -euo pipefail
ROOT="/home/nhanta/links/projects/def-miktiger/nhanta/GINC"
module purge; module load StdEnv/2023 python/3.10
source "${GINC_VENV:-/home/nhanta/links/projects/def-miktiger/nhanta/ginc_env/bin/activate}"
export OMP_NUM_THREADS=4
cd "${ROOT}"
S=src/paper_boost60/eval_chip_holdout.py
O=results/paper_boost60/chip_holdout
C=src
# EXPECT_VAL = held-out cell count printed by each production train log.
python $S --label exp_a --chip data/1KGP/beagle/beagle/chip_data.hap \
  --block $C/ginc_checkpoints_1kgp_mhc/ls_hap_ginc_block_0.pt:0:0:25320:1359672 --out $O/exp_a.tsv
python $S --label exp_b --chip data/HGDP/beagle/beagle/chip_data.hap \
  --block $C/ginc_checkpoints_hgdp/ls_hap_ginc_block_0.pt:0:0:20000:1367574 \
  --block $C/ginc_checkpoints_hgdp/ls_hap_ginc_block_20000.pt:0:20000:40000:1746728 \
  --block $C/ginc_checkpoints_hgdp/ls_hap_ginc_block_40000.pt:20000:40000:52926:1191656 --out $O/exp_b.tsv
python $S --label exp_c --chip data/GAsP_chr19/beagle/beagle/chip_data.hap \
  --block $C/ginc_checkpoints/ls_hap_ginc_block_0.pt:0:0:24267:478968 --out $O/exp_c.tsv
python $S --label exp_d --chip data/GAsP/beagle/beagle/chip_data.hap \
  --block $C/ginc_checkpoints_gasp20/ls_hap_ginc_block_0.pt:0:0:12006:411618 --out $O/exp_d.tsv
