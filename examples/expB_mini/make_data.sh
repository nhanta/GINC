#!/bin/bash
# How examples/expB_mini/data was cut from the Experiment B inputs. Kept for
# provenance; it needs the full Experiment B files, which are not in the repo.
#   FULL=<dir with the Experiment B files> bash make_data.sh
# Experiment B: gnomAD v3.1.2 HGDP+1KG targets (1KGP duplicates removed),
# 1KGP Phase 3 panel, Omni2.5-8 chip, Beagle 5.5 phasing and imputation.
set -euo pipefail
FULL="${FULL:?set FULL to the directory holding the Experiment B files}"
OUT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/data"
REGION="chr7:101548413-101948412"   # first 400 kb of the 4.1 Mb Experiment B window
N_TARGET=100                        # first 100 target samples
mkdir -p "${OUT}"

CHIP="${FULL}/HGDP_chr7_50Kb_OMNI_missing.vcf.gz"            # target, panel sites, untyped set to missing
REF="${FULL}/ref_HGDP_chr7_50Kb_OMNI.vcf.gz"                 # 1KGP panel on the same sites
TOOL="${FULL}/beagle/beagle/HGDP_chr7_50Kb_OMNI_missing.imputed.vcf.gz"  # Beagle/Beagle callset
WGS="${FULL}/HGDP_chr7_50Kb.vcf.gz"                          # unmasked truth
MAP="${FULL}/sub_gen_map_chr7.txt"                           # chr pos cM rate, on panel sites

bcftools query -l "${CHIP}" | awk -v n="${N_TARGET}" 'NR<=n' > "${OUT}/targets.txt"
cut_vcf() {  # in out [samples]
  if [[ -n "${3:-}" ]]; then
    bcftools view -r "${REGION}" -S "$3" -Oz -o "$2" "$1"
  else
    bcftools view -r "${REGION}" -Oz -o "$2" "$1"
  fi
  bcftools index -t -f "$2"
}
cut_vcf "${CHIP}" "${OUT}/chip.vcf.gz" "${OUT}/targets.txt"
cut_vcf "${REF}"  "${OUT}/panel.vcf.gz"
cut_vcf "${TOOL}" "${OUT}/HGDP_chr7_mini.imputed.vcf.gz" "${OUT}/targets.txt"
cut_vcf "${WGS}"  "${OUT}/wgs_truth.vcf.gz" "${OUT}/targets.txt"
lo=${REGION#*:}; lo=${lo%-*}; hi=${REGION##*-}
awk -v lo="${lo}" -v hi="${hi}" '$2>=lo && $2<=hi' "${MAP}" > "${OUT}/genetic_map.txt"

for f in chip panel HGDP_chr7_mini.imputed wgs_truth; do
  printf '%-28s %6s sites  %4s samples\n' "$f" "$(bcftools view -H "${OUT}/$f.vcf.gz" | wc -l)" "$(bcftools query -l "${OUT}/$f.vcf.gz" | wc -l)"
done
echo "genetic_map.txt $(wc -l < "${OUT}/genetic_map.txt") rows"
