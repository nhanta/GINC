# `src/preprocessing`

Build chip-masked targets, matching reference panels, and genetic maps for 1KGP / HGDP / GAsP / HLA / QTRG experiments.

Legacy command dump (same recipes, older absolute paths): [`../tutors/README.md`](../tutors/README.md).

## Overview

Standard pipeline (per cohort / window):

```text
WGS or phased VCF
  → region extract / QC
  → chip conversion (OMNI) or random / AF-stratified missingness
  → extract matching ref panel sites
  → fill / interpolate genetic map (cM)
  → (optional) fill-tags AC,AN,AF
  → evaluate vs WGS (optional)
```

## Prerequisites

On Alliance (Rorqual / Narval), load tools **before** any preprocessing recipe (`extract_and_mask`, `chip_conversion`, region extracts, etc.):

```bash
module purge
module load StdEnv/2023
module load bcftools          # brings tabix / htslib helpers used by the scripts
# chip_conversion.sh also needs LiftOver on PATH, e.g.:
#   module spider liftOver    # or:
#   conda install bioconda::ucsc-liftover
which bcftools tabix          # sanity check
```

Interactive / login node is fine for short MHC masks; use `salloc` if the VCF is large. Same modules appear in [`../job_submit.sh`](../job_submit.sh).

```bash
export DATA_ROOT="${DATA_ROOT:-../../data}"
export REF_PANEL="${REF_PANEL:?1KGP (or other) panel VCF or directory}"
export REF_GENOME="${REF_GENOME:?hg38 FASTA for liftOver / target_preprocessing}"
```

Run scripts from `src/` so paths like `preprocessing/….sh` resolve, or `cd` into this directory and adjust prefixes.

## Script catalog

| Script | Role |
|--------|------|
| `split_data.sh` | Split panel into ref / target halves |
| `target_preprocessing.sh` | Chromosome extract + phasing-imputation prep |
| `extract_known_genes.sh` / `_revert.sh` | Keep / drop BED intervals |
| `chip_conversion.sh` | Restrict to OMNI (or other) chip loci + chain lift |
| `extract_and_mask.sh` | Mask target to chip; align ref to region |
| `extract_and_mask_not_impute.sh` | Chip target without forcing impute layout |
| `generate_missing_data.sh` | AF-bin missingness (rare/moderate/common rates) |
| `generate_missing_data_no_low_af.sh` | Missingness with low-AF sites excluded |
| `generate_missing_sub_region.sh` / `generate_missing_regions.sh` | Region / BED missingness |
| `extract_matching_ref.sh` | Subset panel to target sites |
| `extract_matching_ref_for_infer.sh` | Panel extract for Mode I |
| `extract_matching_ref_all_chrs.sh` | Multi-chromosome panel subset |
| `extract_common_variants.sh` | Intersection of variant sets |
| `fill_genetic_map.py` | Interpolate cM map onto VCF positions |
| `interpolate_genmap.sh` | Shell wrapper around map interpolation |
| `split_AS.sh` | Ancestry / population split helpers |
| `filter_population.py` | Filter samples by population labels |
| `get_region.sh` / `calculate_maf.sh` / `fix_vcf.sh` | QC utilities |
| `get_diff_rate.sh` | Recombination / map vs position diffs |
| `get_gt.sh` / `missing_rate_count.sh` / `remove_missing_genotype.sh` | Genotype / missingness helpers |
| `find_segment_pos.sh` / `find_sparse_windows_chr7.sh` | Window / segment discovery |
| `compress_index_vcf.sh` | bgzip + tabix |
| `plot_AF.R` | AF plotting |

---

## Quick start — 1KGP MHC / random missing

```bash
cd src

bash preprocessing/split_data.sh \
  -vcf "$REF_PANEL/1000GP_AF_chr6.vcf.gz" \
  -output1 "$DATA_ROOT/1KGP/1KGP_ref_panel.vcf.gz" \
  -output2 "$DATA_ROOT/1KGP/1KGP_target.vcf.gz" \
  -log 1KGP_split.log

bash preprocessing/generate_missing_sub_region.sh \
  -vcf "$DATA_ROOT/1KGP/1KGP_target.vcf.gz" \
  -bed "$DATA_ROOT/1KGP/1KGP_sub_known_genes_chr6.hg38.bed" \
  -rate 0.3 \
  -output "$DATA_ROOT/1KGP/1KGP_target_missing_30.vcf.gz" \
  -log "$DATA_ROOT/1KGP/1KGP_target_missing_30.log"

python preprocessing/fill_genetic_map.py \
  "$DATA_ROOT/genetic_map_hg38_withX.txt" \
  "$DATA_ROOT/1KGP/1KGP_target_missing_30.vcf.gz" \
  "$DATA_ROOT/1KGP/1KGP_gen_map.txt"

bash preprocessing/extract_matching_ref.sh \
  "$DATA_ROOT/1KGP/1KGP_target_missing_30.vcf.gz" \
  "$DATA_ROOT/1KGP/1KGP_ref_panel.vcf.gz" \
  "$DATA_ROOT/1KGP/1KGP_sub_ref_panel.vcf.gz"
```

Repeat `-rate` 0.1 / 0.5 / 0.7 for the paper-style missingness ladder.

### 1KGP — extract HLA / sub-region (target + ref)

```bash
bash preprocessing/extract_known_genes.sh \
  -vcf_file "$DATA_ROOT/1KGP/1KGP_for_imputation.vcf.gz" \
  -known_genes "$DATA_ROOT/1KGP/sub_regions.hg38.bed" \
  -output_vcf "$DATA_ROOT/1KGP/1KGP_chr6_sub.vcf.gz"

bash preprocessing/extract_known_genes.sh \
  -vcf_file "$DATA_ROOT/1KGP/1KGP_ref_pannel.vcf.gz" \
  -known_genes "$DATA_ROOT/1KGP/sub_regions.hg38.bed" \
  -output_vcf "$DATA_ROOT/1KGP/1KGP_ref_pannel_sub.vcf.gz"
```

### 1KGP — OMNI chip only + extract/mask

```bash
bash preprocessing/chip_conversion.sh \
  -vcf_file "$DATA_ROOT/1KGP/1KGP_for_imputation.vcf.gz" \
  -locus_report "$DATA_ROOT/chip_lists/InfiniumOmni2-5-8v1-5_A1_LocusReport.txt" \
  -chain_file "$DATA_ROOT/chip_lists/GRCh37_to_GRCh38.chain.gz" \
  -output_vcf "$DATA_ROOT/1KGP/1KGP_omni.vcf.gz"

bash preprocessing/extract_and_mask.sh \
  -ref_panel "$DATA_ROOT/1KGP/1KGP_ref_pannel.vcf.gz" \
  -target_data "$DATA_ROOT/1KGP/beagle/1KGP_omni_phased_chr6.vcf.gz" \
  -region chr6:293332-523922 \
  -output "$DATA_ROOT/1KGP/" \
  -num_threads 70
```

### 1KGP — HLA ∩ OMNI (paper Exp. 1 style)

```bash
bash preprocessing/extract_known_genes.sh \
  -vcf_file "$DATA_ROOT/1KGP/1KGP_for_imputation.vcf.gz" \
  -known_genes "$DATA_ROOT/HLA_TAPAS/known_genes_chr6.hg38.bed" \
  -output_vcf "$DATA_ROOT/1KGP/1KGP_extracted_HLA.vcf.gz"

bash preprocessing/chip_conversion.sh \
  -vcf_file "$DATA_ROOT/1KGP/1KGP_extracted_HLA.vcf.gz" \
  -locus_report "$DATA_ROOT/chip_lists/InfiniumOmni2-5-8v1-5_A1_LocusReport.txt" \
  -chain_file "$DATA_ROOT/chip_lists/GRCh37_to_GRCh38.chain.gz" \
  -output_vcf "$DATA_ROOT/1KGP/1KGP_HLA_omni.vcf.gz"

bash preprocessing/calculate_maf.sh -vcf_file "$DATA_ROOT/1KGP/1KGP_HLA_omni.vcf.gz"
bash preprocessing/get_region.sh "$DATA_ROOT/1KGP/1KGP_HLA_omni.vcf.gz"
# example span after QC: chr6:293332-170582775 — tighten REGION for experiments

bash preprocessing/extract_and_mask.sh \
  -ref_panel "$DATA_ROOT/1KGP/1KGP_ref_pannel.vcf.gz" \
  -target_data "$DATA_ROOT/1KGP/beagle/1KGP_HLA_omni_phased_chr6.vcf.gz" \
  -region chr6:293332-2048350 \
  -output "$DATA_ROOT/1KGP/" \
  -num_threads 70
```

### 1KGP — MHC OMNI → panel-aligned missing (paper Exp. A / Ideal chip)

Same role as HGDP `HGDP_chr7_50Kb_OMNI` → `HGDP_chr7_50Kb_OMNI_missing`: typed OMNI chip alone (`1KGP_MHC_omni.vcf.gz`, ~2717 sites) is **not** site-aligned to the imputation panel. `extract_and_mask.sh` keeps chip GT at matching alleles and fills reference-only sites as `./.`, so the masked VCF has the **same variant set** as the region-extracted ref (Ideal / Beagle: ~25320 loci).

Script output name is `${target_basename}_masked.vcf.gz` (no `-file_name` flag). Rename / copy to `*_missing.vcf.gz` to match the HGDP Ideal naming convention.

```bash
cd src
REGION_MHC_OMNI=chr6:25726062-27873511

# WGS MHC window (if not already present)
bash preprocessing/extract_known_genes.sh \
  -vcf_file "$DATA_ROOT/1KGP/1KGP_target.vcf.gz" \
  -known_genes "$DATA_ROOT/1KGP/1KGP_known_genes_MHC.hg38.bed" \
  -output_vcf "$DATA_ROOT/1KGP/1KGP_target_MHC.vcf.gz"

# Typed OMNI chip (~2717 sites) — not Ideal-ready yet
bash preprocessing/chip_conversion.sh \
  -vcf_file "$DATA_ROOT/1KGP/1KGP_target_MHC.vcf.gz" \
  -locus_report "$DATA_ROOT/chip_lists/InfiniumOmni2-5-8v1-5_A1_LocusReport.txt" \
  -chain_file "$DATA_ROOT/chip_lists/GRCh37_to_GRCh38.chain.gz" \
  -output_vcf "$DATA_ROOT/1KGP/1KGP_MHC_omni.vcf.gz"

# Align chip → reference site set (analogous to HGDP OMNI → OMNI_missing)
bash preprocessing/extract_and_mask.sh \
  -ref_panel "$DATA_ROOT/1KGP/1KGP_ref_panel.vcf.gz" \
  -target_data "$DATA_ROOT/1KGP/1KGP_MHC_omni.vcf.gz" \
  -region "$REGION_MHC_OMNI" \
  -output "$DATA_ROOT/1KGP/" \
  -num_threads "${NUM_THREADS:-70}"
# writes:
#   Ref_1KGP_MHC_omni.vcf.gz
#   1KGP_MHC_omni_masked.vcf.gz   (variant count == Ref_*)

# Ideal chip = script output *_masked (GAsP naming). Optional HGDP-style alias:
# cp -a …/1KGP_MHC_omni_masked.vcf.gz …/1KGP_MHC_omni_missing.vcf.gz

# Optional: alias ref extract used by Ideal / tutorials
cp -a "$DATA_ROOT/1KGP/Ref_1KGP_MHC_omni.vcf.gz" \
      "$DATA_ROOT/1KGP/sub_reference_panel.vcf.gz"
cp -a "$DATA_ROOT/1KGP/Ref_1KGP_MHC_omni.vcf.gz.tbi" \
      "$DATA_ROOT/1KGP/sub_reference_panel.vcf.gz.tbi"

python preprocessing/fill_genetic_map.py \
  "$DATA_ROOT/genetic_map_hg38_withX.txt" \
  "$DATA_ROOT/1KGP/Ref_1KGP_MHC_omni.vcf.gz" \
  "$DATA_ROOT/1KGP/sub_gen_map_chr6_MHC_omni.txt"
```

If `sub_reference_panel.vcf.gz` already exists and matches the MHC OMNI window, you may pass it as `-ref_panel` instead of `1KGP_ref_panel.vcf.gz` (omit or keep `-region`; counts must match). For Ideal / Mode R chip path use **`1KGP_MHC_omni_masked.vcf.gz`**, not typed-only `1KGP_MHC_omni.vcf.gz`.

---

## HLA_TAPAS (HGDP chr6 / MHC)

```bash
cd src
REGION_MHC=chr6:25726062-35470781

bash preprocessing/target_preprocessing.sh \
  -ref_genome_dir "$REF_GENOME" \
  -input_dir "$DATA_ROOT/gnomad/HGDP/gnomad.genomes.v3.1.2.hgdp_tgp.chr6.vcf.bgz" \
  -file_name gnomad.genomes.v3.1.2.hgdp_tgp.chr6 \
  -output_dir "$DATA_ROOT/HLA_TAPAS/" \
  -ref_panel "$REF_PANEL" \
  -num_al 2 \
  -chr chr6

bash preprocessing/extract_known_genes.sh \
  -vcf_file "$DATA_ROOT/HLA_TAPAS/gnomad.genomes.v3.1.2.hgdp_tgp.chr6_for_phasing_imputation.vcf.gz" \
  -known_genes "$DATA_ROOT/HLA_TAPAS/sub_known_genes_chr6.hg38.bed" \
  -output_vcf "$DATA_ROOT/HLA_TAPAS/chr6_HLA.vcf.gz"

bash preprocessing/extract_known_genes.sh \
  -vcf_file "$DATA_ROOT/HLA_TAPAS/gnomad.genomes.v3.1.2.hgdp_tgp.chr6_for_phasing_imputation.vcf.gz" \
  -known_genes "$DATA_ROOT/HLA_TAPAS/sub_MHC_chr6.hg38.bed" \
  -output_vcf "$DATA_ROOT/HLA_TAPAS/chr6_MHC.vcf.gz"

# AF-stratified rare mask (label 500 = rare 0.5)
bash preprocessing/generate_missing_data.sh \
  -vcf "$DATA_ROOT/HLA_TAPAS/chr6_MHC.vcf.gz" \
  -rare 0.5 -moderate 0 -common 0 \
  -output "$DATA_ROOT/HLA_TAPAS/chr6_MHC_missing_500.vcf.gz" \
  -log "$DATA_ROOT/HLA_TAPAS/chr6_MHC_missing_500.log"

bash preprocessing/extract_matching_ref.sh \
  "$DATA_ROOT/HLA_TAPAS/chr6_MHC.vcf.gz" \
  "$REF_PANEL/1000GP_AF_chr6.vcf.gz" \
  "$DATA_ROOT/HLA_TAPAS/sub_ref_chr6_MHC.vcf.gz"

bash preprocessing/chip_conversion.sh \
  -vcf_file "$DATA_ROOT/HLA_TAPAS/extracted_HLA.vcf.gz" \
  -locus_report "$DATA_ROOT/chip_lists/InfiniumOmni2-5-8v1-5_A1_LocusReport.txt" \
  -chain_file "$DATA_ROOT/chip_lists/GRCh37_to_GRCh38.chain.gz" \
  -output_vcf "$DATA_ROOT/HLA_TAPAS/extracted_HLA_omni.vcf.gz"
```

### HLA — region missingness + map

```bash
bash preprocessing/generate_missing_regions.sh \
  -vcf "$DATA_ROOT/HLA_TAPAS/chr6_HLA.vcf.gz" \
  -bed "$DATA_ROOT/HLA_TAPAS/sub_region_chr6.hg38.bed" \
  -rate 0.3 \
  -output "$DATA_ROOT/HLA_TAPAS/chr6_missing_30.vcf.gz" \
  -log "$DATA_ROOT/HLA_TAPAS/chr6_missing_30.log"
# also -rate 0.5 → chr6_missing_50

bash preprocessing/generate_missing_data.sh \
  -vcf "$DATA_ROOT/HLA_TAPAS/chr6_HLA.vcf.gz" \
  -rare 0.3 -moderate 0 -common 0 \
  -output "$DATA_ROOT/HLA_TAPAS/chr6_missing_300.vcf.gz" \
  -log "$DATA_ROOT/HLA_TAPAS/chr6_missing_300.log"
# rare 0.7 → chr6_missing_700

python preprocessing/fill_genetic_map.py \
  "$DATA_ROOT/genetic_map_hg38_withX.txt" \
  "$DATA_ROOT/HLA_TAPAS/chr6_HLA.vcf.gz" \
  "$DATA_ROOT/HLA_TAPAS/sub_gen_map_chr6.txt"

bash preprocessing/extract_matching_ref.sh \
  "$DATA_ROOT/HLA_TAPAS/chr6_missing_127.vcf.gz" \
  "$REF_PANEL/1000GP_AF_chr6.vcf.gz" \
  "$DATA_ROOT/HLA_TAPAS/sub_ref_chr6.vcf.gz"
```

---

## HGDP chr7 OMNI chip (paper Exp. 3 window)

```bash
cd src
REGION=chr7:101548413-105629677

bash preprocessing/extract_known_genes.sh \
  -vcf_file "$DATA_ROOT/HGDP/gnomad.genomes.v3.1.2.hgdp_tgp.chr7_for_phasing_imputation.vcf.gz" \
  -known_genes "$DATA_ROOT/HGDP/sub_known_genes_chr7_2.hg38.bed" \
  -output_vcf "$DATA_ROOT/HGDP/HGDP_chr7_50Kb.vcf.gz"

bash preprocessing/chip_conversion.sh \
  -vcf_file "$DATA_ROOT/HGDP/HGDP_chr7_50Kb.vcf.gz" \
  -locus_report "$DATA_ROOT/chip_lists/InfiniumOmni2-5-8v1-5_A1_LocusReport.txt" \
  -chain_file "$DATA_ROOT/chip_lists/GRCh37_to_GRCh38.chain.gz" \
  -output_vcf "$DATA_ROOT/HGDP/HGDP_chr7_50Kb_OMNI.vcf.gz"

bash preprocessing/extract_and_mask.sh \
  -ref_panel "$REF_PANEL/1000GP_AF_chr7.vcf.gz" \
  -target_data "$DATA_ROOT/HGDP/HGDP_chr7_50Kb_OMNI.vcf.gz" \
  -region "$REGION" \
  -output "$DATA_ROOT/HGDP/" \
  -num_threads 70
# → Ref_HGDP_chr7_50Kb_OMNI.vcf.gz
# → HGDP_chr7_50Kb_OMNI_masked.vcf.gz
# Ideal / docs name (same as GAsP *_masked kept when preferred):
cp -a "$DATA_ROOT/HGDP/HGDP_chr7_50Kb_OMNI_masked.vcf.gz" \
      "$DATA_ROOT/HGDP/HGDP_chr7_50Kb_OMNI_missing.vcf.gz"
cp -a "$DATA_ROOT/HGDP/HGDP_chr7_50Kb_OMNI_masked.vcf.gz.tbi" \
      "$DATA_ROOT/HGDP/HGDP_chr7_50Kb_OMNI_missing.vcf.gz.tbi"
# optional alias used by some Ideal recipes:
cp -a "$DATA_ROOT/HGDP/Ref_HGDP_chr7_50Kb_OMNI.vcf.gz" \
      "$DATA_ROOT/HGDP/ref_HGDP_chr7_50Kb_OMNI.vcf.gz"
cp -a "$DATA_ROOT/HGDP/Ref_HGDP_chr7_50Kb_OMNI.vcf.gz.tbi" \
      "$DATA_ROOT/HGDP/ref_HGDP_chr7_50Kb_OMNI.vcf.gz.tbi"

python preprocessing/fill_genetic_map.py \
  "$DATA_ROOT/genetic_map_hg38_withX.txt" \
  "$DATA_ROOT/HGDP/ref_HGDP_chr7_50Kb_OMNI.vcf.gz" \
  "$DATA_ROOT/HGDP/sub_gen_map_chr7.txt"
```

### HGDP — QC counts + sub_chr7 + AF masks

```bash
# optional sanity checks
bcftools view -H "$DATA_ROOT/gnomad/HGDP/gnomad.genomes.v3.1.2.hgdp_tgp.chr7.vcf.bgz" | wc -l
bcftools view -H "$DATA_ROOT/HGDP/gnomad.genomes.v3.1.2.hgdp_tgp.chr7_noduplicate_variants.vcf.gz" | wc -l

bash preprocessing/extract_known_genes.sh \
  -vcf_file "$DATA_ROOT/HGDP/gnomad.genomes.v3.1.2.hgdp_tgp.chr7_for_phasing_imputation.vcf.gz" \
  -known_genes "$DATA_ROOT/HGDP/sub_known_genes_chr7.hg38.bed" \
  -output_vcf "$DATA_ROOT/HGDP/sub_chr7.vcf.gz"

# AF-stratified masks (legacy labels 321 / 133 / 135)
bash preprocessing/generate_missing_data.sh \
  -vcf "$DATA_ROOT/HGDP/sub_chr7.vcf.gz" \
  -rare 0.3 -moderate 0.2 -common 0.1 \
  -output "$DATA_ROOT/HGDP/sub_chr7_missing_321.vcf.gz" \
  -log "$DATA_ROOT/HGDP/sub_chr7_missing_321.log"

bash preprocessing/generate_missing_data.sh \
  -vcf "$DATA_ROOT/HGDP/sub_chr7.vcf.gz" \
  -rare 0.1 -moderate 0.3 -common 0.3 \
  -output "$DATA_ROOT/HGDP/sub_chr7_missing_133.vcf.gz" \
  -log "$DATA_ROOT/HGDP/sub_chr7_missing_133.log"

bash preprocessing/generate_missing_data.sh \
  -vcf "$DATA_ROOT/HGDP/sub_chr7.vcf.gz" \
  -rare 0.1 -moderate 0.3 -common 0.5 \
  -output "$DATA_ROOT/HGDP/sub_chr7_missing_135.vcf.gz" \
  -log "$DATA_ROOT/HGDP/sub_chr7_missing_135.log"

bash preprocessing/extract_matching_ref.sh \
  "$DATA_ROOT/HGDP/sub_chr7_missing_321.vcf.gz" \
  "$REF_PANEL/1000GP_AF_chr7.vcf.gz" \
  "$DATA_ROOT/HGDP/sub_ref_chr7.vcf.gz"

# or region-cut panel directly
bcftools view -r chr7:14808-3848713 \
  "$REF_PANEL/1000GP_AF_chr7.vcf.gz" \
  --threads 70 -v snps -Oz -o "$DATA_ROOT/HGDP/sub_ref_chr7.vcf.gz"
```

### HGDP — get_region + extract/mask variants

```bash
bash preprocessing/get_region.sh "$DATA_ROOT/HGDP/preprocessing/hgdp_bi_allelic_omni.vcf.gz"
# → chr7:41421-159332243 (example)

REGION_SHORT=chr7:41421-228714

# phased chip
bash preprocessing/extract_and_mask.sh \
  -ref_panel "$REF_PANEL/1000GP_AF_chr7.vcf.gz" \
  -target_data "$DATA_ROOT/HGDP/preprocessing/hgdp_bi_allelic_omni_phased_chr7.vcf.gz" \
  -genetic_map "$DATA_ROOT/genetic_map_hg38_withX.txt" \
  -region "$REGION_SHORT" \
  -output "$DATA_ROOT/HGDP/preprocessing/" \
  -num_threads 70

# unphased chip
bash preprocessing/extract_and_mask.sh \
  -ref_panel "$REF_PANEL/1000GP_AF_chr7.vcf.gz" \
  -target_data "$DATA_ROOT/HGDP/preprocessing/hgdp_bi_allelic_omni.vcf.gz" \
  -genetic_map "$DATA_ROOT/genetic_map_hg38_withX.txt" \
  -region "$REGION_SHORT" \
  -output "$DATA_ROOT/HGDP/preprocessing/" \
  -num_threads 70

# Beagle-imputed as “panel” vs phased target (layout experiments)
bash preprocessing/extract_and_mask.sh \
  -ref_panel "$DATA_ROOT/HGDP/preprocessing/hgdp_bi_allelic_omni_chr7.imputed.beagle.vcf.gz" \
  -target_data "$DATA_ROOT/HGDP/preprocessing/hgdp_bi_allelic_omni_phased_chr7.vcf.gz" \
  -region "$REGION_SHORT" \
  -output "$DATA_ROOT/HGDP/preprocessing/" \
  -num_threads 70
```

### HGDP — interpolate map + recombination diffs

```bash
python preprocessing/fill_genetic_map.py \
  "$DATA_ROOT/genetic_map_hg38_withX.txt" \
  "$DATA_ROOT/HGDP/preprocessing/sub_reference_panel.vcf.gz" \
  "$DATA_ROOT/HGDP/preprocessing/sub_gen_map.txt"

bash preprocessing/interpolate_genmap.sh \
  -genetic_map "$DATA_ROOT/genetic_map_hg38_withX.txt" \
  -vcf_file "$DATA_ROOT/HGDP/sub_ref_chr7.vcf.gz" \
  -output "$DATA_ROOT/HGDP/interpolated_chr7.txt"

bcftools query -f '%CHROM\t%POS\n' "$REF_PANEL/1000GP_AF_chr7.vcf.gz" > chr_pos_list.txt
bash preprocessing/get_diff_rate.sh \
  chr_pos_list.txt \
  "$DATA_ROOT/genetic_map_hg38_withX.txt" \
  recomb_chr7.txt
```

### Evaluation vs WGS (legacy comparator)

Prefer repo `src/evaluation.sh` for current Job C layouts. Legacy:

```bash
python3 ../../imputation_accuracy_calculator/Compare_imputation_to_WGS.py \
  --imputed "$DATA_ROOT/HGDP/beagle/sub_chr7_missing_321_chr7.imputed.beagle.vcf.gz" \
  --wgs "$DATA_ROOT/HGDP/sub_chr7.vcf.gz"

python3 ../../imputation_accuracy_calculator/Compare_imputation_to_WGS.py \
  --imputed "$DATA_ROOT/HGDP/gip/sub_chr7_missing_321.imputed.vcf.gz" \
  --wgs "$DATA_ROOT/HGDP/sub_chr7.vcf.gz"
```

---

## GAsP (ancestry-mismatch vs 1KGP)

Typical flow: lift chromosome → `target_preprocessing.sh` → window extract → OMNI chip → matching 1KGP ref → genetic map.

```bash
cd src
REGION=chr20:53567150-54378720   # example paper window; set per experiment

bash preprocessing/target_preprocessing.sh \
  -ref_genome_dir "$REF_GENOME" \
  -input_dir "$DATA_ROOT/GAsP/" \
  -file_name GAsP_chr20.lifted \
  -output_dir "$DATA_ROOT/GAsP/" \
  -ref_panel "$REF_PANEL" \
  -num_al 2 \
  -chr chr20

bash preprocessing/chip_conversion.sh \
  -vcf_file "$DATA_ROOT/GAsP/GAsP_chr20_20kb.vcf.gz" \
  -locus_report "$DATA_ROOT/chip_lists/InfiniumOmni2-5-8v1-5_A1_LocusReport.txt" \
  -chain_file "$DATA_ROOT/chip_lists/GRCh37_to_GRCh38.chain.gz" \
  -output_vcf "$DATA_ROOT/GAsP/GAsP_chr20_20kb_omni.vcf.gz"

bash preprocessing/extract_matching_ref_for_infer.sh \
  -ref_panel "$REF_PANEL/1000GP_AF_chr20.vcf.gz" \
  -target_data "$DATA_ROOT/GAsP/GAsP_chr20_20kb_missing_10.vcf.gz" \
  -region "$REGION" \
  -output "$DATA_ROOT/GAsP/ref_GAsP_chr20.vcf.gz" \
  -num_threads 70

python preprocessing/fill_genetic_map.py \
  "$DATA_ROOT/genetic_map_hg38_withX.txt" \
  "$DATA_ROOT/GAsP/GAsP_chr20_20kb_missing_10.vcf.gz" \
  "$DATA_ROOT/GAsP/GAsP_gen_map_chr20.txt"
```

For chr19 Job C layouts, keep the same steps with `$DATA_ROOT/GAsP_chr19` and the experiment region.

### Genome Asia 100K — chrom extract + preprocess (chr21 example)

```bash
bcftools view -r chr21 \
  -Oz -o "$DATA_ROOT/GAsP/GAsP_1163Samples.SNVs.Feb2020.chr21.fixed.vcf.gz" \
  "$DATA_ROOT/genome_asia_100k/GAsP_1163Samples.SNVs.Feb2020.fixed.vcf.gz"

bash preprocessing/target_preprocessing.sh \
  -ref_genome_dir "$REF_GENOME" \
  -input_dir "$DATA_ROOT/genome_asia_100k/GAsP_1163Samples.SNVs.Feb2020.fixed.vcf.gz" \
  -file_name GAsP_1163Samples.SNVs.Feb2020.fixed \
  -output_dir "$DATA_ROOT/GAsP/" \
  -ref_panel "$REF_PANEL" \
  -num_al 2 \
  -chr chr21
```

---

## QTRG

```bash
cd src

# optional: span of chr6 WES
bcftools view -r chr6 "$DATA_ROOT/QTRG/QTRG_WES_GT_for_phasing_imputation.vcf.gz" \
  | grep -v "^#" | awk '{print $2}' | sort -n \
  | awk 'NR==1{start=$1} {end=$1} END{print "Start:", start, "End:", end}'

bash preprocessing/extract_known_genes.sh \
  -vcf_file "$DATA_ROOT/QTRG/QTRG_WES_GT_for_phasing_imputation.vcf.gz" \
  -known_genes "$DATA_ROOT/HLA_TAPAS/known_genes_chr6.hg38.bed" \
  -output_vcf "$DATA_ROOT/QTRG/QTRG_HLA_chr6.vcf.gz"

bash preprocessing/extract_known_genes.sh \
  -vcf_file "$DATA_ROOT/QTRG/QTRG_WES_GT_for_phasing_imputation.vcf.gz" \
  -known_genes "$DATA_ROOT/HLA_TAPAS/sub_known_genes_chr6.hg38.bed" \
  -output_vcf "$DATA_ROOT/HLA_TAPAS/QTRG_chr6.vcf.gz"

# single-chromosome slice
bcftools view -r chr1 "$DATA_ROOT/QTRG/QTRG_WES_GT_snps.vcf.gz" \
  -Oz -o "$DATA_ROOT/QTRG/QTRG_WES_GT_snps_chr1.vcf.gz"

bash preprocessing/generate_missing_data.sh \
  -vcf "$DATA_ROOT/QTRG/QTRG_WES_GT_snps_chr1.vcf.gz" \
  -rare 0.3 -moderate 0.2 -common 0.1 \
  -output "$DATA_ROOT/QTRG/QTRG_WES_GT_snps_chr1_missing_321.vcf.gz" \
  -log "$DATA_ROOT/QTRG/QTRG_WES_GT_snps_chr1_missing_321.log"
# other tutors rates: 127, 531, HLA 300/500 — same script, change -rare/-moderate/-common

bash preprocessing/generate_missing_data.sh \
  -vcf "$DATA_ROOT/QTRG/QTRG_HLA_chr6.vcf.gz" \
  -rare 0.5 -moderate 0 -common 0 \
  -output "$DATA_ROOT/QTRG/QTRG_HLA_chr6_missing_500.vcf.gz" \
  -log "$DATA_ROOT/QTRG/QTRG_HLA_chr6_missing_500.log"

bash preprocessing/extract_matching_ref.sh \
  "$DATA_ROOT/QTRG/QTRG_WES_GT_noduplicate_variants_missing_321.vcf.gz" \
  "$REF_PANEL/1000GP_AF_chr6.vcf.gz" \
  "$DATA_ROOT/HLA_TAPAS/sub_ref_chr6_QTRG.vcf.gz"

bash preprocessing/extract_matching_ref.sh \
  "$DATA_ROOT/QTRG/QTRG_HLA_chr6.vcf.gz" \
  "$REF_PANEL/1000GP_AF_chr6.vcf.gz" \
  "$DATA_ROOT/QTRG/sub_ref_HLA_chr6_QTRG.vcf.gz"

bash preprocessing/extract_matching_ref_all_chrs.sh \
  "$DATA_ROOT/QTRG/QTRG_WES_GT_for_phasing_imputation.vcf.gz" \
  "$REF_PANEL" \
  "$DATA_ROOT/QTRG/sub_refs"
```

---

## Notes

- Prefer `$DATA_ROOT`, `$REF_PANEL`, `$REF_GENOME`, `$REGION` over absolute cluster paths (`/work/users/...`).
- After chip mask, always re-check `get_region.sh` and MAF tags before Ideal-Impute / tool runs.
- Do not mix HGDP and GAsP baseline VCFs in the same Job C comparison.
- For end-to-end scoring on Alliance layouts, use [`../evaluation.sh`](../evaluation.sh) rather than only the legacy `Compare_imputation_to_WGS.py` paths.

## Related

- Tutors dump (source of extended recipes): [`../tutors/README.md`](../tutors/README.md)
- Root: [`../../README.md`](../../README.md)
- Other tools: [`../other_tools/README.md`](../other_tools/README.md)
- GINC / Ideal-Impute: [`../ginc/README.md`](../ginc/README.md)
- Alliance storage: [`../../docs/alliance.md`](../../docs/alliance.md)
