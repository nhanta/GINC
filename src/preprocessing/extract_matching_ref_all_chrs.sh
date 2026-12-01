#!/bin/bash
# Usage:
# bash extract_matching_refs_chr1to23.sh target.vcf.gz ref_dir output_dir

set -e

TARGET_VCF=$1   # multi-chromosome target VCF
REF_DIR=$2      # folder chứa 1000GP_AF_chr{1..23}.vcf.gz
OUTPUT_DIR=$3   # folder output

mkdir -p "$OUTPUT_DIR"

# Loop qua chr1..23
for CHR in {1..23}; do
    REF_VCF="${REF_DIR}/1000GP_AF_chr${CHR}.vcf.gz"
    OUTPUT_VCF="${OUTPUT_DIR}/sub_ref_chr${CHR}.vcf.gz"

    echo ">>> Processing chromosome $CHR"

    if [ ! -f "$REF_VCF" ]; then
        echo "  Skipping: $REF_VCF not found."
        continue
    fi

    # Temporary file cho positions
    REGIONS_FILE="matched_chr${CHR}.bed"

    echo "  Extracting positions from target VCF for chr${CHR} ..."
    bcftools query -r "chr${CHR}" -f'%CHROM\t%POS0\t%POS\n' "$TARGET_VCF" > "$REGIONS_FILE"

    if [ ! -s "$REGIONS_FILE" ]; then
        echo "  No variants found in chr${CHR}, skipping..."
        rm -f "$REGIONS_FILE"
        continue
    fi

    echo "  Extracting matching SNPs from ref panel ..."
    bcftools view -R "$REGIONS_FILE" "$REF_VCF" -v snps --threads 70 -Oz -o "$OUTPUT_VCF"


    echo "  Indexing $OUTPUT_VCF ..."
    bcftools index -f "$OUTPUT_VCF"

    rm "$REGIONS_FILE"
    echo ">>> Done chromosome $CHR"
done

VCF_LIST=""
for CHR in {1..23}; do
    FILE="${OUTPUT_DIR}/sub_ref_chr${CHR}.vcf.gz"
    if [ -f "$FILE" ]; then
        VCF_LIST="$VCF_LIST $FILE"
    else
        echo "Warning: $FILE not found, skipping..."
    fi
done

MERGED_VCF="${OUTPUT_DIR}/sub_ref_all.vcf.gz"
bcftools concat -Oz -o "$MERGED_VCF" -a $VCF_LIST
bcftools index -f "$MERGED_VCF"
