#!/bin/bash

# Usage:
# ./extract_matching_ref.sh target.vcf.gz reference.vcf.gz output.vcf.gz

set -e

# Input arguments
TARGET_VCF=$1
REFERENCE_VCF=$2
OUTPUT_VCF=$3

# Temporary file for storing positions
REGIONS_FILE="matched_variants.bed"

echo "Extracting variant positions from $TARGET_VCF ..."
bcftools query -f'%CHROM\t%POS0\t%POS\n' "$TARGET_VCF" > "$REGIONS_FILE"

echo "Indexing reference VCF if needed ..."
if [ ! -f "$REFERENCE_VCF.tbi" ]; then
    echo "Indexing $REFERENCE_VCF ..."
    bcftools index -f "$REFERENCE_VCF"
fi

echo "Extracting matching variants from reference panel ..."
echo "- bcftools view -R $REGIONS_FILE $REFERENCE_VCF --threads 70 -v snps -Oz -o $OUTPUT_VCF"
bcftools view -R "$REGIONS_FILE" "$REFERENCE_VCF" -v snps --threads 70 -Oz -o "$OUTPUT_VCF" || {
  echo "Error running bcftools view:"
  exit 1
}

echo "Indexing output reference panel ..."
bcftools index -f "$OUTPUT_VCF"

# Cleanup
rm "$REGIONS_FILE"

echo "Done. Extracted reference written to $OUTPUT_VCF"
