#!/bin/bash

# Input files
REFERENCE_PANEL=$1 # Reference panel VCF (indexed and compressed)
TARGET_DATA=$2       # Target data VCF (indexed and compressed)
OUTPUT_VCF=$3 # Output VCF with common variants

# Step 1: Create a list of variants from the target data
bcftools query -f '%CHROM\t%POS\n' ${TARGET_DATA} | sort -u > common_variants.list
tabix -p vcf $REFERENCE_PANEL

# Step 2: Extract the common variants from the reference panel
bcftools view -R common_variants.list ${REFERENCE_PANEL} -Oz -o ${OUTPUT_VCF}

# Step 3: Index the output VCF
tabix -p vcf ${OUTPUT_VCF}

rm common_variants.list
echo "VCF with common variants created: ${OUTPUT_VCF}"
