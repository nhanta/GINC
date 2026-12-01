#!/bin/bash

# Ensure script stops on errors
set -e

# Input argument: Target VCF file
TARGET_VCF=$1

# Check if the input file exists
if [[ ! -f "$TARGET_VCF" ]]; then
    echo "Error: Target VCF file not found!"
    exit 1
fi

# Output file for region information
OUTPUT_REGION="target_region.txt"

# Extract chromosome, start, and end positions
echo "Extracting region from target VCF..."

REGION=$(bcftools query -f '%CHROM\t%POS\n' $TARGET_VCF | \
         awk 'NR==1 {chr=$1; start=$2} {end=$2} END {print chr ":" start "-" end}')


echo "Region extracted: $REGION"
