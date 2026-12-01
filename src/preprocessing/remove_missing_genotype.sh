#!/bin/bash

# Function to display usage
usage() {
    echo "Usage: $0 -vcf_file <path> -output_vcf <path>"
    exit 1
}

# Parse command line arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
        -vcf_file) vcf_file="$2"; shift ;;
        -output_vcf) output_vcf="$2"; shift ;;
        *) echo "Unknown parameter passed: $1"; usage ;;
    esac
    shift
done

# Check if required parameters are provided
if [ -z "$vcf_file" ] || [ -z "$output_vcf" ]; then
    usage
fi

log=$(readlink -f "$output_vcf".removed_variants.log)
echo "Log file: ${log}"
(
# Count mumber of variants before remove missing genotype
variant_count_before=$(bcftools view -H $vcf_file | wc -l)
echo "Number of original variants: $variant_count_before"

echo "Removing missing genotypes..."
bcftools view -e 'GT="." || GT="./." || GT=".|."' "$vcf_file" -Oz -o "$output_vcf"

# Count mumber of variants after remove missing genotype
variant_count_after=$(bcftools view -H $output_vcf | wc -l)
removed_variants=$variant_count_before - $variant_count_after

echo "Number of removed variants: $removed_variants"
echo "Number of remaining variants: $variant_count_after"
) |& tee -a "${log}"
