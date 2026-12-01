#!/bin/bash

# Function to display usage
usage() {
    echo "Usage: $0 -vcf_file <path> -known_genes <path> -output_vcf <path>"
    exit 1
}

# Parse command line arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
        -vcf_file) vcf_file="$2"; shift ;;
        -known_genes) known_genes="$2"; shift ;;
        -output_vcf) output_vcf="$2"; shift ;;
        *) echo "Unknown parameter passed: $1"; usage ;;
    esac
    shift
done

# Check if required parameters are provided
if [ -z "$vcf_file" ] || [ -z "$known_genes" ] || [ -z "$output_vcf" ]; then
    usage
fi

# Temporary files
clean_vcf="cleaned.vcf.gz"
extracted_variants="extracted_variants.vcf.gz"

log=$(readlink -f "$output_vcf".extracted_variants.log)
echo "Log file: ${log}"
(
: <<'COMMENT'
# Step 1: Remove missing genotypes
indi=$(bcftools query -l $vcf_file | wc -l)
ori_vars=$(bcftools view -H $vcf_file | wc -l)
echo "Number of individuals: $indi"
echo "Number of original variants: $ori_vars"

echo "Removing missing genotypes..."
bcftools view -e 'GT="." || GT="./." || GT=".|."' "$vcf_file" -Oz -o "$clean_vcf"

bcftools index "$clean_vcf"
removed_variants=$(( $(bcftools view -H $vcf_file | wc -l) - \
                    $(bcftools view -H $clean_vcf | wc -l) ))
echo "Number of removed variants with missing genotypes: $removed_variants"
COMMENT

# Step 2: echo "Extracting variants outside of the known-gene list
echo "Extracting variants outside the known gene file..."
bcftools view -T ^$known_genes $vcf_file -Oz -o "$extracted_variants"

rm_variants=$(( $(bcftools view -H $vcf_file| wc -l) - \
                    $(bcftools view -H $extracted_variants | wc -l) ))

echo "Number of removed variants after extracting: $rm_variants"

final_vars=$(bcftools view -H $extracted_variants | wc -l)
echo "Number of variants after extract: $final_vars"

# Move the extracted VCF to the desired output path
mv "$extracted_variants" "$output_vcf"
echo "Output VCF created at: $output_vcf"

# Remove temporary files
rm $clean_vcf "$clean_vcf.csi"
) |& tee -a "${log}"
