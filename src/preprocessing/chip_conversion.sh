#!/bin/bash

# Function to display usage
usage() {
    echo "Usage: $0 -vcf_file <path> -locus_report <path> -chain_file <path> -output_vcf <path>"
    exit 1
}

# Parse command line arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
        -vcf_file) vcf_file="$2"; shift ;;
        -locus_report) locus_report="$2"; shift ;;
        -chain_file) chain_file="$2"; shift ;;
        -output_vcf) output_vcf="$2"; shift ;;
        *) echo "Unknown parameter passed: $1"; usage ;;
    esac
    shift
done

# Check if required parameters are provided
if [ -z "$vcf_file" ] || [ -z "$locus_report" ] || [ -z "$chain_file" ] || [ -z "$output_vcf" ]; then
    usage
fi

# Temporary files
positions_txt="positions.txt"
lifted_positions="lifted_positions.txt"
unlifted_positions="unlifted_positions.txt"
matched_vcf="matched.vcf.gz"

log=$(readlink -f "$output_vcf".converted_chip.log)
echo "Log file: ${log}"
(
# Step 1: Extract variant positions from the locus report
echo "Extracting positions from locus report..."
awk 'NR > 1 {print "chr"$3"\t"$4"\t"$4+1}' "$locus_report" > "$positions_txt"

# Step 2: Liftover positions from GRCh37 to GRCh38
echo "Liftover positions from GRCh37 to GRCh38..."
liftOver "$positions_txt" "$chain_file" "$lifted_positions" "$unlifted_positions"

# Step 3: Find common variants and create a VCF
echo "Finding common variants..."
awk '{print "chr"$1"\t"$2}' "$lifted_positions" > lifted_positions_only.txt
bcftools view -T lifted_positions_only.txt "$vcf_file" -Oz -o "$matched_vcf"
bcftools index "$matched_vcf"

# Extract the number of common variants
variant_count=$(bcftools view -H $matched_vcf | wc -l)
echo "Number of variants: $variant_count"

# Move the matched VCF to the desired output path
mv "$matched_vcf" "$output_vcf"

# Clean up temporary files
rm -f "$positions_txt" "$lifted_positions" "$unlifted_positions" lifted_positions_only.txt

echo "Output VCF created at: $output_vcf"
) |& tee -a "${log}"
