#!/bin/bash

# Function to display usage
usage() {
    echo "Usage: $0 -vcf_file <path>"
    exit 1
}

# Parse command line arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
        -vcf_file) vcf_file="$2"; shift ;;
        *) echo "Unknown parameter passed: $1"; usage ;;
    esac
    shift
done

# Check if the VCF file is provided
if [ -z "$vcf_file" ]; then
    usage
fi

# Temporary output file
maf_stats="maf_stats_overall.txt"

# Define MAF ranges
maf_ranges=(
    "<0.01"
    "0.01-0.05"
    ">=0.05"
)

# Initialize output file
echo -e "MAF_Range\tCount" > "$maf_stats"

# Loop over MAF ranges
for range in "${maf_ranges[@]}"; do
    case $range in
        "<0.01")
            filter_expr="INFO/AF<0.01"
            ;;
        "0.01-0.05")
            filter_expr="INFO/AF>=0.01 && INFO/AF<0.05"
            ;;
        ">=0.05")
            filter_expr="INFO/AF>=0.05"
            ;;
    esac

    # Count variants in the MAF range
    count=$(bcftools view -i "$filter_expr" "$vcf_file" | bcftools query -f '%CHROM\t%POS\n' | wc -l)

    # Append results to the output file
    echo -e "$range\t$count" >> "$maf_stats"
done

# Print results
cat "$maf_stats"
rm "$maf_stats"