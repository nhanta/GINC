#!/bin/bash

# Check if the required tools are installed
if ! command -v bgzip &> /dev/null || ! command -v tabix &> /dev/null; then
    echo "Error: bgzip or tabix is not installed. Install them and try again."
    exit 1
fi

# Folder containing VCF files (can be passed as an argument or default to current directory)
VCF_FOLDER=${1:-.}

# Process all .vcf files in the folder
for vcf_file in "$VCF_FOLDER"/*.vcf; do
    # Check if any .vcf files exist in the folder
    if [[ ! -e "$vcf_file" ]]; then
        echo "No .vcf files found in the folder: $VCF_FOLDER"
        exit 1
    fi

    echo "Processing $vcf_file..."
    
    # Compress the VCF file with bgzip
    bgzip -c "$vcf_file" > "$vcf_file.gz"
    
    # Index the compressed VCF file with tabix
    tabix -p vcf "$vcf_file.gz"

    echo "Compressed and indexed: $vcf_file.gz"
done

echo "All .vcf files in $VCF_FOLDER have been processed."
