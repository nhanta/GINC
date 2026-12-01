#!/bin/bash

usage() {
    echo "Usage: $0 -vcf <vcf_file> -output1 <output_vcf1> -output2 <output_vcf2> -log <log_file>"
    exit 1
}

while [[ "$#" -gt 0 ]]; do
    case $1 in
        -vcf) vcf_file="$2"; shift ;;
        -output1) output_vcf1="$2"; shift ;;
        -output2) output_vcf2="$2"; shift ;;
        -log) log_file="$2"; shift ;;
        *) echo "Unknown parameter passed: $1"; usage ;;
    esac
    shift
done

if [ -z "$vcf_file" ] || [ -z "$output_vcf1" ] || [ -z "$output_vcf2" ] || [ -z "$log_file" ]; then
    usage
fi

{
    echo "Starting script to split 1KGP VCF..."
    echo "VCF file: $vcf_file"
    echo "Output file 1: $output_vcf1"
    echo "Output file 2: $output_vcf2"
    echo "Log file: $log_file"
    echo

    # Step 1: Extract sample IDs (from the header line of the VCF file)
    echo "Extracting sample IDs..."
    samples=$(bcftools query -l "$vcf_file")

    # Step 2: Shuffle the sample IDs randomly
    echo "Shuffling samples..."
    shuffled_samples=$(echo "$samples" | shuf)

    # Step 3: Split the shuffled samples into two equal parts
    total_samples=$(echo "$shuffled_samples" | wc -l)
    half_samples=$((total_samples / 2))

    # First half of the shuffled samples
    sample_set1=$(echo "$shuffled_samples" | head -n "$half_samples")

    # Second half of the shuffled samples
    sample_set2=$(echo "$shuffled_samples" | tail -n "$half_samples")

    # Step 4: Create VCF files with the selected sample sets
    echo "Creating output VCF file 1..."
    bcftools view -s $(echo "$sample_set1" | tr '\n' ',' | sed 's/,$//') -o "$output_vcf1" -O z "$vcf_file"

    echo "Creating output VCF file 2..."
    bcftools view -s $(echo "$sample_set2" | tr '\n' ',' | sed 's/,$//') -o "$output_vcf2" -O z "$vcf_file"

    echo "Finished splitting the 1KGP VCF into two parts."
} |& tee "$log_file"
