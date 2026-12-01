#!/bin/bash

usage() {
    echo "Usage: $0 -vcf <vcf_file> -output <output_file>"
    exit 1
}

while [[ "$#" -gt 0 ]]; do
    case $1 in
        -vcf) vcf_file="$2"; shift ;;
        -output) output_file="$2"; shift ;;
        *) echo "Unknown parameter passed: $1"; usage ;;
    esac
    shift
done

if [ -z "$vcf_file" ] || [ -z "$output_file" ]; then
    usage
fi
bcftools annotate -x ^FORMAT/GT $vcf_file -O z -o $output_file
tabix -p vcf $output_file 
