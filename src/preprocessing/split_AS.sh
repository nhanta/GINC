#!/bin/bash

# ==== CHECK INPUT ====
if [ $# -ne 3 ]; then
    echo "Usage: ./split_AS.sh <metadata.tsv> <input.vcf.gz> <output_prefix>"
    exit 1
fi

META=$1
VCF=$2
OUT=$3

echo "Metadata file     : $META"
echo "VCF input file    : $VCF"
echo "Output prefix     : $OUT"
echo

# ==== EXTRACT SAMPLES EAS + SAS ====

echo "Extracting EAS + SAS sample names..."

awk -F'\t' '
    NR > 1 && ($7 == "EAS" || $7 == "SAS") { print $1 }
' $META > AS_samples.txt

echo "Found samples:"
wc -l AS_samples.txt
echo

# ==== FILTER VCF ====

echo "Filtering VCF to EAS+SAS only..."

bcftools view -S AS_samples.txt -Oz -o ${OUT}.AS.vcf.gz $VCF

# ==== INDEX ====

echo "Indexing output..."
bcftools index ${OUT}.AS.vcf.gz

echo
echo "Done!"
echo "Output file: ${OUT}.AS.vcf.gz"
echo "Sample list: AS_samples.txt"
