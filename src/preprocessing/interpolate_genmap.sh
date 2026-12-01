#!/bin/bash

# ----------- Default options -----------
genetic_map=""
vcf_file=""
ref_positions=""
output_file="interpolated_map.txt"

# ----------- Usage Help -----------
usage() {
    echo "Usage: $0 -genetic_map <file> [-vcf_file <vcf.gz>] [-ref_positions <txt>] [-output <output_file>]"
    exit 1
}

# ----------- Parse Arguments -----------
while [[ "$#" -gt 0 ]]; do
    case $1 in
        -genetic_map) genetic_map="$2"; shift ;;
        -vcf_file) vcf_file="$2"; shift ;;
        -ref_positions) ref_positions="$2"; shift ;;
        -output) output_file="$2"; shift ;;
        *) echo "Unknown parameter passed: $1"; usage ;;
    esac
    shift
done

# ----------- Required Checks -----------
if [[ "$genetic_map" == "" ]]; then
    echo "Error: -genetic_map is required."
    usage
fi

if [[ "$vcf_file" != "" ]]; then
    echo "[INFO] Extracting positions from VCF: $vcf_file"
    bcftools query -f '%POS\n' "$vcf_file" > ref_positions.txt
    ref_positions="ref_positions.txt"
fi

if [[ "$ref_positions" == "" ]]; then
    echo "Error: Please provide either -vcf_file or -ref_positions."
    usage
fi

# ----------- Interpolation using AWK -----------
echo "[INFO] Interpolating genetic map..."

awk '
# Phase 1: load genetic map
FNR==NR {
    if (FNR == 1 || $2 ~ /[^0-9]/ || $4 ~ /[^0-9.]/) next  # skip header or malformed lines
    pos[n] = $2 + 0
    gmap[n] = $4 + 0
    n++
    next
}

# Phase 2: interpolate positions
{
    p = $1 + 0
    if (n == 0) {
        print p, 0
        next
    }

    if (p <= pos[0]) {
        print p, gmap[0]
        next
    }

    for (i = 1; i < n; i++) {
        if (p == pos[i]) {
            print p, gmap[i]
            next
        }
        if (p < pos[i]) {
            x0 = pos[i-1]; x1 = pos[i]
            y0 = gmap[i-1]; y1 = gmap[i]
            interp = y0 + (p - x0) * (y1 - y0) / (x1 - x0)
            print p, interp
            next
        }
    }

    print p, gmap[n-1]  # for p > max pos
}
' "$genetic_map" "$ref_positions" > "$output_file"



echo "[DONE] Interpolated file saved to: $output_file"
