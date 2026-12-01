#!/bin/bash
set -e

# Usage: ./get_diff_rate.sh REF_FILE GEN_MAP_FILE OUTPUT_FILE
#   REF_FILE: A tab-delimited file (e.g., chr_post_list.txt) with at least two columns: chromosome and position.
#             Example:
#               chr7    35411
#               chr7    35423
#
#   GEN_MAP_FILE: A space-delimited genetic map file with a header and columns:
#                 chromosome, position, COMBINED_rate(cM/Mb), Genetic_Map(cM)
#             Example:
#               7 35411 0.0000000000 0.000000000000000
#               7 40483 0.8765228552 0.004445723921574
#
#   OUTPUT_FILE: Output file where each line will contain:
#                chromosome (with "chr" prefix), variant position, and the computed difference.
#
# Logic:
#   For each variant (p_ref) in REF_FILE:
#     - If p_ref is <= the first genetic map record for that chromosome, output 1e-8.
#     - Otherwise, find the first genetic map record (p_g_after) such that p_ref <= p_g_after.
#       Then compute:
#          genetic_map_ref = (Genetic_Map(cM) at p_g_after) – (Genetic_Map(cM) at the immediately preceding record)
#     - If no valid bracket is found or if the computed difference equals 0, output 1e-8.
#   Note: All Genetic_Map values are taken directly from the genetic map file.
#
# Example expected output for variants between 35411 and 40483:
#   chr7    35411    1e-8
#   chr7    35423    0.004445723921574 - 1e-8  (evaluated numerically)
#   chr7    35442    0.004445723921574 - 1e-8
#   chr7    35480    0.004445723921574 - 1e-8
#   chr7    40483    0.004445723921574 - 1e-8

if [ "$#" -ne 3 ]; then
    echo "Usage: $0 REF_FILE GEN_MAP_FILE OUTPUT_FILE"
    exit 1
fi

REF_FILE="$1"
GEN_MAP_FILE="$2"
OUTPUT_FILE="$3"

awk -v eps=1e-8 -v mapfile="$GEN_MAP_FILE" '
BEGIN {
    OFS="\t";
    header = 1;
    # Read the genetic map file and store positions and Genetic_Map(cM) values by chromosome.
    while ((getline line < mapfile) > 0) {
        if (header == 1) {
            header = 0;  # Skip header
        } else {
            split(line, arr, /[ \t]+/);
            chrom = arr[1];
            pos = arr[2] + 0;  # Convert to number
            gm = arr[4] + 0;   # Genetic_Map(cM) as number
            if (chrom in posList) {
                posList[chrom] = posList[chrom] " " pos;
                gmList[chrom] = gmList[chrom] " " gm;
            } else {
                posList[chrom] = pos;
                gmList[chrom] = gm;
            }
        }
    }
    close(mapfile);
}
{
    # Process each variant from REF_FILE (assumed: column 1=chromosome, column 2=position)
    chrom = $1;
    pos_ref = $2 + 0;
    # Remove any "chr" prefix for matching.
    if (substr(chrom,1,3) == "chr") {
        chrom = substr(chrom,4);
    }
    result = eps;  # default value if no valid bracket is found
    if (chrom in posList) {
        n = split(posList[chrom], p_arr, " ");
        split(gmList[chrom], gm_arr, " ");
        if (pos_ref <= p_arr[1]) {
            result = eps;
        } else {
            # Find the first index i such that pos_ref <= p_arr[i]
            i = 1;
            while (i <= n && pos_ref > p_arr[i]) {
                i++;
            }
            if (i <= n && i > 1) {
                result = gm_arr[i] - gm_arr[i-1];
            } else if (i > n && n >= 2) {
                result = gm_arr[n] - gm_arr[n-1];
            } else {
                result = eps;
            }
            if (result == 0) { result = eps; }
        }
    } else {
        result = eps;
    }
    # Print output with "chr" prefix.
    print "chr" chrom, pos_ref, result;
    fflush(stdout);
}' "$REF_FILE" | stdbuf -oL tee "$OUTPUT_FILE"

echo "Recombination rate differences saved to $OUTPUT_FILE"
