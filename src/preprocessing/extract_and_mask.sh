#!/bin/bash

# Default values
NUM_THREADS=1

usage() {
    echo "Usage: $0 -ref_panel <reference.vcf.gz> -target_data <target.vcf.gz> -output <output_dir> [-region <chr:start-end>] [-num_threads <number>]"
    exit 1
}

# Keep VCF rows whose CHROM POS REF ALT appear in allele_tsv
filter_vcf_by_allele_list() {
    local in_vcf="$1"
    local allele_tsv="$2"
    local out_vcf="$3"
    {
        bcftools view -h "$in_vcf"
        bcftools view -H "$in_vcf" | awk -F'\t' -v OFS='\t' '
            NR==FNR {
                key[$1 SUBSEP $2 SUBSEP $3 SUBSEP $4]=1
                next
            }
            {
                k=$1 SUBSEP $2 SUBSEP $4 SUBSEP $5
                if (k in key) print
            }
        ' "$allele_tsv" -
    } | bcftools view --threads "${NUM_THREADS}" -Oz -o "$out_vcf"
}

while [[ "$#" -gt 0 ]]; do
    case "$1" in
        -ref_panel) REFERENCE_VCF="$2"; shift 2 ;;
        -target_data) TARGET_VCF="$2"; shift 2 ;;
        -genetic_map) GENETIC_MAP="$2"; shift 2 ;;
        -region) REGION="$2"; shift 2 ;;
        -output) OUTPUT_PATH="$2"; shift 2 ;;
        -num_threads) NUM_THREADS="$2"; shift 2 ;;
        *) echo "Unknown parameter: $1"; usage ;;
    esac
done

if [[ -z "$REFERENCE_VCF" || -z "$TARGET_VCF" || -z "$OUTPUT_PATH" ]]; then
    echo "Error: Missing required arguments."
    usage
fi

if [[ ! -f "$REFERENCE_VCF" ]]; then
    echo "Error: Reference VCF '$REFERENCE_VCF' not found."
    exit 1
fi

if [[ ! -f "$TARGET_VCF" ]]; then
    echo "Error: Target VCF '$TARGET_VCF' not found."
    exit 1
fi

OUTPUT_PATH="${OUTPUT_PATH%/}"
mkdir -p "$OUTPUT_PATH"

TARGET_BASENAME=$(basename "$TARGET_VCF")
TARGET_BASENAME="${TARGET_BASENAME%.vcf.gz}"
TARGET_BASENAME="${TARGET_BASENAME%.vcf}"

OUTPUT_REF="$OUTPUT_PATH/Ref_${TARGET_BASENAME}.vcf.gz"
FINAL_OUTPUT="$OUTPUT_PATH/${TARGET_BASENAME}_masked.vcf.gz"
TMP_TARGET="$OUTPUT_PATH/.tmp_${TARGET_BASENAME}_target.vcf.gz"
TMP_TARGET_GT="$OUTPUT_PATH/.tmp_${TARGET_BASENAME}_target_gt.vcf.gz"
TMP_TARGET_MATCHED="$OUTPUT_PATH/.tmp_${TARGET_BASENAME}_target_matched.vcf.gz"
TMP_UNION="$OUTPUT_PATH/.tmp_${TARGET_BASENAME}_union.vcf.gz"
REF_ALLELES="$OUTPUT_PATH/.tmp_${TARGET_BASENAME}_ref_alleles.tsv"
TARGET_ALLELES="$OUTPUT_PATH/.tmp_${TARGET_BASENAME}_target_alleles.tsv"
COMMON_ALLELES="$OUTPUT_PATH/.tmp_${TARGET_BASENAME}_common_alleles.tsv"
REFONLY_ALLELES="$OUTPUT_PATH/.tmp_${TARGET_BASENAME}_refonly_alleles.tsv"

echo "Running with the following parameters:"
echo "  Reference VCF: $REFERENCE_VCF"
echo "  Target VCF: $TARGET_VCF"
echo "  Region: ${REGION:-<full>}"
echo "  Output Directory: $OUTPUT_PATH"
echo "  Reference output: $OUTPUT_REF"
echo "  Target output: $FINAL_OUTPUT"
echo "  Number of Threads: $NUM_THREADS"

###############################################
# Step 1: Extract reference panel and target (region optional)
###############################################
if [[ -n "$REGION" ]]; then
    echo "Extracting reference panel and target for region: $REGION"
    tabix -fp vcf "$REFERENCE_VCF"
    tabix -fp vcf "$TARGET_VCF"
    bcftools view --threads "${NUM_THREADS}" -r "$REGION" -Oz -o "$OUTPUT_REF" "$REFERENCE_VCF"
    bcftools view --threads "${NUM_THREADS}" -r "$REGION" -Oz -o "$TMP_TARGET" "$TARGET_VCF"
else
    echo "No region specified. Using full VCFs."
    cp "$REFERENCE_VCF" "$OUTPUT_REF"
    if [[ -f "${REFERENCE_VCF}.tbi" ]]; then
        cp "${REFERENCE_VCF}.tbi" "${OUTPUT_REF}.tbi"
    else
        tabix -fp vcf "$OUTPUT_REF"
    fi
    cp "$TARGET_VCF" "$TMP_TARGET"
    if [[ -f "${TARGET_VCF}.tbi" ]]; then
        cp "${TARGET_VCF}.tbi" "${TMP_TARGET}.tbi"
    fi
    if [[ -n "$GENETIC_MAP" && -f "$GENETIC_MAP" ]]; then
        cp "$GENETIC_MAP" "$OUTPUT_PATH/genmap_${TARGET_BASENAME}.txt"
    fi
fi

tabix -fp vcf "$OUTPUT_REF"
tabix -fp vcf "$TMP_TARGET"

bcftools query -f'%CHROM\t%POS\t%REF\t%ALT\n' "$OUTPUT_REF" | LC_ALL=C sort -u > "$REF_ALLELES"

##########################################################
# Step 2: GT only; keep target rows matching reference alleles
##########################################################
echo "Extracting GT from target..."
bcftools annotate --threads "${NUM_THREADS}" -x ^FORMAT/GT -c FORMAT "$TMP_TARGET" -Oz -o "$TMP_TARGET_GT" 2>/dev/null \
    || bcftools view --threads "${NUM_THREADS}" "$TMP_TARGET" -Oz -o "$TMP_TARGET_GT"
tabix -fp vcf "$TMP_TARGET_GT"

bcftools query -f'%CHROM\t%POS\t%REF\t%ALT\n' "$TMP_TARGET_GT" | LC_ALL=C sort -u > "$TARGET_ALLELES"
comm -12 "$REF_ALLELES" "$TARGET_ALLELES" > "$COMMON_ALLELES"
comm -23 "$REF_ALLELES" "$TARGET_ALLELES" > "$REFONLY_ALLELES"

TARGET_N=$(bcftools view -H "$TMP_TARGET" | wc -l)
COMMON_N=$(wc -l < "$COMMON_ALLELES")
DROPPED_TARGET_ONLY=$((TARGET_N - COMMON_N))
echo "Keeping ${COMMON_N} target record(s) that exactly match a reference allele..."
if [[ "$DROPPED_TARGET_ONLY" -gt 0 ]]; then
    echo "Dropped ${DROPPED_TARGET_ONLY} target record(s) not matching any reference allele."
fi

filter_vcf_by_allele_list "$TMP_TARGET_GT" "$COMMON_ALLELES" "$TMP_TARGET_MATCHED.vcf.gz"
tabix -fp vcf "$TMP_TARGET_MATCHED.vcf.gz"

##########################################################
# Step 3: Reference alleles absent from target -> mask GT as missing
##########################################################
REFONLY_N=$(wc -l < "$REFONLY_ALLELES")
bcftools query -l "$TMP_TARGET_GT" > "$OUTPUT_PATH/.tmp_target_samples.txt"

if [[ "$REFONLY_N" -gt 0 ]]; then
    echo "Adding ${REFONLY_N} reference allele(s) missing from target (GT ./.)..."
    filter_vcf_by_allele_list "$OUTPUT_REF" "$REFONLY_ALLELES" "${OUTPUT_PATH}/.tmp_refonly_records.vcf.gz"
    tabix -fp vcf "${OUTPUT_PATH}/.tmp_refonly_records.vcf.gz"
    bcftools reheader -s "$OUTPUT_PATH/.tmp_target_samples.txt" "${OUTPUT_PATH}/.tmp_refonly_records.vcf.gz" \
        | bcftools +setGT - -Ou -- -t a -n . \
        | bcftools view -Oz -o "$OUTPUT_PATH/.tmp_extra_missing.vcf.gz"
    tabix -fp vcf "$OUTPUT_PATH/.tmp_extra_missing.vcf.gz"
    HAS_EXTRA=1
else
    echo "No reference-only alleles to add."
    HAS_EXTRA=0
fi

##########################################################
# Step 4: Merge, sort -> final output (same variant set as reference)
##########################################################
echo "Merging matched target with reference-only alleles..."
if [[ "$HAS_EXTRA" -eq 1 ]]; then
    bcftools concat --threads "${NUM_THREADS}" -a -Oz -o "$TMP_UNION" "$TMP_TARGET_MATCHED.vcf.gz" "$OUTPUT_PATH/.tmp_extra_missing.vcf.gz"
else
    cp "$TMP_TARGET_MATCHED.vcf.gz" "$TMP_UNION"
fi

echo "Sorting merged VCF..."
bcftools sort "$TMP_UNION" -Oz -o "$FINAL_OUTPUT"
tabix -fp vcf "$FINAL_OUTPUT"

REF_N=$(bcftools view -H "$OUTPUT_REF" | wc -l)
TGT_N=$(bcftools view -H "$FINAL_OUTPUT" | wc -l)
echo "Variant counts: reference=${REF_N}, target_masked=${TGT_N}"
if [[ "$REF_N" -ne "$TGT_N" ]]; then
    echo "ERROR: variant counts differ (expected ${REF_N}, got ${TGT_N})." >&2
    echo "  common alleles: ${COMMON_N}, reference-only added: ${REFONLY_N}" >&2
    exit 1
fi

# Clean up temporary files
rm -f "$OUTPUT_PATH/.tmp_target_samples.txt" \
    "$OUTPUT_PATH/.tmp_refonly_records.vcf.gz" \
    "$OUTPUT_PATH/.tmp_refonly_records.vcf.gz.tbi" \
    "$OUTPUT_PATH/.tmp_extra_missing.vcf.gz" \
    "$OUTPUT_PATH/.tmp_extra_missing.vcf.gz.tbi" \
    "$REF_ALLELES" "$TARGET_ALLELES" "$COMMON_ALLELES" "$REFONLY_ALLELES" \
    "$TMP_TARGET" "${TMP_TARGET}.tbi" \
    "$TMP_TARGET_GT" "${TMP_TARGET_GT}.tbi" \
    "$TMP_TARGET_MATCHED.vcf.gz" "${TMP_TARGET_MATCHED.vcf.gz}.tbi" \
    "$TMP_UNION" "${TMP_UNION}.tbi"

echo "Processing complete!"
echo "  Reference panel: $OUTPUT_REF"
echo "  Masked target:   $FINAL_OUTPUT"
