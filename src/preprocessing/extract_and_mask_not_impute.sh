#!/bin/bash

# Default values
NUM_THREADS=1  # Default number of threads

# Function to display usage
usage() {
    echo "Usage: $0 -ref_panel <reference.vcf.gz> -target_data <target.vcf.gz> -output <output_dir> [-region <chr:start-end>] [-num_threads <number>]"
    exit 1
}

# Parse command-line arguments
while [[ "$#" -gt 0 ]]; do
    case "$1" in
        -ref_panel) REFERENCE_VCF="$2"; shift 2 ;;
        -target_data) TARGET_VCF="$2"; shift 2 ;;
        -chip_target_data) CHIP_TARGET_VCF="$2"; shift 2 ;;
        -file_name) FILE_NAME="$2"; shift 2 ;;
        -genetic_map) GENETIC_MAP="$2"; shift 2 ;;
        -region) REGION="$2"; shift 2 ;;
        -output) OUTPUT_PATH="$2"; shift 2 ;;
        -num_threads) NUM_THREADS="$2"; shift 2 ;;
        *) echo "Unknown parameter: $1"; usage ;;
    esac
done

# Validate required parameters
if [[ -z "$CHIP_TARGET_VCF" || -z "$FILE_NAME" || -z "$REFERENCE_VCF" || -z "$TARGET_VCF" || -z "$OUTPUT_PATH" ]]; then
    echo "Error: Missing required arguments."
    usage
fi

# Validate required files
if [[ ! -f "$REFERENCE_VCF" ]]; then
    echo "Error: Reference VCF '$REFERENCE_VCF' not found."
    exit 1
fi

if [[ ! -f "$TARGET_VCF" ]]; then
    echo "Error: Target VCF '$TARGET_VCF' not found."
    exit 1
fi

# Ensure output directory exists
mkdir -p "$OUTPUT_PATH"

# Print execution details
echo "Running with the following parameters:"
echo "  Reference VCF: $REFERENCE_VCF"
echo "  Target VCF: $TARGET_VCF"
echo "  Chip target VCF: $CHIP_TARGET_VCF"
echo "  Region: ${REGION}"
echo "  Output Directory: $OUTPUT_PATH"
echo "  Number of Threads: $NUM_THREADS"

# Define output file names
OUTPUT_REF="$OUTPUT_PATH/sub_reference_panel.vcf.gz"
OUTPUT_VCF="$OUTPUT_PATH/ref_${FILE_NAME}.vcf.gz"
# OUPTUT_GENMAP="$OUTPUT_PATH/sub_genmap.txt"
FINAL_OUTPUT="$OUTPUT_PATH/${FILE_NAME}_missing.vcf.gz"
REGIONS_FILE="$OUTPUT_PATH/matched_variants.bed"

###############################################
# Step 1: Extract reference panel and genetic map file (region optional)
###############################################
if [[ -n "$REGION" ]]; then
    # echo "Extracting reference panel for region: $REGION"
    tabix -fp vcf "$REFERENCE_VCF"
    tabix -fp vcf "$TARGET_VCF"
    bcftools view --threads ${NUM_THREADS} -r "$REGION" -Oz -o "$OUTPUT_REF" "$REFERENCE_VCF"
    bcftools view --threads ${NUM_THREADS} -r "$REGION" -Oz -o "sub_target.vcf.gz" "$TARGET_VCF"
    tabix -fp vcf "$OUTPUT_REF"

    # chrom=$(echo "$REGION" | cut -d ':' -f 1)
    # range=$(echo "$REGION" | cut -d ':' -f 2)
    # start=$(echo "$REGION" | cut -d ':' -f 2 | cut -d '-' -f 1)
    # end=$(echo "$REGION" | cut -d '-' -f 2)
    # echo "Extracting region: chromosome $chrom, start $start, end $end from ${GENETIC_MAP}..."

    # Use awk to extract lines where the first field equals the chromosome
    # and the second field (position) is between start and end.
    #awk -v chr="$chrom" -v s="$start" -v e="$end" '($1==chr && $2>=s && $2<=e){print $0}' "$GENETIC_MAP" > "$OUPTUT_GENMAP"
    #echo "Region extracted to $OUPTUT_GENMAP"
    # Temporary file for storing positions

    echo "Extracting variant positions from sub_target.vcf.gz ..."
    bcftools query -f'%CHROM\t%POS0\t%POS\n' "sub_target.vcf.gz" > "$REGIONS_FILE"

    echo "Extracting matching variants from reference panel ..."
    echo "- bcftools view -R $REGIONS_FILE $OUTPUT_REF --threads 70 -v snps -Oz -o $OUTPUT_VCF"
    bcftools view -R "$REGIONS_FILE" "$OUTPUT_REF" -v snps --threads 70 -Oz -o "$OUTPUT_VCF" || {
      echo "Error running bcftools view:"
      exit 1
    }

    echo "Indexing output reference panel ..."
    bcftools index -f "$OUTPUT_VCF"

    # Cleanup
    rm "$REGIONS_FILE"

    echo "Extracted reference written to $OUTPUT_VCF"
else
    echo "No region specified. Using full reference panel."
    cp "$REFERENCE_VCF" "$OUTPUT_REF"
    cp "${REFERENCE_VCF}.tbi" "${OUTPUT_REF}.tbi"
    # cp "$GENETIC_MAP" "$OUTPUT_GENMAP"
    cp "${TARGET_VCF}" sub_target.vcf.gz

    echo "Extracting variant positions from sub_target.vcf.gz ..."
    bcftools query -f'%CHROM\t%POS0\t%POS\n' "sub_target.vcf.gz" > "$REGIONS_FILE"

    echo "Extracting matching variants from reference panel ..."
    echo "- bcftools view -R $REGIONS_FILE $OUTPUT_REF --threads 70 -v snps -Oz -o $OUTPUT_VCF"
    bcftools view -R "$REGIONS_FILE" "$OUTPUT_REF" -v snps --threads 70 -Oz -o "$OUTPUT_VCF" || {
      echo "Error running bcftools view:"
      exit 1
    }

    echo "Indexing output reference panel ..."
    bcftools index -f "$OUTPUT_VCF"

    # Cleanup
    rm "$REGIONS_FILE"

    echo "Extracted reference written to $OUTPUT_VCF"
fi

##########################################################
# Step 2: Identify variants present in the reference panel
#         but not in the target dataset.
##########################################################
echo "Extract GT in target data ..."
tabix -fp vcf "$CHIP_TARGET_VCF"
bcftools annotate --threads ${NUM_THREADS} -x ^FORMAT/GT "$CHIP_TARGET_VCF" -O z -o target_gt.vcf.gz
tabix -fp vcf target_gt.vcf.gz
echo "Identifying extra variants in reference (not in target)..."
# This creates a directory "temp_isec" where temp_isec/0000.vcf contains the extra variants.
bcftools isec -p temp_isec -n=1 "$OUTPUT_VCF" target_gt.vcf.gz

##########################################################
# Step 3: Reheader the extra variants and mask genotypes.
##########################################################
echo "Reheadering extra variants to match target sample names..."
# Extract target sample names into a file (one sample per line)
bcftools query -l target_gt.vcf.gz > target_samples.txt

# Reheader extra variants so they have the same sample list as the target.
# Redirect output to a new file since bcftools reheader does not support -o.
bcftools reheader -s target_samples.txt temp_isec/0000.vcf > extra_reheader.vcf

echo "Setting genotype fields to missing (./.) for extra variants..."
# Use bcftools +setGT to set all genotypes to missing (./.) for these extra variants.
bcftools +setGT extra_reheader.vcf -Ou -- -t a -n . | bcftools view -Oz -o extra_missing.vcf.gz
tabix -fp vcf extra_missing.vcf.gz
##########################################################
# Step 4: Merge the target VCF with the extra variants.
#         For variants not originally in the target, the genotypes
#         will be missing (./.).
##########################################################
echo "Merging target VCF with extra variants..."
# We use bcftools concat to combine the two VCFs.
# The "-a" option allows concatenation even if the two VCFs have non-overlapping sets of variants.
bcftools concat --threads ${NUM_THREADS} -a -Oz -o union.vcf.gz target_gt.vcf.gz extra_missing.vcf.gz

# Optional: Sort the merged VCF (ensuring proper genomic order)
echo "Sorting the merged VCF..."
bcftools sort union.vcf.gz -Oz -o "$FINAL_OUTPUT"

# Clean up temporary files
rm -r temp_isec target_samples.txt extra_reheader.vcf  target_gt.vcf.gz target_gt.vcf.gz.tbi union.vcf.gz extra_missing.vcf.gz extra_missing.vcf.gz.tbi sub_target.vcf.gz sub_target.vcf.gz.tbi ${OUTPUT_REF}
echo "Processing complete!"
echo "Extracted reference panel for GIP"
echo "$OUTPUT_VCF"
echo "Final union VCF (target data with extra variants masked as missing) saved to:"
echo "$FINAL_OUTPUT"