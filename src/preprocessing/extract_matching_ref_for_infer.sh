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
        -file_name) FILE_NAME="$2"; shift 2 ;;
        -region) REGION="$2"; shift 2 ;;
        -output) OUTPUT_FILE="$2"; shift 2 ;;
        -num_threads) NUM_THREADS="$2"; shift 2 ;;
        *) echo "Unknown parameter: $1"; usage ;;
    esac
done

# Validate required parameters
if [[ -z "$REFERENCE_VCF" || -z "$TARGET_VCF" || -z "$OUTPUT_FILE" ]]; then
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
# mkdir -p "$OUTPUT_PATH"

# Print execution details
echo "Running with the following parameters:"
echo "  Reference VCF: $REFERENCE_VCF"
echo "  Target VCF: $TARGET_VCF"
echo "  Region: ${REGION}"
echo "  Output File: $OUTPUT_FILE"
echo "  Number of Threads: $NUM_THREADS"

# Define output file names
OUTPUT_REF="$OUTPUT_FILE"

###############################################
# Step 1: Extract reference panel and genetic map file (region optional)
###############################################
if [[ -n "$REGION" ]]; then
    echo "Extracting reference and target data for region: $REGION"
    tabix -fp vcf "$REFERENCE_VCF"
    tabix -fp vcf "$TARGET_VCF"
    bcftools view --threads ${NUM_THREADS} -r "$REGION" -Oz -o "sub_target.vcf.gz" "$TARGET_VCF"
    bcftools view --threads ${NUM_THREADS} -r "$REGION" -Oz -o "sub_ref.vcf.gz" "$REFERENCE_VCF"

else
    echo "No region specified. Using full reference panel."
    cp "$REFERENCE_VCF" "sub_ref.vcf.gz"
    cp "${TARGET_VCF}" "sub_target.vcf.gz"
fi

##########################################################
# Step 2: Identify variants present in the target dataset
#         but not in the reference panel.
##########################################################
echo "Extract GT in reference panel ..."
tabix -fp vcf "sub_target.vcf.gz"
tabix -fp vcf "sub_ref.vcf.gz"

echo "Identifying extra variants in targret (not in reference)..."
# This creates a directory "temp_isec" where temp_isec/0000.vcf contains the extra variants.
bcftools isec -p temp_isec sub_target.vcf.gz sub_ref.vcf.gz

##########################################################
# Step 3: Create 0|0 for genotype only in target
##########################################################
echo "Get header (including FORMAT and sample columns)"
bcftools view -h sub_ref.vcf.gz > tmp_header.vcf
echo "Count the number of samples"
NUM_SAMPLES=$(bcftools query -l sub_ref.vcf.gz | wc -l)

echo "Create body and set genotype fields to 0|0 for extra variants..."
bcftools query -f '%CHROM\t%POS\t%ID\t%REF\t%ALT\t%QUAL\t%FILTER\t%INFO\n' temp_isec/0000.vcf | \
awk -v nsamp="$NUM_SAMPLES" 'BEGIN{OFS="\t"}{
  gt=".|.";
  for(i=1;i<nsamp;i++){gt=gt"\t.|."}
  print $1,$2,$3,$4,$5,".",".",".","GT",gt
}' > tmp_body.vcf

echo "Combine header + body"
cat tmp_header.vcf tmp_body.vcf | bgzip -c > extra_ref.vcf.gz
tabix -fp vcf extra_ref.vcf.gz

##########################################################
# Step 4: Merge the common VCF with the extra variants.
#         For variants not originally in the reference, the genotypes
#         will be (0|0).
##########################################################
echo "Merging common VCF with extra variants..."
# We use bcftools concat to combine the two VCFs.
# The "-a" option allows concatenation even if the two VCFs have non-overlapping sets of variants.
bgzip -f temp_isec/0003.vcf
bcftools index -f temp_isec/0003.vcf.gz
bcftools concat --threads ${NUM_THREADS} -a -Oz -o union.vcf.gz temp_isec/0003.vcf.gz extra_ref.vcf.gz

# Optional: Sort the merged VCF (ensuring proper genomic order)
echo "Sorting the merged VCF..."
bcftools sort union.vcf.gz -Oz -o "$OUTPUT_REF"
tabix -fp vcf "$OUTPUT_REF"
# Clean up temporary files
rm -r tmp_header.vcf tmp_body.vcf temp_isec  union.vcf.gz extra_ref.vcf.gz extra_ref.vcf.gz.tbi sub_target.vcf.gz sub_target.vcf.gz.tbi sub_ref.vcf.gz sub_ref.vcf.gz.tbi # ref_samples.txt extra_reheader.vcf
echo "Processing complete!"
echo "Reference panel saved to:"
echo "$OUTPUT_REF"
