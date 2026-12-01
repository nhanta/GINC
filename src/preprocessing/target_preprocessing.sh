#!/bin/bash
# Default values

chr="chr{1..22} chrX"
# Function to display usage
usage() {
    echo "Usage: $0 -ref_genome_dir <path> input_dir <path> -file_name <name> -output_dir <path> -ref_panel <path> -num_al <number> -chr <name>"
    exit 1
}

# Parse command line arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
        -ref_genome_dir) ref_genome_dir="$2"; shift ;;
        -input_dir) input_dir="$2"; shift ;;
        -file_name) file_name="$2"; shift ;;
        -output_dir) output_dir="$2"; shift ;;
        -ref_panel) ref_panel="$2"; shift ;;
        -num_al) num_al="$2"; shift ;;
        -chr) chr="$2"; shift ;;
        *) echo "Unknown parameter passed: $1"; usage ;;
    esac
    shift
done

# Check if required parameters are provided
if [ -z "$ref_genome_dir" ] || [ -z "$input_dir" ]  || [ -z "$file_name" ] || [ -z "$output_dir" ] || [ -z "$ref_panel" ] || [ -z "$num_al" ]; then
    usage
fi

# Log the input parameters
echo "Running with the following parameters:"
echo "Reference genome: $ref_genome_dir"
echo "Input directory: $input_dir"
echo "Prefix name: $file_name"
echo "Output directory: $output_dir"
echo "Reference panel: $ref_panel"
echo "Number of alleles: $num_al"
echo "Chromosomes: $chr"

mkdir -p ${output_dir}

echo "Target Data Preprocessing"

log=$(readlink -f ${file_name}.log.txt)

echo "Log file: ${log}"
(
SECONDS=0
# Refer to https://www.protocols.io/run/genotype-imputation-workflow-v3-0-xbgfijw?step=7
# A comma-separated string of chrs to keep
echo "chrs=$(echo $chr | tr ' ' ',')"
chrs=$(echo $chr | tr ' ' ',')

# Find a matching file with .vcf, .vcf.gz, or .vcf.bgz
file_path=$(find "$input_dir" -type f \( -name "${file_name}.vcf" -o -name "${file_name}.vcf.gz" -o -name "${file_name}.vcf.bgz" \) | head -n 1)

# Keep only SNPs
echo "- bcftools view -v snps ${file_path} -Oz -o ${output_dir}/${file_name}_snps.vcf.gz"
bcftools view -v snps ${file_path} -Oz -o ${output_dir}/${file_name}_snps.vcf.gz

# Keep only those wanted chromosomes
echo "- bcftools view -t $chrs ${output_dir}/${file_name}_snps.vcf.gz -Oz -o ${output_dir}/${file_name}_chrfiltered.vcf.gz"

bcftools view -t $chrs ${output_dir}/${file_name}_snps.vcf.gz \
    -Oz -o ${output_dir}/${file_name}_chrfiltered.vcf.gz

# Align the alleles to the reference genome, 
# and keep only biallelic records
echo "- bcftools norm -f ${ref_genome_dir} -c ws \
    ${output_dir}/${file_name}_chrfiltered.vcf.gz -Ou | \
bcftools view -m ${num_al} -M ${num_al} \
    -Oz -o ${output_dir}/${file_name}_refcorrected.vcf.gz"

bcftools norm -f ${ref_genome_dir} -c ws \
    ${output_dir}/${file_name}_chrfiltered.vcf.gz -Ou | \
bcftools view -m ${num_al} -M ${num_al} \
    -Oz -o ${output_dir}/${file_name}_refcorrected.vcf.gz

# Replace the ID column with a CHR_POS_REF_ALT
echo "- bcftools annotate \
    --set-id '%CHROM\_%POS\_%REF\_%ALT' \
    ${output_dir}/${file_name}_refcorrected.vcf.gz \
    -Oz -o ${output_dir}/${file_name}_SNPID.vcf.gz"

bcftools annotate \
    --set-id '%CHROM\_%POS\_%REF\_%ALT' \
    ${output_dir}/${file_name}_refcorrected.vcf.gz \
    -Oz -o ${output_dir}/${file_name}_SNPID.vcf.gz

# Copy the panel sample ID file with 
# a different name to the working directory
echo " - cp ${ref_panel}/1000GP_sample_IDs.txt ${output_dir}/duplicate_sample_IDs.txt
       - cp ${ref_panel}/1000GP_imputation_all.frq ${output_dir}"

cp ${ref_panel}/1000GP_sample_IDs.txt ${output_dir}/duplicate_sample_IDs.txt
cp ${ref_panel}/1000GP_imputation_all.frq ${output_dir}

# Generate a list of chip data sample IDs, 
# keep only duplicates and 
# append to the list of panel sample IDs
echo "- bcftools query -l ${output_dir}/${file_name}_SNPID.vcf.gz | uniq -d >> ${output_dir}/duplicate_sample_IDs.txt"

bcftools query -l ${output_dir}/${file_name}_SNPID.vcf.gz | \
    uniq -d >> ${output_dir}/duplicate_sample_IDs.txt

# Exclude duplicate samples and MAC=0 variants, 
# and update AF value after sample removals.
# Finally, exclude duplicate variants
echo "- bcftools view -S ^${output_dir}/duplicate_sample_IDs.txt \
   --force-samples ${output_dir}/${file_name}_SNPID.vcf.gz -Ou | \
bcftools +fill-tags -Ou -- -t AC,AN,AF | \
bcftools norm -d none \
    -Oz -o  ${output_dir}/${file_name}_noduplicate_variants.vcf.gz"

bcftools view -S ^${output_dir}/duplicate_sample_IDs.txt \
   --force-samples ${output_dir}/${file_name}_SNPID.vcf.gz -Ou | \
bcftools +fill-tags -Ou -- -t AC,AN,AF | \
bcftools norm -d none \
    -Oz -o  ${output_dir}/${file_name}_noduplicate_variants.vcf.gz

# Remove low allele count variants 
# (redundant if they are already removed)
# we skip this step for considering rare variants

bcftools view -e 'INFO/AC<3 | (INFO/AN-INFO/AC)<3' \
    ${output_dir}/${file_name}_noduplicate_variants.vcf.gz \
    -Oz -o ${output_dir}/${file_name}_AF.vcf.gz
# cp ${output_dir}/${file_name}_noduplicate_variants.vcf.gz ${output_dir}/${file_name}_AF.vcf.gz

# Generate a tab-delimited header
echo -e 'CHR\tSNP\tREF\tALT\tAF' \
    > ${output_dir}/${file_name}_chip.frq

# Query the required fields from the VCF file 
# and append to the allele frequency file
echo "- bcftools query \
    -f '%CHROM\t%ID\t%REF\t%ALT\t%INFO/AF\n' \
    ${output_dir}/${file_name}_noduplicate_variants.vcf.gz \
    >> ${output_dir}/${file_name}_chip.frq"

bcftools query \
    -f '%CHROM\t%ID\t%REF\t%ALT\t%INFO/AF\n' \
    ${output_dir}/${file_name}_noduplicate_variants.vcf.gz \
    >> ${output_dir}/${file_name}_chip.frq

# Copy and save the given 'plot_AF.R' file and run it with:
SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
echo "- Rscript --no-save ${SCRIPT_DIR}/plot_AF.R \
    ${output_dir}/${file_name}_chip.frq \
    ${output_dir}/${file_name} \
    ${output_dir}/1000GP_imputation_all.frq \
    0.1 \
    5 \
    ${output_dir}"

Rscript --no-save ${SCRIPT_DIR}/plot_AF.R \
    ${output_dir}/${file_name}_chip.frq \
    ${output_dir}/${file_name} \
    ${output_dir}/1000GP_imputation_all.frq \
    0.1 \
    5 \
    ${output_dir}

# Sort the exclusion lists
echo "- sort -V ${output_dir}/${file_name}_exclude.txt \
        > ${output_dir}/${file_name}_exclusion1.txt
        sort -V ${output_dir}/${file_name}_nonpanel_exclude.txt \
        > ${output_dir}/${file_name}_exclusion2.txt"

sort -V ${output_dir}/${file_name}_exclude.txt \
    > ${output_dir}/${file_name}_exclusion1.txt
sort -V ${output_dir}/${file_name}_nonpanel_exclude.txt \
    > ${output_dir}/${file_name}_exclusion2.txt

# Exclude the variants showing highly discrepant AF
echo "- bcftools view -e ID=@${output_dir}/${file_name}_exclusion1.txt  \
    ${output_dir}/${file_name}_noduplicate_variants.vcf.gz \
    -Oz -o ${output_dir}/${file_name}_exclusion1.vcf.gz"

bcftools view -e ID=@${output_dir}/${file_name}_exclusion1.txt  \
    ${output_dir}/${file_name}_noduplicate_variants.vcf.gz \
    -Oz -o ${output_dir}/${file_name}_exclusion1.vcf.gz

# Exclude the variants not present in the reference panel
echo "- bcftools view -e ID=@${output_dir}/${file_name}_exclusion2.txt \
    ${output_dir}/${file_name}_exclusion1.vcf.gz \
    -Oz -o ${output_dir}/${file_name}_for_phasing_imputation.vcf.gz"

bcftools view -e ID=@${output_dir}/${file_name}_exclusion2.txt \
    ${output_dir}/${file_name}_exclusion1.vcf.gz \
    -Oz -o ${output_dir}/${file_name}_for_phasing_imputation.vcf.gz

#echo "- bcftools view -e ID=@${output_dir}/${file_name}_exclusion2.txt \
    #${output_dir}/${file_name}_noduplicate_variants.vcf.gz \
    #-Oz -o ${output_dir}/${file_name}_for_phasing_imputation.vcf.gz"

#bcftools view -e ID=@${output_dir}/${file_name}_exclusion2.txt \
    #${output_dir}/${file_name}_noduplicate_variants.vcf.gz \
    #-Oz -o ${output_dir}/${file_name}_for_phasing_imputation.vcf.gz

) |& tee -a "${log}"