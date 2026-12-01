#!/bin/bash

usage() {
    echo "Usage: $0 -vcf <vcf_file> -rare <missing_rate_rare> -moderate <missing_rate_moderate> -common <missing_rate_common> -output <output_file> -log <log_file>"
    exit 1
}

while [[ "$#" -gt 0 ]]; do
    case $1 in
        -vcf) vcf_file="$2"; shift ;;
        -rare) missing_rate_rare="$2"; shift ;;
        -moderate) missing_rate_moderate="$2"; shift ;;
        -common) missing_rate_common="$2"; shift ;;
        -output) output_file="$2"; shift ;;
        -log) log_file="$2"; shift ;;
        *) echo "Unknown parameter passed: $1"; usage ;;
    esac
    shift
done

if [ -z "$vcf_file" ] || [ -z "$missing_rate_rare" ] || [ -z "$missing_rate_moderate" ] || [ -z "$missing_rate_common" ] || [ -z "$output_file" ] || [ -z "$log_file" ]; then
    usage
fi

maf_tagged_vcf="maf_tagged.vcf.gz"
temp_vcf="temp.vcf.gz"

{
    echo "Starting script..."
    echo "VCF file: $vcf_file"
    echo "Missing rate for MAF < 0.01: $missing_rate_rare"
    echo "Missing rate for MAF 0.01-0.05: $missing_rate_moderate"
    echo "Missing rate for MAF >= 0.05: $missing_rate_common"
    echo "Output file: $output_file"
    echo "Log file: $log_file"
    echo

    # Step 1: Add MAF
    echo "Step 1: Adding MAF..."
    bcftools +fill-tags "$vcf_file" -- -t MAF | bgzip -c > "$maf_tagged_vcf"
    bcftools index "$maf_tagged_vcf"

    # Step 2: Count variants and genotypes by MAF range before generating missing data
    echo "Step 2: Counting variants and genotypes by MAF range before generating missing genotypes..."
    maf_ranges=("INFO/MAF<0.01" "INFO/MAF>=0.01 && INFO/MAF<0.05" "INFO/MAF>=0.05")
    maf_labels=("<0.01" "0.01-0.05" ">=0.05")

    echo -e "MAF_Range\tVariant_Count\tGenotype_Count (Before)"
    for i in "${!maf_ranges[@]}"; do
        count_variants=$(bcftools view -i "${maf_ranges[$i]}" "$maf_tagged_vcf" | grep -v "^#" | wc -l)
        count_genotypes=$(bcftools view -i "${maf_ranges[$i]}" "$maf_tagged_vcf" | grep -v "^#" | awk '{s+=NF-9} END {print s}')
        echo -e "${maf_labels[$i]}\t$count_variants\t$count_genotypes"
    done

    # Step 3: Apply missing genotypes based on MAF and missing rate
    echo "Step 3: Generating missing genotypes..."
    
    # Prepare the VCF for modification
    #cp "$maf_tagged_vcf" "$temp_vcf"
    #bcftools view "$maf_tagged_vcf" | grep "^#" > "$temp_vcf"
    bcftools view -h "$maf_tagged_vcf" > "$temp_vcf"

    # Process variants by MAF range
    for i in "${!maf_ranges[@]}"; do
        echo "Processing MAF range: ${maf_labels[$i]}"
        
        # Calculate genotypes to hide based on the rate
        count_genotypes=$(bcftools view -i "${maf_ranges[$i]}" "$maf_tagged_vcf" | grep -v "^#" | awk '{s+=NF-9} END {print s}')
        
        # Determine the missing genotypes count based on the rate
        if [ "$i" -eq 0 ]; then
            hide_genotypes=$(echo "$count_genotypes * $missing_rate_rare" | bc)
        elif [ "$i" -eq 1 ]; then
            hide_genotypes=$(echo "$count_genotypes * $missing_rate_moderate" | bc)
        elif [ "$i" -eq 2 ]; then
            hide_genotypes=$(echo "$count_genotypes * $missing_rate_common" | bc)
        fi
        
        echo "Number of missing genotypes: " $hide_genotypes

        # Apply genotype missingness based on MAF ranges
        # Process the VCF file and apply genotype missingness
        bcftools view -i "${maf_ranges[$i]}" "$maf_tagged_vcf" | \
        awk -v rate="$hide_genotypes" '
        BEGIN {
            srand();  # Seed the random number generator
            total_missing_count = 0;  # Global counter for all lines
            missing_target = int(rate);  # Set the target number of missing genotypes
        }

        {
            if ($0 ~ /^#/) {
                next;
            }

            # Extract genotype data (columns 10 onward)
            geno_data = substr($0, index($0, $10));
            n_genotypes = split(geno_data, genotypes, "\t");

            # Store metadata and genotype information
            metadata[NR] = substr($0, 1, index($0, $10) - 1);
            n_genotypes_per_line[NR] = n_genotypes;
            for (i = 1; i <= n_genotypes; i++) {
                all_genotypes[NR, i] = genotypes[i];
            }
            line_numbers[NR] = NR;
        }

        END {
            # Randomly set genotypes to missing (./.) until target rate is met
            while (total_missing_count < missing_target) {
                line_idx = int(rand() * NR) + 1;  # Random line index
                geno_idx = int(rand() * n_genotypes_per_line[line_idx]) + 1;  # Random genotype index

                if (all_genotypes[line_idx][geno_idx] != "./." &&
                    all_genotypes[line_idx][geno_idx] != ".|." &&
                    all_genotypes[line_idx][geno_idx] != ".") {
                    all_genotypes[line_idx, geno_idx] = "./.";  # Set genotype to missing
                    total_missing_count++;
                }
            }

            # Reconstruct and print updated VCF
            for (ln in line_numbers) {
                new_geno = "";
                for (j = 1; j <= n_genotypes_per_line[ln]; j++) {
                    new_geno = new_geno all_genotypes[ln, j] "\t";
                }
                print metadata[ln] new_geno;
            }
        }' >> "$temp_vcf"

    done

    # Step 4: Sort and compress the resulting VCF file
    echo "Step 4: Sorting and compressing the output VCF file..."
    # Sort the VCF file by chromosome and position
    bcftools sort "$temp_vcf" -Oz -o "$temp_vcf"
    mv "$temp_vcf" "$output_file"
    #bcftools index "$output_file"
    tabix -p vcf "$output_file"

    # Step 5: Count variants and genotypes by MAF range after generating missing genotypes
    echo "Step 5: Counting variants and genotypes by MAF range after generating missing genotypes..."
    echo -e "MAF_Range\tVariant_Count\tGenotype_Count (After)"
    for i in "${!maf_ranges[@]}"; do
        count_variants=$(bcftools view -i "${maf_ranges[$i]}" "$output_file" | grep -v "^#" | wc -l)
        count_genotypes=$(bcftools view -i "${maf_ranges[$i]}" "$output_file" | grep -v "^#" | awk '{s+=NF-9} END {print s}')
        echo -e "${maf_labels[$i]}\t$count_variants\t$count_genotypes"
    done

    echo "Script finished. Output VCF: $output_file"
    rm "$maf_tagged_vcf" "${maf_tagged_vcf}.csi"
} |& tee "$log_file"