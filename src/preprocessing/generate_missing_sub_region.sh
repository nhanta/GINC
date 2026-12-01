#!/bin/bash

usage() {
    echo "Usage: $0 -vcf <vcf_file> -bed <missing_regions.bed> -rate <missing_rate> -output <output_file> -log <log_file>"
    exit 1
}

while [[ "$#" -gt 0 ]]; do
    case $1 in
        -vcf) vcf_file="$2"; shift ;;
        -bed) bed_file="$2"; shift ;;
        -rate) missing_rate="$2"; shift ;;
        -output) output_file="$2"; shift ;;
        -log) log_file="$2"; shift ;;
        *) echo "Unknown parameter passed: $1"; usage ;;
    esac
    shift
done

if [ -z "$vcf_file" ] || [ -z "$bed_file" ] || [ -z "$missing_rate" ] || [ -z "$output_file" ] || [ -z "$log_file" ]; then
    usage
fi

temp_vcf="temp.vcf"
missing_sites_vcf="missing_regions.vcf"
kept_sites_vcf="kept_regions.vcf"

{
    echo "Starting script..."
    echo "VCF file: $vcf_file"
    echo "BED file (missing regions): $bed_file"
    echo "Missing rate: $missing_rate"
    echo "Output file: $output_file"
    echo

    # Step 1: Extract VCF header
    bcftools view -h "$vcf_file" > "$temp_vcf"

    # Step 2: Extract VCF records within the BED regions
    bcftools view -R "$bed_file" "$vcf_file" > "$missing_sites_vcf"

    # Step 3: Extract records outside the BED regions
    # bcftools view -T ^"$bed_file" "$vcf_file" > "$kept_sites_vcf"

    # Step 4: Introduce missing genotypes in selected regions
    echo "Applying missing genotypes in selected regions..."

    awk -v rate="$missing_rate" '
    BEGIN {
        srand();
    }

    /^#/ { next }

    {
        meta = ""
        for (i = 1; i <= 9; i++) {
            meta = meta $i "\t"
        }
        n_genotypes = NF - 9
        total = 0
        for (i = 10; i <= NF; i++) {
            geno[i-9] = $i
            if (geno[i-9] != "./." && geno[i-9] != ".|.") total++
        }

        n_missing = int(rate * total)
        count = 0
        while (count < n_missing) {
            r = int(rand() * n_genotypes) + 1
            if (geno[r] != "./." && geno[r] != ".|.") {
                geno[r] = "./."
                count++
            }
        }

        printf "%s", meta
        for (i = 1; i <= n_genotypes; i++) {
            printf "%s", geno[i]
            if (i < n_genotypes) printf "\t"; else printf "\n"
        }
    }' "$missing_sites_vcf" >> "$temp_vcf"

    # Step 5: Merge with unmodified regions
    # grep -v "^#" "$kept_sites_vcf" >> "$temp_vcf"

    # Step 6: Sort and compress
    echo "Sorting and compressing final VCF..."
    bcftools sort "$temp_vcf" -Oz -o "$output_file"
    tabix -p vcf "$output_file"

    echo "Script finished. Output VCF: $output_file"
    rm "$temp_vcf" "$missing_sites_vcf" # "$kept_sites_vcf"
} |& tee "$log_file"
