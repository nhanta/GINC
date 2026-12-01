import subprocess
import sys
import pandas as pd
import numpy as np
import os
from scipy.interpolate import interp1d

def run_bcftools_query(vcf_file, output_file):
    """Extracts chromosome and position from a VCF file using bcftools."""
    print(f"Extracting positions from {vcf_file} using bcftools...")

    command = f"bcftools query -f '%CHROM\\t%POS\\n' {vcf_file} | sort -k1,1 -k2,2n > {output_file}"
    subprocess.run(command, shell=True, check=True)

    if os.path.exists(output_file):
        print(f"✅ Extracted SNP positions saved to {output_file}")
    else:
        print(f"❌ Error: {output_file} not created.")
        sys.exit(1)

def extract_target_positions(target_vcf, output_file):
    """Extract SNP positions from the target VCF using bcftools."""
    print(f"Extracting positions from {target_vcf}...")
    command = f"bcftools query -f '%CHROM\\t%POS\\n' {target_vcf} | sort -k2,2n > {output_file}"
    subprocess.run(command, shell=True, check=True)
    print(f"Target positions saved to {output_file}")

def fill_missing_genetic_map(genetic_map_file, target_positions_file, output_file):
    """Fill missing genetic map values by interpolation."""
    print("Loading genetic map...")
    genetic_map = pd.read_csv(genetic_map_file, sep='\s+')
    genetic_map["chr"] = ["chr"] + genetic_map["chr"].astype(str)
    print("Loading target positions...")
    target_positions = pd.read_csv(target_positions_file, sep='\t', header=None, 
                                   names=["chr", "position"])
    print("Merging and interpolating missing values...")
    merged = pd.merge(target_positions, genetic_map, on=["chr", "position"], how="left").sort_values(by=["chr", "position"])

    # Interpolate within each chromosome using 'position' as the reference
    # Apply the function and update the DataFrame
    merged = merged.groupby("chr", group_keys=False).apply(interpolate_genetic_map)

    # Fill remaining NaNs with closest known values
    merged.fillna(method="ffill", inplace=True)
    merged.fillna(method="bfill", inplace=True)

    # Save output
    merged.to_csv(output_file, sep='\t', index=False, header=False)
    print(f"Saved filled genetic map to {output_file}")

def interpolate_genetic_map(group):
    group = group.sort_values("position").reset_index(drop=True)  # Sort positions

    for i in range(1, len(group)):  # Start from index 1
        if pd.isna(group.loc[i, "Genetic_Map(cM)"]):  # If missing, interpolate
            prev_position = group.loc[i - 1, "position"]
            prev_value = group.loc[i - 1, "Genetic_Map(cM)"]

            if prev_value == 0:  # Avoid division by zero
                continue

            new_position = group.loc[i, "position"]

            # Apply the given formula
            x = prev_value * (1 + (new_position - prev_position) / prev_position)
            group.loc[i, "Genetic_Map(cM)"] = x

    return group


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python fill_genetic_map.py <genetic_map.txt> <target.vcf.gz> <output_filled_map.txt>")
        sys.exit(1)

    genetic_map_file = sys.argv[1]
    target_vcf_file = sys.argv[2]
    output_file = sys.argv[3]

    target_positions_file = "target_positions.txt"

    run_bcftools_query(target_vcf_file, target_positions_file)
    fill_missing_genetic_map(genetic_map_file, target_positions_file, output_file)

    print("✅ Genetic map filling complete!")
