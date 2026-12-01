import pandas as pd
from utils import read_vcf, save_vcf
import argparse

def update_header_samples(header, new_samples):
    """
    Replace the last header line (#CHROM ...) with updated sample list.
    """
    lines = header.strip().split("\n")
    # Find the #CHROM line
    chrom_idx = None
    for i, line in enumerate(lines):
        if line.startswith("#CHROM"):
            chrom_idx = i
            break

    if chrom_idx is None:
        raise ValueError("Header missing #CHROM line")

    # Construct new #CHROM line
    fixed_cols = [
        "#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT"
    ]
    new_header_line = "\t".join(fixed_cols + list(new_samples))

    # Replace
    lines[chrom_idx] = new_header_line

    return "\n".join(lines) + "\n"


def clean_sample_names(data):
    """Clean sample names by stripping newline and whitespace characters."""
    clean_columns = {col: col.strip() for col in data.columns}
    return data.rename(columns=clean_columns, inplace=False)


def extract_vcf_header(vcf_path):
    """
    Extracts the header lines from a VCF file.
    """
    header_lines = []
    with open(vcf_path, "r") as file:
        for line in file:
            if line.startswith("#"):
                header_lines.append(line)
            else:
                break
    return "".join(header_lines)


def print_population_statistics(pop_name, sample_ids):
    """Print the number of individuals in the given population."""
    print(f"Number of {pop_name}: {len(sample_ids)}")


def prepare_and_save(geno, data, population, output_path, header):
    """Save VCF for selected population."""
    ori_data = pd.concat([data.iloc[:, :9], geno], axis=1)
    save_vcf(ori_data, f"{output_path}.{population}.vcf", header)


def main(args):
    vcf_path = f"{args.data_path}/{args.data_name}.vcf"
    meta_path = f"{args.data_path}/igsr-1000 genomes on grch38.tsv"

    print("\n" + "=" * 80)
    print("|                                DATA PREPARATION                           |")
    print("=" * 80 + "\n")
    print("Importing data (this may take several minutes)...\n")

    # ------------------------------
    # Load VCF header + main data
    # ------------------------------
    header = extract_vcf_header(vcf_path)

    data = read_vcf(vcf_path)
    data = clean_sample_names(data)
    geno = data.iloc[:, 9:]

    print(f"Total number of samples in VCF: {geno.shape[1]}")

    # ------------------------------
    # Load metadata
    # ------------------------------
    meta_data = pd.read_csv(meta_path, sep="\t")

    # Clean metadata
    meta_data["Superpopulation code"] = meta_data["Superpopulation code"].astype(str).str.strip()
    meta_data["Sample name"] = meta_data["Sample name"].astype(str).str.strip()

    # ------------------------------
    # Filter EXACT populations EAS and SAS
    # ------------------------------
    target_pops = ["EAS", "SAS"]

    pop_samples = meta_data.loc[
        meta_data["Superpopulation code"].isin(target_pops),
        "Sample name"
    ]

    # ------------------------------
    # Intersection between metadata samples and VCF samples
    # ------------------------------
    pop_intersection = sorted(set(pop_samples).intersection(geno.columns))

    print_population_statistics("AS (EAS+SAS)", pop_intersection)

    # Update header
    header = update_header_samples(header, pop_intersection)
    print(f"Samples labeled EAS or SAS in metadata: {len(pop_samples)}")

    # Extract genotype matrix for selected population
    geno_selected = geno.loc[:, pop_intersection]

    # ------------------------------
    # Save VCF for selected population
    # ------------------------------
    print("\n" + "*" * 40 + " SAVING " + "*" * 40)

    output_path = f"{args.data_path}/{args.data_name}"
    prepare_and_save(geno_selected, data, "AS", output_path, header)

    print("\n" + "*" * 40 + " FINISHED " + "*" * 40)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog='GIP',
        description='Data preparation for genotype imputation',
        epilog='Use this tool to generate population-specific missing genotype data'
    )
    parser.add_argument('data_path', metavar='p', type=str, help='Path to the data folder')
    parser.add_argument('data_name', metavar='n', type=str, help='Prefix for the data file name')
    args = parser.parse_args()
    main(args)
