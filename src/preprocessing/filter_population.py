import pandas as pd
from utils import read_vcf, save_vcf
import argparse


def clean_sample_names(data):
    """Clean sample names by stripping newline characters."""
    clean_columns = {col: col.strip() for col in data.columns}
    return data.rename(columns=clean_columns, inplace=False)


def extract_vcf_header(vcf_path):
    """
    Extracts the header lines from a VCF file.

    Parameters:
        vcf_path (str): Path to the VCF file.

    Returns:
        str: The header lines as a single string.
    """
    header_lines = []
    with open(vcf_path, "r") as file:
        for line in file:
            if line.startswith("#"):
                header_lines.append(line)
            else:
                break  # Stop reading once non-header lines start
    return "".join(header_lines)


def print_population_statistics(pop_name, intersection, geno_data):
    """Print the number of individuals in the given population."""
    print(f"Number of {pop_name}: {len(intersection)}")


def prepare_and_save(geno, data, population, output_path, header):
    """Generate missing and original data VCF files for a population."""
    ori_data = pd.concat([data.iloc[:, :9], gn], axis=1)
    save_vcf(ori_data, f"{output_path}.{population}.vcf", header)

def main(args):
    vcf_path = f"{args.data_path}/{args.data_name}.vcf"
    meta_path = f"{args.data_path}/igsr-1000 genomes on grch38.tsv"

    print("\n" + "=" * 80)
    print("|                                DATA PREPARATION                           |")
    print("=" * 80 + "\n")
    print("Importing data (this may take several minutes)...\n")

    # Load header
    header = extract_vcf_header(vcf_path)

    # Load original data
    data = read_vcf(vcf_path)
    data = clean_sample_names(data)  # Remove trailing newline characters
    geno = data.iloc[:, 9:]
    print(f"Number of all populations: {geno.shape[1]}")

    # Load metadata
    meta_data = pd.read_csv(meta_path, sep="\t")
    # superpop_codes = ['AFR', 'AMR', 'EAS', 'EUR', 'SAS']
    superpop_codes = ['EAS', 'SAS']
    geno_by_pop = {}

    # Filter populations

    pop_samples = meta_data["Sample name"][meta_data["Superpopulation code"] == 'EAS' and meta_data["Superpopulation code"] == 'SAS']
    pop_intersection = set(pop_samples).intersection(geno.columns)
    geno_by_pop['AS'] = geno.loc[:, list(pop_intersection)]

    print("\n" + "*" * 40 + " SAVING " + "*" * 40)

    # Save data for each population and overall

    output_path = f"{args.data_path}/{args.data_name}"
    prepare_and_save(geno_by_pop[pop], data, rate, pop, output_path, header)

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
