#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compare allele frequencies (AF) between imputed and WGS VCF files.
Supports region filtering (e.g., chr7:101548413-105629677).
Detect rare variants (AF < 0.0001) in imputed data and visualize correlation.
"""

import pandas as pd
from cyvcf2 import VCF
import argparse
import os
import matplotlib.pyplot as plt
import numpy as np


def extract_af(vcf_path, label, region=None):
    """
    Extract (CHROM, POS, REF, ALT, AF) from a compressed VCF file (.vcf.gz).
    If 'region' is provided, only variants within that region are read.
    Returns a pandas DataFrame.
    """
    print(f"Reading {label} VCF: {vcf_path}")
    if region:
        print(f"  → Restricting to region: {region}")

    vcf = VCF(vcf_path)
    records = []

    # ✅ Iterate over region if provided
    iterator = vcf(region) if region else vcf

    for v in iterator:
        af = v.INFO.get("AF")
        if af is None:
            continue
        # AF có thể là list => lấy phần tử đầu tiên
        if isinstance(af, (list, tuple)):
            af = af[0]
        records.append((v.CHROM, v.POS, v.REF, v.ALT[0], af))

    df = pd.DataFrame(records, columns=["CHROM", "POS", "REF", "ALT", f"AF_{label}"])
    print(f"  → Extracted {len(df)} variants from {label}")
    return df


def main(imputed_vcf, wgs_vcf, output_csv, output_plot, region=None):
    df_imp = extract_af(imputed_vcf, "imputed", region)
    df_wgs = extract_af(wgs_vcf, "wgs", region)

    # Merge theo CHROM + POS + REF + ALT
    merged = df_imp.merge(df_wgs, on=["CHROM", "POS", "REF", "ALT"], how="left")

    # Lọc biến thể hiếm trong imputed
    rare = merged[merged["AF_imputed"] < 1e-4]
    missing = rare[rare["AF_wgs"].isna()]
    exist = rare[~rare["AF_wgs"].isna()]

    # In thống kê
    print("\n===== Summary =====")
    print(f"Total variants in imputed: {len(df_imp)}")
    print(f"Rare variants (AF < 0.0001): {len(rare)}")
    print(f"Rare variants found in WGS: {len(exist)}")
    print(f"Rare variants missing in WGS: {len(missing)}")
    if len(rare) > 0:
        print(f"Existence rate: {len(exist) / len(rare) * 100:.2f}%")

    # Xuất ra CSV
    merged.to_csv(output_csv, index=False)
    print(f"\nDetailed comparison saved to: {os.path.abspath(output_csv)}")

    # ===========================
    # 📊 Visualization: AF scatter
    # ===========================
    df_plot = merged.dropna(subset=["AF_wgs"])
    if len(df_plot) > 0:
        plt.figure(figsize=(7, 6))
        plt.scatter(
            df_plot["AF_wgs"],
            df_plot["AF_imputed"],
            s=10,
            alpha=0.5,
            c="royalblue",
            edgecolors="none"
        )
        plt.xscale("log")
        plt.yscale("log")
        plt.xlabel("WGS AF (log scale)")
        plt.ylabel("Imputed AF (log scale)")
        plt.title(f"AF Comparison: Imputed vs WGS\n{region if region else ''}")

        lims = [
            np.min([plt.xlim()[0], plt.ylim()[0]]),
            np.max([plt.xlim()[1], plt.ylim()[1]]),
        ]
        plt.plot(lims, lims, "k--", alpha=0.6, label="y = x (perfect match)")
        plt.legend()
        plt.grid(True, which="both", linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(output_plot, dpi=300)
        print(f"Plot saved to: {os.path.abspath(output_plot)}")
    else:
        print("No overlapping variants found for plotting.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare AF between imputed and WGS VCFs (with optional region filter)")
    parser.add_argument("--imputed", required=True, help="Path to imputed VCF (.vcf.gz)")
    parser.add_argument("--wgs", required=True, help="Path to WGS VCF (.vcf.gz)")
    parser.add_argument("--out", default="af_comparison.csv", help="Output CSV file name")
    parser.add_argument("--plot", default="af_comparison_plot.png", help="Output plot file name")
    parser.add_argument("--region", default=None, help="Genomic region (e.g. 'chr7:101548413-105629677')")
    args = parser.parse_args()

    main(args.imputed, args.wgs, args.out, args.plot, args.region)
