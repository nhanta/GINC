#!/usr/bin/env python3
"""
Inspect imputation errors at masked genotypes by genomic position.

Given:
- masked VCF (chip-like missingness simulation),
- imputed VCF,
- truth/original VCF,
- genetic map file,

this script computes per-site error statistics only on genotype cells that were
missing in the masked file and compares imputed hard calls against truth.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from cyvcf2 import VCF


VariantKey = Tuple[str, int]


@dataclass
class SiteStats:
    chrom: str
    pos: int
    ref: str
    alt: str
    n_masked: int
    n_compared: int
    n_wrong: int
    error_rate: float
    n_masked_evaluable: int
    n_masked_wrong: int
    masked_error_rate: float
    truth_af: float
    imputed_af: float
    recomb_rate_cM_per_Mb: float
    genetic_map_cM: float


def normalize_chrom(chrom: str) -> str:
    s = str(chrom)
    if s.lower().startswith("chr"):
        s = s[3:]
    return s


def dosage_from_genotypes(genotypes: List[List[int]]) -> np.ndarray:
    arr = np.asarray(genotypes, dtype=np.int16)
    # cyvcf2: per sample [allele1, allele2, phased]
    a1 = arr[:, 0]
    a2 = arr[:, 1]
    missing = (a1 < 0) | (a2 < 0)
    dosage = a1 + a2
    dosage = dosage.astype(np.int16)
    dosage[missing] = -1
    return dosage


def load_mask(masked_vcf: Path) -> Tuple[List[str], Dict[VariantKey, np.ndarray]]:
    vcf = VCF(str(masked_vcf))
    samples = list(vcf.samples)
    mask_map: Dict[VariantKey, np.ndarray] = {}

    for var in vcf:
        key = (normalize_chrom(var.CHROM), int(var.POS))
        dosage = dosage_from_genotypes(var.genotypes)
        missing_mask = dosage < 0
        mask_map[key] = missing_mask

    return samples, mask_map


def load_genetic_map(gen_map_file: Path) -> Dict[str, pd.DataFrame]:
    gm = pd.read_csv(gen_map_file, sep=r"\s+", engine="python")
    gm.columns = ["chr", "pos", "rate", "cm"]
    gm["chr"] = gm["chr"].astype(str).map(normalize_chrom)
    gm["pos"] = gm["pos"].astype(np.int64)
    gm["rate"] = gm["rate"].astype(float)
    gm["cm"] = gm["cm"].astype(float)
    gm = gm.sort_values(["chr", "pos"], kind="mergesort")
    by_chr: Dict[str, pd.DataFrame] = {}
    for chrom, sub in gm.groupby("chr", sort=False):
        by_chr[chrom] = sub.reset_index(drop=True)
    return by_chr


def map_metrics(chrom: str, pos: int, gm_by_chr: Dict[str, pd.DataFrame]) -> Tuple[float, float]:
    sub = gm_by_chr.get(chrom)
    if sub is None or sub.empty:
        return float("nan"), float("nan")

    positions = sub["pos"].to_numpy()
    i = np.searchsorted(positions, pos)
    if i <= 0:
        row = sub.iloc[0]
        return float(row["rate"]), float(row["cm"])
    if i >= len(sub):
        row = sub.iloc[-1]
        return float(row["rate"]), float(row["cm"])

    left = sub.iloc[i - 1]
    right = sub.iloc[i]
    if right["pos"] == left["pos"]:
        return float(right["rate"]), float(right["cm"])

    w = (pos - int(left["pos"])) / (int(right["pos"]) - int(left["pos"]))
    rate = (1.0 - w) * float(left["rate"]) + w * float(right["rate"])
    cm = (1.0 - w) * float(left["cm"]) + w * float(right["cm"])
    return float(rate), float(cm)


def evaluate(
    masked_vcf: Path,
    imputed_vcf: Path,
    truth_vcf: Path,
    gen_map_file: Path,
    out_site_tsv: Path,
    out_top_tsv: Path,
    min_masked_for_hotspot: int,
    top_n: int,
) -> Dict[str, float]:
    mask_samples, mask_map = load_mask(masked_vcf)

    imp_vcf = VCF(str(imputed_vcf))
    truth_vcf_obj = VCF(str(truth_vcf))
    imp_samples = list(imp_vcf.samples)
    truth_samples = list(truth_vcf_obj.samples)

    if not (mask_samples == imp_samples == truth_samples):
        raise RuntimeError("Sample order mismatch across masked/imputed/truth VCFs.")

    gm_by_chr = load_genetic_map(gen_map_file)

    imp_map: Dict[VariantKey, Tuple[np.ndarray, str, str]] = {}
    for var in imp_vcf:
        key = (normalize_chrom(var.CHROM), int(var.POS))
        imp_map[key] = (dosage_from_genotypes(var.genotypes), var.REF, var.ALT[0])

    records: List[SiteStats] = []
    total_masked = 0
    total_compared = 0
    total_wrong = 0

    for var in truth_vcf_obj:
        key = (normalize_chrom(var.CHROM), int(var.POS))
        mask_missing = mask_map.get(key)
        imp_rec = imp_map.get(key)
        if mask_missing is None or imp_rec is None:
            continue
        imp_dosage, _, _ = imp_rec

        truth_dosage = dosage_from_genotypes(var.genotypes)
        adjusted_imp = imp_dosage

        truth_non_missing = truth_dosage >= 0
        if truth_non_missing.any():
            truth_af = float(truth_dosage[truth_non_missing].sum() / (2.0 * truth_non_missing.sum()))
        else:
            truth_af = float("nan")
        imp_non_missing = adjusted_imp >= 0
        if imp_non_missing.any():
            imputed_af = float(adjusted_imp[imp_non_missing].sum() / (2.0 * imp_non_missing.sum()))
        else:
            imputed_af = float("nan")

        eligible = mask_missing & (truth_dosage >= 0) & (adjusted_imp >= 0)
        all_comparable = (truth_dosage >= 0) & (adjusted_imp >= 0)
        n_masked = int(mask_missing.sum())
        n_compared = int(all_comparable.sum())
        if n_compared == 0:
            continue

        n_wrong = int((adjusted_imp[all_comparable] != truth_dosage[all_comparable]).sum())
        error_rate = n_wrong / n_compared
        n_masked_evaluable = int(eligible.sum())
        n_masked_wrong = int((adjusted_imp[eligible] != truth_dosage[eligible]).sum()) if n_masked_evaluable else 0
        masked_error_rate = (n_masked_wrong / n_masked_evaluable) if n_masked_evaluable else np.nan
        rate, cm = map_metrics(key[0], key[1], gm_by_chr)

        records.append(
            SiteStats(
                chrom=key[0],
                pos=key[1],
                ref=var.REF,
                alt=var.ALT[0],
                n_masked=n_masked,
                n_compared=n_compared,
                n_wrong=n_wrong,
                error_rate=error_rate,
                n_masked_evaluable=n_masked_evaluable,
                n_masked_wrong=n_masked_wrong,
                masked_error_rate=masked_error_rate,
                truth_af=truth_af,
                imputed_af=imputed_af,
                recomb_rate_cM_per_Mb=rate,
                genetic_map_cM=cm,
            )
        )

        total_masked += n_masked
        total_compared += n_compared
        total_wrong += n_wrong

    if not records:
        raise RuntimeError("No comparable sites found between VCF files.")

    df = pd.DataFrame([r.__dict__ for r in records])
    df["is_hotspot"] = (df["n_compared"] >= min_masked_for_hotspot) & (df["error_rate"] >= 0.2)
    df = df.sort_values(["error_rate", "n_wrong", "n_compared"], ascending=[False, False, False])
    out_site_tsv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_site_tsv, sep="\t", index=False)

    top_df = df[df["n_compared"] >= min_masked_for_hotspot].head(top_n).copy()
    top_df.to_csv(out_top_tsv, sep="\t", index=False)

    summary = {
        "total_sites_compared": float(df.shape[0]),
        "total_masked_cells": float(total_masked),
        "total_compared_cells": float(total_compared),
        "total_wrong_cells": float(total_wrong),
        "global_error_rate": float(total_wrong / total_compared if total_compared else np.nan),
        "median_site_error_rate": float(df["error_rate"].median()),
        "p90_site_error_rate": float(df["error_rate"].quantile(0.90)),
        "hotspot_site_count": float(df["is_hotspot"].sum()),
        "total_masked_evaluable_cells": float(df["n_masked_evaluable"].sum()),
        "total_masked_wrong_cells": float(df["n_masked_wrong"].sum()),
    }

    # Error stratification by AF bins.
    af_bins = pd.cut(
        df["truth_af"],
        bins=[-0.001, 0.005, 0.01, 0.05, 0.2, 0.5],
        labels=["<0.5%", "0.5-1%", "1-5%", "5-20%", "20-50%"],
    )
    af_group = df.groupby(af_bins, observed=True).apply(
        lambda g: pd.Series(
            {
                "sites": g.shape[0],
                "mean_site_error": g["error_rate"].mean(),
                "median_site_error": g["error_rate"].median(),
                "mean_n_compared": g["n_compared"].mean(),
            }
        )
    )
    af_group = af_group.reset_index().rename(columns={"truth_af": "af_bin"})
    af_group.to_csv(out_site_tsv.with_name("inspection_af_bins.tsv"), sep="\t", index=False)

    # Error stratification by imputed AF bins (more practical for deployment).
    # Include (0.5, 1.0]; values > 0.5 were previously dropped when the last edge was 0.5.
    imp_af_bins = pd.cut(
        df["imputed_af"],
        bins=[-0.001, 0.0, 0.001, 0.005, 0.01, 0.05, 0.2, 0.5, 1.0],
        labels=["=0", "0-0.1%", "0.1-0.5%", "0.5-1%", "1-5%", "5-20%", "20-50%", ">50%"],
    )
    imp_af_group = df.groupby(imp_af_bins, observed=True).apply(
        lambda g: pd.Series(
            {
                "sites": g.shape[0],
                "mean_site_error": g["error_rate"].mean(),
                "median_site_error": g["error_rate"].median(),
                "weighted_error_rate": g["n_wrong"].sum() / g["n_compared"].sum(),
                "mean_n_compared": g["n_compared"].mean(),
            }
        )
    )
    imp_af_group = imp_af_group.reset_index().rename(columns={"imputed_af": "af_bin"})
    imp_af_group.to_csv(out_site_tsv.with_name("inspection_imputed_af_bins.tsv"), sep="\t", index=False)

    # Error stratification by recombination-rate quartiles.
    finite_rate = df[np.isfinite(df["recomb_rate_cM_per_Mb"])].copy()
    if not finite_rate.empty:
        finite_rate["recomb_q"] = pd.qcut(
            finite_rate["recomb_rate_cM_per_Mb"], q=4, labels=["Q1_low", "Q2", "Q3", "Q4_high"]
        )
        rq = finite_rate.groupby("recomb_q", observed=True).apply(
            lambda g: pd.Series(
                {
                    "sites": g.shape[0],
                    "mean_site_error": g["error_rate"].mean(),
                    "median_site_error": g["error_rate"].median(),
                }
            )
        )
        rq = rq.reset_index()
        rq.to_csv(out_site_tsv.with_name("inspection_recomb_quartiles.tsv"), sep="\t", index=False)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect imputation error hotspots at masked genotype cells.")
    parser.add_argument("--masked_vcf", required=True)
    parser.add_argument("--imputed_vcf", required=True)
    parser.add_argument("--truth_vcf", required=True)
    parser.add_argument("--genetic_map", required=True)
    parser.add_argument("--out_site_tsv", required=True)
    parser.add_argument("--out_top_tsv", required=True)
    parser.add_argument("--min_masked_for_hotspot", type=int, default=5)
    parser.add_argument("--top_n", type=int, default=50)
    args = parser.parse_args()

    summary = evaluate(
        masked_vcf=Path(args.masked_vcf),
        imputed_vcf=Path(args.imputed_vcf),
        truth_vcf=Path(args.truth_vcf),
        gen_map_file=Path(args.genetic_map),
        out_site_tsv=Path(args.out_site_tsv),
        out_top_tsv=Path(args.out_top_tsv),
        min_masked_for_hotspot=args.min_masked_for_hotspot,
        top_n=args.top_n,
    )

    print("=== Imputation inspection summary ===")
    for k, v in summary.items():
        print(f"{k}\t{v}")


if __name__ == "__main__":
    main()
