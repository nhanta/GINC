#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def cluster_hotspots(df: pd.DataFrame, gap_bp: int) -> pd.DataFrame:
    hs = df[(df["error_rate"] >= 0.2) & (df["n_compared"] >= 200)].copy()
    if hs.empty:
        return pd.DataFrame(
            columns=[
                "region_id",
                "chrom",
                "start",
                "end",
                "length_bp",
                "n_sites",
                "n_compared_sum",
                "n_wrong_sum",
                "weighted_error_rate",
                "mean_error_rate",
                "median_error_rate",
                "mean_truth_af",
                "mean_recomb_rate",
            ]
        )

    hs = hs.sort_values(["chrom", "pos"]).reset_index(drop=True)
    region_ids = []
    region_id = 0
    prev_chrom = None
    prev_pos = None
    for _, row in hs.iterrows():
        chrom = row["chrom"]
        pos = int(row["pos"])
        if prev_chrom is None or chrom != prev_chrom or (pos - int(prev_pos)) > gap_bp:
            region_id += 1
        region_ids.append(region_id)
        prev_chrom = chrom
        prev_pos = pos

    hs["region_id"] = region_ids
    agg = (
        hs.groupby(["region_id", "chrom"], as_index=False)
        .agg(
            start=("pos", "min"),
            end=("pos", "max"),
            n_sites=("pos", "count"),
            n_compared_sum=("n_compared", "sum"),
            n_wrong_sum=("n_wrong", "sum"),
            mean_error_rate=("error_rate", "mean"),
            median_error_rate=("error_rate", "median"),
            mean_truth_af=("truth_af", "mean"),
            mean_recomb_rate=("recomb_rate_cM_per_Mb", "mean"),
        )
    )
    agg["length_bp"] = agg["end"] - agg["start"] + 1
    agg["weighted_error_rate"] = agg["n_wrong_sum"] / agg["n_compared_sum"]
    agg = agg.sort_values(["n_wrong_sum", "weighted_error_rate"], ascending=False)
    agg = agg[
        [
            "region_id",
            "chrom",
            "start",
            "end",
            "length_bp",
            "n_sites",
            "n_compared_sum",
            "n_wrong_sum",
            "weighted_error_rate",
            "mean_error_rate",
            "median_error_rate",
            "mean_truth_af",
            "mean_recomb_rate",
        ]
    ]
    return agg


def summarize_windows(df: pd.DataFrame, window_bp: int) -> pd.DataFrame:
    x = df.copy()
    x["window_start"] = (x["pos"] // window_bp) * window_bp
    x["window_end"] = x["window_start"] + window_bp - 1
    w = (
        x.groupby(["chrom", "window_start", "window_end"], as_index=False)
        .agg(
            n_sites=("pos", "count"),
            n_compared_sum=("n_compared", "sum"),
            n_wrong_sum=("n_wrong", "sum"),
            mean_site_error=("error_rate", "mean"),
            median_site_error=("error_rate", "median"),
            mean_truth_af=("truth_af", "mean"),
            mean_recomb_rate=("recomb_rate_cM_per_Mb", "mean"),
        )
        .sort_values("n_wrong_sum", ascending=False)
    )
    w["weighted_error_rate"] = w["n_wrong_sum"] / w["n_compared_sum"]
    return w


def build_profile(df: pd.DataFrame, top_windows: pd.DataFrame) -> pd.DataFrame:
    genome = {
        "scope": "all_sites",
        "n_sites": int(df.shape[0]),
        "mean_site_error": float(df["error_rate"].mean()),
        "median_site_error": float(df["error_rate"].median()),
        "weighted_error_rate": float(df["n_wrong"].sum() / df["n_compared"].sum()),
        "mean_truth_af": float(df["truth_af"].mean()),
        "mean_recomb_rate": float(df["recomb_rate_cM_per_Mb"].mean()),
    }
    top = {
        "scope": "top_windows_by_wrong_sum",
        "n_sites": int(top_windows["n_sites"].sum()),
        "mean_site_error": float(top_windows["mean_site_error"].mean()),
        "median_site_error": float(top_windows["median_site_error"].median()),
        "weighted_error_rate": float(top_windows["n_wrong_sum"].sum() / top_windows["n_compared_sum"].sum()),
        "mean_truth_af": float(top_windows["mean_truth_af"].mean()),
        "mean_recomb_rate": float(top_windows["mean_recomb_rate"].mean()),
    }
    prof = pd.DataFrame([genome, top])
    prof["error_enrichment_vs_all"] = prof["weighted_error_rate"] / prof.loc[0, "weighted_error_rate"]
    return prof


def main() -> None:
    parser = argparse.ArgumentParser(description="Discover genomic regions where imputation fails more often.")
    parser.add_argument("--site_errors_tsv", required=True)
    parser.add_argument("--out_regions_tsv", required=True)
    parser.add_argument("--out_windows_tsv", required=True)
    parser.add_argument("--out_profile_tsv", required=True)
    parser.add_argument("--hotspot_gap_bp", type=int, default=100000)
    parser.add_argument("--window_bp", type=int, default=100000)
    parser.add_argument("--top_windows_n", type=int, default=20)
    args = parser.parse_args()

    df = pd.read_csv(args.site_errors_tsv, sep="\t")
    df["chrom"] = df["chrom"].astype(str)

    regions = cluster_hotspots(df, gap_bp=args.hotspot_gap_bp)
    windows = summarize_windows(df, window_bp=args.window_bp)
    top_windows = windows.head(args.top_windows_n).copy()
    profile = build_profile(df, top_windows)

    Path(args.out_regions_tsv).parent.mkdir(parents=True, exist_ok=True)
    regions.to_csv(args.out_regions_tsv, sep="\t", index=False)
    windows.to_csv(args.out_windows_tsv, sep="\t", index=False)
    profile.to_csv(args.out_profile_tsv, sep="\t", index=False)

    print("regions", len(regions))
    print("windows", len(windows))
    if not regions.empty:
        r0 = regions.iloc[0]
        print(
            "top_region",
            f"chr{r0['chrom']}:{int(r0['start'])}-{int(r0['end'])}",
            "weighted_error_rate",
            float(r0["weighted_error_rate"]),
            "n_wrong",
            int(r0["n_wrong_sum"]),
        )
    w0 = top_windows.iloc[0]
    print(
        "top_window",
        f"chr{w0['chrom']}:{int(w0['window_start'])}-{int(w0['window_end'])}",
        "weighted_error_rate",
        float(w0["weighted_error_rate"]),
        "n_wrong",
        int(w0["n_wrong_sum"]),
    )


if __name__ == "__main__":
    main()
