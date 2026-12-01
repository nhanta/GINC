#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--site_errors_tsv", required=True)
    p.add_argument("--windows_tsv", required=True)
    p.add_argument("--out_tsv", required=True)
    args = p.parse_args()

    df = pd.read_csv(args.site_errors_tsv, sep="\t")
    w = pd.read_csv(args.windows_tsv, sep="\t")

    overall = float(df["n_wrong"].sum() / df["n_compared"].sum())
    rows = []

    # Site-level candidate rules
    rules = [
        ("site_error_ge_0.20", (df["error_rate"] >= 0.20) & (df["n_compared"] >= 200)),
        ("site_error_ge_0.10", (df["error_rate"] >= 0.10) & (df["n_compared"] >= 200)),
        ("site_af_ge_0.20", df["truth_af"] >= 0.20),
        ("site_af_ge_0.40", df["truth_af"] >= 0.40),
        ("site_recomb_le_0.10", df["recomb_rate_cM_per_Mb"] <= 0.10),
        ("site_recomb_ge_3.00", df["recomb_rate_cM_per_Mb"] >= 3.00),
    ]
    for name, m in rules:
        sub = df[m]
        if sub.empty:
            continue
        wr = float(sub["n_wrong"].sum() / sub["n_compared"].sum())
        rows.append(
            {
                "rule": name,
                "unit": "site",
                "count": int(sub.shape[0]),
                "weighted_error_rate": wr,
                "enrichment_vs_global": wr / overall,
            }
        )

    # Window-level candidate rules
    wrules = [
        ("window_wrong_ge_15000", w["n_wrong_sum"] >= 15000),
        ("window_error_ge_0.01", w["weighted_error_rate"] >= 0.01),
        ("window_error_ge_0.02", w["weighted_error_rate"] >= 0.02),
    ]
    for name, m in wrules:
        sub = w[m]
        if sub.empty:
            continue
        wr = float(sub["n_wrong_sum"].sum() / sub["n_compared_sum"].sum())
        rows.append(
            {
                "rule": name,
                "unit": "window",
                "count": int(sub.shape[0]),
                "weighted_error_rate": wr,
                "enrichment_vs_global": wr / overall,
            }
        )

    out = pd.DataFrame(rows).sort_values("enrichment_vs_global", ascending=False)
    Path(args.out_tsv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_tsv, sep="\t", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
