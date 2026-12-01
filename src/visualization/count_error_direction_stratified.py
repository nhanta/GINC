#!/usr/bin/env python3
"""
Stratify ref<->alt error directions by imputed site AF bin and by 1Mb physical windows.
Same eligibility as count_error_direction.py (mask missing, truth+impute non-missing).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from cyvcf2 import VCF

VariantKey = Tuple[str, int]


def normalize_chrom(c: str) -> str:
    s = str(c)
    if s.lower().startswith("chr"):
        s = s[3:]
    return s


def dosage_from_genotypes(genotypes) -> np.ndarray:
    arr = np.asarray(genotypes, dtype=np.int16)
    a1, a2 = arr[:, 0], arr[:, 1]
    miss = (a1 < 0) | (a2 < 0)
    d = (a1 + a2).astype(np.int16)
    d[miss] = -1
    return d


def imputed_af_from_dosage(imp: np.ndarray) -> float:
    ok = imp >= 0
    if not np.any(ok):
        return float("nan")
    return float(imp[ok].sum() / (2.0 * ok.sum()))


def af_bin_label(af: float) -> str:
    if not np.isfinite(af):
        return "NA"
    if af <= 0.0:
        return "=0"
    if af <= 0.001:
        return "0-0.1%"
    if af <= 0.005:
        return "0.1-0.5%"
    if af <= 0.01:
        return "0.5-1%"
    if af <= 0.05:
        return "1-5%"
    if af <= 0.2:
        return "5-20%"
    if af <= 0.5:
        return "20-50%"
    return ">50%"


def window_1mb_label(chrom: str, pos: int) -> str:
    c = normalize_chrom(chrom)
    w = (int(pos) // 1_000_000) * 1_000_000
    return f"chr{c}:{w}-{w+999_999}"


def add_counts(
    d: dict,
    key: str,
    t_e: np.ndarray,
    i_e: np.ndarray,
    wr: np.ndarray,
) -> None:
    if key not in d:
        d[key] = {
            "n_cells": 0,
            "n_wrong": 0,
            "t0_to_alt": 0,
            "talt_to_ref": 0,
            "other": 0,
        }
    o = d[key]
    o["n_cells"] += int(t_e.size)
    o["n_wrong"] += int(wr.sum())
    o["t0_to_alt"] += int(((t_e == 0) & (i_e > 0) & wr).sum())
    o["talt_to_ref"] += int(((t_e > 0) & (i_e == 0) & wr).sum())
    o["other"] += int(
        (wr & ~((t_e == 0) & (i_e > 0)) & ~((t_e > 0) & (i_e == 0))).sum()
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--masked_vcf", required=True)
    ap.add_argument("--imputed_vcf", required=True)
    ap.add_argument("--truth_vcf", required=True)
    ap.add_argument("--out_by_af", required=True)
    ap.add_argument("--out_by_window", required=True)
    args = ap.parse_args()

    mask_map: Dict[VariantKey, np.ndarray] = {}
    for var in VCF(str(args.masked_vcf)):
        k = (normalize_chrom(var.CHROM), int(var.POS))
        mask_map[k] = dosage_from_genotypes(var.genotypes) < 0

    imp_map: Dict[VariantKey, np.ndarray] = {}
    for var in VCF(str(args.imputed_vcf)):
        k = (normalize_chrom(var.CHROM), int(var.POS))
        imp_map[k] = dosage_from_genotypes(var.genotypes)

    by_af: dict = {}
    by_win: dict = {}

    tvcf = VCF(str(args.truth_vcf))
    i0 = VCF(str(args.imputed_vcf))
    if list(tvcf.samples) != list(i0.samples):
        raise SystemExit("Sample order mismatch imputed vs truth")
    tvcf = VCF(str(args.truth_vcf))

    for var in tvcf:
        k = (normalize_chrom(var.CHROM), int(var.POS))
        mm = mask_map.get(k)
        imp = imp_map.get(k)
        if mm is None or imp is None:
            continue
        t = dosage_from_genotypes(var.genotypes)
        af = imputed_af_from_dosage(imp)
        ab = af_bin_label(af)
        wlab = window_1mb_label(var.CHROM, int(var.POS))
        elig = mm & (t >= 0) & (imp >= 0)
        if not np.any(elig):
            continue
        t_e = t[elig]
        i_e = imp[elig]
        wr = i_e != t_e
        add_counts(by_af, ab, t_e, i_e, wr)
        add_counts(by_win, wlab, t_e, i_e, wr)

    def to_df(d: dict) -> pd.DataFrame:
        rows = []
        for name, o in d.items():
            t0, ta = o["t0_to_alt"], o["talt_to_ref"]
            directed = t0 + ta
            rows.append(
                {
                    "stratum": name,
                    "n_cells": o["n_cells"],
                    "n_wrong": o["n_wrong"],
                    "wrong_rate": o["n_wrong"] / o["n_cells"] if o["n_cells"] else np.nan,
                    "truth_0/0_to_imputed_ALT": t0,
                    "truth_ALT_to_imputed_0/0": ta,
                    "other_wrong": o["other"],
                    "share_directed_t0_to_alt": t0 / directed if directed else np.nan,
                    "share_directed_talt_to_ref": ta / directed if directed else np.nan,
                }
            )
        return pd.DataFrame(rows)

    df_af = to_df(by_af).sort_values("n_wrong", ascending=False)
    df_w = to_df(by_win)
    # sort windows by chrom numeric then start
    def win_key(s: str):
        a = s.split(":", 1)[1].split("-", 1)[0]
        return int(a)

    df_w["__k"] = df_w["stratum"].map(win_key)
    df_w = df_w.sort_values("__k").drop(columns=["__k"])

    Path(args.out_by_af).parent.mkdir(parents=True, exist_ok=True)
    df_af.to_csv(args.out_by_af, sep="\t", index=False)
    df_w.to_csv(args.out_by_window, sep="\t", index=False)

    print("Wrote", args.out_by_af, "and", args.out_by_window)
    print("\nBy imputed AF (head):")
    print(df_af.to_string(index=False))
    print("\nBy 1Mb window (excerpt):")
    print(df_w.head(20).to_string(index=False))
    if len(df_w) > 20:
        print("...")
        print(df_w.nlargest(5, "n_wrong").to_string(index=False))


if __name__ == "__main__":
    main()
