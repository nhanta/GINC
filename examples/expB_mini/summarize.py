#!/usr/bin/env python3
"""Site-mean dosage R2 change (GINC minus baseline) by WGS MAF bin, as in the paper.

    python3 summarize.py BASELINE_per_variant.txt GINC_per_variant.txt
Rare = WGS MAF in (0, 1%], ultra-rare = (0, 0.1%]. Values in percentage points.
"""
import sys

import pandas as pd

KEY = ["position", "SNP"]


def load(p):
    return pd.read_csv(p, sep="\t", usecols=KEY + ["WGS_MAF", "dosage_r2", "IQS"])


base, ginc = load(sys.argv[1]), load(sys.argv[2])
m = base.merge(ginc, on=KEY, suffixes=("_b", "_g")).dropna(subset=["dosage_r2_b", "dosage_r2_g"])
d = 100 * (m.dosage_r2_g - m.dosage_r2_b)
bins = {
    "rare (MAF <= 1%)": (m.WGS_MAF_b > 0) & (m.WGS_MAF_b <= 0.01),
    "ultra-rare (MAF <= 0.1%)": (m.WGS_MAF_b > 0) & (m.WGS_MAF_b <= 0.001),
    "all scored sites": m.WGS_MAF_b >= 0,
}
print(f"{'bin':26s} {'sites':>6s} {'baseline R2 %':>14s} {'GINC R2 %':>10s} {'delta R2 (pp)':>14s}")
for name, sel in bins.items():
    if int(sel.sum()) == 0:
        continue  # e.g. no ultra-rare site among 100 samples (MAF >= 0.5%)
    print(f"{name:26s} {int(sel.sum()):6d} {100 * m.dosage_r2_b[sel].mean():14.2f} "
          f"{100 * m.dosage_r2_g[sel].mean():10.2f} {d[sel].mean():+14.3f}")
