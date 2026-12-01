#!/usr/bin/env python3
"""Hybrid emission gate table. Scores every finished arm against its tool callset."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/paper_boost60/hybrid_emit"
CELLS = {
    "exp_b_beagle_beagle": ("data/HGDP/beagle/beagle", "HGDP_chr7_50Kb_OMNI_missing.imputed"),
    "exp_c_impute_beagle": ("data/GAsP_chr19/impute/beagle", "GAsP_chr19_10kb_omni_filled_tags.imputed"),
}
ARMS = ["a1_ls_chip", "a1_fulld", "a2_gauss_fixed", "a2_sigma0707", "a3_gauss_prior", "a2_s0707_newA",
        "a2_s05_newA", "a2_s035_newA", "a2_s025_newA"]
SUF = ".vcf.gz_per_variant_results.txt"
KEY = ["position", "SNP"]


def load(p):
    return pd.read_csv(p, sep="\t", usecols=KEY + ["WGS_MAF", "dosage_r2", "IQS"])


rows = []
for cell, (prod, name) in CELLS.items():
    tpl = load(ROOT / prod / f"{name}{SUF}")
    for arm in ["production"] + ARMS:
        if arm == "production":
            p = ROOT / prod / "ginc" / f"{name}.imputed{SUF}"
        else:
            p = BASE / cell / arm / "data/ginc" / f"{name}.imputed{SUF}"
        if not p.exists():
            continue
        m = tpl.merge(load(p), on=KEY, suffixes=("_b", "_g")).dropna(subset=["dosage_r2_b", "dosage_r2_g"])
        d = 100 * (m.dosage_r2_g - m.dosage_r2_b)
        rare = (m.WGS_MAF_b > 0) & (m.WGS_MAF_b <= 0.01)
        ultra = (m.WGS_MAF_b > 0) & (m.WGS_MAF_b <= 0.001)
        rows.append({
            "cell": cell, "arm": arm, "n_rare": int(rare.sum()),
            "base_rare_r2": round(100 * m.dosage_r2_b[rare].mean(), 2),
            "rare_dr2": round(d[rare].mean(), 3), "ultra_dr2": round(d[ultra].mean(), 3),
            "all_dr2": round(d.mean(), 3),
            "rare_diqs": round(100 * (m.IQS_g - m.IQS_b)[rare].mean(), 3),
        })
t = pd.DataFrame(rows)
t.to_csv(BASE / "gate_summary.tsv", sep="\t", index=False)
print(t.to_string(index=False))
