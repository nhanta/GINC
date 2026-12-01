#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from cyvcf2 import VCF


def dosage_from_gt(genotypes):
    g = np.asarray(genotypes, dtype=np.int16)
    a1 = g[:, 0]
    a2 = g[:, 1]
    miss = (a1 < 0) | (a2 < 0)
    d = (a1 + a2).astype(np.int16)
    d[miss] = -1
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vcf", required=True)
    ap.add_argument("--hap", required=True)
    ap.add_argument("--out_tsv", required=True)
    args = ap.parse_args()

    # AF from VCF genotypes
    vcf_af = []
    for rec in VCF(args.vcf):
        d = dosage_from_gt(rec.genotypes)
        ok = d >= 0
        af = float(d[ok].sum() / (2.0 * ok.sum())) if ok.any() else np.nan
        vcf_af.append((str(rec.CHROM), int(rec.POS), af))
    vdf = pd.DataFrame(vcf_af, columns=["chrom", "pos", "af_vcf"])

    # AF from HAP matrix (rows = variants, cols = haplotypes)
    hdf = pd.read_csv(args.hap, sep=" ", header=None, dtype=np.float32)
    af_hap = hdf.mean(axis=1).to_numpy()

    if len(vdf) != len(af_hap):
        raise RuntimeError(f"Row count mismatch: vcf={len(vdf)} vs hap={len(af_hap)}")

    vdf["af_hap"] = af_hap
    vdf["abs_diff"] = np.abs(vdf["af_vcf"] - vdf["af_hap"])
    Path(args.out_tsv).parent.mkdir(parents=True, exist_ok=True)
    vdf.to_csv(args.out_tsv, sep="\t", index=False)

    print("n_sites", len(vdf))
    print("max_abs_diff", float(vdf["abs_diff"].max()))
    print("mean_abs_diff", float(vdf["abs_diff"].mean()))
    print("n_diff_gt_1e-12", int((vdf["abs_diff"] > 1e-12).sum()))
    print("n_diff_gt_1e-9", int((vdf["abs_diff"] > 1e-9).sum()))
    print("n_diff_gt_1e-6", int((vdf["abs_diff"] > 1e-6).sum()))


if __name__ == "__main__":
    main()
