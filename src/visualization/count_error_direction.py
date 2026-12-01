#!/usr/bin/env python3
"""
On masked+evaluable cells, count whether errors are more:
  - truth hom-ref (dosage 0) -> imputed has ALT (1 or 2), vs
  - truth has any ALT (1 or 2) -> imputed hom-ref (0).
Uses same keying and dosage logic as inspect_imputation_errors.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from cyvcf2 import VCF

VariantKey = Tuple[str, int]


def normalize_chrom(chrom: str) -> str:
    s = str(chrom)
    if s.lower().startswith("chr"):
        s = s[3:]
    return s


def dosage_from_genotypes(genotypes: List[List[int]]) -> np.ndarray:
    arr = np.asarray(genotypes, dtype=np.int16)
    a1 = arr[:, 0]
    a2 = arr[:, 1]
    miss = (a1 < 0) | (a2 < 0)
    d = (a1 + a2).astype(np.int16)
    d[miss] = -1
    return d


def load_mask_map(masked_vcf: Path) -> Dict[VariantKey, np.ndarray]:
    m: Dict[VariantKey, np.ndarray] = {}
    for var in VCF(str(masked_vcf)):
        k = (normalize_chrom(var.CHROM), int(var.POS))
        m[k] = dosage_from_genotypes(var.genotypes) < 0
    return m


def load_imputed_dosage(imputed_vcf: Path) -> Dict[VariantKey, np.ndarray]:
    dmap: Dict[VariantKey, np.ndarray] = {}
    for var in VCF(str(imputed_vcf)):
        k = (normalize_chrom(var.CHROM), int(var.POS))
        dmap[k] = dosage_from_genotypes(var.genotypes)
    return dmap


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--masked_vcf", required=True)
    ap.add_argument("--imputed_vcf", required=True)
    ap.add_argument("--truth_vcf", required=True)
    ap.add_argument("--out_tsv", required=True)
    args = ap.parse_args()

    mask_map = load_mask_map(Path(args.masked_vcf))
    imp_map = load_imputed_dosage(Path(args.imputed_vcf))
    tvcf = VCF(str(args.truth_vcf))
    t_samples = set(tvcf.samples)
    i_samples = set(VCF(str(args.imputed_vcf)).samples)
    if t_samples != i_samples or list(tvcf.samples) != list(VCF(str(args.imputed_vcf)).samples):
        raise SystemExit("Sample order or set mismatch between imputed and truth VCFs.")

    # Counters (masked evaluable: mask missing, truth and impute known)
    n_cells = 0
    n_wrong = 0
    # truth 0/0 -> imputed has alt
    t0_to_alt = 0
    # truth has alt (1 or 2) -> imputed 0/0
    talt_to_ref = 0
    # other discord (e.g. 0/1 <-> 1/1, or het flips)
    other_wrong = 0

    for var in tvcf:
        k = (normalize_chrom(var.CHROM), int(var.POS))
        mm = mask_map.get(k)
        imp = imp_map.get(k)
        if mm is None or imp is None:
            continue
        t = dosage_from_genotypes(var.genotypes)
        elig = mm & (t >= 0) & (imp >= 0)
        if not np.any(elig):
            continue
        wr = (imp[elig] != t[elig])
        n_cells += int(elig.sum())
        n_wrong += int(wr.sum())
        t_e = t[elig]
        i_e = imp[elig]
        t0_to_alt += int(((t_e == 0) & (i_e > 0) & wr).sum())
        talt_to_ref += int(((t_e > 0) & (i_e == 0) & wr).sum())
        other_wrong += int(
            (wr & ~((t_e == 0) & (i_e > 0)) & ~((t_e > 0) & (i_e == 0))).sum()
        )

    total_dir = t0_to_alt + talt_to_ref
    frac0 = t0_to_alt / total_dir if total_dir else float("nan")
    frac1 = talt_to_ref / total_dir if total_dir else float("nan")

    out = Path(args.out_tsv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("metric\tvalue\n")
        f.write(f"n_masked_evaluable_cells\t{n_cells}\n")
        f.write(f"n_wrong\t{n_wrong}\n")
        f.write("truth_0/0_to_imputed_with_ALT\t{}\n".format(t0_to_alt))
        f.write("truth_with_ALT_to_imputed_0/0\t{}\n".format(talt_to_ref))
        f.write("other_wrong_het_or_complex\t{}\n".format(other_wrong))
        f.write("share_of_directed_errors_truth0_to_alt\t{}\n".format(frac0))
        f.write("share_of_directed_errors_talt_to_ref\t{}\n".format(frac1))

    print("n_masked_evaluable_cells", n_cells)
    print("n_wrong", n_wrong)
    print("truth_0/0 -> imputed has ALT (1 or 2):", t0_to_alt)
    print("truth has ALT (1 or 2) -> imputed 0/0:", talt_to_ref)
    print("other wrong (het/hom flips, etc.):", other_wrong)
    if total_dir:
        print("of directed ref<->alt flips, share 0/0->alt:", f"{100*frac0:.2f}%")
        print("of directed ref<->alt flips, share alt->0/0:", f"{100*frac1:.2f}%")


if __name__ == "__main__":
    main()
