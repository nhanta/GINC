"""Score the saved Prefer-DS decode on the held-out typed loci.

GINC holds out, per target haplotype, a fixed random 20% of its typed loci
(seed 0) and decodes without them. The decode cache (ls_hap_ginc_block_*.pt,
key "decoded") is saved before typed alleles are written back, so on those
held-out cells it is a real prediction of an observed allele, scored here
without any WGS truth.

The split is rebuilt per block with the same rule as
mlm_finetune.fixed_chip_train_val_split, on the block's load window of
chip_data.hap ("?" or "*" = not typed). The held-out count of each block is
checked against the count the production log printed (--expect-val).

    --block CACHE:LOAD_START:CORE_START:CORE_END[:EXPECT_VAL]   (repeat)
"""
import argparse
from pathlib import Path

import numpy as np
import torch

BINS = [("rare MAF<=1%", 0.0, 0.01), ("low 1-5%", 0.01, 0.05), ("common >5%", 0.05, 0.5)]


def fixed_chip_train_val_split(M_chip, chip_val_frac, seed):
    """Copy of mlm_finetune.fixed_chip_train_val_split (keep identical)."""
    M = np.asarray(M_chip, dtype=np.float32)
    train = np.zeros_like(M, dtype=np.float32)
    val = np.zeros_like(M, dtype=np.float32)
    rng = np.random.default_rng(int(seed))
    frac = float(chip_val_frac)
    for i in range(M.shape[0]):
        idx = np.flatnonzero(M[i] > 0.5)
        if idx.size == 0:
            continue
        rng.shuffle(idx)
        if idx.size >= 2:
            n_val = min(max(1, int(round(frac * idx.size))), idx.size - 1)
        else:
            n_val = 0
        val_idx, train_idx = idx[:n_val], idx[n_val:]
        val[i, val_idx] = 1.0
        train[i, train_idx] = 1.0
    return train, val


def read_chip(path):
    """chip_data.hap (loci x haplotypes) -> typed mask and allele, both (N, D)."""
    obs, allele = [], []
    with open(path) as f:
        for line in f:
            tok = np.array(line.split())
            o = (tok != "?") & (tok != "*")
            a = np.zeros(tok.size, dtype=np.int8)
            a[o] = np.array([t[0] for t in tok[o]], dtype=np.int8)
            obs.append(o)
            allele.append(a)
    return np.vstack(obs).T.copy(), np.vstack(allele).T.copy()


def scores(d, x, maf_locus, locus):
    """Concordance, minor-allele sensitivity and dosage r2 per MAF bin."""
    rows = []
    for name, lo, hi in [("all", -1.0, 0.5)] + BINS:
        sel = (maf_locus[locus] > lo) & (maf_locus[locus] <= hi)
        if not sel.any():
            continue
        dd, xx, ll = d[sel], x[sel], locus[sel]
        call = (dd >= 0.5).astype(np.int8)
        major = (af_global[ll] > 0.5).astype(np.int8)
        minor_carrier = xx != major
        r = np.corrcoef(dd, xx)[0, 1] if xx.std() > 0 else np.nan
        rows.append({
            "bin": name, "cells": int(sel.sum()),
            "concord": float((call == xx).mean()),
            "concord_major_baseline": float((major == xx).mean()),
            "minor_cells": int(minor_carrier.sum()),
            "minor_sens": float((call[minor_carrier] == xx[minor_carrier]).mean()) if minor_carrier.any() else np.nan,
            "dosage_r2": float(r * r) if np.isfinite(r) else np.nan,
        })
    return rows


def main():
    global af_global
    ap = argparse.ArgumentParser()
    ap.add_argument("--chip", required=True)
    ap.add_argument("--block", action="append", required=True)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    obs, allele = read_chip(a.chip)
    n_hap, n_loci = obs.shape
    typed_n = obs.sum(0)
    af_global = np.where(typed_n > 0, (allele * obs).sum(0) / np.maximum(typed_n, 1), 0.0)
    maf = np.minimum(af_global, 1 - af_global)
    print(f"{a.label}: chip {a.chip} haplotypes={n_hap} loci={n_loci} typed cells={int(obs.sum())}")

    parts = {"val": ([], [], []), "train": ([], [], [])}
    for spec in a.block:
        f = spec.split(":")
        path, load_start, core_start, core_end = f[0], int(f[1]), int(f[2]), int(f[3])
        expect = int(f[4]) if len(f) > 4 and f[4] else None
        dec = torch.load(path, map_location="cpu")["decoded"].float().numpy()
        w = dec.shape[1]
        if dec.shape[0] != n_hap:
            raise ValueError(f"{path}: {dec.shape[0]} haplotypes, chip has {n_hap}")
        M = obs[:, load_start:load_start + w].astype(np.float32)
        tr, va = fixed_chip_train_val_split(M, a.val_frac, a.seed)
        n_val = int(va.sum())
        ok = "" if expect is None else ("  [matches log]" if n_val == expect else f"  [MISMATCH: log {expect}]")
        print(f"  {Path(path).name}: load_start={load_start} width={w} core=[{core_start},{core_end}) val cells={n_val}{ok}")
        if expect is not None and n_val != expect:
            raise SystemExit("held-out split does not match the production log; stop")
        lo, hi = core_start - load_start, core_end - load_start
        for key, m in (("val", va), ("train", tr)):
            ii, jj = np.nonzero(m[:, lo:hi] > 0.5)
            jj_abs = jj + core_start
            parts[key][0].append(dec[ii, jj + lo])
            parts[key][1].append(allele[ii, jj_abs])
            parts[key][2].append(jj_abs)
        del dec, M, tr, va

    out_rows = []
    for key in ("val", "train"):
        d = np.concatenate(parts[key][0])
        x = np.concatenate(parts[key][1])
        loc = np.concatenate(parts[key][2])
        for r in scores(d, x, maf, loc):
            r = {"dataset": a.label, "cells_used": key, **r}
            out_rows.append(r)
            print("  " + "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cols = list(out_rows[0].keys())
    with open(a.out, "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in out_rows:
            fh.write("\t".join(f"{r[c]:.6f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
