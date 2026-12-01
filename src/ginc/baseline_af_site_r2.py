#!/usr/bin/env python3
"""AF-stratified per-variant dosage R² (imputed vs WGS). Verification only.

Reuses loaders from compare_imputed_gt_r2. AF from WGS dosages among non-missing
samples. Bin edges via --af-bins (config), not hard-coded in Ideal-Impute.

Optional ``--windows`` (same as baseline_window_site_r2 / GINC_JOB_C_BP_WINDOWS)
restricts sites to the Job C core so smoke IMPUTE-style buffer flanks do not
dilute rare AF bins.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from compare_imputed_gt_r2 import (
    load_imputed_dosages,
    pearson_r2,
    scan_wgs_matching,
)


def parse_bins(spec: str) -> List[float]:
    edges = [float(x) for x in spec.split(",") if x.strip() != ""]
    if len(edges) < 2:
        raise ValueError("--af-bins needs at least two edges")
    for a, b in zip(edges, edges[1:]):
        if b <= a:
            raise ValueError("af-bins must be strictly increasing")
    return edges


def site_af(wgs_row: Sequence[Optional[float]]) -> Optional[float]:
    vals = [v for v in wgs_row if v is not None]
    if not vals:
        return None
    # diploid dosage 0/1/2 → allele frequency
    return sum(vals) / (2.0 * len(vals))


def bin_index(af: float, edges: Sequence[float]) -> Optional[int]:
    # [e0,e1), ..., [e_{k-2}, e_{k-1}]
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        if i == len(edges) - 2:
            if lo <= af <= hi:
                return i
        elif lo <= af < hi:
            return i
    return None


def per_site_r2(
    imp: List[Optional[float]], wgs: List[Optional[float]]
) -> Tuple[float, int]:
    xs: List[float] = []
    ys: List[float] = []
    for a, b in zip(imp, wgs):
        if a is None or b is None:
            continue
        xs.append(a)
        ys.append(b)
    return pearson_r2(xs, ys), len(xs)


def _in_windows(
    chrom: str,
    pos: int,
    windows: Optional[Sequence[Tuple[str, int, int]]],
) -> bool:
    if not windows:
        return True
    from baseline_window_site_r2 import chroms_match

    for wchrom, lo, hi in windows:
        if chroms_match(chrom, wchrom) and lo <= pos <= hi:
            return True
    return False


def run(
    imputed: str,
    wgs: str,
    out_tsv: Path,
    edges: Sequence[float],
    min_n: int,
    windows: Optional[Sequence[Tuple[str, int, int]]] = None,
) -> None:
    samples, imp_table = load_imputed_dosages(imputed)
    idx = {s: i for i, s in enumerate(samples)}
    wgs_table = scan_wgs_matching(wgs, imp_table, idx, len(samples))

    n_bins = len(edges) - 1
    sums = [0.0] * n_bins
    counts = [0] * n_bins
    skipped = 0
    for key, imp_row in imp_table.items():
        chrom, pos_s, _ref, _alt = key[0], key[1], key[2], key[3]
        try:
            pos = int(pos_s)
        except ValueError:
            skipped += 1
            continue
        if not _in_windows(chrom, pos, windows):
            skipped += 1
            continue
        wgs_row = wgs_table.get(key)
        if wgs_row is None:
            continue
        af = site_af(wgs_row)
        if af is None:
            skipped += 1
            continue
        # fold to MAF for rare-focused bins
        maf = min(af, 1.0 - af)
        bi = bin_index(maf, edges)
        if bi is None:
            skipped += 1
            continue
        r2, n = per_site_r2(imp_row, wgs_row)
        if n < min_n or r2 != r2:
            skipped += 1
            continue
        sums[bi] += r2
        counts[bi] += 1

    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with out_tsv.open("w", encoding="utf-8") as fh:
        fh.write("maf_lo\tmaf_hi\tn_sites\tmean_site_r2\n")
        for i in range(n_bins):
            lo, hi = edges[i], edges[i + 1]
            n = counts[i]
            mean = "nan" if n == 0 else f"{sums[i] / n:.6f}"
            fh.write(f"{lo}\t{hi}\t{n}\t{mean}\n")
    win_note = ""
    if windows:
        win_note = f" windows={','.join(f'{c}:{a}-{b}' for c, a, b in windows)}"
    print(
        f"AF-stratified site R²: shared={len(wgs_table)}/{len(imp_table)} "
        f"binned_ok={sum(counts)} skipped={skipped} out={out_tsv}{win_note}"
    )
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        n = counts[i]
        mean = float("nan") if n == 0 else sums[i] / n
        print(
            f"  MAF [{lo},{hi}]: n={n} mean_site_r2={mean:.6f}"
            if n
            else f"  MAF [{lo},{hi}]: n=0"
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--imputed", required=True)
    ap.add_argument("--wgs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--af-bins",
        default="0,0.001,0.005,0.01,0.05,0.2,0.5",
        help="Comma MAF edges (config). Last bin includes right edge.",
    )
    ap.add_argument("--min-n", type=int, default=20, help="Min paired samples per site")
    ap.add_argument(
        "--windows",
        default="",
        help="Optional bp windows (GINC_JOB_C_BP_WINDOWS). Empty = all sites.",
    )
    args = ap.parse_args(argv)
    for label, path in (("imputed", args.imputed), ("wgs", args.wgs)):
        if not Path(path).is_file():
            print(f"ERROR: {label} missing: {path}", file=sys.stderr)
            return 2
    edges = parse_bins(args.af_bins)
    windows = None
    win_spec = (args.windows or "").strip()
    if win_spec and win_spec != "0":
        from baseline_window_site_r2 import parse_windows

        windows = parse_windows(win_spec)
    run(
        args.imputed,
        args.wgs,
        Path(args.out),
        edges,
        args.min_n,
        windows=windows,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
