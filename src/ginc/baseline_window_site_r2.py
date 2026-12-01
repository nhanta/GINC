#!/usr/bin/env python3
"""Per-variant dosage R² restricted to bp windows (e.g. chr7 102–105 Mb).

Windows via --windows (config/env), not hard-coded Ideal-Impute constants.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from baseline_af_site_r2 import per_site_r2
from compare_imputed_gt_r2 import load_imputed_dosages, scan_wgs_matching


def parse_windows(spec: str) -> List[Tuple[str, int, int]]:
    """'chr7:102000000-105000000,chr7:...' or '102000000-105000000' (default chrom)."""
    default_chrom = os.environ.get("GINC_EVAL_CHROM", "chr7")
    out: List[Tuple[str, int, int]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        chrom = default_chrom
        rng = part
        if ":" in part:
            chrom, rng = part.split(":", 1)
            chrom = chrom.strip()
            rng = rng.strip()
        lo_s, hi_s = rng.replace("–", "-").split("-", 1)
        out.append((chrom, int(lo_s), int(hi_s)))
    if not out:
        raise ValueError("empty --windows")
    return out


def chroms_match(a: str, b: str) -> bool:
    """VCF contig vs Job C window: ``chr19`` and ``19`` are the same region."""
    from compare_imputed_gt_r2 import normalize_contig

    return normalize_contig(a) == normalize_contig(b)


def run(
    imputed: str,
    wgs: str,
    out_tsv: Path,
    windows: Sequence[Tuple[str, int, int]],
    min_n: int,
) -> None:
    samples, imp_table = load_imputed_dosages(imputed)
    idx = {s: i for i, s in enumerate(samples)}
    wgs_table = scan_wgs_matching(wgs, imp_table, idx, len(samples))

    sums = [0.0] * len(windows)
    counts = [0] * len(windows)
    skipped = 0
    for key, imp_row in imp_table.items():
        chrom, pos_s, _ref, _alt = key[0], key[1], key[2], key[3]
        try:
            pos = int(pos_s)
        except ValueError:
            skipped += 1
            continue
        wgs_row = wgs_table.get(key)
        if wgs_row is None:
            continue
        r2, n = per_site_r2(imp_row, wgs_row)
        if n < min_n or r2 != r2:
            skipped += 1
            continue
        hit = False
        for i, (wchrom, lo, hi) in enumerate(windows):
            if chroms_match(chrom, wchrom) and lo <= pos <= hi:
                sums[i] += r2
                counts[i] += 1
                hit = True
        if not hit:
            skipped += 1

    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with out_tsv.open("w", encoding="utf-8") as fh:
        fh.write("chrom\tpos_lo\tpos_hi\tn_sites\tmean_site_r2\n")
        for i, (chrom, lo, hi) in enumerate(windows):
            n = counts[i]
            mean = "nan" if n == 0 else f"{sums[i] / n:.6f}"
            fh.write(f"{chrom}\t{lo}\t{hi}\t{n}\t{mean}\n")

    print(
        f"Window site R²: shared={len(wgs_table)}/{len(imp_table)} "
        f"in_windows={sum(counts)} skipped={skipped} out={out_tsv}"
    )
    for i, (chrom, lo, hi) in enumerate(windows):
        n = counts[i]
        mean = float("nan") if n == 0 else sums[i] / n
        label = f"{chrom}:{lo}-{hi}"
        if n:
            print(f"  {label}: n={n} mean_site_r2={mean:.6f}")
        else:
            print(f"  {label}: n=0")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--imputed", required=True)
    ap.add_argument("--wgs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--windows",
        default=os.environ.get(
            "GINC_JOB_C_BP_WINDOWS", "chr7:102000000-105000000"
        ),
        help="Comma windows chrom:start-end (env GINC_JOB_C_BP_WINDOWS)",
    )
    ap.add_argument("--min-n", type=int, default=20)
    args = ap.parse_args(argv)
    for label, path in (("imputed", args.imputed), ("wgs", args.wgs)):
        if not Path(path).is_file():
            print(f"ERROR: {label} missing: {path}", file=sys.stderr)
            return 2
    windows = parse_windows(args.windows)
    run(args.imputed, args.wgs, Path(args.out), windows, args.min_n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
