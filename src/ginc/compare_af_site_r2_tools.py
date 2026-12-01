#!/usr/bin/env python3
"""Compare AF-bin site R² TSVs (GINC vs Beagle). Rare bins drive Ideal-Impute GO.

Bin edges and rare threshold come from CLI/env — not hard-coded in product code.
Exit 0 if every compared rare bin (maf_hi ≤ rare_maf_max) has GINC ≥ Beagle − ε.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return float(default)
    return float(raw)


def load_af_tsv(path: Path) -> List[Tuple[float, float, int, float]]:
    rows: List[Tuple[float, float, int, float]] = []
    with path.open(encoding="utf-8") as fh:
        header = fh.readline()
        if "maf_lo" not in header:
            raise ValueError(f"unexpected header in {path}: {header!r}")
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            lo, hi, n, mean = float(parts[0]), float(parts[1]), int(parts[2]), parts[3]
            mean_f = float("nan") if mean.lower() == "nan" else float(mean)
            rows.append((lo, hi, n, mean_f))
    return rows


def compare(
    ginc_rows: Sequence[Tuple[float, float, int, float]],
    beagle_rows: Sequence[Tuple[float, float, int, float]],
    rare_maf_max: float,
    eps: float,
    min_sites: int,
) -> Tuple[bool, List[str]]:
    by_b = {(lo, hi): (n, m) for lo, hi, n, m in beagle_rows}
    lines: List[str] = []
    ok_all = True
    compared = 0
    for lo, hi, n_g, m_g in ginc_rows:
        if hi > rare_maf_max + 1e-15:
            continue
        key = (lo, hi)
        if key not in by_b:
            lines.append(f"SKIP MAF[{lo},{hi}]: missing in Beagle TSV")
            continue
        n_b, m_b = by_b[key]
        if n_g < min_sites or n_b < min_sites:
            lines.append(
                f"SKIP MAF[{lo},{hi}]: n_ginc={n_g} n_beagle={n_b} < min_sites={min_sites}"
            )
            continue
        if m_g != m_g or m_b != m_b:
            lines.append(f"SKIP MAF[{lo},{hi}]: nan mean")
            continue
        delta = m_g - m_b
        verdict = "PASS" if delta >= -eps else "FAIL"
        if verdict == "FAIL":
            ok_all = False
        compared += 1
        lines.append(
            f"{verdict} MAF[{lo},{hi}]: ginc={m_g:.6f} beagle={m_b:.6f} "
            f"delta={delta:+.6f} n=({n_g},{n_b})"
        )
    if compared == 0:
        ok_all = False
        lines.append("FAIL: no rare bins compared")
    return ok_all, lines


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ginc", required=True, help="GINC AF-bin TSV from baseline_af_site_r2")
    ap.add_argument("--beagle", required=True, help="Beagle AF-bin TSV")
    ap.add_argument(
        "--rare-maf-max",
        type=float,
        default=None,
        help="Compare bins with maf_hi ≤ this (env GINC_JOB_C_RARE_MAF_MAX)",
    )
    ap.add_argument(
        "--eps",
        type=float,
        default=None,
        help="Allow GINC within ε below Beagle (env GINC_JOB_C_RARE_EPS)",
    )
    ap.add_argument(
        "--min-sites",
        type=int,
        default=None,
        help="Min sites per bin (env GINC_JOB_C_RARE_MIN_SITES)",
    )
    args = ap.parse_args(argv)
    rare_max = (
        float(args.rare_maf_max)
        if args.rare_maf_max is not None
        else _env_float("GINC_JOB_C_RARE_MAF_MAX", 0.01)
    )
    eps = (
        float(args.eps)
        if args.eps is not None
        else _env_float("GINC_JOB_C_RARE_EPS", 1e-4)
    )
    min_sites = (
        int(args.min_sites)
        if args.min_sites is not None
        else int(_env_float("GINC_JOB_C_RARE_MIN_SITES", 1))
    )
    g_path, b_path = Path(args.ginc), Path(args.beagle)
    for label, p in (("ginc", g_path), ("beagle", b_path)):
        if not p.is_file():
            print(f"ERROR: {label} missing: {p}", file=sys.stderr)
            return 2
    g_rows = load_af_tsv(g_path)
    b_rows = load_af_tsv(b_path)
    ok, lines = compare(g_rows, b_rows, rare_max, eps, min_sites)
    print(f"=== Job C rare AF-bin (maf_hi<={rare_max}, eps={eps}) ===")
    for line in lines:
        print(f"  {line}")
    print(f"  overall: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
