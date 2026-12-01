#!/usr/bin/env python3
"""Suggest GINC_TRAIN_POS_WINDOW from genetic map or VCF (no hard-coded coords).

Smoke / budget path: take a contiguous bp span (env GINC_SMOKE_BP_SPAN, default
3e6) centered on the map/VCF extent. Prints a single ``chrom:start-end`` line.

Examples (from src/ginc):
  python suggest_train_pos_window.py --map ../../data/GAsP_chr19/GAsP_gen_map_chr19_10kb_omni.txt
  python suggest_train_pos_window.py --vcf ../../data/GAsP_chr19/...masked.vcf.gz
"""

from __future__ import annotations

import argparse
import gzip
import os
import sys
from pathlib import Path
from typing import Optional, Tuple


def _open(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def extent_from_map(path: str) -> Tuple[str, int, int]:
    """Genetic maps: chrom pos ... (skip headers / non-numeric pos)."""
    chrom = ""
    lo: Optional[int] = None
    hi: Optional[int] = None
    with _open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.replace(",", " ").split()
            if len(parts) < 2:
                continue
            c, p = parts[0], parts[1]
            if c.lower() in ("chr", "chromosome", "chrom"):
                continue
            try:
                pos = int(float(p))
            except ValueError:
                continue
            if not chrom:
                chrom = c if c.lower().startswith("chr") else f"chr{c}"
            lo = pos if lo is None else min(lo, pos)
            hi = pos if hi is None else max(hi, pos)
    if not chrom or lo is None or hi is None or hi < lo:
        raise ValueError(f"no positions in genetic map: {path}")
    return chrom, int(lo), int(hi)


def extent_from_vcf(path: str) -> Tuple[str, int, int]:
    chrom = ""
    lo: Optional[int] = None
    hi: Optional[int] = None
    with _open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.split("\t", 3)
            if len(parts) < 2:
                continue
            c, p = parts[0], parts[1]
            try:
                pos = int(p)
            except ValueError:
                continue
            if not chrom:
                chrom = c
            lo = pos if lo is None else min(lo, pos)
            hi = pos if hi is None else max(hi, pos)
            # Fast path: only need extent; still scan (no index required).
    if not chrom or lo is None or hi is None or hi < lo:
        raise ValueError(f"no positions in VCF: {path}")
    return chrom, int(lo), int(hi)


def suggest_window(
    chrom: str,
    lo: int,
    hi: int,
    span: int,
) -> str:
    span = max(1, int(span))
    width = int(hi) - int(lo) + 1
    if width <= span:
        return f"{chrom}:{lo}-{hi}"
    mid = (int(lo) + int(hi)) // 2
    half = span // 2
    a = max(int(lo), mid - half)
    b = min(int(hi), a + span - 1)
    a = max(int(lo), b - span + 1)
    return f"{chrom}:{a}-{b}"


def apply_bp_buffer(
    chrom: str,
    extent_lo: int,
    extent_hi: int,
    start: int,
    end: int,
    buffer_bp: int,
) -> str:
    """IMPUTE5 ``--buffer-region`` analog: expand a core window, clamp to extent.

    ``buffer_bp`` comes from env/CLI (other_tools launchers use a 5 Mb flank
    around ``--r``). Zero leaves the core unchanged.
    """
    b = max(0, int(buffer_bp or 0))
    a = max(int(extent_lo), int(start) - b)
    c = min(int(extent_hi), int(end) + b)
    if c < a:
        a, c = int(extent_lo), int(extent_hi)
    return f"{chrom}:{a}-{c}"


def expand_region_window(
    region: str,
    buffer_bp: int,
    map_path: str = "",
    vcf_path: str = "",
) -> str:
    """Expand ``chrom:start-end`` by ``buffer_bp``, clamp to map/VCF extent.

    Contig id prefers VCF (Job C / bcftools). Used for Ideal smoke TRAIN_POS
    when Job C scores a core window but CHIP_HMM needs IMPUTE-style flanks.
    Without map/VCF, expand unbound (caller must ensure sites exist).
    """
    chrom, start, end = parse_region(region)
    map_ok = bool(map_path and os.path.isfile(map_path))
    vcf_ok = bool(vcf_path and os.path.isfile(vcf_path))
    b = max(0, int(buffer_bp or 0))
    if not map_ok and not vcf_ok:
        a = max(0, int(start) - b)
        c = int(end) + b
        if c < a:
            a, c = int(start), int(end)
        return f"{chrom}:{a}-{c}"
    extent_lo, extent_hi = int(start), int(end)
    out_chrom = chrom
    if map_ok and vcf_ok:
        m_chrom, m_lo, m_hi = extent_from_map(map_path)
        v_chrom, v_lo, v_hi = extent_from_vcf(vcf_path)
        out_chrom = v_chrom
        extent_lo = max(int(m_lo), int(v_lo))
        extent_hi = min(int(m_hi), int(v_hi))
        if extent_hi < extent_lo:
            out_chrom, extent_lo, extent_hi = v_chrom, int(v_lo), int(v_hi)
    elif map_ok:
        out_chrom, extent_lo, extent_hi = extent_from_map(map_path)
    else:
        out_chrom, extent_lo, extent_hi = extent_from_vcf(vcf_path)
    return apply_bp_buffer(
        out_chrom, extent_lo, extent_hi, start, end, buffer_bp
    )


def launch_function_sh(root: Optional[str] = None) -> Path:
    if root:
        return Path(root) / "other_tools" / "launch_function.sh"
    here = Path(__file__).resolve()
    return here.parents[1] / "other_tools" / "launch_function.sh"


def impute_buffer_bp(path: Optional[str] = None) -> int:
    """Read IMPUTE5 ``BUFFER=`` from ``other_tools/launch_function.sh``.

    No new flank number in Ideal code — the launcher already owns 5 Mb.
    Order: explicit ``path`` → ``GINC_IMPUTE_BUFFER_BP`` env → launch file.
    Missing file / missing key → 0 (core window only; CHIP_HMM bridge loses
    chunk-seam flanks — sync ``other_tools/launch_function.sh``).
    """
    if path is None or str(path).strip() == "":
        env = os.environ.get("GINC_IMPUTE_BUFFER_BP", "")
        if env is not None and str(env).strip() != "":
            try:
                return max(0, int(float(env)))
            except ValueError:
                pass
    p = Path(path) if path else launch_function_sh()
    if not p.is_file():
        return 0
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s.startswith("BUFFER="):
            continue
        raw = s.split("=", 1)[1].split("#", 1)[0].strip()
        if raw == "":
            return 0
        try:
            return max(0, int(float(raw)))
        except ValueError:
            return 0
    return 0


def resolve_smoke_bp_buffer(
    explicit=None,
    launch_path: Optional[str] = None,
) -> int:
    """CLI/env override, else IMPUTE launcher BUFFER, else 0."""
    if explicit is not None and str(explicit).strip() != "":
        try:
            return max(0, int(float(explicit)))
        except ValueError:
            return 0
    env = os.environ.get("GINC_SMOKE_BP_BUFFER", "")
    if env.strip() != "":
        try:
            return max(0, int(float(env)))
        except ValueError:
            return 0
    return impute_buffer_bp(launch_path)


def parse_region(win: str):
    chrom, rest = str(win).split(":", 1)
    start_s, end_s = rest.split("-", 1)
    return chrom, int(start_s), int(end_s)


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--map", default="", help="Genetic map path")
    ap.add_argument("--vcf", default="", help="VCF/VCF.gz path")
    ap.add_argument(
        "--span",
        type=int,
        default=None,
        help="Bp span (env GINC_SMOKE_BP_SPAN, default 3000000)",
    )
    ap.add_argument(
        "--buffer",
        type=int,
        default=None,
        help="Bp flank each side (env GINC_SMOKE_BP_BUFFER, else IMPUTE BUFFER)",
    )
    ap.add_argument(
        "--print-impute-buffer",
        action="store_true",
        help="Print other_tools launch BUFFER= (bp) and exit",
    )
    ap.add_argument(
        "--region",
        default="",
        help="Core chrom:start-end to expand by --buffer (Ideal smoke TRAIN_POS)",
    )
    args = ap.parse_args(argv)
    if args.print_impute_buffer:
        print(impute_buffer_bp())
        return 0
    buffer_bp = args.buffer
    if buffer_bp is None:
        buffer_bp = resolve_smoke_bp_buffer()
    map_path = args.map or os.environ.get("GINC_GENETIC_MAP", "")
    vcf_path = args.vcf or os.environ.get("GINC_CHIP_PATH", "")
    if args.region and str(args.region).strip() not in ("", "0"):
        try:
            win = expand_region_window(
                str(args.region).strip(),
                int(buffer_bp),
                map_path=map_path,
                vcf_path=vcf_path,
            )
        except Exception as exc:
            print(f"ERROR: --region expand failed: {exc}", file=sys.stderr)
            return 2
        print(win)
        print(
            f"# expand_region_window core={args.region.strip()} "
            f"buffer={buffer_bp} -> {win}",
            file=sys.stderr,
        )
        return 0
    span = args.span
    if span is None:
        span = int(os.environ.get("GINC_SMOKE_BP_SPAN", "3000000"))
    map_ok = bool(map_path and os.path.isfile(map_path))
    vcf_ok = bool(vcf_path and os.path.isfile(vcf_path))
    if map_ok and vcf_ok:
        # Map owns genetic extent; VCF contig id must win for bcftools -r /
        # Job C keys (chr19 vs 19 mismatch empties AF windows / export).
        m_chrom, m_lo, m_hi = extent_from_map(map_path)
        v_chrom, v_lo, v_hi = extent_from_vcf(vcf_path)
        chrom = v_chrom
        lo = max(int(m_lo), int(v_lo))
        hi = min(int(m_hi), int(v_hi))
        if hi < lo:
            chrom, lo, hi = v_chrom, int(v_lo), int(v_hi)
            src = "vcf"
        else:
            src = f"map+vcf_chrom({m_chrom}->{v_chrom})"
    elif map_ok:
        chrom, lo, hi = extent_from_map(map_path)
        src = "map"
    elif vcf_ok:
        chrom, lo, hi = extent_from_vcf(vcf_path)
        src = "vcf"
    else:
        print(
            "ERROR: need readable --map/--vcf or GINC_GENETIC_MAP/GINC_CHIP_PATH",
            file=sys.stderr,
        )
        return 2
    core = suggest_window(chrom, lo, hi, span)
    _, core_a, core_b = parse_region(core)
    win = apply_bp_buffer(chrom, lo, hi, core_a, core_b, buffer_bp)
    print(win)
    print(
        f"# suggest_train_pos_window src={src} extent={chrom}:{lo}-{hi} "
        f"span={span} buffer={buffer_bp} core={core} -> {win}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
