#!/usr/bin/env python3
"""Per-sample genotype-dosage R² (imputed vs WGS). Stdlib only.

Fallback when Compare_imputation_to_WGS.py is not on the cluster. Uses FORMAT/GT
(diploid ALT dosage). Writes a TSV with an ``r2`` column so Job C aggregation
matches the external calculator layout.
"""

from __future__ import annotations

import argparse
import gzip
import math
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, TextIO, Tuple

VariantKey = Tuple[str, str, str, str]


def open_text(path: str) -> TextIO:
    if path.endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path, "r", encoding="utf-8")


def normalize_contig(chrom: str) -> str:
    """Canonical contig for matching (``chr19`` and ``19`` → ``19``)."""
    s = str(chrom).strip()
    if len(s) > 3 and s[:3].lower() == "chr":
        return s[3:]
    return s


def prefer_ds_from_env(explicit: Optional[bool] = None) -> bool:
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("GINC_JOB_C_PREFER_DS", "1")
    return str(raw).strip().lower() not in ("0", "false", "no", "off")


def ds_field_dosage(token: str) -> Optional[float]:
    if token in {"", "."}:
        return None
    try:
        return float(token)
    except ValueError:
        return None


def gt_dosage(gt: str) -> Optional[float]:
    if not gt or gt == ".":
        return None
    token = gt.split(":", 1)[0]
    if token in {".", "./.", ".|."}:
        return None
    alleles = token.replace("|", "/").split("/")
    vals: List[int] = []
    for a in alleles:
        if a in {"", "."}:
            return None
        if a not in {"0", "1"}:
            return None
        vals.append(int(a))
    if not vals:
        return None
    return float(sum(vals))


def pearson_r2(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return float("nan")
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((a - mx) ** 2 for a in xs)
    vy = sum((b - my) ** 2 for b in ys)
    # Truth flat → R² undefined. Pred flat vs varying truth → R² = 0 (missed all signal).
    if vy <= 0.0:
        return float("nan")
    if vx <= 0.0:
        return 0.0
    cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    r = cov / math.sqrt(vx * vy)
    return r * r


def _parse_header_samples(line: str) -> List[str]:
    cols = line.rstrip("\n").split("\t")
    if len(cols) < 10:
        raise ValueError("VCF has no sample columns")
    return cols[9:]


def _record_key_and_dosages(
    line: str,
    n_samples: int,
    prefer_ds: Optional[bool] = None,
) -> Optional[Tuple[VariantKey, List[Optional[float]]]]:
    if not line or line.startswith("#"):
        return None
    cols = line.rstrip("\n").split("\t")
    if len(cols) < 9 + n_samples:
        return None
    chrom, pos, _vid, ref, alt = cols[0], cols[1], cols[2], cols[3], cols[4]
    alt0 = alt.split(",", 1)[0]
    fmt = cols[8].split(":")
    try:
        gt_i = fmt.index("GT")
    except ValueError:
        return None
    ds_i = fmt.index("DS") if "DS" in fmt else None
    use_ds = prefer_ds_from_env(prefer_ds) and ds_i is not None
    dosages: List[Optional[float]] = []
    for s in cols[9 : 9 + n_samples]:
        fields = s.split(":")
        dos: Optional[float] = None
        if use_ds and ds_i is not None and ds_i < len(fields):
            dos = ds_field_dosage(fields[ds_i])
        if dos is None:
            gt = fields[gt_i] if gt_i < len(fields) else "."
            dos = gt_dosage(gt)
        dosages.append(dos)
    return (normalize_contig(chrom), pos, ref, alt0), dosages


def load_imputed_dosages(
    path: str,
    prefer_ds: Optional[bool] = None,
) -> Tuple[List[str], Dict[VariantKey, List[Optional[float]]]]:
    table: Dict[VariantKey, List[Optional[float]]] = {}
    with open_text(path) as fh:
        samples: Optional[List[str]] = None
        for line in fh:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                samples = _parse_header_samples(line)
                continue
            if samples is None:
                continue
            parsed = _record_key_and_dosages(
                line, len(samples), prefer_ds=prefer_ds
            )
            if parsed is None:
                continue
            key, dos = parsed
            table[key] = dos
    if not samples:
        raise ValueError(f"No VCF samples in {path}")
    return samples, table


def scan_wgs_matching(
    path: str,
    want: Dict[VariantKey, List[Optional[float]]],
    sample_index: Dict[str, int],
    n_imp: int,
) -> Dict[VariantKey, List[Optional[float]]]:
    out: Dict[VariantKey, List[Optional[float]]] = {}
    with open_text(path) as fh:
        samples: Optional[List[str]] = None
        remap: Optional[List[Optional[int]]] = None
        for line in fh:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                samples = _parse_header_samples(line)
                remap = [sample_index.get(s) for s in samples]
                continue
            if samples is None or remap is None:
                continue
            parsed = _record_key_and_dosages(line, len(samples), prefer_ds=False)
            if parsed is None:
                continue
            key, dos = parsed
            if key not in want:
                continue
            aligned: List[Optional[float]] = [None] * n_imp
            for src_i, dest_i in enumerate(remap):
                if dest_i is None:
                    continue
                aligned[dest_i] = dos[src_i]
            out[key] = aligned
            if len(out) == len(want):
                break
    return out


def per_sample_r2(
    samples: List[str],
    imputed: Dict[VariantKey, List[Optional[float]]],
    wgs: Dict[VariantKey, List[Optional[float]]],
) -> List[Tuple[str, float, int]]:
    n = len(samples)
    xs: List[List[float]] = [[] for _ in range(n)]
    ys: List[List[float]] = [[] for _ in range(n)]
    for key, imp_row in imputed.items():
        wgs_row = wgs.get(key)
        if wgs_row is None:
            continue
        for i in range(n):
            a, b = imp_row[i], wgs_row[i]
            if a is None or b is None:
                continue
            xs[i].append(a)
            ys[i].append(b)
    rows = []
    for i, name in enumerate(samples):
        rows.append((name, pearson_r2(xs[i], ys[i]), len(xs[i])))
    return rows


def write_sample_tsv(path: Path, rows: Iterable[Tuple[str, float, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        fh.write("sample\tr2\tn_variants\n")
        for name, r2, n in rows:
            r2_s = "nan" if r2 != r2 else f"{r2:.8f}"
            fh.write(f"{name}\t{r2_s}\t{n}\n")


def run_compare(imputed: str, wgs: str, sout: str, vout: str = "") -> None:
    samples, imp_table = load_imputed_dosages(imputed)
    idx = {s: i for i, s in enumerate(samples)}
    wgs_table = scan_wgs_matching(wgs, imp_table, idx, len(samples))
    rows = per_sample_r2(samples, imp_table, wgs_table)
    write_sample_tsv(Path(sout), rows)
    n_shared = len(wgs_table)
    mean_r2 = 0.0
    n_ok = 0
    for _n, r2, nv in rows:
        if r2 == r2:
            mean_r2 += r2
            n_ok += 1
    mean_s = "nan" if n_ok == 0 else f"{mean_r2 / n_ok:.6f}"
    print(
        f"GT-dosage R²: imputed={imputed} wgs={wgs} "
        f"shared_variants={n_shared}/{len(imp_table)} "
        f"samples={len(samples)} mean_r2={mean_s}"
    )
    if vout:
        Path(vout).parent.mkdir(parents=True, exist_ok=True)
        Path(vout).write_text(
            "note\tGT-dosage fallback does not write per-variant IQS; "
            "see sample r2 TSV.\n",
            encoding="utf-8",
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--imputed", required=True)
    ap.add_argument("--wgs", required=True)
    ap.add_argument("--sout", required=True)
    ap.add_argument("--vout", default="")
    args = ap.parse_args(argv)
    for label, path in (("imputed", args.imputed), ("wgs", args.wgs)):
        if not Path(path).is_file():
            print(f"ERROR: {label} VCF not found: {path}", file=sys.stderr)
            return 2
    run_compare(args.imputed, args.wgs, args.sout, args.vout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
