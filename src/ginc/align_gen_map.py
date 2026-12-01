#!/usr/bin/env python3
"""Align a raw (sparse) genetic map to target SNP positions from a legend file.

The raw genetic map is expected to have 4 whitespace-separated columns:
    chr  position  COMBINED_rate(cM/Mb)  Genetic_Map(cM)
A header line is supported but not required.

Output (tab-separated, with header):
    pos  cM  is_original

- One row per target SNP (N loci). Recombination intervals (N-1) are defined
  between consecutive rows: interval j uses pos[j], pos[j+1] and cM[j], cM[j+1].
- `is_original == 1` iff `pos` matches a position in the raw map for the given
  chromosome. At every such row, ``pos`` and ``cM`` are **exactly** the values
  from the raw map (no blending).
- Unmatched rows inherit the **dense population raw map curve** via
  ``np.interp`` on cumulative cM (HapMap-style), not only linear bp between
  sparse anchors. Outside the raw map bp span, extrapolate using the local
  raw-map slope at the nearest end (fallback ``default_rate`` if degenerate).

Optional reference panel (``.hap``, one row per legend SNP, columns = haplotypes):
  Interval genetic distances are blended with ref-LD weights
  ``w = -log(clamp(r²))`` on a smoothed adjacent-r² track. Blend strength is
  scaled per anchor segment by LD informativeness (coefficient of variation);
  uniform weights (typical when all r² ~ 0) reduce toward interpolation-only.
  Segment integration starts at each anchor ``cM`` so endpoints stay exact
  without a global cumsum + overwrite.

`default_rate` defaults to the chromosome's mean rate from the raw map
(``(raw_cM[-1] - raw_cM[0]) / (raw_pos[-1] - raw_pos[0]) * 1e6``), clipped to
a sane range, and can be overridden via ``--default_rate``.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

from utils import genetic_interval_rates_cmpmb


def _normalize_chr(c):
    s = str(c).strip()
    if s.lower().startswith("chr"):
        s = s[3:]
    return s


def _read_raw_map(path):
    head = pd.read_csv(path, sep=r"\s+", header=None, nrows=1,
                       dtype=str, engine="python")
    has_header = True
    try:
        int(str(head.iloc[0, 1]))
        has_header = False
    except (ValueError, IndexError):
        has_header = True

    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=0 if has_header else None,
        dtype=str,
        engine="python",
    )
    if df.shape[1] < 4:
        raise RuntimeError(
            f"Raw genetic map must have >= 4 columns, got {df.shape[1]}: {path}"
        )
    df = df.iloc[:, :4]
    df.columns = ["chr", "pos", "cM_per_Mb", "cM"]
    return df


def _read_legend_positions(path):
    df = pd.read_csv(path, sep=r"\s+")
    if "position" in df.columns:
        return df["position"].astype(np.int64).to_numpy()
    return df.iloc[:, 1].astype(np.int64).to_numpy()


def _endpoint_rate_cmpmb(raw_pos, raw_cm, default_rate):
    """Local cM/Mb slope at the ends of the sorted raw map."""
    if len(raw_pos) < 2:
        return float(default_rate), float(default_rate)
    dbp_l = float(raw_pos[1] - raw_pos[0])
    dbp_r = float(raw_pos[-1] - raw_pos[-2])
    rate_l = (raw_cm[1] - raw_cm[0]) / max(dbp_l, 1.0) * 1e6
    rate_r = (raw_cm[-1] - raw_cm[-2]) / max(dbp_r, 1.0) * 1e6
    if not np.isfinite(rate_l) or rate_l <= 0:
        rate_l = float(default_rate)
    if not np.isfinite(rate_r) or rate_r <= 0:
        rate_r = float(default_rate)
    return float(rate_l), float(rate_r)


def _fill_using_raw_curve(
    tgt_pos, matched, search_idx, raw_pos, raw_cm, default_rate
):
    """Map legend SNPs onto the dense raw population cM curve (length N)."""
    N = len(tgt_pos)
    cm = np.empty(N, dtype=np.float64)

    if len(raw_pos) == 0:
        raise RuntimeError("raw genetic map has no positions after filtering")

    rate_l, rate_r = _endpoint_rate_cmpmb(raw_pos, raw_cm, default_rate)

    if len(raw_pos) == 1:
        cm[:] = raw_cm[0]
    else:
        in_span = (tgt_pos >= raw_pos[0]) & (tgt_pos <= raw_pos[-1])
        cm[in_span] = np.interp(
            tgt_pos[in_span].astype(np.float64),
            raw_pos.astype(np.float64),
            raw_cm.astype(np.float64),
        )
        below = tgt_pos < raw_pos[0]
        if np.any(below):
            cm[below] = (
                raw_cm[0]
                - (raw_pos[0] - tgt_pos[below]).astype(np.float64) * rate_l * 1e-6
            )
        above = tgt_pos > raw_pos[-1]
        if np.any(above):
            cm[above] = (
                raw_cm[-1]
                + (tgt_pos[above] - raw_pos[-1]).astype(np.float64) * rate_r * 1e-6
            )

    if matched.any():
        cm[matched] = raw_cm[search_idx[matched]]

    return cm


def _read_ref_hap(path, n_loci, max_hap, seed):
    """Load reference hap matrix as (n_hap, n_loci); rows in file = SNPs in legend order."""
    df = pd.read_csv(path, header=None, sep=r"\s+", engine="python")
    if df.shape[0] != n_loci:
        raise RuntimeError(
            f"Reference hap rows ({df.shape[0]}) != legend positions ({n_loci}): {path}"
        )
    arr = df.to_numpy(dtype=np.float64)
    if max_hap > 0 and arr.shape[1] > max_hap:
        rng = np.random.default_rng(seed)
        cols = rng.choice(arr.shape[1], size=max_hap, replace=False)
        arr = arr[:, cols]
    return arr.T


def _adjacent_r2_from_ref(ref_gts, eps=1e-8):
    """Adjacent SNP r² from reference haplotypes. ref_gts: (n_hap, n_loci)."""
    _, n_loci = ref_gts.shape
    if n_loci < 2:
        return np.zeros(max(0, n_loci - 1), dtype=np.float64)
    mu = ref_gts.mean(axis=0)
    centered = ref_gts - mu
    var = (centered * centered).mean(axis=0)
    cov = (centered[:, :-1] * centered[:, 1:]).mean(axis=0)
    denom = np.sqrt(var[:-1] * var[1:]) + eps
    r = cov / denom
    r2 = np.clip(r * r, 0.0, 1.0)
    monomorphic = (var[:-1] < eps) | (var[1:] < eps)
    r2[monomorphic] = 0.5
    return r2


def _smooth_adjacent_r2(r2_adj, window):
    """Moving-average smooth of adjacent r² (length N-1)."""
    if r2_adj.size < 2 or window < 2:
        return r2_adj
    w = int(window)
    if w % 2 == 0:
        w += 1
    pad = w // 2
    padded = np.pad(r2_adj, (pad, pad), mode="edge")
    kernel = np.ones(w, dtype=np.float64) / w
    smoothed = np.convolve(padded, kernel, mode="valid")
    return np.clip(smoothed[: r2_adj.size], 0.0, 1.0)


def _ld_weights_from_r2(r2_adj, r2_floor):
    """LD recombination weights: -log(r²), larger when LD is low."""
    r2_c = np.clip(r2_adj, float(r2_floor), 1.0 - 1e-12)
    return -np.log(r2_c)


def _ld_informativeness(w_seg, uniform_cv=0.05, eps=1e-8):
    """Scale ref blend down when weights are nearly uniform (uninformative LD)."""
    if w_seg.size == 0:
        return 0.0
    mu = float(w_seg.mean())
    if mu <= eps:
        return 0.0
    cv = float(w_seg.std()) / mu
    return float(np.clip(cv / float(uniform_cv), 0.0, 1.0))


def _segment_delta_ranges(n_loci, matched):
    """Yield (locus_start, locus_end, d_lo, d_hi) for anchor-bounded delta slices."""
    idx_m = np.flatnonzero(matched)
    if idx_m.size == 0:
        yield 0, n_loci - 1, 0, n_loci - 1
        return
    i0 = int(idx_m[0])
    i_last = int(idx_m[-1])
    if i0 > 0:
        yield 0, i0, 0, i0
    for seg in range(idx_m.size - 1):
        a = int(idx_m[seg])
        b = int(idx_m[seg + 1])
        yield a, b, a, b
    if i_last < n_loci - 1:
        yield i_last, n_loci - 1, i_last, n_loci - 1


def _blend_map_with_ref_correlation(
    cm_interp,
    matched,
    ld_weights,
    blend,
    info_cv=0.05,
    eps=1e-8,
):
    """Blend interval deltas with ref-LD; integrate per anchor segment."""
    cm_interp = cm_interp.astype(np.float64, copy=False)
    n_loci = len(cm_interp)
    if n_loci < 2 or blend <= 0.0:
        return cm_interp.copy(), []

    delta_interp = np.diff(cm_interp)
    cm_out = cm_interp.copy()
    seg_infos = []

    for locus_start, locus_end, d_lo, d_hi in _segment_delta_ranges(n_loci, matched):
        if d_hi <= d_lo:
            continue
        total = float(cm_interp[locus_end] - cm_interp[locus_start])
        if abs(total) < eps:
            continue

        w_seg = ld_weights[d_lo:d_hi]
        info = _ld_informativeness(w_seg, uniform_cv=info_cv, eps=eps)
        blend_eff = blend * info
        seg_infos.append((locus_start, locus_end, info, blend_eff))

        if blend_eff <= 1e-6:
            continue

        w_sum = float(w_seg.sum())
        if w_sum <= eps:
            delta_ref = delta_interp[d_lo:d_hi]
        else:
            delta_ref = total * w_seg / w_sum

        delta_blend = (1.0 - blend_eff) * delta_interp[d_lo:d_hi] + blend_eff * delta_ref
        blend_sum = float(delta_blend.sum())
        if blend_sum > eps:
            delta_blend *= total / blend_sum
        else:
            delta_blend = delta_interp[d_lo:d_hi]

        cm_out[locus_start + 1 : locus_end + 1] = cm_interp[locus_start] + np.cumsum(
            delta_blend
        )

    return cm_out, seg_infos


def _write_interval_sidecar(out_path, tgt_pos, cm):
    """Optional N-1 interval table derived from locus map (for inspection)."""
    if len(cm) < 2:
        return
    delta = np.diff(cm.astype(np.float64))
    rates = genetic_interval_rates_cmpmb(tgt_pos, cm)
    sidecar = out_path + ".intervals.tsv"
    pd.DataFrame(
        {
            "pos_start": tgt_pos[:-1].astype(np.int64),
            "pos_end": tgt_pos[1:].astype(np.int64),
            "delta_cM": delta,
            "cM_per_Mb": rates,
        }
    ).to_csv(sidecar, sep="\t", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", required=True,
                   help="Raw genetic map (4 cols: chr pos cM/Mb cM).")
    p.add_argument("--legend", required=True,
                   help="Target .legend(.gz) from bcftools haplegendsample.")
    p.add_argument("--chr", required=True,
                   help="Chromosome/contig name of the target data "
                        "(e.g. '7' or 'chr7'; normalized automatically).")
    p.add_argument("--out", required=True, help="Output aligned map path.")
    p.add_argument("--default_rate", type=float, default=0.0,
                   help="Per-Mb recombination rate (cM/Mb) used to initialize "
                        "non-matching positions. 0 (default) means: use the "
                        "chromosome's mean rate derived from the raw map.")
    p.add_argument("--ref_hap", default=None,
                   help="Reference panel .hap (rows = legend SNPs, cols = haps). "
                        "When set, blend interpolation with ref-LD weights.")
    p.add_argument("--ref_blend", type=float, default=0.5,
                   help="Max weight for reference-LD interval map in [0, 1] "
                        "(scaled per segment by LD informativeness).")
    p.add_argument("--ref_max_hap", type=int, default=0,
                   help="Subsample at most this many reference haplotypes "
                        "(0 = use all).")
    p.add_argument("--ref_seed", type=int, default=42,
                   help="RNG seed for --ref_max_hap subsampling.")
    p.add_argument("--ref_ld_window", type=int, default=5,
                   help="Odd moving-average window for smoothing adjacent r² "
                        "(>=1; 1 disables smoothing).")
    p.add_argument("--ref_r2_floor", type=float, default=1e-4,
                   help="Floor on r² before -log(r²) LD weights.")
    p.add_argument("--ref_blend_info_cv", type=float, default=0.05,
                   help="Coefficient-of-variation scale for per-segment blend "
                        "(higher = need more LD contrast to apply ref blend).")
    p.add_argument("--write_intervals", action="store_true",
                   help="Also write <out>.intervals.tsv with N-1 interval rates.")
    args = p.parse_args()

    target_chr = _normalize_chr(args.chr)

    raw = _read_raw_map(args.raw)
    raw["_chr"] = raw["chr"].map(_normalize_chr)
    raw = raw[raw["_chr"] == target_chr].copy()
    if raw.empty:
        raise RuntimeError(
            f"No rows in raw map for chromosome '{target_chr}' "
            f"(file: {args.raw})."
        )

    raw["pos"] = raw["pos"].astype(np.int64)
    raw["cM_per_Mb"] = raw["cM_per_Mb"].astype(np.float64)
    raw["cM"] = raw["cM"].astype(np.float64)
    n_before = len(raw)
    raw = (
        raw.sort_values("pos")
           .drop_duplicates(subset="pos", keep="first")
           .reset_index(drop=True)
    )
    if len(raw) != n_before:
        print(
            f"[align_gen_map] WARNING: dropped {n_before - len(raw)} duplicate "
            f"positions in raw map for chr {target_chr}.",
            file=sys.stderr,
        )

    raw_pos = raw["pos"].to_numpy()
    raw_cm = raw["cM"].to_numpy()

    if args.default_rate > 0:
        default_rate = float(args.default_rate)
        rate_source = "user --default_rate"
    elif len(raw_pos) >= 2 and (raw_pos[-1] - raw_pos[0]) > 0:
        chr_mean = (raw_cm[-1] - raw_cm[0]) / (raw_pos[-1] - raw_pos[0]) * 1e6
        default_rate = float(np.clip(chr_mean, 0.1, 5.0))
        rate_source = f"chr {target_chr} mean (raw)"
    else:
        default_rate = 1.0
        rate_source = "fallback constant"

    tgt_pos = _read_legend_positions(args.legend)
    if tgt_pos.size == 0:
        raise RuntimeError(f"Legend file has no positions: {args.legend}")

    search_idx = np.searchsorted(raw_pos, tgt_pos)
    in_range = search_idx < len(raw_pos)
    safe_idx = np.where(in_range, search_idx, 0)
    matched = in_range & (raw_pos[safe_idx] == tgt_pos)
    is_original = matched.astype(np.int8)

    N = len(tgt_pos)
    cm = _fill_using_raw_curve(
        tgt_pos, matched, search_idx, raw_pos, raw_cm, default_rate
    )
    ref_blend_applied = 0.0
    mean_seg_info = 0.0
    mean_blend_eff = 0.0

    if args.ref_hap:
        ref_blend = float(np.clip(args.ref_blend, 0.0, 1.0))
        if ref_blend > 0.0:
            ref_gts = _read_ref_hap(
                args.ref_hap, N, args.ref_max_hap, args.ref_seed
            )
            r2_adj = _adjacent_r2_from_ref(ref_gts)
            ld_window = max(1, int(args.ref_ld_window))
            if ld_window > 1:
                r2_adj = _smooth_adjacent_r2(r2_adj, ld_window)
            ld_weights = _ld_weights_from_r2(r2_adj, args.ref_r2_floor)
            cm, seg_infos = _blend_map_with_ref_correlation(
                cm,
                matched,
                ld_weights,
                ref_blend,
                info_cv=args.ref_blend_info_cv,
            )
            ref_blend_applied = ref_blend
            if seg_infos:
                infos = [s[2] for s in seg_infos]
                blend_effs = [s[3] for s in seg_infos]
                mean_seg_info = float(np.mean(infos))
                mean_blend_eff = float(np.mean(blend_effs))
                n_active = sum(1 for b in blend_effs if b > 1e-6)
            else:
                n_active = 0
            print(
                f"[align_gen_map] ref-LD blend: ref_hap={args.ref_hap}  "
                f"n_hap={ref_gts.shape[0]}  ref_blend={ref_blend:.3f}  "
                f"ld_window={ld_window}  r2_floor={args.ref_r2_floor:g}  "
                f"adjacent_r2: mean={r2_adj.mean():.4f}  "
                f"median={np.median(r2_adj):.4f}  "
                f"ld_weight_cv_mean={mean_seg_info:.3f}  "
                f"blend_eff_mean={mean_blend_eff:.3f}  "
                f"active_segments={n_active}/{len(seg_infos)}",
                file=sys.stderr,
            )

    out_df = pd.DataFrame(
        {
            "pos": tgt_pos.astype(np.int64),
            "cM": cm,
            "is_original": is_original,
        }
    )

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    out_df.to_csv(args.out, sep="\t", index=False)
    if args.write_intervals:
        _write_interval_sidecar(args.out, tgt_pos, cm)

    n_intervals = max(0, N - 1)
    n_match = int(matched.sum())
    n_out_of_range = int((~in_range).sum())
    n_in_raw_span = int(
        ((tgt_pos >= raw_pos[0]) & (tgt_pos <= raw_pos[-1])).sum()
    )
    print(
        f"[align_gen_map] chr={target_chr}  n_loci={N}  n_intervals={n_intervals}  "
        f"n_matched={n_match} ({100 * n_match / max(1, N):.2f}%)  "
        f"n_from_raw_curve={n_in_raw_span}  "
        f"n_extrapolated={N - n_in_raw_span}  "
        f"n_out_of_raw_range={n_out_of_range}  "
        f"default_rate={default_rate:.4f} cM/Mb [{rate_source}]  "
        f"ref_blend={ref_blend_applied:.3f}  blend_eff_mean={mean_blend_eff:.3f}"
    )


if __name__ == "__main__":
    main()
