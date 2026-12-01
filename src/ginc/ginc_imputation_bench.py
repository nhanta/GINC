#!/usr/bin/env python3
"""GINC imputation benchmark: imputed VCF vs WGS truth.

Compatible with TorkamaniLab Compare_imputation_to_WGS style metrics, with an
optional haplotype basis for phase-aware checks.

Two metric bases:
  * dosage (default for paper / evaluation.sh) — diploid FORMAT/DS when present
    (else GT sum). Concordance, IQS, and F-score use rint(DS)→{0,1,2}; they are
    **not** FORMAT/GT hard calls. Empirical R² uses continuous DS.
  * haplotype — phased alleles for concordance / hap R²; IQS remains dosage-based
    (rint(DS)). Prefer dosage when CR and IQS must share one genotype source.

Torch is used for batched stats when available (CUDA if --device cuda/auto).
Output TSV columns stay compatible with evaluation.sh / Job C (``r2``, ``IQS``, …)
and add haplotype fields when ``--metric-basis haplotype``.
"""

from __future__ import annotations

import argparse
import gzip
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, TextIO, Tuple

from compare_imputed_gt_r2 import normalize_contig

VariantKey = Tuple[str, str, str, str]  # chrom, pos, ref, alt0
WindowSpec = Tuple[str, int, int]


def key_in_windows(
    key: VariantKey,
    windows: Optional[Sequence[WindowSpec]],
) -> bool:
    """True if key is unscored-filter-pass (no windows) or inside a Job C window."""
    if not windows:
        return True
    from baseline_window_site_r2 import chroms_match

    chrom, pos_s, _, _ = key
    try:
        pos = int(pos_s)
    except ValueError:
        return False
    for wchrom, lo, hi in windows:
        if chroms_match(chrom, wchrom) and int(lo) <= pos <= int(hi):
            return True
    return False


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def open_text(path: str) -> TextIO:
    if path.endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path, "r", encoding="utf-8")


def _header_samples(line: str) -> List[str]:
    cols = line.rstrip("\n").split("\t")
    if len(cols) < 10:
        raise ValueError("VCF missing sample columns")
    return cols[9:]


def _parse_gt_alleles(gt: str) -> Optional[Tuple[int, int]]:
    if not gt or gt == ".":
        return None
    token = gt.split(":", 1)[0]
    if token in {".", "./.", ".|."}:
        return None
    sep = "|" if "|" in token else "/"
    parts = token.split(sep)
    if len(parts) != 2:
        return None
    out: List[int] = []
    for p in parts:
        if p in {"", "."}:
            return None
        if not p.isdigit():
            return None
        out.append(int(p))
    return out[0], out[1]


def _gt_dosage(gt: str) -> Optional[float]:
    al = _parse_gt_alleles(gt)
    if al is None:
        return None
    # Multi-allelic ALT indices >1 still count toward ALT dosage sum.
    return float(al[0] + al[1])


def _field_index(fmt: Sequence[str], name: str) -> Optional[int]:
    try:
        return list(fmt).index(name)
    except ValueError:
        return None


@dataclass
class SiteCall:
    key: VariantKey
    # length N samples
    dosage: List[Optional[float]]
    # length 2N: sample0_hap0, sample0_hap1, ...
    alleles: List[Optional[float]]
    phased: bool  # True if every non-missing GT used '|'


@dataclass
class VcfTables:
    samples: List[str]
    by_key: Dict[VariantKey, SiteCall] = field(default_factory=dict)


def _parse_site(
    cols: Sequence[str],
    n_samples: int,
    prefer_ds: bool,
) -> Optional[SiteCall]:
    if len(cols) < 9 + n_samples:
        return None
    chrom, pos, _vid, ref, alt = cols[0], cols[1], cols[2], cols[3], cols[4]
    alt0 = alt.split(",", 1)[0]
    key: VariantKey = (normalize_contig(chrom), pos, ref, alt0)
    fmt = cols[8].split(":")
    gt_i = _field_index(fmt, "GT")
    ds_i = _field_index(fmt, "DS") if prefer_ds else None
    dosages: List[Optional[float]] = []
    alleles: List[Optional[float]] = []
    phased_ok = True
    any_called = False
    for s in cols[9 : 9 + n_samples]:
        fields = s.split(":")
        gt = fields[gt_i] if gt_i is not None and gt_i < len(fields) else "."
        al = _parse_gt_alleles(gt)
        if al is None:
            alleles.extend([None, None])
            dos: Optional[float] = None
        else:
            any_called = True
            alleles.extend([float(al[0]), float(al[1])])
            token = gt.split(":", 1)[0]
            if "|" not in token:
                phased_ok = False
            dos = float(al[0] + al[1])
        if prefer_ds and ds_i is not None and ds_i < len(fields):
            raw = fields[ds_i]
            if raw not in {"", "."}:
                try:
                    dos = float(raw)
                except ValueError:
                    pass
        dosages.append(dos)
    if not any_called:
        return None
    return SiteCall(key=key, dosage=dosages, alleles=alleles, phased=phased_ok)


def load_vcf_table(
    path: str,
    *,
    prefer_ds: bool,
    sample_filter: Optional[Sequence[str]] = None,
    max_sites: int = 0,
) -> VcfTables:
    table: Dict[VariantKey, SiteCall] = {}
    samples: Optional[List[str]] = None
    keep: Optional[List[int]] = None
    with open_text(path) as fh:
        for line in fh:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                all_s = _header_samples(line)
                if sample_filter is not None:
                    want = set(sample_filter)
                    keep = [i for i, s in enumerate(all_s) if s in want]
                    samples = [all_s[i] for i in keep]
                else:
                    keep = list(range(len(all_s)))
                    samples = list(all_s)
                continue
            if samples is None or keep is None:
                continue
            if max_sites > 0 and len(table) >= max_sites:
                break
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 10:
                continue
            # Remap sample columns if filtered.
            if len(keep) != len(cols) - 9:
                slim = cols[:9] + [cols[9 + i] for i in keep]
                cols = slim
            parsed = _parse_site(cols, len(samples), prefer_ds)
            if parsed is None:
                continue
            table[parsed.key] = parsed
    if not samples:
        raise ValueError(f"No samples in {path}")
    return VcfTables(samples=samples, by_key=table)


def load_chip_keys(path: str) -> set:
    """Positions to drop from evaluation (observed chip sites)."""
    keys = set()
    with open_text(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 5:
                continue
            keys.add((cols[0], cols[1], cols[3], cols[4].split(",", 1)[0]))
    return keys


# ---------------------------------------------------------------------------
# Backend (numpy / torch)
# ---------------------------------------------------------------------------


class Backend:
    def __init__(self, device: str) -> None:
        self.device_name = device
        self.torch = None
        self.device = None
        if device != "numpy":
            try:
                import torch  # type: ignore

                self.torch = torch
                if device == "auto":
                    self.device = torch.device(
                        "cuda" if torch.cuda.is_available() else "cpu"
                    )
                elif device == "cuda":
                    if not torch.cuda.is_available():
                        raise RuntimeError("CUDA requested but not available")
                    self.device = torch.device("cuda")
                else:
                    self.device = torch.device("cpu")
            except ImportError:
                if device in {"cuda", "cpu"}:
                    raise
                self.torch = None
                self.device = None

    @property
    def kind(self) -> str:
        if self.torch is None:
            return "numpy"
        return f"torch:{self.device}"

    def as_array(self, rows: Sequence[Sequence[float]]):
        import numpy as np

        arr = np.asarray(rows, dtype=np.float64)
        if self.torch is None:
            return arr
        return self.torch.tensor(arr, device=self.device, dtype=self.torch.float64)

    def to_numpy(self, x):
        import numpy as np

        if self.torch is not None and hasattr(x, "detach"):
            return x.detach().cpu().numpy()
        return np.asarray(x)


def pearson_r2_matrix(x, y, backend: Backend, axis: int) -> "object":
    """Pearson R² along ``axis`` (0=per-column/sample, 1=per-row/variant)."""
    if backend.torch is not None and hasattr(x, "device"):
        torch = backend.torch
        # mean over the other axis
        mx = x.mean(dim=axis, keepdim=True)
        my = y.mean(dim=axis, keepdim=True)
        xc = x - mx
        yc = y - my
        cov = (xc * yc).sum(dim=axis)
        vx = (xc * xc).sum(dim=axis)
        vy = (yc * yc).sum(dim=axis)
        den = torch.sqrt(vx * vy)
        r = torch.where(den > 0, cov / den, torch.zeros_like(den))
        # truth flat → nan; pred flat vs varying truth → 0
        r2 = r * r
        r2 = torch.where(vy <= 0, torch.full_like(r2, float("nan")), r2)
        r2 = torch.where((vx <= 0) & (vy > 0), torch.zeros_like(r2), r2)
        return r2

    import numpy as np

    mx = np.mean(x, axis=axis, keepdims=True)
    my = np.mean(y, axis=axis, keepdims=True)
    xc = x - mx
    yc = y - my
    cov = np.sum(xc * yc, axis=axis)
    vx = np.sum(xc * xc, axis=axis)
    vy = np.sum(yc * yc, axis=axis)
    den = np.sqrt(vx * vy)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(den > 0, cov / den, 0.0)
        r2 = r * r
        r2 = np.where(vy <= 0, np.nan, r2)
        r2 = np.where((vx <= 0) & (vy > 0), 0.0, r2)
    return r2


def rmse_rows(x, y, backend: Backend):
    if backend.torch is not None and hasattr(x, "device"):
        return ((x - y) ** 2).mean(dim=1).sqrt()
    import numpy as np

    return np.sqrt(np.mean((x - y) ** 2, axis=1))


def genotype_iq_scores(imp_dose, wgs_dose, backend: Backend):
    """Concordance P0 and IQS on rounded diploid genotypes {0,1,2}.

    IQS = (P0 - Pc) / (1 - Pc) with chance agreement Pc from marginals
    (Ramnarine et al. style 3-class genotype score on rint(DS) labels).
    """
    import numpy as np

    xi = backend.to_numpy(imp_dose)
    yi = backend.to_numpy(wgs_dose)
    xr = np.clip(np.rint(xi), 0, 2).astype(np.int64)
    yr = np.clip(np.rint(yi), 0, 2).astype(np.int64)
    n_var, n_samp = xr.shape
    if n_samp <= 0:
        z = np.zeros(n_var, dtype=np.float64)
        return z, z.copy(), np.zeros(0, dtype=np.float64), n_var
    match = xr == yr
    p0 = match.mean(axis=1).astype(np.float64)
    sample_correct = match.sum(axis=0).astype(np.float64)
    # Per-variant 3×3 confusion via bincount on packed codes 3*truth+pred.
    codes = (3 * yr + xr).astype(np.int64)
    cm = np.zeros((n_var, 9), dtype=np.float64)
    row_ids = np.repeat(np.arange(n_var, dtype=np.int64), n_samp)
    np.add.at(cm, (row_ids, codes.ravel()), 1.0)
    cm = cm.reshape(n_var, 3, 3)
    row = cm.sum(axis=2)  # truth marginals
    col = cm.sum(axis=1)  # pred marginals
    n = float(n_samp)
    pc = np.sum(row * col, axis=1) / (n * n)
    den = 1.0 - pc
    iqs = np.zeros(n_var, dtype=np.float64)
    ok = np.abs(den) >= 1e-12
    iqs[ok] = (p0[ok] - pc[ok]) / den[ok]
    return p0, iqs, sample_correct, n_var


def binary_allele_f1(imp_alleles, wgs_alleles, backend: Backend):
    """Macro-ish allele F1 treating ALT=1 as positive on hap alleles."""
    import numpy as np

    x = np.clip(np.rint(backend.to_numpy(imp_alleles)), 0, 1).astype(np.int64)
    y = np.clip(np.rint(backend.to_numpy(wgs_alleles)), 0, 1).astype(np.int64)
    # per variant (axis=1 over hap columns)
    tp = np.sum((x == 1) & (y == 1), axis=1)
    fp = np.sum((x == 1) & (y == 0), axis=1)
    fn = np.sum((x == 0) & (y == 1), axis=1)
    tn = np.sum((x == 0) & (y == 0), axis=1)
    prec = np.divide(tp, tp + fp, out=np.ones_like(tp, dtype=float), where=(tp + fp) > 0)
    rec = np.divide(tp, tp + fn, out=np.ones_like(tp, dtype=float), where=(tp + fn) > 0)
    f1 = np.divide(
        2 * prec * rec,
        prec + rec,
        out=np.zeros_like(prec, dtype=float),
        where=(prec + rec) > 0,
    )
    # per sample: collapse two haps → average TP/FP over both copies
    n_hap = x.shape[1]
    assert n_hap % 2 == 0
    n_samp = n_hap // 2
    s_tp = np.zeros(n_samp)
    s_fp = np.zeros(n_samp)
    s_fn = np.zeros(n_samp)
    s_tn = np.zeros(n_samp)
    for s in range(n_samp):
        cols = (2 * s, 2 * s + 1)
        xs = x[:, cols]
        ys = y[:, cols]
        s_tp[s] = np.sum((xs == 1) & (ys == 1))
        s_fp[s] = np.sum((xs == 1) & (ys == 0))
        s_fn[s] = np.sum((xs == 0) & (ys == 1))
        s_tn[s] = np.sum((xs == 0) & (ys == 0))
    s_prec = np.divide(
        s_tp, s_tp + s_fp, out=np.ones_like(s_tp), where=(s_tp + s_fp) > 0
    )
    s_rec = np.divide(
        s_tp, s_tp + s_fn, out=np.ones_like(s_tp), where=(s_tp + s_fn) > 0
    )
    s_f1 = np.divide(
        2 * s_prec * s_rec,
        s_prec + s_rec,
        out=np.zeros_like(s_prec),
        where=(s_prec + s_rec) > 0,
    )
    return {
        "var_f1": f1,
        "var_precision": prec,
        "var_recall": rec,
        "var_tp": tp,
        "var_tn": tn,
        "var_fp": fp,
        "var_fn": fn,
        "sample_f1": s_f1,
        "sample_precision": s_prec,
        "sample_recall": s_rec,
        "sample_tp": s_tp,
        "sample_tn": s_tn,
        "sample_fp": s_fp,
        "sample_fn": s_fn,
    }


def orient_haplotypes(imp_hap, wgs_hap):
    """Per sample, optionally swap hap0/hap1 to maximize allele matches.

    Returns oriented imputed matrix (same shape) and swap flags (N,).
    """
    import numpy as np

    x = np.array(imp_hap, dtype=np.float64, copy=True)
    y = np.asarray(wgs_hap, dtype=np.float64)
    n_var, n_hap = x.shape
    n_samp = n_hap // 2
    swapped = np.zeros(n_samp, dtype=bool)
    for s in range(n_samp):
        i0, i1 = 2 * s, 2 * s + 1
        m_direct = np.sum(x[:, i0] == y[:, i0]) + np.sum(x[:, i1] == y[:, i1])
        m_swap = np.sum(x[:, i0] == y[:, i1]) + np.sum(x[:, i1] == y[:, i0])
        if m_swap > m_direct:
            x[:, [i0, i1]] = x[:, [i1, i0]]
            swapped[s] = True
    return x, swapped


def switch_error_rate(imp_hap, wgs_hap) -> Tuple[float, int]:
    """Classic SER on heterozygous sites after global orientation."""
    import numpy as np

    x = np.asarray(imp_hap)
    y = np.asarray(wgs_hap)
    n_var, n_hap = x.shape
    n_samp = n_hap // 2
    switches = 0
    opportunities = 0
    for s in range(n_samp):
        i0, i1 = 2 * s, 2 * s + 1
        # phase relative to truth: xor of mismatches on the two copies is awkward;
        # use phase agreement indicator at hets in truth.
        prev = None
        for v in range(n_var):
            yt0, yt1 = y[v, i0], y[v, i1]
            if yt0 == yt1:
                continue  # homozygous — no phase info
            # truth phase bit: which copy carries ALT
            truth_bit = 1 if yt0 > yt1 else 0
            xp0, xp1 = x[v, i0], x[v, i1]
            if xp0 == xp1:
                continue
            pred_bit = 1 if xp0 > xp1 else 0
            cur = pred_bit == truth_bit
            if prev is not None:
                opportunities += 1
                if cur != prev:
                    switches += 1
            prev = cur
    rate = float("nan") if opportunities == 0 else switches / opportunities
    return rate, opportunities


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------


@dataclass
class BenchResult:
    samples: List[str]
    keys: List[VariantKey]
    sample_rows: List[dict]
    variant_rows: List[dict]
    summary: dict


def _site_af_from_dosage(doses: Sequence[Optional[float]]) -> float:
    vals = [v for v in doses if v is not None]
    if not vals:
        return float("nan")
    return sum(vals) / (2.0 * len(vals))


def _nanmean_or(vals, default: float) -> float:
    import numpy as np

    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0 or np.all(np.isnan(arr)):
        return float(default)
    return float(np.nanmean(arr))


def evaluate(
    imputed: VcfTables,
    wgs: VcfTables,
    *,
    backend: Backend,
    metric_basis: str,
    drop_keys: Optional[set] = None,
    orient_phase: bool = True,
    windows: Optional[Sequence[WindowSpec]] = None,
) -> BenchResult:
    import numpy as np

    # Align WGS sample order to imputed
    wgs_remap = [wgs.samples.index(s) if s in wgs.samples else -1 for s in imputed.samples]
    if any(i < 0 for i in wgs_remap):
        missing = [s for s, i in zip(imputed.samples, wgs_remap) if i < 0]
        raise ValueError(f"WGS missing samples present in imputed: {missing[:5]}")

    keys: List[VariantKey] = []
    dose_imp: List[List[float]] = []
    dose_wgs: List[List[float]] = []
    hap_imp: List[List[float]] = []
    hap_wgs: List[List[float]] = []
    drop_keys = drop_keys or set()

    for key, isite in imputed.by_key.items():
        if key in drop_keys:
            continue
        if not key_in_windows(key, windows):
            continue
        wsite = wgs.by_key.get(key)
        if wsite is None:
            continue
        # pair only where both have dosage
        d_i: List[float] = []
        d_w: List[float] = []
        h_i: List[float] = []
        h_w: List[float] = []
        ok = True
        for si, wi in enumerate(wgs_remap):
            di = isite.dosage[si]
            dw = wsite.dosage[wi]
            if di is None or dw is None:
                ok = False
                break
            d_i.append(float(di))
            d_w.append(float(dw))
            # alleles
            for k in (0, 1):
                ai = isite.alleles[2 * si + k]
                aw = wsite.alleles[2 * wi + k]
                if ai is None or aw is None:
                    ok = False
                    break
                h_i.append(float(ai))
                h_w.append(float(aw))
            if not ok:
                break
        if not ok:
            continue
        keys.append(key)
        dose_imp.append(d_i)
        dose_wgs.append(d_w)
        hap_imp.append(h_i)
        hap_wgs.append(h_w)

    if not keys:
        raise ValueError("No overlapping callable sites between imputed and WGS")

    Xi_d = backend.as_array(dose_imp)
    Yw_d = backend.as_array(dose_wgs)
    Xi_h = backend.as_array(hap_imp)
    Yw_h = backend.as_array(hap_wgs)

    oriented = False
    swap_flags = np.zeros(len(imputed.samples), dtype=bool)
    if metric_basis == "haplotype" and orient_phase:
        Xi_h_np, swap_flags = orient_haplotypes(
            backend.to_numpy(Xi_h), backend.to_numpy(Yw_h)
        )
        Xi_h = backend.as_array(Xi_h_np)
        oriented = True

    # Primary tensors for r2 / rmse depend on basis
    if metric_basis == "haplotype":
        X_pri, Y_pri = Xi_h, Yw_h
        # sample r2: average of two hap columns per sample after computing per-hap
        r2_hap_cols = pearson_r2_matrix(X_pri, Y_pri, backend, axis=0)  # (2N,)
        r2_hap_cols_np = backend.to_numpy(r2_hap_cols)
        r2_sample = np.array(
            [
                _nanmean_or(r2_hap_cols_np[2 * s : 2 * s + 2], float("nan"))
                for s in range(len(imputed.samples))
            ]
        )
        r2_variant = backend.to_numpy(pearson_r2_matrix(X_pri, Y_pri, backend, axis=1))
        # allele concordance per variant / sample
        xh = np.rint(backend.to_numpy(X_pri))
        yh = np.rint(backend.to_numpy(Yw_h))
        match = xh == yh
        conc_var = match.mean(axis=1)
        conc_sample = match.mean(axis=0)
        conc_sample = np.array(
            [
                float(conc_sample[2 * s : 2 * s + 2].mean())
                for s in range(len(imputed.samples))
            ]
        )
        ser, ser_n = switch_error_rate(xh, yh)
        f1 = binary_allele_f1(X_pri, Yw_h, backend)
        # Still compute genotype IQS on dosage for secondary reporting
        p0_gt, iqs, sample_correct_gt, n_var = genotype_iq_scores(Xi_d, Yw_d, backend)
        rmse_v = backend.to_numpy(rmse_rows(X_pri, Y_pri, backend))
        # sample RMSE on alleles
        se = (xh - yh) ** 2
        rmse_s = np.sqrt(se.mean(axis=0))
        rmse_s = np.array(
            [float(rmse_s[2 * s : 2 * s + 2].mean()) for s in range(len(imputed.samples))]
        )
        # dosage r2 kept as diagnostic
        r2_dose_sample = backend.to_numpy(pearson_r2_matrix(Xi_d, Yw_d, backend, axis=0))
        r2_dose_variant = backend.to_numpy(pearson_r2_matrix(Xi_d, Yw_d, backend, axis=1))
    else:
        X_pri, Y_pri = Xi_d, Yw_d
        r2_sample = backend.to_numpy(pearson_r2_matrix(X_pri, Y_pri, backend, axis=0))
        r2_variant = backend.to_numpy(pearson_r2_matrix(X_pri, Y_pri, backend, axis=1))
        p0_gt, iqs, sample_correct_gt, n_var = genotype_iq_scores(X_pri, Y_pri, backend)
        conc_var = p0_gt
        conc_sample = sample_correct_gt / max(n_var, 1)
        # F1 from dosage→binary encoding (ALT presence on each allele of rounded GT)
        # Expand dosage to two pseudo-alleles: for dose d, alleles (min(d,1), max(d-1,0))
        xd = np.clip(np.rint(backend.to_numpy(X_pri)), 0, 2)
        yd = np.clip(np.rint(backend.to_numpy(Y_pri)), 0, 2)
        x_alleles = []
        y_alleles = []
        for row_x, row_y in zip(xd, yd):
            xa, ya = [], []
            for a, b in zip(row_x, row_y):
                xa.extend([min(a, 1.0), max(a - 1.0, 0.0)])
                ya.extend([min(b, 1.0), max(b - 1.0, 0.0)])
            x_alleles.append(xa)
            y_alleles.append(ya)
        f1 = binary_allele_f1(
            backend.as_array(x_alleles), backend.as_array(y_alleles), backend
        )
        rmse_v = backend.to_numpy(rmse_rows(X_pri, Y_pri, backend))
        se = (backend.to_numpy(X_pri) - backend.to_numpy(Y_pri)) ** 2
        rmse_s = np.sqrt(se.mean(axis=0))
        ser, ser_n = float("nan"), 0
        r2_dose_sample = r2_sample
        r2_dose_variant = r2_variant
        swap_flags = np.zeros(len(imputed.samples), dtype=bool)

    # AF from WGS dosage
    wgs_af = []
    imp_af = []
    for di, dw in zip(dose_imp, dose_wgs):
        wgs_af.append(_site_af_from_dosage(dw))
        imp_af.append(_site_af_from_dosage(di))
    wgs_maf = [min(a, 1.0 - a) if a == a else float("nan") for a in wgs_af]
    imp_maf = [min(a, 1.0 - a) if a == a else float("nan") for a in imp_af]

    sample_rows = []
    for s, name in enumerate(imputed.samples):
        row = {
            "imputed_ids": name,
            "WGS_ids": name,
            "F-score": float(f1["sample_f1"][s]),
            "concordance_P0": float(conc_sample[s]),
            "r2": float(r2_sample[s]),
            "precision": float(f1["sample_precision"][s]),
            "recall": float(f1["sample_recall"][s]),
            "TP": float(f1["sample_tp"][s]),
            "TN": float(f1["sample_tn"][s]),
            "FP": float(f1["sample_fp"][s]),
            "FN": float(f1["sample_fn"][s]),
            "RMSE": float(rmse_s[s]),
            "dosage_r2": float(r2_dose_sample[s]),
            "phase_swapped": int(bool(swap_flags[s])),
        }
        sample_rows.append(row)

    variant_rows = []
    for v, key in enumerate(keys):
        chrom, pos, ref, alt = key
        snp = f"{chrom}:{pos}_{ref}_{alt}"
        row = {
            "position": f"{chrom}:{pos}",
            "SNP": snp,
            "IMPUTED_MAF": float(imp_maf[v]),
            "WGS_MAF": float(wgs_maf[v]),
            "F-score": float(f1["var_f1"][v]),
            "concordance_P0": float(conc_var[v]),
            "IQS": float(iqs[v]),
            "r2": float(r2_variant[v]),
            "precision": float(f1["var_precision"][v]),
            "recall": float(f1["var_recall"][v]),
            "TP": float(f1["var_tp"][v]),
            "TN": float(f1["var_tn"][v]),
            "FP": float(f1["var_fp"][v]),
            "FN": float(f1["var_fn"][v]),
            "RMSE": float(rmse_v[v]),
            "dosage_r2": float(r2_dose_variant[v]),
        }
        variant_rows.append(row)

    summary = {
        "n_variants": len(keys),
        "n_samples": len(imputed.samples),
        "metric_basis": metric_basis,
        "backend": backend.kind,
        "phase_oriented": oriented,
        "mean_sample_r2": _nanmean_or(r2_sample, float("nan")),
        "mean_variant_r2": _nanmean_or(r2_variant, float("nan")),
        "mean_sample_dosage_r2": _nanmean_or(r2_dose_sample, float("nan")),
        "mean_variant_dosage_r2": _nanmean_or(r2_dose_variant, float("nan")),
        "mean_IQS": _nanmean_or(iqs, float("nan")),
        "switch_error_rate": ser,
        "switch_opportunities": ser_n,
        "n_phase_swaps": int(swap_flags.sum()),
    }
    return BenchResult(
        samples=list(imputed.samples),
        keys=keys,
        sample_rows=sample_rows,
        variant_rows=variant_rows,
        summary=summary,
    )


def _write_tsv(path: Path, rows: Sequence[dict], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        fh.write("\t".join(columns) + "\n")
        for row in rows:
            cells = []
            for c in columns:
                val = row.get(c, "")
                if isinstance(val, float):
                    if val != val:
                        cells.append("nan")
                    else:
                        cells.append(f"{val:.6g}")
                else:
                    cells.append(str(val))
            fh.write("\t".join(cells) + "\n")


SAMPLE_COLS = [
    "imputed_ids",
    "WGS_ids",
    "F-score",
    "concordance_P0",
    "r2",
    "precision",
    "recall",
    "TP",
    "TN",
    "FP",
    "FN",
    "RMSE",
    "dosage_r2",
    "phase_swapped",
]

VARIANT_COLS = [
    "position",
    "SNP",
    "IMPUTED_MAF",
    "WGS_MAF",
    "F-score",
    "concordance_P0",
    "IQS",
    "r2",
    "precision",
    "recall",
    "TP",
    "TN",
    "FP",
    "FN",
    "RMSE",
    "dosage_r2",
]


def run(
    imputed_path: str,
    wgs_path: str,
    sout: str,
    vout: str,
    *,
    metric_basis: str = "dosage",
    device: str = "auto",
    prefer_ds: bool = True,
    ga_path: str = "",
    orient_phase: bool = True,
    max_sites: int = 0,
    windows: Optional[Sequence[WindowSpec]] = None,
) -> BenchResult:
    backend = Backend(device)
    imp = load_vcf_table(imputed_path, prefer_ds=prefer_ds, max_sites=max_sites)
    wgs = load_vcf_table(
        wgs_path,
        prefer_ds=prefer_ds,
        sample_filter=imp.samples,
        max_sites=0,
    )
    drop = load_chip_keys(ga_path) if ga_path else set()
    result = evaluate(
        imp,
        wgs,
        backend=backend,
        metric_basis=metric_basis,
        drop_keys=drop,
        orient_phase=orient_phase,
        windows=windows,
    )
    _write_tsv(Path(sout), result.sample_rows, SAMPLE_COLS)
    _write_tsv(Path(vout), result.variant_rows, VARIANT_COLS)
    s = result.summary
    win_note = ""
    if windows:
        win_note = f" windows={len(windows)}"
    # Print as r2; values are dosage R² (diploid DS) when available.
    print(
        f"GINC bench [{s['metric_basis']}] backend={s['backend']} "
        f"variants={s['n_variants']} samples={s['n_samples']} "
        f"mean_sample_r2={s['mean_sample_dosage_r2']:.6f} "
        f"mean_variant_r2={s['mean_variant_dosage_r2']:.6f} "
        f"mean_IQS={s['mean_IQS']:.6f}{win_note}"
    )
    if metric_basis == "haplotype":
        print(
            f"  phase_oriented={s['phase_oriented']} "
            f"n_swaps={s['n_phase_swaps']} "
            f"SER={s['switch_error_rate']} (n={s['switch_opportunities']})"
        )
    print(
        f"  r2 (sample/variant)={s['mean_sample_dosage_r2']:.6f}/"
        f"{s['mean_variant_dosage_r2']:.6f}  IQS={s['mean_IQS']:.6f}"
    )
    print(f"  sample TSV: {sout}")
    print(f"  variant TSV: {vout}")
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--imputed", required=True)
    ap.add_argument("--wgs", required=True)
    ap.add_argument("--sout", required=True)
    ap.add_argument("--vout", required=True)
    ap.add_argument(
        "--ga",
        default="",
        help="Optional chip/array VCF; those sites are excluded from scoring",
    )
    ap.add_argument(
        "--metric-basis",
        choices=("haplotype", "dosage"),
        default="dosage",
        help=(
            "dosage=diploid DS (CR/IQS from rint(DS); paper default); "
            "haplotype=phased-allele concordance / hap R² (IQS still dosage)"
        ),
    )
    ap.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "numpy"),
        default="auto",
        help="auto uses CUDA when torch+GPU available",
    )
    ap.add_argument(
        "--no-orient-phase",
        action="store_true",
        help="Do not flip hap labels per sample to maximize allele match",
    )
    ap.add_argument(
        "--disable-ds",
        action="store_true",
        help="Ignore FORMAT/DS; always derive dosage from GT",
    )
    ap.add_argument("--max-sites", type=int, default=0, help="Debug: cap imputed sites")
    ap.add_argument(
        "--windows",
        default=os.environ.get("GINC_EVAL_BP_WINDOWS", ""),
        help=(
            "Optional bp windows chrom:start-end (env GINC_EVAL_BP_WINDOWS). "
            "Empty or 0 = all shared sites. Post-train evaluation.sh prefers "
            "EVAL then TRAIN_POS (experiment region). Job C passes --windows "
            "from GINC_JOB_C_BP_WINDOWS explicitly (run_mlm_job_c_r2.sh)."
        ),
    )
    args = ap.parse_args(argv)

    for label, path in (("imputed", args.imputed), ("wgs", args.wgs)):
        if not Path(path).is_file():
            print(f"ERROR: {label} not found: {path}", file=sys.stderr)
            return 2
    if args.ga and not Path(args.ga).is_file():
        print(f"ERROR: ga not found: {args.ga}", file=sys.stderr)
        return 2

    windows = None
    win_spec = (args.windows or "").strip()
    if win_spec and win_spec != "0":
        from baseline_window_site_r2 import parse_windows

        windows = parse_windows(win_spec)

    run(
        args.imputed,
        args.wgs,
        args.sout,
        args.vout,
        metric_basis=args.metric_basis,
        device=args.device,
        prefer_ds=not args.disable_ds,
        ga_path=args.ga,
        orient_phase=not args.no_orient_phase,
        max_sites=args.max_sites,
        windows=windows,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
