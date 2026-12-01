#!/usr/bin/env python3
"""Reblend GINC export hap sidecars from one α to another (offline full export).

Given Beagle template hap and a source export at α_src (``.hap`` + ``.dose.hap``),
recover Prefer-DS refine on Q (``qc_mask``) and re-emit at α_dst using the same
contract as ``blend_refine_export`` + ``main.py`` export:

  on Q:  dose = (1-α_dst)*Beagle + α_dst*refine
         hap  = round(clip(dose))
  off Q: unchanged (Beagle / source as-is)

Then ``patch_vcf_gt --dosage-blend α_dst --dosage-qc-only`` completes the
export-equivalent pipeline (hap GT + DS blend), matching live GPU re-emit.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Optional, TextIO

import numpy as np


def parse_hap_row(line: str) -> np.ndarray:
    row = line.strip().split()
    if not row:
        raise ValueError("Empty hap row")
    return np.array([float(x) for x in row], dtype=np.float64)


def reblend_hap_arrays(
    beagle: np.ndarray,
    src_hap: np.ndarray,
    src_dose: np.ndarray,
    qc_mask: np.ndarray,
    *,
    alpha_src: float,
    alpha_dst: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (hap_gt int64, dose float64) matching ginc export semantics."""
    if not (0.0 < alpha_src <= 1.0 and 0.0 <= alpha_dst <= 1.0):
        raise ValueError("alpha_src must be in (0,1] and alpha_dst in [0,1]")

    beagle_f = np.asarray(beagle, dtype=np.float64)
    src_hap_f = np.asarray(src_hap, dtype=np.float64)
    src_dose_f = np.asarray(src_dose, dtype=np.float64)
    m = np.asarray(qc_mask, dtype=np.float64) > 0.5

    model = (src_dose_f - (1.0 - alpha_src) * beagle_f) / alpha_src
    model = np.clip(model, 0.0, 1.0)
    mixed = (1.0 - alpha_dst) * beagle_f + alpha_dst * model
    mixed = np.clip(mixed, 0.0, 1.0)

    dose_out = np.where(m, mixed, src_dose_f)
    hap_out = np.where(m, np.clip(np.rint(mixed), 0.0, 1.0), src_hap_f)
    return hap_out.astype(np.int64), dose_out.astype(np.float64)


def _open_text(path: str) -> TextIO:
    import gzip

    if path.endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path, "r", encoding="utf-8")


def _format_hap_row(values: np.ndarray) -> str:
    return " ".join(str(int(v)) for v in values)


def _format_dose_row(values: np.ndarray) -> str:
    return " ".join(f"{float(v):.15g}" for v in values)


def reblend_export_hap(
    beagle_hap: str,
    source_hap: str,
    source_dose_hap: str,
    qc_mask_hap: str,
    output_hap: str,
    output_dose_hap: str,
    *,
    alpha_src: float,
    alpha_dst: float,
    output_qc_mask: Optional[str] = None,
) -> None:
    n_rows = 0
    n_q_cells = 0
    n_changed_dose = 0
    n_changed_hap = 0
    n_hap: Optional[int] = None

    with (
        _open_text(beagle_hap) as b_in,
        _open_text(source_hap) as h_in,
        _open_text(source_dose_hap) as d_in,
        _open_text(qc_mask_hap) as q_in,
        open(output_hap, "w", encoding="utf-8") as h_out,
        open(output_dose_hap, "w", encoding="utf-8") as d_out,
    ):
        for line_no, (b_line, h_line, d_line, q_line) in enumerate(
            zip(b_in, h_in, d_in, q_in), start=1
        ):
            beagle = parse_hap_row(b_line)
            src_hap = parse_hap_row(h_line)
            src_dose = parse_hap_row(d_line)
            qc = parse_hap_row(q_line)

            if n_hap is None:
                n_hap = int(beagle.size)
            if not (
                beagle.size == src_hap.size == src_dose.size == qc.size == n_hap
            ):
                raise ValueError(
                    f"Row {line_no}: hap column count mismatch "
                    f"(beagle={beagle.size} src={src_hap.size} "
                    f"dose={src_dose.size} qc={qc.size})"
                )

            hap_out, dose_out = reblend_hap_arrays(
                beagle,
                src_hap,
                src_dose,
                qc,
                alpha_src=alpha_src,
                alpha_dst=alpha_dst,
            )
            m = qc > 0.5
            n_q_cells += int(m.sum())
            if alpha_dst != alpha_src:
                n_changed_dose += int(np.sum(m & (np.abs(dose_out - src_dose) > 1e-12)))
                n_changed_hap += int(np.sum(m & (hap_out != np.rint(src_hap))))

            h_out.write(_format_hap_row(hap_out) + "\n")
            d_out.write(_format_dose_row(dose_out) + "\n")
            n_rows += 1

        for label, handle in (
            ("beagle_hap", b_in),
            ("source_hap", h_in),
            ("source_dose_hap", d_in),
            ("qc_mask_hap", q_in),
        ):
            extra = handle.readline()
            if extra.strip():
                raise ValueError(f"{label} has more rows than the others")

    if output_qc_mask is not None:
        shutil.copy2(qc_mask_hap, output_qc_mask)

    print(
        f"Reblend export hap OK: rows={n_rows} haps={n_hap} q_cells={n_q_cells} "
        f"dose_changed={n_changed_dose} hap_changed={n_changed_hap} "
        f"alpha {alpha_src}->{alpha_dst}",
        file=sys.stderr,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--beagle-hap", required=True, help="Beagle template .hap (0/1)")
    p.add_argument("--source-hap", required=True, help="Blended export .hap at α_src")
    p.add_argument(
        "--source-dose-hap",
        required=True,
        help="Blended export .dose.hap at α_src (float MMSE hap)",
    )
    p.add_argument("--qc-mask", required=True, help="qc_mask sidecar (.hap layout)")
    p.add_argument("--output-hap", required=True)
    p.add_argument("--output-dose-hap", required=True)
    p.add_argument(
        "--output-qc-mask",
        default=None,
        help="Optional qc_mask copy (default: none; caller may reuse source)",
    )
    p.add_argument("--alpha-src", type=float, default=0.5)
    p.add_argument("--alpha-dst", type=float, required=True)
    args = p.parse_args()

    for path in (
        args.beagle_hap,
        args.source_hap,
        args.source_dose_hap,
        args.qc_mask,
    ):
        if not Path(path).is_file():
            raise SystemExit(f"Missing input: {path}")

    out_hap = Path(args.output_hap)
    out_dose = Path(args.output_dose_hap)
    out_hap.parent.mkdir(parents=True, exist_ok=True)
    out_dose.parent.mkdir(parents=True, exist_ok=True)

    reblend_export_hap(
        args.beagle_hap,
        args.source_hap,
        args.source_dose_hap,
        args.qc_mask,
        args.output_hap,
        args.output_dose_hap,
        alpha_src=args.alpha_src,
        alpha_dst=args.alpha_dst,
        output_qc_mask=args.output_qc_mask,
    )


if __name__ == "__main__":
    main()
