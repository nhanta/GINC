#!/usr/bin/env python3
"""Reblend FORMAT/DS from one dosage-blend α to another (offline probe).

Given template VCF (Beagle DS outside Q) and a source export at α_src,
set DS on blended cells to α_dst mix without sidecars:

  ds_dst = (1-α_dst)*template + α_dst*model
  model  = (ds_src - (1-α_src)*template) / α_src   when |ds_src - template| > eps

Off-Q cells (ds_src ≈ template) are unchanged.
"""

from __future__ import annotations

import argparse
import gzip
import math
import sys
from typing import Optional, TextIO


def open_text(path: str) -> TextIO:
    if path.endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path, "r", encoding="utf-8")


def parse_ds(raw: str) -> Optional[float]:
    if raw in {"", "."}:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def reblend(
    template_vcf: str,
    source_vcf: str,
    output_vcf: str,
    *,
    alpha_src: float,
    alpha_dst: float,
    eps: float = 1e-9,
) -> None:
    if not (0.0 < alpha_src <= 1.0 and 0.0 <= alpha_dst <= 1.0):
        raise ValueError("alpha_src must be in (0,1] and alpha_dst in [0,1]")

    with open_text(template_vcf) as tpl_in, open_text(source_vcf) as src_in, open(
        output_vcf, "w", encoding="utf-8"
    ) as out:
        tpl_header: list[str] = []
        src_header: list[str] = []
        n_changed = 0
        n_q = 0
        n_variants = 0

        for raw in tpl_in:
            if raw.startswith("#"):
                if raw.startswith("#CHROM"):
                    tpl_header = raw.rstrip("\n").split("\t")
                continue
            break
        else:
            raise ValueError(f"No variant records in template: {template_vcf}")

        for raw in src_in:
            if raw.startswith("#"):
                if raw.startswith("#CHROM"):
                    src_header = raw.rstrip("\n").split("\t")
                else:
                    out.write(raw)
                continue
            break
        else:
            raise ValueError(f"No variant records in source: {source_vcf}")

        if not tpl_header or not src_header:
            raise ValueError("Missing #CHROM header in template or source VCF")
        if tpl_header[9:] != src_header[9:]:
            raise ValueError("Template and source sample order differ")

        n_samples = len(tpl_header) - 9
        out.write("\t".join(src_header) + "\n")

        tpl_iter = tpl_in
        src_iter = src_in

        for src_line in src_iter:
            if not src_line.strip():
                continue
            tpl_line = next(tpl_iter, "")
            if not tpl_line.strip():
                raise ValueError("Template ended before source VCF")

            tpl_fields = tpl_line.rstrip("\n").split("\t")
            src_fields = src_line.rstrip("\n").split("\t")
            if tpl_fields[:5] != src_fields[:5]:
                raise ValueError(
                    "Record mismatch: "
                    f"template {tpl_fields[0]}:{tpl_fields[1]} vs "
                    f"source {src_fields[0]}:{src_fields[1]}"
                )

            fmt_keys = src_fields[8].split(":")
            fmt_index = {k: i for i, k in enumerate(fmt_keys)}
            if "DS" not in fmt_index:
                out.write(src_line)
                n_variants += 1
                continue

            tpl_fmt = tpl_fields[8].split(":")
            tpl_index = {k: i for i, k in enumerate(tpl_fmt)}
            ds_idx = fmt_index["DS"]
            tpl_ds_idx = tpl_index.get("DS")

            for si in range(n_samples):
                col = 9 + si
                src_sample = src_fields[col].split(":")
                tpl_sample = tpl_fields[col].split(":")
                if len(src_sample) <= ds_idx:
                    continue
                ds_src = parse_ds(src_sample[ds_idx])
                if ds_src is None:
                    continue
                tpl_ds = (
                    parse_ds(tpl_sample[tpl_ds_idx])
                    if tpl_ds_idx is not None and tpl_ds_idx < len(tpl_sample)
                    else None
                )
                if tpl_ds is None:
                    continue
                if abs(ds_src - tpl_ds) <= eps:
                    continue
                n_q += 1
                model = (ds_src - (1.0 - alpha_src) * tpl_ds) / alpha_src
                model = min(2.0, max(0.0, model))
                ds_dst = (1.0 - alpha_dst) * tpl_ds + alpha_dst * model
                ds_dst = min(2.0, max(0.0, ds_dst))
                if abs(ds_dst - ds_src) > 1e-12:
                    src_sample[ds_idx] = f"{ds_dst:.6g}"
                    src_fields[col] = ":".join(src_sample)
                    n_changed += 1

            out.write("\t".join(src_fields) + "\n")
            n_variants += 1

        try:
            if next(tpl_iter, "").strip():
                raise ValueError("Template has extra records after source VCF")
        except StopIteration:
            pass

    print(
        f"Reblend DS OK: variants={n_variants} q_cells={n_q} "
        f"changed={n_changed} alpha {alpha_src}->{alpha_dst}",
        file=sys.stderr,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--template-vcf", required=True)
    p.add_argument("--source-vcf", required=True)
    p.add_argument("--output-vcf", required=True)
    p.add_argument("--alpha-src", type=float, default=0.5)
    p.add_argument("--alpha-dst", type=float, required=True)
    p.add_argument("--eps", type=float, default=1e-9)
    args = p.parse_args()
    reblend(
        args.template_vcf,
        args.source_vcf,
        args.output_vcf,
        alpha_src=args.alpha_src,
        alpha_dst=args.alpha_dst,
        eps=args.eps,
    )


if __name__ == "__main__":
    main()
