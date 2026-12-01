#!/usr/bin/env python3
"""Patch selected GT cells in a template VCF with GINC haplotype calls.

The template VCF remains the source of coordinates, header, INFO, FORMAT, and
sample order. FORMAT/GT is replaced from the GINC model hap output for samples
whose hap-level QC mask requests replacement.
"""

from __future__ import annotations

import argparse
import gzip
import math
import os
from contextlib import ExitStack
from typing import Iterator, Optional, TextIO


def open_text(path: str) -> TextIO:
    if path.endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path, "r", encoding="utf-8")


def iter_hap_rows(path: str) -> Iterator[list[str]]:
    with open_text(path) as handle:
        for line_no, line in enumerate(handle, start=1):
            row = line.strip().split()
            if not row:
                raise ValueError(f"Empty hap row at line {line_no}: {path}")
            yield row


def iter_legend_rows(path: str) -> Iterator[tuple[str, str, str]]:
    with open_text(path) as handle:
        header_seen = False
        for line_no, line in enumerate(handle, start=1):
            row = line.strip().split()
            if not row:
                continue
            if not header_seen and row[0].lower() == "id":
                header_seen = True
                continue
            if len(row) < 4:
                raise ValueError(f"Legend row {line_no} has fewer than 4 columns: {path}")
            yield row[1], row[2], row[3]


def is_missing_gt(gt: str) -> bool:
    if gt in {".", "./.", ".|."}:
        return True
    alleles = gt.replace("|", "/").split("/")
    return any(a == "." or a == "" for a in alleles)


def gt_separator(gt: str) -> str:
    return "|" if "|" in gt else "/"


def gt_alleles(gt: str) -> Optional[tuple[str, str]]:
    if is_missing_gt(gt):
        return None
    alleles = gt.replace("|", "/").split("/")
    if len(alleles) != 2:
        return None
    if alleles[0] not in {"0", "1"} or alleles[1] not in {"0", "1"}:
        return None
    return alleles[0], alleles[1]


def gt_dosage(gt: str) -> Optional[int]:
    """Return diploid ALT dosage for biallelic GT; None if missing/nonstandard."""
    alleles = gt_alleles(gt)
    if alleles is None:
        return None
    return int(alleles[0]) + int(alleles[1])


def ensure_sample_field_len(sample_fields: list[str], fmt_len: int) -> None:
    if len(sample_fields) < fmt_len:
        sample_fields.extend(["."] * (fmt_len - len(sample_fields)))


def sync_model_format_fields(
    sample_fields: list[str],
    fmt_index: dict[str, int],
    a1: str,
    a2: str,
) -> dict[str, bool]:
    """Synchronize probabilistic FORMAT fields with deterministic model GT."""
    updated = {"DS": False, "GP": False, "AP1": False, "AP2": False}
    dosage = int(a1) + int(a2)

    if "DS" in fmt_index:
        sample_fields[fmt_index["DS"]] = str(dosage)
        updated["DS"] = True

    if "GP" in fmt_index:
        if dosage == 0:
            gp = "1,0,0"
        elif dosage == 1:
            gp = "0,1,0"
        else:
            gp = "0,0,1"
        sample_fields[fmt_index["GP"]] = gp
        updated["GP"] = True

    if "AP1" in fmt_index:
        sample_fields[fmt_index["AP1"]] = a1
        updated["AP1"] = True
    if "AP2" in fmt_index:
        sample_fields[fmt_index["AP2"]] = a2
        updated["AP2"] = True

    return updated


def apply_model_ds(
    sample_fields: list[str],
    fmt_index: dict[str, int],
    h1: str,
    h2: str,
    *,
    template_ds: Optional[float] = None,
    blend: float = 1.0,
) -> bool:
    """Write FORMAT/DS = hap1+hap2 (Minimac/IMPUTE/Beagle expected dosage).

    ``blend`` ∈ [0,1]: weight on model DS. When ``template_ds`` is set and
    blend < 1, ``DS = (1-blend)*template_ds + blend*model`` so Ideal softblend
    preserves Beagle rare variance on Q (dose.hap alone is hard∩Prefer-DS).
    """
    if "DS" not in fmt_index:
        return False
    try:
        ds = float(h1) + float(h2)
    except (TypeError, ValueError):
        return False
    ds = min(2.0, max(0.0, ds))
    alpha = float(blend)
    if (
        template_ds is not None
        and math.isfinite(float(template_ds))
        and alpha < 1.0 - 1e-15
    ):
        alpha = min(1.0, max(0.0, alpha))
        t = min(2.0, max(0.0, float(template_ds)))
        ds = (1.0 - alpha) * t + alpha * ds
    sample_fields[fmt_index["DS"]] = f"{ds:.6g}"
    return True


def mask_value(row: Optional[list[str]], hap_idx: int) -> bool:
    if row is None:
        return False
    try:
        return float(row[hap_idx]) > 0.5
    except (IndexError, ValueError) as exc:
        raise ValueError(f"Invalid qc_mask value at hap column {hap_idx + 1}") from exc


def validate_hap_row(row: list[str], n_hap: int, label: str, line_no: int) -> None:
    if len(row) != n_hap:
        raise ValueError(
            f"{label} row {line_no} has {len(row)} hap columns; expected {n_hap}"
        )


def patched_gt(
    original_gt: str,
    hap_row: list[str],
    qc_row: Optional[list[str]],
    sample_idx: int,
    patch_qc: bool,
) -> tuple[str, str, str, bool, bool]:
    h1_idx = 2 * sample_idx
    h2_idx = h1_idx + 1
    h1_masked = patch_qc and mask_value(qc_row, h1_idx)
    h2_masked = patch_qc and mask_value(qc_row, h2_idx)
    qc_requested = h1_masked or h2_masked

    if not qc_requested:
        return original_gt, "", "", False, False

    model_a1 = hap_row[h1_idx]
    model_a2 = hap_row[h2_idx]
    if model_a1 not in {"0", "1"} or model_a2 not in {"0", "1"}:
        raise ValueError(
            f"Cannot patch sample {sample_idx + 1}: GINC hap alleles are "
            f"{model_a1!r}/{model_a2!r}"
        )

    original_alleles = gt_alleles(original_gt)
    if original_alleles is None:
        # Missing/non-biallelic template GT cannot preserve individual alleles.
        a1, a2 = model_a1, model_a2
    else:
        a1 = model_a1 if h1_masked else original_alleles[0]
        a2 = model_a2 if h2_masked else original_alleles[1]

    new_gt = f"{a1}{gt_separator(original_gt)}{a2}"
    return new_gt, a1, a2, True, new_gt != original_gt


def patch_vcf(args: argparse.Namespace) -> None:
    hap_iter = iter_hap_rows(args.imputed_hap)
    legend_iter = iter_legend_rows(args.legend)
    qc_iter = iter_hap_rows(args.qc_mask) if args.qc_mask else None
    dose_path = getattr(args, "dosage_hap", None) or ""
    dose_iter = iter_hap_rows(dose_path) if dose_path else None

    n_variants = 0
    n_samples = 0
    patched_qc = 0
    changed_gt_cells = 0
    changed_dosage_cells = 0
    phase_or_order_only_cells = 0
    non_comparable_dosage_cells = 0
    synced_ds_cells = 0
    synced_gp_cells = 0
    synced_ap1_cells = 0
    synced_ap2_cells = 0
    qc_hap_cells = 0
    model_ds_cells = 0
    has_ds_header = False

    with ExitStack() as stack:
        vcf_in = stack.enter_context(open_text(args.template_vcf))
        vcf_out = stack.enter_context(open(args.output_vcf, "w", encoding="utf-8"))

        for raw_line in vcf_in:
            if raw_line.startswith("##"):
                if raw_line.startswith("##FORMAT=<ID=DS"):
                    has_ds_header = True
                vcf_out.write(raw_line)
                continue
            if raw_line.startswith("#CHROM"):
                header = raw_line.rstrip("\n").split("\t")
                n_samples = max(0, len(header) - 9)
                if n_samples == 0:
                    raise ValueError("Template VCF has no samples")
                if dose_iter is not None and not has_ds_header:
                    vcf_out.write(
                        '##FORMAT=<ID=DS,Number=1,Type=Float,'
                        'Description="Imputed ALT dosage">\n'
                    )
                vcf_out.write(raw_line)
                break
        else:
            raise ValueError(f"Template VCF header not found: {args.template_vcf}")

        n_hap = 2 * n_samples
        for line_no, raw_line in enumerate(vcf_in, start=1):
            if not raw_line.strip():
                continue
            fields = raw_line.rstrip("\n").split("\t")
            if len(fields) < 9 + n_samples:
                raise ValueError(f"VCF record {line_no} has too few columns")

            try:
                hap_row = next(hap_iter)
                legend_pos, legend_ref, legend_alt = next(legend_iter)
            except StopIteration as exc:
                raise ValueError(
                    f"Hap/legend ended before template VCF record {line_no}"
                ) from exc
            qc_row = None
            if qc_iter is not None:
                try:
                    qc_row = next(qc_iter)
                except StopIteration as exc:
                    raise ValueError(f"qc_mask ended before template VCF record {line_no}") from exc

            validate_hap_row(hap_row, n_hap, "imputed_hap", line_no)
            dose_row = None
            if dose_iter is not None:
                try:
                    dose_row = next(dose_iter)
                except StopIteration as exc:
                    raise ValueError(
                        f"dosage_hap ended before template VCF record {line_no}"
                    ) from exc
                validate_hap_row(dose_row, n_hap, "dosage_hap", line_no)
            if qc_row is not None:
                validate_hap_row(qc_row, n_hap, "qc_mask", line_no)
                qc_hap_cells += sum(1 for value in qc_row if float(value) > 0.5)

            chrom, pos, _id, ref, alt = fields[:5]
            if pos != legend_pos or ref != legend_ref or alt != legend_alt:
                raise ValueError(
                    "Template VCF and legend are not aligned at record "
                    f"{line_no}: VCF {chrom}:{pos}:{ref}:{alt} vs "
                    f"legend {legend_pos}:{legend_ref}:{legend_alt}"
                )

            fmt_keys = fields[8].split(":")
            if dose_row is not None and "DS" not in fmt_keys:
                fmt_keys.append("DS")
                fields[8] = ":".join(fmt_keys)
            fmt_index = {key: idx for idx, key in enumerate(fmt_keys)}
            try:
                gt_idx = fmt_index["GT"]
            except KeyError as exc:
                raise ValueError(f"VCF record {line_no} FORMAT has no GT field") from exc

            for sample_offset in range(n_samples):
                col_idx = 9 + sample_offset
                sample_fields = fields[col_idx].split(":")
                if gt_idx >= len(sample_fields):
                    raise ValueError(
                        f"Sample {sample_offset + 1} at record {line_no} has no GT value"
                    )
                ensure_sample_field_len(sample_fields, len(fmt_keys))
                new_gt, a1, a2, changed, gt_changed = patched_gt(
                    sample_fields[gt_idx],
                    hap_row,
                    qc_row,
                    sample_offset,
                    patch_qc=args.patch_qc,
                )
                # Capture template DS before sync_model_format_fields clobbers it.
                template_ds: Optional[float] = None
                if "DS" in fmt_index:
                    raw_ds = sample_fields[fmt_index["DS"]]
                    try:
                        if raw_ds not in {"", "."}:
                            template_ds = float(raw_ds)
                    except (TypeError, ValueError):
                        template_ds = None
                if changed:
                    old_gt = sample_fields[gt_idx]
                    old_dosage = gt_dosage(old_gt)
                    new_dosage = gt_dosage(new_gt)
                    sample_fields[gt_idx] = new_gt
                    patched_qc += 1
                    if gt_changed:
                        changed_gt_cells += 1
                        if old_dosage is None or new_dosage is None:
                            non_comparable_dosage_cells += 1
                        elif old_dosage != new_dosage:
                            changed_dosage_cells += 1
                        else:
                            phase_or_order_only_cells += 1
                    synced = sync_model_format_fields(sample_fields, fmt_index, a1, a2)
                    synced_ds_cells += int(synced["DS"])
                    synced_gp_cells += int(synced["GP"])
                    synced_ap1_cells += int(synced["AP1"])
                    synced_ap2_cells += int(synced["AP2"])
                # Write MMSE DS from dose.hap. Ideal refine-qc contract:
                # Beagle/tool outside Q — do not overwrite template DS/GP there
                # (21505489 mid-rare: GT≈Beagle but global model DS crushed rare
                # variance). When qc_mask is absent, keep legacy always-write.
                # On Q, optional blend with template DS (GINC_REFINE_EXPORT_BLEND /
                # --dosage-blend) so softblend reaches Job C dosage_r².
                if dose_row is not None:
                    h1_idx = 2 * sample_offset
                    write_model_ds = True
                    if (
                        bool(getattr(args, "dosage_qc_only", True))
                        and qc_row is not None
                    ):
                        write_model_ds = mask_value(qc_row, h1_idx) or mask_value(
                            qc_row, h1_idx + 1
                        )
                    # Do not use `or 1.0`: blend=0.0 is valid (template DS on Q).
                    _raw_blend = getattr(args, "dosage_blend", 1.0)
                    ds_blend = 1.0 if _raw_blend is None else float(_raw_blend)
                    if write_model_ds and apply_model_ds(
                        sample_fields,
                        fmt_index,
                        dose_row[h1_idx],
                        dose_row[h1_idx + 1],
                        template_ds=template_ds,
                        blend=ds_blend,
                    ):
                        model_ds_cells += 1
                if changed or dose_row is not None:
                    fields[col_idx] = ":".join(sample_fields)

            vcf_out.write("\t".join(fields) + "\n")
            n_variants += 1

    try:
        extra_hap = next(hap_iter)
    except StopIteration:
        extra_hap = None
    if extra_hap is not None:
        raise ValueError("imputed_hap has more rows than template VCF")
    try:
        extra_legend = next(legend_iter)
    except StopIteration:
        extra_legend = None
    if extra_legend is not None:
        raise ValueError("legend has more rows than template VCF")
    if qc_iter is not None:
        try:
            extra_qc = next(qc_iter)
        except StopIteration:
            extra_qc = None
        if extra_qc is not None:
            raise ValueError("qc_mask has more rows than template VCF")
    if dose_iter is not None:
        try:
            extra_dose = next(dose_iter)
        except StopIteration:
            extra_dose = None
        if extra_dose is not None:
            raise ValueError("dosage_hap has more rows than template VCF")

    print(
        "Patch GT OK: "
        f"{n_variants} variants, {n_samples} samples, "
        f"{qc_hap_cells} qc hap cells, "
        f"{patched_qc} sample GT replaced from model hap, "
        f"{changed_gt_cells} GT strings changed, "
        f"{changed_dosage_cells} GT dosages changed, "
        f"{phase_or_order_only_cells} phase/order-only changes, "
        f"{non_comparable_dosage_cells} dosage-non-comparable changes, "
        f"synced FORMAT fields: DS={synced_ds_cells}, GP={synced_gp_cells}, "
        f"AP1={synced_ap1_cells}, AP2={synced_ap2_cells}, "
        f"model_DS={model_ds_cells}."
    )
    if args.require_qc_mask and qc_hap_cells == 0:
        raise RuntimeError(
            "qc_mask has zero selected hap cells; no model GT can be patched "
            "(pass without --require-qc-mask for identity/Beagle keep after chip-gate NO-GO)"
        )
    if qc_hap_cells == 0:
        print(
            "Patch GT: qc_mask empty — identity export (template GT unchanged)."
        )
    if qc_hap_cells > 0 and patched_qc == 0:
        raise RuntimeError("qc_mask is non-empty, but no sample GT was replaced")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template-vcf", required=True)
    parser.add_argument("--legend", required=True)
    parser.add_argument("--imputed-hap", required=True)
    parser.add_argument("--output-vcf", required=True)
    parser.add_argument("--qc-mask", default=None)
    parser.add_argument(
        "--dosage-hap",
        default=None,
        help="Optional hap-layout MMSE dosages; writes FORMAT/DS = h1+h2",
    )
    parser.add_argument(
        "--dosage-qc-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="With --qc-mask: write model DS only on Q cells; keep template DS outside Q "
        "(Ideal refine-qc). Without qc-mask, always write model DS.",
    )
    parser.add_argument(
        "--dosage-blend",
        type=float,
        default=float(os.environ.get("GINC_REFINE_EXPORT_BLEND", "1") or 1),
        help="On Q: DS=(1-α)*template_DS + α*model_DS (α=this). "
        "Default from GINC_REFINE_EXPORT_BLEND or 1 (full model).",
    )
    parser.add_argument("--patch-qc", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--require-qc-mask", action="store_true")
    args = parser.parse_args()
    patch_vcf(args)


if __name__ == "__main__":
    main()
