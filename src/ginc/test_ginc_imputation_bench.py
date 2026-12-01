#!/usr/bin/env python3
"""Tests for ginc_imputation_bench (haplotype vs dosage)."""

from __future__ import annotations

import tempfile
from pathlib import Path

from ginc_imputation_bench import evaluate, load_vcf_table, run, Backend


def _write_vcf(path: Path, samples, rows) -> None:
    # rows: (chrom, pos, ref, alt, list of GT strings)
    lines = [
        "##fileformat=VCFv4.2",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t"
        + "\t".join(samples),
    ]
    for chrom, pos, ref, alt, gts in rows:
        lines.append(
            f"{chrom}\t{pos}\t.\t{ref}\t{alt}\t.\tPASS\t.\tGT\t" + "\t".join(gts)
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_haplotype_penalizes_phase_swap_without_orient() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        imp = root / "imp.vcf"
        wgs = root / "wgs.vcf"
        # Same dosages, flipped phase on hets → dosage metrics perfect, hap not.
        _write_vcf(
            imp,
            ["S1"],
            [
                ("1", "10", "A", "G", ["0|1"]),
                ("1", "20", "C", "T", ["1|0"]),
                ("1", "30", "G", "A", ["0|0"]),
            ],
        )
        _write_vcf(
            wgs,
            ["S1"],
            [
                ("1", "10", "A", "G", ["1|0"]),
                ("1", "20", "C", "T", ["0|1"]),
                ("1", "30", "G", "A", ["0|0"]),
            ],
        )
        imp_t = load_vcf_table(str(imp), prefer_ds=False)
        wgs_t = load_vcf_table(str(wgs), prefer_ds=False)
        be = Backend("numpy")
        hap = evaluate(
            imp_t, wgs_t, backend=be, metric_basis="haplotype", orient_phase=False
        )
        dose = evaluate(
            imp_t, wgs_t, backend=be, metric_basis="dosage", orient_phase=False
        )
        # Dosage concordance perfect (both hets dosage=1)
        assert dose.sample_rows[0]["concordance_P0"] == 1.0
        # Without orientation, allele concordance < 1 on flipped hets
        assert hap.sample_rows[0]["concordance_P0"] < 1.0
        # With orientation, hap concordance recovers
        hap_o = evaluate(
            imp_t, wgs_t, backend=be, metric_basis="haplotype", orient_phase=True
        )
        assert hap_o.sample_rows[0]["concordance_P0"] == 1.0
        assert hap_o.sample_rows[0]["phase_swapped"] == 1


def test_run_writes_compatible_columns() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        imp = root / "imp.vcf"
        wgs = root / "wgs.vcf"
        sout = root / "s.txt"
        vout = root / "v.txt"
        _write_vcf(
            imp,
            ["A", "B"],
            [
                ("19", "100", "A", "C", ["0|0", "0|1"]),
                ("19", "200", "G", "T", ["1|1", "0|0"]),
            ],
        )
        _write_vcf(
            wgs,
            ["A", "B"],
            [
                ("19", "100", "A", "C", ["0|0", "0|1"]),
                ("19", "200", "G", "T", ["1|1", "0|1"]),
            ],
        )
        run(
            str(imp),
            str(wgs),
            str(sout),
            str(vout),
            metric_basis="haplotype",
            device="numpy",
            prefer_ds=False,
        )
        s_header = sout.read_text(encoding="utf-8").splitlines()[0].split("\t")
        v_header = vout.read_text(encoding="utf-8").splitlines()[0].split("\t")
        for col in ("concordance_P0", "r2", "F-score"):
            assert col in s_header
        for col in ("IQS", "r2", "concordance_P0", "WGS_MAF"):
            assert col in v_header


def test_evaluate_respects_job_c_windows() -> None:
    """Smoke buffer flanks must not dilute Job C mean sample R²."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        imp = root / "imp.vcf"
        wgs = root / "wgs.vcf"
        # Two perfect core sites; one wrong flank (needs ≥2 vars for sample R²).
        _write_vcf(
            imp,
            ["S1", "S2", "S3"],
            [
                ("chr19", "10", "A", "G", ["0|0", "0|1", "1|1"]),
                ("chr19", "45", "C", "T", ["0|0", "0|1", "1|1"]),
                ("chr19", "55", "T", "C", ["0|1", "1|1", "0|0"]),
                ("chr19", "90", "G", "A", ["1|1", "1|1", "1|1"]),
            ],
        )
        _write_vcf(
            wgs,
            ["S1", "S2", "S3"],
            [
                ("19", "10", "A", "G", ["0|0", "0|1", "1|1"]),
                ("19", "45", "C", "T", ["0|0", "0|1", "1|1"]),
                ("19", "55", "T", "C", ["0|1", "1|1", "0|0"]),
                ("19", "90", "G", "A", ["0|0", "0|0", "0|0"]),
            ],
        )
        imp_t = load_vcf_table(str(imp), prefer_ds=False)
        wgs_t = load_vcf_table(str(wgs), prefer_ds=False)
        be = Backend("numpy")
        all_sites = evaluate(
            imp_t, wgs_t, backend=be, metric_basis="dosage", orient_phase=False
        )
        core = evaluate(
            imp_t,
            wgs_t,
            backend=be,
            metric_basis="dosage",
            orient_phase=False,
            windows=[("chr19", 40, 60)],
        )
        assert all_sites.summary["n_variants"] == 4
        assert core.summary["n_variants"] == 2
        assert abs(core.summary["mean_sample_r2"] - 1.0) < 1e-9
        assert all_sites.summary["mean_sample_r2"] < core.summary["mean_sample_r2"]


def main() -> None:
    test_haplotype_penalizes_phase_swap_without_orient()
    test_run_writes_compatible_columns()
    test_evaluate_respects_job_c_windows()
    print("OK ginc_imputation_bench tests")


if __name__ == "__main__":
    main()
