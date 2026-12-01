"""Unit: Ideal refine-qc keeps template Beagle DS outside Q."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from patch_vcf_gt import patch_vcf


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def test_dosage_qc_only_keeps_template_ds_outside_q() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        template = root / "template.vcf"
        legend = root / "legend.txt"
        hap = root / "model.hap"
        dose = root / "model.dose.hap"
        qc = root / "qc.hap"
        out = root / "out.vcf"
        # 1 variant, 2 samples (4 haps). Sample0 outside Q; sample1 in Q.
        _write(
            template,
            "##fileformat=VCFv4.2\n"
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="GT">\n'
            '##FORMAT=<ID=DS,Number=1,Type=Float,Description="DS">\n'
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\n"
            "19\t100\t.\tA\tG\t.\tPASS\t.\tGT:DS\t0|0:0.04\t0|0:0.04\n",
        )
        _write(legend, "id position a0 a1\ns1 100 A G\n")
        # model hard alleles all 0
        _write(hap, "0 0 0 0\n")
        # model dose would crush DS to 0 if written globally
        _write(dose, "0.0 0.0 0.0 0.0\n")
        # only sample2 haps in Q
        _write(qc, "0 0 1 1\n")
        args = argparse.Namespace(
            template_vcf=str(template),
            legend=str(legend),
            imputed_hap=str(hap),
            output_vcf=str(out),
            qc_mask=str(qc),
            dosage_hap=str(dose),
            dosage_qc_only=True,
            dosage_blend=1.0,
            patch_qc=True,
            require_qc_mask=False,
        )
        patch_vcf(args)
        line = out.read_text(encoding="utf-8").strip().splitlines()[-1]
        fields = line.split("\t")
        s1, s2 = fields[9], fields[10]
        assert "0.04" in s1, f"S1 outside Q must keep Beagle DS; got {s1}"
        assert abs(float(s2.split(":")[1]) - 0.0) < 1e-9, f"S2 in Q model DS; got {s2}"
        print("OK test_dosage_qc_only_keeps_template_ds_outside_q")


def test_dosage_without_qc_mask_still_writes_all() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        template = root / "template.vcf"
        legend = root / "legend.txt"
        hap = root / "model.hap"
        dose = root / "model.dose.hap"
        out = root / "out.vcf"
        _write(
            template,
            "##fileformat=VCFv4.2\n"
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="GT">\n'
            '##FORMAT=<ID=DS,Number=1,Type=Float,Description="DS">\n'
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n"
            "19\t100\t.\tA\tG\t.\tPASS\t.\tGT:DS\t0|0:0.04\n",
        )
        _write(legend, "id position a0 a1\ns1 100 A G\n")
        _write(hap, "0 0\n")
        _write(dose, "0.2 0.3\n")
        args = argparse.Namespace(
            template_vcf=str(template),
            legend=str(legend),
            imputed_hap=str(hap),
            output_vcf=str(out),
            qc_mask=None,
            dosage_hap=str(dose),
            dosage_qc_only=True,
            dosage_blend=1.0,
            patch_qc=True,
            require_qc_mask=False,
        )
        patch_vcf(args)
        line = out.read_text(encoding="utf-8").strip().splitlines()[-1]
        ds = float(line.split("\t")[9].split(":")[1])
        assert abs(ds - 0.5) < 1e-6
        print("OK test_dosage_without_qc_mask_still_writes_all")


def test_dosage_blend_on_q_preserves_template_mass() -> None:
    """On Q with α=0.5: DS = 0.5*Beagle + 0.5*model."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        template = root / "template.vcf"
        legend = root / "legend.txt"
        hap = root / "model.hap"
        dose = root / "model.dose.hap"
        qc = root / "qc.hap"
        out = root / "out.vcf"
        _write(
            template,
            "##fileformat=VCFv4.2\n"
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="GT">\n'
            '##FORMAT=<ID=DS,Number=1,Type=Float,Description="DS">\n'
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n"
            "19\t100\t.\tA\tG\t.\tPASS\t.\tGT:DS\t0|0:0.08\n",
        )
        _write(legend, "id position a0 a1\ns1 100 A G\n")
        _write(hap, "0 0\n")
        _write(dose, "0.0 0.0\n")
        _write(qc, "1 1\n")
        args = argparse.Namespace(
            template_vcf=str(template),
            legend=str(legend),
            imputed_hap=str(hap),
            output_vcf=str(out),
            qc_mask=str(qc),
            dosage_hap=str(dose),
            dosage_qc_only=True,
            dosage_blend=0.5,
            patch_qc=True,
            require_qc_mask=False,
        )
        patch_vcf(args)
        ds = float(out.read_text(encoding="utf-8").strip().splitlines()[-1].split("\t")[9].split(":")[1])
        assert abs(ds - 0.04) < 1e-6, ds
        print("OK test_dosage_blend_on_q_preserves_template_mass")


def test_dosage_blend_zero_keeps_template_ds_on_q() -> None:
    """α=0 must keep template DS on Q (0.0 must not be coerced to blend=1)."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        template = root / "template.vcf"
        legend = root / "legend.txt"
        hap = root / "model.hap"
        dose = root / "model.dose.hap"
        qc = root / "qc.hap"
        out = root / "out.vcf"
        _write(
            template,
            "##fileformat=VCFv4.2\n"
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="GT">\n'
            '##FORMAT=<ID=DS,Number=1,Type=Float,Description="DS">\n'
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n"
            "19\t100\t.\tA\tG\t.\tPASS\t.\tGT:DS\t0|0:0.08\n",
        )
        _write(legend, "id position a0 a1\ns1 100 A G\n")
        _write(hap, "0 0\n")
        _write(dose, "0.0 0.0\n")
        _write(qc, "1 1\n")
        args = argparse.Namespace(
            template_vcf=str(template),
            legend=str(legend),
            imputed_hap=str(hap),
            output_vcf=str(out),
            qc_mask=str(qc),
            dosage_hap=str(dose),
            dosage_qc_only=True,
            dosage_blend=0.0,
            patch_qc=True,
            require_qc_mask=False,
        )
        patch_vcf(args)
        ds = float(out.read_text(encoding="utf-8").strip().splitlines()[-1].split("\t")[9].split(":")[1])
        assert abs(ds - 0.08) < 1e-6, ds
        print("OK test_dosage_blend_zero_keeps_template_ds_on_q")


if __name__ == "__main__":
    test_dosage_qc_only_keeps_template_ds_outside_q()
    test_dosage_without_qc_mask_still_writes_all()
    test_dosage_blend_on_q_preserves_template_mass()
    test_dosage_blend_zero_keeps_template_ds_on_q()
    print("ALL_OK")
