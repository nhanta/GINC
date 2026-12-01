#!/usr/bin/env python3
"""Stdlib tests for Job C path resolve + GT-dosage R² fallback."""

from __future__ import annotations

import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_imputed_gt_r2 import pearson_r2, run_compare  # noqa: E402
from resolve_mlm_job_c_paths import (  # noqa: E402
    data_name_stem,
    infer_data_root,
    resolve,
    wgs_from_chip_path,
)

# Ideal submit / Job C export these; must not leak into resolve unit tests.
_JOB_C_ENV = (
    "GINC_WGS_VCF",
    "BEAGLE_IMPUTED_VCF",
    "GINC_IMPUTED_VCF",
    "GINC_DATA_ROOT",
    "GINC_WGS_GLOBS",
)


@contextmanager
def _clean_job_c_env() -> Iterator[None]:
    saved: Dict[str, Optional[str]] = {k: os.environ.pop(k, None) for k in _JOB_C_ENV}
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _tiny_vcf(path: Path, samples: list[str], recs: list[tuple]) -> None:
    lines = [
        "##fileformat=VCFv4.2",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t"
        + "\t".join(samples),
    ]
    for chrom, pos, ref, alt, gts in recs:
        lines.append(
            f"{chrom}\t{pos}\t.\t{ref}\t{alt}\t.\tPASS\t.\tGT\t" + "\t".join(gts)
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_wgs_from_chip() -> None:
    chip = Path("/data/set/panel_masked.vcf.gz")
    wgs = wgs_from_chip_path(chip)
    assert wgs == Path("/data/set/panel.vcf.gz")
    assert data_name_stem("panel.imputed") == "panel"


def test_wgs_from_chip_drops_platform_token() -> None:
    """STEM_PLATFORM_missing.vcf.gz → prefer STEM.vcf.gz when that exists."""
    with _clean_job_c_env(), tempfile.TemporaryDirectory() as td:
        root = Path(td)
        chip = root / "HGDP_chr7_50Kb_OMNI_missing.vcf.gz"
        platform = root / "HGDP_chr7_50Kb_OMNI.vcf.gz"
        truth = root / "HGDP_chr7_50Kb.vcf.gz"
        chip.write_text("x", encoding="utf-8")
        truth.write_text("x", encoding="utf-8")
        res = resolve(
            data_path=str(root),
            data_name="HGDP_chr7_50Kb_OMNI_missing",
            chip_path=str(chip),
        )
        assert Path(res["wgs_vcf"]).resolve() == truth.resolve()
        platform.write_text("x", encoding="utf-8")
        # One-token strip still preferred when both exist.
        res2 = resolve(
            data_path=str(root),
            data_name="HGDP_chr7_50Kb_OMNI_missing",
            chip_path=str(chip),
        )
        assert Path(res2["wgs_vcf"]).resolve() == truth.resolve()


def test_wgs_from_chip_multi_token_density() -> None:
    """…_10kb_omni_filled_tags_masked → …_10kb.vcf.gz (deeper strip before base)."""
    with _clean_job_c_env(), tempfile.TemporaryDirectory() as td:
        root = Path(td)
        chip = root / "GAsP_chr19_10kb_omni_filled_tags_masked.vcf.gz"
        tags = root / "GAsP_chr19_10kb_omni_filled_tags.vcf.gz"
        truth = root / "GAsP_chr19_10kb.vcf.gz"
        chip.write_text("x", encoding="utf-8")
        truth.write_text("x", encoding="utf-8")
        res = resolve(
            data_path=str(root / "beagle" / "beagle"),
            data_name="GAsP_chr19_10kb_omni_filled_tags.imputed",
            chip_path=str(chip),
        )
        assert Path(res["wgs_vcf"]).resolve() == truth.resolve()
        tags.write_text("x", encoding="utf-8")
        # Deeper …_10kb still preferred over unstripped tags base.
        res2 = resolve(
            data_path=str(root / "beagle" / "beagle"),
            data_name="GAsP_chr19_10kb_omni_filled_tags.imputed",
            chip_path=str(chip),
        )
        assert Path(res2["wgs_vcf"]).resolve() == truth.resolve()
        # Env override still wins when set.
        other = root / "other_truth.vcf.gz"
        other.write_text("x", encoding="utf-8")
        os.environ["GINC_WGS_VCF"] = str(other)
        res3 = resolve(
            data_path=str(root / "beagle" / "beagle"),
            data_name="GAsP_chr19_10kb_omni_filled_tags.imputed",
            chip_path=str(chip),
        )
        assert Path(res3["wgs_vcf"]).resolve() == other.resolve()


def test_beagle_same_dir_imputed() -> None:
    with _clean_job_c_env(), tempfile.TemporaryDirectory() as td:
        root = Path(td)
        chip = root / "panel_missing.vcf.gz"
        wgs = root / "panel.vcf.gz"
        beagle = root / "panel_missing.imputed.vcf.gz"
        for p in (chip, wgs, beagle):
            p.write_text("x", encoding="utf-8")
        res = resolve(
            data_path=str(root),
            data_name="panel_missing",
            chip_path=str(chip),
        )
        assert Path(res["wgs_vcf"]).resolve() == wgs.resolve()
        assert Path(res["beagle_vcf"]).resolve() == beagle.resolve()


def test_infer_data_root_beagle_layout() -> None:
    with _clean_job_c_env(), tempfile.TemporaryDirectory() as td:
        root = Path(td) / "cohort"
        data_path = root / "beagle" / "beagle"
        data_path.mkdir(parents=True)
        chip = root / "panel_masked.vcf.gz"
        chip.write_text("x", encoding="utf-8")
        got = infer_data_root(str(data_path), str(chip))
        assert got == root.resolve()


def test_resolve_from_chip_and_beagle_glob() -> None:
    with _clean_job_c_env(), tempfile.TemporaryDirectory() as td:
        root = Path(td) / "cohort"
        data_path = root / "beagle" / "beagle"
        data_path.mkdir(parents=True)
        ginc_dir = data_path / "ginc"
        ginc_dir.mkdir()
        (root / "beagle5.5").mkdir()
        chip = root / "panel_masked.vcf.gz"
        wgs = root / "panel.vcf.gz"
        beagle = root / "beagle5.5" / "panel_chr19.imputed.beagle.vcf.gz"
        ginc = ginc_dir / "panel.imputed.imputed.vcf.gz"
        for p in (chip, wgs, beagle, ginc):
            p.write_text("x", encoding="utf-8")
        res = resolve(
            data_path=str(data_path),
            data_name="panel.imputed",
            chip_path=str(chip),
        )
        assert Path(res["wgs_vcf"]).resolve() == wgs.resolve()
        assert Path(res["beagle_vcf"]).resolve() == beagle.resolve()
        assert Path(res["ginc_vcf"]).resolve() == ginc.resolve()
        assert res["compare"].endswith("ginc_imputation_bench.py")
        assert res.get("using_ginc_bench") is True


def test_gt_dosage_r2_ginc_beats_beagle() -> None:
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        wgs = base / "wgs.vcf"
        ginc = base / "ginc.vcf"
        beagle = base / "beagle.vcf"
        samples = ["s1", "s2", "s3"]
        # WGS truth
        recs_wgs = [
            ("1", "10", "A", "G", ["0/0", "0/1", "1/1"]),
            ("1", "20", "C", "T", ["1/1", "0/1", "0/0"]),
            ("1", "30", "G", "A", ["0/1", "0/0", "1/1"]),
        ]
        recs_ginc = [
            ("1", "10", "A", "G", ["0/0", "0/1", "1/1"]),
            ("1", "20", "C", "T", ["1/1", "0/1", "0/0"]),
            ("1", "30", "G", "A", ["0/1", "0/0", "1/1"]),
        ]
        recs_beagle = [
            ("1", "10", "A", "G", ["1/1", "0/0", "0/0"]),
            ("1", "20", "C", "T", ["0/0", "1/1", "1/1"]),
            ("1", "30", "G", "A", ["1/1", "1/1", "0/0"]),
        ]
        _tiny_vcf(wgs, samples, recs_wgs)
        _tiny_vcf(ginc, samples, recs_ginc)
        _tiny_vcf(beagle, samples, recs_beagle)
        gs = base / "ginc_per_sample_results.txt"
        bs = base / "beagle5.5_per_sample_results.txt"
        run_compare(str(ginc), str(wgs), str(gs))
        run_compare(str(beagle), str(wgs), str(bs))
        g_mean = _mean_r2(gs)
        b_mean = _mean_r2(bs)
        assert g_mean > b_mean
        assert g_mean > 0.99
        assert pearson_r2([0.0, 1.0, 2.0], [0.0, 1.0, 2.0]) == 1.0


def test_job_c_matches_chr_prefix_vs_bare_contig() -> None:
    """GINC/Beagle/WGS contig style must not zero shared variants."""
    from compare_imputed_gt_r2 import load_imputed_dosages, scan_wgs_matching

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        samples = ["S1", "S2"]
        imp = base / "imp.vcf"
        wgs = base / "wgs.vcf"
        imp.write_text(
            "##fileformat=VCFv4.2\n"
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t"
            + "\t".join(samples)
            + "\n"
            "19\t100\t.\tA\tG\t.\tPASS\t.\tGT:DS\t0/0:0.1\t1/1:1.9\n",
            encoding="utf-8",
        )
        wgs.write_text(
            "##fileformat=VCFv4.2\n"
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t"
            + "\t".join(samples)
            + "\n"
            "chr19\t100\t.\tA\tG\t.\tPASS\t.\tGT\t0/0\t1/1\n",
            encoding="utf-8",
        )
        saved = os.environ.get("GINC_JOB_C_PREFER_DS")
        os.environ["GINC_JOB_C_PREFER_DS"] = "1"
        try:
            samples_i, imp_table = load_imputed_dosages(str(imp))
            idx = {s: i for i, s in enumerate(samples_i)}
            wgs_table = scan_wgs_matching(str(wgs), imp_table, idx, len(samples_i))
        finally:
            if saved is None:
                os.environ.pop("GINC_JOB_C_PREFER_DS", None)
            else:
                os.environ["GINC_JOB_C_PREFER_DS"] = saved
        assert len(imp_table) == 1
        assert len(wgs_table) == 1
        key = next(iter(imp_table))
        assert key[0] == "19"
        assert key in wgs_table


def test_job_c_prefers_format_ds() -> None:
    from compare_imputed_gt_r2 import _record_key_and_dosages
    from patch_vcf_gt import apply_model_ds

    line = (
        "1\t10\t.\tA\tG\t.\tPASS\t.\tGT:DS\t"
        "0/0:0.4\t0/1:1.2\t1/1:1.7\n"
    )
    _, gt_only = _record_key_and_dosages(line, 3, prefer_ds=False)
    _, ds = _record_key_and_dosages(line, 3, prefer_ds=True)
    assert gt_only == [0.0, 1.0, 2.0]
    assert ds == [0.4, 1.2, 1.7]
    fields = ["0|1", "1"]
    assert apply_model_ds(fields, {"DS": 1}, "0.3", "0.4")
    assert fields[1] == "0.7"


def test_patch_writes_ds_even_when_gt_unchanged() -> None:
    """With dosage_qc_only=False: soft DS lands even when qc_mask skips GT."""
    import argparse
    from patch_vcf_gt import patch_vcf

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        samples = ["S1", "S2"]
        tmpl = base / "t.vcf"
        out = base / "o.vcf"
        _tiny_vcf(
            tmpl,
            samples,
            [
                ("1", "10", "A", "G", ["0|0:.", "1|1:."]),
            ],
        )
        # Rewrite FORMAT to GT:DS (helper defaults to GT only).
        text = tmpl.read_text(encoding="utf-8")
        text = text.replace("\tGT\t", "\tGT:DS\t")
        tmpl.write_text(text, encoding="utf-8")
        (base / "imp.hap").write_text("0 0 1 1\n", encoding="utf-8")
        (base / "imp.dose.hap").write_text("0.2 0.3 0.8 0.9\n", encoding="utf-8")
        (base / "leg").write_text(
            "id position a0 a1\ns1 10 A G\n", encoding="utf-8"
        )
        (base / "qc.hap").write_text("0 0 0 0\n", encoding="utf-8")
        args = argparse.Namespace(
            imputed_hap=str(base / "imp.hap"),
            legend=str(base / "leg"),
            template_vcf=str(tmpl),
            output_vcf=str(out),
            qc_mask=str(base / "qc.hap"),
            patch_qc=True,
            dosage_hap=str(base / "imp.dose.hap"),
            dosage_qc_only=False,
            dosage_blend=1.0,
            require_qc_mask=False,
        )
        patch_vcf(args)
        body = [
            ln
            for ln in out.read_text(encoding="utf-8").splitlines()
            if not ln.startswith("#")
        ]
        assert len(body) == 1
        cols = body[0].split("\t")
        assert cols[8] == "GT:DS"
        assert cols[9] == "0|0:0.5"
        assert cols[10] == "1|1:1.7"


def test_af_site_r2_respects_job_c_windows() -> None:
    """Smoke buffer flanks must not enter rare AF bins when core window set."""
    from baseline_af_site_r2 import run as af_run
    from baseline_window_site_r2 import chroms_match

    assert chroms_match("chr19", "19")
    assert chroms_match("19", "chr19")
    assert not chroms_match("chr19", "chr7")

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        samples = ["S1", "S2", "S3"]
        # Core site POS=50 (good DS); flank POS=5 (bad DS) — same rare AF.
        imp = base / "imp.vcf"
        wgs = base / "wgs.vcf"
        _tiny_vcf(
            wgs,
            samples,
            [
                ("19", "5", "A", "G", ["0/0", "0/1", "1/1"]),
                ("19", "50", "C", "T", ["0/0", "0/1", "1/1"]),
            ],
        )
        # Prefer DS: flank wrong, core exact. Contig bare "19"; window uses chr19.
        lines = [
            "##fileformat=VCFv4.2",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t"
            + "\t".join(samples),
            "19\t5\t.\tA\tG\t.\tPASS\t.\tGT:DS\t0/0:2\t0/1:0\t1/1:0",
            "19\t50\t.\tC\tT\t.\tPASS\t.\tGT:DS\t0/0:0\t0/1:1\t1/1:2",
        ]
        imp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        out_all = base / "all.tsv"
        out_core = base / "core.tsv"
        saved = os.environ.get("GINC_JOB_C_PREFER_DS")
        os.environ["GINC_JOB_C_PREFER_DS"] = "1"
        try:
            af_run(str(imp), str(wgs), out_all, [0.0, 0.5], min_n=2, windows=None)
            af_run(
                str(imp),
                str(wgs),
                out_core,
                [0.0, 0.5],
                min_n=2,
                windows=[("chr19", 40, 60)],
            )
        finally:
            if saved is None:
                os.environ.pop("GINC_JOB_C_PREFER_DS", None)
            else:
                os.environ["GINC_JOB_C_PREFER_DS"] = saved
        all_r2 = float(out_all.read_text(encoding="utf-8").splitlines()[1].split("\t")[3])
        core_r2 = float(
            out_core.read_text(encoding="utf-8").splitlines()[1].split("\t")[3]
        )
        assert core_r2 > 0.99
        assert all_r2 < core_r2


def _mean_r2(path: Path) -> float:
    lines = path.read_text(encoding="utf-8").strip().splitlines()[1:]
    vals = [float(row.split("\t")[1]) for row in lines]
    return sum(vals) / len(vals)


def main() -> int:
    test_wgs_from_chip()
    test_wgs_from_chip_drops_platform_token()
    test_wgs_from_chip_multi_token_density()
    test_beagle_same_dir_imputed()
    test_infer_data_root_beagle_layout()
    test_resolve_from_chip_and_beagle_glob()
    test_gt_dosage_r2_ginc_beats_beagle()
    test_job_c_matches_chr_prefix_vs_bare_contig()
    test_job_c_prefers_format_ds()
    test_patch_writes_ds_even_when_gt_unchanged()
    test_af_site_r2_respects_job_c_windows()
    print("OK test_mlm_job_c_paths")
    return 0


if __name__ == "__main__":
    sys.exit(main())
