"""Unit: offline hap reblend matches direct blend_refine_export at α_dst."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch

from reblend_export_hap import parse_hap_row, reblend_export_hap, reblend_hap_arrays
from utils import blend_refine_export


def _write_hap(path: Path, arr: np.ndarray) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in arr:
            f.write(" ".join(str(int(v)) if v in (0, 1) else f"{float(v):.15g}" for v in row) + "\n")


def _write_dose(path: Path, arr: np.ndarray) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in arr:
            f.write(" ".join(f"{float(v):.15g}" for v in row) + "\n")


def test_reblend_hap_arrays_matches_blend_refine_export() -> None:
    rng = np.random.default_rng(42)
    n_loci, n_hap = 8, 6
    beagle = rng.integers(0, 2, size=(n_loci, n_hap)).astype(np.float64)
    refine = rng.random(size=(n_loci, n_hap))
    qc = (rng.random(size=(n_loci, n_hap)) > 0.55).astype(np.float64)

    b_t = torch.tensor(beagle)
    r_t = torch.tensor(refine)
    q_t = torch.tensor(qc)
    alpha_src = 0.5
    alpha_dst = 0.15

    src_dose = blend_refine_export(b_t, r_t, q_t, blend=alpha_src, mode="replace").numpy()
    src_hap = np.clip(np.rint(src_dose), 0, 1).astype(np.int64)
    expected_dose = blend_refine_export(
        b_t, r_t, q_t, blend=alpha_dst, mode="replace"
    ).numpy()
    expected_hap = np.clip(np.rint(expected_dose), 0, 1).astype(np.int64)

    got_hap, got_dose = reblend_hap_arrays(
        beagle, src_hap, src_dose, qc, alpha_src=alpha_src, alpha_dst=alpha_dst
    )
    np.testing.assert_allclose(got_dose, expected_dose, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(got_hap, expected_hap)
    print("OK test_reblend_hap_arrays_matches_blend_refine_export")


def test_reblend_export_hap_file_roundtrip() -> None:
    rng = np.random.default_rng(7)
    n_loci, n_hap = 5, 4
    beagle = rng.integers(0, 2, size=(n_loci, n_hap)).astype(np.float64)
    refine = rng.random(size=(n_loci, n_hap))
    qc = (rng.random(size=(n_loci, n_hap)) > 0.4).astype(np.float64)
    b_t = torch.tensor(beagle)
    r_t = torch.tensor(refine)
    q_t = torch.tensor(qc)

    alpha_src = 0.5
    alpha_dst = 0.15
    src_dose = blend_refine_export(b_t, r_t, q_t, blend=alpha_src, mode="replace").numpy()
    src_hap = np.clip(np.rint(src_dose), 0, 1).astype(np.int64)
    expected_dose = blend_refine_export(
        b_t, r_t, q_t, blend=alpha_dst, mode="replace"
    ).numpy()
    expected_hap = np.clip(np.rint(expected_dose), 0, 1).astype(np.int64)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        beagle_p = root / "beagle.hap"
        src_hap_p = root / "src.hap"
        src_dose_p = root / "src.dose.hap"
        qc_p = root / "qc.hap"
        out_hap_p = root / "out.hap"
        out_dose_p = root / "out.dose.hap"
        _write_hap(beagle_p, beagle)
        _write_hap(src_hap_p, src_hap)
        _write_dose(src_dose_p, src_dose)
        _write_hap(qc_p, qc)

        reblend_export_hap(
            str(beagle_p),
            str(src_hap_p),
            str(src_dose_p),
            str(qc_p),
            str(out_hap_p),
            str(out_dose_p),
            alpha_src=alpha_src,
            alpha_dst=alpha_dst,
            output_qc_mask=str(root / "out.qc.hap"),
        )

        got_hap = np.vstack([parse_hap_row(l) for l in out_hap_p.read_text().splitlines()])
        got_dose = np.vstack([parse_hap_row(l) for l in out_dose_p.read_text().splitlines()])
        np.testing.assert_allclose(got_dose, expected_dose, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(got_hap, expected_hap)
    print("OK test_reblend_export_hap_file_roundtrip")


def test_off_q_unchanged() -> None:
    beagle = np.array([[0.0, 1.0, 0.0, 1.0]])
    src_hap = np.array([[0, 1, 0, 1]])
    src_dose = np.array([[0.0, 1.0, 0.0, 1.0]])
    qc = np.array([[0.0, 0.0, 0.0, 0.0]])
    hap, dose = reblend_hap_arrays(
        beagle, src_hap, src_dose, qc, alpha_src=0.5, alpha_dst=0.15
    )
    np.testing.assert_array_equal(hap, src_hap)
    np.testing.assert_allclose(dose, src_dose)
    print("OK test_off_q_unchanged")


if __name__ == "__main__":
    test_reblend_hap_arrays_matches_blend_refine_export()
    test_reblend_export_hap_file_roundtrip()
    test_off_q_unchanged()
    print("all reblend_export_hap tests passed")
