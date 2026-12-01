"""Tests for Ideal softblend DR2/R² α gate + mismatch-gated no-R² fallback."""

from __future__ import annotations

import torch

from utils import (
    blend_refine_export,
    estimate_chip_panel_mismatch_l1,
    info_r2_is_usable,
)


def test_info_r2_is_usable():
    assert info_r2_is_usable(None) is False
    assert info_r2_is_usable(torch.tensor([])) is False
    # All NaN (IMPUTE-like empty INFO) → unusable
    assert info_r2_is_usable(torch.full((10,), float("nan"))) is False
    # Enough finite values
    r = torch.tensor([0.2, 0.8, float("nan"), 0.4])
    assert info_r2_is_usable(r, min_frac=0.01) is True
    assert info_r2_is_usable(r, min_frac=0.9) is False  # only 75% finite


def test_estimate_chip_panel_mismatch_l1():
    # N=4, D=3; sites 0–1 fully typed, site 2 untyped
    alleles = torch.tensor(
        [
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ]
    )
    M_chip = torch.tensor(
        [
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ]
    )
    # chip AF ≈ [0.5, 0.5]; panel [0.5, 0.4] → L1 mean 0.05 on typed
    panel = torch.tensor([0.5, 0.4, 0.2])
    m = estimate_chip_panel_mismatch_l1(alleles, M_chip, panel)
    assert m is not None and abs(m - 0.05) < 1e-6
    assert estimate_chip_panel_mismatch_l1(alleles, M_chip, None) is None


def test_blend_refine_export_site_blend():
    beagle = torch.zeros(2, 3)
    refine = torch.ones(2, 3)
    qc = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
    site = torch.tensor([0.1, 0.5, 0.9])  # only first two on Q
    out = blend_refine_export(
        beagle, refine, qc, blend=0.5, mode="replace", site_blend=site
    )
    # Q col0: α=0.1 → 0.1 Ideal
    assert abs(float(out[0, 0]) - 0.1) < 1e-6
    # Q col1: α=0.5 → 0.5
    assert abs(float(out[0, 1]) - 0.5) < 1e-6
    # outside Q unchanged
    assert abs(float(out[0, 2]) - 0.0) < 1e-6


if __name__ == "__main__":
    test_info_r2_is_usable()
    test_estimate_chip_panel_mismatch_l1()
    test_blend_refine_export_site_blend()
    print("OK")
