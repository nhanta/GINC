"""Unit tests for field-priority sample suspicion (AP → HDS → DS → GP)."""

from __future__ import annotations

import numpy as np

from impute_confidence import (
    detect_impute_profile,
    merge_tool_suspicion,
    resolve_sample_suspicion_source,
    suspicion_from_info_r2,
    _build_query_expr,
)


def test_resolve_priority_ap_beats_ds_gp():
    assert (
        resolve_sample_suspicion_source(
            has_ap=True, has_hds=False, has_ds=True, has_gp=True
        )
        == "AP1/AP2"
    )


def test_resolve_priority_hds_before_ds_gp():
    assert (
        resolve_sample_suspicion_source(
            has_ap=False, has_hds=True, has_ds=True, has_gp=True
        )
        == "HDS"
    )


def test_resolve_priority_impute5_ds_before_gp():
    # IMPUTE5 typical: DS+GP, no AP/HDS → must use DS (not peaked GP).
    assert (
        resolve_sample_suspicion_source(
            has_ap=False, has_hds=False, has_ds=True, has_gp=True
        )
        == "DS"
    )


def test_resolve_priority_gp_fallback():
    assert (
        resolve_sample_suspicion_source(
            has_ap=False, has_hds=False, has_ds=False, has_gp=True
        )
        == "GP"
    )


def test_resolve_empty():
    assert (
        resolve_sample_suspicion_source(
            has_ap=False, has_hds=False, has_ds=False, has_gp=False
        )
        == ""
    )


def test_build_query_ds():
    expr, sources = _build_query_expr("DS", [])
    assert "%DS" in expr
    assert sources == ["DS"]


def test_detect_impute5_override_impute_with_ds_gp():
    fmt = {"GT", "DS", "GP"}
    info = {"INFO", "AF"}
    assert detect_impute_profile(fmt, info, override="impute") == "minimac"
    assert detect_impute_profile(fmt, info, override="auto") == "minimac"


def test_detect_beagle_with_ap():
    fmt = {"GT", "DS", "GP", "AP1", "AP2"}
    info = {"DR2"}
    assert detect_impute_profile(fmt, info, override="auto") == "beagle"
    assert (
        resolve_sample_suspicion_source(True, False, True, True) == "AP1/AP2"
    )


def test_merge_all_nan_info_r2_keeps_ds():
    """IMPUTE: all-NaN INFO R² must not poison flat DS (historical +0.57 Q)."""
    n_var, n_hap = 5, 4
    ds = np.full((n_var, n_hap), 0.024, dtype=np.float32)
    nan_r2 = np.full(n_var, np.nan, dtype=np.float32)
    out = merge_tool_suspicion(ds, nan_r2, n_hap)
    assert out is not None
    assert np.isfinite(out).all()
    assert abs(float(out.mean()) - 0.024) < 1e-6


def test_merge_finite_info_r2_raises_ds():
    n_var, n_hap = 4, 2
    ds = np.zeros((n_var, n_hap), dtype=np.float32)
    # suspicion 1-R² already (or raw passed through merge as sus vector)
    sus = np.array([0.8, np.nan, 0.1, 0.0], dtype=np.float32)
    out = merge_tool_suspicion(ds, sus, n_hap)
    assert out is not None
    assert abs(float(out[0, 0]) - 0.8) < 1e-6
    assert abs(float(out[1, 0]) - 0.0) < 1e-6  # NaN locus untouched
    assert abs(float(out[2, 0]) - 0.1) < 1e-6


def test_suspicion_from_info_r2_preserves_nan():
    r2 = np.array([0.9, np.nan, 0.0], dtype=np.float32)
    sus = suspicion_from_info_r2(r2)
    assert abs(float(sus[0]) - 0.1) < 1e-6
    assert np.isnan(sus[1])
    assert abs(float(sus[2]) - 1.0) < 1e-6


if __name__ == "__main__":
    test_resolve_priority_ap_beats_ds_gp()
    test_resolve_priority_hds_before_ds_gp()
    test_resolve_priority_impute5_ds_before_gp()
    test_resolve_priority_gp_fallback()
    test_resolve_empty()
    test_build_query_ds()
    test_detect_impute5_override_impute_with_ds_gp()
    test_detect_beagle_with_ap()
    test_merge_all_nan_info_r2_keeps_ds()
    test_merge_finite_info_r2_raises_ds()
    test_suspicion_from_info_r2_preserves_nan()
    print("OK")
