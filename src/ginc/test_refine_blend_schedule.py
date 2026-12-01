"""Unit tests for dual softblend α / Q policy (torch-free lean helpers)."""

from __future__ import annotations

import ast
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


def _load_schedule_helpers():
    """Extract schedule helpers without importing torch-heavy mlm_finetune."""
    src = Path(__file__).with_name("mlm_finetune.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    want = {
        "_env_or_param_float",
        "_env_or_param_flag",
        "resolve_export_phaser",
        "resolve_export_imputer",
        "is_weak_refine_phaser",
        "is_weak_refine_headroom",
        "should_expand_small_q_refine",
        "resolve_refine_export_blend_scheduled",
        "resolve_refine_export_blend_low_m_v21",
        "resolve_refine_alpha_mild",
        "resolve_refine_alpha_high_m",
        "resolve_flat_s_q_gate",
        "resolve_ultra_flat_s_q_gate",
        "resolve_refine_alpha_ultra_flat",
    }
    chunks = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in want:
            chunks.append(ast.get_source_segment(src, node))
    if len(chunks) != len(want):
        found = {
            n.name
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name in want
        }
        raise RuntimeError(f"missing helpers: {want - found}")
    ns: Dict[str, Any] = {
        "os": os,
        "Any": Any,
        "Dict": Dict,
        "Optional": Optional,
        "Tuple": Tuple,
    }
    exec("\n\n".join(chunks), ns)
    return ns


_H = _load_schedule_helpers()
is_weak_refine_phaser = _H["is_weak_refine_phaser"]
is_weak_refine_headroom = _H["is_weak_refine_headroom"]
resolve_export_phaser = _H["resolve_export_phaser"]
resolve_export_imputer = _H["resolve_export_imputer"]
should_expand_small_q_refine = _H["should_expand_small_q_refine"]
resolve_refine_export_blend_scheduled = _H["resolve_refine_export_blend_scheduled"]
resolve_refine_export_blend_low_m_v21 = _H["resolve_refine_export_blend_low_m_v21"]
resolve_refine_alpha_mild = _H["resolve_refine_alpha_mild"]
resolve_refine_alpha_high_m = _H["resolve_refine_alpha_high_m"]
resolve_flat_s_q_gate = _H["resolve_flat_s_q_gate"]
resolve_ultra_flat_s_q_gate = _H["resolve_ultra_flat_s_q_gate"]
resolve_refine_alpha_ultra_flat = _H["resolve_refine_alpha_ultra_flat"]
# Module alias in mlm_finetune.py (assignment, not a def).
resolve_high_m_flat_s_q_shrink = resolve_flat_s_q_gate


def _clear_schedule_env():
    for k in list(os.environ):
        if (
            k.startswith("GINC_REFINE_BLEND_")
            or k.startswith("GINC_REFINE_Q_")
            or k.startswith("GINC_REFINE_FLAT_S_")
            or k.startswith("GINC_REFINE_ULTRA_FLAT_")
            or k.startswith("GINC_REFINE_SITE_CHANGE_")
            or k in ("GINC_EXPORT_PHASER", "GINC_EXPORT_IMPUTER")
        ):
            os.environ.pop(k, None)


def test_schedule_off_uses_fallback():
    _clear_schedule_env()
    os.environ["GINC_REFINE_BLEND_SCHEDULE"] = "0"
    a, tag = resolve_refine_export_blend_scheduled(
        q_frac=0.05,
        mean_tool_suspicion=0.0,
        phaser="eagle",
        ginc_params={},
        fallback_blend=0.5,
    )
    assert tag == "fixed"
    assert abs(a - 0.5) < 1e-9


def test_schedule_q_bands_same_for_eagle():
    """Eagle/SHAPEIT use the same Q→α bands as Beagle (no forced mild α)."""
    _clear_schedule_env()
    a, tag = resolve_refine_export_blend_scheduled(
        q_frac=0.24,
        mean_tool_suspicion=0.11,
        phaser="eagle",
        ginc_params={},
        fallback_blend=0.5,
    )
    assert "q≥0.2" in tag
    assert "phaser=" not in tag
    assert abs(a - 0.50) < 1e-9


def test_eagle_small_q_uses_alpha_low():
    _clear_schedule_env()
    os.environ["GINC_REFINE_BLEND_SCHEDULE"] = "1"
    a, tag = resolve_refine_export_blend_scheduled(
        q_frac=0.05,
        mean_tool_suspicion=0.0,
        phaser="eagle",
        ginc_params={},
        fallback_blend=0.5,
    )
    assert "q<0.1" in tag
    assert abs(a - 0.12) < 1e-9


def test_low_m_q_pre_pins_alpha_low_despite_post_expand():
    """Pre-expand Q<10% → α=0.12 even when expand raised post-Q (Beagle×SHAPEIT)."""
    _clear_schedule_env()
    os.environ["GINC_REFINE_BLEND_SCHEDULE"] = "1"
    a, tag = resolve_refine_export_blend_low_m_v21(
        q_frac_post=0.256,
        q_frac_pre=0.073,
        mean_tool_suspicion=0.07,
        phaser="shapeit",
        ginc_params={},
        fallback_blend=0.5,
    )
    assert "q_pre<0.1" in tag
    assert abs(a - 0.12) < 1e-9
    a2, tag2 = resolve_refine_export_blend_low_m_v21(
        q_frac_post=0.256,
        q_frac_pre=0.239,
        mean_tool_suspicion=0.24,
        phaser="beagle",
        ginc_params={},
        fallback_blend=0.5,
    )
    assert abs(a2 - 0.50) < 1e-9
    assert "q≥0.2" in tag2


def test_shapeit_mid_q_uses_alpha_mid():
    _clear_schedule_env()
    os.environ["GINC_REFINE_BLEND_SCHEDULE"] = "1"
    a, tag = resolve_refine_export_blend_scheduled(
        q_frac=0.15,
        mean_tool_suspicion=0.07,
        phaser="shapeit",
        ginc_params={},
        fallback_blend=0.5,
    )
    assert "q∈[0.1,0.2)" in tag
    assert abs(a - 0.25) < 1e-9


def test_q_band_ignores_flat_global_s():
    """Q-band alone does not temper α; flat mean_s_Q is handled upstream."""
    _clear_schedule_env()
    os.environ["GINC_REFINE_BLEND_SCHEDULE"] = "1"
    a, tag = resolve_refine_export_blend_scheduled(
        q_frac=0.223,
        mean_tool_suspicion=0.04,
        phaser="beagle",
        ginc_params={},
        fallback_blend=0.5,
    )
    assert abs(a - 0.50) < 1e-9
    assert "q≥0.2" in tag
    assert "s≤" not in tag


def test_alpha_mild_default_matches_alpha_low():
    _clear_schedule_env()
    assert abs(resolve_refine_alpha_mild({}) - 0.12) < 1e-9
    os.environ["GINC_REFINE_BLEND_ALPHA_MILD"] = "0.15"
    assert abs(resolve_refine_alpha_mild({}) - 0.15) < 1e-9


def test_alpha_high_m_default_and_override():
    """high-M + mean_s_Q≥target uses ALPHA_HIGH_M (default 0.9)."""
    _clear_schedule_env()
    assert abs(resolve_refine_alpha_high_m({}) - 0.9) < 1e-9
    os.environ["GINC_REFINE_BLEND_ALPHA_HIGH_M"] = "0.6"
    assert abs(resolve_refine_alpha_high_m({}) - 0.6) < 1e-9
    os.environ["GINC_REFINE_BLEND_ALPHA_HIGH_M"] = "0.9"
    assert abs(resolve_refine_alpha_high_m({}) - 0.9) < 1e-9


def test_v21_q_band_high_frac_matches_low_m_informative():
    """Informative high-M should share the same Q-band α as low-M v2.1."""
    _clear_schedule_env()
    os.environ["GINC_REFINE_BLEND_SCHEDULE"] = "1"
    a, tag = resolve_refine_export_blend_scheduled(
        q_frac=0.239,
        mean_tool_suspicion=0.42,
        phaser="beagle",
        ginc_params={},
        fallback_blend=0.5,
    )
    assert abs(a - 0.50) < 1e-9
    assert "q≥0.2" in tag


def test_expand_when_q_below_12pct_any_tool():
    """Enlarge gate is q-only (no imputer/phaser allow-list)."""
    _clear_schedule_env()
    assert should_expand_small_q_refine(q_frac=0.059, ginc_params={})
    assert should_expand_small_q_refine(
        q_frac=0.072, ginc_params={}, phaser="shapeit", imputer="impute5"
    )
    assert should_expand_small_q_refine(
        q_frac=0.0, ginc_params={}, phaser="beagle", imputer="impute"
    )
    assert should_expand_small_q_refine(
        q_frac=0.05, ginc_params={}, phaser="beagle", imputer="beagle"
    )
    # Minimac also expands when q is tiny (paper A/B never had Minimac q<0.12).
    assert should_expand_small_q_refine(
        q_frac=0.059, ginc_params={}, phaser="eagle", imputer="minimac"
    )


def test_expand_skips_large_q():
    _clear_schedule_env()
    assert not should_expand_small_q_refine(q_frac=0.12, ginc_params={})
    assert not should_expand_small_q_refine(q_frac=0.24, ginc_params={})
    assert not should_expand_small_q_refine(
        q_frac=0.24, ginc_params={}, phaser="eagle", imputer="beagle"
    )


def test_imputer_phaser_from_path():
    _clear_schedule_env()
    gp = {"data_path": "../data/HGDP/impute/eagle/"}
    assert resolve_export_imputer(gp) == "impute"
    assert resolve_export_phaser(gp) == "eagle"
    assert resolve_export_imputer({"data_path": "../data/HGDP/minimac/shapeit/"}) == "minimac"


def test_minimac_beagle_keeps_high_alpha_when_s_informative():
    _clear_schedule_env()
    os.environ["GINC_REFINE_BLEND_SCHEDULE"] = "1"
    a, tag = resolve_refine_export_blend_scheduled(
        q_frac=0.266,
        mean_tool_suspicion=0.38,
        phaser="beagle",
        ginc_params={},
        fallback_blend=0.15,
    )
    assert "q≥0.2" in tag
    assert abs(a - 0.50) < 1e-9


def test_ultra_flat_s_q_gate_low_m_only():
    """mean_s_elig < 0.01 arms AF0-only path; high-M and empty elig skip."""
    _clear_schedule_env()
    on, thr = resolve_ultra_flat_s_q_gate(
        mean_s_eligible=0.005, n_eligible=500, ginc_params={}, high_m_gasp=False
    )
    assert on is True
    assert abs(thr - 0.01) < 1e-9
    assert abs(resolve_refine_alpha_ultra_flat({}) - 0.7) < 1e-9
    os.environ["GINC_REFINE_BLEND_ALPHA_ULTRA_FLAT"] = "0.65"
    assert abs(resolve_refine_alpha_ultra_flat({}) - 0.65) < 1e-9
    off_hi, _ = resolve_ultra_flat_s_q_gate(
        mean_s_eligible=0.0, n_eligible=500, ginc_params={}, high_m_gasp=True
    )
    assert off_hi is False
    off_border, _ = resolve_ultra_flat_s_q_gate(
        mean_s_eligible=0.02, n_eligible=500, ginc_params={}, high_m_gasp=False
    )
    assert off_border is False
    off_empty, _ = resolve_ultra_flat_s_q_gate(
        mean_s_eligible=0.0, n_eligible=0, ginc_params={}, high_m_gasp=False
    )
    assert off_empty is False
    # q_pre<10% applies only when ultra gate is off.
    _clear_schedule_env()
    os.environ["GINC_REFINE_BLEND_SCHEDULE"] = "1"
    a, tag = resolve_refine_export_blend_low_m_v21(
        q_frac_post=0.25,
        q_frac_pre=0.07,
        mean_tool_suspicion=0.05,
        phaser="eagle",
        ginc_params={},
        fallback_blend=0.5,
    )
    assert "q_pre<0.1" in tag
    assert abs(a - 0.12) < 1e-9


def test_flat_s_q_gate_by_mean_s_on_q():
    """Arm AF0∪mild when mean_s_Q < 0.9 (both M)."""
    _clear_schedule_env()
    on, stgt = resolve_flat_s_q_gate(
        mean_s_on_q=0.054, n_q=1000, ginc_params={}
    )
    assert on is True
    assert abs(stgt - 0.9) < 1e-9
    # Alias kept for older call sites.
    on_alias, _ = resolve_high_m_flat_s_q_shrink(
        mean_s_on_q=0.054, n_q=1000, ginc_params={}
    )
    assert on_alias is True
    off, _ = resolve_flat_s_q_gate(
        mean_s_on_q=0.93, n_q=1000, ginc_params={}
    )
    assert off is False
    off_empty, _ = resolve_flat_s_q_gate(
        mean_s_on_q=0.0, n_q=0, ginc_params={}
    )
    assert off_empty is False
    on_peak_elig, _ = resolve_flat_s_q_gate(
        mean_s_on_q=0.70,
        n_q=500,
        mean_s_eligible=0.42,
        high_m_gasp=False,
        ginc_params={},
    )
    assert on_peak_elig is True


if __name__ == "__main__":
    test_schedule_off_uses_fallback()
    test_schedule_q_bands_same_for_eagle()
    test_eagle_small_q_uses_alpha_low()
    test_low_m_q_pre_pins_alpha_low_despite_post_expand()
    test_shapeit_mid_q_uses_alpha_mid()
    test_q_band_ignores_flat_global_s()
    test_alpha_mild_default_matches_alpha_low()
    test_alpha_high_m_default_and_override()
    test_v21_q_band_high_frac_matches_low_m_informative()
    test_expand_when_q_below_12pct_any_tool()
    test_expand_skips_large_q()
    test_imputer_phaser_from_path()
    test_minimac_beagle_keeps_high_alpha_when_s_informative()
    test_ultra_flat_s_q_gate_low_m_only()
    test_flat_s_q_gate_by_mean_s_on_q()
    print("ok")
