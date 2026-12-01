"""Unit tests for Ideal-Impute LS γ decode + PBWT cover policy."""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ls_gamma_decode import (
    append_rare_carrier_hmm_states,
    chip_hmm_site_index,
    chip_ls_log_emission,
    collapse_delta_to_sites,
    interpolate_gamma_along_map,
    is_ls_gamma_eval_mode,
    ls_gamma_impute_alleles,
    merge_chip_and_mlm_log_emission,
    pin_observed_chip_alleles,
    resolve_ls_decode_params,
)
from pbwt_cover import estimate_p_cover, resolve_k_per_block


def test_is_ls_gamma_eval_mode():
    assert is_ls_gamma_eval_mode("ls_gamma")
    assert is_ls_gamma_eval_mode("ideal_impute")
    assert not is_ls_gamma_eval_mode("piecewise_chip")


def test_auto_ls_eval_batch_cpu_and_bytes():
    from ls_gamma_decode import auto_ls_eval_batch, ls_fb_bytes_per_hap

    assert ls_fb_bytes_per_hap(192, 5000) == 192 * 5000 * 48
    dev = torch.device("cpu")
    assert auto_ls_eval_batch(100, 192, 5000, dev) == 32
    assert auto_ls_eval_batch(10, 192, 5000, dev) == 10
    saved = os.environ.get("GINC_LS_FB_BATCH")
    try:
        os.environ["GINC_LS_FB_BATCH"] = "4"
        assert auto_ls_eval_batch(100, 192, 5000, dev) == 4
    finally:
        if saved is None:
            os.environ.pop("GINC_LS_FB_BATCH", None)
        else:
            os.environ["GINC_LS_FB_BATCH"] = saved


def test_merge_mlm_emission_gap_only():
    """Coupling removed: merge is identity on chip log-e."""
    R = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]])
    obs = torch.tensor([[0.0, 1.0]])
    M = torch.tensor([[1.0, 0.0]])
    chip = chip_ls_log_emission(R, obs, M, emit_eps=0.01)
    mlm = torch.zeros_like(chip)
    mlm[0, 0, 1] = 5.0
    mlm[0, 1, 1] = -5.0
    merged = merge_chip_and_mlm_log_emission(chip, mlm, M, mlm_scale=1.0, gap_only=True)
    assert torch.allclose(merged, chip)


def test_merge_mlm_emission_rare_scale_zero():
    """Coupling removed: rare_scale args are ignored."""
    chip = torch.zeros((1, 2, 3))
    mlm = torch.ones((1, 2, 3))
    M = torch.zeros((1, 3))
    maf = torch.tensor([0.4, 0.005, 0.4])
    merged = merge_chip_and_mlm_log_emission(
        chip,
        mlm,
        M,
        mlm_scale=1.0,
        gap_only=True,
        site_maf=maf,
        rare_maf_max=0.01,
        rare_scale=0.0,
    )
    assert torch.allclose(merged, chip)


def test_merge_mlm_emission_rare_covered_only():
    """Coupling removed: covered-only MLM emit is a no-op."""
    chip = torch.zeros((2, 2, 3))
    mlm = torch.ones((2, 2, 3)) * 3.0
    M = torch.zeros((2, 3))
    maf = torch.tensor([0.4, 0.005, 0.4])
    R = torch.tensor(
        [
            [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    from ls_gamma_decode import merge_chip_and_mlm_log_emission

    merged = merge_chip_and_mlm_log_emission(
        chip,
        mlm,
        M,
        mlm_scale=1.0,
        gap_only=True,
        site_maf=maf,
        rare_maf_max=0.01,
        rare_scale=1.0,
        R=R,
        rare_covered_only=True,
    )
    assert torch.allclose(merged, chip)


def test_i4_rare_scale_python_default_zero():
    """Ideal I4: RARE_SCALE config default 0 when env/params unset."""
    saved = os.environ.pop("GINC_LS_MLM_EMIT_RARE_SCALE", None)
    try:
        p = resolve_ls_decode_params({})
        assert abs(float(p["ls_mlm_emit_rare_scale"])) < 1e-15
        assert p["ls_mlm_emit_rare_covered_only"] is False
        assert abs(float(p["ls_mlm_emit_scale"])) < 1e-15
    finally:
        if saved is not None:
            os.environ["GINC_LS_MLM_EMIT_RARE_SCALE"] = saved


def test_chip_emission_flat_off_chip():
    """I6: chip Bernoulli on typed sites; off-chip columns stay flat (0)."""
    R = torch.tensor([[[0.0, 1.0, 0.0], [1.0, 1.0, 1.0]]])  # B=1,K=2,D=3
    obs = torch.tensor([[0.0, 1.0, 0.0]])
    M = torch.tensor([[1.0, 0.0, 1.0]])  # middle off-chip
    log_e = chip_ls_log_emission(R, obs, M, emit_eps=0.01)
    assert log_e.shape == (1, 2, 3)
    assert torch.allclose(log_e[0, :, 1], torch.zeros(2))
    # locus 0: donor0 match, donor1 mismatch
    assert log_e[0, 0, 0] > log_e[0, 1, 0]
    # typed mismatch still finite (ε), not flat
    assert float(log_e[0, 1, 0].item()) < 0.0


def test_i6_interp_default_bridge():
    p = resolve_ls_decode_params({})
    assert p["ls_chip_hmm_interp"] == "bridge"
    assert p["ls_decode_mode"] == "soft"
    test_chip_emission_flat_off_chip()


def test_ls_gamma_copies_donor_across_gap():
    # Two donors; chip pins donor 0 on flanks; gap should follow donor 0.
    R = torch.tensor(
        [
            [
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0, 1.0, 1.0],
            ]
        ],
        dtype=torch.float32,
    )
    obs = torch.tensor([[0.0, 0.5, 0.5, 0.5, 0.0]], dtype=torch.float32)
    M = torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
    # Tight LD intervals (cM) so stay≈1 under DEFAULT_NE (see HMM stay formula).
    delta = torch.full((4,), 1e-6, dtype=torch.float32)
    hat = ls_gamma_impute_alleles(
        R, obs, M, delta, ginc_params={"ls_emit_eps": 1e-4, "ls_map_scale": 1.0}
    )
    assert hat.shape == (1, 5)
    # Soft alleles in the gap should be near 0 (donor 0)
    assert float(hat[0, 2].item()) < 0.25


def test_effective_recomb_rate_cm_to_morgan():
    from ls_gamma_decode import effective_recomb_rate

    delta = torch.tensor([0.01], dtype=torch.float32)
    r = effective_recomb_rate(delta, 10000.0, 1.0, 10000.0, cm_per_morgan=100.0)
    assert abs(float(r.item()) - 1e-4) < 1e-8
    raw = effective_recomb_rate(delta, 10000.0, 1.0, 10000.0, cm_per_morgan=1.0)
    assert abs(float(raw.item()) - 0.01) < 1e-6


def test_ls_gamma_realistic_cm_gap_needs_morgan():
    """Typical WGS ΔcM (~0.002) must still copy the chip donor after unit fix."""
    k, d = 8, 5
    r = torch.zeros((1, k, d), dtype=torch.float32)
    r[0, k // 2 :, :] = 1.0
    obs = torch.zeros((1, d), dtype=torch.float32)
    mask = torch.zeros((1, d), dtype=torch.float32)
    mask[0, 0] = 1.0
    mask[0, -1] = 1.0
    delta = torch.full((d - 1,), 0.002, dtype=torch.float32)
    gp = {"ls_emit_eps": 1e-4, "ls_map_scale": 1.0, "ls_decode_mode": "soft", "ls_chip_hmm": False}
    hat = ls_gamma_impute_alleles(
        r, obs, mask, delta, ginc_params=dict(gp, ls_cm_per_morgan=100.0)
    )
    mixed = ls_gamma_impute_alleles(
        r, obs, mask, delta, ginc_params=dict(gp, ls_cm_per_morgan=1.0)
    )
    assert float(hat[0, 2].item()) < 0.25
    assert float(mixed[0, 2].item()) > 0.35


def test_collapse_delta_to_sites_sums_intervals():
    delta = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float32)
    idx = torch.tensor([0, 2, 4])
    got = collapse_delta_to_sites(delta, idx)
    assert torch.allclose(got, torch.tensor([0.3, 0.7]))


def test_interpolate_gamma_linear_and_nearest():
    # C=2 chip at 0 and 4; γ left=e0, right=e1.
    g = torch.zeros((1, 2, 2), dtype=torch.float32)
    g[0, 0, 0] = 1.0
    g[0, 1, 1] = 1.0
    idx = torch.tensor([0, 4])
    delta = torch.ones(4, dtype=torch.float32)
    lin = interpolate_gamma_along_map(g, idx, 5, delta, mode="linear")
    assert torch.allclose(lin[0, 0], torch.tensor([1.0, 0.0]))
    assert torch.allclose(lin[0, 4], torch.tensor([0.0, 1.0]))
    assert abs(float(lin[0, 2, 1].item()) - 0.5) < 1e-5
    near = interpolate_gamma_along_map(g, idx, 5, delta, mode="nearest")
    assert float(near[0, 1, 0].item()) > 0.9
    assert float(near[0, 3, 1].item()) > 0.9


def test_bridge_gap_emit_lifts_rare_carrier_mid_gap():
    """CHIP_HMM bridge must honor full-D rare gap emit (not chip-collapsed no-op)."""
    from ls_gamma_decode import bridge_gamma_along_map
    import HMM as HMM_mod

    b, c, k, d = 1, 2, 2, 5
    log_a = torch.full((b, c, k), -20.0)
    log_b = torch.full((b, c, k), -20.0)
    log_a[:, :, 0] = 0.0
    log_b[:, :, 0] = 0.0
    log_e = torch.zeros((b, k, c))
    log_e[:, 0, :] = 0.0
    idx = torch.tensor([0, 4])
    delta = torch.full((4,), 40.0)
    # State1 carries rare mid-gap; boost only that state at site 2.
    gap = torch.zeros((b, k, d))
    gap[:, 1, 2] = 5.0
    g0 = bridge_gamma_along_map(
        log_a,
        log_b,
        log_e,
        idx,
        d,
        delta,
        n_e=10000.0,
        map_scale=1.0,
        default_ne=float(HMM_mod.DEFAULT_NE),
        cm_per_morgan=100.0,
    )
    g1 = bridge_gamma_along_map(
        log_a,
        log_b,
        log_e,
        idx,
        d,
        delta,
        n_e=10000.0,
        map_scale=1.0,
        default_ne=float(HMM_mod.DEFAULT_NE),
        cm_per_morgan=100.0,
        log_e_gap=gap,
    )
    assert float(g1[0, 2, 1].item()) > float(g0[0, 2, 1].item()) + 0.1


def test_bridge_gamma_allows_jump_mass_mid_gap():
    """High-r gap: linear keeps rare-carrier γ~0; LS bridge redistributes mid-site."""
    from ls_gamma_decode import bridge_gamma_along_map, interpolate_gamma_along_map
    from utils import posterior_log_gamma
    import HMM as HMM_mod

    # Chip at 0 and 4. State0 dominates both chips; state2 (rare) ~0 at anchors.
    # Large ΔcM → jump allows mid-gap mass on state2 via flat-emit bridge.
    b, c, k, d = 1, 2, 3, 5
    log_a = torch.full((b, c, k), -20.0)
    log_b = torch.full((b, c, k), -20.0)
    log_a[:, :, 0] = 0.0
    log_b[:, :, 0] = 0.0
    # Tiny mass on state2 at chips (near-zero γ after softmax)
    log_a[:, :, 2] = -8.0
    log_b[:, :, 2] = -8.0
    log_e = torch.zeros((b, k, c))
    log_e[:, 0, :] = 0.0
    log_e[:, 2, :] = -8.0
    idx = torch.tensor([0, 4])
    # Huge genetic distance between chips (low-LD / MHC-like).
    delta = torch.tensor([50.0, 50.0, 50.0, 50.0])
    g_lin = interpolate_gamma_along_map(
        posterior_log_gamma(log_a, log_b).exp(),
        idx,
        d,
        delta,
        mode="linear",
    )
    g_br = bridge_gamma_along_map(
        log_a,
        log_b,
        log_e,
        idx,
        d,
        delta,
        n_e=10000.0,
        map_scale=1.0,
        default_ne=float(HMM_mod.DEFAULT_NE),
        cm_per_morgan=100.0,
    )
    assert float(g_lin[0, 2, 2].item()) < 0.02
    assert float(g_br[0, 2, 2].item()) > float(g_lin[0, 2, 2].item()) + 0.05
    # Chip anchors stay near state0 for both.
    assert float(g_br[0, 0, 0].item()) > 0.9
    assert float(g_br[0, 4, 0].item()) > 0.9


def test_bridge_gamma_prefix_diffuses_before_first_chip():
    """Prefix must LS-bridge, not copy first-chip γ (chunk/window edge rares)."""
    from ls_gamma_decode import bridge_gamma_along_map
    from utils import posterior_log_gamma
    import HMM as HMM_mod

    # Single chip at site 4; state0 dominates chip; large map before chip.
    b, c, k, d = 1, 1, 3, 5
    log_a = torch.full((b, c, k), -20.0)
    log_b = torch.full((b, c, k), -20.0)
    log_a[:, :, 0] = 0.0
    log_b[:, :, 0] = 0.0
    log_e = torch.zeros((b, k, c))
    log_e[:, 0, :] = 0.0
    idx = torch.tensor([4])
    delta = torch.full((4,), 80.0)
    g_copy = posterior_log_gamma(log_a, log_b).exp()[:, :1, :].expand(b, d, k)
    g_br = bridge_gamma_along_map(
        log_a,
        log_b,
        log_e,
        idx,
        d,
        delta,
        n_e=10000.0,
        map_scale=1.0,
        default_ne=float(HMM_mod.DEFAULT_NE),
        cm_per_morgan=100.0,
    )
    # Copied chip γ keeps state0≈1 everywhere; bridge diffuses before chip.
    assert float(g_copy[0, 1, 0].item()) > 0.99
    assert float(g_br[0, 1, 0].item()) < float(g_copy[0, 1, 0].item()) - 0.05
    assert float(g_br[0, 4, 0].item()) > 0.9


def test_weighted_agree_tensor_centers_keep_batch_dim():
    """B=1 ultra batch must stay (1,N,H); else uncov IndexError on Alliance."""
    from ls_gamma_decode import weighted_chip_panel_agree

    n, d, h = 3, 8, 4
    obs = torch.zeros(n, d)
    obs[:, 0] = 1.0
    chip = torch.zeros(n, d)
    chip[:, 0] = 1.0
    chip[:, 7] = 1.0
    ref = torch.zeros(h, d)
    ref[0, 0] = 1.0
    ref[1, 7] = 1.0
    maf = torch.full((d,), 0.2)
    js = torch.tensor([3])  # single center
    out = weighted_chip_panel_agree(obs, chip, ref, maf, 0, d, js, 1.0, 1.0)
    assert tuple(out.shape) == (1, n, h)
    out2 = weighted_chip_panel_agree(
        obs, chip, ref, maf, 0, d, torch.tensor([2, 5]), 1.0, 1.0
    )
    assert tuple(out2.shape) == (2, n, h)


def test_chip_hmm_bridge_default_lifts_rare_in_recomb_gap():
    """Ideal CHIP_HMM_INTERP=bridge: rare donor can get γ mid-gap under high r."""
    # donor0 uniquely matches both chips; donor1 mismatches chips but carries
    # mid-gap ALT. Linear γ mix keeps mid~0; bridge can jump under huge ΔcM.
    R = torch.tensor(
        [
            [
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 1.0, 0.0, 1.0],
            ]
        ],
        dtype=torch.float32,
    )
    obs = torch.tensor([[0.0, 0.5, 0.5, 0.5, 0.0]], dtype=torch.float32)
    M = torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
    delta = torch.full((4,), 80.0, dtype=torch.float32)
    base = {
        "ls_emit_eps": 1e-4,
        "ls_map_scale": 1.0,
        "ls_decode_mode": "soft",
        "ls_mlm_emit_scale": 0.0,
        "ls_chip_hmm": True,
        "ls_cm_per_morgan": 100.0,
        "ls_rare_uncov_fill": False,
        "ls_rare_mmse": False,
    }
    hat_lin = ls_gamma_impute_alleles(
        R, obs, M, delta, ginc_params=dict(base, ls_chip_hmm_interp="linear")
    )
    hat_br = ls_gamma_impute_alleles(
        R, obs, M, delta, ginc_params=dict(base, ls_chip_hmm_interp="bridge")
    )
    assert float(hat_lin[0, 2].item()) < 0.15
    assert float(hat_br[0, 2].item()) > float(hat_lin[0, 2].item())


def test_chip_hmm_single_chip_bridge_diffuses_flanks():
    """n_chip==1 must still LS-bridge (not copy chip γ to every WGS site)."""
    # donor0 matches the only chip; donor1 mismatches chip but carries mid ALT.
    R = torch.tensor(
        [
            [
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 1.0, 0.0, 0.0],
            ]
        ],
        dtype=torch.float32,
    )
    obs = torch.tensor([[0.0, 0.5, 0.5, 0.5, 0.5]], dtype=torch.float32)
    M = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    delta = torch.full((4,), 80.0, dtype=torch.float32)
    base = {
        "ls_emit_eps": 1e-4,
        "ls_map_scale": 1.0,
        "ls_decode_mode": "soft",
        "ls_mlm_emit_scale": 0.0,
        "ls_chip_hmm": True,
        "ls_cm_per_morgan": 100.0,
        "ls_rare_uncov_fill": False,
        "ls_rare_mmse": False,
    }
    hat_lin = ls_gamma_impute_alleles(
        R, obs, M, delta, ginc_params=dict(base, ls_chip_hmm_interp="linear")
    )
    hat_br = ls_gamma_impute_alleles(
        R, obs, M, delta, ginc_params=dict(base, ls_chip_hmm_interp="bridge")
    )
    assert chip_hmm_site_index(M).tolist() == [0]
    # Linear copies chip posterior → mid stays near 0; bridge can jump.
    assert float(hat_lin[0, 2].item()) < 0.15
    assert float(hat_br[0, 2].item()) > float(hat_lin[0, 2].item())


def test_chip_hmm_copies_donor_across_gap():
    """IMPUTE HMM-on-chip + interpolate must copy the flanking chip donor."""
    R = torch.tensor(
        [
            [
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0, 1.0, 1.0],
            ]
        ],
        dtype=torch.float32,
    )
    obs = torch.tensor([[0.0, 0.5, 0.5, 0.5, 0.0]], dtype=torch.float32)
    M = torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
    delta = torch.full((4,), 0.002, dtype=torch.float32)
    gp = {
        "ls_emit_eps": 1e-4,
        "ls_map_scale": 1.0,
        "ls_decode_mode": "soft",
        "ls_mlm_emit_scale": 0.0,
        "ls_chip_hmm": True,
        "ls_chip_hmm_interp": "linear",
        "ls_cm_per_morgan": 100.0,
        "ls_rare_uncov_fill": False,
    }
    hat = ls_gamma_impute_alleles(R, obs, M, delta, ginc_params=gp)
    assert chip_hmm_site_index(M).tolist() == [0, 4]
    assert float(hat[0, 2].item()) < 0.25


def test_chip_hmm_auto_on_when_emit_zero():
    saved = os.environ.pop("GINC_LS_CHIP_HMM", None)
    try:
        gp = resolve_ls_decode_params(
            {
                "ls_mlm_emit_scale": 0.0,
                "ls_rare_gap_emit_bias": 0.0,
                "ls_rare_carrier_ibd_emit_scale": 0.0,
            }
        )
        assert gp["ls_chip_hmm"] is True
        off = resolve_ls_decode_params({"ls_mlm_emit_scale": 1.0})
        assert off["ls_chip_hmm"] is False
        forced = resolve_ls_decode_params(
            {"ls_mlm_emit_scale": 1.0, "ls_chip_hmm": True}
        )
        assert forced["ls_chip_hmm"] is True
    finally:
        if saved is not None:
            os.environ["GINC_LS_CHIP_HMM"] = saved


def test_chip_hmm_bridge_honors_mlm_emit_on_gaps():
    """Coupling removed: EMIT_SCALE no longer changes Prefer-DS alleles."""
    R = torch.tensor(
        [[[0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 1.0, 0.0]]],
        dtype=torch.float32,
    )
    truth = torch.tensor([[0.0, 1.0, 1.0, 1.0, 0.0]], dtype=torch.float32)
    M = torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
    obs = torch.where(M > 0.5, truth, torch.full_like(truth, 0.5))
    delta = torch.full((4,), 5.0)
    site_maf = torch.tensor([0.5, 0.05, 0.05, 0.05, 0.5])
    mlm = torch.tensor([[[-20.0] * 5, [0.0] * 5]], dtype=torch.float32)
    base = {
        "ls_emit_eps": 1e-4,
        "ls_map_scale": 1.0,
        "ls_decode_mode": "rare_map",
        "ls_rare_map_maf_max": 0.25,
        "ls_chip_hmm": True,
        "ls_chip_hmm_interp": "bridge",
        "ls_mlm_emit_rare_scale": 1.0,
        "ls_mlm_emit_gap_only": "1",
    }
    hat0 = ls_gamma_impute_alleles(
        R, obs, M, delta, ginc_params={**base, "ls_mlm_emit_scale": 0.0},
        site_maf=site_maf,
    )
    hat1 = ls_gamma_impute_alleles(
        R,
        obs,
        M,
        delta,
        ginc_params={**base, "ls_mlm_emit_scale": 1.0},
        mlm_log_emission=mlm,
        site_maf=site_maf,
    )
    assert torch.allclose(hat0, hat1, atol=1e-5)


def test_pin_observed_chip_alleles():
    hat = torch.tensor([[0.2, 0.8, 0.4]], dtype=torch.float32)
    obs = torch.tensor([[1.0, 0.5, 0.0]], dtype=torch.float32)
    mask = torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32)
    out = pin_observed_chip_alleles(hat, obs, mask)
    assert float(out[0, 0].item()) == 1.0
    assert abs(float(out[0, 1].item()) - 0.8) < 1e-6
    assert float(out[0, 2].item()) == 0.0


def test_ls_gamma_pins_chip_sites():
    """Soft γ must not rewrite typed chip (tool observed markers)."""
    R = torch.tensor(
        [[[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]]],
        dtype=torch.float32,
    )
    obs = torch.tensor([[1.0, 0.5, 0.0]], dtype=torch.float32)
    M = torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32)
    delta = torch.tensor([0.001, 0.001], dtype=torch.float32)
    hat = ls_gamma_impute_alleles(
        R,
        obs,
        M,
        delta,
        ginc_params={
            "ls_decode_mode": "soft",
            "ls_emit_eps": 1e-4,
            "ls_chip_hmm": True,
            "ls_mlm_emit_scale": 0.0,
            "ls_cm_per_morgan": 100.0,
            "ls_rare_uncov_fill": False,
        },
    )
    assert float(hat[0, 0].item()) == 1.0
    assert float(hat[0, 2].item()) == 0.0


def test_cover_maf_follows_ls_rare_map_maf_max():
    from pbwt_cover import resolve_cover_params

    saved = {
        k: os.environ.pop(k, None)
        for k in ("GINC_PBWT_COVER_MAF_MAX", "GINC_LS_RARE_MAP_MAF_MAX")
    }
    try:
        os.environ["GINC_LS_RARE_MAP_MAF_MAX"] = "0.02"
        assert resolve_cover_params({})["maf_max"] == 0.02
        os.environ["GINC_PBWT_COVER_MAF_MAX"] = "0.005"
        assert resolve_cover_params({})["maf_max"] == 0.005
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_next_k_on_cover_miss():
    from pbwt_cover import cover_auto_bump_max, next_k_on_cover_miss, parse_k_grid

    assert next_k_on_cover_miss(128, 0.3, 0.25, k_grid=[128, 256]) is None
    assert next_k_on_cover_miss(128, 0.1, 0.25, k_grid=[128, 192, 256]) == 192
    assert next_k_on_cover_miss(256, 0.1, 0.25, k_grid=[128, 256], k_max=256) is None
    assert next_k_on_cover_miss(64, 0.1, 0.25, k_grid=None, k_max=200) == 128
    assert parse_k_grid({"pbwt_k_grid": "64,128,64"}) == [64, 128]
    assert cover_auto_bump_max({"pbwt_cover_auto_bump_max": 3}) == 3
    assert cover_auto_bump_max({}) >= 1


def test_estimate_p_cover_and_resolve_k():
    ref = torch.zeros((4, 6), dtype=torch.float32)
    ref[0, 1] = 1.0  # rare ALT at site 1
    ref[1, 3] = 1.0
    # TopK includes carrier for site 1 only
    R = torch.zeros((2, 2, 6), dtype=torch.float32)
    R[0, 0, 1] = 1.0
    R[1, 0, 1] = 1.0
    p = estimate_p_cover(R, ref, maf_max=0.5)
    assert 0.0 <= p <= 1.0
    assert resolve_k_per_block(8, {"pbwt_k_chosen": 12, "pbwt_k_max": 10}) == 10


def test_inject_setcover_prefers_multi_site_carrier():
    from pbwt_cover import inject_rare_carriers_into_topk

    ref = torch.zeros((4, 4), dtype=torch.float32)
    ref[1, 1] = 1.0
    ref[2, 1] = 1.0
    ref[2, 2] = 1.0
    topk = torch.tensor([[0, 3]], dtype=torch.long)
    out = inject_rare_carriers_into_topk(
        topk,
        ref,
        maf_max=0.5,
        n_slots=1,
        ginc_params={"pbwt_rare_inject_ibd": "0"},
    )
    assert int(out[0, -1].item()) == 2


def test_inject_prefers_uncovered_under_max_sites():
    """max_sites budget must not burn only already-covered ultra-rares."""
    import os
    from pbwt_cover import inject_rare_carriers_into_topk

    leak = [k for k in list(os.environ) if k.startswith("GINC_PBWT")]
    saved = {k: os.environ.pop(k) for k in leak}
    try:
        os.environ["GINC_PBWT_RARE_INJECT"] = "1"
        os.environ["GINC_PBWT_RARE_INJECT_MAX_SITES"] = "1"
        os.environ["GINC_PBWT_RARE_INJECT_IBD"] = "0"
        # site0: mid-rare, already covered by hap0; site1: ultra, only hap1.
        ref = torch.zeros((3, 2), dtype=torch.float32)
        ref[0, 0] = 1.0
        ref[2, 0] = 1.0
        ref[1, 1] = 1.0
        topk = torch.tensor([[0, 2]], dtype=torch.long)
        out = inject_rare_carriers_into_topk(
            topk, ref, maf_max=0.5, n_slots=1, append=False
        )
        assert int(out[0, -1].item()) == 1, out.tolist()
    finally:
        for k in list(os.environ):
            if k.startswith("GINC_PBWT"):
                os.environ.pop(k, None)
        os.environ.update(saved)


def test_inject_rare_carriers_raises_cover():
    # H=4, D=3; site 1 rare ALT only on hap 3
    ref = torch.zeros((4, 3), dtype=torch.float32)
    ref[3, 1] = 1.0
    topk = torch.tensor([[0, 1], [0, 2]], dtype=torch.long)  # no carrier
    from pbwt_cover import estimate_p_cover, inject_rare_carriers_into_topk

    R0 = ref[topk]
    p0 = estimate_p_cover(R0, ref, maf_max=0.5)
    top2 = inject_rare_carriers_into_topk(topk, ref, maf_max=0.5, n_slots=1)
    R1 = ref[top2]
    p1 = estimate_p_cover(R1, ref, maf_max=0.5)
    assert p1 >= p0
    assert int(top2[0, -1].item()) == 3


def test_inject_site_ibd_picks_matching_carrier():
    # Hap0 carries rare but mismatches chip; hap1 carries rare and matches chip.
    ref = torch.zeros((3, 3), dtype=torch.float32)
    ref[0, 1] = 1.0
    ref[1, 0] = 1.0  # matches chip at site 0
    ref[1, 1] = 1.0  # rare ALT
    topk = torch.tensor([[2, 2]], dtype=torch.long)
    query = torch.tensor([[1.0, 0.5, 0.0]], dtype=torch.float32)
    chip = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
    from pbwt_cover import inject_rare_carriers_into_topk

    out = inject_rare_carriers_into_topk(
        topk,
        ref,
        maf_max=0.5,
        n_slots=1,
        query=query,
        chip_mask=chip,
        ginc_params={
            "pbwt_rare_inject_mode": "site_ibd",
            "pbwt_rare_inject_ibd_radius": 0,
        },
    )
    assert int(out[0, -1].item()) == 1


def test_inject_ibd_radius_ignores_distant_chip():
    """Local IBD radius: distant chip match must not beat local mismatch."""
    # Only site 4 is rare. Hap0 matches distant typed site 0 only;
    # hap1 matches local typed site 3 only. Global → hap0; radius=1 → hap1.
    ref = torch.zeros((20, 5), dtype=torch.float32)
    for h in range(2, 12):
        ref[h, 0] = 1.0
        ref[h, 3] = 1.0
    ref[0, 0] = 1.0  # distant match
    ref[0, 4] = 1.0
    ref[1, 3] = 1.0  # local match
    ref[1, 4] = 1.0
    topk = torch.tensor([[2, 2]], dtype=torch.long)
    query = torch.tensor([[1.0, 0.0, 0.0, 1.0, 0.5]], dtype=torch.float32)
    chip = torch.tensor([[1.0, 0.0, 0.0, 1.0, 0.0]], dtype=torch.float32)
    from pbwt_cover import inject_rare_carriers_into_topk

    out_global = inject_rare_carriers_into_topk(
        topk,
        ref,
        maf_max=0.1,
        n_slots=1,
        query=query,
        chip_mask=chip,
        ginc_params={
            "pbwt_rare_inject_mode": "site_ibd",
            "pbwt_rare_inject_ibd_radius": 0,
        },
    )
    assert int(out_global[0, -1].item()) == 0
    out_local = inject_rare_carriers_into_topk(
        topk,
        ref,
        maf_max=0.1,
        n_slots=1,
        query=query,
        chip_mask=chip,
        ginc_params={
            "pbwt_rare_inject_mode": "site_ibd",
            "pbwt_rare_inject_ibd_radius": 1,
        },
    )
    assert int(out_local[0, -1].item()) == 1


def test_pbwt_missing_scale_uses_chip_mask():
    """AF-filled gap (0.01) + mask → missing bias pulls rare carrier into TopK."""
    import os
    from pbwt import pbwt_query_batch_vectorized

    ref = torch.zeros((4, 4), dtype=torch.float32)
    # Hap3 carries rare ALT at site 2; others match typed flanks better without bias.
    ref[0, 0] = 1.0
    ref[0, 3] = 1.0
    ref[1, 0] = 1.0
    ref[1, 3] = 1.0
    ref[2, 0] = 1.0
    ref[2, 3] = 1.0
    ref[3, 2] = 1.0  # rare carrier only
    # AF-filled gap at site 2 (not in 0.25–0.75 band).
    query = torch.tensor([[1.0, 0.0, 0.01, 1.0]], dtype=torch.float32)
    mask = torch.tensor([[1.0, 1.0, 0.0, 1.0]], dtype=torch.float32)
    saved = {
        k: os.environ.get(k)
        for k in (
            "GINC_PBWT_RARE_MISSING_SCALE",
            "GINC_PBWT_RARE_REWARD_WEIGHT",
            "GINC_PBWT_RARE_REWARD_CLIP",
            "GINC_PBWT_RARE_TEMPERATURE",
            "GINC_PBWT_SCORE",
        )
    }
    os.environ["GINC_PBWT_RARE_MISSING_SCALE"] = "50"
    os.environ["GINC_PBWT_RARE_REWARD_WEIGHT"] = "100"
    os.environ["GINC_PBWT_RARE_REWARD_CLIP"] = "100"
    os.environ["GINC_PBWT_RARE_TEMPERATURE"] = "1"
    os.environ["GINC_PBWT_SCORE"] = "pbwt"
    try:
        top_nomask = pbwt_query_batch_vectorized(ref, query, K=2, chip_mask=None)
        top_mask = pbwt_query_batch_vectorized(ref, query, K=2, chip_mask=mask)
        assert 3 not in set(int(x) for x in top_nomask[0].tolist())
        assert 3 in set(int(x) for x in top_mask[0].tolist())
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_visible_cuda_count_defaults_to_one_device():
    import os
    from pbwt import visible_cuda_count

    saved = os.environ.pop("GINC_PBWT_AGREE_GPUS", None)
    try:
        n = visible_cuda_count()
        if torch.cuda.is_available():
            assert n == 1
        else:
            assert n == 0
        os.environ["GINC_PBWT_AGREE_GPUS"] = "4"
        assert visible_cuda_count() <= 4
    finally:
        os.environ.pop("GINC_PBWT_AGREE_GPUS", None)
        if saved is not None:
            os.environ["GINC_PBWT_AGREE_GPUS"] = saved


def test_chip_agree_picks_ibs_match():
    from pbwt import chip_agree_scores, pbwt_query_batch_vectorized

    ref = torch.zeros((6, 10), dtype=torch.float32)
    ref[0, 0:8] = 1.0
    ref[1, 8:10] = 1.0
    query = torch.zeros((1, 10), dtype=torch.float32)
    query[0, 0:8] = 1.0
    mask = torch.ones((1, 10), dtype=torch.float32)
    mask[0, 8:10] = 0.0
    ids = pbwt_query_batch_vectorized(
        ref,
        query,
        K=1,
        chip_mask=mask,
        ginc_params={"pbwt_score": "chip_agree"},
    )
    assert int(ids[0, 0].item()) == 0
    # GEMM == per-site compare (0/1)
    naive = (
        (
            (ref.unsqueeze(0) == query.unsqueeze(1)).float()
            * mask.unsqueeze(1)
        ).sum(-1)
    )
    gemm = chip_agree_scores(ref, query, mask)
    assert torch.allclose(gemm, naive)


def test_inject_maf_pow_prefers_ultra_rare():
    # Hap0 covers mid-rare site0; hap1 covers ultra-rare site1 only.
    ref = torch.zeros((3, 2), dtype=torch.float32)
    ref[0, 0] = 1.0  # MAF~1/3
    ref[1, 1] = 1.0  # MAF~1/3 but we force maf via duplicate majors
    # Make site0 common-er: two carriers → MAF 2/3→0.33 wait both sites MAF=1/3.
    # Add more haps so site0 MAF=0.25, site1 MAF~0.05.
    ref = torch.zeros((20, 2), dtype=torch.float32)
    ref[0, 0] = 1.0
    ref[1, 0] = 1.0
    ref[2, 0] = 1.0
    ref[3, 0] = 1.0
    ref[4, 0] = 1.0  # MAF site0 = 0.25
    ref[19, 1] = 1.0  # MAF site1 = 0.05
    topk = torch.zeros((1, 3), dtype=torch.long)  # all hap0, no rare cover
    from pbwt_cover import inject_rare_carriers_into_topk

    out = inject_rare_carriers_into_topk(
        topk,
        ref,
        maf_max=0.3,
        n_slots=1,
        ginc_params={"pbwt_rare_inject_maf_pow": 2.0, "pbwt_rare_inject_ibd": "0"},
    )
    assert int(out[0, -1].item()) == 19


def test_decode_modes_soft_vs_map():
    R = torch.tensor(
        [[[0.0, 0.0, 1.0], [1.0, 1.0, 0.0]]],
        dtype=torch.float32,
    )
    # Posterior prefers donor0 at rare-ish site 2 but soft-mixes
    gamma = torch.tensor(
        [[[0.6, 0.4], [0.55, 0.45], [0.7, 0.3]]],
        dtype=torch.float32,
    )
    from ls_gamma_decode import decode_from_gamma

    soft = decode_from_gamma(gamma, R, "soft")
    hard = decode_from_gamma(gamma, R, "map")
    assert float(soft[0, 2].item()) < 1.0  # mixture
    assert float(hard[0, 2].item()) == 1.0  # MAP donor0 ALT
    maf = torch.tensor([0.4, 0.4, 0.01])
    hybrid = decode_from_gamma(gamma, R, "rare_map", site_maf=maf, rare_maf_max=0.05)
    assert float(hybrid[0, 0].item()) == float(soft[0, 0].item())
    assert float(hybrid[0, 2].item()) == float(hard[0, 2].item())


def test_rare_map_carrier_only_prefers_minor_donor():
    # Site 1 rare: donor0=major (high γ), donor1=minor (low γ). Carrier-only → 1.
    R = torch.tensor(
        [[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]],
        dtype=torch.float32,
    )
    gamma = torch.tensor(
        [[[0.5, 0.5], [0.9, 0.1], [0.5, 0.5]]],
        dtype=torch.float32,
    )
    maf = torch.tensor([0.4, 0.01, 0.4])
    from ls_gamma_decode import decode_from_gamma

    plain = decode_from_gamma(
        gamma, R, "rare_map", site_maf=maf, rare_maf_max=0.05, carrier_only=False
    )
    assert float(plain[0, 1].item()) == 0.0
    forced = decode_from_gamma(
        gamma, R, "rare_map", site_maf=maf, rare_maf_max=0.05, carrier_only=True
    )
    assert float(forced[0, 1].item()) == 1.0


def test_rare_carrier_ibd_emit_prefers_matching_donor():
    # Donor0 matches chip + carries rare ALT; donor1 mismatches + major at rare.
    R = torch.tensor(
        [[[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]],
        dtype=torch.float32,
    )
    obs = torch.tensor([[1.0, 0.5, 1.0]], dtype=torch.float32)
    M = torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32)
    maf = torch.tensor([0.4, 0.01, 0.4])
    from ls_gamma_decode import rare_carrier_ibd_emit_bonus

    bonus = rare_carrier_ibd_emit_bonus(R, obs, M, maf, maf_max=0.05, scale=2.0)
    # Gap rare site j=1: donor0 agree=1 & carries; donor1 agree=0 & no carry.
    assert float(bonus[0, 0, 1].item()) > float(bonus[0, 1, 1].item())
    assert float(bonus[0, 0, 1].item()) > 0.0
    assert float(bonus[0, 1, 1].item()) == 0.0


def test_ibd_augment_picks_chip_match():
    from pbwt_cover import inject_chip_ibd_haps_into_topk

    # TopK starts with hap0; hap2 matches chip; hap1 does not.
    topk = torch.tensor([[0, 1, 1]], dtype=torch.long)
    ref = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    query = torch.tensor([[1.0, 1.0, 0.5]], dtype=torch.float32)
    mask = torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float32)
    out = inject_chip_ibd_haps_into_topk(
        topk,
        ref,
        query,
        mask,
        n_slots=1,
        reserved_tail=1,
    )
    # Slot index 3-1-1=1 gets hap2; trailing reserved slot kept.
    assert int(out[0, 1].item()) == 2
    assert int(out[0, 2].item()) == 1


def test_panel_ref_for_uncov_keeps_rare_carriers():
    from pbwt_cover import panel_ref_for_uncov

    # 20 haps × 8 sites; only hap 19 carries rare ALT at site 7.
    ref = torch.zeros((20, 8), dtype=torch.float32)
    ref[:, :6] = 0.5  # common-ish
    ref[19, 7] = 1.0
    # Force tiny budget so full panel does not fit (20*8*4 = 640B → use 0.0001 MB).
    out = panel_ref_for_uncov(ref, max_mb=0.0004, maf_max=0.1)
    assert out is not None
    assert int(out.shape[0]) <= 20
    # Carrier must be present.
    assert bool((out[:, 7] >= 0.5).any().item())


def test_store_rare_local_l_is_depth_not_chip_k():
    from pbwt_cover import store_rare_local_l

    assert store_rare_local_l(1, 5000) == 2
    assert store_rare_local_l(2, 5000) == 4
    assert store_rare_local_l(16, 5000) == 32
    assert store_rare_local_l(1, 1) == 1
    assert store_rare_local_l(0, 100) == 0


def test_gather_topk_reps_chunks_when_t_le_batch_size():
    """Alliance: T<=batch_size must still CPU-chunk gather (K×L VRAM)."""
    from pbwt import _gather_topk_reps_to_cpu

    ref = torch.arange(8 * 20, dtype=torch.float32).view(8, 20)
    ids = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.long)
    out = _gather_topk_reps_to_cpu(ref, ids, target_batch_size=100)
    assert tuple(out.shape) == (2, 3, 20)
    assert float(out[0, 0, 0].item()) == float(ref[0, 0].item())
    assert float(out[1, 2, 5].item()) == float(ref[5, 5].item())
    saved = os.environ.get("GINC_PBWT_GATHER_BATCH")
    try:
        os.environ["GINC_PBWT_GATHER_BATCH"] = "1"
        out2 = _gather_topk_reps_to_cpu(ref, ids, target_batch_size=0)
        assert tuple(out2.shape) == (2, 3, 20)
        assert torch.allclose(out, out2)
    finally:
        if saved is None:
            os.environ.pop("GINC_PBWT_GATHER_BATCH", None)
        else:
            os.environ["GINC_PBWT_GATHER_BATCH"] = saved


def test_pad_rep_haps_aligns_union_k_across_batches():
    """Alliance crash: torch.cat target batches after union K=730 vs 734."""
    from pbwt import pad_rep_haps_to_k

    a = torch.zeros((4, 3, 5), dtype=torch.float32)
    a[:, 2, :] = 1.0
    b = torch.zeros((2, 5, 5), dtype=torch.float32)
    b[:, 4, :] = 0.5
    cat = torch.cat(pad_rep_haps_to_k([a, b]), dim=0)
    assert tuple(cat.shape) == (6, 5, 5)
    assert float(cat[0, 3, 0].item()) == 1.0  # padded from last donor
    assert float(cat[4, 4, 0].item()) == 0.5
    padded, k_real, k_pad = pad_rep_haps_to_k([a, b], return_k_real=True)
    assert k_pad == 5
    assert list(k_real.tolist()) == [3, 3, 3, 3, 5, 5]


def test_outer_pbwt_batch_preserves_per_target_k_real():
    """Outer target-batch path must keep within-batch unique k_real for Prefer-DS."""
    from pbwt import get_representative_haps

    torch.manual_seed(1)
    # Two LD-ish panels so union/merge can create pad slots per target.
    ref = torch.zeros((16, 24), dtype=torch.float32)
    for h in range(16):
        ref[h, h % 12] = 1.0
        ref[h, 12 + (h % 12)] = float(h % 2)
    targets = ref[:6].clone()
    # Force outer batching (not chip_agree full-T shortcut).
    gp = {
        "pbwt_local_union": "0",
        "pbwt_rare_depth": "0",
        "pbwt_rare_inject": "0",
        "pbwt_union_k_max": 8,
        "pbwt_score": "pbwt",
    }
    reps = get_representative_haps(
        ref,
        targets,
        [(0, 24)],
        K_per_block=3,
        target_batch_size=2,
        ginc_params=gp,
    )
    assert reps.shape[0] == 6
    k_real = gp.get("_pbwt_rep_k_real")
    k_pad = gp.get("_pbwt_rep_k_pad")
    assert k_real is not None and int(k_real.numel()) == 6
    assert k_pad is not None and int(k_pad) == int(reps.shape[1])
    assert int(k_real.max()) <= int(k_pad)


def test_pbwt_pad_slots_masked_in_soft_ls():
    """Duplicate pad donors must not steal soft Prefer-DS γ mass."""
    from ls_gamma_decode import (
        _fold_pbwt_pad_gamma,
        _mask_pbwt_pad_emit,
        decode_from_gamma,
    )

    # B=2, K=4 (last 2 are pads for target 0), D=1 chip site
    log_e = torch.zeros((2, 4, 1), dtype=torch.float32)
    # Real donors: slot0 major, slot1 rare ALT carrier (stronger emit)
    log_e[0, 0, 0] = 0.0
    log_e[0, 1, 0] = 2.0
    log_e[0, 2, 0] = 2.0  # pad clone of slot1 — would double mass if unmasked
    log_e[0, 3, 0] = 2.0
    log_e[1, :, 0] = 0.0
    params = {
        "_pbwt_rep_k_real": torch.tensor([2, 4], dtype=torch.long),
        "_pbwt_rep_k_pad": 4,
    }
    masked = _mask_pbwt_pad_emit(log_e, params, 0, 2)
    assert float(masked[0, 2, 0].item()) < -1e20
    assert float(masked[0, 3, 0].item()) < -1e20
    assert float(masked[1, 3, 0].item()) == 0.0
    # Softmax over K after mask → pad mass ~0
    gamma = torch.softmax(masked[:, :, 0], dim=-1).unsqueeze(1)  # (B,1,K)
    gamma = _fold_pbwt_pad_gamma(gamma, params, 0, 2)
    assert float(gamma[0, 0, 2:].sum().item()) < 1e-6
    assert abs(float(gamma[0, 0, :2].sum().item()) - 1.0) < 1e-5
    R = torch.tensor(
        [[[0.0], [1.0], [1.0], [1.0]], [[0.0], [0.0], [0.0], [0.0]]],
        dtype=torch.float32,
    )
    soft = decode_from_gamma(gamma, R, mode="soft")
    # Without mask, pad clones would pull dosage toward 1.0 harder; with mask
    # dosage is γ-weighted over real slots only.
    assert 0.5 < float(soft[0, 0].item()) < 1.0


def test_ld_merge_rerank_keeps_rare_and_shrinks_core():
    """Post-merge re-rank: chip-IBS core + uncovered rare inject (not any-rare)."""
    from pbwt import rerank_ld_merge_ids_chip_ibs
    from pbwt_cover import (
        resolve_ld_merge_core_k,
        resolve_ld_merge_rare_keep,
        resolve_ld_merge_rerank_on,
    )

    leak = [
        k
        for k in list(os.environ)
        if k.startswith("GINC_PBWT_LD_MERGE_")
    ]
    saved = {k: os.environ.pop(k) for k in leak}
    try:
        assert resolve_ld_merge_rerank_on({}, n_blocks=1) is False
        assert resolve_ld_merge_rerank_on({}, n_blocks=4) is False
        assert resolve_ld_merge_rerank_on(
            {"pbwt_ld_merge_rerank": "1"}, n_blocks=4
        ) is True
        assert resolve_ld_merge_rerank_on(
            {"pbwt_ld_merge_rerank": "0"}, n_blocks=4
        ) is False
        assert resolve_ld_merge_core_k({}, k_cap=1024) == 256
        assert resolve_ld_merge_core_k(
            {"pbwt_ld_merge_core_k": 128}, k_cap=1024
        ) == 128
        assert resolve_ld_merge_rare_keep({}) == 64
        assert resolve_ld_merge_rare_keep(
            {"pbwt_ld_merge_rare_keep": 8}
        ) == 8
        assert resolve_ld_merge_rare_keep(
            {"pbwt_ld_merge_rare_keep": 0}
        ) == 0
    finally:
        for k, v in saved.items():
            os.environ[k] = v

    # H=12: hap0/1 best chip-IBS; hap11 sole rare on gap site 7.
    # Hap2 also carries a *different* rare on site 8 that core misses.
    d, h = 10, 12
    ref = torch.zeros((h, d), dtype=torch.float32)
    for i in range(h - 1):
        ref[i, :5] = float(i % 2)
    ref[0, :5] = 1.0
    ref[1, :5] = 1.0
    ref[11, :5] = 0.0
    ref[11, 7] = 1.0
    ref[2, :5] = 0.0
    ref[2, 8] = 1.0
    target = torch.ones((1, d), dtype=torch.float32)
    mask = torch.zeros((1, d), dtype=torch.float32)
    mask[0, :5] = 1.0
    pool = list(range(12)) + [0, 1, 2, 3]
    merged = torch.tensor([pool], dtype=torch.long)
    k_real = torch.tensor([12], dtype=torch.long)
    out, out_kr = rerank_ld_merge_ids_chip_ibs(
        merged,
        k_real,
        ref,
        target,
        mask,
        core_k=2,
        rare_keep=4,
        maf_max=0.2,
    )
    kept = [int(x) for x in out[0, : int(out_kr[0].item())].tolist()]
    assert 0 in kept and 1 in kept  # chip core
    assert 11 in kept  # uncovered rare inject
    assert int(out_kr[0].item()) <= 6  # core2 + ≤4 rare
    # Any-rare-first would keep ~all; core-first must shrink hard.
    assert int(out_kr[0].item()) < 12


def test_rare_ibs_merge_before_chip_keeps_deep_neighbor():
    """Many chip Top-1 must not exhaust k_max before rare rank-2+ ids."""
    from pbwt_cover import (
        interleave_union_extras,
        merge_topk_append_unique,
        split_leftover_pair,
    )

    topk = torch.tensor([[10, 11]], dtype=torch.long)
    rare_a = torch.tensor([[20, 100, 21]], dtype=torch.long)
    rare_b = torch.tensor([[22, 23, 24]], dtype=torch.long)
    chip_parts = [
        torch.tensor([[i, i + 50]], dtype=torch.long) for i in range(4)
    ]
    starved = merge_topk_append_unique(
        topk,
        interleave_union_extras([rare_a, rare_b] + chip_parts),
        k_max=6,
    )
    assert 100 not in {int(x) for x in starved[0].tolist()}
    k0 = 2
    extra = 4
    rare_slots, chip_slots = split_leftover_pair(extra, True, True)
    # Give rare the full extra budget (site-cap leaves room for depth); chip after.
    out = merge_topk_append_unique(
        topk, interleave_union_extras([rare_a, rare_b]), k_max=k0 + extra
    )
    out = merge_topk_append_unique(
        out,
        interleave_union_extras(chip_parts),
        k_max=k0 + extra,
    )
    assert 100 in {int(x) for x in out[0].tolist()}
    assert rare_slots + chip_slots == extra


def test_rare_hmm_k_pick_env_wins_when_gp_zero():
    """GINC_LS_RARE_HMM_K_PICK must apply when params leave k_pick at 0."""
    import os
    from ls_gamma_decode import resolve_rare_hmm_k_pick

    saved = os.environ.get("GINC_LS_RARE_HMM_K_PICK")
    try:
        os.environ["GINC_LS_RARE_HMM_K_PICK"] = "1024"
        assert resolve_rare_hmm_k_pick({"ls_rare_hmm_k_pick": 0}, h=5008, slots=16) == 1024
        assert resolve_rare_hmm_k_pick({}, h=5008, slots=16) == 1024
        # Explicit positive gp wins over env.
        assert resolve_rare_hmm_k_pick({"ls_rare_hmm_k_pick": 256}, h=5008, slots=16) == 256
        os.environ["GINC_LS_RARE_HMM_K_PICK"] = "0"
        assert resolve_rare_hmm_k_pick({"ls_rare_hmm_k_pick": 0}, h=5008, slots=16) == 5008
    finally:
        if saved is None:
            os.environ.pop("GINC_LS_RARE_HMM_K_PICK", None)
        else:
            os.environ["GINC_LS_RARE_HMM_K_PICK"] = saved
    print("OK test_rare_hmm_k_pick_env_wins_when_gp_zero")


def test_rare_hmm_agree_device_resolve_and_gpu_cpu_parity():
    """Auto→CUDA when available; GPU agree must match forced-CPU fills."""
    from ls_gamma_decode import (
        append_rare_carrier_hmm_states,
        resolve_rare_hmm_agree_device,
    )

    saved = os.environ.get("GINC_LS_RARE_HMM_AGREE_DEVICE")
    try:
        os.environ.pop("GINC_LS_RARE_HMM_AGREE_DEVICE", None)
        auto = resolve_rare_hmm_agree_device({})
        if torch.cuda.is_available():
            assert auto.type == "cuda"
        else:
            assert auto.type == "cpu"
        assert resolve_rare_hmm_agree_device(
            {"ls_rare_hmm_agree_device": "cpu"}
        ).type == "cpu"
        os.environ["GINC_LS_RARE_HMM_AGREE_DEVICE"] = "cpu"
        assert resolve_rare_hmm_agree_device({}).type == "cpu"
    finally:
        if saved is None:
            os.environ.pop("GINC_LS_RARE_HMM_AGREE_DEVICE", None)
        else:
            os.environ["GINC_LS_RARE_HMM_AGREE_DEVICE"] = saved

    if not torch.cuda.is_available():
        print("SKIP test_rare_hmm_agree_gpu_cpu_parity (no CUDA)")
        print("OK test_rare_hmm_agree_device_resolve_and_gpu_cpu_parity")
        return

    r = torch.zeros((1, 1, 9), dtype=torch.float32)
    ref = torch.zeros((4, 9), dtype=torch.float32)
    ref[0, 0] = 1.0
    ref[0, 8] = 1.0
    ref[1, 0] = 1.0
    ref[1, 4] = 1.0
    ref[1, 8] = 1.0
    ref[2, 4] = 1.0
    ref[3, 0] = 1.0
    ref[3, 8] = 1.0
    obs = torch.zeros((1, 9), dtype=torch.float32)
    mask = torch.zeros((1, 9), dtype=torch.float32)
    mask[0, 0] = 1.0
    mask[0, 8] = 1.0
    maf = torch.full((9,), 0.4, dtype=torch.float32)
    maf[4] = 0.005
    gp_base = {
        "ls_rare_uncov_margin": 0.0,
        "ls_rare_uncov_chip_maf_pow": 0.0,
        "ls_rare_uncov_dist_pow": 1.0,
        "ls_rare_uncov_radius": 1.0,
        "ls_rare_uncov_radius_ultra": 0.0,
        "ls_rare_uncov_maf_ultra": 0.01,
    }
    out_cpu = append_rare_carrier_hmm_states(
        r,
        ref,
        obs,
        mask,
        maf,
        maf_max=0.05,
        n_slots=1,
        ginc_params=dict(gp_base, ls_rare_hmm_agree_device="cpu"),
    )
    out_gpu = append_rare_carrier_hmm_states(
        r,
        ref,
        obs,
        mask,
        maf,
        maf_max=0.05,
        n_slots=1,
        ginc_params=dict(gp_base, ls_rare_hmm_agree_device="cuda"),
    )
    assert out_cpu.shape == out_gpu.shape
    assert torch.allclose(out_cpu, out_gpu)
    assert float(out_gpu[0, 1, 4].item()) == 1.0
    print("OK test_rare_hmm_agree_device_resolve_and_gpu_cpu_parity")


def test_append_rare_carrier_states_prefers_chip_ibd():
    # TopK all-major. hap1 carries rare but mismatches chip; hap2 matches chip.
    r = torch.zeros((1, 1, 4), dtype=torch.float32)
    ref = torch.zeros((4, 4), dtype=torch.float32)
    ref[1, 0] = 1.0
    ref[1, 2] = 1.0
    ref[1, 3] = 1.0
    ref[2, 2] = 1.0  # rare only; extra hap keeps site-2 AF at 0.5 (minor=1)
    obs = torch.zeros((1, 4), dtype=torch.float32)
    mask = torch.tensor([[1.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
    maf = torch.tensor([0.4, 0.4, 0.01, 0.4], dtype=torch.float32)
    out = append_rare_carrier_hmm_states(
        r,
        ref,
        obs,
        mask,
        maf,
        maf_max=0.05,
        n_slots=1,
        ginc_params={"ls_rare_uncov_margin": 0.0, "ls_rare_uncov_chip_maf_pow": 0.0},
    )
    assert tuple(out.shape) == (1, 2, 4)
    assert float(out[0, 1, 2].item()) == 1.0
    assert float(out[0, 1, 0].item()) == 0.0


def test_append_slots_use_radius_ultra_like_uncov():
    """Ultra-rare slots must see distant chip (RADIUS_ULTRA=0), not only RADIUS."""
    # D=9; rare at 4; chip only at 0 and 8. RADIUS=1 cannot see chip near rare.
    r = torch.zeros((1, 1, 9), dtype=torch.float32)
    ref = torch.zeros((4, 9), dtype=torch.float32)
    # Keep site-4 AF low so minor allele is 1 (≤2/4 carriers).
    ref[0, 0] = 1.0
    ref[0, 8] = 1.0  # non-carrier, bad chip
    ref[1, 0] = 1.0
    ref[1, 4] = 1.0
    ref[1, 8] = 1.0  # carrier, bad chip
    ref[2, 4] = 1.0  # carrier, good chip (obs=0)
    ref[3, 0] = 1.0
    ref[3, 8] = 1.0  # non-carrier, bad chip
    obs = torch.zeros((1, 9), dtype=torch.float32)
    mask = torch.zeros((1, 9), dtype=torch.float32)
    mask[0, 0] = 1.0
    mask[0, 8] = 1.0
    maf = torch.full((9,), 0.4, dtype=torch.float32)
    maf[4] = 0.005  # ultra vs MAF_ULTRA=0.01
    gp_local = {
        "ls_rare_uncov_margin": 0.0,
        "ls_rare_uncov_chip_maf_pow": 0.0,
        "ls_rare_uncov_dist_pow": 1.0,
        "ls_rare_uncov_radius": 1.0,
        "ls_rare_uncov_radius_ultra": 1.0,
        "ls_rare_uncov_maf_ultra": 0.01,
    }
    out_local = append_rare_carrier_hmm_states(
        r, ref, obs, mask, maf, maf_max=0.05, n_slots=1, ginc_params=gp_local
    )
    # Local-only ultra radius: no typed chip within ±1 of site 4 → no new state.
    assert int(out_local.shape[1]) == 1
    gp_full = dict(gp_local)
    gp_full["ls_rare_uncov_radius_ultra"] = 0.0
    out_full = append_rare_carrier_hmm_states(
        r, ref, obs, mask, maf, maf_max=0.05, n_slots=1, ginc_params=gp_full
    )
    assert int(out_full.shape[1]) == 2
    assert float(out_full[0, 1, 4].item()) == 1.0
    assert float(out_full[0, 1, 0].item()) == 0.0  # hap2, not hap1


def test_rare_hmm_states_copies_uncovered_carrier():
    # TopK has no rare carrier. Extra IBD state lets rare_map follow hap1.
    r = torch.zeros((1, 1, 5), dtype=torch.float32)
    ref = torch.zeros((2, 5), dtype=torch.float32)
    ref[1] = torch.ones(5)
    obs = torch.tensor([[1.0, 0.5, 0.5, 0.5, 1.0]], dtype=torch.float32)
    mask = torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
    maf = torch.tensor([0.5, 0.5, 0.01, 0.5, 0.5], dtype=torch.float32)
    delta = torch.full((4,), 1e-6, dtype=torch.float32)
    gp0 = {
        "ls_decode_mode": "rare_map",
        "ls_rare_map_maf_max": 0.05,
        "ls_rare_state_slots": 0,
        "ls_rare_uncov_fill": False,
        "ls_emit_eps": 1e-4,
        "ls_map_scale": 1.0,
    }
    hat0 = ls_gamma_impute_alleles(
        r, obs, mask, delta, ginc_params=gp0, site_maf=maf, ref_full=ref
    )
    hat1 = ls_gamma_impute_alleles(
        r,
        obs,
        mask,
        delta,
        ginc_params=dict(gp0, ls_rare_state_slots=1),
        site_maf=maf,
        ref_full=ref,
    )
    assert float(hat0[0, 2].item()) < 0.5
    assert float(hat1[0, 2].item()) > 0.5


def test_chip_agree_rare_slots_keeps_chip_core():
    """Rare slots append carriers without displacing chip Top-(K−slots)."""
    from pbwt import (
        resolve_chip_agree_rare_slots,
        topk_chip_agree_with_rare_slots,
    )

    assert resolve_chip_agree_rare_slots({}, k=128) == 16
    assert resolve_chip_agree_rare_slots(
        {"pbwt_chip_agree_rare_slots": 16}, k=128
    ) == 16
    assert resolve_chip_agree_rare_slots(
        {"pbwt_chip_agree_rare_slots": 200}, k=128
    ) == 127
    # Explicit env=0 must disable slots even if params say 16 (ultra_cap0).
    import os
    saved = os.environ.get("GINC_PBWT_CHIP_AGREE_RARE_SLOTS")
    try:
        os.environ["GINC_PBWT_CHIP_AGREE_RARE_SLOTS"] = "0"
        assert resolve_chip_agree_rare_slots(
            {"pbwt_chip_agree_rare_slots": 16}, k=128
        ) == 0
        from mlm_pretrain import apply_mlm_env_to_params
        p = {"pbwt_chip_agree_rare_slots": 16}
        apply_mlm_env_to_params(p)
        assert int(p["pbwt_chip_agree_rare_slots"]) == 0
    finally:
        if saved is None:
            os.environ.pop("GINC_PBWT_CHIP_AGREE_RARE_SLOTS", None)
        else:
            os.environ["GINC_PBWT_CHIP_AGREE_RARE_SLOTS"] = saved
    print("OK test_chip_agree_rare_slots_env_zero_wins")
    # Hap0 best chip; hap2 best rare; hap1 mid.
    agree = torch.tensor([[10.0, 5.0, 1.0, 0.0]])
    rare = torch.tensor([[0.0, 0.0, 9.0, 3.0]])
    out = topk_chip_agree_with_rare_slots(agree, rare, K=3, rare_slots=1)
    assert list(out[0].tolist())[:2] == [0, 1]  # chip core
    assert int(out[0, 2].item()) == 2  # rare slot


def test_chip_agree_rare_gap_bonus_lifts_carriers():
    """Rare-gap carrier bonus ranks a gap-rare hap above a chip-only match."""
    from pbwt import (
        rare_gap_carrier_scores,
        resolve_chip_agree_rare_scale,
        _topk_from_scores,
        chip_agree_scores,
    )

    leak = [k for k in list(os.environ) if k.startswith("GINC_PBWT_CHIP_AGREE")]
    saved = {k: os.environ.pop(k) for k in leak}
    try:
        assert resolve_chip_agree_rare_scale({}) == 0.0
        assert resolve_chip_agree_rare_scale(
            {"pbwt_chip_agree_rare_scale": 2.5}
        ) == 2.5
    finally:
        for k, v in saved.items():
            os.environ[k] = v

    # L=4: sites 0-1 chip, 2-3 gap. Hap0 matches chip but major on rare gap2.
    # Hap1 mismatches one chip site but carries rare minor on gap2.
    ref = torch.zeros(2, 4)
    ref[0, 0:2] = 1.0
    ref[1, 0] = 1.0
    ref[1, 1] = 0.0
    ref[1, 2] = 1.0  # sole rare carrier
    tgt = torch.ones(1, 4)
    mask = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    agree = chip_agree_scores(ref, tgt, mask)
    bonus = rare_gap_carrier_scores(ref, mask, maf_max=0.5, reward_clip=10.0)
    assert float(bonus[0, 1].item()) > float(bonus[0, 0].item())
    # Pure chip_agree prefers hap0; +large rare scale prefers hap1.
    pure = _topk_from_scores(agree, 1, agree.device)
    mixed = _topk_from_scores(agree + 100.0 * bonus, 1, agree.device)
    assert int(pure[0, 0].item()) == 0
    assert int(mixed[0, 0].item()) == 1


def test_reweight_gamma_by_chip_ibs_prefers_matched_donors():
    """Chip-IBS^pow lifts soft DS toward chip-matched donors without dropping K."""
    from ls_gamma_decode import (
        alleles_from_donor_posterior,
        reweight_gamma_by_chip_ibs,
        resolve_ls_decode_params,
    )

    # Site0 chip-typed; site1 gap rare. Donor0 matches chip+carries rare;
    # donor1 mismatches chip+major on gap. Flat γ → soft diluted; reweight fixes.
    R = torch.zeros(1, 2, 2)
    R[0, 0] = torch.tensor([1.0, 1.0])
    R[0, 1] = torch.tensor([0.0, 0.0])
    gamma = torch.ones(1, 2, 2) * 0.5
    obs = torch.tensor([[1.0, 0.0]])
    mask = torch.tensor([[1.0, 0.0]])
    assert resolve_ls_decode_params({}).get("ls_chip_ibs_gamma_pow") == 0.0
    g0 = reweight_gamma_by_chip_ibs(gamma, R, obs, mask, 0.0)
    soft0 = alleles_from_donor_posterior(g0, R)
    g1 = reweight_gamma_by_chip_ibs(gamma, R, obs, mask, 2.0)
    soft1 = alleles_from_donor_posterior(g1, R)
    # Gap site soft dosage should move toward donor0's allele 1.0
    assert float(soft1[0, 1].item()) > float(soft0[0, 1].item())
    assert abs(float(g1[0, 1].sum().item()) - 1.0) < 1e-5


def test_soft_rare_carrier_mmse_renorms_onto_carriers():
    from copying_refine_generator import alleles_from_donor_posterior
    from ls_gamma_decode import alleles_from_soft_rare_carrier

    R = torch.zeros(1, 3, 3)
    R[0, 0] = torch.tensor([0.0, 1.0, 0.0])
    R[0, 1] = torch.tensor([0.0, 1.0, 0.0])
    R[0, 2] = torch.tensor([0.0, 0.0, 0.0])
    gamma = torch.tensor(
        [[[0.1, 0.1, 0.8], [0.05, 0.05, 0.9], [0.3, 0.3, 0.4]]]
    )
    maf = torch.tensor([0.5, 0.01, 0.5])
    paf = torch.tensor([0.5, 0.01, 0.5])
    soft = alleles_from_donor_posterior(gamma, R)
    car = alleles_from_soft_rare_carrier(gamma, R, maf, 0.05, panel_af=paf)
    assert abs(float(car[0, 1].item()) - 1.0) < 1e-5
    assert float(car[0, 1].item()) > float(soft[0, 1].item())


def test_boost_gamma_rare_carriers_lifts_carrier_mass():
    """Round5: γ boost on rare carriers raises soft DS without hard renorm."""
    import os

    # Defaults must be no-op even if operator shell leaked Round5 env.
    for _k in (
        "GINC_LS_RARE_CARRIER_GAMMA_BOOST",
        "GINC_LS_RARE_CARRIER_GAMMA_FLOOR",
        "GINC_LS_RARE_CARRIER_GAMMA_MAX_FRAC",
        "GINC_LS_RARE_CARRIER_CHIP_AGREE_MIN",
        "GINC_LS_MLM_EMIT_RARE_CARRIER_SCALE",
        "GINC_LS_RARE_MMSE_CARRIER_MIN_MASS",
        "GINC_LS_MLM_EMIT_RARE_SCALE",
    ):
        os.environ.pop(_k, None)
    from copying_refine_generator import alleles_from_donor_posterior
    from ls_gamma_decode import (
        boost_gamma_rare_carriers,
        resolve_ls_decode_params,
        summarize_rare_carrier_gamma_mass,
    )

    R = torch.zeros(1, 3, 2)
    # site0 common; site1 rare ALT on donor0 only
    R[0, 0] = torch.tensor([0.0, 1.0])
    R[0, 1] = torch.tensor([0.0, 0.0])
    R[0, 2] = torch.tensor([0.0, 0.0])
    gamma = torch.tensor([[[0.1, 0.45, 0.45], [0.02, 0.49, 0.49]]])
    maf = torch.tensor([0.4, 0.005])
    paf = torch.tensor([0.4, 0.005])
    p = resolve_ls_decode_params({})
    assert abs(float(p["ls_rare_carrier_gamma_boost"]) - 1.0) < 1e-12
    assert abs(float(p["ls_mlm_emit_rare_carrier_scale"])) < 1e-12
    assert abs(float(p["ls_rare_mmse_carrier_min_mass"])) < 1e-12
    stats0 = summarize_rare_carrier_gamma_mass(
        gamma, R, maf, 0.01, panel_af=paf
    )
    assert stats0["n_rare_covered"] >= 1.0
    assert stats0["mean_carrier_frac"] < 0.1
    assert "mean_site_frac_var" in stats0
    # R7-L0: across-sample site frac var — floor collapses, boost preserves.
    R2 = torch.zeros(2, 3, 2)
    R2[:, 0] = torch.tensor([0.0, 1.0])
    R2[:, 1] = torch.tensor([0.0, 0.0])
    R2[:, 2] = torch.tensor([0.0, 0.0])
    g2 = torch.tensor(
        [
            [[0.1, 0.45, 0.45], [0.20, 0.40, 0.40]],
            [[0.1, 0.45, 0.45], [0.02, 0.49, 0.49]],
        ]
    )
    maf2 = torch.tensor([0.4, 0.005])
    paf2 = torch.tensor([0.4, 0.005])
    s_pre = summarize_rare_carrier_gamma_mass(g2, R2, maf2, 0.01, panel_af=paf2)
    g_boost = boost_gamma_rare_carriers(
        g2, R2, maf2, 0.01, boost=3.0, min_mass=1e-4, floor=0.0, panel_af=paf2
    )
    s_boost = summarize_rare_carrier_gamma_mass(
        g_boost, R2, maf2, 0.01, panel_af=paf2
    )
    g_floor = boost_gamma_rare_carriers(
        g2, R2, maf2, 0.01, boost=1.0, min_mass=1e-4, floor=0.15, panel_af=paf2
    )
    s_floor = summarize_rare_carrier_gamma_mass(
        g_floor, R2, maf2, 0.01, panel_af=paf2
    )
    assert s_pre["mean_site_frac_var"] > 0.0
    assert s_boost["mean_site_frac_var"] + 1e-12 >= s_pre["mean_site_frac_var"] * 0.5
    assert s_floor["mean_site_frac_var"] < s_pre["mean_site_frac_var"]
    soft0 = alleles_from_donor_posterior(gamma, R)
    g1 = boost_gamma_rare_carriers(
        gamma, R, maf, 0.01, boost=8.0, min_mass=1e-4, panel_af=paf
    )
    soft1 = alleles_from_donor_posterior(g1, R)
    assert float(soft1[0, 1].item()) > float(soft0[0, 1].item())
    # Common site unchanged enough that mass still sums to 1
    assert abs(float(g1[0, 0].sum().item()) - 1.0) < 1e-5
    assert abs(float(g1[0, 1].sum().item()) - 1.0) < 1e-5
    # min_mass gate: dump carrier with tiny γ → no boost
    g_tiny = gamma.clone()
    g_tiny[0, 1, 0] = 1e-8
    g_tiny[0, 1, 1] = 0.5
    g_tiny[0, 1, 2] = 0.5 - 1e-8
    g_blocked = boost_gamma_rare_carriers(
        g_tiny, R, maf, 0.01, boost=8.0, min_mass=1e-3, panel_af=paf
    )
    assert torch.allclose(g_blocked, g_tiny)
    # Floor must NOT invent mass on dump carriers when min_mass>0 (21409087).
    assert abs(float(p["ls_rare_carrier_gamma_floor"])) < 1e-12
    g_floor_blocked = boost_gamma_rare_carriers(
        g_tiny,
        R,
        maf,
        0.01,
        boost=8.0,
        min_mass=1e-3,
        floor=0.08,
        panel_af=paf,
    )
    assert torch.allclose(g_floor_blocked, g_tiny)
    # Floor+boost OK when Prefer-DS already trusts carriers (pre ≥ min_mass).
    g_dilute = gamma.clone()
    g_dilute[0, 1, 0] = 0.02
    g_dilute[0, 1, 1] = 0.49
    g_dilute[0, 1, 2] = 0.49
    soft_dilute = alleles_from_donor_posterior(g_dilute, R)
    g_floor = boost_gamma_rare_carriers(
        g_dilute,
        R,
        maf,
        0.01,
        boost=2.0,
        min_mass=1e-3,
        floor=0.08,
        panel_af=paf,
    )
    soft_floor = alleles_from_donor_posterior(g_floor, R)
    assert float(soft_floor[0, 1].item()) > float(soft_dilute[0, 1].item())
    assert abs(float(g_floor[0, 1].sum().item()) - 1.0) < 1e-5
    p_floor = resolve_ls_decode_params(
        {"ls_rare_carrier_gamma_floor": 0.08}
    )
    assert abs(float(p_floor["ls_rare_carrier_gamma_floor"]) - 0.08) < 1e-12
    # Chip-IBS admit: diluted γ≈0 but carrier matches typed chip better than majors.
    R_chip = torch.zeros(1, 3, 4)
    R_chip[0, 0] = torch.tensor([1.0, 1.0, 0.0, 0.0])  # carrier matches chip
    R_chip[0, 1] = torch.tensor([0.0, 0.0, 1.0, 1.0])
    R_chip[0, 2] = torch.tensor([0.0, 0.0, 1.0, 1.0])
    # rare ALT on donor0 only at site1
    R_chip[0, 0, 1] = 1.0
    R_chip[0, 1, 1] = 0.0
    R_chip[0, 2, 1] = 0.0
    g_dil = torch.tensor([[[0.1, 0.45, 0.45], [1e-8, 0.5, 0.5 - 1e-8]]])
    maf2 = torch.tensor([0.4, 0.005])
    # sites 0,2,3 typed chip; obs matches donor0
    obs = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    M = torch.tensor([[1.0, 0.0, 1.0, 1.0]])
    # need R shape (B,K,D)=(1,3,4) with D=4 for chip; pad gamma D
    g_dil4 = torch.zeros(1, 4, 3)
    g_dil4[0, 0] = g_dil[0, 0]
    g_dil4[0, 1] = g_dil[0, 1]
    g_dil4[0, 2] = torch.tensor([0.1, 0.45, 0.45])
    g_dil4[0, 3] = torch.tensor([0.1, 0.45, 0.45])
    maf4 = torch.tensor([0.4, 0.005, 0.4, 0.4])
    paf4 = maf4.clone()
    g_chip = boost_gamma_rare_carriers(
        g_dil4,
        R_chip,
        maf4,
        0.01,
        boost=2.0,
        min_mass=1e-3,
        floor=0.05,
        panel_af=paf4,
        max_frac=0.15,
        obs=obs,
        M_chip=M,
        min_chip_agree=0.05,
    )
    # Site1 rare: should be eligible via chip agree despite tiny γ
    assert float((g_chip[0, 1] * torch.tensor([1.0, 0.0, 0.0])).sum()) > 1e-4
    # Early-return must not skip chip-agree+floor when boost==1 (mild admit path).
    g_floor_only = boost_gamma_rare_carriers(
        g_dil4,
        R_chip,
        maf4,
        0.01,
        boost=1.0,
        min_mass=1e-3,
        floor=0.05,
        panel_af=paf4,
        obs=obs,
        M_chip=M,
        min_chip_agree=0.05,
    )
    assert float((g_floor_only[0, 1] * torch.tensor([1.0, 0.0, 0.0])).sum()) >= 0.05 - 1e-4
    # max_frac clamps post-boost on eligible sites only (not Prefer-DS-native).
    g_cap = boost_gamma_rare_carriers(
        gamma, R, maf, 0.01, boost=8.0, min_mass=1e-4, panel_af=paf, max_frac=0.15
    )
    car_frac = float(g_cap[0, 1, 0].item())
    assert car_frac <= 0.15 + 1e-4
    # Native high carrier mass (ineligible for boost) must not be clamped.
    g_native = torch.tensor([[[0.1, 0.45, 0.45], [0.80, 0.10, 0.10]]])
    g_keep = boost_gamma_rare_carriers(
        g_native,
        R,
        maf,
        0.01,
        boost=1.0,
        min_mass=1.0,  # blocks eligibility
        floor=0.0,
        panel_af=paf,
        max_frac=0.15,
    )
    assert abs(float(g_keep[0, 1, 0].item()) - 0.80) < 1e-5


def test_fb_joint_invariant_pass_on_consistent_messages():
    """Theorem 4.2: constant log∑ αβ across sites when messages are consistent."""
    from ls_gamma_decode import check_fb_joint_invariant

    B, D, K = 2, 5, 3
    log_a = torch.zeros(B, D, K)
    log_b = torch.zeros(B, D, K)
    out = check_fb_joint_invariant(log_a, log_b, tol=1e-5)
    assert out["pass"] == 1.0
    log_b_bad = log_b.clone()
    log_b_bad[:, 0, :] += 5.0
    out_fail = check_fb_joint_invariant(log_a, log_b_bad, tol=1e-3)
    assert out_fail["pass"] == 0.0


def test_mlm_rare_carrier_scale_independent_of_rare_scale_zero():
    """Coupling removed: carrier MLM emit scale is a no-op."""
    from ls_gamma_decode import merge_chip_and_mlm_log_emission

    chip = torch.zeros((1, 2, 3))
    mlm = torch.zeros((1, 2, 3))
    mlm[0, 0, 1] = 4.0
    mlm[0, 1, 1] = 4.0
    M = torch.tensor([[1.0, 0.0, 0.0]])
    maf = torch.tensor([0.4, 0.005, 0.4])
    R = torch.tensor(
        [[[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]],
        dtype=torch.float32,
    )
    paf = torch.tensor([0.4, 0.005, 0.4])
    flat = merge_chip_and_mlm_log_emission(
        chip,
        mlm,
        M,
        mlm_scale=1.0,
        gap_only=True,
        site_maf=maf,
        rare_maf_max=0.01,
        rare_scale=0.0,
        R=R,
        panel_af=paf,
        rare_carrier_scale=0.0,
    )
    car = merge_chip_and_mlm_log_emission(
        chip,
        mlm,
        M,
        mlm_scale=1.0,
        gap_only=True,
        site_maf=maf,
        rare_maf_max=0.01,
        rare_scale=0.0,
        R=R,
        panel_af=paf,
        rare_carrier_scale=0.5,
    )
    assert torch.allclose(flat, chip)
    assert torch.allclose(car, chip)
    # chip site untouched
    assert abs(float(car[0, 0, 0].item())) < 1e-12


def test_soft_rare_carrier_min_mass_skips_dump_carriers():
    from copying_refine_generator import alleles_from_donor_posterior
    from ls_gamma_decode import alleles_from_soft_rare_carrier

    R = torch.zeros(1, 2, 2)
    R[0, 0] = torch.tensor([0.0, 1.0])  # rare carrier
    R[0, 1] = torch.tensor([0.0, 0.0])
    # γ almost entirely on major
    gamma = torch.tensor([[[0.5, 0.5], [1e-6, 1.0 - 1e-6]]])
    maf = torch.tensor([0.4, 0.005])
    paf = torch.tensor([0.4, 0.005])
    soft = alleles_from_donor_posterior(gamma, R)
    forced = alleles_from_soft_rare_carrier(
        gamma, R, maf, 0.01, panel_af=paf, blend=1.0, min_mass=0.0
    )
    gated = alleles_from_soft_rare_carrier(
        gamma, R, maf, 0.01, panel_af=paf, blend=1.0, min_mass=1e-3
    )
    assert abs(float(forced[0, 1].item()) - 1.0) < 1e-5
    assert abs(float(gated[0, 1].item()) - float(soft[0, 1].item())) < 1e-5


def test_suggest_window_buffer_clamps():
    from suggest_train_pos_window import apply_bp_buffer, suggest_window

    core = suggest_window("chr19", 1000, 9000, span=2000)
    _chrom, rest = core.split(":", 1)
    a_s, b_s = rest.split("-", 1)
    a, b = int(a_s), int(b_s)
    expanded = apply_bp_buffer("chr19", 1000, 9000, a, b, 500)
    assert expanded.startswith("chr19:")
    lo_s, hi_s = expanded.split(":")[1].split("-")
    assert int(lo_s) >= 1000
    assert int(hi_s) <= 9000
    assert int(hi_s) - int(lo_s) >= b - a
    same = apply_bp_buffer("chr19", 1000, 9000, a, b, 0)
    assert same == f"chr19:{a}-{b}"


def test_expand_region_window_adds_impute_flanks():
    """Ideal smoke TRAIN_POS = Job C core ± buffer (not locked to core)."""
    from suggest_train_pos_window import expand_region_window

    core = "chr7:102000000-105000000"
    expanded = expand_region_window(core, 5000000)
    assert expanded.startswith("chr7:")
    _, rest = expanded.split(":", 1)
    lo_s, hi_s = rest.split("-", 1)
    lo, hi = int(lo_s), int(hi_s)
    assert lo == 102000000 - 5000000
    assert hi == 105000000 + 5000000
    same = expand_region_window(core, 0)
    assert same == core


def test_suggest_prefers_vcf_contig_over_map_chr_prefix():
    """Map may say chr19 while chip VCF contig is 19 — bcftools -r must match VCF."""
    import tempfile
    from pathlib import Path

    from suggest_train_pos_window import extent_from_map, extent_from_vcf

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        mp = root / "map.txt"
        vp = root / "chip.vcf"
        mp.write_text(
            "chr19 1000 0.0\nchr19 2000 0.1\nchr19 5000 0.2\n",
            encoding="utf-8",
        )
        vp.write_text(
            "##fileformat=VCFv4.2\n"
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n"
            "19\t1500\t.\tA\tG\t.\tPASS\t.\tGT\t0/0\n"
            "19\t4000\t.\tC\tT\t.\tPASS\t.\tGT\t0/1\n",
            encoding="utf-8",
        )
        m_chrom, m_lo, m_hi = extent_from_map(str(mp))
        v_chrom, v_lo, v_hi = extent_from_vcf(str(vp))
        assert m_chrom == "chr19"
        assert v_chrom == "19"
        chrom = v_chrom
        lo = max(m_lo, v_lo)
        hi = min(m_hi, v_hi)
        assert chrom == "19"
        assert lo == 1500
        assert hi == 4000


def _two_cluster_rare_panel(n: int = 8, d: int = 32, h: int = 16):
    """Left IBS + right IBS; rare near the right cluster (MAF=2/H)."""
    ref = torch.zeros((h, d), dtype=torch.float32)
    ref[0, 0:12] = 1.0
    ref[1, 28:32] = 1.0
    ref[1, 22] = 1.0
    ref[2, 22] = 1.0
    query = torch.zeros((n, d), dtype=torch.float32)
    mask = torch.zeros((n, d), dtype=torch.float32)
    truth = torch.zeros((n, d), dtype=torch.float32)
    query[:, 0:12] = 1.0
    mask[:, 0:12] = 1.0
    mask[:, 28:32] = 1.0
    # First half: mosaic (left + right chip) and carries the rare
    n_m = max(1, n // 2)
    query[:n_m, 28:32] = 1.0
    truth[:n_m] = ref[1]
    truth[:n_m, 0:12] = 1.0
    # Second half: left-only, major at rare
    truth[n_m:] = ref[0]
    return ref, query, mask, truth, 22


def test_state_slots_ibd_gate_skips_weaker_carrier():
    """Global chip IBS can prefer the major hap; do not paste a weaker rare carrier."""
    from ls_gamma_decode import append_rare_carrier_hmm_states
    from pbwt import get_representative_haps

    leak = [k for k in list(os.environ) if k.startswith(("GINC_PBWT", "GINC_LS_"))]
    saved = {k: os.environ.pop(k) for k in leak}
    ref, query, mask, _truth, rare_j = _two_cluster_rare_panel()
    n, d = int(query.shape[0]), int(query.shape[1])
    maf = torch.minimum(ref.mean(0), 1.0 - ref.mean(0))
    pbwt_gp = {
        "pbwt_rare_inject": "0",
        "pbwt_inject_chip_mask": mask,
        "pbwt_rare_reward_weight": 0.0,
        "pbwt_local_union": "0",
        "pbwt_rare_depth": 0,
    }
    r = get_representative_haps(
        ref, query, [(0, d)], K_per_block=1, ginc_params=pbwt_gp
    )
    try:
        out = append_rare_carrier_hmm_states(
            r, ref, query, mask, maf, maf_max=0.2, n_slots=1, ginc_params={}
        )
        # Left-only half: major hap wins chip IBS — extra state must not be ALT.
        left = out[n // 2 :]
        extra_alt = (
            float(left[:, -1, rare_j].max().item())
            if int(left.shape[1]) > 1
            else 0.0
        )
        assert extra_alt < 0.5
    finally:
        for k, v in saved.items():
            os.environ[k] = v


def test_state_slots_local_ibd_adds_mosaic_carrier():
    """DIST_POW local chip-IBD adds the right-cluster carrier; left-only stays major."""
    from ls_gamma_decode import append_rare_carrier_hmm_states
    from pbwt import get_representative_haps

    leak = [k for k in list(os.environ) if k.startswith(("GINC_PBWT", "GINC_LS_"))]
    saved = {k: os.environ.pop(k) for k in leak}
    ref, query, mask, _truth, rare_j = _two_cluster_rare_panel()
    n, d = int(query.shape[0]), int(query.shape[1])
    maf = torch.minimum(ref.mean(0), 1.0 - ref.mean(0))
    pbwt_gp = {
        "pbwt_rare_inject": "0",
        "pbwt_inject_chip_mask": mask,
        "pbwt_rare_reward_weight": 0.0,
        "pbwt_local_union": "0",
        "pbwt_rare_depth": 0,
    }
    r = get_representative_haps(
        ref, query, [(0, d)], K_per_block=1, ginc_params=pbwt_gp
    )
    try:
        out = append_rare_carrier_hmm_states(
            r,
            ref,
            query,
            mask,
            maf,
            maf_max=0.2,
            n_slots=1,
            ginc_params={
                "ls_rare_uncov_dist_pow": 1.0,
                "ls_rare_uncov_radius": 8,
                "ls_rare_uncov_margin": 0.0,
            },
        )
        assert int(out.shape[1]) == 2
        mosaic = out[: n // 2]
        left = out[n // 2 :]
        assert float(mosaic[:, -1, rare_j].min().item()) > 0.5
        assert float(left[:, -1, rare_j].max().item()) < 0.5
    finally:
        for k, v in saved.items():
            os.environ[k] = v


def test_cap_topk_prefer_tail_keeps_inject():
    """Naive [:, :k_max] drops post-union inject; prefer-tail must keep it."""
    from pbwt_cover import (
        cap_topk_prefer_tail,
        reserve_k_max_for_inject,
    )

    assert reserve_k_max_for_inject(384, 42, 128) == 342
    assert reserve_k_max_for_inject(384, 42, 384) == 384
    assert reserve_k_max_for_inject(None, 42, 128) is None
    # Saturated union (K=4) then append inject ids 90,91 → need keep tail under cap=4.
    pre = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
    post = torch.cat(
        [pre, torch.tensor([[90, 91]], dtype=torch.long)], dim=1
    )
    naive = post[:, :4]
    assert 90 not in {int(x) for x in naive[0].tolist()}
    capped, kept, dropped = cap_topk_prefer_tail(post, k_pre=4, k_max=4)
    assert int(capped.shape[1]) == 4
    assert kept == 2
    assert dropped == 0
    assert {int(x) for x in capped[0].tolist()} >= {90, 91}
    # Already under cap: no drop.
    ok, k2, d2 = cap_topk_prefer_tail(post, k_pre=4, k_max=8)
    assert int(ok.shape[1]) == 6 and k2 == 2 and d2 == 0


def test_span_has_typed_chip():
    from pbwt_cover import span_has_typed_chip

    mask = torch.zeros((2, 8), dtype=torch.float32)
    mask[:, 0:2] = 1.0
    mask[:, 6:8] = 1.0
    assert span_has_typed_chip(None, 3, 5)
    assert span_has_typed_chip(mask, 0, 2)
    assert not span_has_typed_chip(mask, 3, 6)


def test_split_leftover_for_storerare():
    from pbwt_cover import split_leftover_for_storerare

    saved = os.environ.pop("GINC_PBWT_STORERARE_LEFTOVER_FRAC", None)
    try:
        assert split_leftover_for_storerare(1, 10, True) == 1
        assert split_leftover_for_storerare(2, 10, True) == 2
        # Ideal local-union dump_frac default 0.25
        assert split_leftover_for_storerare(64, 64, True) == 16
        assert split_leftover_for_storerare(64, 64, False) == 64
        assert split_leftover_for_storerare(3, 10, True) == 2
        assert split_leftover_for_storerare(0, 10, True) == 0
        # Explicit legacy half
        assert (
            split_leftover_for_storerare(
                64, 64, True, ginc_params={"pbwt_storerare_leftover_frac": 0.5}
            )
            == 32
        )
        # Ideal dump_frac=0.25 → more leftover for rare-IBS
        assert (
            split_leftover_for_storerare(
                64, 64, True, ginc_params={"pbwt_storerare_leftover_frac": 0.25}
            )
            == 16
        )
        assert union_leftover_budget_ideal_frac()
    finally:
        if saved is None:
            os.environ.pop("GINC_PBWT_STORERARE_LEFTOVER_FRAC", None)
        else:
            os.environ["GINC_PBWT_STORERARE_LEFTOVER_FRAC"] = saved


def union_leftover_budget_ideal_frac():
    from pbwt_cover import union_leftover_budget

    # dump_frac alone → Ideal ibs default 0.75 of remainder when union on
    d, i, c = union_leftover_budget(
        640, True, True, True, ginc_params={"pbwt_storerare_leftover_frac": 0.25}
    )
    assert (d, i, c) == (160, 360, 120)
    # Explicit equal IBS/chip after dump
    d, i, c = union_leftover_budget(
        640,
        True,
        True,
        True,
        ginc_params={
            "pbwt_storerare_leftover_frac": 0.25,
            "pbwt_union_ibs_frac": 0.5,
        },
    )
    assert (d, i, c) == (160, 240, 240)
    # Ideal: dump 0.25 + ibs 0.75 of remainder
    d, i, c = union_leftover_budget(
        640,
        True,
        True,
        True,
        ginc_params={
            "pbwt_storerare_leftover_frac": 0.25,
            "pbwt_union_ibs_frac": 0.75,
        },
    )
    assert (d, i, c) == (160, 360, 120)
    return True


def test_uniform_keep_coords_hits_isolated_mid():
    from pbwt_cover import uniform_keep_coords, uniform_keep_sites

    js = [4, 6, 8, 10, 12, 20, 36]
    by_idx = uniform_keep_sites(js, 3)
    by_j = uniform_keep_coords(js, 3)
    assert 20 not in by_idx
    assert 20 in by_j
    assert 4 in by_j and 36 in by_j


def test_union_leftover_budget():
    from pbwt_cover import leftover_union_slots, union_leftover_budget

    saved_dump = os.environ.pop("GINC_PBWT_STORERARE_LEFTOVER_FRAC", None)
    saved_ibs = os.environ.pop("GINC_PBWT_UNION_IBS_FRAC", None)
    try:
        assert union_leftover_budget(None, True, True, True) == (None, None, None)
        assert union_leftover_budget(1, True, True, True) == (0, 1, 0)
        assert union_leftover_budget(1, True, False, True) == (1, 0, 0)
        # Ideal local-union defaults: dump 0.25, ibs 0.75 of remainder.
        assert union_leftover_budget(64, True, True, True) == (16, 36, 12)
        assert union_leftover_budget(2, True, True, True) == (2, 0, 0)
        # Explicit legacy equal split.
        assert union_leftover_budget(
            64,
            True,
            True,
            True,
            ginc_params={
                "pbwt_storerare_leftover_frac": 0.5,
                "pbwt_union_ibs_frac": 0.5,
            },
        ) == (32, 16, 16)
        assert union_leftover_budget(
            64,
            True,
            True,
            True,
            ginc_params={"pbwt_union_ibs_frac": 0.75},
        ) == (16, 36, 12)
        # Smoke Ideal: global K=128, K_max=768 → local-union budget (IMPUTE-like).
        assert leftover_union_slots(128, {"k_max": 768}) == 640
        # Old mistaken K=256/384 starved local vs 128/768.
        assert leftover_union_slots(256, {"k_max": 384}) == 128
        assert leftover_union_slots(128, {"k_max": 768}) > leftover_union_slots(
            256, {"k_max": 384}
        )
        assert leftover_union_slots(128, {"k_max": 128}) == 0
    finally:
        if saved_dump is None:
            os.environ.pop("GINC_PBWT_STORERARE_LEFTOVER_FRAC", None)
        else:
            os.environ["GINC_PBWT_STORERARE_LEFTOVER_FRAC"] = saved_dump
        if saved_ibs is None:
            os.environ.pop("GINC_PBWT_UNION_IBS_FRAC", None)
        else:
            os.environ["GINC_PBWT_UNION_IBS_FRAC"] = saved_ibs
    assert leftover_union_slots(200, {"k_max": 128}) == 0


def test_store_rare_depth_appends_without_global_union():
    from pbwt import get_representative_haps

    # H=6 so two carriers at site 6 have MAF=2/6 < 0.4
    d, h = 12, 6
    ref = torch.zeros((h, d), dtype=torch.float32)
    ref[0, 0:4] = 1.0
    ref[1, 6] = 1.0
    ref[2, 6] = 1.0
    query = torch.zeros((1, d), dtype=torch.float32)
    query[0, 0:4] = 1.0
    mask = torch.zeros((1, d), dtype=torch.float32)
    mask[0, 0:4] = 1.0
    gp = {
        "pbwt_local_union": "0",
        "pbwt_rare_depth": 2,
        "pbwt_union_window_sites": 2,
        "pbwt_rare_inject": "0",
        "pbwt_inject_chip_mask": mask,
        "pbwt_cover_maf_max": 0.4,
        "pbwt_rare_reward_weight": 0.0,
    }
    r = get_representative_haps(
        ref, query, [(0, d)], K_per_block=1, ginc_params=gp
    )
    assert int(r.shape[1]) >= 2
    # Carrier of the rare site must be in the HMM state set
    assert bool((r[0, :, 6] >= 0.5).any().item())


def test_store_rare_sites_include_singleton_carriers():
    from pbwt_cover import rare_store_sites, store_rare_neighbor_ids

    ref = torch.zeros((6, 5), dtype=torch.float32)
    ref[0, 2] = 1.0
    assert 2 in rare_store_sites(ref, maf_max=0.4)
    ref[1, 2] = 1.0
    assert 2 in rare_store_sites(ref, maf_max=0.4)
    ids = store_rare_neighbor_ids(ref, rare_depth=1, maf_max=0.4, window_sites=0)
    assert 0 in ids and 1 in ids


def test_rare_mmse_uses_soft_when_covered():
    from ls_gamma_decode import decode_from_gamma

    R = torch.tensor(
        [[[0.0, 0.0, 1.0], [1.0, 1.0, 0.0]]],
        dtype=torch.float32,
    )
    gamma = torch.tensor(
        [[[0.6, 0.4], [0.55, 0.45], [0.7, 0.3]]],
        dtype=torch.float32,
    )
    maf = torch.tensor([0.4, 0.4, 0.01])
    hard = decode_from_gamma(gamma, R, "rare_map", site_maf=maf, rare_maf_max=0.05)
    mmse = decode_from_gamma(
        gamma,
        R,
        "rare_map",
        site_maf=maf,
        rare_maf_max=0.05,
        rare_mmse=True,
    )
    soft = decode_from_gamma(gamma, R, "soft")
    assert float(hard[0, 2].item()) == 1.0
    assert abs(float(mmse[0, 2].item()) - float(soft[0, 2].item())) < 1e-5
    assert float(mmse[0, 0].item()) == float(soft[0, 0].item())


def test_gamma_false_dump_cover_is_uncovered():
    """storeRare dump hap in TopK with no γ mass must not count as cover."""
    from ls_gamma_decode import topk_minor_cover_mask

    R = torch.tensor(
        [[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]],
        dtype=torch.float32,
    )
    maf = torch.tensor([0.4, 0.4, 0.01])
    panel_af = torch.tensor([0.4, 0.4, 0.01])
    gamma = torch.tensor(
        [[[0.5, 0.5], [0.5, 0.5], [0.99, 0.01]]],
        dtype=torch.float32,
    )
    presence = topk_minor_cover_mask(R, maf, 0.05, panel_af=panel_af)
    usable = topk_minor_cover_mask(
        R, maf, 0.05, panel_af=panel_af, gamma=gamma
    )
    assert bool(presence[0, 2].item())
    assert not bool(usable[0, 2].item())


def test_mmse_cover_uses_panel_af_not_topk_af():
    """Union/slots can make TopK AF=1; panel minor (allele 1) is still covered."""
    from ls_gamma_decode import topk_minor_cover_mask

    R = torch.tensor(
        [[[0.0, 0.0, 1.0], [1.0, 1.0, 1.0]]],
        dtype=torch.float32,
    )
    maf = torch.tensor([0.4, 0.4, 0.01])
    panel_af = torch.tensor([0.4, 0.4, 0.01])
    flipped = topk_minor_cover_mask(R, maf, 0.05)
    fixed = topk_minor_cover_mask(R, maf, 0.05, panel_af=panel_af)
    assert not bool(flipped[0, 2].item())
    assert bool(fixed[0, 2].item())


def test_rare_mmse_stays_hard_when_uncovered():
    from ls_gamma_decode import decode_from_gamma

    R = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]]],
        dtype=torch.float32,
    )
    gamma = torch.tensor(
        [[[0.6, 0.4], [0.55, 0.45], [0.7, 0.3]]],
        dtype=torch.float32,
    )
    maf = torch.tensor([0.4, 0.4, 0.01])
    hard = decode_from_gamma(gamma, R, "rare_map", site_maf=maf, rare_maf_max=0.05)
    mmse = decode_from_gamma(
        gamma,
        R,
        "rare_map",
        site_maf=maf,
        rare_maf_max=0.05,
        rare_mmse=True,
    )
    assert float(mmse[0, 2].item()) == float(hard[0, 2].item())


def test_union_k_max_falls_back_to_pbwt_k_max():
    from pbwt_cover import resolve_local_union_params

    knobs = resolve_local_union_params({"pbwt_k_max": 7, "pbwt_union_k_max": ""})
    assert knobs["k_max"] == 7


def test_local_union_keeps_last_chip_site():
    from pbwt_cover import local_union_selection_sites

    chip = torch.zeros(20)
    chip[0:10] = 1.0
    chip[18:20] = 1.0
    picked = local_union_selection_sites(
        20, chip, None, None, modulo_sites=8, window_sites=3
    )
    assert 19 in picked


def test_union_window_is_not_chip_stride():
    from pbwt_cover import local_union_selection_sites

    chip = torch.ones(20)
    picked = local_union_selection_sites(
        20, chip, None, None, modulo_sites=None, window_sites=8
    )
    assert picked == list(range(20))


def test_weighted_chip_agree_batch_matches_per_site():
    """Batched DIST_POW GEMM must equal one-center scores (Alliance speed path)."""
    from ls_gamma_decode import (
        resolve_uncov_agree_batch,
        weighted_chip_panel_agree,
    )

    n, d, h = 4, 20, 6
    ref = torch.randint(0, 2, (h, d)).float()
    obs = torch.randint(0, 2, (n, d)).float()
    chip = torch.zeros((n, d))
    chip[:, 0:6] = 1.0
    maf = torch.full((d,), 0.2)
    maf[0:6] = 0.02
    lo, hi = 0, d
    js = torch.tensor([8, 12, 16], dtype=torch.long)
    batched = weighted_chip_panel_agree(
        obs, chip, ref, maf, lo, hi, js, 1.0, 1.0
    )
    assert tuple(batched.shape) == (3, n, h)
    for bi, j in enumerate(js.tolist()):
        one = weighted_chip_panel_agree(
            obs, chip, ref, maf, lo, hi, j, 1.0, 1.0
        )
        assert torch.allclose(batched[bi], one, atol=1e-5)
    b = resolve_uncov_agree_batch(100, n, h, {"ls_uncov_agree_batch": 8})
    assert b == 8
    auto = resolve_uncov_agree_batch(100, n, h, {})
    assert 1 <= auto <= 100


def test_impute_buffer_bp_from_launch():
    from pathlib import Path

    from suggest_train_pos_window import impute_buffer_bp, resolve_smoke_bp_buffer

    launch = Path(__file__).resolve().parents[1] / "other_tools" / "launch_function.sh"
    bp = impute_buffer_bp(str(launch))
    assert bp > 0
    text = launch.read_text(encoding="utf-8", errors="replace")
    assert f"BUFFER={bp}" in text or f"BUFFER={bp}." in text
    saved = os.environ.pop("GINC_SMOKE_BP_BUFFER", None)
    saved_ib = os.environ.pop("GINC_IMPUTE_BUFFER_BP", None)
    try:
        assert resolve_smoke_bp_buffer(explicit=0) == 0
        assert resolve_smoke_bp_buffer(explicit=None, launch_path=str(launch)) == bp
        os.environ["GINC_SMOKE_BP_BUFFER"] = "12345"
        assert resolve_smoke_bp_buffer(explicit=None, launch_path=str(launch)) == 12345
        os.environ.pop("GINC_SMOKE_BP_BUFFER", None)
        # Env escape when launch file path is wrong / missing on Alliance.
        os.environ["GINC_IMPUTE_BUFFER_BP"] = "5000000"
        assert impute_buffer_bp() == 5000000
    finally:
        if saved is None:
            os.environ.pop("GINC_SMOKE_BP_BUFFER", None)
        else:
            os.environ["GINC_SMOKE_BP_BUFFER"] = saved
        if saved_ib is None:
            os.environ.pop("GINC_IMPUTE_BUFFER_BP", None)
        else:
            os.environ["GINC_IMPUTE_BUFFER_BP"] = saved_ib


def test_rare_uncov_alliance_dist_pow_many_sites():
    """Ideal Alliance knobs: radius_ultra=0, dist_pow=1, many rare sites.

    Old path allocated one (N,H) per ultra site and OOM'd after LS (block 2).
    """
    from ls_gamma_decode import rare_uncov_allele_fill

    n, k, d, h = 6, 2, 48, 12
    ref = torch.zeros((h, d), dtype=torch.float32)
    ref[0, 0:8] = 1.0
    ref[1, 0:8] = 1.0
    ref[2, 0:8] = 1.0
    ref[3, 0:8] = 1.0
    for j in range(10, 40):
        ref[2, j] = 1.0
        ref[3, j] = 1.0
    hat = torch.zeros((n, d), dtype=torch.float32)
    r = torch.zeros((n, k, d), dtype=torch.float32)
    r[:, 0] = ref[0]
    r[:, 1] = ref[1]
    obs = torch.zeros((n, d), dtype=torch.float32)
    obs[:, 0:8] = 1.0
    mask = torch.zeros((n, d), dtype=torch.float32)
    mask[:, 0:8] = 1.0
    maf = torch.full((d,), 0.4)
    maf[10:40] = 0.005
    gp = {
        "ls_rare_uncov_radius": 64.0,
        "ls_rare_uncov_radius_ultra": 0.0,
        "ls_rare_uncov_maf_ultra": 0.01,
        "ls_rare_uncov_margin": 0.0,
        "ls_rare_uncov_rescue": True,
        "ls_rare_uncov_soft": False,
        "ls_rare_uncov_chip_maf_pow": 1.0,
        "ls_rare_uncov_dist_pow": 1.0,
        "ls_rare_uncov_nc_pool": "panel",
    }
    out = rare_uncov_allele_fill(
        hat, r, ref, obs, mask, maf, maf_max=0.01, ginc_params=gp
    )
    assert tuple(out.shape) == (n, d)
    # Carrier hap2 matches chip; full-block ultra + dist_pow must still fill.
    assert float(out[:, 20].mean().item()) > 0.5


if __name__ == "__main__":
    test_is_ls_gamma_eval_mode()
    test_auto_ls_eval_batch_cpu_and_bytes()
    test_merge_mlm_emission_gap_only()
    test_merge_mlm_emission_rare_scale_zero()
    test_merge_mlm_emission_rare_covered_only()
    test_i4_rare_scale_python_default_zero()
    test_i6_interp_default_bridge()
    test_chip_emission_flat_off_chip()
    test_ls_gamma_copies_donor_across_gap()
    test_effective_recomb_rate_cm_to_morgan()
    test_ls_gamma_realistic_cm_gap_needs_morgan()
    test_collapse_delta_to_sites_sums_intervals()
    test_interpolate_gamma_linear_and_nearest()
    test_bridge_gamma_allows_jump_mass_mid_gap()
    test_bridge_gamma_prefix_diffuses_before_first_chip()
    test_chip_hmm_bridge_default_lifts_rare_in_recomb_gap()
    test_chip_hmm_single_chip_bridge_diffuses_flanks()
    test_chip_hmm_copies_donor_across_gap()
    test_chip_hmm_auto_on_when_emit_zero()
    test_chip_hmm_bridge_honors_mlm_emit_on_gaps()
    test_pin_observed_chip_alleles()
    test_ls_gamma_pins_chip_sites()
    test_cover_maf_follows_ls_rare_map_maf_max()
    test_next_k_on_cover_miss()
    test_estimate_p_cover_and_resolve_k()
    test_inject_setcover_prefers_multi_site_carrier()
    test_inject_rare_carriers_raises_cover()
    test_inject_prefers_uncovered_under_max_sites()
    test_inject_site_ibd_picks_matching_carrier()
    test_inject_ibd_radius_ignores_distant_chip()
    test_pbwt_missing_scale_uses_chip_mask()
    test_visible_cuda_count_defaults_to_one_device()
    test_chip_agree_picks_ibs_match()
    test_inject_maf_pow_prefers_ultra_rare()
    test_decode_modes_soft_vs_map()
    test_rare_map_carrier_only_prefers_minor_donor()
    test_rare_carrier_ibd_emit_prefers_matching_donor()
    test_ibd_augment_picks_chip_match()
    test_panel_ref_for_uncov_keeps_rare_carriers()
    test_store_rare_local_l_is_depth_not_chip_k()
    test_gather_topk_reps_chunks_when_t_le_batch_size()
    test_pad_rep_haps_aligns_union_k_across_batches()
    test_outer_pbwt_batch_preserves_per_target_k_real()
    test_pbwt_pad_slots_masked_in_soft_ls()
    test_ld_merge_rerank_keeps_rare_and_shrinks_core()
    test_rare_ibs_merge_before_chip_keeps_deep_neighbor()
    test_rare_hmm_k_pick_env_wins_when_gp_zero()
    test_rare_hmm_agree_device_resolve_and_gpu_cpu_parity()
    test_append_rare_carrier_states_prefers_chip_ibd()
    test_append_slots_use_radius_ultra_like_uncov()
    test_rare_hmm_states_copies_uncovered_carrier()
    test_chip_agree_rare_slots_keeps_chip_core()
    test_chip_agree_rare_gap_bonus_lifts_carriers()
    test_reweight_gamma_by_chip_ibs_prefers_matched_donors()
    test_soft_rare_carrier_mmse_renorms_onto_carriers()
    test_boost_gamma_rare_carriers_lifts_carrier_mass()
    test_fb_joint_invariant_pass_on_consistent_messages()
    test_mlm_rare_carrier_scale_independent_of_rare_scale_zero()
    test_soft_rare_carrier_min_mass_skips_dump_carriers()
    test_suggest_window_buffer_clamps()
    test_expand_region_window_adds_impute_flanks()
    test_suggest_prefers_vcf_contig_over_map_chr_prefix()
    test_state_slots_ibd_gate_skips_weaker_carrier()
    test_state_slots_local_ibd_adds_mosaic_carrier()
    test_span_has_typed_chip()
    test_split_leftover_for_storerare()
    test_uniform_keep_coords_hits_isolated_mid()
    test_union_leftover_budget()
    test_store_rare_depth_appends_without_global_union()
    test_store_rare_sites_include_singleton_carriers()
    test_rare_mmse_uses_soft_when_covered()
    test_gamma_false_dump_cover_is_uncovered()
    test_mmse_cover_uses_panel_af_not_topk_af()
    test_rare_mmse_stays_hard_when_uncovered()
    test_union_k_max_falls_back_to_pbwt_k_max()
    test_local_union_keeps_last_chip_site()
    test_union_window_is_not_chip_stride()
    test_rare_uncov_alliance_dist_pow_many_sites()
    test_weighted_chip_agree_batch_matches_per_site()
    test_impute_buffer_bp_from_launch()
    print("OK ls_gamma + cover unit tests")
