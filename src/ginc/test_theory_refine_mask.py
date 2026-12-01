"""Unit tests for theory top-β refine mask helpers."""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import (
    ImputeHaplotypeQC,
    blend_refine_export,
    build_theory_refine_mask,
    copy_disagreement_score,
    select_hap_qc_mask,
    topk_fraction_mask,
    _normalize_theory_beta,
)


def test_copy_hard_matches_layer_c():
    targets = torch.tensor([[0.0, 1.0, 0.0, 1.0]], dtype=torch.float32)
    R = torch.tensor(
        [
            [
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 1.0, 0.0],
            ]
        ],
        dtype=torch.float32,
    )
    qc = ImputeHaplotypeQC(consensus_margin=0.5)
    layer_c = qc._layer_c_consensus_disagree(targets, R)
    hard = copy_disagreement_score(targets, R, mode="hard", consensus_margin=0.5)
    assert torch.equal(hard, layer_c)
    soft = copy_disagreement_score(targets, R, mode="soft")
    assert soft.shape == targets.shape
    assert float(soft.min()) >= 0.0 and float(soft.max()) <= 1.0
    print("OK test_copy_hard_matches_layer_c")


def test_topk_fraction_per_hap():
    score = torch.tensor(
        [
            [0.1, 0.9, 0.8, 0.2, 0.7, 0.0],
            [0.5, 0.4, 0.3, 0.2, 0.1, 0.0],
        ]
    )
    eligible = torch.ones_like(score)
    eligible[:, -1] = 0.0
    mask = topk_fraction_mask(
        score, eligible, beta=0.4, per_haplotype=True, score_floor=0.0, force_fill=False
    )
    # 5 eligible; scores > 0 → row0 has 5 positive, k=ceil(0.4*5)=2
    assert int(mask[0].sum().item()) == 2
    assert float(mask[0, 1]) == 1.0 and float(mask[0, 2]) == 1.0
    assert float(mask[:, -1].sum()) == 0.0
    print("OK test_topk_fraction_per_hap")


def test_topk_no_force_fill_on_zero_scores():
    score = torch.zeros(2, 10)
    eligible = torch.ones_like(score)
    mask = topk_fraction_mask(
        score, eligible, beta=0.5, score_floor=0.0, force_fill=False
    )
    assert float(mask.sum()) == 0.0
    mask_fill = topk_fraction_mask(
        score, eligible, beta=0.5, score_floor=0.0, force_fill=True
    )
    assert int(mask_fill[0].sum().item()) == 5
    print("OK test_topk_no_force_fill_on_zero_scores")


def test_normalize_beta_percent():
    assert abs(_normalize_theory_beta(10) - 0.10) < 1e-9
    assert abs(_normalize_theory_beta(0.10) - 0.10) < 1e-9
    assert abs(_normalize_theory_beta(100) - 1.0) < 1e-9
    print("OK test_normalize_beta_percent")


def test_build_theory_refine_mask_budget():
    N, K, D = 2, 4, 20
    targets = (torch.rand(N, D) > 0.5).float()
    R = (torch.rand(N, K, D) > 0.5).float()
    m_imp = torch.ones(N, D)
    m_chip = torch.zeros(N, D)
    m_chip[:, :2] = 1.0
    tool = torch.linspace(0.05, 1.0, D).unsqueeze(0).expand(N, D).clone()
    beta = 0.10
    qc_mask, S, s_tool, s_copy = build_theory_refine_mask(
        targets,
        R,
        m_imp,
        m_chip,
        tool_suspicion=tool,
        copy_mode="hard",
        copy_lambda=1.0,
        beta=beta,
        per_haplotype=True,
        force_fill=False,
    )
    assert float(qc_mask[:, :2].sum()) == 0.0
    n_elig = int(((m_imp > 0.5) & (m_chip <= 0.5)).sum(dim=1)[0].item())
    k_exp = max(1, int(torch.ceil(torch.tensor(beta * n_elig)).item()))
    assert int(qc_mask[0].sum().item()) == k_exp
    assert s_tool.shape == targets.shape and s_copy.shape == targets.shape
    print("OK test_build_theory_refine_mask_budget")


def test_select_theory_mode_no_random_unmask():
    N, K, D = 3, 5, 40
    x = (torch.rand(N, D) > 0.5).float()
    R = (torch.rand(N, K, D) > 0.5).float()
    AF = torch.full((D,), 0.2)
    M_imp = torch.ones(N, D)
    M_chip = torch.zeros(N, D)
    tool = torch.rand(N, D) * 0.5 + 0.1
    params = {
        "hap_qc_mask_mode": "theory_topk",
        "hap_qc_theory_beta": 0.10,
        "hap_qc_copy_lambda": 1.0,
        "hap_qc_copy_mode": "hard",
        "hap_qc_random_unmask_to_target": True,
        "hap_qc_reliable_target_pct": 99.0,
        "hap_qc_verbose": False,
        "hap_qc_theory_force_fill": False,
    }
    mask, pct, name, kwargs = select_hap_qc_mask(
        x, R, AF, M_imp, M_chip, params, device="cpu", verbose=False, tool_suspicion=tool
    )
    assert name == "theory_topk"
    assert "random_unmask" not in name
    n_elig = int(M_imp.sum().item())
    n_q = int((mask > 0.5).sum().item())
    assert n_q <= int(np_ceil_beta(0.10, n_elig)) + N  # per-hap ceil slack
    assert kwargs["n_Q"] == n_q
    print("OK test_select_theory_mode_no_random_unmask", f"pct={pct:.2f} n_q={n_q}")


def np_ceil_beta(beta, n_elig):
    import math
    return int(math.ceil(beta * n_elig))


def test_tool_only_empty_without_tool():
    N, K, D = 2, 4, 20
    x = (torch.rand(N, D) > 0.5).float()
    R = (torch.rand(N, K, D) > 0.5).float()
    AF = torch.full((D,), 0.2)
    params = {
        "hap_qc_mask_mode": "theory_topk",
        "hap_qc_tool_confidence_only": True,
        "hap_qc_verbose": False,
    }
    mask, pct, name, kwargs = select_hap_qc_mask(
        x, R, AF, torch.ones(N, D), torch.zeros(N, D), params, "cpu", False, None
    )
    assert float(mask.sum()) == 0.0
    assert "empty" in name
    print("OK test_tool_only_empty_without_tool")


def test_blend_refine_export():
    beagle = torch.zeros(2, 3)
    refine = torch.ones(2, 3)
    mask = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    out = blend_refine_export(beagle, refine, mask, blend=0.5, mode="replace")
    assert float(out[0, 0]) == 0.5
    assert float(out[0, 1]) == 0.0
    assert float(out[1, 1]) == 0.5
    # confidence_gate: refine at 0.5 peak is not stricter than beagle 0 → keep beagle
    # (Beagle at 0 has |p-0.5|=0.5; soft 0.5 has peak 0.)
    soft = torch.full((2, 3), 0.5)
    out_g = blend_refine_export(beagle, soft, mask, mode="confidence_gate")
    assert float(out_g[0, 0]) == 0.0
    peaked = torch.ones(2, 3)
    out_p = blend_refine_export(beagle, peaked, mask, mode="confidence_gate")
    assert float(out_p[0, 0]) == 1.0
    # Unpeaked Beagle (0.5): margin compares against peak 0.
    flat_b = torch.full((2, 3), 0.5)
    mild = torch.full((2, 3), 0.6)  # peak 0.1 < 0.15 margin
    out_m = blend_refine_export(
        flat_b, mild, mask, mode="confidence_gate", conf_margin=0.15
    )
    assert abs(float(out_m[0, 0]) - 0.5) < 1e-6
    strong = torch.full((2, 3), 0.9)  # peak 0.4 >= 0.15
    out_s = blend_refine_export(
        flat_b, strong, mask, mode="confidence_gate", conf_margin=0.15
    )
    assert abs(float(out_s[0, 0]) - 0.9) < 1e-5
    # Beagle hard-0 already peak 0.5 — refine 0.9 (peak 0.4) loses; keep Beagle.
    out_hard = blend_refine_export(
        beagle, strong, mask, mode="confidence_gate", conf_margin=0.15
    )
    assert abs(float(out_hard[0, 0])) < 1e-6
    print("OK test_blend_refine_export")


if __name__ == "__main__":
    test_copy_hard_matches_layer_c()
    test_topk_fraction_per_hap()
    test_topk_no_force_fill_on_zero_scores()
    test_normalize_beta_percent()
    test_build_theory_refine_mask_budget()
    test_select_theory_mode_no_random_unmask()
    test_tool_only_empty_without_tool()
    test_blend_refine_export()
    print("all theory mask tests passed")
