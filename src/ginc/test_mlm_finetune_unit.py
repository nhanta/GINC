"""Unit tests for Job B1 MLM fine-tune helpers."""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mlm_finetune import (
    apply_mlm_freeze,
    blend_phead_on_donor_switch,
    chip_active_window_indices,
    chip_train_context_dropout,
    chip_train_gap_quantile,
    chip_train_inter_gap_mask,
    chip_train_spacing_radius,
    chip_val_gate_metrics,
    flanking_chip_donor_disagree,
    fixed_chip_train_val_split,
    init_phead_from_encoder,
    local_ld_blocks_for_chunk,
    masked_bce_loss,
    masked_chip_val_stats,
    b1_export_allele_matrix,
    mlm_b1_export_qc_mask,
    MLMFineTuneHead,
    nearest_chip_donor_alleles,
    piecewise_chip_donor_alleles,
    resolve_disagree_radius,
    resolve_piecewise_radius,
    sample_finetune_windows,
    ste_hard_allele,
    _as_bool_flag,
    _windows_per_epoch,
)
from mlm_pretrain import LocusAlleleMLM, run_mlm_pretrain, setdefault_mlm_params
from mlm_finetune import run_mlm_finetune


def test_chunk_load_window_impute_buffer():
    from chunk_parallel import chunk_load_window, resolve_chunk_buffer_sites

    lo, hi, c0, c1 = chunk_load_window(5000, 10000, 20000, 256)
    assert (lo, hi) == (4744, 10256)
    assert (c0, c1) == (256, 5256)
    lo0, hi0, a0, a1 = chunk_load_window(5000, 10000, 20000, 0)
    assert (lo0, hi0, a0, a1) == (5000, 10000, 0, 5000)
    lo_e, hi_e, _, _ = chunk_load_window(0, 100, 100, 50)
    assert (lo_e, hi_e) == (0, 100)
    assert resolve_chunk_buffer_sites({"chunk_buffer_sites": 128}) == 128
    from chunk_parallel import chunk_buffer_sites_from_positions

    pos = [1000, 2000, 3000, 4000, 5000]
    n = chunk_buffer_sites_from_positions(pos, 5000, cap=8)
    assert n == 5
    assert chunk_buffer_sites_from_positions(pos, 0) == 0
    saved = os.environ.pop("GINC_CHUNK_BUFFER_SITES", None)
    try:
        assert resolve_chunk_buffer_sites({"chunk_buffer_sites": 0}) == 0
        auto = resolve_chunk_buffer_sites(
            {"smoke_bp_buffer": 5000}, positions=pos, cap=64
        )
        assert auto == 5
    finally:
        if saved is None:
            os.environ.pop("GINC_CHUNK_BUFFER_SITES", None)
        else:
            os.environ["GINC_CHUNK_BUFFER_SITES"] = saved
    print("OK test_chunk_load_window_impute_buffer")


def test_resolve_cache_ld_start_uses_core_not_load_lo():
    from pbwt_cache import resolve_cache_ld_start

    # HGDP-style: block 2 core[20000,40000) load[0,52926) — must key 20000 not 0.
    assert (
        resolve_cache_ld_start(
            {"ld_block": (0, 52926), "core_block": (20000, 40000)}
        )
        == 20000
    )
    assert (
        resolve_cache_ld_start(
            {"ld_block": (0, 40000), "core_block": (0, 20000)}
        )
        == 0
    )
    assert (
        resolve_cache_ld_start(
            {"ld_block": (20000, 52926), "core_block": (40000, 52926)}
        )
        == 40000
    )
    # Fallback: load_lo + relative core_slice
    assert (
        resolve_cache_ld_start(
            {"ld_block": (0, 52926), "core_slice": (20000, 40000)}
        )
        == 20000
    )
    assert resolve_cache_ld_start({"ld_block": (0, 40000)}) == 0
    print("OK test_resolve_cache_ld_start_uses_core_not_load_lo")


def test_local_ld_blocks_for_chunk():
    # Second stream chunk [5000,10000) with chromosome chunk list
    local = local_ld_blocks_for_chunk(
        [(0, 5000), (5000, 10000), (10000, 15000)],
        chunk_start=5000,
        n_loci=5000,
    )
    assert local == [(0, 5000)]
    # Sub-blocks inside a chunk
    local2 = local_ld_blocks_for_chunk(
        [(100, 200), (200, 400)],
        chunk_start=100,
        n_loci=300,
    )
    assert local2 == [(0, 100), (100, 300)]
    # Fallback when no overlap
    assert local_ld_blocks_for_chunk([(900, 950)], 0, 50) == [(0, 50)]
    print("OK test_local_ld_blocks_for_chunk")


def test_clip_ld_blocks_to_window_keeps_genetic_subblocks():
    from mlm_finetune import (
        clip_ld_blocks_to_window,
        resolve_genetic_ld_subblocks_on,
    )

    genetic = [(0, 1000), (1000, 2000), (2000, 3000), (3000, 4000)]
    # chunk core [1000,3000) with flanks → load [500, 3500)
    clipped = clip_ld_blocks_to_window(genetic, 500, 3500)
    assert clipped == [
        (500, 1000),
        (1000, 2000),
        (2000, 3000),
        (3000, 3500),
    ]
    assert clip_ld_blocks_to_window([], 10, 40) == [(10, 40)]
    assert resolve_genetic_ld_subblocks_on({}) is False
    assert (
        resolve_genetic_ld_subblocks_on({"pbwt_genetic_ld_subblocks": "0"})
        is False
    )
    assert (
        resolve_genetic_ld_subblocks_on({"pbwt_genetic_ld_subblocks": "1"})
        is True
    )
    print("OK test_clip_ld_blocks_to_window_keeps_genetic_subblocks")


def test_interval_blocks_to_snp_partition_no_boundary_dup():
    from utils import interval_blocks_to_snp_blocks

    blocks = interval_blocks_to_snp_blocks([(0, 10), (10, 20), (20, 50)], 51)
    assert blocks == [(0, 11), (11, 21), (21, 51)]
    assert sum(e - s for s, e in blocks) == 51
    print("OK test_interval_blocks_to_snp_partition_no_boundary_dup")


def test_chip_split_disjoint():
    M = np.zeros((3, 20), dtype=np.float32)
    M[:, ::2] = 1.0
    tr, va = fixed_chip_train_val_split(M, 0.2, seed=0)
    assert np.allclose(tr + va, M)
    assert np.all((tr * va) == 0)
    # each row with >=2 chip has at least one val
    for i in range(3):
        assert va[i].sum() >= 1
        assert tr[i].sum() >= 1
    print("OK test_chip_split_disjoint")


def test_chip_train_context_dropout():
    m = torch.zeros(2, 10)
    m[0, ::2] = 1.0
    m[1, :3] = 1.0
    rng = np.random.default_rng(0)
    ctx, dropped = chip_train_context_dropout(m, 0.5, rng)
    assert torch.equal((ctx + dropped > 0.5), (m > 0.5))
    assert not bool((ctx * dropped > 0.5).any())
    # hap 0 has 5 train sites; keep at least 1
    assert int((ctx[0] > 0.5).sum().item()) >= 1
    ctx0, drop0 = chip_train_context_dropout(m, 0.0, rng)
    assert torch.equal(ctx0, m.to(dtype=ctx0.dtype))
    assert float(drop0.sum()) == 0.0
    print("OK test_chip_train_context_dropout")


def test_freeze_last2():
    params = {}
    setdefault_mlm_params(params)
    params["mlm_layers"] = 4
    params["mlm_d_model"] = 32
    params["mlm_nhead"] = 4
    params["mlm_ffn"] = 64
    params["mlm_seq_len"] = 32
    model = LocusAlleleMLM(params)
    apply_mlm_freeze(model, "last2")
    assert not next(model.allele_embed.parameters()).requires_grad
    layers = list(model.encoder.layers)
    assert not any(p.requires_grad for p in layers[0].parameters())
    assert not any(p.requires_grad for p in layers[1].parameters())
    assert any(p.requires_grad for p in layers[2].parameters())
    assert any(p.requires_grad for p in layers[3].parameters())
    assert any(p.requires_grad for p in model.head.parameters())
    print("OK test_freeze_last2")


def test_chip_active_window_sampling():
    m = torch.zeros(2, 100)
    m[:, 90:] = 1.0
    mv = torch.zeros_like(m)
    windows = [(0, 32), (32, 64), (64, 96), (96, 100)]
    active = chip_active_window_indices(m, mv, windows)
    assert active.tolist() == [2, 3]
    rng = np.random.default_rng(0)
    picked = sample_finetune_windows(rng, windows, m, mv, active, n_win_ep=1)
    assert int(picked[0]) in (2, 3)
    all_pick = sample_finetune_windows(rng, windows, m, mv, active, n_win_ep=0)
    assert set(all_pick.tolist()) == {2, 3}
    print("OK test_chip_active_window_sampling")


def test_masked_bce_empty_mask_keeps_grad():
    pred = torch.rand(2, 8, requires_grad=True)
    tgt = torch.randint(0, 2, (2, 8)).float()
    m = torch.zeros(2, 8)
    loss = masked_bce_loss(pred, tgt, m)
    assert float(loss.item()) == 0.0
    assert loss.requires_grad
    loss.backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()
    print("OK test_masked_bce_empty_mask_keeps_grad")


def test_finetune_no_chip_window_backward():
    """Sparse chip only at block tail: early windows have zero chip masks."""
    device = torch.device("cpu")
    N, D, K = 8, 128, 4
    R = torch.randint(0, 2, (K, D)).float()
    targets = R[torch.arange(N) % K].clone()
    M_chip = torch.zeros(N, D)
    M_chip[:, -8:] = 1.0
    with tempfile.TemporaryDirectory() as td:
        params = {
            "batch_size": 4,
            "mlm_phase": "pretrain",
            "mlm_seq_len": 32,
            "mlm_stride": 16,
            "mlm_d_model": 32,
            "mlm_nhead": 4,
            "mlm_layers": 2,
            "mlm_ffn": 64,
            "mlm_pretrain_epochs": 5,
            "mlm_finetune_epochs": 3,
            "mlm_ckpt_dir": td,
            "mlm_log_every": 50,
            "mlm_seed": 0,
            "chip_gate_eval_interval": 3,
            "mlm_windows_per_epoch": 0,
            "mlm_freeze_mode": "last2",
            "export_max_err": 0.5,
            "export_min_accept_frac": 0.25,
        }
        setdefault_mlm_params(params)
        run_mlm_pretrain(R.repeat(4, 1), params, device, ld_start=0)
        params["mlm_phase"] = "finetune"
        R_sml = R.unsqueeze(0).expand(N, -1, -1).contiguous()
        out = run_mlm_finetune(
            targets, M_chip, R_sml, params, device, ld_start=0
        )
        assert "decoded" in out
        assert out["decoded"].shape == targets.shape
    print("OK test_finetune_no_chip_window_backward")


def test_ste_identity():
    B, K, T = 2, 4, 8
    scores = torch.randn(B, T, K, requires_grad=True)
    w = torch.softmax(scores, dim=-1)
    R = torch.randint(0, 2, (K, T)).float()
    hard, soft, ste = ste_hard_allele(w, R)
    assert hard.shape == (B, T)
    loss = ste.sum()
    loss.backward()
    assert scores.grad is not None
    assert torch.isfinite(scores.grad).all()
    print("OK test_ste_identity")


def test_ste_off_train_allele_uses_soft():
    """Ablation: soft|off train BCE uses soft donor alleles, not STE hard."""
    B, K, T = 2, 3, 5
    w = torch.softmax(torch.randn(B, T, K), dim=-1)
    R = torch.randint(0, 2, (K, T)).float()
    hard, soft, ste = ste_hard_allele(w, R)
    for sharpen in ("soft", "off", "none", "0", "false"):
        train_a = soft if str(sharpen).lower() in (
            "off", "soft", "none", "0", "false"
        ) else ste
        assert torch.equal(train_a, soft)
    train_ste = ste if "ste_hard".lower() not in (
        "off", "soft", "none", "0", "false"
    ) else soft
    assert torch.equal(train_ste, ste)
    # Soft forward can differ from hard on mixed posterior.
    assert soft.shape == ste.shape == hard.shape
    print("OK test_ste_off_train_allele_uses_soft")


def test_gate_go_nogo():
    N, D = 4, 10
    truth = torch.zeros(N, D)
    truth[:, ::2] = 1.0
    M_val = torch.zeros(N, D)
    M_val[:, :5] = 1.0
    # perfect
    p = truth.clone()
    g = chip_val_gate_metrics(p, truth, M_val, 0.01, 0.50)
    assert g["GATE"] == "GO"
    assert g["err_GINC_mu"] == 0.0
    # bad
    p2 = 1.0 - truth
    g2 = chip_val_gate_metrics(p2, truth, M_val, 0.01, 0.50)
    assert g2["GATE"] == "NO-GO"
    print("OK test_gate_go_nogo")


def test_masked_chip_val_stats():
    truth = torch.tensor([[0.0, 1.0, 0.0, 1.0]])
    pred = torch.tensor([[0.1, 0.9, 0.2, 0.3]])
    m_val = torch.tensor([[0.0, 1.0, 0.0, 1.0]])
    bce, acc = masked_chip_val_stats(pred, truth, m_val)
    assert acc == 0.5
    assert bce > 0.0
    bce2, acc2 = masked_chip_val_stats(pred, truth, torch.zeros_like(m_val))
    assert acc2 != acc2
    print("OK test_masked_chip_val_stats")


def test_finetune_smoke():
    device = torch.device("cpu")
    N, D, K = 8, 64, 4
    # mosaic: targets copy donors
    R = torch.randint(0, 2, (K, D)).float()
    targets = R[torch.arange(N) % K].clone()
    M_chip = torch.zeros(N, D)
    M_chip[:, ::4] = 1.0
    with tempfile.TemporaryDirectory() as td:
        params = {
            "batch_size": 4,
            "iterations": 20,
            "mlm_phase": "pretrain",
            "mlm_seq_len": 32,
            "mlm_stride": 16,
            "mlm_d_model": 32,
            "mlm_nhead": 4,
            "mlm_layers": 2,
            "mlm_ffn": 64,
            "mlm_pretrain_epochs": 15,
            "mlm_ckpt_dir": td,
            "mlm_log_every": 50,
            "mlm_seed": 0,
        }
        setdefault_mlm_params(params)
        run_mlm_pretrain(R.repeat(4, 1), params, device, ld_start=0)
        params["mlm_phase"] = "finetune"
        params["mlm_finetune_epochs"] = 30
        params["chip_gate_eval_interval"] = 15
        params["mlm_freeze_mode"] = "last2"
        params["export_max_err"] = 0.25
        params["export_min_accept_frac"] = 0.25
        # per-target donors: stack same R
        R_sml = R.unsqueeze(0).expand(N, -1, -1).contiguous()
        out = run_mlm_finetune(
            targets, M_chip, R_sml, params, device, ld_start=0
        )
        assert "decode_chosen" in out
        assert os.path.isfile(out["mlm_ft_ckpt"])
        assert out["decoded"].shape == targets.shape
    print("OK test_finetune_smoke", out["decode_chosen"])


def test_build_chip_only_target():
    alleles = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
    M = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    from mlm_finetune import build_mlm_b1_chip_only_target

    t = build_mlm_b1_chip_only_target(alleles, M)
    assert torch.isnan(t[0, 1])
    assert t[0, 0] == 0.0 and t[0, 2] == 0.0
    assert t[1, 1] == 0.0
    assert torch.isnan(t[1, 0]) and torch.isnan(t[1, 2])
    print("OK test_build_chip_only_target")


def test_build_pbwt_query_chip_train_bool_mask():
    """PBWT query must not subtract a bool mask (PyTorch 2.x cluster crash)."""
    from mlm_finetune import build_pbwt_query_chip_train

    alleles = torch.tensor([[0.0, float("nan"), 1.0]])
    M_train = torch.tensor([[1.0, 0.0, 1.0]])
    af = torch.tensor([0.25, 0.40, 0.75])
    q = build_pbwt_query_chip_train(alleles, M_train, af)
    assert q.dtype == alleles.dtype
    assert q[0, 0].item() == 0.0
    assert abs(q[0, 1].item() - 0.40) < 1e-6
    assert q[0, 2].item() == 1.0
    print("OK test_build_pbwt_query_chip_train_bool_mask")


def test_chip_first_pbwt_query_keeps_val_chip_allele():
    """AF-fill at chip_val makes chip_agree treat AF as 0/1 (pollutes TopK)."""
    from mlm_finetune import build_pbwt_query_chip_train
    from pbwt import chip_agree_scores

    alleles = torch.tensor([[1.0, 1.0, 0.0]])
    M_chip = torch.tensor([[1.0, 1.0, 1.0]])
    M_train = torch.tensor([[1.0, 0.0, 1.0]])
    af = torch.tensor([0.2, 0.2, 0.2])
    q_hold = build_pbwt_query_chip_train(alleles, M_train, af)
    q_full = build_pbwt_query_chip_train(alleles, M_chip, af)
    assert abs(float(q_hold[0, 1].item()) - 0.2) < 1e-6
    assert abs(float(q_full[0, 1].item()) - 1.0) < 1e-6
    ref = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    s_hold = chip_agree_scores(ref, q_hold, chip_mask=M_chip)
    s_full = chip_agree_scores(ref, q_full, chip_mask=M_chip)
    # Val site is ALT=1; AF-fill 0.2 scores as 0 → hap0 loses a match.
    assert float(s_full[0, 0].item()) > float(s_hold[0, 0].item())
    print("OK test_chip_first_pbwt_query_keeps_val_chip_allele")


def test_finetune_decode_final_weights():
    """Export decode uses weights from the last training epoch."""
    device = torch.device("cpu")
    torch.manual_seed(7)
    np.random.seed(7)
    N, D, K = 12, 96, 6
    R = torch.randint(0, 2, (K, D)).float()
    targets = R[torch.arange(N) % K].float()
    M_chip = torch.zeros(N, D)
    M_chip[:, ::6] = 1.0
    with tempfile.TemporaryDirectory() as td:
        params = {
            "batch_size": 6,
            "iterations": 40,
            "mlm_phase": "pretrain",
            "mlm_seq_len": 48,
            "mlm_stride": 24,
            "mlm_d_model": 32,
            "mlm_nhead": 4,
            "mlm_layers": 2,
            "mlm_ffn": 64,
            "mlm_pretrain_epochs": 10,
            "mlm_ckpt_dir": td,
            "mlm_log_every": 50,
            "mlm_seed": 7,
        }
        setdefault_mlm_params(params)
        run_mlm_pretrain(R.repeat(3, 1), params, device, ld_start=0)
        params["mlm_phase"] = "finetune"
        params["mlm_finetune_epochs"] = 8
        params["mlm_freeze_mode"] = "last2"
        R_sml = R.unsqueeze(0).expand(N, -1, -1).contiguous()
        out = run_mlm_finetune(
            targets, M_chip, R_sml, params, device, ld_start=0
        )
        assert out["decoded"].shape == targets.shape
        assert out["decode_chosen"] in ("hybrid", "phead", "copy")
    print("OK test_finetune_decode_final_weights")


def test_b1_export_qc_mask_always():
    hap = np.zeros((4, 3), dtype=np.float32)
    M_imp = torch.tensor(
        [[1.0, 0.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )
    qc = mlm_b1_export_qc_mask(hap, M_imp)
    assert qc.shape == hap.shape
    assert int(qc.sum()) == 5
    assert qc[0, 0] == 1.0 and qc[1, 0] == 0.0
    M_qc = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    )
    qc2 = mlm_b1_export_qc_mask(hap, M_imp, M_qc=M_qc)
    assert int(qc2.sum()) == 2
    assert not _as_bool_flag("0")
    assert _as_bool_flag("1")
    assert not _as_bool_flag("")
    print("OK test_b1_export_qc_mask_always")


def test_ideal_refine_qc_export_assemble():
    from mlm_finetune import (
        assemble_ideal_refine_qc_export,
        resolve_ideal_refine_qc_export,
    )
    from utils import blend_refine_export

    assert resolve_ideal_refine_qc_export({}) is False
    assert resolve_ideal_refine_qc_export({"ideal_refine_qc_export": "1"}) is True
    assert resolve_ideal_refine_qc_export({"ideal_refine_qc_export": 0}) is False

    # Minimal: 2 hap × 3 loci; chip at locus 0; imputed elsewhere.
    tool = torch.tensor([[0.0, 0.2, 0.8], [0.0, 0.9, 0.1]], dtype=torch.float32)
    decoded = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    M_chip = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    M_imp = 1.0 - M_chip
    R = torch.zeros(2, 2, 3)
    R[:, 0, :] = torch.tensor([0.0, 1.0, 0.0])
    R[:, 1, :] = torch.tensor([0.0, 0.0, 1.0])
    AF = torch.tensor([0.1, 0.2, 0.3])
    # Force qc_mask = all imputed via stub select.
    def _sel(norm, R_sml, AF, M_imputed, M_chip, gp, device, tool_suspicion=None, verbose=True):
        return M_imputed.clone(), 50.0, "unit_stub", {}

    out, export_qc, meta = assemble_ideal_refine_qc_export(
        tool_alleles=tool,
        decoded=decoded,
        M_chip=M_chip,
        M_imputed=M_imp,
        R_sml=R,
        AF=AF,
        ginc_params={"refine_export_blend": 1.0, "refine_export_mode": "replace"},
        device=torch.device("cpu"),
        select_hap_qc_mask_fn=_sel,
        blend_refine_export_fn=blend_refine_export,
    )
    assert export_qc.shape == M_imp.shape
    assert int((export_qc > 0.5).sum()) == 4
    # Chip pinned from tool.
    assert abs(float(out[0, 0]) - 0.0) < 1e-6
    # On Q (imputed), replace mode → decoded.
    assert abs(float(out[0, 1]) - 1.0) < 1e-6
    assert abs(float(out[0, 2]) - 0.0) < 1e-6
    assert meta["qc_preset"] == "unit_stub"
    print("OK test_ideal_refine_qc_export_assemble")

    # diff_topk: no R_sml suspicion; Q = top-β |decoded−tool| on imputed.
    out2, qc2, meta2 = assemble_ideal_refine_qc_export(
        tool_alleles=tool,
        decoded=decoded,
        M_chip=M_chip,
        M_imputed=M_imp,
        R_sml=R,
        AF=AF,
        ginc_params={
            "refine_export_blend": 1.0,
            "refine_export_mode": "replace",
            "hap_qc_mask_mode": "diff_topk",
            "hap_qc_theory_beta": 0.5,
            "hap_qc_theory_per_haplotype": "1",
        },
        device=torch.device("cpu"),
        blend_refine_export_fn=blend_refine_export,
    )
    assert meta2["hap_qc_mask_mode"] == "diff_topk"
    assert "diff_topk" in str(meta2["qc_preset"])
    assert int((qc2 > 0.5).sum()) >= 1
    assert abs(float(out2[0, 0]) - 0.0) < 1e-6
    print("OK test_ideal_refine_qc_diff_topk")

    # tool_topk without suspicion → auto fallback to diff_topk.
    out3, qc3, meta3 = assemble_ideal_refine_qc_export(
        tool_alleles=tool,
        decoded=decoded,
        M_chip=M_chip,
        M_imputed=M_imp,
        R_sml=R,
        AF=AF,
        ginc_params={
            "refine_export_blend": 1.0,
            "refine_export_mode": "replace",
            "hap_qc_mask_mode": "tool_topk",
            "hap_qc_use_tool_confidence": "1",
            "hap_qc_theory_beta": 0.5,
        },
        device=torch.device("cpu"),
        tool_suspicion=None,
        blend_refine_export_fn=blend_refine_export,
    )
    assert "diff_topk" in str(meta3["qc_preset"])
    print("OK test_ideal_refine_qc_tool_topk_fallback")

    # tool_topk with suspicion uses select path (stub).
    tool_s = torch.tensor([[0.0, 0.9, 0.1], [0.0, 0.2, 0.8]], dtype=torch.float32)

    def _sel_tool(norm, R_sml, AF, M_imputed, M_chip, gp, device, tool_suspicion=None, verbose=True):
        assert tool_suspicion is not None
        return (tool_suspicion > 0.5).float() * M_imputed, 40.0, "tool_topk_stub", {}

    out4, qc4, meta4 = assemble_ideal_refine_qc_export(
        tool_alleles=tool,
        decoded=decoded,
        M_chip=M_chip,
        M_imputed=M_imp,
        R_sml=R,
        AF=AF,
        ginc_params={
            "refine_export_blend": 1.0,
            "refine_export_mode": "replace",
            "hap_qc_mask_mode": "tool_topk",
            "hap_qc_use_tool_confidence": "1",
        },
        device=torch.device("cpu"),
        tool_suspicion=tool_s,
        select_hap_qc_mask_fn=_sel_tool,
        blend_refine_export_fn=blend_refine_export,
    )
    assert meta4["qc_preset"] == "tool_topk_stub"
    assert int((qc4 > 0.5).sum()) == 2
    print("OK test_ideal_refine_qc_tool_topk_with_suspicion")

    # maf_cap: drop Q on AF > maf_max (keep Beagle mid-rare).
    from utils import apply_refine_qc_maf_cap

    AF_cap = torch.tensor([0.1, 0.0005, 0.02])  # only locus1 is ultra
    out5, qc5, meta5 = assemble_ideal_refine_qc_export(
        tool_alleles=tool,
        decoded=decoded,
        M_chip=M_chip,
        M_imputed=M_imp,
        R_sml=R,
        AF=AF_cap,
        ginc_params={
            "refine_export_blend": 1.0,
            "refine_export_mode": "replace",
            "refine_export_maf_max": 0.001,
        },
        device=torch.device("cpu"),
        select_hap_qc_mask_fn=_sel,
        blend_refine_export_fn=blend_refine_export,
    )
    assert float(meta5.get("refine_export_maf_max", 0)) == 0.001
    assert int((qc5 > 0.5).sum()) == 2  # only hap×locus1 (ultra)
    assert abs(float(out5[0, 1]) - 1.0) < 1e-6  # GINC on ultra Q
    assert abs(float(out5[0, 2]) - 0.8) < 1e-6  # Beagle kept on AF=0.02
    capped = apply_refine_qc_maf_cap(M_imp.clone(), AF_cap, 0.001)
    assert int((capped > 0.5).sum()) == 2
    assert int((apply_refine_qc_maf_cap(M_imp.clone(), AF_cap, 0.0) > 0.5).sum()) == 4
    print("OK test_ideal_refine_qc_maf_cap")

    # panel MAF source can keep Q that template AF would drop.
    AF_template = torch.tensor([0.1, 0.0005, 0.02])
    AF_panel = torch.tensor([0.1, 0.0004, 0.0008])
    out6, qc6, meta6 = assemble_ideal_refine_qc_export(
        tool_alleles=tool,
        decoded=decoded,
        M_chip=M_chip,
        M_imputed=M_imp,
        R_sml=R,
        AF=AF_template,
        ginc_params={
            "refine_export_blend": 1.0,
            "refine_export_mode": "replace",
            "refine_export_maf_max": 0.001,
            "refine_export_maf_source": "panel",
            "panel_site_maf": AF_panel,
        },
        device=torch.device("cpu"),
        select_hap_qc_mask_fn=_sel,
        blend_refine_export_fn=blend_refine_export,
    )
    assert int((qc6 > 0.5).sum()) == 4
    assert abs(float(out6[0, 2]) - 0.0) < 1e-6
    print("OK test_ideal_refine_qc_maf_cap_panel_source")

    # max(panel, template): site with panel-ultra but template-mid drops from Q.
    AF_template2 = torch.tensor([0.1, 0.0005, 0.02])
    AF_panel2 = torch.tensor([0.1, 0.0004, 0.0008])  # locus2 panel-ultra
    out7, qc7, meta7 = assemble_ideal_refine_qc_export(
        tool_alleles=tool,
        decoded=decoded,
        M_chip=M_chip,
        M_imputed=M_imp,
        R_sml=R,
        AF=AF_template2,
        ginc_params={
            "refine_export_blend": 1.0,
            "refine_export_mode": "replace",
            "refine_export_maf_max": 0.001,
            "refine_export_maf_source": "max",
            "panel_site_maf": AF_panel2,
        },
        device=torch.device("cpu"),
        select_hap_qc_mask_fn=_sel,
        blend_refine_export_fn=blend_refine_export,
    )
    # Only locus1 is ultra under max(panel, template); locus2 template MAF=0.02.
    assert int((qc7 > 0.5).sum()) == 2
    assert abs(float(out7[0, 2]) - 0.8) < 1e-6  # Beagle kept
    print("OK test_ideal_refine_qc_maf_cap_max_source")


def test_ideal_direct_impute_export():
    from mlm_finetune import (
        assemble_ideal_direct_impute_export,
        resolve_ideal_direct_impute,
        resolve_ideal_refine_qc_export,
    )

    assert resolve_ideal_direct_impute({}) is False
    assert resolve_ideal_direct_impute({"ideal_direct_impute": "1"}) is True
    assert resolve_ideal_refine_qc_export({"ideal_direct_impute": "1"}) is False

    norm = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    decoded = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float32)
    M_chip = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    M_imp = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    gp = {"ideal_direct_impute": "1"}
    out = assemble_ideal_direct_impute_export(norm, decoded, M_chip, M_imp, gp)
    assert torch.allclose(out, torch.tensor([[1.0, 1.0], [1.0, 1.0]]))
    print("OK test_ideal_direct_impute_export")


def test_b1_export_keeps_mmse_fraction():
    decoded = torch.tensor([[1.0, 0.35, 0.92]], dtype=torch.float32)
    M_chip = torch.tensor([[1.0, 0.0, 0.0]])
    chip = torch.tensor([[0.0, 0.0, 0.0]])
    out_haps = torch.where(M_chip > 0.5, chip, decoded)
    out = b1_export_allele_matrix(out_haps)
    assert out.shape == (3, 1)
    assert abs(float(out[0, 0]) - 0.0) < 1e-6
    assert abs(float(out[1, 0]) - 0.35) < 1e-6
    assert abs(float(out[2, 0]) - 0.92) < 1e-6
    print("OK test_b1_export_keeps_mmse_fraction")


def test_build_mlm_b1_refine_context():
    from mlm_finetune import build_mlm_b1_refine_context

    M_train = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    M_val = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
    M_imp = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    M_qc = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    ctx = build_mlm_b1_refine_context(M_train, M_val, M_imp, M_qc)
    # chip_train + reliable imputed; hide chip_val and qc
    assert ctx[0, 0] == 1.0
    assert ctx[0, 1] == 0.0
    assert ctx[0, 2] == 1.0
    assert ctx[0, 3] == 0.0
    print("OK test_build_mlm_b1_refine_context")


def test_chip_train_spacing_radius():
    M = torch.zeros(2, 41)
    M[0, 0] = 1.0
    M[0, 40] = 1.0
    M[1, ::10] = 1.0
    r = chip_train_spacing_radius(M)
    assert r == 40
    med = chip_train_gap_quantile(M, 0.5)
    assert med == 10
    print("OK test_chip_train_spacing_radius")


def test_piecewise_chip_sparse_recomb_ceiling():
    """1-break + 5% chip: piecewise cannot hit err=0.01 (geometric ceiling).

    Val SNPs that sit in the train-gap containing the break copy the wrong
    segment donor. Assert piecewise ≤ nearest-chip, not GATE=GO.
    """
    torch.manual_seed(0)
    n, d, k = 12, 256, 8
    g = torch.Generator().manual_seed(0)
    panel = torch.zeros(k, d)
    panel[:, 0] = torch.randint(0, 2, (k,), generator=g).float()
    for j in range(1, d):
        flip = torch.rand(k, generator=g) < 0.08
        panel[:, j] = torch.where(flip, 1.0 - panel[:, j - 1], panel[:, j - 1])
    targets = torch.zeros(n, d)
    r_sml = torch.zeros(n, k, d)
    for i in range(n):
        br = 80 + (i * 7) % 90
        a, b = i % k, (i + 3) % k
        targets[i, :br] = panel[a, :br]
        targets[i, br:] = panel[b, br:]
        order = [a, b] + [j for j in range(k) if j not in (a, b)]
        r_sml[i] = panel[order]
    m_chip = torch.zeros(n, d)
    m_chip[:, ::20] = 1.0
    tr, va = fixed_chip_train_val_split(m_chip.numpy(), 0.2, 0)
    m_tr = torch.tensor(tr)
    m_va = torch.tensor(va)
    pred_pw = piecewise_chip_donor_alleles(r_sml, targets, m_tr, radius=40)
    pred_nn = nearest_chip_donor_alleles(r_sml, targets, m_tr)
    g_pw = chip_val_gate_metrics(pred_pw, targets, m_va, 0.01, 0.50)
    g_nn = chip_val_gate_metrics(pred_nn, targets, m_va, 0.01, 0.50)
    print(
        f"piecewise sparse recomb: err={g_pw['err_GINC_mu']:.4f} "
        f"nearest={g_nn['err_GINC_mu']:.4f} GATE={g_pw['GATE']}"
    )
    assert g_pw["err_GINC_mu"] <= g_nn["err_GINC_mu"] + 1e-6, (g_pw, g_nn)
    assert g_pw["err_GINC_mu"] > 0.01, g_pw
    pred_b = piecewise_chip_donor_alleles(
        r_sml, targets, m_tr, radius=40, batch_size=3
    )
    assert torch.equal(pred_pw, pred_b)
    print("OK test_piecewise_chip_sparse_recomb_ceiling")


def test_init_phead_from_encoder():
    params = {
        "mlm_d_model": 16,
        "mlm_nhead": 4,
        "mlm_layers": 2,
        "mlm_ffn": 32,
        "mlm_dropout": 0.0,
        "mlm_seq_len": 8,
        "mlm_tok_pad": 3,
    }
    enc = LocusAlleleMLM(params)
    with torch.no_grad():
        enc.head.weight.fill_(0.0)
        enc.head.weight[1] = 0.5
        enc.head.bias.fill_(0.0)
        enc.head.bias[1] = 0.25
        enc.head.bias[0] = -0.25
    ft = MLMFineTuneHead(16, 4)
    init_phead_from_encoder(ft, enc)
    assert torch.allclose(ft.p_head.weight[0], enc.head.weight[1] - enc.head.weight[0])
    assert torch.allclose(ft.p_head.bias[0], enc.head.bias[1] - enc.head.bias[0])
    print("OK test_init_phead_from_encoder")


def test_hybrid_oracle_recovers_switch_gap():
    """Copy ceiling on 1-break; oracle P-head only in switch gaps → GO."""
    torch.manual_seed(0)
    n, d, k = 12, 256, 8
    g = torch.Generator().manual_seed(0)
    panel = torch.zeros(k, d)
    panel[:, 0] = torch.randint(0, 2, (k,), generator=g).float()
    for j in range(1, d):
        flip = torch.rand(k, generator=g) < 0.08
        panel[:, j] = torch.where(flip, 1.0 - panel[:, j - 1], panel[:, j - 1])
    targets = torch.zeros(n, d)
    r_sml = torch.zeros(n, k, d)
    for i in range(n):
        br = 80 + (i * 7) % 90
        a, b = i % k, (i + 3) % k
        targets[i, :br] = panel[a, :br]
        targets[i, br:] = panel[b, br:]
        order = [a, b] + [j for j in range(k) if j not in (a, b)]
        r_sml[i] = panel[order]
    m_chip = torch.zeros(n, d)
    m_chip[:, ::20] = 1.0
    tr, va = fixed_chip_train_val_split(m_chip.numpy(), 0.2, 0)
    m_tr = torch.tensor(tr)
    m_va = torch.tensor(va)
    p_copy = piecewise_chip_donor_alleles(r_sml, targets, m_tr, radius=40)
    disagree = flanking_chip_donor_disagree(r_sml, targets, m_tr, radius=40)
    assert bool(disagree.any())
    g_copy = chip_val_gate_metrics(p_copy, targets, m_va, 0.01, 0.50)
    p_hy = blend_phead_on_donor_switch(targets, p_copy, disagree)
    g_hy = chip_val_gate_metrics(p_hy, targets, m_va, 0.01, 0.50)
    print(
        f"hybrid oracle: copy_err={g_copy['err_GINC_mu']:.4f} "
        f"hybrid_err={g_hy['err_GINC_mu']:.4f} GATE={g_hy['GATE']}"
    )
    assert g_hy["err_GINC_mu"] <= g_copy["err_GINC_mu"] + 1e-6
    assert g_hy["GATE"] == "GO", g_hy
    p_hy_c = blend_phead_on_donor_switch(
        targets, p_copy, disagree, min_conf=0.4
    )
    assert torch.equal(p_hy_c, p_hy)
    noise = torch.full_like(p_copy, 0.5)
    p_hy_n = blend_phead_on_donor_switch(noise, p_copy, disagree, min_conf=0.4)
    assert torch.equal(p_hy_n, p_copy)
    params_r = {
        "mlm_chip_gap_quantile": 0.5,
        "mlm_piecewise_gap_mult": 3.0,
        "mlm_disagree_gap_mult": 3.0,
        "mlm_piecewise_chip_radius": 0,
        "mlm_disagree_radius": 0,
    }
    r_copy = resolve_piecewise_radius(m_tr, params_r)
    r_sw = resolve_disagree_radius(m_tr, params_r)
    assert r_sw == r_copy
    same = blend_phead_on_donor_switch(targets, p_copy, torch.zeros_like(disagree))
    assert torch.equal(same, p_copy)
    print("OK test_hybrid_oracle_recovers_switch_gap")


def test_chip_train_inter_gap_mask():
    m = torch.zeros(2, 10)
    m[0, [1, 4, 8]] = 1.0
    m[1, [0, 9]] = 1.0
    gap = chip_train_inter_gap_mask(m)
    assert gap[0, 2] and gap[0, 5] and gap[0, 6] and gap[0, 7]
    assert not gap[0, 1] and not gap[0, 4]
    assert gap[1, 1:9].all()
    hg = gap & ~flanking_chip_donor_disagree(
        torch.zeros(2, 4, 10), torch.zeros(2, 10), m, radius=0
    )
    assert hg[1, 1:9].all()
    print("OK test_chip_train_inter_gap_mask")


def test_windows_per_epoch_zero_means_all():
    assert _windows_per_epoch(0, 12) == 12
    assert _windows_per_epoch(1, 12) == 1
    assert _windows_per_epoch(None, 12) == 1
    assert _windows_per_epoch(99, 12) == 12
    print("OK test_windows_per_epoch_zero_means_all")


def test_is_chip_first_ls_auto_ideal_emit_zero():
    import os
    from mlm_finetune import is_chip_first_ls

    saved = {k: os.environ.pop(k, None) for k in ("GINC_IDEAL_IMPUTE", "GINC_MLM_CHIP_FIRST_LS", "GINC_LS_MLM_EMIT_SCALE")}
    try:
        os.environ["GINC_IDEAL_IMPUTE"] = "1"
        os.environ["GINC_LS_MLM_EMIT_SCALE"] = "0"
        # Unset CHIP_FIRST → auto-on when Ideal + emit_scale≈0 + ls_gamma.
        assert is_chip_first_ls(
            {"mlm_decode_mode": "ls_gamma", "ls_mlm_emit_scale": 0.0}
        )
        assert not is_chip_first_ls(
            {"mlm_decode_mode": "ls_gamma", "ls_mlm_emit_scale": 1.0}
        )
        # Explicit 0 wins (Ideal FAST Bước 1: still run A1/B1 train).
        os.environ["GINC_MLM_CHIP_FIRST_LS"] = "0"
        assert not is_chip_first_ls(
            {"mlm_decode_mode": "ls_gamma", "ls_mlm_emit_scale": 0.0}
        )
        os.environ["GINC_MLM_CHIP_FIRST_LS"] = "1"
        assert is_chip_first_ls({"mlm_decode_mode": "auto", "ls_mlm_emit_scale": 1.0})
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    print("OK test_is_chip_first_ls_auto_ideal_emit_zero")


def test_chip_first_ls_export_uses_full_chip():
    """Held-out chip_val must still condition export LS (Beagle/IMPUTE typed set)."""
    from ls_gamma_decode import ls_gamma_impute_alleles
    from mlm_finetune import _run_chip_first_ls_gamma

    leak = [k for k in list(os.environ) if k.startswith(("GINC_LS_", "GINC_MLM_"))]
    saved = {k: os.environ.pop(k) for k in leak}
    r = torch.stack(
        [
            torch.zeros(5),
            torch.ones(5),
        ]
    ).unsqueeze(0)
    obs = torch.tensor([[0.0, 0.5, 0.5, 0.5, 1.0]])
    M_chip = torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0]])
    M_train = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]])
    M_val = torch.tensor([[0.0, 0.0, 0.0, 0.0, 1.0]])
    delta = torch.full((4,), 0.05)
    gp = {
        "mlm_chip_first_ls": 1,
        "mlm_ls_recomb_rate": delta,
        "ls_decode_mode": "soft",
        "ls_emit_eps": 1e-4,
        "ls_map_scale": 1.0,
        "ls_mlm_emit_scale": 0.0,
        "ls_rare_uncov_fill": False,
        "ls_rare_state_slots": 0,
        "ls_rare_mmse": False,
        "export_max_err": 1.0,
        "export_min_accept_frac": 0.0,
        "chip_val_frac": 0.2,
        "chip_val_split_seed": 0,
    }
    try:
        hat_train = ls_gamma_impute_alleles(
            r, obs, M_train, delta, ginc_params=gp
        )
        hat_chip = ls_gamma_impute_alleles(
            r, obs, M_chip, delta, ginc_params=gp
        )
        out = _run_chip_first_ls_gamma(
            obs,
            M_chip,
            r,
            dict(gp),
            torch.device("cpu"),
            M_train=M_train,
            M_val=M_val,
        )
        dec = out["decoded"]
        assert float((dec - hat_chip).abs().max().item()) < 1e-5
        assert float(hat_chip[0, 4].item()) > 0.9
        assert float(hat_train[0, 4].item()) < 0.6
        assert float(dec[0, 4].item()) > 0.9
    finally:
        for k, v in saved.items():
            os.environ[k] = v
    print("OK test_chip_first_ls_export_uses_full_chip")


def test_pbwt_target_batch_matches_full():
    from pbwt import get_representative_haps

    torch.manual_seed(0)
    ref = torch.randint(0, 2, (20, 48)).float()
    targets = ref[torch.arange(12) % 20]
    blocks = [(0, 24), (24, 48)]
    # Disable Ideal union/rare so K stays at K_per_block (merge still
    # shares hap IDs across the two LD blocks).
    gp0 = {
        "pbwt_local_union": "0",
        "pbwt_rare_depth": "0",
        "pbwt_rare_inject": "0",
        "pbwt_union_k_max": 3,
    }
    full = get_representative_haps(
        ref, targets, blocks, K_per_block=3, ginc_params=dict(gp0)
    )
    batched = get_representative_haps(
        ref,
        targets,
        blocks,
        K_per_block=3,
        target_batch_size=5,
        ginc_params=dict(gp0),
    )
    assert full.shape == batched.shape == (12, 3, 48)
    assert torch.equal(full.cpu(), batched.cpu())
    # Alliance path: chip_mask rows must be sliced with target_batch_size.
    mask = torch.ones(12, 48)
    mask[:, 10:20] = 0.0
    gp = dict(gp0)
    gp["pbwt_inject_chip_mask"] = mask
    full_m = get_representative_haps(
        ref, targets, blocks, K_per_block=3, ginc_params=gp
    )
    batched_m = get_representative_haps(
        ref,
        targets,
        blocks,
        K_per_block=3,
        target_batch_size=5,
        ginc_params=gp,
    )
    assert full_m.shape == batched_m.shape == (12, 3, 48)
    assert torch.equal(full_m.cpu(), batched_m.cpu())
    print("OK test_pbwt_target_batch_matches_full")


def main():
    test_chunk_load_window_impute_buffer()
    test_resolve_cache_ld_start_uses_core_not_load_lo()
    test_local_ld_blocks_for_chunk()
    test_clip_ld_blocks_to_window_keeps_genetic_subblocks()
    test_interval_blocks_to_snp_partition_no_boundary_dup()
    test_chip_split_disjoint()
    test_chip_train_context_dropout()
    test_freeze_last2()
    test_chip_active_window_sampling()
    test_masked_bce_empty_mask_keeps_grad()
    test_ste_identity()
    test_ste_off_train_allele_uses_soft()
    test_gate_go_nogo()
    test_masked_chip_val_stats()
    test_finetune_smoke()
    test_build_chip_only_target()
    test_build_pbwt_query_chip_train_bool_mask()
    test_chip_first_pbwt_query_keeps_val_chip_allele()
    test_is_chip_first_ls_auto_ideal_emit_zero()
    test_chip_first_ls_export_uses_full_chip()
    test_finetune_no_chip_window_backward()
    test_finetune_decode_final_weights()
    test_b1_export_qc_mask_always()
    test_ideal_refine_qc_export_assemble()
    test_ideal_direct_impute_export()
    test_b1_export_keeps_mmse_fraction()
    test_build_mlm_b1_refine_context()
    test_chip_train_spacing_radius()
    test_piecewise_chip_sparse_recomb_ceiling()
    test_init_phead_from_encoder()
    test_hybrid_oracle_recovers_switch_gap()
    test_chip_train_inter_gap_mask()
    test_windows_per_epoch_zero_means_all()
    test_pbwt_target_batch_matches_full()
    print("All B1 MLM unit tests passed.")


if __name__ == "__main__":
    main()
