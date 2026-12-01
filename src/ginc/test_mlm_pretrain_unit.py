"""Unit tests for Job A1 MLM pretrain helpers (no VCF)."""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mlm_pretrain import (
    LocusAlleleMLM,
    _CE_IGNORE_INDEX,
    apply_mlm_m0,
    apply_mlm_m2,
    nearest_visible_distance,
    is_mlm_pretrain_enabled,
    masked_allele_accuracy,
    mlm_sliding_windows,
    mlm_windows_per_epoch,
    pad_window_alleles,
    run_mlm_pretrain,
    setdefault_mlm_params,
)


def test_m0_mask_frac():
    T = 256
    alleles = torch.zeros(4, T, dtype=torch.long)
    alleles[:, ::2] = 1
    rng = np.random.default_rng(0)
    inp, labels = apply_mlm_m0(alleles, 0.15, 0.80, 0.10, tok_mask=2, rng=rng)
    n_mask = (labels != _CE_IGNORE_INDEX).sum(dim=1)
    assert int(n_mask[0].item()) == 38, n_mask[0].item()
    assert torch.equal(n_mask, n_mask[0].expand_as(n_mask))
    masked_pos = labels[0] != _CE_IGNORE_INDEX
    # positions in mask set should have label = original allele
    assert torch.equal(labels[0, masked_pos], alleles[0, masked_pos])
    print("OK test_m0_mask_frac")


def test_m0_span_contiguous():
    T = 64
    alleles = torch.zeros(2, T, dtype=torch.long)
    rng = np.random.default_rng(1)
    inp, labels = apply_mlm_m0(
        alleles, 0.25, 0.80, 0.10, tok_mask=2, rng=rng, span_len=8
    )
    n_mask = int((labels[0] != _CE_IGNORE_INDEX).sum().item())
    assert n_mask == 16, n_mask
    pos = (labels[0] != _CE_IGNORE_INDEX).nonzero(as_tuple=False).flatten().tolist()
    runs = 1
    for a, b in zip(pos, pos[1:]):
        if b != a + 1:
            runs += 1
    assert runs < n_mask, (runs, n_mask, pos)
    print("OK test_m0_span_contiguous")


def test_m2_chip_density():
    T = 20
    alleles = torch.randint(0, 2, (3, T))
    rng = np.random.default_rng(2)
    inp, labels = apply_mlm_m2(alleles, 0.75, tok_mask=2, rng=rng)
    n_mask = int((labels[0] != _CE_IGNORE_INDEX).sum().item())
    assert n_mask == 15, n_mask
    vis = labels[0] == _CE_IGNORE_INDEX
    assert int(vis.sum().item()) == 5
    assert bool((inp[0, ~vis] == 2).all())
    assert torch.equal(inp[0, vis], alleles[0, vis])
    print("OK test_m2_chip_density")


def test_nearest_visible_distance():
    ids = torch.full((1, 9), 2, dtype=torch.long)
    ids[0, 4] = 0
    w = nearest_visible_distance(ids, tok_mask=2, tok_pad=3)
    assert float(w[0, 4]) == 0.0
    assert float(w[0, 0]) == 4.0
    assert float(w[0, 8]) == 4.0
    print("OK test_nearest_visible_distance")


def test_m0_loss_mask_only():
    B, T = 2, 32
    alleles = torch.randint(0, 2, (B, T))
    rng = np.random.default_rng(1)
    inp, labels = apply_mlm_m0(alleles, 0.15, 0.80, 0.10, tok_mask=2, rng=rng)
    # Fake logits that only match on non-masked → CE should ignore them
    logits = torch.zeros(B, T, 2)
    logits[..., 0] = 10.0
    logits[..., 1] = -10.0
    # Force wrong preds everywhere; loss only on masked labels
    loss = F.cross_entropy(
        logits.reshape(-1, 2), labels.reshape(-1), ignore_index=_CE_IGNORE_INDEX
    )
    assert torch.isfinite(loss)
    # Gradient w.r.t. logits at ignore positions should be ~0
    logits = logits.clone().requires_grad_(True)
    loss = F.cross_entropy(
        logits.reshape(-1, 2), labels.reshape(-1), ignore_index=_CE_IGNORE_INDEX
    )
    loss.backward()
    grad = logits.grad.reshape(B, T, 2)
    ignore = labels == _CE_IGNORE_INDEX
    assert float(grad[ignore].abs().max().item()) < 1e-8
    print("OK test_m0_loss_mask_only")


def test_sliding_windows():
    wins = mlm_sliding_windows(2000, 256, 128)
    assert wins[0] == (0, 256)
    assert wins[-1][1] == 2000
    assert wins[-1][0] == 2000 - 256
    # floor((2000-256)/128)+1 == 14 full-range starts, plus tip if needed
    base = list(range(0, 2000 - 256 + 1, 128))
    assert len(base) == 14
    assert len(wins) >= 14
    assert all(e - s == 256 for s, e in wins)
    print(f"OK test_sliding_windows n={len(wins)}")


def test_pad_short_block():
    wins = mlm_sliding_windows(100, 256, 128)
    assert wins == [(0, 100)]
    alleles = torch.randint(0, 2, (100,), dtype=torch.long)
    ids, kpm = pad_window_alleles(alleles, 256, tok_pad=3)
    assert ids.shape == (256,)
    assert int((kpm == False).sum().item()) == 100
    assert bool(kpm[100:].all())
    assert int((ids[100:] == 3).sum().item()) == 156
    print("OK test_pad_short_block")


def test_donor_sharpen_off_a():
    params = {"mlm_phase": "pretrain", "donor_sharpen": "ste_hard", "iterations": 2}
    setdefault_mlm_params(params)
    assert is_mlm_pretrain_enabled(params)
    device = torch.device("cpu")
    ref = torch.randint(0, 2, (16, 64)).float()
    with tempfile.TemporaryDirectory() as td:
        params["mlm_ckpt_dir"] = td
        params["mlm_seq_len"] = 32
        params["mlm_stride"] = 16
        params["mlm_layers"] = 1
        params["mlm_d_model"] = 32
        params["mlm_nhead"] = 4
        params["mlm_ffn"] = 64
        params["mlm_pretrain_epochs"] = 2
        params["batch_size"] = 4
        params["mlm_log_every"] = 1
        run_mlm_pretrain(ref, params, device, ld_start=0)
    assert params["donor_sharpen"] == "off"
    print("OK test_donor_sharpen_off_a")


def test_forward_shape():
    params = {}
    setdefault_mlm_params(params)
    params["mlm_seq_len"] = 64
    params["mlm_d_model"] = 32
    params["mlm_nhead"] = 4
    params["mlm_layers"] = 1
    params["mlm_ffn"] = 64
    model = LocusAlleleMLM(params)
    B, T = 3, 64
    ids = torch.randint(0, 2, (B, T))
    logits = model(ids)
    assert logits.shape == (B, T, 2)
    labels = torch.full((B, T), _CE_IGNORE_INDEX, dtype=torch.long)
    labels[:, :10] = ids[:, :10]
    acc = masked_allele_accuracy(logits, labels)
    assert 0.0 <= acc <= 1.0
    print("OK test_forward_shape")


def test_pretrain_smoke_improves():
    device = torch.device("cpu")
    # Highly structured panel: allele = (locus % 2)
    D = 128
    N = 32
    ref = torch.zeros(N, D)
    ref[:, 1::2] = 1.0
    params = {
        "batch_size": 8,
        "iterations": 30,
        "mlm_phase": "pretrain",
        "mlm_seq_len": 64,
        "mlm_stride": 32,
        "mlm_d_model": 32,
        "mlm_nhead": 4,
        "mlm_layers": 2,
        "mlm_ffn": 64,
        "mlm_pretrain_epochs": 40,
        "mlm_log_every": 20,
        "mlm_ref_holdout_frac": 0.1,
        "mlm_seed": 0,
    }
    setdefault_mlm_params(params)
    with tempfile.TemporaryDirectory() as td:
        params["mlm_ckpt_dir"] = td
        out = run_mlm_pretrain(ref, params, device, ld_start=7)
        assert os.path.isfile(out["mlm_ckpt"])
        assert "mlm_pretrain_block_7.pt" in out["mlm_ckpt"]
        # Structured data should be learnable
        assert out["mlm_masked_acc"] >= 0.7, out["mlm_masked_acc"]
    print("OK test_pretrain_smoke_improves")


def test_env_windows_zero_survives_setdefault():
    """GINC_MLM_WINDOWS_PER_EPOCH=0 must not be dropped as missing."""
    params = {}
    old = os.environ.get("GINC_MLM_WINDOWS_PER_EPOCH")
    os.environ["GINC_MLM_WINDOWS_PER_EPOCH"] = "0"
    try:
        setdefault_mlm_params(params)
        assert params.get("mlm_windows_per_epoch") == 0, params.get(
            "mlm_windows_per_epoch"
        )
        assert params.get("mlm_pretrain_windows_per_epoch", 1) == 1
        setdefault_mlm_params(params)
        assert params.get("mlm_windows_per_epoch") == 0
    finally:
        if old is None:
            os.environ.pop("GINC_MLM_WINDOWS_PER_EPOCH", None)
        else:
            os.environ["GINC_MLM_WINDOWS_PER_EPOCH"] = old
    print("OK test_env_windows_zero_survives_setdefault")


def test_mlm_windows_per_epoch():
    assert mlm_windows_per_epoch(0, 38) == 38
    assert mlm_windows_per_epoch(1, 38) == 1
    assert mlm_windows_per_epoch(None, 38) == 1
    assert mlm_windows_per_epoch(99, 38) == 38
    print("OK test_mlm_windows_per_epoch")


def test_pretrain_ignores_b1_all_windows():
    """B1 GINC_MLM_WINDOWS_PER_EPOCH=0 must not train every A1 window."""
    device = torch.device("cpu")
    torch.manual_seed(0)
    ref = torch.randint(0, 2, (16, 400)).float()
    params = {
        "batch_size": 8,
        "mlm_phase": "pretrain",
        "mlm_seq_len": 64,
        "mlm_stride": 32,
        "mlm_d_model": 32,
        "mlm_nhead": 4,
        "mlm_layers": 2,
        "mlm_ffn": 64,
        "mlm_pretrain_epochs": 1,
        "mlm_windows_per_epoch": 0,
        "mlm_mask_scheme": "m2",
        "mlm_mask_frac": 0.90,
        "mlm_log_every": 1,
        "mlm_seed": 0,
        "mlm_ref_holdout_frac": 0.1,
    }
    setdefault_mlm_params(params)
    with tempfile.TemporaryDirectory() as td:
        params["mlm_ckpt_dir"] = td
        out = run_mlm_pretrain(ref, params, device, ld_start=0)
    assert out["n_windows"] > 1, out
    assert out["windows_per_epoch"] == 1, out
    print("OK test_pretrain_ignores_b1_all_windows")


def test_verify_ckpt_params_match():
    import tempfile

    import torch

    from verify_mlm_pretrain_ckpts import verify_ckpt_params

    with tempfile.TemporaryDirectory() as td:
        good = os.path.join(td, "mlm_pretrain_block_0.pt")
        bad = os.path.join(td, "mlm_pretrain_block_1.pt")
        torch.save(
            {"params_snapshot": {"mlm_mask_scheme": "m2", "mlm_mask_frac": 0.9}},
            good,
        )
        torch.save(
            {"params_snapshot": {"mlm_mask_scheme": "m0", "mlm_mask_frac": 0.15}},
            bad,
        )
        ok = verify_ckpt_params([good], "m2", 0.9)
        assert ok == []
        issues = verify_ckpt_params([bad], "m2", 0.9)
        assert issues
        assert any("mask_scheme" in x for x in issues)
    print("OK test_verify_ckpt_params_match")


def main():
    test_m0_mask_frac()
    test_m0_span_contiguous()
    test_m2_chip_density()
    test_nearest_visible_distance()
    test_m0_loss_mask_only()
    test_sliding_windows()
    test_pad_short_block()
    test_forward_shape()
    test_donor_sharpen_off_a()
    test_pretrain_smoke_improves()
    test_env_windows_zero_survives_setdefault()
    test_mlm_windows_per_epoch()
    test_pretrain_ignores_b1_all_windows()
    test_verify_ckpt_params_match()
    print("All A1 MLM unit tests passed.")


if __name__ == "__main__":
    main()
