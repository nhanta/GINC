"""Contracts for Mode-I loss (I1/I1-T), detach residual (I2), dual OA (I3-OA), I9 log."""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import HMM as HMM_mod
from utils import posterior_log_gamma
from ginc import (
    MLM_TARGET_KIND_CHIP_ONLY,
    MLM_TARGET_KIND_IMPUTED_QC,
    apply_mode_i_train_loss_defaults,
    log_train_decode_mode_pair,
    mode_i_l_i1_weight_keys,
    resolve_mlm_target_kind,
)


def test_i1_t_named_mlm_target_contract():
    gp = {"ideal_impute": True}
    apply_mode_i_train_loss_defaults(gp)
    assert gp["mode_i_enabled"] is True
    assert resolve_mlm_target_kind(gp) == MLM_TARGET_KIND_CHIP_ONLY
    assert gp["mlm_b1_chip_only_target"] is True
    keys = mode_i_l_i1_weight_keys(gp)
    assert keys["alpha_val"] == "chip_val_bce_weight"
    assert "chip_val_bce_weight" in gp
    assert "chip_train_bce_weight" in gp
    # Mode-I must not silently use imputed_qc / Beagle context.
    gp2 = {
        "mode_i_enabled": True,
        "mlm_target_kind": MLM_TARGET_KIND_IMPUTED_QC,
        "mlm_b1_chip_only_target": False,
    }
    assert resolve_mlm_target_kind(gp2) == MLM_TARGET_KIND_CHIP_ONLY
    assert gp2["mlm_b1_chip_only_target"] is True
    # I1 C5.4: Mode-I → ρ_W = ReLU ⇒ hinge on (unless env overrides).
    assert gp.get("hmm_constraint_hinge") is True
    print("OK test_i1_t_named_mlm_target_contract")


def test_i1_mode_i_hinge_relu_default():
    os.environ.pop("GINC_HMM_CONSTRAINT_HINGE", None)
    gp = {"ideal_impute": True, "hmm_constraint_hinge": False}  # legacy setdefault
    apply_mode_i_train_loss_defaults(gp)
    assert gp["hmm_constraint_hinge"] is True
    os.environ["GINC_HMM_CONSTRAINT_HINGE"] = "0"
    gp2 = {"ideal_impute": True, "hmm_constraint_hinge": True}
    apply_mode_i_train_loss_defaults(gp2)
    assert gp2["hmm_constraint_hinge"] is False
    os.environ.pop("GINC_HMM_CONSTRAINT_HINGE", None)
    print("OK test_i1_mode_i_hinge_relu_default")


def test_hmm_constraint_enabled_env_off():
    """Ablation: GINC_HMM_CONSTRAINT_ENABLED=0 must be False (not bool('0'))."""
    os.environ.pop("GINC_HMM_CONSTRAINT_ENABLED", None)
    gp = {"ideal_impute": True}
    apply_mode_i_train_loss_defaults(gp)
    gp.setdefault("hmm_constraint_enabled", True)
    assert gp["hmm_constraint_enabled"] is True
    os.environ["GINC_HMM_CONSTRAINT_ENABLED"] = "0"
    gp2 = {"ideal_impute": True}
    apply_mode_i_train_loss_defaults(gp2)
    assert gp2["hmm_constraint_enabled"] is False
    os.environ["GINC_HMM_CONSTRAINT_ENABLED"] = "false"
    gp3 = {"ideal_impute": True, "hmm_constraint_enabled": True}
    apply_mode_i_train_loss_defaults(gp3)
    assert gp3["hmm_constraint_enabled"] is False
    os.environ.pop("GINC_HMM_CONSTRAINT_ENABLED", None)
    print("OK test_hmm_constraint_enabled_env_off")


def test_i1_loss_weights_from_env_only(monkeypatch=None):
    env = {
        "GINC_CHIP_VAL_BCE_WEIGHT": "7.5",
        "GINC_CHIP_TRAIN_BCE_WEIGHT": "0.25",
        "GINC_I3_OA_EPS": "0.02",
        "GINC_TRAIN_SHARPEN": "ste_hard",
        "GINC_DECODE_MODE": "soft",
    }
    old = {k: os.environ.get(k) for k in env}
    try:
        for k, v in env.items():
            os.environ[k] = v
        gp = {}
        apply_mode_i_train_loss_defaults(gp)
        assert abs(float(gp["chip_val_bce_weight"]) - 7.5) < 1e-9
        assert abs(float(gp["chip_train_bce_weight"]) - 0.25) < 1e-9
        assert abs(float(gp["i3_oa_eps"]) - 0.02) < 1e-9
        assert gp["train_sharpen"] == "ste_hard"
        assert gp["decode_mode"] == "soft"
        assert gp["hmm_constraint_detach_sigma"] is True
        assert gp["hmm_constraint_detach_rate"] is True
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    print("OK test_i1_loss_weights_from_env_only")


def test_i9_logs_train_decode_pair(capsys=None):
    gp = {"train_sharpen": "ste_hard", "decode_mode": "soft"}
    ts, dm = log_train_decode_mode_pair(gp, prefix="I9 test")
    assert ts == "ste_hard" and dm == "soft"
    print("OK test_i9_logs_train_decode_pair")


def test_i9_ste_hard_fwd_soft_bwd_pure_tract():
    """I9 / C-F3: hard≠soft on mixed tracts; pure bias small; grads via soft."""
    from mlm_finetune import ste_hard_allele

    B, K, T = 2, 3, 5
    R = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 1.0],
            [0.0, 1.0, 0.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    # Pure tract: donor-0 dominates → hard ≈ soft ≈ 0.
    scores_p = torch.tensor([[6.0, -6.0, -6.0]], dtype=torch.float32)
    scores_p = scores_p.unsqueeze(1).expand(B, T, K).clone()
    w_p = torch.softmax(scores_p, dim=-1)
    hard_p, soft_p, ste_p = ste_hard_allele(w_p, R)
    assert torch.allclose(ste_p, hard_p)
    assert float((hard_p - soft_p).abs().mean()) < 0.05
    assert float(hard_p.mean()) < 0.05

    # Mixed tract: soft mix ≠ hard argmax gather.
    scores_m = torch.randn(B, T, K, requires_grad=True)
    w_m = torch.softmax(scores_m, dim=-1)
    hard_m, soft_m, ste_m = ste_hard_allele(w_m, R)
    assert torch.allclose(ste_m, hard_m)
    assert float((hard_m - soft_m).abs().sum()) > 0.0
    loss = ste_m.sum()
    loss.backward()
    assert scores_m.grad is not None
    assert float(scores_m.grad.abs().sum()) > 0.0
    print("OK test_i9_ste_hard_fwd_soft_bwd_pure_tract")


def test_i2_defaults_detach_true():
    gp = {}
    apply_mode_i_train_loss_defaults(gp)
    assert gp["hmm_constraint_detach_sigma"] is True
    assert gp["hmm_constraint_detach_rate"] is True
    print("OK test_i2_defaults_detach_true")


def test_i5_hw_flag_default_false_without_ideal():
    """Non-Ideal: H_j path remains default (hmm_constraint_use_Hw=False)."""
    old_hw = os.environ.pop("GINC_HMM_CONSTRAINT_USE_HW", None)
    old_ideal = os.environ.pop("GINC_IDEAL_IMPUTE", None)
    try:
        gp = {}
        apply_mode_i_train_loss_defaults(gp)
        assert gp.get("hmm_constraint_use_Hw") is False
    finally:
        if old_hw is None:
            os.environ.pop("GINC_HMM_CONSTRAINT_USE_HW", None)
        else:
            os.environ["GINC_HMM_CONSTRAINT_USE_HW"] = old_hw
        if old_ideal is None:
            os.environ.pop("GINC_IDEAL_IMPUTE", None)
        else:
            os.environ["GINC_IDEAL_IMPUTE"] = old_ideal
    print("OK test_i5_hw_flag_default_false_without_ideal")


if __name__ == "__main__":
    test_i1_t_named_mlm_target_contract()
    test_i1_mode_i_hinge_relu_default()
    test_hmm_constraint_enabled_env_off()
    test_i1_loss_weights_from_env_only()
    test_i9_logs_train_decode_pair()
    test_i9_ste_hard_fwd_soft_bwd_pure_tract()
    test_i2_defaults_detach_true()
    test_i5_hw_flag_default_false_without_ideal()
    print("All I1/I2/I3/I9 contract tests passed.")
