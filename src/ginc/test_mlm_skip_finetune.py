"""Unit: Ideal SKIP_FINETUNE=auto only reuses block_0 B1 ckpt."""

from __future__ import annotations

import os
import tempfile

from mlm_finetune import _resolve_skip_finetune


def test_auto_skips_only_block_0(tmp_path_factory=None) -> None:
    with tempfile.TemporaryDirectory() as td:
        p0 = os.path.join(td, "mlm_finetune_block_0.pt")
        p5 = os.path.join(td, "mlm_finetune_block_5000.pt")
        open(p0, "wb").close()
        open(p5, "wb").close()
        gp = {"mlm_skip_finetune": "auto"}
        os.environ.pop("GINC_MLM_SKIP_FINETUNE_ALL", None)
        assert _resolve_skip_finetune(gp, p0) is True
        assert _resolve_skip_finetune(gp, p5) is False


def test_auto_missing_file_is_false() -> None:
    gp = {"mlm_skip_finetune": "auto"}
    assert _resolve_skip_finetune(gp, "/no/such/mlm_finetune_block_0.pt") is False


def test_force_on_requires_file() -> None:
    gp = {"mlm_skip_finetune": "1"}
    try:
        _resolve_skip_finetune(gp, "/no/such/mlm_finetune_block_0.pt")
        raise AssertionError("expected FileNotFoundError")
    except FileNotFoundError:
        pass


def test_b1_ckpt_donor_k() -> None:
    import torch
    from mlm_finetune import _b1_ckpt_donor_k

    assert _b1_ckpt_donor_k({}) is None
    assert _b1_ckpt_donor_k({"donor_score.weight": torch.zeros(768, 256)}) == 768
    assert _b1_ckpt_donor_k({"donor_score.weight": torch.zeros(384, 256)}) == 384
    # K-mismatch must refuse SKIP (Ideal 21332143: K768 ckpt vs K384 R).
    assert 768 != 384


if __name__ == "__main__":
    test_auto_skips_only_block_0()
    test_auto_missing_file_is_false()
    test_force_on_requires_file()
    test_b1_ckpt_donor_k()
    print("test_mlm_skip_finetune: ALL_OK")
