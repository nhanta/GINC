"""Lean contracts for Ideal Stage~B product defaults (theory L_sup)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mlm_finetune import (
    _ideal_b1_constraint_enabled,
    apply_ideal_b1_product_defaults,
)

_ENV_KEYS = (
    "GINC_MLM_THEORY_LSUP",
    "GINC_MLM_PHEAD_BCE_SCALE",
    "GINC_DONOR_SHARPEN",
    "GINC_TRAIN_SHARPEN",
    "GINC_HMM_CONSTRAINT_ENABLED",
)


def _clear_env():
    saved = {k: os.environ.pop(k, None) for k in _ENV_KEYS}
    return saved


def _restore_env(saved):
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def test_product_defaults_theory_lsup():
    saved = _clear_env()
    try:
        gp = apply_ideal_b1_product_defaults({})
        assert gp["mlm_theory_lsup"] == 1
        assert gp["donor_sharpen"] == "soft"
        assert gp["train_sharpen"] == "soft"
        assert float(gp["mlm_phead_bce_scale"]) == 0.0
        assert _ideal_b1_constraint_enabled(gp) is False
    finally:
        _restore_env(saved)
    print("OK test_product_defaults_theory_lsup")


def test_legacy_opt_out_ste_phead():
    saved = _clear_env()
    try:
        os.environ["GINC_MLM_THEORY_LSUP"] = "0"
        os.environ["GINC_TRAIN_SHARPEN"] = "ste_hard"
        os.environ["GINC_MLM_PHEAD_BCE_SCALE"] = "1"
        gp = apply_ideal_b1_product_defaults({})
        assert gp["mlm_theory_lsup"] == 0
        assert gp["donor_sharpen"] == "ste_hard"
        assert float(gp["mlm_phead_bce_scale"]) == 1.0
    finally:
        _restore_env(saved)
    print("OK test_legacy_opt_out_ste_phead")


def test_job_submit_ideal_shell_defaults():
    sh = Path(__file__).resolve().parent.parent / "job_submit_ideal_impute.sh"
    text = sh.read_text(encoding="utf-8")
    assert 'GINC_MLM_THEORY_LSUP="${GINC_MLM_THEORY_LSUP:-1}"' in text
    assert 'GINC_MLM_PHEAD_BCE_SCALE="${GINC_MLM_PHEAD_BCE_SCALE:-0}"' in text
    assert 'GINC_TRAIN_SHARPEN="${GINC_TRAIN_SHARPEN:-soft}"' in text
    assert 'GINC_HMM_CONSTRAINT_ENABLED="${GINC_HMM_CONSTRAINT_ENABLED:-0}"' in text
    print("OK test_job_submit_ideal_shell_defaults")


def main():
    test_product_defaults_theory_lsup()
    test_legacy_opt_out_ste_phead()
    test_job_submit_ideal_shell_defaults()
    print("All Ideal B1 product-default tests passed.")


if __name__ == "__main__":
    main()
