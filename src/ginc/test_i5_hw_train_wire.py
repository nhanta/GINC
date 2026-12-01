"""I5 train wire: genetic-window H_W residual (not occupancy mean / not H_j-only)."""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ginc import (
    apply_mode_i_train_loss_defaults,
    resolve_hmm_constraint_use_Hw,
)
from utils import (
    entropy_from_occupancy,
    segment_H_W_from_gamma,
)


def test_resolve_hmm_constraint_use_Hw_defaults():
    # Non-Ideal → legacy H_j (False) unless env/param set.
    old_ideal = os.environ.pop("GINC_IDEAL_IMPUTE", None)
    old_hw = os.environ.pop("GINC_HMM_CONSTRAINT_USE_HW", None)
    try:
        gp = {}
        assert resolve_hmm_constraint_use_Hw(gp) is False
        assert gp["hmm_constraint_use_Hw"] is False

        gp_ideal = {"ideal_impute": True}
        assert resolve_hmm_constraint_use_Hw(gp_ideal) is True

        os.environ["GINC_HMM_CONSTRAINT_USE_HW"] = "1"
        gp2 = {}
        assert resolve_hmm_constraint_use_Hw(gp2) is True

        os.environ["GINC_HMM_CONSTRAINT_USE_HW"] = "0"
        gp3 = {"ideal_impute": True}
        # Explicit env off overrides Ideal default when key unset.
        assert resolve_hmm_constraint_use_Hw(gp3) is False
    finally:
        if old_ideal is None:
            os.environ.pop("GINC_IDEAL_IMPUTE", None)
        else:
            os.environ["GINC_IDEAL_IMPUTE"] = old_ideal
        if old_hw is None:
            os.environ.pop("GINC_HMM_CONSTRAINT_USE_HW", None)
        else:
            os.environ["GINC_HMM_CONSTRAINT_USE_HW"] = old_hw
    print("OK test_resolve_hmm_constraint_use_Hw_defaults")


def test_apply_defaults_sets_Hw_for_ideal():
    old = os.environ.pop("GINC_HMM_CONSTRAINT_USE_HW", None)
    old_ideal = os.environ.pop("GINC_IDEAL_IMPUTE", None)
    try:
        gp = {"ideal_impute": True}
        apply_mode_i_train_loss_defaults(gp)
        assert gp["hmm_constraint_use_Hw"] is True
        gp2 = {}
        apply_mode_i_train_loss_defaults(gp2)
        assert gp2["hmm_constraint_use_Hw"] is False
    finally:
        if old is None:
            os.environ.pop("GINC_HMM_CONSTRAINT_USE_HW", None)
        else:
            os.environ["GINC_HMM_CONSTRAINT_USE_HW"] = old
        if old_ideal is None:
            os.environ.pop("GINC_IDEAL_IMPUTE", None)
        else:
            os.environ["GINC_IDEAL_IMPUTE"] = old_ideal
    print("OK test_apply_defaults_sets_Hw_for_ideal")


if __name__ == "__main__":
    test_resolve_hmm_constraint_use_Hw_defaults()
    test_apply_defaults_sets_Hw_for_ideal()
    print("All I5 H_W train-wire tests passed.")
