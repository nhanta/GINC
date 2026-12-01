#!/usr/bin/env python3
"""Unit checks for Ideal LD block env knobs."""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import LDRepresentativeSelector, resolve_ld_block_params


def test_resolve_ld_block_params_ideal_defaults():
    leak = [k for k in list(os.environ) if k.startswith("GINC_LD_")]
    saved = {k: os.environ.pop(k) for k in leak}
    try:
        kn = resolve_ld_block_params({})
        assert kn["threshold"] == 0.5
        assert kn["min_block_size"] == 20
        assert kn["max_block_size"] == 1000
        os.environ["GINC_LD_RECOMB_DIFF_THRESHOLD"] = "10"
        os.environ["GINC_LD_MAX_BLOCK_SITES"] = "500"
        kn2 = resolve_ld_block_params({})
        assert kn2["threshold"] == 10.0
        assert kn2["max_block_size"] == 500
    finally:
        for k in list(os.environ):
            if k.startswith("GINC_LD_"):
                os.environ.pop(k, None)
        for k, v in saved.items():
            os.environ[k] = v


def test_make_ld_blocks_respects_max_block_size():
    # Flat rates: no Δ>thr splits; max_block must still chop.
    rates = np.full(3500, 1.0, dtype=np.float64)
    sel = LDRepresentativeSelector(
        K=8, threshold=10.0, min_block_size=20, max_block_size=1000
    )
    blocks = sel._make_ld_blocks(rates)
    lens = [e - s for s, e in blocks]
    assert max(lens) <= 1000
    assert len(blocks) >= 3


def test_ideal_threshold_splits_hotspot_jump():
    rates = np.concatenate(
        [np.full(100, 0.5), np.full(100, 2.0), np.full(100, 0.5)]
    )
    sel = LDRepresentativeSelector(
        K=8, threshold=0.5, min_block_size=20, max_block_size=1000
    )
    blocks = sel._make_ld_blocks(rates)
    assert len(blocks) >= 2
    # Legacy thr=10 would not split this mild hotspot.
    sel10 = LDRepresentativeSelector(
        K=8, threshold=10.0, min_block_size=20, max_block_size=10000
    )
    assert len(sel10._make_ld_blocks(rates)) == 1


if __name__ == "__main__":
    test_resolve_ld_block_params_ideal_defaults()
    test_make_ld_blocks_respects_max_block_size()
    test_ideal_threshold_splits_hotspot_jump()
    print("ok ld_block_params")
