"""Unit tests for HMM delta threshold helpers (compose/build/resolve)."""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import (
    build_hmm_delta_min,
    resolve_hmm_delta_base,
    sample_batch_indices,
)


def _make_probs(B, D, K, seed=0):
    rng = np.random.default_rng(seed)
    raw = rng.random((B, D, K)).astype(np.float32)
    raw /= raw.sum(axis=-1, keepdims=True)
    return torch.from_numpy(raw)


def test_resolve_hmm_delta_base_defaults():
    assert resolve_hmm_delta_base({}) == 0.0
    assert resolve_hmm_delta_base({"hmm_delta_min": 0.05}) == 0.05
    print("OK test_resolve_hmm_delta_base_defaults")


def test_build_hmm_delta_min_default_zero():
    delta = build_hmm_delta_min(10, "cpu", ginc_params={})
    assert delta.shape == (9,)
    assert abs(float(delta.mean())) < 1e-6
    print("OK test_build_hmm_delta_min_default_zero")


def test_build_hmm_delta_min_optional_slack():
    delta = build_hmm_delta_min(10, "cpu", ginc_params={"hmm_delta_min": 0.1})
    assert abs(float(delta.mean()) - 0.1) < 1e-5
    print("OK test_build_hmm_delta_min_optional_slack")


if __name__ == "__main__":
    test_resolve_hmm_delta_base_defaults()
    test_build_hmm_delta_min_default_zero()
    test_build_hmm_delta_min_optional_slack()
    print("All hmm delta compose tests passed.")
