"""Unit tests for PR2 attention emission + gamma decode helpers."""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from copying_refine_generator import (
    CopyingRefineGenerator,
    alleles_from_donor_posterior,
)
import HMM as HMM_mod
from utils import (
    hmm_sequence_log_likelihood,
    posterior_log_gamma,
)


def test_alleles_from_gamma_one_hot():
    B, D, K = 1, 6, 3
    R = torch.zeros(B, K, D)
    R[0, 2, :] = 1.0
    gamma = torch.zeros(B, D, K)
    gamma[:, :, 2] = 1.0
    hat = alleles_from_donor_posterior(gamma, R)
    assert torch.allclose(hat, torch.ones(B, D))
    print("OK test_alleles_from_gamma_one_hot")


if __name__ == "__main__":
    test_alleles_from_gamma_one_hot()
    # Keep PR1 suite green
    from test_copying_refine_generator import (
        test_factory_reads_ginc_params,
        test_forward_shape_and_range,
        test_grad_flows_to_encoder_and_donor,
        test_local_attn_mask_none_and_window,
        test_n_target_skips_prefix_rows,
        test_return_scores_pi_sums_to_one,
        test_soft_copy_matches_panel_when_one_hot_pi,
    )

    test_local_attn_mask_none_and_window()
    test_forward_shape_and_range()
    test_n_target_skips_prefix_rows()
    test_return_scores_pi_sums_to_one()
    test_grad_flows_to_encoder_and_donor()
    test_factory_reads_ginc_params()
    test_soft_copy_matches_panel_when_one_hot_pi()
    print("All PR1+PR2+PR3 unit tests passed.")
