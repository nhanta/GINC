import torch

from hybrid_emission import hybrid_gap_log_emission, select_sigma_on_heldout

R = torch.tensor([[0.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
M = torch.tensor([[1.0, 0.0, 0.0]])


def test_select_sigma_uses_heldout_and_prefers_large_on_tie():
    x = torch.tensor([[1.0, 0.0]])
    mv = torch.tensor([[1.0, 0.0]])
    good, bad = torch.tensor([[0.9, 0.9]]), torch.tensor([[0.2, 0.0]])
    assert select_sigma_on_heldout({0.5: good, 2.0: bad}, x, mv) == 0.5
    assert select_sigma_on_heldout({0.5: good, 2.0: good}, x, mv) == 2.0


def test_shape_and_typed_sites_are_zero():
    x = torch.tensor([[0.9, 0.2, 0.7]])
    e = hybrid_gap_log_emission(R, x, M, 0.5, "gauss_fixed")
    assert e.shape == (1, 2, 3)
    assert torch.all(e[:, :, 0] == 0)


def test_large_sigma_is_flat():
    x = torch.tensor([[0.1, 0.9, 0.2]])
    e = hybrid_gap_log_emission(R, x, M, 1e6, "gauss_fixed")
    assert e.abs().max() < 1e-9


def test_xhat_equal_prior_is_neutral():
    af = torch.tensor([0.5, 0.02, 0.02])
    x = af.unsqueeze(0).clone()
    Rm = torch.tensor([[0.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    e = hybrid_gap_log_emission(Rm, x, M, 0.5, "gauss_prior", af)
    assert e.abs().max() < 1e-6


def test_fixed_mode_penalises_rare_carrier_but_prior_does_not():
    af = torch.tensor([0.5, 0.02, 0.02])
    x = af.unsqueeze(0).clone()
    Rm = torch.tensor([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    fixed = hybrid_gap_log_emission(Rm, x, M, 0.5, "gauss_fixed")
    prior = hybrid_gap_log_emission(Rm, x, M, 0.5, "gauss_prior", af)
    assert fixed[0, 1, 1] < -1.0
    assert abs(prior[0, 1, 1]) < 1e-6
