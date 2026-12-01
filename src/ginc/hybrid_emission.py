"""Gaussian gap emission for the hybrid copying HMM.

See docs/theory_workspace/HYBRID_EMISSION_PLAN.md. Not wired into decode yet.

Typed sites keep the chip Bernoulli emission. On gap sites:
    gauss_fixed:  z = xhat
    gauss_prior:  z = xhat - panel_af + 1/2
    log e(i, k, j) = -(R_kj - z_ij)^2 / (2 sigma_j^2)
xhat == panel_af gives equal weight to alleles 0 and 1 under gauss_prior, and
sigma -> inf recovers chip-only Li-Stephens.
"""
from __future__ import annotations

from typing import Optional, Union

import torch


def select_sigma_on_heldout(
    p_by_sigma: dict,
    x_true: torch.Tensor,
    M_val: torch.Tensor,
    eps: float = 1e-6,
) -> float:
    """Pick sigma maximising Bernoulli log-likelihood on held-out chip sites.

    p_by_sigma maps sigma -> Prefer-DS alleles (B, D) decoded without M_val.
    Ties go to the larger sigma, which is closer to chip-only Li-Stephens.
    """
    mask = M_val > 0.5
    if not mask.any():
        raise ValueError("M_val has no held-out sites")
    y = (x_true[mask] >= 0.5).to(dtype=torch.float64)
    best_s, best_ll = None, float("-inf")
    for s in sorted(p_by_sigma, reverse=True):
        p = p_by_sigma[s][mask].to(dtype=torch.float64).clamp(eps, 1.0 - eps)
        ll = float((y * p.log() + (1.0 - y) * (1.0 - p).log()).mean())
        if ll > best_ll:
            best_s, best_ll = s, ll
    return float(best_s)


def hybrid_gap_log_emission(
    R: torch.Tensor,
    xhat: torch.Tensor,
    M_chip: torch.Tensor,
    sigma: Union[float, torch.Tensor],
    mode: str = "gauss_prior",
    panel_af: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return (B, K, D) log emission, zero on typed sites.

    R: (K, D) or (B, K, D) donor alleles. xhat, M_chip: (B, D).
    sigma: scalar or (D,). panel_af: (D,), required for gauss_prior.
    """
    if R.dim() == 2:
        R = R.unsqueeze(0).expand(xhat.shape[0], -1, -1)
    R = R.to(dtype=xhat.dtype)
    if mode == "gauss_fixed":
        z = xhat
    elif mode == "gauss_prior":
        if panel_af is None:
            raise ValueError("gauss_prior requires panel_af")
        z = xhat - panel_af.to(xhat).view(1, -1) + 0.5
    else:
        raise ValueError(f"unknown hybrid emission mode: {mode}")
    sig = torch.as_tensor(sigma, dtype=xhat.dtype, device=xhat.device)
    var = sig.clamp_min(1e-6) ** 2
    log_e = -((R - z.unsqueeze(1)) ** 2) / (2.0 * var)
    # Only allele contrast matters inside the HMM; remove the per-site constant.
    log_e = log_e - log_e.max(dim=1, keepdim=True).values
    gap = (M_chip <= 0.5).to(dtype=log_e.dtype).unsqueeze(1)
    return log_e * gap
