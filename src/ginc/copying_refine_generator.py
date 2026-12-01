"""CopyingRefineGenerator: locus encoder + donor soft-copy for GAN-refine (PR1)."""

from __future__ import annotations

import math
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn


def build_local_attn_mask(seq_len: int, window: int, device) -> Optional[torch.Tensor]:
    """Bool mask (L, L): True = blocked. window<=0 → full attention (None)."""
    if window is None or int(window) <= 0:
        return None
    w = int(window)
    idx = torch.arange(seq_len, device=device)
    dist = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs()
    return dist > w


class CopyingRefineGenerator(nn.Module):
    """
    Locus-token Transformer + donor cross-attention soft copy from R_sml.

    forward(x, mask, R=None, n_target=None):
      x, mask: (B, D) — GAIN convention mask 1=visible, 0=hidden
      R: (n_target, K, D) or (B, K, D) panel alleles in {0,1}
      n_target: if set, only last n_target rows use donor path; earlier rows
                return x (Hat_X uses context where mask=1, so ref rows are unused)

    Returns soft alleles in (0, 1). Optionally return donor scores if return_scores.
    """

    def __init__(
        self,
        num_features: int,
        n_donors: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        tau: float = 1.0,
        residual_scale: float = 0.1,
        attn_window: int = 128,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model={d_model} must be divisible by nhead={nhead}")
        self.num_features = int(num_features)
        self.n_donors = int(n_donors)
        self.d_model = int(d_model)
        self.tau = float(tau)
        self.residual_scale = float(residual_scale)
        self.attn_window = int(attn_window)

        self.allele_proj = nn.Linear(1, d_model)
        self.mask_embed = nn.Embedding(2, d_model)
        self.pos_embed = nn.Embedding(self.num_features, d_model)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.donor_allele_emb = nn.Embedding(2, d_model)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.residual_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _encode_loci(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x, mask (B, D) → h (B, D, d)."""
        B, D = x.shape
        if D != self.num_features:
            raise ValueError(
                f"CopyingRefineGenerator expected D={self.num_features}, got {D}"
            )
        a = self.allele_proj(x.unsqueeze(-1))
        m_idx = (mask > 0.5).long()
        pos = self.pos_embed(torch.arange(D, device=x.device))
        h = a + self.mask_embed(m_idx) + pos.unsqueeze(0)
        attn_mask = build_local_attn_mask(D, self.attn_window, x.device)
        h = self.encoder(h, mask=attn_mask)
        return h

    def _donor_soft_copy(
        self,
        h: torch.Tensor,
        R: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        h: (B, D, d), R: (B, K, D)
        returns hat (B, D), pi (B, D, K), scores (B, D, K)
        """
        B, D, _ = h.shape
        K = R.shape[1]
        if R.shape[0] != B or R.shape[2] != D:
            raise ValueError(f"R shape {tuple(R.shape)} incompatible with h {(B, D)}")
        if K != self.n_donors:
            # allow runtime K ≤ configured emb; still use provided K
            pass

        q = self.W_q(h)
        r_bits = torch.clamp(R, 0.0, 1.0).round().long().clamp(0, 1)
        r_emb = self.donor_allele_emb(r_bits)
        k = self.W_k(r_emb)
        scale = math.sqrt(float(self.d_model))
        scores = torch.einsum("bjd,bkjd->bjk", q, k) / scale
        pi = torch.softmax(scores / max(self.tau, 1e-6), dim=-1)
        soft = torch.einsum("bjk,bkj->bj", pi, R.float())

        eps = 1e-6
        soft_c = soft.clamp(eps, 1.0 - eps)
        resid = self.residual_head(h).squeeze(-1)
        logits = torch.logit(soft_c) + self.residual_scale * resid
        hat = torch.sigmoid(logits)
        return hat, pi, scores

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        R: Optional[torch.Tensor] = None,
        n_target: Optional[int] = None,
        return_scores: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if x.dim() != 2 or mask.shape != x.shape:
            raise ValueError("x and mask must be (B, D) with matching shapes")

        B, D = x.shape
        n_tgt = int(n_target) if n_target is not None else B
        if n_tgt <= 0 or n_tgt > B:
            raise ValueError(f"n_target={n_target} invalid for batch {B}")

        if R is None:
            raise ValueError("CopyingRefineGenerator requires R (B_tgt, K, D)")

        if R.dim() != 3:
            raise ValueError(f"R must be (B,K,D), got {tuple(R.shape)}")

        if R.shape[0] == B and n_tgt < B:
            R_tgt = R[-n_tgt:]
        elif R.shape[0] == n_tgt:
            R_tgt = R
        else:
            raise ValueError(
                f"R batch {R.shape[0]} must equal n_target={n_tgt} or full B={B}"
            )

        x_tgt = x[-n_tgt:]
        m_tgt = mask[-n_tgt:]
        h = self._encode_loci(x_tgt, m_tgt)
        hat_tgt, pi, scores = self._donor_soft_copy(h, R_tgt)

        if n_tgt == B:
            out = hat_tgt
        else:
            out = x.clone()
            out[-n_tgt:] = hat_tgt

        if return_scores:
            return out, pi, scores
        return out


def alleles_from_donor_posterior(
    posterior: torch.Tensor,
    R: torch.Tensor,
) -> torch.Tensor:
    """posterior (B, D, K), R (B, K, D) → soft alleles (B, D)."""
    return torch.einsum("bjk,bkj->bj", posterior, R.float())


def build_copying_refine_generator(num_features: int, n_donors: int, ginc_params: dict):
    """Factory from ginc_params (no hard-coded train hyperparams in call sites)."""
    return CopyingRefineGenerator(
        num_features=num_features,
        n_donors=n_donors,
        d_model=int(ginc_params.get("copying_d_model", 128)),
        nhead=int(ginc_params.get("copying_nhead", 4)),
        num_layers=int(ginc_params.get("copying_num_layers", 2)),
        dim_feedforward=int(ginc_params.get("copying_dim_ff", 256)),
        dropout=float(ginc_params.get("copying_dropout", 0.1)),
        tau=float(ginc_params.get("copying_tau", 1.0)),
        residual_scale=float(ginc_params.get("copying_residual_scale", 0.1)),
        attn_window=int(ginc_params.get("copying_attn_window", 128)),
    )
