"""Job B1 fine-tune helpers: chip split, freeze, STE hard decode.

Activated when ``mlm_phase=finetune`` (env ``GINC_MLM_PHASE=finetune``).
Does not modify legacy MLP refine when phase is unset.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mlm_pretrain import (
    LocusAlleleMLM,
    mlm_sliding_windows,
    mlm_windows_per_epoch,
    setdefault_mlm_params,
)
from ls_gamma_decode import (
    is_ls_gamma_eval_mode,
    ls_gamma_impute_alleles,
    resolve_ls_decode_params,
)


def _as_bool_flag(val, default=False):
    if val is None:
        return bool(default)
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("",):
        return bool(default)
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    return bool(default)


def _ideal_b1_constraint_enabled(ginc_params: Dict[str, Any]) -> bool:
    """Train-time H_W hinge on Ideal B1 only when explicitly enabled.

    Production Ideal leaves this off (theory L_sup = BCE(soft ã, X; M) only).
    Env ``GINC_HMM_CONSTRAINT_ENABLED=1`` turns on the paper Stage~B copying
    entropy term using donor softmax weights as the copying posterior.
    """
    raw = os.environ.get("GINC_HMM_CONSTRAINT_ENABLED")
    if raw is not None and str(raw).strip() != "":
        return _as_bool_flag(raw, False)
    if "hmm_constraint_enabled" in ginc_params:
        return _as_bool_flag(ginc_params.get("hmm_constraint_enabled"), False)
    return False


def apply_ideal_b1_product_defaults(ginc_params: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve Ideal Stage~B product defaults (theory L_sup).

    Default ON: ``donor_sharpen=soft``, ``mlm_phead_bce_scale=0``,
    ``mlm_theory_lsup=1`` → loss BCE(soft ã, X; M_chip). H_W hinge stays off
    via ``_ideal_b1_constraint_enabled``. Opt-out:
    ``GINC_MLM_THEORY_LSUP=0`` (+ optional STE / P-head env).
    Mutates and returns ``ginc_params``.
    """
    _env_sh = (
        os.environ.get("GINC_DONOR_SHARPEN")
        or os.environ.get("GINC_TRAIN_SHARPEN")
        or ""
    ).strip().lower()
    if _env_sh:
        ginc_params["donor_sharpen"] = _env_sh
    else:
        _sharpen_raw = (
            ginc_params.get("donor_sharpen")
            or ginc_params.get("train_sharpen")
            or "soft"
        )
        ginc_params["donor_sharpen"] = str(_sharpen_raw).strip().lower() or "soft"

    _env_phead = (os.environ.get("GINC_MLM_PHEAD_BCE_SCALE") or "").strip()
    if _env_phead != "":
        ginc_params["mlm_phead_bce_scale"] = float(_env_phead)
    else:
        ginc_params.setdefault("mlm_phead_bce_scale", 0.0)

    _raw_theory = os.environ.get("GINC_MLM_THEORY_LSUP")
    if _raw_theory is not None and str(_raw_theory).strip() != "":
        _theory = _as_bool_flag(_raw_theory, True)
    elif "mlm_theory_lsup" in ginc_params:
        _theory = _as_bool_flag(ginc_params.get("mlm_theory_lsup"), True)
    else:
        _theory = True
    ginc_params["mlm_theory_lsup"] = 1 if _theory else 0
    if _theory:
        ginc_params["donor_sharpen"] = "soft"
        ginc_params["train_sharpen"] = "soft"
        ginc_params["mlm_phead_bce_scale"] = 0.0
        ginc_params["mlm_chip_dropout"] = 0.0
        ginc_params["mlm_ste_switch_scale"] = 0.0
        ginc_params["mlm_rare_loss_pow"] = 0.0
    return ginc_params


def _b1_copying_entropy_hinge(
    donor_w: torch.Tensor, ginc_params: Dict[str, Any]
) -> torch.Tensor:
    """Hinge on segment entropy of Ideal B1 donor softmax ``w`` (B,T,K).

    Uses ``w`` as a per-locus copying posterior over the MLM train window
    (same donors as STE). Not full-chromosome FB γ; enough to turn the
    paper Stage~B constraint on/off without the refine CopyingImputer path.
    """
    from utils import segment_H_W_from_gamma  # noqa: PLC0415

    if donor_w.dim() != 3 or int(donor_w.shape[1]) < 2:
        return donor_w.new_zeros(())
    # Drop last locus to match H_W window convention on γ_{1:D-1}.
    gamma_L = torch.nan_to_num(donor_w[:, :-1, :], nan=0.0, posinf=0.0, neginf=0.0)
    gamma_L = gamma_L.clamp_min(1e-8)
    gamma_L = gamma_L / gamma_L.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    t_l = int(gamma_L.shape[1])
    ws = torch.zeros(1, dtype=torch.long, device=donor_w.device)
    we = torch.tensor([t_l], dtype=torch.long, device=donor_w.device)
    tau = float(ginc_params.get("hmm_copy_window_tau") or 1.0)
    H_W = segment_H_W_from_gamma(gamma_L, ws, we, tau=tau, ginc_params=ginc_params)
    return torch.nan_to_num(F.relu(H_W), nan=0.0, posinf=0.0, neginf=0.0).mean()


def fixed_chip_train_val_split(
    M_chip: np.ndarray,
    chip_val_frac: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fixed per-haplotype chip train/val split. Union == chip; disjoint."""
    M = np.asarray(M_chip, dtype=np.float32)
    train = np.zeros_like(M, dtype=np.float32)
    val = np.zeros_like(M, dtype=np.float32)
    rng = np.random.default_rng(int(seed))
    frac = float(chip_val_frac)
    for i in range(M.shape[0]):
        idx = np.flatnonzero(M[i] > 0.5)
        if idx.size == 0:
            continue
        rng.shuffle(idx)
        if idx.size >= 2:
            n_val = min(max(1, int(round(frac * idx.size))), idx.size - 1)
        else:
            n_val = 0
        val_idx, train_idx = idx[:n_val], idx[n_val:]
        val[i, val_idx] = 1.0
        train[i, train_idx] = 1.0
    return train, val


def chip_train_context_dropout(
    M_train: torch.Tensor,
    drop_frac: float,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Hide a random subset of chip_train in the encoder context.

    Dropped sites keep true-chip labels for P-head (no non-chip / Beagle leak).
    Returns ``(M_context, M_dropped)``: disjoint, union equals train. Keeps at
    least one visible chip_train per hap when two or more exist.
    """
    ctx = M_train.to(dtype=torch.float32)
    dropped = torch.zeros_like(ctx)
    frac = float(drop_frac or 0)
    if frac <= 0:
        return ctx, dropped
    frac = min(max(frac, 0.0), 0.95)
    m_np = (M_train.detach().cpu().numpy() > 0.5)
    drop_np = np.zeros(m_np.shape, dtype=np.float32)
    for i in range(m_np.shape[0]):
        idx = np.flatnonzero(m_np[i])
        if idx.size <= 1:
            continue
        n_drop = int(round(frac * int(idx.size)))
        n_drop = min(max(n_drop, 0), int(idx.size) - 1)
        if n_drop < 1:
            continue
        chosen = rng.choice(idx, size=n_drop, replace=False)
        drop_np[i, chosen] = 1.0
    dropped = torch.as_tensor(drop_np, device=M_train.device, dtype=ctx.dtype)
    ctx = ((M_train > 0.5).to(dtype=ctx.dtype) * (1.0 - dropped)).contiguous()
    return ctx, dropped


def build_mlm_b1_chip_only_target(
    alleles: torch.Tensor,
    M_chip: torch.Tensor,
    chip_alleles: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Target haplotypes for B1: chip-observed alleles only; gaps are NaN.

    Gaps must not carry Beagle/imputed template alleles — the model fills them.
    """
    src = chip_alleles if chip_alleles is not None else alleles
    m = M_chip > 0.5
    out = torch.full_like(src, float("nan"))
    return torch.where(m, src, out)


def build_mlm_b1_refine_context(
    M_train: torch.Tensor,
    M_val: torch.Tensor,
    M_imputed: torch.Tensor,
    M_qc: torch.Tensor,
) -> torch.Tensor:
    """Encoder visibility for refine-style B1: chip_train + reliable imputed.

    Hide chip_val holdout and qc-flagged imputed loci (model must fill those).
    """
    train = M_train > 0.5
    val = M_val > 0.5
    reliable = (M_imputed > 0.5) & (M_qc <= 0.5)
    vis = (train | reliable) & (~val)
    return vis.to(dtype=torch.float32)


def build_pbwt_query_chip_train(
    alleles: torch.Tensor,
    M_train: torch.Tensor,
    af_prior: torch.Tensor,
) -> torch.Tensor:
    """PBWT query: chip_train alleles visible; elsewhere AF (holdout-safe)."""
    fill = af_prior.view(1, -1).to(dtype=alleles.dtype, device=alleles.device)
    if fill.shape[1] != alleles.shape[1]:
        raise ValueError("af_prior length must match n_loci")
    vis = M_train > 0.5
    return torch.where(
        vis,
        torch.nan_to_num(alleles, nan=0.5),
        fill.expand_as(alleles),
    )


def local_donor_agree(
    R_win: torch.Tensor,
    truth: torch.Tensor,
    vis: torch.Tensor,
    radius: int,
) -> torch.Tensor:
    """Per-locus donor agreement scores (B, T, K).

    Box-filter of chip_train matches along the window so different loci can
    prefer different donors (recombinant mosaics).
    """
    if R_win.dim() == 2:
        R_win = R_win.unsqueeze(0).expand(truth.shape[0], -1, -1)
    match = (1.0 - (R_win - truth.unsqueeze(1)).abs()) * vis.unsqueeze(1)
    B, K, T = match.shape
    if radius <= 0:
        return match.sum(dim=-1).unsqueeze(1).expand(-1, T, -1)
    ksize = 2 * int(radius) + 1
    x = match.reshape(B * K, 1, T)
    x = F.pad(x, (radius, radius), mode="constant", value=0.0)
    # sum-pool ≈ avg_pool * ksize
    pooled = F.avg_pool1d(x, kernel_size=ksize, stride=1) * float(ksize)
    return pooled.reshape(B, K, T).transpose(1, 2).contiguous()


def nearest_chip_donor_alleles(
    R: torch.Tensor,
    truth: torch.Tensor,
    vis: torch.Tensor,
) -> torch.Tensor:
    """Copy alleles from the donor best matching the nearest chip_train locus.

    ``R``: (B,K,D) or (K,D); ``truth``/``vis``: (B,D).
    Ceiling path for recombinant mosaics when segment donors sit in ``R``.
    """
    if R.dim() == 2:
        R = R.unsqueeze(0).expand(truth.shape[0], -1, -1)
    B, K, D = R.shape
    device = R.device
    pred = torch.zeros(B, D, device=device, dtype=R.dtype)
    for b in range(B):
        chips = torch.nonzero(vis[b] > 0.5, as_tuple=False).flatten()
        if chips.numel() == 0:
            # no chip_train: fall back to donor 0
            pred[b] = R[b, 0]
            continue
        # best donor at each chip_train site
        k_chip = []
        for j in chips.tolist():
            match = 1.0 - (R[b, :, j] - truth[b, j]).abs()
            k_chip.append(int(match.argmax().item()))
        k_chip_t = torch.tensor(k_chip, device=device, dtype=torch.long)
        # map each locus to nearest chip_train index
        # chips: (C,), loci: (D,)
        loci = torch.arange(D, device=device)
        dist = (loci.unsqueeze(1) - chips.unsqueeze(0)).abs()  # (D,C)
        nearest = dist.argmin(dim=1)  # (D,)
        k_locus = k_chip_t[nearest]  # (D,)
        pred[b] = R[b, k_locus, torch.arange(D, device=device)]
    return pred


def _iter_hap_slices(n_hap: int, batch_size: int):
    n = max(0, int(n_hap))
    bs = int(batch_size or 0)
    if n == 0:
        return
    if bs <= 0 or bs >= n:
        yield slice(0, n)
        return
    for start in range(0, n, bs):
        yield slice(start, min(start + bs, n))


def _align_donor_panel(R: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    if R.dim() == 2:
        R = R.unsqueeze(0).expand(truth.shape[0], -1, -1)
    if R.device != truth.device or R.dtype != truth.dtype:
        R = R.to(device=truth.device, dtype=truth.dtype)
    return R


def piecewise_chip_donor_alleles(
    R: torch.Tensor,
    truth: torch.Tensor,
    vis: torch.Tensor,
    radius: int,
    batch_size: int = 0,
) -> torch.Tensor:
    """Copy donor alleles with mosaic-aware chip_train identity.

    Donor at each chip_train site is scored on a local window of chip_train
    matches (not a single SNP — 1-SNP argmax is chance-level at large K).
    Every locus then copies the donor of the nearest chip_train site so a
    recombination break only contaminates chip_val between the two flanking
    train SNPs, not a wide box-filter mix.
    ``batch_size`` > 0 slices haplotypes so GAsP-scale (N,K,D) scores fit VRAM.
    """
    if vis.dim() != 2:
        raise ValueError("vis must be (n_hap, n_loci)")
    n = int(truth.shape[0])
    parts = []
    shared = R.dim() == 2
    for sl in _iter_hap_slices(n, batch_size):
        Rb = R if shared else R[sl]
        parts.append(
            _piecewise_chip_donor_alleles_one(Rb, truth[sl], vis[sl], radius)
        )
    if len(parts) == 1:
        return parts[0]
    return torch.cat(parts, dim=0)


def _piecewise_chip_donor_alleles_one(
    R: torch.Tensor,
    truth: torch.Tensor,
    vis: torch.Tensor,
    radius: int,
) -> torch.Tensor:
    R = _align_donor_panel(R, truth)
    r = max(0, int(radius))
    scores = local_donor_agree(R, truth, vis, r)
    k_all = scores.argmax(dim=-1)
    B, K, D = R.shape
    device = R.device
    pred = torch.zeros(B, D, device=device, dtype=R.dtype)
    loci = torch.arange(D, device=device)
    for b in range(B):
        chips = torch.nonzero(vis[b] > 0.5, as_tuple=False).flatten()
        if chips.numel() == 0:
            pred[b] = R[b, 0]
            continue
        k_chip = k_all[b, chips]
        dist = (loci.unsqueeze(1) - chips.unsqueeze(0)).abs()
        nearest = dist.argmin(dim=1)
        k_locus = k_chip[nearest]
        pred[b] = R[b, k_locus, loci]
    return pred


def apply_mlm_freeze(model: LocusAlleleMLM, mode: str) -> None:
    """Freeze embeds + early encoder layers per ``mlm_freeze_mode``."""
    mode = str(mode or "last2").lower()
    for p in model.parameters():
        p.requires_grad = True
    if mode in ("none", "off", ""):
        return
    for p in model.allele_embed.parameters():
        p.requires_grad = False
    for p in model.pos_embed.parameters():
        p.requires_grad = False
    layers = list(model.encoder.layers)
    n = len(layers)
    if mode in ("encoder_all", "all"):
        for layer in layers:
            for p in layer.parameters():
                p.requires_grad = False
        return
    if n < 2:
        print("WARNING: mlm_freeze_mode=last2 but L<2; training full encoder")
        for p in model.allele_embed.parameters():
            p.requires_grad = True
        for p in model.pos_embed.parameters():
            p.requires_grad = True
        return
    for layer in layers[:-2]:
        for p in layer.parameters():
            p.requires_grad = False


from hybrid_emission import select_sigma_on_heldout


def ste_hard_allele(
    soft_weights: torch.Tensor,
    donor_alleles: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """STE hard gather of donor alleles.

    soft_weights: (B, K) or (B, T, K)
    donor_alleles: (K, T) binary/float in [0,1]
    Returns hard_a, soft_a, ste_a with shapes (B, T).
    """
    if soft_weights.dim() == 2:
        w = soft_weights
        soft_a = torch.matmul(w, donor_alleles)
        k_star = w.argmax(dim=-1)
        hard_a = donor_alleles[k_star]
    elif soft_weights.dim() == 3:
        w = soft_weights
        soft_a = torch.einsum("btk,kt->bt", w, donor_alleles)
        k_star = w.argmax(dim=-1)
        hard_a = donor_alleles.transpose(0, 1)[None].expand(w.shape[0], -1, -1)
        hard_a = torch.gather(hard_a, 2, k_star.unsqueeze(-1)).squeeze(-1)
    else:
        raise ValueError("soft_weights must be (B,K) or (B,T,K)")
    ste_a = hard_a + (soft_a - soft_a.detach())
    return hard_a, soft_a, ste_a


def masked_bce_loss(
    pred: torch.Tensor,
    tgt: torch.Tensor,
    m: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Masked BCE mean. Optional ``weight`` (broadcastable) upweights rare sites.

    Empty mask returns ``pred.sum() * 0`` to keep autograd.
    """
    mask = m > 0.5
    if not bool(mask.any()):
        return pred.sum() * 0.0
    pred_c = pred.clamp(1e-6, 1.0 - 1e-6)
    bce = F.binary_cross_entropy(pred_c, tgt, reduction="none")
    if weight is None:
        return bce[mask].mean()
    w = weight.to(device=bce.device, dtype=bce.dtype)
    if w.dim() < bce.dim():
        while w.dim() < bce.dim():
            w = w.unsqueeze(0)
    w = w.expand_as(bce)
    w = torch.where(mask, w, torch.zeros_like(w))
    return (bce * w).sum() / w.sum().clamp_min(1e-8)


def rare_typed_loss_weight(
    win_start: int,
    win_len: int,
    panel_maf: Optional[torch.Tensor],
    rare_pow: float,
    rare_maf_max: float,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """(1, T) weights: 1 + rare_pow on panel-rare sites (Ideal-Impute B1)."""
    if panel_maf is None or abs(float(rare_pow)) < 1e-15:
        return None
    maf = torch.as_tensor(panel_maf, device=device, dtype=torch.float32).view(-1)
    if maf.numel() < win_start + win_len:
        return None
    slice_maf = maf[win_start : win_start + win_len]
    rare = (slice_maf <= float(rare_maf_max)).to(dtype=torch.float32)
    return (1.0 + float(rare_pow) * rare).view(1, -1)


def masked_chip_val_stats(
    pred: torch.Tensor,
    tgt: torch.Tensor,
    m_val: torch.Tensor,
) -> Tuple[float, float]:
    """P-head BCE + hard accuracy on chip_val mask (train-batch diagnostic)."""
    mask = m_val > 0.5
    if not bool(mask.any()):
        return float("nan"), float("nan")
    bce = float(masked_bce_loss(pred, tgt, m_val).item())
    hard = (pred >= 0.5).to(dtype=tgt.dtype)
    acc = float(((hard == tgt)[mask]).float().mean().item())
    return bce, acc


def chip_val_gate_metrics(
    p: torch.Tensor,
    truth: torch.Tensor,
    M_val: torch.Tensor,
    max_err: float,
    min_accept: float,
) -> Dict[str, Any]:
    """Hard round-err gate on chip_val loci."""
    # CPU path avoids post-LS CUDA sync stalls when VRAM is near full.
    p = p.detach().cpu()
    truth = truth.detach().cpu()
    M_val = M_val.detach().cpu()
    hard = (p >= 0.5).to(dtype=truth.dtype)
    err_list = []
    n = p.shape[0]
    for i in range(n):
        m = M_val[i] > 0.5
        if not bool(m.any()):
            continue
        e = (hard[i, m] - truth[i, m]).abs().mean()
        err_list.append(float(e.item()))
    if not err_list:
        return {
            "err_GINC_mu": float("nan"),
            "accept_frac": 0.0,
            "GATE": "NO-GO",
            "gate_sc": float("inf"),
            "n_eval": 0,
        }
    err_mu = float(sum(err_list) / len(err_list))
    accept = float(sum(1 for e in err_list if e <= max_err) / len(err_list))
    gate = "GO" if (err_mu <= max_err and accept >= min_accept) else "NO-GO"
    gate_sc = err_mu + max(0.0, float(min_accept) - accept)
    return {
        "err_GINC_mu": err_mu,
        "accept_frac": accept,
        "GATE": gate,
        "gate_sc": gate_sc,
        "n_eval": len(err_list),
    }


class MLMFineTuneHead(nn.Module):
    """P-head + per-locus donor scores over R_sml."""

    def __init__(self, d_model: int, n_donors: int):
        super().__init__()
        self.p_head = nn.Linear(d_model, 1)
        self.donor_score = nn.Linear(d_model, n_donors)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.p_head(h).squeeze(-1)
        scores = self.donor_score(h)
        return logits, scores


def init_phead_from_encoder(
    ft_head: MLMFineTuneHead, encoder: LocusAlleleMLM
) -> None:
    """Initialize B1 logit P-head from A1 2-class MLM weights (p1 − p0)."""
    mlm = encoder.head
    if not isinstance(mlm, nn.Linear) or not isinstance(ft_head.p_head, nn.Linear):
        return
    if mlm.weight.shape[0] < 2:
        return
    if ft_head.p_head.weight.shape[1] != mlm.weight.shape[1]:
        return
    with torch.no_grad():
        ft_head.p_head.weight.copy_((mlm.weight[1] - mlm.weight[0]).unsqueeze(0))
        if ft_head.p_head.bias is not None and mlm.bias is not None:
            ft_head.p_head.bias.copy_((mlm.bias[1] - mlm.bias[0]).unsqueeze(0))


def phead_probs_from_encoder(encoder: LocusAlleleMLM, h: torch.Tensor) -> torch.Tensor:
    """Allele-1 probability from the A1 MLM head (not a scratch B1 Linear)."""
    logits = encoder.head(h)
    return F.softmax(logits, dim=-1)[..., 1]


def flanking_chip_donor_disagree(
    R: torch.Tensor,
    truth: torch.Tensor,
    vis: torch.Tensor,
    radius: int,
    batch_size: int = 0,
) -> torch.Tensor:
    """True at loci whose left vs right chip_train MAP donors differ.

    Copy is reliable inside an IBD run (same flanking donor). Chip_val in a
    donor-switch gap is the geometric ceiling; those cells use P-head.
    """
    if vis.dim() != 2:
        raise ValueError("vis must be (n_hap, n_loci)")
    n = int(truth.shape[0])
    parts = []
    shared = R.dim() == 2
    for sl in _iter_hap_slices(n, batch_size):
        Rb = R if shared else R[sl]
        parts.append(
            _flanking_chip_donor_disagree_one(Rb, truth[sl], vis[sl], radius)
        )
    if len(parts) == 1:
        return parts[0]
    return torch.cat(parts, dim=0)


def chip_train_inter_gap_mask(vis: torch.Tensor) -> torch.Tensor:
    """True at loci strictly between consecutive chip_train sites (per hap)."""
    if vis.dim() != 2:
        raise ValueError("vis must be (n_hap, n_loci)")
    B, D = vis.shape
    gap = torch.zeros(B, D, dtype=torch.bool, device=vis.device)
    for b in range(B):
        chips = torch.nonzero(vis[b] > 0.5, as_tuple=False).flatten()
        n_c = int(chips.numel())
        if n_c < 2:
            continue
        for i in range(n_c - 1):
            lo = int(chips[i].item()) + 1
            hi = int(chips[i + 1].item())
            if lo < hi:
                gap[b, lo:hi] = True
    return gap


def _flanking_chip_donor_disagree_one(
    R: torch.Tensor,
    truth: torch.Tensor,
    vis: torch.Tensor,
    radius: int,
) -> torch.Tensor:
    R = _align_donor_panel(R, truth)
    r = max(0, int(radius))
    scores = local_donor_agree(R, truth, vis, r)
    k_all = scores.argmax(dim=-1)
    B, D = vis.shape
    disagree = torch.zeros(B, D, dtype=torch.bool, device=vis.device)
    for b in range(B):
        chips = torch.nonzero(vis[b] > 0.5, as_tuple=False).flatten()
        n_c = int(chips.numel())
        if n_c < 2:
            continue
        k_c = k_all[b, chips]
        loci = torch.arange(D, device=vis.device)
        pos_r = torch.searchsorted(chips, loci, right=False)
        pos_l = pos_r - 1
        has_r = pos_r < n_c
        has_l = pos_l >= 0
        k_l = k_c[pos_l.clamp(min=0)]
        k_r = k_c[pos_r.clamp(max=n_c - 1)]
        disagree[b] = has_l & has_r & (k_l != k_r)
    return disagree


def blend_phead_on_donor_switch(
    p_phead: torch.Tensor,
    p_copy: torch.Tensor,
    disagree: torch.Tensor,
    min_conf: float = 0.0,
    inter_gap: Optional[torch.Tensor] = None,
    gap_copy_div: float = 0.0,
) -> torch.Tensor:
    """Copy on IBD runs; P-head in switch gaps when confident enough.

    Ungated P-head in a switch gap can be worse than piecewise copy.
    ``min_conf`` is 2*|p-0.5| in [0,1]; 0 keeps the ungated blend.

    When ``inter_gap`` is set and ``gap_copy_div`` > 0, also use P-head in
    chip_train inter-gap loci where |p_phead - p_copy| >= gap_copy_div (covers
    hidden switches with agreeing flanking MAP donors, e.g. A-B-A mosaic).
    """
    use = disagree.to(device=p_copy.device)
    thr = float(min_conf or 0.0)
    p_h = p_phead.to(device=p_copy.device, dtype=p_copy.dtype)
    p_c = p_copy.to(device=p_copy.device, dtype=p_copy.dtype)
    div_thr = float(gap_copy_div or 0.0)
    if inter_gap is not None and div_thr > 0.0:
        ig = inter_gap.to(device=p_copy.device)
        div = (p_h - p_c).abs()
        use = use | (ig & (div >= div_thr))
    if thr > 0.0:
        conf = (p_h - 0.5).abs() * 2.0
        use = use & (conf >= thr)
    return torch.where(use, p_h, p_c)


_windows_per_epoch = mlm_windows_per_epoch


def chip_active_window_indices(
    M_train: torch.Tensor,
    M_val: torch.Tensor,
    windows: Sequence[Tuple[int, int]],
) -> np.ndarray:
    """Window indices where any hap has chip_train or chip_val in the slice."""
    chip = ((M_train + M_val) > 0.5).detach().cpu().numpy()
    active = [
        i
        for i, (ws, we) in enumerate(windows)
        if chip[:, ws:we].any()
    ]
    if not active:
        return np.arange(len(windows), dtype=np.int64)
    return np.asarray(active, dtype=np.int64)


def sample_finetune_windows(
    rng: np.random.Generator,
    windows: Sequence[Tuple[int, int]],
    M_train: torch.Tensor,
    M_val: torch.Tensor,
    active_indices: np.ndarray,
    n_win_ep: int,
) -> np.ndarray:
    """Sample B1 training windows with chip on this batch (falls back to active)."""
    mt = (M_train > 0.5).detach().cpu().numpy()
    mv = (M_val > 0.5).detach().cpu().numpy()
    chip = mt | mv
    batch_active = [
        int(i)
        for i in active_indices
        if chip[:, windows[int(i)][0] : windows[int(i)][1]].any()
    ]
    pool = (
        np.asarray(batch_active, dtype=np.int64)
        if batch_active
        else np.asarray(active_indices, dtype=np.int64)
    )
    n_all = len(windows)
    if n_win_ep <= 0 or n_win_ep >= n_all:
        return rng.permutation(pool)
    n_pick = min(int(n_win_ep), pool.size)
    if n_pick >= pool.size:
        return rng.permutation(pool)
    return rng.choice(pool, size=n_pick, replace=False)


def _is_auto_decode(mode: str) -> bool:
    return str(mode or "").strip().lower() in (
        "auto",
        "phead_then_copy",
        "phead_or_copy",
    )


def _is_phead_decode(mode: str) -> bool:
    return str(mode or "").strip().lower() in (
        "phead",
        "p-head",
        "head",
        "a1",
        "mlm",
    )


def load_mlm_encoder(
    ginc_params: Dict[str, Any],
    ckpt_path: str,
    device: torch.device,
    allow_locus: bool = False,
) -> LocusAlleleMLM:
    """Rebuild the A1/B1 encoder with the architecture stored in the ckpt.

    ``allow_locus``: the B1 and hybrid paths build hidden states by hand
    (``allele_embed + pos_embed``) and would drop the locus inputs and the AF
    logit bias, so ckpts with ``mlm_locus_mode != off`` are refused unless the
    caller calls ``model(..., locus_start=...)`` itself.
    """
    setdefault_mlm_params(ginc_params)
    blob = torch.load(ckpt_path, map_location=device)
    snap = dict(blob.get("params_snapshot") or {})
    # Ckpts from before locus modes have no such key and no locus weights.
    snap.setdefault("mlm_locus_mode", "off")
    # Architecture comes from the ckpt: defaults were already applied above,
    # so setdefault alone would ignore a non-default snapshot.
    arch = ("mlm_d_model", "mlm_nhead", "mlm_layers", "mlm_ffn",
            "mlm_seq_len", "mlm_tok_mask", "mlm_tok_pad",
            "mlm_locus_mode", "mlm_n_loci")
    for k, v in snap.items():
        if k in arch:
            if ginc_params.get(k) is not None and ginc_params[k] != v:
                print(f"load_mlm_encoder: {k}={ginc_params[k]} -> ckpt {v}", flush=True)
            ginc_params[k] = v
        else:
            ginc_params.setdefault(k, v)
    if str(snap["mlm_locus_mode"]).lower() != "off" and not allow_locus:
        raise NotImplementedError(
            f"{ckpt_path}: mlm_locus_mode={snap['mlm_locus_mode']} is not wired "
            "into B1/hybrid decode yet (they bypass LocusAlleleMLM.forward)"
        )
    model = LocusAlleleMLM(ginc_params).to(device)
    # A1: model_state; B1 finetune: encoder_state (+ optional head_state).
    if "encoder_state" in blob:
        model.load_state_dict(blob["encoder_state"], strict=True)
    else:
        model.load_state_dict(blob["model_state"], strict=True)
    return model


def _resolve_skip_finetune(ginc_params: Dict[str, Any], ft_path: str) -> bool:
    """Skip B1 Adam when env/param says so and finetune ckpt exists.

    ``auto`` (Ideal TRAIN default): skip **only** ``mlm_finetune_block_0.pt``
    so emit-retry after TIMEOUT reuses the latest B1 without loading stale
    multi-block finetune ckpts from older runs. Set
    ``GINC_MLM_SKIP_FINETUNE=1`` to skip every block that has a ckpt, or
    ``GINC_MLM_SKIP_FINETUNE_ALL=1`` with ``auto`` for the same.
    """
    raw = ginc_params.get("mlm_skip_finetune")
    if raw is None or raw == "":
        raw = os.environ.get("GINC_MLM_SKIP_FINETUNE", "")
    s = str(raw).strip().lower()
    if s in ("0", "false", "no", "off"):
        return False
    if s in ("1", "true", "yes", "on"):
        if not os.path.isfile(ft_path):
            raise FileNotFoundError(
                f"GINC_MLM_SKIP_FINETUNE=1 but missing B1 ckpt: {ft_path}"
            )
        return True
    if s == "auto":
        if not os.path.isfile(ft_path):
            return False
        skip_all = str(
            os.environ.get("GINC_MLM_SKIP_FINETUNE_ALL", "")
        ).strip().lower() in ("1", "true", "yes", "on")
        if skip_all:
            return True
        base = os.path.basename(ft_path)
        return base == "mlm_finetune_block_0.pt"
    return False


def _b1_ckpt_donor_k(head_state: Dict[str, Any]) -> Optional[int]:
    """Donor dim K from B1 ``donor_score.weight``; None if absent."""
    w = head_state.get("donor_score.weight")
    if w is None:
        return None
    return int(w.shape[0])


def _encode_chip_context(
    alleles: torch.Tensor,
    M_train: torch.Tensor,
    tok_mask: int,
    win_start: int,
    win_end: int,
    seq_len: int,
    tok_pad: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B = alleles.shape[0]
    true_len = win_end - win_start
    device = alleles.device
    truth = (
        torch.nan_to_num(alleles[:, win_start:win_end], nan=0.5) >= 0.5
    ).to(dtype=torch.long)
    vis = M_train[:, win_start:win_end] > 0.5
    ids = torch.full((B, true_len), tok_mask, dtype=torch.long, device=device)
    ids = torch.where(vis, truth, ids)
    if true_len == seq_len:
        kpm = torch.zeros(B, seq_len, dtype=torch.bool, device=device)
        return ids, kpm, truth
    padded = torch.full((B, seq_len), tok_pad, dtype=torch.long, device=device)
    padded[:, :true_len] = ids
    kpm = torch.zeros(B, seq_len, dtype=torch.bool, device=device)
    kpm[:, true_len:] = True
    return padded, kpm, truth


def is_mlm_finetune_enabled(ginc_params: Dict[str, Any]) -> bool:
    setdefault_mlm_params(ginc_params)
    env_phase = os.environ.get("GINC_MLM_PHASE", "")
    if env_phase and not ginc_params.get("mlm_phase"):
        ginc_params["mlm_phase"] = env_phase
    phase = str(ginc_params.get("mlm_phase", "")).strip().lower()
    return phase == "finetune"


def _as_bool_flag(value: Any, default: bool = False) -> bool:
    if value is None or value == "":
        return bool(default)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def is_chip_first_ls(ginc_params: Dict[str, Any]) -> bool:
    """PBWT TopK + LS γ decode without MLM B1 train (Alliance budget path).

    Explicit ``GINC_MLM_CHIP_FIRST_LS`` / ``mlm_chip_first_ls`` wins (incl. ``0``).
    Ideal FAST Bước 1 sets ``CHIP_FIRST=0`` + ``emit_scale=0`` so A1/B1 still
    train, then Prefer-DS emit uses chip LS only (no MLM→LS coupling).

    Auto-on only when unset: Ideal-Impute + ``emit_scale≈0`` + ls_gamma decode.
    """
    env_raw = os.environ.get("GINC_MLM_CHIP_FIRST_LS")
    if env_raw is not None and str(env_raw).strip() != "":
        return _as_bool_flag(env_raw, False)
    param = ginc_params.get("mlm_chip_first_ls")
    if param is not None and str(param).strip() != "":
        return _as_bool_flag(param, False)
    ls_p = resolve_ls_decode_params(ginc_params)
    if abs(float(ls_p["ls_mlm_emit_scale"])) > 1e-15:
        return False
    ideal = _as_bool_flag(os.environ.get("GINC_IDEAL_IMPUTE"), False) or _as_bool_flag(
        ginc_params.get("ideal_impute"), False
    )
    if not ideal:
        return False
    mode = str(ginc_params.get("mlm_decode_mode") or "")
    eval_m = str(ginc_params.get("mlm_donor_eval_mode") or "")
    return is_ls_gamma_eval_mode(mode) or is_ls_gamma_eval_mode(eval_m)


def b1_export_allele_matrix(out_haps: torch.Tensor) -> Any:
    """(n_loci, n_hap) in [0, 1] — keep γ MMSE; GT hap is rinted in main.py."""
    x = out_haps.detach().cpu().numpy().T
    return np.clip(
        np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0),
        0.0,
        1.0,
    )


def mlm_b1_export_qc_mask(
    hap_out: np.ndarray,
    M_imputed: Any,
    M_qc: Any = None,
) -> np.ndarray:
    """Hap-file qc_mask (n_loci, n_hap): 1 = patch model GT into template VCF.

    Refine-style (``M_qc`` set): only unreliable imputed cells.
    Chip-only / legacy (``M_qc`` None): all non-chip (``M_imputed``) cells.
    Masks are (n_hap, n_loci), matching ``data_x`` in ``impute()``.
    """
    src = M_qc if M_qc is not None else M_imputed
    if torch.is_tensor(src):
        m = src.detach().cpu().numpy()
    else:
        m = np.asarray(src)
    qc = (m > 0.5).T.astype(np.float32)
    if qc.shape != hap_out.shape:
        raise ValueError(
            f"B1 qc_mask shape {qc.shape} != hap out {hap_out.shape}"
        )
    return qc


def resolve_ideal_direct_impute(ginc_params: Optional[Dict[str, Any]] = None) -> bool:
    """Direct imputation (Exp H): fill missing genotypes with GINC; no tool softblend.

    Env ``GINC_IDEAL_DIRECT_IMPUTE`` / param ``ideal_direct_impute``. Implies
    refine-qc export off (no Beagle/template blend). Input is a target VCF with
    random ``./.`` (``-chip_path``); not a sparse OMNI chip refine layout.
    """
    g = ginc_params or {}
    raw = g.get("ideal_direct_impute")
    if raw is None or raw == "":
        raw = os.environ.get("GINC_IDEAL_DIRECT_IMPUTE", "0")
    s = str(raw).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    try:
        return bool(int(float(s)))
    except (TypeError, ValueError):
        return False


def assemble_ideal_direct_impute_export(
    norm_data_x: torch.Tensor,
    decoded: torch.Tensor,
    M_chip: torch.Tensor,
    M_imputed: torch.Tensor,
    ginc_params: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """Observed genotypes pinned; GINC ``decoded`` only on missing (``M_imputed``)."""
    if resolve_ideal_direct_impute(ginc_params):
        return torch.where(M_imputed > 0.5, decoded, norm_data_x)
    return torch.where(M_chip > 0.5, norm_data_x, decoded)


def resolve_ideal_refine_qc_export(ginc_params: Optional[Dict[str, Any]] = None) -> bool:
    """Export-only: GINC on refine qc_mask; Beagle/tool alleles elsewhere.

    Keeps Mode-I ``chip_only`` train targets. Env
    ``GINC_IDEAL_REFINE_QC_EXPORT`` / param ``ideal_refine_qc_export``.
    Default off (legacy: patch all non-chip).
    """
    if resolve_ideal_direct_impute(ginc_params):
        return False
    g = ginc_params or {}
    raw = g.get("ideal_refine_qc_export")
    if raw is None or raw == "":
        raw = os.environ.get("GINC_IDEAL_REFINE_QC_EXPORT", "0")
    if raw is None or str(raw).strip() == "":
        return False
    s = str(raw).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    try:
        return bool(int(float(s)))
    except (TypeError, ValueError):
        return False


def _env_or_param_float(
    ginc_params: Dict[str, Any],
    param_key: str,
    env_key: str,
    default: float,
) -> float:
    raw = ginc_params.get(param_key)
    if raw is None or raw == "":
        raw = os.environ.get(env_key, "")
    if raw is None or str(raw).strip() == "":
        return float(default)
    return float(raw)


def _env_or_param_flag(
    ginc_params: Dict[str, Any],
    param_key: str,
    env_key: str,
    default: bool = False,
) -> bool:
    raw = ginc_params.get(param_key)
    if raw is None or raw == "":
        raw = os.environ.get(env_key, "")
    if raw is None or str(raw).strip() == "":
        return bool(default)
    s = str(raw).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    try:
        return bool(int(float(s)))
    except (TypeError, ValueError):
        return bool(default)


def resolve_export_phaser(ginc_params: Optional[Dict[str, Any]] = None) -> str:
    """Phaser label for blend schedule: env / param / path parse."""
    g = ginc_params or {}
    raw = g.get("export_phaser")
    if raw is None or str(raw).strip() == "":
        raw = os.environ.get("GINC_EXPORT_PHASER", "")
    if raw is not None and str(raw).strip() != "":
        return str(raw).strip().lower()
    path = str(
        g.get("data_path")
        or os.environ.get("GINC_DATA_PATH")
        or os.environ.get("DATA_PATH")
        or ""
    ).replace("\\", "/")
    parts = [p for p in path.split("/") if p]
    known = {"beagle", "eagle", "shapeit"}
    # .../imputer/phaser[/] → last known token that is a phaser after an imputer
    for i in range(len(parts) - 1, 0, -1):
        if parts[i].lower() in known and parts[i - 1].lower() in (
            "beagle",
            "minimac",
            "impute",
            "impute5",
        ):
            return parts[i].lower()
    for p in reversed(parts):
        if p.lower() in known:
            return p.lower()
    return ""


def resolve_export_imputer(ginc_params: Optional[Dict[str, Any]] = None) -> str:
    """Imputer label for Q-expand gate: env / param / path parse."""
    g = ginc_params or {}
    raw = g.get("export_imputer")
    if raw is None or str(raw).strip() == "":
        raw = os.environ.get("GINC_EXPORT_IMPUTER", "")
    if raw is not None and str(raw).strip() != "":
        s = str(raw).strip().lower()
        if s in ("impute5", "impute-5"):
            return "impute"
        return s
    path = str(
        g.get("data_path")
        or os.environ.get("GINC_DATA_PATH")
        or os.environ.get("DATA_PATH")
        or ""
    ).replace("\\", "/")
    parts = [p for p in path.split("/") if p]
    imputers = {"beagle", "minimac", "impute", "impute5"}
    phasers = {"beagle", "eagle", "shapeit"}
    for i in range(len(parts) - 1, 0, -1):
        a, b = parts[i - 1].lower(), parts[i].lower()
        if a in imputers and b in phasers:
            return "impute" if a == "impute5" else a
    for p in reversed(parts):
        pl = p.lower()
        if pl in imputers:
            return "impute" if pl == "impute5" else pl
    return ""


def is_weak_refine_phaser(
    phaser: str,
    ginc_params: Optional[Dict[str, Any]] = None,
) -> bool:
    """Eagle/SHAPEIT phasing → Prefer-DS refine needs rare-protect / mild α.

    Flat ``s_tool`` alone is *not* weak: IMPUTE×Beagle has ``s≈0`` but strong
    rare Ideal lift; treating it as weak (v2) wrongly applied rare-only / α=0.
    """
    del ginc_params  # reserved for future allow-lists
    ph = str(phaser or "").strip().lower()
    return ph in ("eagle", "shapeit")


def is_weak_refine_headroom(
    phaser: str,
    mean_tool_suspicion: float,
    ginc_params: Optional[Dict[str, Any]] = None,
) -> bool:
    """Backward-compatible alias: phaser-weak only (v2.1; ignore ``s_tool``)."""
    del mean_tool_suspicion
    return is_weak_refine_phaser(phaser, ginc_params)


def should_expand_small_q_refine(
    *,
    q_frac: float,
    ginc_params: Optional[Dict[str, Any]] = None,
    phaser: str = "",
    imputer: str = "",
) -> bool:
    """Tiny initial Q → expand via Ideal–tool disagreement (low-M).

    Triggers when ``q_frac < Q_EXPAND_Q_MAX`` (default 0.12). Imputer/phaser
    labels are ignored (kept as kwargs for call-site compat). Upstream
    ultra-flat / flat-``s_Q`` / high-``M`` already force expand off.
    """
    del phaser, imputer
    g = ginc_params or {}
    q_max = _env_or_param_float(
        g, "refine_q_expand_q_max", "GINC_REFINE_Q_EXPAND_Q_MAX", 0.12
    )
    return float(q_frac) < float(q_max)


def expand_refine_qc_by_diff_topk(
    qc_mask: "torch.Tensor",
    decoded: "torch.Tensor",
    base: "torch.Tensor",
    M_imputed: "torch.Tensor",
    M_chip: "torch.Tensor",
    *,
    beta: float,
    per_haplotype: bool = True,
    score_floor: float = 0.0,
) -> "torch.Tensor":
    """Union Q with top-β |decoded−tool| on imputed\\\\chip (Ideal disagreement)."""
    from utils import _normalize_theory_beta, topk_fraction_mask

    beta_n = _normalize_theory_beta(float(beta))
    if beta_n <= 0.0:
        return qc_mask
    eligible = (M_imputed > 0.5) & (M_chip <= 0.5)
    score = (decoded - base).abs().to(dtype=qc_mask.dtype, device=qc_mask.device)
    score = torch.where(eligible, score, torch.zeros_like(score))
    add = topk_fraction_mask(
        score,
        eligible.to(dtype=score.dtype),
        beta=beta_n,
        per_haplotype=per_haplotype,
        score_floor=float(score_floor),
        force_fill=False,
    )
    return torch.maximum(qc_mask, add.to(dtype=qc_mask.dtype))


def resolve_refine_export_blend_scheduled(
    *,
    q_frac: float,
    mean_tool_suspicion: float,
    phaser: str,
    ginc_params: Optional[Dict[str, Any]] = None,
    fallback_blend: float = 0.5,
    apply_s_temper: bool = False,
) -> Tuple[float, str]:
    """Pick softblend α from Q band (v2.1), same for all tools.

    Enabled by default (``GINC_REFINE_BLEND_SCHEDULE`` unset/1). Set ``=0`` for
    fixed fallback α. Q bands: ``q < q_low`` → α_low; ``q_low ≤ q < q_mid`` →
    α_mid; ``q ≥ q_mid`` → α_high (defaults 0.12 / 0.25 / 0.50).

    Flat low ``mean_s_Q`` is handled upstream (AF0∪tool + ``ALPHA_MILD``),
    not by a mean-s temper here. ``apply_s_temper`` / ``mean_tool_suspicion`` /
    ``phaser`` are kept for call-site compat and ignored. Returns
    ``(alpha, rule_tag)``.
    """
    del apply_s_temper, mean_tool_suspicion, phaser
    g = ginc_params or {}
    if not _env_or_param_flag(g, "refine_blend_schedule", "GINC_REFINE_BLEND_SCHEDULE", True):
        a = float(min(max(fallback_blend, 0.0), 1.0))
        return a, "fixed"

    q_low = _env_or_param_float(g, "refine_blend_q_low", "GINC_REFINE_BLEND_Q_LOW", 0.10)
    q_mid = _env_or_param_float(g, "refine_blend_q_mid", "GINC_REFINE_BLEND_Q_MID", 0.20)
    a_low = _env_or_param_float(
        g, "refine_blend_alpha_low", "GINC_REFINE_BLEND_ALPHA_LOW", 0.12
    )
    a_mid = _env_or_param_float(
        g, "refine_blend_alpha_mid", "GINC_REFINE_BLEND_ALPHA_MID", 0.25
    )
    # Historical env name ALPHA_HIGH_BEAGLE: high Q-band α for *all* tools.
    a_high = _env_or_param_float(
        g,
        "refine_blend_alpha_high_beagle",
        "GINC_REFINE_BLEND_ALPHA_HIGH_BEAGLE",
        0.50,
    )

    q = float(min(max(q_frac, 0.0), 1.0))

    if q < q_low:
        a, tag = a_low, f"q<{q_low:g}"
    elif q < q_mid:
        a, tag = a_mid, f"q∈[{q_low:g},{q_mid:g})"
    else:
        a, tag = a_high, f"q≥{q_mid:g}"

    a = float(min(max(float(a), 0.0), 1.0))
    return a, tag


def resolve_refine_export_blend_low_m_v21(
    *,
    q_frac_post: float,
    q_frac_pre: float,
    mean_tool_suspicion: float,
    phaser: str,
    ginc_params: Optional[Dict[str, Any]] = None,
    fallback_blend: float = 0.5,
) -> Tuple[float, str]:
    """Low-M v2.1: ``q_pre < q_low`` → ``α_low``; else Q-band on ``q_frac_post``."""
    g = ginc_params or {}
    q_low = _env_or_param_float(g, "refine_blend_q_low", "GINC_REFINE_BLEND_Q_LOW", 0.10)
    a_low = _env_or_param_float(
        g, "refine_blend_alpha_low", "GINC_REFINE_BLEND_ALPHA_LOW", 0.12
    )
    q_pre = float(min(max(float(q_frac_pre), 0.0), 1.0))
    q_post = float(min(max(float(q_frac_post), 0.0), 1.0))
    if q_pre < float(q_low):
        blend = float(a_low)
        return (
            blend,
            f"q_pre<{q_low:g}_alpha_low(α={blend:g},q_pre={q_pre:.4f},q_post={q_post:.4f})",
        )
    return resolve_refine_export_blend_scheduled(
        q_frac=q_post,
        mean_tool_suspicion=mean_tool_suspicion,
        phaser=phaser,
        ginc_params=g,
        fallback_blend=fallback_blend,
    )


def resolve_refine_alpha_mild(
    ginc_params: Optional[Dict[str, Any]] = None,
) -> float:
    """Mild α for flat ``mean_s_Q`` and high-M no-R² (GAsP_af0).

    Default **0.12** (= ``ALPHA_LOW``): safer on near-ceiling low-M Minimac
    (Exp A rare ΔR²). Override ``GINC_REFINE_BLEND_ALPHA_MILD`` (or legacy
    ``GINC_REFINE_SITE_CHANGE_ALPHA_MILD``).
    """
    g = ginc_params or {}
    a = _env_or_param_float(
        g,
        "refine_blend_alpha_mild",
        "GINC_REFINE_BLEND_ALPHA_MILD",
        _env_or_param_float(
            g,
            "refine_site_change_alpha_mild",
            "GINC_REFINE_SITE_CHANGE_ALPHA_MILD",
            0.12,
        ),
    )
    return float(min(max(float(a), 0.0), 1.0))


def resolve_refine_alpha_high_m(
    ginc_params: Optional[Dict[str, Any]] = None,
) -> float:
    """Fixed α for high-M + usable R² when ``mean_s_Q ≥ S_TARGET`` (no AF0).

    Default **0.9** via ``GINC_REFINE_BLEND_ALPHA_HIGH_M``. Empiric Exp C
    Beagle/Minimac: α=0.6 beat Q-band 0.5; trial default raised to 0.9.
    Flat ``mean_s_Q`` still uses ``ALPHA_MILD`` (AF0∪tool) instead.
    """
    g = ginc_params or {}
    a = _env_or_param_float(
        g,
        "refine_blend_alpha_high_m",
        "GINC_REFINE_BLEND_ALPHA_HIGH_M",
        0.9,
    )
    return float(min(max(float(a), 0.0), 1.0))


def resolve_flat_s_q_gate(
    *,
    mean_s_on_q: float,
    ginc_params: Optional[Dict[str, Any]] = None,
    n_q: int = 0,
    high_m_gasp: bool = False,
    mean_s_eligible: float = 0.0,
) -> Tuple[bool, float]:
    """Gate: mean ``s_tool`` on Q below target (both low and high \(M\)).

    When ``n_q>0`` and ``mean_s_on_q < S_TARGET`` (default **0.9**), arm
    AF0∪tool + ``ALPHA_MILD`` (no expand / no α·DR2 / no site-budget).
    ``high_m_gasp`` / ``mean_s_eligible`` kept for call-site compat (unused).
    Returns ``(active, s_q_target)``.
    """
    del high_m_gasp, mean_s_eligible
    g = ginc_params or {}
    s_tgt = _env_or_param_float(
        g,
        "refine_flat_s_q_shrink_s_target",
        "GINC_REFINE_FLAT_S_Q_SHRINK_S_TARGET",
        0.9,
    )
    s_tgt = float(min(max(float(s_tgt), 0.0), 1.0))
    if int(n_q) <= 0:
        return False, s_tgt
    if float(mean_s_on_q) + 1e-15 >= s_tgt:
        return False, s_tgt
    return True, s_tgt


# Backward-compatible alias (tests / older call sites).
resolve_high_m_flat_s_q_shrink = resolve_flat_s_q_gate


def resolve_ultra_flat_s_q_gate(
    *,
    mean_s_eligible: float,
    ginc_params: Optional[Dict[str, Any]] = None,
    n_eligible: int = 0,
    high_m_gasp: bool = False,
) -> Tuple[bool, float]:
    """Low-M: mean tool suspicion on **eligible** cells below thresh (default **0.01**)
    → AF0-only ``Q``, no tool mass.

    Not ``mean_s_Q`` on the refine mask. Checked before flat ``mean_s_Q`` (0.9) union
    and before Q-band / q_pre gates. High-M never arms. Returns ``(active, s_thresh)``.
    """
    g = ginc_params or {}
    s_thr = _env_or_param_float(
        g,
        "refine_ultra_flat_s_q_thresh",
        "GINC_REFINE_ULTRA_FLAT_S_Q_THRESH",
        0.01,
    )
    s_thr = float(min(max(float(s_thr), 0.0), 1.0))
    if bool(high_m_gasp) or int(n_eligible) <= 0:
        return False, s_thr
    if float(mean_s_eligible) + 1e-15 < s_thr:
        return True, s_thr
    return False, s_thr


def resolve_refine_alpha_ultra_flat(
    ginc_params: Optional[Dict[str, Any]] = None,
) -> float:
    """α for low-M ultra-flat ``mean_s_elig`` (AF0-only ``Q``; default **0.7**)."""
    g = ginc_params or {}
    a = _env_or_param_float(
        g,
        "refine_blend_alpha_ultra_flat",
        "GINC_REFINE_BLEND_ALPHA_ULTRA_FLAT",
        0.7,
    )
    return float(min(max(float(a), 0.0), 1.0))


def restrict_qc_mask_to_af0(
    qc_mask: torch.Tensor,
    AF: torch.Tensor,
    M_imputed: torch.Tensor,
    M_chip: torch.Tensor,
) -> torch.Tensor:
    """Replace refine Q with target AF==0 ∩ imputed\\chip (flat-suspicion path)."""
    eligible = (M_imputed > 0.5) & (M_chip <= 0.5)
    af = torch.as_tensor(AF, device=qc_mask.device, dtype=qc_mask.dtype).view(-1)
    d = int(qc_mask.shape[-1])
    if int(af.numel()) != d:
        print(
            "MLM B1 Ideal refine-qc: WARNING AF0 restrict skipped "
            f"(AF len {int(af.numel())} != D={d})",
            flush=True,
        )
        return qc_mask
    af0 = (af == 0.0).to(dtype=qc_mask.dtype).view(*([1] * (qc_mask.dim() - 1) + [d]))
    return (af0 * eligible.to(dtype=qc_mask.dtype)).expand_as(qc_mask).contiguous()


def union_qc_mask_with_af0(
    qc_mask: torch.Tensor,
    AF: torch.Tensor,
    M_imputed: torch.Tensor,
    M_chip: torch.Tensor,
) -> torch.Tensor:
    """Union refine Q with target AF==0 ∩ imputed\\chip (IMPUTE fingerprint)."""
    af0 = restrict_qc_mask_to_af0(
        torch.zeros_like(qc_mask), AF, M_imputed, M_chip
    )
    return torch.maximum(qc_mask.to(dtype=af0.dtype), af0).contiguous()


def resolve_refine_site_maf(
    AF: torch.Tensor,
    qc_mask: torch.Tensor,
    ginc_params: Dict[str, Any],
    *,
    source: str = "auto",
) -> Tuple[Optional[torch.Tensor], str]:
    """Length-D site MAF for refine Q gates (panel / template / WGS / min / max).

    Template AF ≠ WGS MAF: a template-only floor leaves WGS-rare sites in Q
    (Minimac×Eagle/SHAPEIT Δ still negative in the 0--1% WGS bin). Prefer
    ``min`` (conservative rare protect) or ``panel`` when panel MAF is set.
    """
    d_mask = int(qc_mask.shape[-1])
    af_template = torch.as_tensor(
        AF, device=qc_mask.device, dtype=qc_mask.dtype
    ).view(-1)
    if int(af_template.numel()) == d_mask:
        af_template = torch.minimum(af_template, 1.0 - af_template)
    else:
        af_template = None
    af_panel = None
    panel_maf = ginc_params.get("panel_site_maf")
    if panel_maf is None:
        panel_maf = ginc_params.get("panel_site_af")
    if panel_maf is not None:
        try:
            _p = torch.as_tensor(
                panel_maf, device=qc_mask.device, dtype=qc_mask.dtype
            ).view(-1)
            if int(_p.numel()) == d_mask:
                af_panel = torch.minimum(_p, 1.0 - _p)
        except Exception:
            af_panel = None
    af_wgs = None
    wgs_maf = ginc_params.get("wgs_site_maf")
    if wgs_maf is None:
        wgs_maf = ginc_params.get("wgs_site_af")
    if wgs_maf is not None:
        try:
            _w = torch.as_tensor(
                wgs_maf, device=qc_mask.device, dtype=qc_mask.dtype
            ).view(-1)
            if int(_w.numel()) == d_mask:
                af_wgs = torch.minimum(_w, 1.0 - _w)
        except Exception:
            af_wgs = None

    src = str(source or "auto").lower()
    if src in ("wgs",) and af_wgs is not None:
        return af_wgs, "wgs"
    if src in ("min", "min_panel_template"):
        if af_panel is not None and af_template is not None:
            return torch.minimum(af_panel, af_template), "min_panel_template"
        if af_panel is not None:
            return af_panel, "panel"
        if af_template is not None:
            return af_template, "template"
        return None, "missing"
    if src in ("max", "max_panel_template"):
        if af_panel is not None and af_template is not None:
            return torch.maximum(af_panel, af_template), "max_panel_template"
        if af_panel is not None:
            return af_panel, "panel"
        if af_template is not None:
            return af_template, "template"
        return None, "missing"
    if src in ("panel", "ref", "auto") and af_panel is not None:
        return af_panel, "panel"
    if src in ("template", "beagle") and af_template is not None:
        return af_template, "template"
    if af_panel is not None:
        return af_panel, "panel"
    if af_template is not None:
        return af_template, "template"
    return None, "missing"


def _resolve_chip_panel_mismatch_m(
    alleles: "torch.Tensor",
    M_chip: "torch.Tensor",
    ginc_params: Dict[str, Any],
) -> Tuple[Optional[float], str]:
    """Return ``(M, source)`` for chip–panel AF L1 mismatch.

    Override via ``refine_mismatch_m`` / ``GINC_REFINE_MISMATCH_M``.
    """
    m_override = ginc_params.get("refine_mismatch_m")
    if m_override is None:
        _env_m = os.environ.get("GINC_REFINE_MISMATCH_M", "").strip()
        if _env_m:
            try:
                m_override = float(_env_m)
            except ValueError:
                m_override = None
    if m_override is not None:
        return float(m_override), "override"
    from utils import estimate_chip_panel_mismatch_l1 as _mismatch_l1

    panel_af = ginc_params.get("panel_site_af")
    if panel_af is None:
        panel_af = ginc_params.get("panel_site_maf")
    m_val = _mismatch_l1(alleles, M_chip, panel_af)
    return m_val, "chip_panel_l1"


def assemble_ideal_refine_qc_export(
    *,
    tool_alleles: torch.Tensor,
    decoded: torch.Tensor,
    M_chip: torch.Tensor,
    M_imputed: torch.Tensor,
    R_sml: torch.Tensor,
    AF: torch.Tensor,
    ginc_params: Dict[str, Any],
    device: torch.device,
    tool_suspicion: Optional[torch.Tensor] = None,
    select_hap_qc_mask_fn: Any = None,
    blend_refine_export_fn: Any = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Blend Prefer-DS decode onto Beagle/tool template via refine qc_mask.

    Returns ``(out_haps, export_qc, meta)``. Chip alleles always pinned from
    ``tool_alleles`` (already chip-fixed by caller). Does not train.
    """
    if select_hap_qc_mask_fn is None or blend_refine_export_fn is None:
        from utils import blend_refine_export, select_hap_qc_mask

        select_hap_qc_mask_fn = select_hap_qc_mask_fn or select_hap_qc_mask
        blend_refine_export_fn = blend_refine_export_fn or blend_refine_export

    # Tool/Beagle alleles for QC scoring (not chip_only NaN targets).
    base = tool_alleles
    if decoded.device != base.device:
        decoded = decoded.to(device=base.device, dtype=base.dtype)
    elif decoded.dtype != base.dtype:
        decoded = decoded.to(dtype=base.dtype)

    n_hap = int(base.shape[0])
    n_loc = int(base.shape[1])
    k_panel = int(R_sml.shape[1]) if R_sml is not None and R_sml.dim() >= 2 else -1
    mask_mode = str(ginc_params.get("hap_qc_mask_mode", "legacy")).lower()

    # Schedule:
    #   low  M → v2.1 Q-band; flat mean_s_Q → AF0∪mild; Q_expand on
    #   high M + usable INFO R² → AF0 off (unless flat); no expand;
    #     α=ALPHA_HIGH_M when mean_s_Q ≥ target (else flat AF0∪mild)
    #   high M + no R² → GAsP_af0: AF0 on; α=ALPHA_MILD (skip Q-band)
    # Never gate on p_raw alone; gate on M ∧ missing R² (or flat_s_Q).
    # α·DR2 and soft site-change budget removed (env kept for legacy compat).
    mismatch_thresh = _env_or_param_float(
        ginc_params,
        "refine_mismatch_thresh",
        "GINC_REFINE_MISMATCH_THRESH",
        0.02,
    )
    high_m_schedule_on = _env_or_param_flag(
        ginc_params,
        "refine_mismatch_tighten_q",
        "GINC_REFINE_MISMATCH_TIGHTEN_Q",
        True,
    )
    # MIN_FRAC still gates "usable INFO R²" (Beagle/Minimac vs IMPUTE), not α·DR2.
    dr2_min_frac_early = _env_or_param_float(
        ginc_params,
        "refine_blend_dr2_min_frac",
        "GINC_REFINE_BLEND_DR2_MIN_FRAC",
        0.01,
    )
    m_val, m_src = _resolve_chip_panel_mismatch_m(base, M_chip, ginc_params)
    high_m = m_val is not None and float(m_val) > float(mismatch_thresh)
    high_m_gasp = bool(high_m_schedule_on and high_m)
    from utils import info_r2_is_usable as _r2_usable_early

    has_info_r2 = _r2_usable_early(
        ginc_params.get("refine_info_r2"),
        min_frac=float(dr2_min_frac_early),
    )
    # High-M no-R² (IMPUTE): AF0 + mild α. Beagle/Minimac keep β (no β↓).
    # Alias gasp_budget_path kept for call-site / log compat (no site budget).
    gasp_budget_path = bool(high_m_gasp and (not has_info_r2))
    high_m_tighten = False
    mismatch_q_note = (
        f"M={('NA' if m_val is None else f'{float(m_val):.4f}')} "
        f"src={m_src} thresh={float(mismatch_thresh):g} "
        f"high_M={int(high_m_gasp)} has_R2={int(has_info_r2)} "
        f"af0_path={int(gasp_budget_path)}"
    )
    alpha_high_m_early = resolve_refine_alpha_high_m(ginc_params)
    if high_m_gasp and (not has_info_r2):
        ginc_params["hap_qc_use_af_prior"] = True
        schedule_name = "GAsP_af0"
        print(
            "MLM B1 Ideal refine-qc: schedule=GAsP_af0 "
            f"{mismatch_q_note} "
            "(AF0 on; Q growth=AF0∪tool only; mild α; no site_budget)",
            flush=True,
        )
    elif high_m_gasp:
        ginc_params["hap_qc_use_af_prior"] = False
        schedule_name = "GAsP_fixed"
        print(
            "MLM B1 Ideal refine-qc: schedule=GAsP_fixed "
            f"{mismatch_q_note} (no_AF0 unless flat_s; no Q_expand; "
            f"no α·DR2; α_high_M={float(alpha_high_m_early):g})",
            flush=True,
        )
    else:
        schedule_name = "v2.1"
        print(
            f"MLM B1 Ideal refine-qc: schedule=v2.1 {mismatch_q_note}",
            flush=True,
        )

    # Prefer Beagle tool_topk when suspicion is present (theory-faithful + fast).
    # Fall back to diff_topk if Ideal infer run has no impute_confidence loaded.
    _use_tool = ginc_params.get("hap_qc_use_tool_confidence", True)
    if isinstance(_use_tool, str):
        use_tool_conf = _use_tool.strip().lower() in ("1", "true", "yes", "on")
    else:
        use_tool_conf = bool(_use_tool)
    if (
        mask_mode in ("tool_topk", "theory_topk", "score_tool_plus_copy")
        and use_tool_conf
        and tool_suspicion is None
    ):
        print(
            "MLM B1 Ideal refine-qc: WARNING tool suspicion missing — "
            f"falling back to diff_topk (requested mode={mask_mode})",
            flush=True,
        )
        mask_mode = "diff_topk"

    # Fast Ideal emit path: top-β |decoded−Beagle| on imputed\\chip.
    # Legacy ImputeHaplotypeQC haplotype_suspicion is O(window×N×K×D) and
    # TIMED OUT Ideal refine-qc 21464751 (~3.5h on one baseline pass).
    if mask_mode in ("diff_topk", "ideal_diff_topk"):
        from utils import _normalize_theory_beta, topk_fraction_mask

        beta = _normalize_theory_beta(
            float(ginc_params.get("hap_qc_theory_beta", 0.10))
        )
        _ph = ginc_params.get("hap_qc_theory_per_haplotype", True)
        if isinstance(_ph, str):
            per_hap = _ph.strip().lower() in ("1", "true", "yes", "on")
        else:
            per_hap = bool(_ph)
        score_floor = float(ginc_params.get("hap_qc_theory_score_floor", 0.0))
        eligible = (M_imputed > 0.5) & (M_chip <= 0.5)
        print(
            "MLM B1 Ideal refine-qc: diff_topk start "
            f"N={n_hap} D={n_loc} beta={beta} per_hap={int(per_hap)} "
            "(no R_sml haplotype_suspicion)",
            flush=True,
        )
        score = (decoded - base).abs()
        # Optional: blend Beagle GP/DS suspicion when present + flag on.
        if use_tool_conf and tool_suspicion is not None:
            ts = tool_suspicion.to(device=score.device, dtype=score.dtype).clamp(0.0, 1.0)
            if ts.shape != score.shape:
                print(
                    "MLM B1 Ideal refine-qc: WARNING tool_suspicion shape "
                    f"{tuple(ts.shape)} != score {tuple(score.shape)}; ignore",
                    flush=True,
                )
            else:
                w = float(ginc_params.get("hap_qc_copy_lambda", 1.0))
                score = score + float(w) * ts
                print(
                    "MLM B1 Ideal refine-qc: diff_topk + tool_suspicion "
                    f"lambda={w} mean_s={float(ts.mean()):.4f}",
                    flush=True,
                )
        score = torch.where(eligible, score, torch.zeros_like(score))
        qc_mask = topk_fraction_mask(
            score,
            eligible.float(),
            beta=beta,
            per_haplotype=per_hap,
            score_floor=score_floor,
            force_fill=False,
        )
        qc_mask = torch.clamp(qc_mask - M_chip.to(dtype=qc_mask.dtype), 0.0, 1.0)
        total = int(qc_mask.numel())
        percent_reliable = (
            (float((qc_mask <= 0.5).sum().item()) / total) * 100.0 if total else 100.0
        )
        qc_preset_name = f"diff_topk_beta{beta:.4g}"
        print(
            "MLM B1 Ideal refine-qc: diff_topk done "
            f"preset={qc_preset_name} reliable={percent_reliable:.2f}% "
            f"qc_cells={int((qc_mask > 0.5).sum().item())}",
            flush=True,
        )
        qc_kwargs = {}
        if use_tool_conf and tool_suspicion is not None:
            try:
                ts = tool_suspicion.to(device=score.device, dtype=score.dtype)
                qc_kwargs["mean_tool_eligible"] = float(ts[eligible].mean().item())
            except Exception:
                pass
    else:
        print(
            "MLM B1 Ideal refine-qc: select_hap_qc_mask start "
            f"N={n_hap} D={n_loc} K={k_panel} mode={mask_mode} "
            f"tool_suspicion={'yes' if tool_suspicion is not None else 'no'} "
            "(legacy haplotype_suspicion is slow on large N×K×D)",
            flush=True,
        )
        qc_mask, percent_reliable, qc_preset_name, qc_kwargs = select_hap_qc_mask_fn(
            base,
            R_sml,
            AF,
            M_imputed,
            M_chip,
            ginc_params,
            device,
            tool_suspicion=tool_suspicion,
        )
        print(
            "MLM B1 Ideal refine-qc: select_hap_qc_mask done "
            f"preset={qc_preset_name} reliable={float(percent_reliable):.2f}%",
            flush=True,
        )
    maf_max = float(ginc_params.get("refine_export_maf_max", 0.0) or 0.0)
    if maf_max > 0.0:
        from utils import apply_refine_qc_maf_cap

        # Job C rare bins use WGS AF; panel AF ≠ template/WGS AF left mid-rare
        # FAIL under panel-only maf_cap (21509884/21513653). Sources:
        #   panel|ref|auto → panel MAF when length matches
        #   template|beagle → AF arg (empirical/template)
        #   max|max_panel_template → elementwise max(panel, template) MAF
        #     (conservative: GINC only if *both* call the site ultra)
        #   wgs → ginc_params wgs_site_maf when present (eval-aligned; opt-in)
        maf_src = str(ginc_params.get("refine_export_maf_source", "auto") or "auto").lower()
        d_mask = int(qc_mask.shape[-1])
        af_template = torch.as_tensor(
            AF, device=qc_mask.device, dtype=qc_mask.dtype
        ).view(-1)
        if int(af_template.numel()) == d_mask:
            af_template = torch.minimum(af_template, 1.0 - af_template)
        else:
            af_template = None
        af_panel = None
        panel_maf = ginc_params.get("panel_site_maf")
        if panel_maf is None:
            panel_maf = ginc_params.get("panel_site_af")
        if panel_maf is not None:
            try:
                _p = torch.as_tensor(
                    panel_maf, device=qc_mask.device, dtype=qc_mask.dtype
                ).view(-1)
                if int(_p.numel()) == d_mask:
                    af_panel = torch.minimum(_p, 1.0 - _p)
            except Exception:
                af_panel = None
        af_wgs = None
        wgs_maf = ginc_params.get("wgs_site_maf")
        if wgs_maf is None:
            wgs_maf = ginc_params.get("wgs_site_af")
        if wgs_maf is not None:
            try:
                _w = torch.as_tensor(
                    wgs_maf, device=qc_mask.device, dtype=qc_mask.dtype
                ).view(-1)
                if int(_w.numel()) == d_mask:
                    af_wgs = torch.minimum(_w, 1.0 - _w)
            except Exception:
                af_wgs = None
        if maf_src in ("max", "max_panel_template"):
            if af_panel is not None and af_template is not None:
                af_use = torch.maximum(af_panel, af_template)
                maf_src = "max_panel_template"
            elif af_panel is not None:
                af_use = af_panel
                maf_src = "panel"
            elif af_template is not None:
                af_use = af_template
                maf_src = "template"
            else:
                af_use = AF
                maf_src = "template"
        elif maf_src in ("wgs",) and af_wgs is not None:
            af_use = af_wgs
            maf_src = "wgs"
        elif maf_src in ("panel", "ref", "auto") and af_panel is not None:
            af_use = af_panel
            maf_src = "panel"
        elif maf_src in ("template", "beagle") and af_template is not None:
            af_use = af_template
            maf_src = "template"
        elif af_template is not None:
            af_use = af_template
            maf_src = "template"
        else:
            af_use = AF
            maf_src = "template"
        n_before = int((qc_mask > 0.5).sum().item())
        qc_mask = apply_refine_qc_maf_cap(qc_mask, af_use, maf_max)
        n_after = int((qc_mask > 0.5).sum().item())
        print(
            "MLM B1 Ideal refine-qc: maf_cap "
            f"maf_max={maf_max} source={maf_src} qc_cells {n_before}->{n_after} "
            "(keep Beagle on higher-AF Q)",
            flush=True,
        )
    fallback_blend = float(ginc_params.get("refine_export_blend", 1.0))
    mean_tool = float(qc_kwargs.get("mean_tool_eligible", 0.0) or 0.0)
    if tool_suspicion is not None:
        try:
            elig = (M_imputed > 0.5) & (M_chip <= 0.5)
            ts = tool_suspicion.to(device=qc_mask.device, dtype=qc_mask.dtype)
            if int(elig.sum().item()) > 0:
                mean_tool = float(ts[elig].mean().item())
        except Exception:
            pass
    phaser = resolve_export_phaser(ginc_params)
    imputer = resolve_export_imputer(ginc_params)
    schedule_on = _env_or_param_flag(
        ginc_params, "refine_blend_schedule", "GINC_REFINE_BLEND_SCHEDULE", True
    )
    expand_on = _env_or_param_flag(
        ginc_params, "refine_q_expand", "GINC_REFINE_Q_EXPAND", True
    )
    # High-M: no diff_topk expand (Q growth only via AF0∪tool on GAsP_af0).
    # Low-M keeps GINC_REFINE_Q_EXPAND (no post-expand q_cap).
    if high_m_gasp or high_m_tighten:
        expand_on = False
        q_expand_note = "off_high_M"
    else:
        q_expand_note = "on" if expand_on else "off"
    weak_ph = is_weak_refine_phaser(phaser, ginc_params)
    # Provisional Q frac *before* expand — flat-AF0 must not see post-expand Q
    # (Beagle×Eagle: expand 6%→25% then AF0 undid expand; floor then wiped Q).
    _n_tot = int(qc_mask.numel()) or 1
    _q_pre_expand = float((qc_mask > 0.5).sum().item()) / float(_n_tot)
    # mean_s_Q gate (both M): low mean on Q → AF0∪mild. Force expand off.
    q_flat_s_shrink_note = "off"
    flat_s_af0_mild = False
    _mean_s_q = 0.0
    _n_q_gate = int((qc_mask > 0.5).sum().item())
    if tool_suspicion is not None and _n_q_gate > 0:
        try:
            _ts_q = torch.as_tensor(
                tool_suspicion, device=qc_mask.device, dtype=torch.float32
            )
            _ts_q = torch.nan_to_num(_ts_q, nan=0.0).clamp(0.0, 1.0)
            if _ts_q.shape != qc_mask.shape:
                if _ts_q.dim() == 1 and int(_ts_q.numel()) == int(qc_mask.shape[-1]):
                    _ts_q = _ts_q.view(
                        *([1] * (qc_mask.dim() - 1) + [-1])
                    ).expand_as(qc_mask)
                else:
                    _ts_q = None
            if _ts_q is not None:
                _mean_s_q = float(_ts_q[qc_mask > 0.5].mean().item())
        except Exception:
            _mean_s_q = 0.0
    _do_flat_s_q, _flat_s_tgt = resolve_flat_s_q_gate(
        mean_s_on_q=float(_mean_s_q),
        n_q=int(_n_q_gate),
        ginc_params=ginc_params,
    )
    ultra_flat_af0_only = False
    _ultra_s_tgt = 0.01
    _n_elig_gate = 0
    try:
        _elig_gate = (M_imputed > 0.5) & (M_chip <= 0.5)
        _n_elig_gate = int(_elig_gate.sum().item())
    except Exception:
        _n_elig_gate = 0
    if schedule_on and (not high_m_gasp):
        ultra_flat_af0_only, _ultra_s_tgt = resolve_ultra_flat_s_q_gate(
            mean_s_eligible=float(mean_tool),
            n_eligible=int(_n_elig_gate),
            ginc_params=ginc_params,
            high_m_gasp=bool(high_m_gasp),
        )
    if ultra_flat_af0_only:
        expand_on = False
        q_expand_note = "off_ultra_flat_s_elig_af0"
    elif _do_flat_s_q:
        expand_on = False
        q_expand_note = "off_flat_sQ_af0_mild"
    # (4) Tiny Q → ∪ diff_topk Ideal disagreement (q_pre < 0.12).
    if (
        schedule_on
        and expand_on
        and should_expand_small_q_refine(
            q_frac=_q_pre_expand,
            ginc_params=ginc_params,
            phaser=phaser,
            imputer=imputer,
        )
    ):
        expand_beta = _env_or_param_float(
            ginc_params,
            "refine_q_expand_beta",
            "GINC_REFINE_Q_EXPAND_BETA",
            0.20,
        )
        _ph = ginc_params.get("hap_qc_theory_per_haplotype", True)
        if isinstance(_ph, str):
            per_hap = _ph.strip().lower() in ("1", "true", "yes", "on")
        else:
            per_hap = bool(_ph)
        n_before = int((qc_mask > 0.5).sum().item())
        qc_mask = expand_refine_qc_by_diff_topk(
            qc_mask,
            decoded,
            base,
            M_imputed,
            M_chip,
            beta=float(expand_beta),
            per_haplotype=per_hap,
            score_floor=float(ginc_params.get("hap_qc_theory_score_floor", 0.0) or 0.0),
        )
        n_after = int((qc_mask > 0.5).sum().item())
        q_expand_note = (
            f"diff_topk β={expand_beta:g} {imputer or '?'}/{phaser or '?'} "
            f"qc_cells {n_before}->{n_after}"
        )
        print(
            f"MLM B1 Ideal refine-qc: Q_expand {q_expand_note}",
            flush=True,
        )
    q_flat_note = "off"  # legacy meta key; large-Q flat-s AF0-only gate removed
    # Low-M ultra-flat: AF0-only Q (drop tool_topk mass); α=ultra later.
    if ultra_flat_af0_only:
        n_before = int((qc_mask > 0.5).sum().item())
        qc_mask = restrict_qc_mask_to_af0(qc_mask, AF, M_imputed, M_chip)
        n_after = int((qc_mask > 0.5).sum().item())
        q_flat_s_shrink_note = (
            f"low_M_ultra_flat mean_s_elig={float(mean_tool):.4f}"
            f"<{_ultra_s_tgt:g} qc_cells {n_before}->{n_after} "
            "(AF0-only; no tool; α=ultra later; no expand)"
        )
        print(
            f"MLM B1 Ideal refine-qc: Q_ultra_flat_af0 {q_flat_s_shrink_note}",
            flush=True,
        )
    # Both M: mean_s_Q < target → AF0∪tool + mild α later; no expand/DR2.
    elif _do_flat_s_q:
        n_before = int((qc_mask > 0.5).sum().item())
        qc_mask = union_qc_mask_with_af0(qc_mask, AF, M_imputed, M_chip)
        n_after = int((qc_mask > 0.5).sum().item())
        flat_s_af0_mild = True
        _scope = "high_M" if high_m_gasp else "low_M"
        q_flat_s_shrink_note = (
            f"{_scope}_af0_mild mean_s_Q={float(_mean_s_q):.4f}"
            f"<{_flat_s_tgt:g} qc_cells {n_before}->{n_after} "
            "(AF0∪tool; α=mild later; no expand/DR2)"
        )
        print(
            f"MLM B1 Ideal refine-qc: Q_flat_s_af0_mild {q_flat_s_shrink_note}",
            flush=True,
        )
    # (2) Eagle/SHAPEIT → rare *floor* on Q (MAF > min).
    # Use min(panel, template) by default — template-only left WGS-rare in Q.
    # Soft site-change budget removed (SITE_CHANGE_* env kept, ignored here).
    site_budget_note = "removed"
    site_budget_applied = False
    # Mild α for flat_s_Q and high-M no-R² (default 0.12 = ALPHA_LOW).
    alpha_mild_budget = resolve_refine_alpha_mild(ginc_params)
    weak_maf_min = _env_or_param_float(
        ginc_params,
        "refine_blend_weak_maf_min",
        "GINC_REFINE_BLEND_WEAK_MAF_MIN",
        0.0,
    )
    weak_maf_src = str(
        ginc_params.get("refine_blend_weak_maf_source")
        or os.environ.get("GINC_REFINE_BLEND_WEAK_MAF_SOURCE", "min")
        or "min"
    ).lower()
    # Optional extra rare-only cap (off by default; kept for A/B).
    weak_maf_max = _env_or_param_float(
        ginc_params,
        "refine_blend_weak_maf_max",
        "GINC_REFINE_BLEND_WEAK_MAF_MAX",
        0.0,
    )
    maf_min_applied = 0.0
    maf_floor_src = "off"
    if schedule_on and weak_ph and float(weak_maf_min) > 0.0:
        from utils import apply_refine_qc_maf_floor as _maf_floor

        af_w, maf_floor_src = resolve_refine_site_maf(
            AF, qc_mask, ginc_params, source=weak_maf_src
        )
        if af_w is not None:
            n_before = int((qc_mask > 0.5).sum().item())
            qc_mask = _maf_floor(qc_mask, af_w, float(weak_maf_min))
            n_after = int((qc_mask > 0.5).sum().item())
            maf_min_applied = float(weak_maf_min)
            print(
                "MLM B1 Ideal refine-qc: weak_maf_floor "
                f"maf_min={weak_maf_min:g} source={maf_floor_src} "
                f"qc_cells {n_before}->{n_after} "
                f"(phaser={phaser or 'unset'} s={mean_tool:.4f})",
                flush=True,
            )
        else:
            print(
                "MLM B1 Ideal refine-qc: WARNING weak_maf_floor skipped "
                f"(no MAF vector source={weak_maf_src})",
                flush=True,
            )
    if schedule_on and weak_ph and float(weak_maf_max) > 0.0:
        from utils import apply_refine_qc_maf_cap as _maf_cap

        af_w, cap_src = resolve_refine_site_maf(
            AF, qc_mask, ginc_params, source=weak_maf_src
        )
        if af_w is not None:
            n_before = int((qc_mask > 0.5).sum().item())
            qc_mask = _maf_cap(qc_mask, af_w, float(weak_maf_max))
            n_after = int((qc_mask > 0.5).sum().item())
            maf_max = max(float(maf_max), float(weak_maf_max))
            print(
                "MLM B1 Ideal refine-qc: weak_maf_cap "
                f"maf_max={weak_maf_max:g} source={cap_src} "
                f"qc_cells {n_before}->{n_after} "
                f"(phaser={phaser or 'unset'} s={mean_tool:.4f})",
                flush=True,
            )
    _n_tot_q = int(qc_mask.numel()) or 1
    q_frac = float((qc_mask > 0.5).sum().item()) / float(_n_tot_q)
    # flat mean_s_Q → ALPHA_MILD; high-M no-R² → ALPHA_MILD;
    # high-M + R² with mean_s_Q ≥ target → ALPHA_HIGH_M (no AF0);
    # else low-M Q-band.
    alpha_high_m = resolve_refine_alpha_high_m(ginc_params)
    if ultra_flat_af0_only:
        blend = float(resolve_refine_alpha_ultra_flat(ginc_params))
        blend_rule = (
            f"ultra_flat_s_elig_af0_only(α={blend:g},mean_s_elig={float(mean_tool):.4f},"
            f"q={q_frac:.4f})"
        )
    elif flat_s_af0_mild:
        blend = float(alpha_mild_budget)
        blend_rule = (
            f"flat_sQ_af0_mild(α={blend:g},mean_s_Q={float(_mean_s_q):.4f},"
            f"q={q_frac:.4f})"
        )
    elif gasp_budget_path:
        blend = float(alpha_mild_budget)
        blend_rule = f"gasp_af0_mild(α={blend:g},q={q_frac:.4f})"
    elif high_m_gasp:
        blend = float(alpha_high_m)
        blend_rule = (
            f"high_M_fixed(α={blend:g},mean_s_Q={float(_mean_s_q):.4f},"
            f"q={q_frac:.4f},no_AF0)"
        )
    else:
        blend, blend_rule = resolve_refine_export_blend_low_m_v21(
            q_frac_post=q_frac,
            q_frac_pre=float(_q_pre_expand),
            mean_tool_suspicion=mean_tool,
            phaser=phaser,
            ginc_params=ginc_params,
            fallback_blend=fallback_blend,
        )
    # Keep params in sync so later export logs / patch see the schedule α.
    ginc_params["refine_export_blend"] = blend
    mode = str(ginc_params.get("refine_export_mode", "replace"))
    conf_margin = float(ginc_params.get("refine_export_conf_margin", 0.0) or 0.0)
    # α·DR2 removed. Env DR2_* kept for R²-usability / legacy; site_blend unused.
    site_blend = None
    if ultra_flat_af0_only:
        dr2_note = (
            f"removed_ultra_flat_sQ_af0_only α={blend:g} "
            f"(AF0-only; no tool; no expand/DR2)"
        )
    elif flat_s_af0_mild:
        dr2_note = (
            f"removed_flat_sQ_af0_mild α={blend:g} "
            f"(AF0∪tool; no schedule/DR2)"
        )
    elif gasp_budget_path:
        m_str = "NA" if m_val is None else f"{float(m_val):.4f}"
        dr2_note = (
            f"removed_gasp_af0_mild α={blend:g} "
            f"M={m_str} src={m_src} phaser={phaser or 'unset'}"
        )
    elif high_m_gasp:
        m_str = "NA" if m_val is None else f"{float(m_val):.4f}"
        dr2_note = (
            f"removed_high_M_fixed α={blend:g} "
            f"M={m_str} src={m_src} (no α·DR2)"
        )
    else:
        dr2_note = f"removed_low_M α={blend:g} (pure v2.1; no α·DR2)"
    total_q = int(qc_mask.numel())
    percent_reliable = (
        (float((qc_mask <= 0.5).sum().item()) / total_q) * 100.0 if total_q else 100.0
    )
    print(
        "MLM B1 Ideal refine-qc: blend_schedule "
        f"q_frac={q_frac:.4f} mean_s_tool={mean_tool:.4f} "
        f"imputer={imputer or 'unset'} phaser={phaser or 'unset'} "
        f"alpha={blend:.4f} rule={blend_rule} q_flat={q_flat_note} "
        f"q_flat_s_shrink={q_flat_s_shrink_note} "
        f"q_expand={q_expand_note} maf_min={maf_min_applied:g} "
        f"maf_src={maf_floor_src} site_budget={site_budget_note} "
        f"dr2_gate={dr2_note} "
        f"(fallback={fallback_blend:.4f})",
        flush=True,
    )
    blend_kwargs = dict(
        blend=blend,
        mode=mode,
        conf_margin=conf_margin,
    )
    if site_blend is not None:
        blend_kwargs["site_blend"] = site_blend
    try:
        mixed = blend_refine_export_fn(
            base,
            decoded,
            qc_mask,
            **blend_kwargs,
        )
    except TypeError:
        # Older callables without site_blend kwarg.
        mixed = blend_refine_export_fn(
            base,
            decoded,
            qc_mask,
            blend=blend,
            mode=mode,
            conf_margin=conf_margin,
        )
    out_haps = torch.where(M_chip > 0.5, base, mixed)
    n_qc = int((qc_mask > 0.5).sum().item())
    n_imp = int((M_imputed > 0.5).sum().item())
    meta = {
        "qc_preset": str(qc_preset_name),
        "percent_reliable": float(percent_reliable),
        "qc_cells": n_qc,
        "imputed_cells": n_imp,
        "refine_export_blend": blend,
        "refine_export_blend_rule": blend_rule,
        "refine_export_blend_q_frac": q_frac,
        "refine_export_blend_mean_s_tool": mean_tool,
        "refine_export_blend_phaser": phaser,
        "refine_export_blend_imputer": imputer,
        "refine_export_q_flat": q_flat_note,
        "refine_export_q_expand": q_expand_note,
        "refine_export_dr2_gate": dr2_note,
        "refine_export_schedule": schedule_name,
        "refine_export_mismatch_m": (
            None if m_val is None else float(m_val)
        ),
        "refine_export_mismatch_src": m_src,
        "refine_export_mismatch_tighten_q": int(high_m_gasp),
        "refine_export_site_change_budget": site_budget_note,
        "refine_export_site_change_applied": int(site_budget_applied),
        "refine_export_mode": mode,
        "hap_qc_mask_mode": mask_mode,
        "refine_export_maf_max": maf_max,
        "refine_export_maf_min": maf_min_applied,
        "refine_export_maf_floor_source": maf_floor_src,
        "refine_export_maf_source": str(
            ginc_params.get("refine_export_maf_source", "auto") or "auto"
        ),
        "refine_export_conf_margin": conf_margin,
    }
    return out_haps, qc_mask, meta


def local_ld_blocks_for_chunk(
    global_blocks,
    chunk_start: int,
    n_loci: int,
):
    """Map chromosome LD/chunk intervals into coords local to this stream block.

    Stream jobs pass absolute ``ld_blocks`` while ``data_x`` only spans
    ``[chunk_start, chunk_start + n_loci)``. Using absolute coords here would
    skip or mis-slice PBWT windows.
    """
    local = []
    cs = int(chunk_start)
    n = int(n_loci)
    for s, e in global_blocks or []:
        ls = max(0, int(s) - cs)
        le = min(n, int(e) - cs)
        if ls < le:
            local.append((ls, le))
    if not local and n > 0:
        local = [(0, n)]
    return local


def clip_ld_blocks_to_window(global_blocks, lo: int, hi: int):
    """Absolute SNP intervals overlapping ``[lo, hi)``, clipped to that window.

    Used so stream chunk jobs keep genetic-map LD sub-blocks inside the load
    window (with IMPUTE flanks) instead of collapsing to one monolithic
    ``[(load_lo, load_hi)]`` — required for ``merge_ld_block_topk_ids``.
    """
    out = []
    lo_i, hi_i = int(lo), int(hi)
    for s, e in global_blocks or []:
        cs = max(lo_i, int(s))
        ce = min(hi_i, int(e))
        if cs < ce:
            out.append((cs, ce))
    if not out and hi_i > lo_i:
        out = [(lo_i, hi_i)]
    return out


def resolve_genetic_ld_subblocks_on(ginc_params=None) -> bool:
    """Pass genetic-map LD sub-blocks into each chunk PBWT job.

    Ideal / FAST default **off** (mono Prefer-DS). Env unset → 0. Opt-in
    ``GINC_PBWT_GENETIC_LD_SUBBLOCKS=1`` for LD-merge A/B (K_merge≈1024).
    """
    g = ginc_params or {}
    raw = g.get("pbwt_genetic_ld_subblocks")
    if raw is None or raw == "":
        raw = os.environ.get("GINC_PBWT_GENETIC_LD_SUBBLOCKS", "0")
    if isinstance(raw, str):
        return raw.strip().lower() not in ("0", "false", "no", "off", "")
    return bool(raw)


def chip_train_spacing_radius(M_train: torch.Tensor) -> int:
    """Max chip_train gap (over haps). Kept for diagnostics; not the copy radius."""
    m = M_train.detach() > 0.5
    widest: list[float] = []
    for i in range(int(m.shape[0])):
        idx = torch.nonzero(m[i], as_tuple=False).flatten()
        if idx.numel() >= 2:
            widest.append(float((idx[1:] - idx[:-1]).max().item()))
    if not widest:
        return 0
    return max(1, int(round(max(widest))))


def chip_train_gap_quantile(M_train: torch.Tensor, q: float = 0.5) -> int:
    """Typical chip_train gap. Max gap mixes mosaic segments (copy ceiling)."""
    m = M_train.detach() > 0.5
    gaps: list[float] = []
    for i in range(int(m.shape[0])):
        idx = torch.nonzero(m[i], as_tuple=False).flatten()
        if idx.numel() >= 2:
            gaps.extend((idx[1:] - idx[:-1]).float().tolist())
    if not gaps:
        return 0
    qq = min(max(float(q), 0.0), 1.0)
    v = float(torch.quantile(torch.tensor(gaps, dtype=torch.float32), qq).item())
    return max(1, int(round(v)))


def resolve_piecewise_radius(
    M_train: torch.Tensor, ginc_params: Dict[str, Any]
) -> int:
    raw = int(ginc_params.get("mlm_piecewise_chip_radius") or 0)
    if raw > 0:
        return raw
    q = float(ginc_params.get("mlm_chip_gap_quantile", 0.5))
    mult = float(ginc_params.get("mlm_piecewise_gap_mult", 3.0))
    typical = chip_train_gap_quantile(M_train, q)
    r = max(1, int(round(max(mult, 0.0) * typical)))
    cap = chip_train_spacing_radius(M_train)
    if cap > 0:
        r = min(r, cap)
    return r


def resolve_disagree_radius(
    M_train: torch.Tensor, ginc_params: Dict[str, Any]
) -> int:
    """MAP-donor window for switch detection — tighter than copy radius.

    Copy uses 3× median chip_train gap (stable segment ID). Switch
    detection defaults to the same window; override ``mlm_disagree_gap_mult``
    if a different MAP radius is needed. A *smaller* window flickers more
    (false switches), not less.
    """
    raw = int(ginc_params.get("mlm_disagree_radius") or 0)
    if raw > 0:
        return raw
    q = float(ginc_params.get("mlm_chip_gap_quantile", 0.5))
    mult = float(ginc_params.get("mlm_disagree_gap_mult", 3.0))
    typical = chip_train_gap_quantile(M_train, q)
    r = max(1, int(round(max(mult, 0.0) * typical)))
    cap = chip_train_spacing_radius(M_train)
    if cap > 0:
        r = min(r, cap)
    return r



@torch.inference_mode()
def _assemble_mlm_donor_log_emission(
    encoder,
    head,
    target_haps,
    M_train,
    R,
    R_per,
    windows,
    ginc_params,
    device,
    tau: float,
    agree_scale: float = 0.0,
    agree_win_scale: float = 0.0,
    local_scale: float = 0.0,
    local_radius: int = 24,
    eval_agree_only: bool = False,
    M_encode: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Full-block MLM donor log-scores (N, K, D) for Ideal-Impute emission slot.

    Closest-window wins (same rule as hard assemble). Scores / τ ≈ log emission
    bias; chip Bernoulli still added separately in ``ls_gamma_impute_alleles``.

    Host float16 (N,D,K) — never allocate full N×K×D on GPU (D~15k × K=384
    was ~53 GiB and hung Ideal TRAIN 21253975 before ``ls_gamma enter``).
    """
    encoder.eval()
    head.eval()
    M_enc = M_encode if M_encode is not None else M_train
    n_hap, n_loci = target_haps.shape
    if R_per is not None:
        n_donors = int(R_per.shape[1])
    elif R is not None:
        n_donors = int(R.shape[0]) if R.dim() == 2 else int(R.shape[1])
    else:
        raise ValueError("need R or R_per for MLM emission")
    seq_len = int(ginc_params["mlm_seq_len"])
    tok_mask = int(ginc_params["mlm_tok_mask"])
    tok_pad = int(ginc_params["mlm_tok_pad"])
    eval_bs = _mlm_loop_batch_size(ginc_params, n_hap)
    n_win = len(windows)
    need_r = (
        abs(float(agree_scale))
        + abs(float(agree_win_scale))
        + abs(float(local_scale))
    ) > 1e-15
    # CPU float16 halves host peak vs float32; FB uploads batch slices as f32.
    best_dist = torch.full((n_loci,), float("inf"), device="cpu")
    scores_ndk = torch.zeros(
        n_hap, n_loci, n_donors, device="cpu", dtype=torch.float16
    )
    nbytes = int(scores_ndk.numel()) * int(scores_ndk.element_size())
    print(
        f"  mlm_emit_assemble: N={n_hap} K={n_donors} D={n_loci} "
        f"windows={n_win} batch={eval_bs} host_f16={nbytes}B need_R={int(need_r)}",
        flush=True,
    )
    t0 = time.perf_counter()
    inv_tau = 1.0 / max(float(tau), 1e-6)
    for wi, (ws, we) in enumerate(windows):
        true_len = we - ws
        center = 0.5 * (ws + we - 1)
        loci = torch.arange(ws, we, device="cpu")
        dist = (loci.float() - center).abs()
        take = dist <= best_dist[ws:we]
        best_dist[ws:we] = torch.where(take, dist, best_dist[ws:we])
        parts = []
        for start in range(0, n_hap, eval_bs):
            sl = slice(start, min(start + eval_bs, n_hap))
            x_b = target_haps[sl]
            enc_b = M_enc[sl]
            input_ids, kpm, truth = _encode_chip_context(
                x_b, enc_b, tok_mask, ws, we, seq_len, tok_pad
            )
            bsz = x_b.shape[0]
            pos = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
            h_full = encoder.allele_embed(input_ids) + encoder.pos_embed(pos)
            h_full = encoder.encoder(h_full, src_key_padding_mask=kpm)
            h = h_full[:, :true_len, :]
            _, scores = head(h)
            if eval_agree_only:
                scores = torch.zeros_like(scores)
            # Ideal agree/local=0: skip R_per host→device every window×batch.
            if need_r:
                mt_b = M_train[sl]
                truth_f = truth.to(dtype=h.dtype)
                mt_w = mt_b[:, ws:we]
                if R_per is not None:
                    R_b = R_per[sl].to(device=device, dtype=x_b.dtype)
                    R_win = R_b[:, :, ws:we]
                else:
                    R_win = R[:, ws:we].to(device=device, dtype=x_b.dtype)
                    R_b = R.to(device=device, dtype=x_b.dtype)
                truth_full = (torch.nan_to_num(x_b, nan=0.5) >= 0.5).to(dtype=h.dtype)
                if agree_scale != 0.0 and R_per is not None:
                    diff_f = (R_b - truth_full.unsqueeze(1)).abs()
                    agree_full = ((1.0 - diff_f) * mt_b.unsqueeze(1)).sum(dim=-1)
                    scores = scores + agree_scale * agree_full.unsqueeze(1)
                elif agree_scale != 0.0:
                    diff_f = (R_b.unsqueeze(0) - truth_full.unsqueeze(1)).abs()
                    agree_full = ((1.0 - diff_f) * mt_b.unsqueeze(1)).sum(dim=-1)
                    scores = scores + agree_scale * agree_full.unsqueeze(1)
                if agree_win_scale != 0.0:
                    if R_per is not None:
                        diff_w = (R_win - truth_f.unsqueeze(1)).abs()
                    else:
                        diff_w = (R_win.unsqueeze(0) - truth_f.unsqueeze(1)).abs()
                    agree_win = ((1.0 - diff_w) * mt_w.unsqueeze(1)).sum(dim=-1)
                    scores = scores + agree_win_scale * agree_win.unsqueeze(1)
                if local_scale != 0.0:
                    if R_per is not None:
                        scores = scores + local_scale * local_donor_agree(
                            R_win, truth_f, mt_w, local_radius
                        )
                    else:
                        scores = scores + local_scale * local_donor_agree(
                            R_win.unsqueeze(0).expand(bsz, -1, -1),
                            truth_f,
                            mt_w,
                            local_radius,
                        )
            parts.append((scores * inv_tau).detach().cpu())
        sc_win = torch.cat(parts, dim=0).to(dtype=torch.float16)
        # Broadcast take over (N, K) — avoid materializing N×L×K bool expand.
        take_e = take.view(1, true_len, 1)
        cur = scores_ndk[:, ws:we, :]
        scores_ndk[:, ws:we, :] = torch.where(take_e, sc_win, cur)
        if wi == 0 or (wi + 1) % 10 == 0 or wi + 1 == n_win:
            print(
                f"  mlm_emit_assemble: window {wi + 1}/{n_win} "
                f"[{ws}:{we}] elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )
    out = scores_ndk.permute(0, 2, 1).contiguous()
    print(
        f"  mlm_emit_assemble: done shape={tuple(out.shape)} "
        f"elapsed={time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return out


@torch.no_grad()
def _prepare_hybrid_decode(
    encoder, head, target_haps, obs, M_train, R_eval, delta, windows,
    ginc_params, device, eval_bs, site_maf, M_encode, ls_p,
):
    """Return (params, xhat) for ls_gamma_impute_alleles.

    Hybrid emission applies to the final decode only, never to per-epoch eval.
    Calibrated sigma uses held-out chip sites (M_val), not WGS.
    """
    mode = str(ls_p.get("ls_hybrid_emit") or "off")
    if mode == "off":
        return ginc_params, None
    gp = dict(ginc_params)
    if not ginc_params.get("_ls_final_decode"):
        gp["ls_hybrid_emit"] = "off"
        return gp, None
    if encoder is None or head is None:
        raise ValueError("hybrid emission needs the trained encoder")
    xhat = _assemble_phead_preds(
        encoder, head, target_haps, M_train, windows, ginc_params, device,
        M_encode=M_encode,
    ).detach().cpu()
    print(
        f"hybrid_xhat: mode={mode} mean={float(xhat.mean()):.4f} "
        f"std={float(xhat.std()):.4f}",
        flush=True,
    )
    dump = os.environ.get("GINC_LS_HYBRID_XHAT_DUMP", "")
    if dump:
        # "{D}" gives one file per block (blocks of a cell differ in load width).
        dump = dump.replace("{D}", str(int(xhat.shape[-1])))
        torch.save({"xhat": xhat.float()}, dump)
        print(f"hybrid_xhat: dumped {tuple(xhat.shape)} to {dump}", flush=True)
    if str(ls_p.get("ls_hybrid_sigma_mode")) == "calibrated":
        M_val = ginc_params.get("_hybrid_M_val")
        if M_val is None:
            raise ValueError("calibrated sigma needs _hybrid_M_val")
        N = int(obs.shape[0])
        idx = torch.linspace(0, N - 1, min(256, N)).round().long().unique()
        gp_sub = dict(gp)
        for key in ("_pbwt_rep_k_real", "_rare_hmm_used"):
            v = gp_sub.get(key)
            if v is not None:
                gp_sub[key] = v[idx] if torch.is_tensor(v) else [v[int(i)] for i in idx]
        sub = idx.to(obs.device)
        R_sub = R_eval[idx] if R_eval.dim() == 3 else R_eval
        grid = [float(x) for x in str(ls_p["ls_hybrid_sigma_grid"]).split(",")]
        p_by_sigma = {}
        for sigma in grid:
            gp_s = dict(gp_sub)
            gp_s["ls_hybrid_sigma"] = sigma
            p_by_sigma[sigma] = ls_gamma_impute_alleles(
                R_sub, obs[sub], M_train[sub], delta, ginc_params=gp_s,
                batch_size=eval_bs, site_maf=site_maf,
                ref_full=ginc_params.get("panel_ref_haps"),
                hybrid_xhat=xhat[idx],
            ).detach().cpu()
        best = select_sigma_on_heldout(
            p_by_sigma,
            target_haps[idx.to(target_haps.device)].detach().cpu(),
            M_val[idx.to(M_val.device)].detach().cpu(),
        )
        gp["ls_hybrid_sigma"] = best
        print(f"hybrid_sigma_calibrated: best={best} grid={grid}", flush=True)
    return gp, xhat


def _assemble_hard_preds(
    encoder,
    head,
    target_haps,
    M_train,
    R,
    R_per,
    windows,
    ginc_params,
    device,
    tau,
    agree_scale: float = 0.0,
    agree_win_scale: float = 0.0,
    local_scale: float = 0.0,
    local_radius: int = 24,
    eval_agree_only: bool = False,
    M_encode: Optional[torch.Tensor] = None,
):
    eval_mode = str(ginc_params.get("mlm_donor_eval_mode", "local")).lower()
    truth = (target_haps >= 0.5).to(dtype=target_haps.dtype)
    R_eval = R_per if R_per is not None else R
    if is_ls_gamma_eval_mode(eval_mode):
        delta = ginc_params.get("mlm_ls_recomb_rate")
        if delta is None:
            raise ValueError(
                "mlm_donor_eval_mode=ls_gamma requires mlm_ls_recomb_rate "
                "(ΔcM from genetic map; set in GINC B1 path)"
            )
        if not torch.is_tensor(delta):
            delta = torch.as_tensor(delta, dtype=torch.float32)
        delta = delta.to(device=device, dtype=torch.float32)
        # Chip_train only for Bernoulli emission; gaps: FB + optional MLM f_θ.
        obs = torch.nan_to_num(target_haps, nan=0.5).to(device=device)
        eval_bs = _eval_batch_size(ginc_params, int(obs.shape[0]))
        ls_p = resolve_ls_decode_params(ginc_params)
        mlm_log = None
        if abs(float(ls_p["ls_mlm_emit_scale"])) > 1e-15:
            print(
                "MLM B1 Ideal-Impute decode: LS FB → γ + MLM emission "
                f"(scale={ls_p['ls_mlm_emit_scale']} "
                f"gap_only={ls_p['ls_mlm_emit_gap_only']}; batch={eval_bs})"
            )
            mlm_log = _assemble_mlm_donor_log_emission(
                encoder,
                head,
                target_haps,
                M_train,
                R,
                R_per,
                windows,
                ginc_params,
                device,
                tau,
                # Pure f_θ → LS emission (chip-agree heuristics drown rare donors).
                agree_scale=0.0,
                agree_win_scale=0.0,
                local_scale=0.0,
                local_radius=local_radius,
                # Ideal-Impute needs f_θ donor scores; agree_only zeros the head.
                eval_agree_only=False,
                M_encode=M_encode,
            )
        else:
            print(
                "MLM B1 Ideal-Impute decode: LS FB → γ "
                f"(chip Bernoulli only; batch={eval_bs})"
            )
        # Panel MAF: prefer full-panel (ginc.py); else TopK mean fallback.
        site_maf = None
        need_maf = (
            str(ls_p.get("ls_decode_mode", "soft")).lower()
            in ("rare_map", "hybrid_rare", "soft_rare_map")
            or abs(float(ls_p.get("ls_rare_gap_emit_bias", 0.0))) > 1e-15
            or abs(float(ls_p.get("ls_mlm_emit_rare_carrier_scale", 0.0))) > 1e-15
            or abs(float(ls_p.get("ls_rare_carrier_gamma_boost", 1.0)) - 1.0)
            > 1e-15
            or abs(float(ls_p.get("ls_rare_mmse_carrier_blend", 0.0))) > 1e-15
            or bool(ls_p.get("ls_rare_uncov_fill"))
            or bool(ls_p.get("ls_rare_mmse"))
            or int(ls_p.get("ls_rare_state_slots") or 0) > 0
        )
        if need_maf:
            panel_maf = ginc_params.get("panel_site_maf")
            if panel_maf is not None:
                site_maf = torch.as_tensor(
                    panel_maf, dtype=torch.float32
                ).view(-1)
                if int(site_maf.numel()) != int(R_eval.shape[-1]):
                    print(
                        f"WARNING: panel_site_maf len {site_maf.numel()} "
                        f"!= D={R_eval.shape[-1]}; fallback TopK MAF"
                    )
                    site_maf = None
            if site_maf is None:
                R_f = R_eval.float()
                if R_f.dim() == 3:
                    site_maf = R_f.mean(dim=(0, 1)).clamp(0.0, 1.0)
                    site_maf = torch.minimum(site_maf, 1.0 - site_maf)
                elif R_f.dim() == 2:
                    site_maf = R_f.mean(dim=0).clamp(0.0, 1.0)
                    site_maf = torch.minimum(site_maf, 1.0 - site_maf)
        gp_ls, hybrid_xhat = _prepare_hybrid_decode(
            encoder, head, target_haps, obs, M_train, R_eval, delta, windows,
            ginc_params, device, eval_bs, site_maf, M_encode, ls_p,
        )
        return ls_gamma_impute_alleles(
            R_eval,
            obs,
            M_train,
            delta,
            ginc_params=gp_ls,
            batch_size=eval_bs,
            mlm_log_emission=mlm_log,
            site_maf=site_maf,
            ref_full=ginc_params.get("panel_ref_haps"),
            hybrid_xhat=hybrid_xhat,
        )
    if eval_mode == "nearest_chip":
        return nearest_chip_donor_alleles(R_eval, truth, M_train)
    if eval_mode in ("piecewise_chip", "piecewise"):
        pw_r = resolve_piecewise_radius(M_train, ginc_params)
        eval_bs = _eval_batch_size(ginc_params, int(truth.shape[0]))
        return piecewise_chip_donor_alleles(
            R_eval, truth, M_train, pw_r, batch_size=eval_bs
        )

    encoder.eval()
    head.eval()
    M_enc = M_encode if M_encode is not None else M_train
    n_hap, n_loci = target_haps.shape
    seq_len = int(ginc_params["mlm_seq_len"])
    tok_mask = int(ginc_params["mlm_tok_mask"])
    tok_pad = int(ginc_params["mlm_tok_pad"])
    eval_bs = int(ginc_params.get("mlm_eval_batch_size") or 0)
    if eval_bs <= 0:
        eval_bs = max(1, int(ginc_params.get("batch_size", n_hap)))
    eval_bs = max(1, min(eval_bs, n_hap))
    best_dist = torch.full((n_loci,), float("inf"), device=device)
    pred = torch.zeros(n_hap, n_loci, device=device)
    for ws, we in windows:
        true_len = we - ws
        center = 0.5 * (ws + we - 1)
        loci = torch.arange(ws, we, device=device)
        dist = (loci.float() - center).abs()
        take = dist <= best_dist[ws:we]
        best_dist[ws:we] = torch.where(take, dist, best_dist[ws:we])
        hard_parts = []
        for start in range(0, n_hap, eval_bs):
            sl = slice(start, min(start + eval_bs, n_hap))
            x_b = target_haps[sl]
            mt_b = M_train[sl]
            enc_b = M_enc[sl]
            input_ids, kpm, truth = _encode_chip_context(
                x_b, enc_b, tok_mask, ws, we, seq_len, tok_pad
            )
            bsz = x_b.shape[0]
            pos = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
            h_full = encoder.allele_embed(input_ids) + encoder.pos_embed(pos)
            h_full = encoder.encoder(h_full, src_key_padding_mask=kpm)
            h = h_full[:, :true_len, :]
            _, scores = head(h)
            if eval_agree_only:
                scores = torch.zeros_like(scores)
            truth_f = truth.to(dtype=h.dtype)
            mt_w = mt_b[:, ws:we]
            if R_per is not None:
                R_b = R_per[sl].to(device=device, dtype=x_b.dtype)
                R_win = R_b[:, :, ws:we]
                if agree_scale != 0.0 or agree_win_scale != 0.0 or local_scale != 0.0:
                    truth_full = (torch.nan_to_num(x_b, nan=0.5) >= 0.5).to(dtype=h.dtype)
                    if agree_scale != 0.0:
                        diff_f = (R_b - truth_full.unsqueeze(1)).abs()
                        agree_full = ((1.0 - diff_f) * mt_b.unsqueeze(1)).sum(dim=-1)
                        scores = scores + agree_scale * agree_full.unsqueeze(1)
                    if agree_win_scale != 0.0:
                        diff_w = (R_win - truth_f.unsqueeze(1)).abs()
                        agree_win = ((1.0 - diff_w) * mt_w.unsqueeze(1)).sum(dim=-1)
                        scores = scores + agree_win_scale * agree_win.unsqueeze(1)
                    if local_scale != 0.0:
                        scores = scores + local_scale * local_donor_agree(
                            R_win, truth_f, mt_w, local_radius
                        )
                w = F.softmax(scores / max(tau, 1e-6), dim=-1)
                k_star = w.argmax(dim=-1)
                hard_a = torch.gather(
                    R_win.transpose(1, 2), 2, k_star.unsqueeze(-1)
                ).squeeze(-1)
            else:
                R_win = R[:, ws:we]
                if agree_scale != 0.0 or agree_win_scale != 0.0 or local_scale != 0.0:
                    truth_full = (torch.nan_to_num(x_b, nan=0.5) >= 0.5).to(dtype=h.dtype)
                    if agree_scale != 0.0:
                        diff_f = (R.unsqueeze(0) - truth_full.unsqueeze(1)).abs()
                        agree_full = ((1.0 - diff_f) * mt_b.unsqueeze(1)).sum(dim=-1)
                        scores = scores + agree_scale * agree_full.unsqueeze(1)
                    if agree_win_scale != 0.0:
                        diff_w = (R_win.unsqueeze(0) - truth_f.unsqueeze(1)).abs()
                        agree_win = ((1.0 - diff_w) * mt_w.unsqueeze(1)).sum(dim=-1)
                        scores = scores + agree_win_scale * agree_win.unsqueeze(1)
                    if local_scale != 0.0:
                        scores = scores + local_scale * local_donor_agree(
                            R_win, truth_f, mt_w, local_radius
                        )
                w = F.softmax(scores / max(tau, 1e-6), dim=-1)
                hard_a, _, _ = ste_hard_allele(w, R_win)
            hard_parts.append(hard_a)
        hard_a = torch.cat(hard_parts, dim=0)
        pred[:, ws:we] = torch.where(
            take.unsqueeze(0).expand(n_hap, -1), hard_a, pred[:, ws:we]
        )
    return pred


def _eval_batch_size(ginc_params: Dict[str, Any], n_hap: int) -> int:
    raw = ginc_params.get("mlm_eval_batch_size")
    if raw is None or raw == "":
        return 0
    eval_bs = int(raw)
    if eval_bs <= 0:
        return 0
    return max(1, min(eval_bs, max(n_hap, 1)))


def _mlm_loop_batch_size(ginc_params: Dict[str, Any], n_hap: int) -> int:
    """Positive batch for encoder loops (0 from env means use GINC batch_size)."""
    eval_bs = _eval_batch_size(ginc_params, n_hap)
    if eval_bs > 0:
        return eval_bs
    return max(1, min(n_hap, int(ginc_params.get("batch_size") or n_hap)))


@torch.no_grad()
def _assemble_phead_preds(
    encoder,
    head,
    target_haps,
    M_train,
    windows,
    ginc_params,
    device,
    M_encode: Optional[torch.Tensor] = None,
):
    """B1 P-head decode: A1 MLM softmax P(allele=1) on encode context."""
    encoder.eval()
    head.eval()
    M_enc = M_encode if M_encode is not None else M_train
    n_hap, n_loci = target_haps.shape
    seq_len = int(ginc_params["mlm_seq_len"])
    tok_mask = int(ginc_params["mlm_tok_mask"])
    tok_pad = int(ginc_params["mlm_tok_pad"])
    eval_bs = _mlm_loop_batch_size(ginc_params, n_hap)
    best_dist = torch.full((n_loci,), float("inf"), device=device)
    pred = torch.zeros(n_hap, n_loci, device=device)
    for ws, we in windows:
        true_len = we - ws
        center = 0.5 * (ws + we - 1)
        loci = torch.arange(ws, we, device=device)
        dist = (loci.float() - center).abs()
        take = dist <= best_dist[ws:we]
        best_dist[ws:we] = torch.where(take, dist, best_dist[ws:we])
        parts = []
        for start in range(0, n_hap, eval_bs):
            sl = slice(start, min(start + eval_bs, n_hap))
            x_b = target_haps[sl]
            enc_b = M_enc[sl]
            input_ids, kpm, _truth = _encode_chip_context(
                x_b, enc_b, tok_mask, ws, we, seq_len, tok_pad
            )
            logits2 = encoder(input_ids, kpm, locus_start=ws)[:, :true_len, :]
            parts.append(F.softmax(logits2, dim=-1)[..., 1])
        p_win = torch.cat(parts, dim=0)
        pred[:, ws:we] = torch.where(
            take.unsqueeze(0).expand(n_hap, -1), p_win, pred[:, ws:we]
        )
    return pred


def _decode_mlm_finetune(
    encoder,
    head,
    target_haps,
    M_train,
    R,
    R_per,
    windows,
    ginc_params,
    device,
    tau,
    agree_scale,
    agree_win_scale,
    local_scale,
    local_radius,
    eval_agree_only,
    decode_mode: str,
    M_encode: Optional[torch.Tensor] = None,
):
    mode = str(decode_mode or "auto").strip().lower()
    if _is_phead_decode(mode):
        return _assemble_phead_preds(
            encoder,
            head,
            target_haps,
            M_train,
            windows,
            ginc_params,
            device,
            M_encode=M_encode,
        )
    return _assemble_hard_preds(
        encoder,
        head,
        target_haps,
        M_train,
        R,
        R_per,
        windows,
        ginc_params,
        device,
        tau,
        agree_scale=agree_scale,
        agree_win_scale=agree_win_scale,
        local_scale=local_scale,
        local_radius=local_radius,
        eval_agree_only=eval_agree_only,
        M_encode=M_encode,
    )


@torch.no_grad()
def _final_mlm_decode(
    encoder,
    head,
    target_haps,
    M_train,
    R,
    R_per,
    windows,
    ginc_params,
    device,
    tau,
    agree_scale,
    agree_win_scale,
    local_scale,
    local_radius,
    eval_agree_only,
    decode_mode: str,
    M_encode: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, str]:
    """Full-block decode for export (no chip_val gate / NO-GO blocking)."""
    truth_full = torch.nan_to_num(target_haps, nan=0.5) >= 0.5
    mode = str(decode_mode or "auto").strip().lower()
    if is_ls_gamma_eval_mode(mode):
        gp = dict(ginc_params)
        gp["mlm_donor_eval_mode"] = "ls_gamma"
        gp["_ls_final_decode"] = True
        p = _assemble_hard_preds(
            encoder,
            head,
            target_haps,
            M_train,
            R,
            R_per,
            windows,
            gp,
            device,
            tau,
            agree_scale=agree_scale,
            agree_win_scale=agree_win_scale,
            local_scale=local_scale,
            local_radius=local_radius,
            eval_agree_only=eval_agree_only,
            M_encode=M_encode,
        )
        print("decode_ls_gamma: Ideal-Impute LS FB → γ")
        return p, "ls_gamma"
    if _is_auto_decode(mode):
        p_h = _assemble_phead_preds(
            encoder,
            head,
            target_haps,
            M_train,
            windows,
            ginc_params,
            device,
            M_encode=M_encode,
        )
        p_c = _assemble_hard_preds(
            encoder,
            head,
            target_haps,
            M_train,
            R,
            R_per,
            windows,
            ginc_params,
            device,
            tau,
            agree_scale=agree_scale,
            agree_win_scale=agree_win_scale,
            local_scale=local_scale,
            local_radius=local_radius,
            eval_agree_only=eval_agree_only,
            M_encode=M_encode,
        )
        sw_r = resolve_disagree_radius(M_train, ginc_params)
        R_eval = R_per if R_per is not None else R
        truth_f = truth_full.to(dtype=p_h.dtype)
        eval_bs = _eval_batch_size(ginc_params, int(truth_f.shape[0]))
        disagree = flanking_chip_donor_disagree(
            R_eval, truth_f, M_train, sw_r, batch_size=eval_bs
        )
        inter_gap = chip_train_inter_gap_mask(M_train)
        raw_conf = ginc_params.get("mlm_phead_switch_conf")
        min_conf = (
            0.0 if raw_conf is None or raw_conf == "" else float(raw_conf)
        )
        raw_gap_div = ginc_params.get("mlm_hybrid_gap_copy_div")
        gap_copy_div = (
            0.0 if raw_gap_div is None or raw_gap_div == "" else float(raw_gap_div)
        )
        p_hy = blend_phead_on_donor_switch(
            p_h,
            p_c,
            disagree,
            min_conf=min_conf,
            inter_gap=inter_gap,
            gap_copy_div=gap_copy_div,
        )
        print("decode_auto: hybrid (no gate selection)")
        return p_hy, "hybrid"
    p = _decode_mlm_finetune(
        encoder,
        head,
        target_haps,
        M_train,
        R,
        R_per,
        windows,
        ginc_params,
        device,
        tau,
        agree_scale,
        agree_win_scale,
        local_scale,
        local_radius,
        eval_agree_only,
        decode_mode,
        M_encode=M_encode,
    )
    chosen = "phead" if _is_phead_decode(mode) else "copy"
    return p, chosen


def _run_chip_first_ls_gamma(
    target_haps: torch.Tensor,
    M_chip: torch.Tensor,
    R_sml: torch.Tensor,
    ginc_params: Dict[str, Any],
    device: torch.device,
    ld_start: int = 0,
    M_train: Optional[torch.Tensor] = None,
    M_val: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Ideal chip-first: PBWT TopK + LS FB→γ (no A1 ckpt, no B1 train)."""
    setdefault_mlm_params(ginc_params)
    ginc_params.setdefault("chip_val_frac", 0.20)
    ginc_params.setdefault("chip_val_split_seed", 0)
    ginc_params.setdefault("export_max_err", 0.01)
    ginc_params.setdefault("export_min_accept_frac", 0.50)
    ginc_params.setdefault("mlm_eval_batch_size", 0)
    ginc_params["mlm_donor_eval_mode"] = "ls_gamma"
    ginc_params["mlm_decode_mode"] = "ls_gamma"

    if M_train is None or M_val is None:
        M_np = M_chip.detach().cpu().numpy()
        tr_np, va_np = fixed_chip_train_val_split(
            M_np,
            float(ginc_params["chip_val_frac"]),
            int(ginc_params["chip_val_split_seed"]),
        )
        M_train = torch.tensor(tr_np, device=device, dtype=torch.float32)
        M_val = torch.tensor(va_np, device=device, dtype=torch.float32)
    else:
        M_train = M_train.to(device=device, dtype=torch.float32)
        M_val = M_val.to(device=device, dtype=torch.float32)

    if R_sml.dim() == 2:
        R_eval = R_sml.detach().to(dtype=torch.float32).cpu().contiguous()
        R_per = None
        R = R_eval
    else:
        R_per = R_sml.detach().to(dtype=torch.float32).cpu().contiguous()
        R_eval = R_per
        R = None

    delta = ginc_params.get("mlm_ls_recomb_rate")
    if delta is None:
        raise ValueError(
            "chip-first LS requires mlm_ls_recomb_rate (ΔcM; set in GINC B1 path)"
        )
    if not torch.is_tensor(delta):
        delta = torch.as_tensor(delta, dtype=torch.float32)
    delta = delta.to(device=device, dtype=torch.float32)
    obs = torch.nan_to_num(target_haps, nan=0.5).to(device=device)
    eval_bs = _eval_batch_size(ginc_params, int(obs.shape[0]))
    ls_p = resolve_ls_decode_params(ginc_params)
    print(
        "=== PHASE Prefer-DS LS (chip-first): skip A1/B1 train — "
        f"LS FB->gamma only (emit_scale={ls_p['ls_mlm_emit_scale']} "
        f"batch={eval_bs}); expect rare_hmm then ls_fb batches ===",
        flush=True,
    )
    site_maf = None
    need_maf = (
        str(ls_p.get("ls_decode_mode", "soft")).lower()
        in ("rare_map", "hybrid_rare", "soft_rare_map")
        or abs(float(ls_p.get("ls_rare_gap_emit_bias", 0.0))) > 1e-15
        or abs(float(ls_p.get("ls_mlm_emit_rare_carrier_scale", 0.0))) > 1e-15
        or abs(float(ls_p.get("ls_rare_carrier_gamma_boost", 1.0)) - 1.0) > 1e-15
        or abs(float(ls_p.get("ls_rare_mmse_carrier_blend", 0.0))) > 1e-15
        or bool(ls_p.get("ls_rare_uncov_fill"))
        or bool(ls_p.get("ls_rare_mmse"))
        or int(ls_p.get("ls_rare_state_slots") or 0) > 0
    )
    if need_maf:
        panel_maf = ginc_params.get("panel_site_maf")
        if panel_maf is not None:
            site_maf = torch.as_tensor(panel_maf, dtype=torch.float32).view(-1)
            if int(site_maf.numel()) != int(R_eval.shape[-1]):
                print(
                    f"WARNING: panel_site_maf len {site_maf.numel()} "
                    f"!= D={R_eval.shape[-1]}; fallback TopK MAF"
                )
                site_maf = None
        if site_maf is None:
            R_f = R_eval.float()
            if R_f.dim() == 3:
                site_maf = R_f.mean(dim=(0, 1)).clamp(0.0, 1.0)
                site_maf = torch.minimum(site_maf, 1.0 - site_maf)
            elif R_f.dim() == 2:
                site_maf = R_f.mean(dim=0).clamp(0.0, 1.0)
                site_maf = torch.minimum(site_maf, 1.0 - site_maf)
    # I7: measure p̂_cover before Prefer-DS decode (do not blame emission first).
    _ref_cover = ginc_params.get("panel_ref_haps")
    if _ref_cover is not None and R_eval is not None:
        try:
            from pbwt_cover import estimate_p_cover, resolve_cover_params

            _caps = resolve_cover_params(ginc_params)
            _R_cov = R_eval if R_eval.dim() == 3 else R_eval.unsqueeze(0)
            _p_hat = estimate_p_cover(
                _R_cov.float(),
                _ref_cover.to(dtype=torch.float32),
                _caps["maf_max"],
            )
            _pi = _caps.get("pi_star")
            # Rare cover: log p_hat only (no GO/NO-GO triage label).
            print(
                f"I7 cover audit p_hat={_p_hat:.4f} "
                f"maf_max={_caps['maf_max']} K={int(_R_cov.shape[1])} "
                f"H={int(_ref_cover.shape[0])}"
                + (
                    f" pi_star={float(_pi):.4f}"
                    if _pi is not None
                    else ""
                )
                + " (before LS emit/decode; uncov/rescue/transplant stay flag-gated)",
                flush=True,
            )
        except Exception as exc:
            print(f"WARNING: I7 cover audit skipped ({exc})", flush=True)
    # chip_val is the early-stopping set: decode from chip_train only, as
    # the network path does, so both paths see the same typed loci.
    M_ls = M_train
    decoded = ls_gamma_impute_alleles(
        R_eval,
        obs,
        M_ls,
        delta,
        ginc_params=ginc_params,
        batch_size=eval_bs,
        mlm_log_emission=None,
        site_maf=site_maf,
        ref_full=ginc_params.get("panel_ref_haps"),
    )
    print(
        "decode_ls_gamma: Ideal-Impute LS FB -> gamma (chip-first) "
        "export mask=chip_train (chip_val held out); "
        f"I9 (train_sharpen=n/a_chip_first, decode_mode=ls_gamma/"
        f"{ls_p.get('ls_decode_mode', 'soft')})"
    )
    truth_full = (torch.nan_to_num(target_haps, nan=0.5) >= 0.5).to(
        dtype=decoded.dtype
    )
    max_err = float(ginc_params.get("export_max_err", 0.01))
    min_acc = float(ginc_params.get("export_min_accept_frac", 0.50))
    export_gate = chip_val_gate_metrics(
        decoded, truth_full, M_val, max_err, min_acc
    )
    print(
        "chip_val export: "
        f"err_GINC_mu={export_gate['err_GINC_mu']:.4f} "
        f"accept_frac={export_gate['accept_frac']:.4f} "
        f"GATE={export_gate['GATE']} "
        f"(diagnostic; export always on)"
    )
    if str(export_gate.get("GATE", "")).upper() != "GO":
        print(
            "Ideal §13: chip_val GATE=NO-GO — skip Beagle refine "
            "(impute-from-chip export only; Job C still runs)"
        )
    else:
        print(
            "Ideal §13: chip_val GATE=GO — Beagle refine allowed "
            "(opt-in outside Ideal chip-first job; keep Job C first)"
        )
    return {
        "decode_chosen": "ls_gamma",
        "mlm_ft_ckpt": "",
        "last_loss": float("nan"),
        "decoded": decoded,
        "M_train": M_train,
        "M_val": M_val,
        "export_gate": export_gate,
        "chip_first_ls": True,
        "ld_start": ld_start,
    }


def run_mlm_finetune(
    target_haps: torch.Tensor,
    M_chip: torch.Tensor,
    R_sml: torch.Tensor,
    ginc_params: Dict[str, Any],
    device: torch.device,
    ld_start: int = 0,
    M_train: Optional[torch.Tensor] = None,
    M_val: Optional[torch.Tensor] = None,
    M_context: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Fine-tune loaded MLM on chip_sparse protocol with STE hard.

    ``M_context`` (optional): encoder visibility mask. Refine-style B1 passes
    chip_train + reliable imputed; default is chip_train only.
    """
    setdefault_mlm_params(ginc_params)
    if is_chip_first_ls(ginc_params):
        return _run_chip_first_ls_gamma(
            target_haps,
            M_chip,
            R_sml,
            ginc_params,
            device,
            ld_start=ld_start,
            M_train=M_train,
            M_val=M_val,
        )
    ginc_params.setdefault("mlm_freeze_mode", "last2")
    ginc_params.setdefault("chip_val_frac", 0.20)
    ginc_params.setdefault("chip_val_split_seed", 0)
    ginc_params.setdefault("chip_val_bce_weight", 10.0)
    ginc_params.setdefault("chip_train_bce_weight", 1.0)
    ginc_params.setdefault("mlm_ft_lr_scale", 0.1)
    apply_ideal_b1_product_defaults(ginc_params)
    if int(ginc_params.get("mlm_theory_lsup") or 0) == 1:
        print(
            "MLM B1 THEORY_LSUP=1: loss=BCE(soft_a, X; M_chip=train∪val) "
            "(no STE, no P-head, no rare_w / switch masks)",
            flush=True,
        )
    ginc_params.setdefault("mlm_finetune_epochs", None)
    ginc_params.setdefault("copying_temperature", 1.0)
    ginc_params.setdefault("mlm_donor_agree_scale", 5.0)
    ginc_params.setdefault("mlm_donor_agree_window_scale", 10.0)
    ginc_params.setdefault("mlm_donor_local_scale", 40.0)
    ginc_params.setdefault("mlm_donor_local_radius", 128)
    ginc_params.setdefault("mlm_donor_eval_agree_only", True)
    ginc_params.setdefault("mlm_donor_eval_mode", "piecewise_chip")
    ginc_params.setdefault("mlm_piecewise_chip_radius", 0)
    ginc_params.setdefault("mlm_chip_gap_quantile", 0.5)
    ginc_params.setdefault("mlm_piecewise_gap_mult", 3.0)
    ginc_params.setdefault("mlm_disagree_gap_mult", 3.0)
    ginc_params.setdefault("mlm_disagree_radius", 0)
    ginc_params.setdefault("mlm_phead_switch_scale", 5.0)
    ginc_params.setdefault("mlm_phead_visible_scale", 0.0)
    ginc_params.setdefault("mlm_chip_dropout", 0.0)
    ginc_params.setdefault("mlm_phead_switch_conf", 0.4)
    ginc_params.setdefault("mlm_hybrid_gap_copy_div", 0.0)
    ginc_params.setdefault("mlm_ste_switch_scale", 0.0)
    ginc_params.setdefault("mlm_eval_batch_size", 0)
    ginc_params.setdefault("export_max_err", 0.01)
    ginc_params.setdefault("export_min_accept_frac", 0.50)
    # auto: A1 MLM P-head first (design §4); piecewise/STE copy if P-head NO-GO.
    ginc_params.setdefault("mlm_decode_mode", "auto")
    ginc_params.setdefault("mlm_windows_per_epoch", 1)

    ckpt_dir = str(ginc_params.get("mlm_ckpt_dir") or "./ginc_checkpoints")
    out_path = os.path.join(ckpt_dir, f"mlm_finetune_block_{ld_start}.pt")
    # A1-only (GINC_MLM_A1_ONLY=1): decode with the Stage A encoder and its MLM
    # head as X-hat; no B1 steps, no B1 ckpt read or written. The donor head
    # stays untrained, so only paths that use encoder.forward are allowed.
    a1_only = _as_bool_flag(
        ginc_params.get("mlm_a1_only") or os.environ.get("GINC_MLM_A1_ONLY"), False
    )
    skip_ft = False if a1_only else _resolve_skip_finetune(ginc_params, out_path)

    ckpt = ginc_params.get("mlm_ckpt") or os.environ.get("GINC_MLM_CKPT")
    if skip_ft:
        ckpt = out_path
    elif not ckpt:
        ckpt = os.path.join(ckpt_dir, f"mlm_pretrain_block_{ld_start}.pt")
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(
            f"mlm_phase=finetune needs A1/B1 ckpt at {ckpt}"
        )

    freeze_mode = os.environ.get(
        "GINC_MLM_FREEZE_MODE", ginc_params.get("mlm_freeze_mode", "last2")
    )
    ginc_params["mlm_freeze_mode"] = freeze_mode

    encoder = load_mlm_encoder(ginc_params, ckpt, device, allow_locus=a1_only)
    if a1_only:
        _a1_dec = str(ginc_params.get("mlm_decode_mode") or "")
        _a1_emit = float(resolve_ls_decode_params(ginc_params).get("ls_mlm_emit_scale") or 0.0)
        if not is_ls_gamma_eval_mode(_a1_dec) or abs(_a1_emit) > 1e-15:
            raise ValueError(
                "GINC_MLM_A1_ONLY needs mlm_decode_mode=ls_gamma and "
                f"ls_mlm_emit_scale=0 (got decode={_a1_dec!r} emit={_a1_emit}); "
                "other decode paths use the untrained donor head"
            )
        if encoder.locus_mode != "off" and encoder.n_loci != int(target_haps.shape[1]):
            raise ValueError(
                f"A1 ckpt {ckpt} has n_loci={encoder.n_loci}, block has "
                f"D={int(target_haps.shape[1])} (ld_start={ld_start})"
            )
        print(
            f"MLM A1_ONLY: X-hat from Stage A {ckpt} "
            f"locus_mode={encoder.locus_mode}; B1 skipped",
            flush=True,
        )
    elif not skip_ft:
        apply_mlm_freeze(encoder, freeze_mode)

    if M_train is None or M_val is None:
        M_np = M_chip.detach().cpu().numpy()
        tr_np, va_np = fixed_chip_train_val_split(
            M_np,
            float(ginc_params["chip_val_frac"]),
            int(ginc_params["chip_val_split_seed"]),
        )
        M_train = torch.tensor(tr_np, device=device, dtype=torch.float32)
        M_val = torch.tensor(va_np, device=device, dtype=torch.float32)
    else:
        M_train = M_train.to(device=device, dtype=torch.float32)
        M_val = M_val.to(device=device, dtype=torch.float32)

    if M_context is None:
        M_encode = M_train
        context_label = "chip_train"
    else:
        M_encode = M_context.to(device=device, dtype=torch.float32)
        if M_encode.shape != M_train.shape:
            raise ValueError(
                f"M_context shape {tuple(M_encode.shape)} != "
                f"M_train {tuple(M_train.shape)}"
            )
        context_label = "chip_train+reliable_imputed"

    if R_sml.dim() == 2:
        R = R_sml.to(device=device, dtype=torch.float32)
        n_donors = R.shape[0]
        R_per = None
    elif R_sml.dim() == 3:
        # Keep (N,K,D) on CPU; slice to GPU per batch (GAsP ~N×128×5000).
        # Alleles are 0/1 — host float16 halves RSS before emit+rare_hmm
        # (21303595 OOM ~133G when R stayed f32 alongside MLM emit).
        R_per = R_sml.detach().cpu().contiguous()
        _nbytes = int(R_per.numel()) * int(R_per.element_size())
        if R_per.dtype != torch.float16 and _nbytes >= (2 << 30):
            R_per = R_per.to(dtype=torch.float16).contiguous()
            _nbytes = int(R_per.numel()) * int(R_per.element_size())
        n_donors = R_per.shape[1]
        R = None
        print(
            f"MLM B1 R_sml CPU {tuple(R_per.shape)} "
            f"nbytes={_nbytes} dtype={R_per.dtype}",
            flush=True,
        )
    else:
        raise ValueError("R_sml must be (K,D) or (N,K,D)")

    d_model = int(ginc_params["mlm_d_model"])
    head = MLMFineTuneHead(d_model, n_donors).to(device)
    if skip_ft:
        # Load on CPU first so a K-mismatch ckpt (e.g. K_max=768 head vs
        # K_max=384 R) fails fast with a clear log instead of a wedged GPU
        # load_state_dict / silent hang (Ideal TRAIN 21332143 TIMEOUT).
        blob_ft = torch.load(out_path, map_location="cpu")
        if "head_state" not in blob_ft:
            raise KeyError(f"B1 ckpt missing head_state: {out_path}")
        _ckpt_k = _b1_ckpt_donor_k(blob_ft["head_state"])
        if _ckpt_k is not None and _ckpt_k != int(n_donors):
            print(
                f"MLM B1 SKIP_FINETUNE refused: ckpt K={_ckpt_k} != R K={n_donors} "
                f"({out_path}); retraining B1 for this TopK "
                "(Ideal Round5: prefer GINC_MLM_SKIP_FINETUNE=0 when K_CHOSEN "
                "≠ prior ckpt donor width)",
                flush=True,
            )
            skip_ft = False
            # Encoder was already loaded from the incompatible B1 ckpt above —
            # reload A1 so retrain does not inherit the wrong donor head width.
            a1_ckpt = os.path.join(ckpt_dir, f"mlm_pretrain_block_{ld_start}.pt")
            _alt = ginc_params.get("mlm_ckpt") or os.environ.get("GINC_MLM_CKPT")
            if not os.path.isfile(a1_ckpt) and _alt:
                a1_ckpt = str(_alt)
            if not os.path.isfile(a1_ckpt):
                raise FileNotFoundError(
                    "SKIP refused (K mismatch) but missing A1 ckpt for retrain: "
                    f"{a1_ckpt}"
                )
            print(f"MLM B1 retrain from A1: {a1_ckpt}", flush=True)
            encoder = load_mlm_encoder(ginc_params, a1_ckpt, device)
            apply_mlm_freeze(encoder, freeze_mode)
            ckpt = a1_ckpt
            init_phead_from_encoder(head, encoder)
        else:
            head.load_state_dict(blob_ft["head_state"], strict=True)
            print(
                f"MLM B1 SKIP_FINETUNE: loaded {out_path} → emit/decode only",
                flush=True,
            )
    else:
        init_phead_from_encoder(head, encoder)

    epochs = ginc_params.get("mlm_finetune_epochs")
    if epochs is None:
        epochs = int(ginc_params.get("iterations", 100))
    epochs = 0 if (skip_ft or a1_only) else max(1, int(epochs))
    batch_size = max(1, int(ginc_params.get("batch_size", 16)))
    n_hap, n_loci = target_haps.shape
    seq_len = int(ginc_params["mlm_seq_len"])
    stride = int(ginc_params["mlm_stride"])
    windows = mlm_sliding_windows(n_loci, seq_len, stride)
    tok_mask = int(ginc_params["mlm_tok_mask"])
    tok_pad = int(ginc_params["mlm_tok_pad"])
    tau = float(ginc_params["copying_temperature"])
    w_val = float(ginc_params["chip_val_bce_weight"])
    w_tr = float(ginc_params["chip_train_bce_weight"])
    log_every = max(1, int(ginc_params.get("mlm_log_every", 50)))
    agree_scale = float(ginc_params["mlm_donor_agree_scale"])
    agree_win_scale = float(ginc_params["mlm_donor_agree_window_scale"])
    local_scale = float(ginc_params["mlm_donor_local_scale"])
    local_radius = int(ginc_params["mlm_donor_local_radius"])
    # Ideal-Impute: train + emit with pure f_θ (chip-agree heuristics bury rare).
    _eval_mode_early = str(ginc_params.get("mlm_donor_eval_mode") or "")
    _dec_early = str(ginc_params.get("mlm_decode_mode") or "")
    if is_ls_gamma_eval_mode(_eval_mode_early) or is_ls_gamma_eval_mode(_dec_early):
        if abs(agree_scale) + abs(agree_win_scale) + abs(local_scale) > 1e-15:
            print(
                "Ideal-Impute: donor agree/local scales → 0 "
                f"(was agree={agree_scale} win={agree_win_scale} local={local_scale})"
            )
        agree_scale = 0.0
        agree_win_scale = 0.0
        local_scale = 0.0
        ginc_params["mlm_donor_agree_scale"] = 0.0
        ginc_params["mlm_donor_agree_window_scale"] = 0.0
        ginc_params["mlm_donor_local_scale"] = 0.0
        _rp = float(ginc_params.get("mlm_rare_loss_pow") or 0)
        if _rp > 0:
            print(
                f"Ideal-Impute: B1 rare-typed loss weight "
                f"pow={_rp} maf_max={ginc_params.get('mlm_rare_loss_maf_max', 0.01)}"
            )
    piecewise_radius = resolve_piecewise_radius(M_train, ginc_params)
    disagree_radius = resolve_disagree_radius(M_train, ginc_params)
    print(
        f"MLM B1 piecewise_radius={piecewise_radius} "
        f"disagree_radius={disagree_radius} "
        f"(gap q={ginc_params.get('mlm_chip_gap_quantile', 0.5)} "
        f"copy_mult={ginc_params.get('mlm_piecewise_gap_mult', 3.0)} "
        f"sw_mult={ginc_params.get('mlm_disagree_gap_mult', 3.0)}; "
        f"max_gap={chip_train_spacing_radius(M_train)})"
    )
    eval_agree_only = _as_bool_flag(ginc_params["mlm_donor_eval_agree_only"])
    # I4: never silently zero MLM while λ_MLM / emit_scale is "on".
    _ls_emit = float(
        resolve_ls_decode_params(ginc_params).get("ls_mlm_emit_scale") or 0.0
    )
    _ideal_emit_on = abs(_ls_emit) > 1e-15 or bool(
        ginc_params.get("ideal_impute") or ginc_params.get("GINC_IDEAL_IMPUTE")
    )
    if (
        is_ls_gamma_eval_mode(_eval_mode_early)
        or is_ls_gamma_eval_mode(_dec_early)
        or _ideal_emit_on
    ):
        if eval_agree_only:
            if abs(_ls_emit) > 1e-15:
                print(
                    "I4 WARNING: eval_agree_only would zero MLM while "
                    f"ls_mlm_emit_scale={_ls_emit}; forcing False "
                    "(same merge train+decode)"
                )
            else:
                print(
                    "Ideal-Impute ls_gamma: eval_agree_only → False "
                    "(f_θ must reach emission when Ideal/emit on)"
                )
            eval_agree_only = False
            ginc_params["mlm_donor_eval_agree_only"] = False
    phead_scale = float(ginc_params["mlm_phead_bce_scale"])
    phead_switch_scale = float(ginc_params["mlm_phead_switch_scale"])
    raw_pconf = ginc_params.get("mlm_phead_switch_conf")
    phead_switch_conf = (
        0.0 if raw_pconf is None or raw_pconf == "" else float(raw_pconf)
    )
    ste_switch_scale = float(ginc_params["mlm_ste_switch_scale"])
    decode_mode = str(ginc_params.get("mlm_decode_mode") or "auto")
    train_sharpen = str(ginc_params.get("donor_sharpen") or "soft")
    # I9: Ideal product path must log (train_sharpen, decode_mode) — previously
    # only ginc.py refine/Ideal entrypoints called this.
    ginc_params["train_sharpen"] = train_sharpen
    ginc_params["decode_mode"] = decode_mode
    try:
        from ginc import log_train_decode_mode_pair

        log_train_decode_mode_pair(ginc_params, prefix="I9 IdealTrain B1")
    except Exception as _i9_exc:
        print(f"I9 WARNING: log_train_decode_mode_pair skipped ({_i9_exc!r})")
    # I3-OA: IdealTrain multiphase backbone is BCE+MLM+STE (no dual μ). Refine
    # owns check_i3_oa_infeasible; document SKIP unless HW constraint opted in.
    _hw_on = str(
        ginc_params.get(
            "hmm_constraint_use_hw",
            os.environ.get("GINC_HMM_CONSTRAINT_USE_HW", "0"),
        )
    ).strip().lower() in ("1", "true", "yes", "on")
    if _ideal_emit_on or is_ls_gamma_eval_mode(_eval_mode_early) or is_ls_gamma_eval_mode(
        _dec_early
    ):
        if _hw_on:
            print(
                "I3-OA: IdealTrain requested GINC_HMM_CONSTRAINT_USE_HW=1 — "
                "dual μ/H_W still lives on refine CopyingImputer path; "
                "B1 will not invent dual vars (OPS_I3_OA parses refine logs)"
            )
        else:
            print(
                "I3-OA: IdealTrain multiphase SKIP_NO_DUAL "
                "(BCE+MLM+STE backbone; refine owns FAIL_INFEASIBLE; "
                "set GINC_HMM_CONSTRAINT_USE_HW=1 only with refine dual)"
            )
    n_win_ep = _windows_per_epoch(
        ginc_params.get("mlm_windows_per_epoch"), len(windows)
    )
    chip_active = chip_active_window_indices(M_train, M_val, windows)
    print(
        f"MLM B1 chip-active windows={chip_active.size}/{len(windows)} "
        f"windows_per_epoch={n_win_ep}"
    )

    mlm_head_ids = {id(p) for p in encoder.head.parameters()}
    backbone_params = [
        p
        for p in encoder.parameters()
        if p.requires_grad and id(p) not in mlm_head_ids
    ]
    head_params = list(head.parameters()) + [
        p for p in encoder.head.parameters() if p.requires_grad
    ]
    lr = float(ginc_params.get("mlm_lr", 1e-3))
    opt = None
    if epochs > 0:
        param_groups = [{"params": head_params, "lr": lr}]
        if backbone_params:
            param_groups.insert(
                0,
                {
                    "params": backbone_params,
                    "lr": lr * float(ginc_params["mlm_ft_lr_scale"]),
                },
            )
        opt = torch.optim.Adam(param_groups)

    _cstr_on = _ideal_b1_constraint_enabled(ginc_params)
    print(
        f"MLM phase=finetune freeze={freeze_mode} donor_sharpen={train_sharpen} "
        f"decode={decode_mode} phead=a1_mlm "
        f"phead_bce_scale={phead_scale} "
        f"theory_lsup={int(ginc_params.get('mlm_theory_lsup') or 0)} "
        f"phead_switch={phead_switch_scale} phead_conf={phead_switch_conf} "
        f"phead_vis={ginc_params.get('mlm_phead_visible_scale', 0)} "
        f"chip_drop={ginc_params.get('mlm_chip_dropout', 0)} "
        f"ste_switch={ste_switch_scale} "
        f"eval={ginc_params.get('mlm_donor_eval_mode')} "
        f"context={context_label} ckpt={ckpt} "
        f"windows={len(windows)} windows_per_epoch={n_win_ep} epochs={epochs} "
        f"hmm_constraint={int(_cstr_on)}",
        flush=True,
    )
    # I9 OA: Ideal default (soft, ls_gamma soft); mismatch OK only when named.
    _ls_dec = resolve_ls_decode_params(ginc_params).get("ls_decode_mode", "soft")
    print(
        f"I9 train_decode_pair=(train_sharpen={train_sharpen}, "
        f"decode_mode={decode_mode}, ls_decode_mode={_ls_dec})",
        flush=True,
    )

    rng = np.random.default_rng(int(ginc_params.get("mlm_seed", 0)) + 1)
    last_loss = float("nan")
    max_err = float(ginc_params.get("export_max_err", 0.01))
    min_acc = float(ginc_params.get("export_min_accept_frac", 0.50))

    for epoch in range(epochs):
        ep_cv_bce = 0.0
        ep_cv_acc = 0.0
        ep_cv_n = 0
        choose_n = min(batch_size, n_hap)
        batch_idx = rng.choice(n_hap, size=choose_n, replace=False)
        x_b = target_haps[batch_idx]
        mt = M_train[batch_idx]
        mv = M_val[batch_idx]
        mt_ctx, mt_drop = chip_train_context_dropout(
            mt, float(ginc_params.get("mlm_chip_dropout") or 0), rng
        )
        # Chip_train follows dropout; reliable-imputed bits stay from M_encode.
        enc_vis = torch.where(mt > 0.5, mt_ctx, M_encode[batch_idx])
        win_order = sample_finetune_windows(
            rng, windows, mt, mv, chip_active, n_win_ep
        )
        train_steps = 0
        for w_i in win_order:
            w_i = int(w_i)
            ws, we = windows[w_i]
            true_len = we - ws

            input_ids, kpm, truth = _encode_chip_context(
                x_b, enc_vis, tok_mask, ws, we, seq_len, tok_pad
            )

            pos = torch.arange(seq_len, device=device).unsqueeze(0).expand(choose_n, -1)
            h_full = encoder.allele_embed(input_ids) + encoder.pos_embed(pos)
            h_full = encoder.encoder(h_full, src_key_padding_mask=kpm)
            h = h_full[:, :true_len, :]

            _, scores = head(h)
            soft_p = phead_probs_from_encoder(encoder, h)
            truth_f = truth.to(dtype=h.dtype)
            mt_w = mt[:, ws:we]
            mv_w = mv[:, ws:we]

            if R_per is not None:
                R_b = R_per[batch_idx].to(device=device, dtype=h.dtype)
                R_win = R_b[:, :, ws:we]
                if agree_scale != 0.0 or agree_win_scale != 0.0 or local_scale != 0.0:
                    truth_full = (torch.nan_to_num(x_b, nan=0.5) >= 0.5).to(dtype=h.dtype)
                    if agree_scale != 0.0:
                        diff_f = (R_b - truth_full.unsqueeze(1)).abs()
                        agree_full = ((1.0 - diff_f) * mt.unsqueeze(1)).sum(dim=-1)
                        scores = scores + agree_scale * agree_full.unsqueeze(1)
                    if agree_win_scale != 0.0:
                        diff_w = (R_win - truth_f.unsqueeze(1)).abs()
                        agree_win = ((1.0 - diff_w) * mt_w.unsqueeze(1)).sum(dim=-1)
                        scores = scores + agree_win_scale * agree_win.unsqueeze(1)
                    if local_scale != 0.0:
                        scores = scores + local_scale * local_donor_agree(
                            R_win, truth_f, mt_w, local_radius
                        )
                w = F.softmax(scores / max(tau, 1e-6), dim=-1)
                soft_a = torch.einsum("btk,bkt->bt", w, R_win)
                k_star = w.argmax(dim=-1)
                hard_a = torch.gather(
                    R_win.transpose(1, 2), 2, k_star.unsqueeze(-1)
                ).squeeze(-1)
                ste_a = hard_a + (soft_a - soft_a.detach())
            else:
                R_win = R[:, ws:we]
                if agree_scale != 0.0 or agree_win_scale != 0.0 or local_scale != 0.0:
                    truth_full = (torch.nan_to_num(x_b, nan=0.5) >= 0.5).to(dtype=h.dtype)
                    if agree_scale != 0.0:
                        diff_f = (R.unsqueeze(0) - truth_full.unsqueeze(1)).abs()
                        agree_full = ((1.0 - diff_f) * mt.unsqueeze(1)).sum(dim=-1)
                        scores = scores + agree_scale * agree_full.unsqueeze(1)
                    if agree_win_scale != 0.0:
                        diff_w = (R_win.unsqueeze(0) - truth_f.unsqueeze(1)).abs()
                        agree_win = ((1.0 - diff_w) * mt_w.unsqueeze(1)).sum(dim=-1)
                        scores = scores + agree_win_scale * agree_win.unsqueeze(1)
                    if local_scale != 0.0:
                        scores = scores + local_scale * local_donor_agree(
                            R_win, truth_f, mt_w, local_radius
                        )
                w = F.softmax(scores / max(tau, 1e-6), dim=-1)
                hard_a, soft_a, ste_a = ste_hard_allele(w, R_win)

            # BCE requires alleles in [0,1]; STE/P-head can drift under the
            # optional copying-entropy hinge, so clamp before every BCE term.
            ste_a = torch.nan_to_num(ste_a, nan=0.5, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
            soft_a = torch.nan_to_num(soft_a, nan=0.5, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
            soft_p = torch.nan_to_num(soft_p, nan=0.5, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
            # STE-off ablation: train BCE on soft donor alleles (no hard STE).
            if str(train_sharpen).lower() in ("off", "soft", "none", "0", "false"):
                train_a = soft_a
            else:
                train_a = ste_a
            theory_lsup = int(ginc_params.get("mlm_theory_lsup") or 0) == 1
            if theory_lsup:
                # Methods eq:loss-sup — BCE(soft ã, X) on typed chip M^(b) only.
                m_chip = ((mt_w + mv_w) > 0.5).to(dtype=h.dtype)
                loss = masked_bce_loss(soft_a, truth_f, m_chip)
            else:
                R_sw = (
                    R_per[batch_idx].to(device=device, dtype=h.dtype)
                    if R_per is not None
                    else R
                )
                truth_full_b = (torch.nan_to_num(x_b, nan=0.5) >= 0.5).to(dtype=h.dtype)
                disagree_w = flanking_chip_donor_disagree(
                    R_sw, truth_full_b, mt, disagree_radius
                )[:, ws:we].to(dtype=h.dtype)
                mv_sw = mv_w * disagree_w
                mv_ibd = mv_w * (1.0 - disagree_w)
                mt_sw = mt_w * disagree_w
                md_w = mt_drop[:, ws:we]
                md_sw = md_w * disagree_w
                ste_val_m = mv_ibd + ste_switch_scale * mv_sw
                rare_w = rare_typed_loss_weight(
                    ws,
                    true_len,
                    ginc_params.get("panel_site_maf"),
                    float(ginc_params.get("mlm_rare_loss_pow") or 0),
                    float(ginc_params.get("mlm_rare_loss_maf_max") or 0.01),
                    device,
                )
                # P-head BCE only on hidden labels: chip_val, plus chip_train
                # dropped from context (true chip, no Beagle). Visible chip_train
                # reconstruction is an identity shortcut. STE still fits donors
                # on the full chip_train mask.
                vis_phead = float(ginc_params.get("mlm_phead_visible_scale") or 0)
                loss = (
                    w_val * masked_bce_loss(train_a, truth_f, ste_val_m, rare_w)
                    + w_tr * masked_bce_loss(train_a, truth_f, mt_w, rare_w)
                    + phead_scale * w_val * masked_bce_loss(soft_p, truth_f, mv_w, rare_w)
                    + phead_scale
                    * phead_switch_scale
                    * w_val
                    * masked_bce_loss(soft_p, truth_f, mv_sw, rare_w)
                    + phead_scale * w_tr * masked_bce_loss(soft_p, truth_f, md_w, rare_w)
                    + phead_scale
                    * phead_switch_scale
                    * w_tr
                    * masked_bce_loss(soft_p, truth_f, md_sw, rare_w)
                    + vis_phead * phead_scale * w_tr * masked_bce_loss(soft_p, truth_f, mt_w, rare_w)
                    + vis_phead
                    * phead_scale
                    * phead_switch_scale
                    * w_tr
                    * masked_bce_loss(soft_p, truth_f, mt_sw, rare_w)
                )
            # Paper Stage~B copying constraint (opt-in). Production Ideal: off.
            if _ideal_b1_constraint_enabled(ginc_params):
                mu = float(
                    os.environ.get("GINC_HMM_CONSTRAINT_MU")
                    or ginc_params.get("hmm_constraint_mu")
                    or 0.01
                )
                loss = loss + float(mu) * _b1_copying_entropy_hinge(w, ginc_params)
            if not loss.requires_grad:
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            last_loss = float(loss.item())
            train_steps += 1
            with torch.no_grad():
                bce_v, acc_v = masked_chip_val_stats(soft_p, truth_f, mv_w)
                if bce_v == bce_v:
                    ep_cv_bce += bce_v
                    ep_cv_acc += acc_v
                    ep_cv_n += 1

        if train_steps == 0 and win_order.size > 0:
            print(
                "WARNING: B1 epoch had no optimizer steps "
                f"(batch windows={win_order.size}; chip-free windows?)"
            )

        if (epoch + 1) % log_every == 0 or epoch == 0 or epoch + 1 == epochs:
            cv_extra = ""
            if ep_cv_n > 0:
                cv_extra = (
                    f" chip_val_bce={ep_cv_bce / ep_cv_n:.4f} "
                    f"chip_val_acc={ep_cv_acc / ep_cv_n:.4f}"
                )
            if train_steps > 0:
                print(
                    f"MLM-ft ep={epoch + 1}/{epochs} loss={last_loss:.4f} "
                    f"steps={train_steps}{cv_extra}",
                    flush=True,
                )
            else:
                print(
                    f"MLM-ft ep={epoch + 1}/{epochs} loss=n/a "
                    f"(no train steps; chip-free windows?){cv_extra}",
                    flush=True,
                )

    ckpt_dir = str(ginc_params.get("mlm_ckpt_dir") or "./ginc_checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    if a1_only:
        print("MLM A1_ONLY: no B1 ckpt written", flush=True)
    elif not skip_ft:
        torch.save(
            {
                "encoder_state": encoder.state_dict(),
                "head_state": head.state_dict(),
                "ld_start": ld_start,
                "decode_mode": decode_mode,
                "train_sharpen": train_sharpen,
            },
            out_path,
        )
        print(f"MLM finetune ckpt saved: {out_path}", flush=True)
    else:
        print(f"MLM finetune ckpt reused: {out_path}", flush=True)

    ginc_params["_hybrid_M_val"] = M_val
    decoded, decode_chosen = _final_mlm_decode(
        encoder,
        head,
        target_haps,
        M_train,
        R,
        R_per,
        windows,
        ginc_params,
        device,
        tau,
        agree_scale,
        agree_win_scale,
        local_scale,
        local_radius,
        eval_agree_only,
        decode_mode,
        M_encode=M_encode,
    )
    truth_full = (torch.nan_to_num(target_haps, nan=0.5) >= 0.5).to(
        dtype=decoded.dtype
    )
    export_gate = chip_val_gate_metrics(
        decoded, truth_full, M_val, max_err, min_acc
    )
    print(
        "chip_val export: "
        f"err_GINC_mu={export_gate['err_GINC_mu']:.4f} "
        f"accept_frac={export_gate['accept_frac']:.4f} "
        f"GATE={export_gate['GATE']} "
        f"(diagnostic; export always on)"
    )
    result: Dict[str, Any] = {
        "decode_chosen": decode_chosen,
        "mlm_ft_ckpt": out_path,
        "last_loss": last_loss,
        "decoded": decoded,
        "M_train": M_train,
        "M_val": M_val,
        "export_gate": export_gate,
    }
    # Drop local TopK views so caller can free R_sml between LD chunks.
    del R, R_per
    import gc

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result
