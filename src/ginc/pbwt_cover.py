"""PBWT Top-K cover policy: choose K from empirical cover, not magic constants.

Agent B: K* = min{K : p̂_cover(K; W, q) ≥ π*} under budget K ≤ K_max.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Sequence, Tuple

import torch


def _env_float(name: str, default: Optional[float] = None) -> Optional[float]:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return float(raw)


def _env_int(name: str, default: Optional[int] = None) -> Optional[int]:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return int(raw)


def resolve_cover_params(ginc_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    g = ginc_params or {}
    pi = g.get("pbwt_cover_pi_star")
    if pi is None or pi == "":
        pi = _env_float("GINC_PBWT_COVER_PI_STAR", None)
    k_max = g.get("pbwt_k_max")
    if k_max is None or k_max == "":
        k_max = _env_int("GINC_PBWT_K_MAX", None)
    maf_max = g.get("pbwt_cover_maf_max")
    if maf_max is None or maf_max == "":
        maf_max = _env_float("GINC_PBWT_COVER_MAF_MAX", None)
    if maf_max is None or maf_max == "":
        # Stay aligned with Ideal LS rare band (do not drop COVER_MAF env).
        maf_max = g.get("ls_rare_map_maf_max")
        if maf_max is None or maf_max == "":
            maf_max = _env_float("GINC_LS_RARE_MAP_MAF_MAX", 0.01)
    return {
        "pi_star": None if pi is None else float(pi),
        "k_max": None if k_max is None else int(k_max),
        "maf_max": float(maf_max) if maf_max is not None else 0.01,
    }


def rare_site_mask(ref: torch.Tensor, maf_max: float) -> torch.Tensor:
    """Sites with empirical MAF ≤ maf_max (panel allele freq)."""
    af = ref.float().mean(dim=0)
    maf = torch.minimum(af, 1.0 - af)
    return maf <= float(maf_max)


def donor_covers_rare_alt(
    R_topk: torch.Tensor,
    ref_full: torch.Tensor,
    site_mask: torch.Tensor,
) -> torch.Tensor:
    """Per-(target, site) whether Top-K contains panel ALT when site is rare ALT-carrying.

    R_topk: (T, K, D); ref_full: (H, D); site_mask: (D,) bool.
    Cover at site j for target t: max_k R[t,k,j] equals panel major-minor ALT
    presence — if panel AF>0 and AF<1, ALT is the minor allele bit.
    """
    af = ref_full.float().mean(dim=0)
    minor_is_one = af <= 0.5
    # Panel has at least one minor allele carrier
    has_minor = torch.where(
        minor_is_one,
        (ref_full == 1).any(dim=0),
        (ref_full == 0).any(dim=0),
    )
    need = site_mask & has_minor
    # TopK carries minor?
    if minor_is_one.any():
        carry_one = (R_topk == 1).any(dim=1)
        carry_zero = (R_topk == 0).any(dim=1)
        carry = torch.where(
            minor_is_one.unsqueeze(0).expand_as(carry_one),
            carry_one,
            carry_zero,
        )
    else:
        carry = (R_topk == 0).any(dim=1)
    # Only score sites in mask; others ignored by caller
    return carry & need.unsqueeze(0)


def estimate_p_cover(
    R_topk: torch.Tensor,
    ref_full: torch.Tensor,
    maf_max: float,
    window: Optional[Tuple[int, int]] = None,
) -> float:
    """Empirical p̂_cover over rare sites (optionally restricted to [start,end))."""
    D = int(ref_full.shape[1])
    mask = rare_site_mask(ref_full, maf_max)
    if window is not None:
        s, e = int(window[0]), int(window[1])
        s = max(0, s)
        e = min(D, e)
        w = torch.zeros(D, dtype=torch.bool, device=mask.device)
        w[s:e] = True
        mask = mask & w
    if int(mask.sum().item()) == 0:
        return 1.0
    covered = donor_covers_rare_alt(R_topk, ref_full, mask)
    # Average over (target, rare-site) cells that need cover
    need = mask.unsqueeze(0).expand(covered.shape[0], -1)
    denom = float(need.sum().item())
    if denom <= 0:
        return 1.0
    return float((covered & need).sum().item() / denom)


def parse_k_grid(
    ginc_params: Optional[Dict[str, Any]] = None,
) -> list:
    """Comma K candidates from ``pbwt_k_grid`` / ``GINC_PBWT_K_GRID``."""
    g = ginc_params or {}
    raw = g.get("pbwt_k_grid")
    if raw is None or raw == "":
        raw = os.environ.get("GINC_PBWT_K_GRID", "")
    if raw is None or raw == "":
        return []
    if isinstance(raw, (list, tuple)):
        return sorted({max(1, int(x)) for x in raw})
    vals = [int(x) for x in str(raw).split(",") if str(x).strip()]
    return sorted({max(1, v) for v in vals})


def cover_auto_bump_enabled(ginc_params: Optional[Dict[str, Any]] = None) -> bool:
    """PBWT K bump when p̂_cover < π* (env ``GINC_PBWT_COVER_AUTO_BUMP``)."""
    g = ginc_params or {}
    raw = g.get("pbwt_cover_auto_bump")
    if raw is None or raw == "":
        raw = os.environ.get("GINC_PBWT_COVER_AUTO_BUMP", "0")
    if isinstance(raw, bool):
        return bool(raw)
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def cover_auto_bump_max(ginc_params: Optional[Dict[str, Any]] = None) -> int:
    """Max grid steps per B1 call (``GINC_PBWT_COVER_AUTO_BUMP_MAX``, default 1)."""
    g = ginc_params or {}
    raw = g.get("pbwt_cover_auto_bump_max")
    if raw is None or raw == "":
        raw = os.environ.get("GINC_PBWT_COVER_AUTO_BUMP_MAX", "1")
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return 1


def next_k_on_cover_miss(
    k_now: int,
    p_hat: float,
    pi_star: Optional[float],
    k_grid: Optional[Sequence[int]] = None,
    k_max: Optional[int] = None,
) -> Optional[int]:
    """Next grid K > ``k_now`` when cover misses π*; else ``None``.

    If ``k_grid`` is empty, doubles ``k_now`` once (still capped by ``k_max``).
    """
    if pi_star is None:
        return None
    if float(p_hat) >= float(pi_star):
        return None
    kn = max(1, int(k_now))
    grid = sorted({max(1, int(x)) for x in (k_grid or [])})
    cand: Optional[int] = None
    for k in grid:
        if k > kn:
            cand = k
            break
    if cand is None:
        if grid:
            return None
        cand = kn * 2
    if k_max is not None:
        cand = min(int(cand), int(k_max))
    if int(cand) <= kn:
        return None
    return int(cand)


def resolve_k_per_block(
    default_k: int,
    ginc_params: Optional[Dict[str, Any]] = None,
) -> int:
    """Use explicit clusters unless cover policy supplies pbwt_k_chosen."""
    g = ginc_params or {}
    chosen = g.get("pbwt_k_chosen")
    if chosen is not None and chosen != "":
        k = int(chosen)
    else:
        k = int(default_k)
    caps = resolve_cover_params(g)
    if caps["k_max"] is not None:
        k = min(k, int(caps["k_max"]))
    return max(1, k)


def panel_ref_for_uncov(
    ref: torch.Tensor,
    max_mb: float,
    maf_max: float = 0.01,
) -> Optional[torch.Tensor]:
    """CPU panel for rare uncov fill; keep rare minor carriers under RAM budget.

    If full ``ref`` fits in ``max_mb`` (float32), return it. Otherwise keep every
    haplotype that carries the minor allele on any site with MAF≤``maf_max``,
    then fill remaining slots with evenly spaced non-carriers. Returns ``None``
    only when even the rare-carrier set alone exceeds the budget.
    """
    if ref.dim() != 2:
        raise ValueError(f"panel_ref_for_uncov expects (H,D), got {tuple(ref.shape)}")
    pref = ref.detach().float()
    h, d = int(pref.shape[0]), int(pref.shape[1])
    if h < 1 or d < 1:
        return None
    mb = (h * d * 4) / (1024.0 * 1024.0)
    budget = float(max_mb)
    if mb <= budget:
        return pref.cpu()
    max_h = max(1, int(budget * 1024.0 * 1024.0 / (4.0 * d)))
    af = pref.mean(dim=0)
    maf = torch.minimum(af, 1.0 - af)
    rare = maf <= float(maf_max)
    if not bool(rare.any().item()):
        # No rare sites — uniform stride subsample.
        idx = torch.linspace(0, h - 1, steps=min(max_h, h)).round().long().unique()
        return pref[idx].cpu()
    minor_is_one = af <= 0.5
    cols = pref[:, rare]
    want = minor_is_one[rare]
    carry = torch.where(
        want.unsqueeze(0),
        cols >= 0.5,
        cols < 0.5,
    ).any(dim=1)
    carrier_idx = carry.nonzero(as_tuple=False).view(-1)
    n_car = int(carrier_idx.numel())
    if n_car > max_h:
        print(
            f"WARNING: rare carriers H={n_car} need "
            f"{(n_car * d * 4) / (1024.0 * 1024.0):.0f}MB > "
            f"{budget:.0f}MB; skip panel_ref_haps"
        )
        return None
    keep = carrier_idx.tolist()
    have = set(keep)
    n_fill = max_h - n_car
    if n_fill > 0:
        others = (~carry).nonzero(as_tuple=False).view(-1)
        if others.numel() > 0:
            take = min(n_fill, int(others.numel()))
            pick = torch.linspace(0, int(others.numel()) - 1, steps=take).round().long()
            for oi in others[pick].tolist():
                oi = int(oi)
                if oi not in have:
                    keep.append(oi)
                    have.add(oi)
    keep_t = torch.tensor(sorted(keep), dtype=torch.long, device=pref.device)
    out = pref[keep_t].cpu()
    print(
        f"panel_ref_haps subsample: H={h}->{int(out.shape[0])} "
        f"(rare_carriers={n_car}, budget={budget:.0f}MB, "
        f"full={mb:.0f}MB, maf_max={maf_max})"
    )
    return out


def resolve_rare_inject_append(
    ginc_params: Optional[Dict[str, Any]] = None,
) -> bool:
    """If True, rare inject grows K (append) instead of replacing trailing slots."""
    g = ginc_params or {}
    raw = g.get("pbwt_rare_inject_append")
    if raw is None or raw == "":
        raw = os.environ.get("GINC_PBWT_RARE_INJECT_APPEND", "0")
    if isinstance(raw, str):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return bool(raw)


def resolve_rare_inject_slots(
    k: int,
    ginc_params: Optional[Dict[str, Any]] = None,
) -> int:
    """How many TopK slots for rare-ALT carriers (0 = off).

    Replace mode: clamped to ``K-1``. Append mode: not clamped by K (grows panel).
    Product default: inject **on** (``GINC_PBWT_RARE_INJECT=1``) when unset —
    lean rare cover without LOCAL_UNION. Export ``0`` to disable.
    """
    g = ginc_params or {}
    raw = g.get("pbwt_rare_inject")
    if raw is None or raw == "":
        raw = os.environ.get("GINC_PBWT_RARE_INJECT", "1")
    if isinstance(raw, str):
        on = raw.strip().lower() in ("1", "true", "yes", "on")
    else:
        on = bool(raw)
    if not on:
        return 0
    slots = g.get("pbwt_rare_inject_slots")
    if slots is None or slots == "":
        slots = _env_int("GINC_PBWT_RARE_INJECT_SLOTS", None)
    if slots is None:
        # Fraction of K via ginc_params / env, else ~1/8 of K (at least 1).
        frac = g.get("pbwt_rare_inject_frac")
        if frac is None or frac == "":
            frac = _env_float("GINC_PBWT_RARE_INJECT_FRAC", 0.125)
        slots = max(1, int(round(float(k) * float(frac or 0.0))))
    n = max(0, int(slots))
    if resolve_rare_inject_append(g):
        return n
    return max(0, min(n, max(0, int(k) - 1)))


def resolve_ibd_augment_slots(
    k: int,
    ginc_params: Optional[Dict[str, Any]] = None,
) -> int:
    """Slots for best chip-IBD panel haps (global match), 0 = off."""
    g = ginc_params or {}
    slots = g.get("pbwt_ibd_augment_slots")
    if slots is None or slots == "":
        slots = _env_int("GINC_PBWT_IBD_AUGMENT_SLOTS", None)
    if slots is None:
        frac = g.get("pbwt_ibd_augment_frac")
        if frac is None or frac == "":
            frac = _env_float("GINC_PBWT_IBD_AUGMENT_FRAC", 0.0)
        if float(frac or 0.0) <= 0.0:
            return 0
        slots = max(1, int(round(float(k) * float(frac))))
    return max(0, min(int(slots), max(0, int(k) - 1)))


def inject_chip_ibd_haps_into_topk(
    topk: torch.Tensor,
    ref_block: torch.Tensor,
    query: torch.Tensor,
    chip_mask: torch.Tensor,
    n_slots: int,
    ginc_params: Optional[Dict[str, Any]] = None,
    reserved_tail: int = 0,
) -> torch.Tensor:
    """Replace PBWT slots with best full-panel chip-IBD haplotypes.

    Writes into indices ``[K - reserved_tail - n_slots, K - reserved_tail)`` so
    rare-carrier inject can keep the trailing ``reserved_tail`` slots.
    Chip agree may be MAF-weighted via ``GINC_PBWT_IBD_AUGMENT_MAF_POW``.
    """
    slots = int(n_slots)
    if slots <= 0:
        return topk
    T, K = int(topk.shape[0]), int(topk.shape[1])
    H, L = int(ref_block.shape[0]), int(ref_block.shape[1])
    if K < 2 or H < 1 or L < 1:
        return topk
    reserved = max(0, min(int(reserved_tail), K - 1))
    slots = min(slots, max(0, K - 1 - reserved))
    if slots <= 0:
        return topk
    g = ginc_params or {}
    maf_pow = g.get("pbwt_ibd_augment_maf_pow")
    if maf_pow is None or maf_pow == "":
        maf_pow = _env_float("GINC_PBWT_IBD_AUGMENT_MAF_POW", 0.0)
    maf_pow_f = float(maf_pow if maf_pow is not None else 0.0)

    q01 = (query >= 0.5).to(dtype=torch.float32)
    m01 = (chip_mask > 0.5).to(dtype=torch.float32)
    if tuple(q01.shape) != (T, L) or tuple(m01.shape) != (T, L):
        return topk
    ref01 = (ref_block >= 0.5).to(dtype=torch.float32)
    w = m01
    if maf_pow_f > 0.0:
        af = ref_block.float().mean(dim=0)
        maf = torch.minimum(af, 1.0 - af).clamp_min(1e-6)
        w = m01 * (maf ** (-maf_pow_f)).unsqueeze(0)
    match = ref01.unsqueeze(0) * q01.unsqueeze(1) + (1.0 - ref01.unsqueeze(0)) * (
        1.0 - q01.unsqueeze(1)
    )
    agree = (match * w.unsqueeze(1)).sum(dim=-1)  # (T, H)

    out = topk.clone()
    agree_cpu = agree.detach().cpu()
    for t in range(T):
        have = {int(x) for x in out[t].tolist()}
        scores = agree_cpu[t]
        # Top candidates by agree; skip already present.
        order = torch.argsort(scores, descending=True).tolist()
        picked: list[int] = []
        for h in order:
            hi = int(h)
            if hi in have:
                continue
            picked.append(hi)
            have.add(hi)
            if len(picked) >= slots:
                break
        base = K - reserved - len(picked)
        for i, hi in enumerate(picked):
            out[t, base + i] = hi
    return out


def _inject_knobs(ginc_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Env / ginc_params for rare-carrier inject (no product hardcodes)."""
    g = ginc_params or {}
    max_sites = g.get("pbwt_rare_inject_max_sites")
    if max_sites is None or max_sites == "":
        max_sites = _env_int("GINC_PBWT_RARE_INJECT_MAX_SITES", 256)
    maf_pow = g.get("pbwt_rare_inject_maf_pow")
    if maf_pow is None or maf_pow == "":
        maf_pow = _env_float("GINC_PBWT_RARE_INJECT_MAF_POW", 1.0)
    ibd_raw = g.get("pbwt_rare_inject_ibd")
    if ibd_raw is None or ibd_raw == "":
        ibd_raw = os.environ.get("GINC_PBWT_RARE_INJECT_IBD", "1")
    if isinstance(ibd_raw, str):
        ibd = ibd_raw.strip().lower() in ("1", "true", "yes", "on")
    else:
        ibd = bool(ibd_raw)
    radius = g.get("pbwt_rare_inject_ibd_radius")
    if radius is None or radius == "":
        radius = _env_float("GINC_PBWT_RARE_INJECT_IBD_RADIUS", 64.0)
    ibd_scale = g.get("pbwt_rare_inject_ibd_scale")
    if ibd_scale is None or ibd_scale == "":
        ibd_scale = _env_float("GINC_PBWT_RARE_INJECT_IBD_SCALE", 1.0)
    mode = g.get("pbwt_rare_inject_mode")
    if mode is None or mode == "":
        mode = os.environ.get("GINC_PBWT_RARE_INJECT_MODE", "setcover")
    mode_s = str(mode).strip().lower()
    if mode_s in ("site", "site_ibd", "per_site", "ibd_site"):
        mode_s = "site_ibd"
    else:
        mode_s = "setcover"
    return {
        "max_sites": None if max_sites is None else int(max_sites),
        "maf_pow": float(maf_pow if maf_pow is not None else 1.0),
        "ibd": bool(ibd),
        "ibd_radius": int(float(radius if radius is not None else 64.0)),
        "ibd_scale": float(ibd_scale if ibd_scale is not None else 1.0),
        "mode": mode_s,
    }


def inject_rare_carriers_into_topk(
    topk: torch.Tensor,
    ref_block: torch.Tensor,
    maf_max: float,
    n_slots: int,
    query: Optional[torch.Tensor] = None,
    chip_mask: Optional[torch.Tensor] = None,
    ginc_params: Optional[Dict[str, Any]] = None,
    append: Optional[bool] = None,
) -> torch.Tensor:
    """Inject panel minor carriers for uncovered rare sites into TopK.

    Default: replace trailing TopK slots. With ``append`` / env
    ``GINC_PBWT_RARE_INJECT_APPEND=1``: keep all PBWT slots and grow K.

    Modes (GINC_PBWT_RARE_INJECT_MODE):
      * setcover — greedy max newly covered rare sites (optional IBD x gain)
      * site_ibd — per ultra-rare site, inject best chip-IBD carrier
    """
    slots = int(n_slots)
    if slots <= 0:
        return topk
    H, L = int(ref_block.shape[0]), int(ref_block.shape[1])
    T, K = int(topk.shape[0]), int(topk.shape[1])
    if K < 1 or H < 1 or L < 1:
        return topk
    if append is None:
        append = resolve_rare_inject_append(ginc_params)
    if not append:
        if K < 2:
            return topk
        slots = min(slots, K - 1)
    else:
        slots = min(slots, max(0, H - 1))
    knobs = _inject_knobs(ginc_params)
    af = ref_block.float().mean(dim=0)
    maf = torch.minimum(af, 1.0 - af)
    rare = maf <= float(maf_max)
    if not bool(rare.any().item()):
        return topk
    minor_is_one = af <= 0.5
    rare_j = rare.nonzero(as_tuple=False).view(-1)
    if rare_j.numel() == 0:
        return topk
    # Prefer currently uncovered rares for the max_sites budget (ultra-first
    # alone burns slots on sites storeRare already covered in the TopK prefix).
    cols_all = ref_block[:, rare_j]
    want_all = minor_is_one[rare_j].to(dtype=torch.long)
    gathered_all = cols_all[topk]
    covered_frac = torch.where(
        want_all.view(1, 1, -1) > 0,
        gathered_all >= 0.5,
        gathered_all < 0.5,
    ).any(dim=1).float().mean(dim=0)
    # Lex: uncovered first, then lower MAF.
    order = torch.argsort(
        covered_frac * 1e3 + maf[rare_j], stable=True
    )
    rare_j = rare_j[order]
    max_sites = knobs["max_sites"]
    if max_sites is not None and int(max_sites) > 0:
        rare_j = rare_j[: int(max_sites)]
    if rare_j.numel() == 0:
        return topk

    cols = ref_block[:, rare_j]
    want = minor_is_one[rare_j].to(dtype=torch.long)
    carry_mat = torch.where(want.unsqueeze(0) > 0, cols >= 0.5, cols < 0.5)
    maf_pow = max(0.0, float(knobs["maf_pow"]))
    site_w = (maf[rare_j].clamp_min(1e-6) ** (-maf_pow)).to(dtype=torch.float32)

    gathered = cols[topk]
    want_b = want.view(1, 1, -1)
    covered0 = torch.where(want_b > 0, gathered >= 0.5, gathered < 0.5).any(dim=1)

    need_agree = query is not None and chip_mask is not None and (
        knobs["mode"] == "site_ibd"
        or (bool(knobs["ibd"]) and float(knobs["ibd_scale"]) > 0.0)
    )
    agree_full = None
    agree_per_site = None
    ibd_radius = int(knobs["ibd_radius"])
    if need_agree:
        q01 = (query >= 0.5).to(dtype=torch.float32)
        m01 = (chip_mask > 0.5).to(dtype=torch.float32)
        if tuple(q01.shape) == (T, L) and tuple(m01.shape) == (T, L):
            # Batch over H — full (T,H,L) match OOMs on hotspot windows (~15GB).
            ref01 = (ref_block >= 0.5).to(dtype=torch.float32)
            agree_full = torch.zeros(T, H, device=ref_block.device, dtype=torch.float32)
            # Restrict chip IBD to neighborhoods of rare sites when radius > 0.
            site_keep = torch.ones(L, device=ref_block.device, dtype=torch.bool)
            if ibd_radius > 0 and rare_j.numel() > 0:
                mark = torch.zeros(L, device=ref_block.device, dtype=torch.int32)
                mark[rare_j] = 1
                csum = mark.cumsum(0)
                idx = torch.arange(L, device=ref_block.device)
                hi = (idx + ibd_radius).clamp(max=L - 1)
                lo = idx - ibd_radius - 1
                c_hi = csum[hi]
                c_lo = torch.where(
                    lo >= 0, csum[lo.clamp(min=0)], torch.zeros_like(c_hi)
                )
                site_keep = (c_hi - c_lo) > 0
            chip_any = (m01 > 0.5).any(dim=0) & site_keep
            from pbwt import chip_agree_scores

            if bool(chip_any.any().item()):
                cj = chip_any.nonzero(as_tuple=False).view(-1)
                denom = m01[:, cj].sum(dim=-1).clamp_min(1.0).unsqueeze(1)
                agree_full = chip_agree_scores(ref01, q01, m01, col_idx=cj)
            else:
                denom = m01.sum(dim=-1).clamp_min(1.0).unsqueeze(1)
                agree_full = chip_agree_scores(ref01, q01, m01)
            agree_full = agree_full / denom

            if knobs["mode"] == "site_ibd" and ibd_radius > 0:
                n_r = int(rare_j.numel())
                agree_per_site = torch.zeros(
                    T, H, n_r, device=ref_block.device, dtype=torch.float32
                )
                for si, jv in enumerate(rare_j.tolist()):
                    j = int(jv)
                    lo = max(0, j - ibd_radius)
                    hi = min(L, j + ibd_radius + 1)
                    den_w = m01[:, lo:hi].sum(dim=-1).clamp_min(1.0).unsqueeze(1)
                    cols = torch.arange(lo, hi, device=ref_block.device)
                    agree_per_site[:, :, si] = (
                        chip_agree_scores(ref01, q01, m01, col_idx=cols) / den_w
                    )

    out = topk.clone()
    carry_cpu = carry_mat.detach().cpu()
    covered_cpu = covered0.detach().cpu()
    agree_cpu = None if agree_full is None else agree_full.detach().cpu()
    agree_site_cpu = (
        None if agree_per_site is None else agree_per_site.detach().cpu()
    )
    ibd_scale = float(knobs["ibd_scale"])

    def _apply_inject(t: int, inject: list[int]) -> None:
        nonlocal out
        if append:
            base = out[t, :K].clone()
            ids = list(inject)
            pad_id = int(base[0].item())
            while len(ids) < slots:
                ids.append(pad_id)
            extra = torch.tensor(
                ids[:slots], device=out.device, dtype=out.dtype
            )
            if out.shape[1] == K:
                grown = out.new_empty(T, K + slots)
                grown[:, :K] = out
                for j in range(slots):
                    grown[:, K + j] = out[:, 0]
                out = grown
            out[t, :K] = base
            out[t, K:] = extra
            return
        if not inject:
            return
        for i, c in enumerate(inject):
            out[t, K - 1 - i] = c

    if knobs["mode"] == "site_ibd" and (
        agree_site_cpu is not None or agree_cpu is not None
    ):
        for t in range(T):
            have = {int(x) for x in out[t, :K].tolist()}
            cov = covered_cpu[t].clone()
            inject: list[int] = []
            for si in range(int(cov.numel())):
                if len(inject) >= slots:
                    break
                if bool(cov[si].item()):
                    continue
                carriers = carry_cpu[:, si].nonzero(as_tuple=False).view(-1).tolist()
                best_h = -1
                best_agree = -1.0
                for h in carriers:
                    hi = int(h)
                    if hi in have or hi in inject:
                        continue
                    if agree_site_cpu is not None:
                        a = float(agree_site_cpu[t, hi, si].item())
                    else:
                        a = float(agree_cpu[t, hi].item())
                    if a > best_agree:
                        best_agree = a
                        best_h = hi
                if best_h < 0:
                    continue
                inject.append(best_h)
                have.add(best_h)
                cov = cov | carry_cpu[best_h]
            _apply_inject(t, inject)
        return out

    # Greedy set-cover on GPU: all targets in one (T,H) GEMM per slot
    # (same gain × IBD as the per-target loop; argmax tie = lowest hap id).
    carry_f = carry_mat.to(device=out.device, dtype=torch.float32)
    cov = covered0.to(device=out.device, dtype=torch.bool)
    w_r = site_w.to(device=out.device, dtype=torch.float32)
    agree_th = None
    if agree_full is not None and bool(knobs["ibd"]):
        agree_th = agree_full.to(device=out.device, dtype=torch.float32)
    blocked = torch.zeros(T, H, dtype=torch.bool, device=out.device)
    safe_ids = out[:, :K].clamp(0, H - 1)
    blocked.scatter_(1, safe_ids, True)
    picked = out.new_zeros(T, slots)
    n_got = torch.zeros(T, dtype=torch.long, device=out.device)
    alive = torch.ones(T, dtype=torch.bool, device=out.device)
    t_ix = torch.arange(T, device=out.device)
    for _ in range(slots):
        if not bool(alive.any().item()):
            break
        need = ~cov
        if not bool(need.any().item()):
            break
        nw = need.to(dtype=torch.float32) * w_r.unsqueeze(0)
        gain = nw.matmul(carry_f.transpose(0, 1))
        if agree_th is not None:
            gain = gain * (1.0 + ibd_scale * agree_th)
        gain = gain.masked_fill(blocked, -1.0)
        best = gain.argmax(dim=1)
        best_s = gain.gather(1, best.unsqueeze(1)).squeeze(1)
        ok = alive & (best_s > 0)
        if not bool(ok.any().item()):
            break
        picked[t_ix[ok], n_got[ok]] = best[ok]
        n_got[ok] += 1
        add = carry_f[best] > 0.5
        cov = cov | (add & ok.unsqueeze(1))
        blocked[t_ix[ok], best[ok]] = True
        alive = ok
    for s in range(slots):
        use = n_got > s
        if not bool(use.any().item()):
            break
        out[t_ix[use], K - 1 - s] = picked[t_ix[use], s]
    return out


def resolve_local_union_on(ginc_params: Optional[Dict[str, Any]] = None) -> bool:
    """Ideal product default off (lean rare cover = inject + rare slots).

    Opt-in ``GINC_PBWT_LOCAL_UNION=1`` for IMPUTE5/SHAPEIT5 local IBS + storeRare.
    """
    g = ginc_params or {}
    raw = g.get("pbwt_local_union")
    if raw is None or raw == "":
        raw = os.environ.get("GINC_PBWT_LOCAL_UNION", "0")
    if isinstance(raw, str):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return bool(raw)


def resolve_local_union_params(
    ginc_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """IMPUTE5/SHAPEIT5 local-PBWT union knobs — all from env / ginc_params."""
    g = ginc_params or {}
    local_l = g.get("pbwt_union_l")
    if local_l is None or local_l == "":
        # Ideal: thin chip L so storeRare depth fits leftover (shell UNION_L=8).
        if resolve_local_union_on(g):
            local_l = _env_int("GINC_PBWT_UNION_L", 8)
        else:
            local_l = _env_int("GINC_PBWT_UNION_L", None)
    modulo_cm = g.get("pbwt_union_modulo_cm")
    if modulo_cm is None or modulo_cm == "":
        modulo_cm = _env_float("GINC_PBWT_UNION_MODULO_CM", None)
    modulo_sites = g.get("pbwt_union_modulo_sites")
    if modulo_sites is None or modulo_sites == "":
        modulo_sites = _env_int("GINC_PBWT_UNION_MODULO_SITES", None)
    window = g.get("pbwt_union_window_sites")
    if window is None or window == "":
        window = _env_int("GINC_PBWT_UNION_WINDOW_SITES", None)
    if window is None:
        window = g.get("pbwt_rare_inject_ibd_radius")
        if window is None or window == "":
            window = _env_int("GINC_PBWT_RARE_INJECT_IBD_RADIUS", None)
    k_max = g.get("pbwt_union_k_max")
    if k_max is None or k_max == "":
        k_max = _env_int("GINC_PBWT_UNION_K_MAX", None)
    if k_max is None:
        k_max = g.get("pbwt_k_max")
    if k_max is None or k_max == "":
        # Align with Ideal job_submit leftover budget when env unset.
        k_max = _env_int("GINC_PBWT_K_MAX", 768 if resolve_local_union_on(g) else None)
    rare_depth = g.get("pbwt_rare_depth")
    if rare_depth is None or rare_depth == "":
        # Ideal pairs depth with local-union; dump-only needs explicit env/params.
        if resolve_local_union_on(g):
            rare_depth = _env_int("GINC_PBWT_RARE_DEPTH", 16)
        else:
            rare_depth = _env_int("GINC_PBWT_RARE_DEPTH", 0)
    rare_rank_budget = g.get("pbwt_rare_rank_budget")
    if rare_rank_budget is None or rare_rank_budget == "":
        # Ideal: thin rank hope so leftover funds more rare *sites* (MHC).
        if resolve_local_union_on(g):
            # Thin rank hope → more rare *sites* under k_max (MHC / low-LD).
            # Alliance rare_sites≈10 was depth-as-hope (n_ibs//16); 2 → ~n_ibs//2.
            rare_rank_budget = _env_int("GINC_PBWT_RARE_RANK_BUDGET", 2)
        else:
            rare_rank_budget = _env_int("GINC_PBWT_RARE_RANK_BUDGET", None)
    site_cap = g.get("pbwt_union_site_cap")
    if site_cap is None or site_cap == "":
        site_cap = _env_int("GINC_PBWT_UNION_SITE_CAP", None)
    return {
        "local_l": 0 if local_l is None else max(0, int(local_l)),
        "modulo_cm": None if modulo_cm is None else float(modulo_cm),
        "modulo_sites": None if modulo_sites is None else max(1, int(modulo_sites)),
        "window_sites": 0 if window is None else max(0, int(float(window))),
        "k_max": None if k_max is None else max(1, int(k_max)),
        "rare_depth": 0 if rare_depth is None else max(0, int(rare_depth)),
        "rare_rank_budget": (
            None
            if rare_rank_budget is None
            else max(1, int(rare_rank_budget))
        ),
        "site_cap": None if site_cap is None else max(1, int(site_cap)),
    }


def local_union_selection_sites(
    n_loci: int,
    chip_col: Optional[torch.Tensor],
    delta_cm: Optional[torch.Tensor],
    modulo_cm: Optional[float],
    modulo_sites: Optional[int],
    window_sites: int,
) -> list:
    """Sparse chip sites (IMPUTE5 / SHAPEIT5 storeCommon grouping)."""
    n = int(n_loci)
    if n < 1:
        return []
    if chip_col is not None and int(chip_col.numel()) == n:
        chip_j = (chip_col > 0.5).nonzero(as_tuple=False).view(-1)
        if chip_j.numel() == 0:
            chip_j = torch.arange(n, device=chip_col.device)
    else:
        chip_j = torch.arange(n)
    js = [int(x) for x in chip_j.tolist()]
    if not js:
        return []
    if (
        modulo_cm is not None
        and float(modulo_cm) > 0.0
        and delta_cm is not None
        and int(delta_cm.numel()) >= max(0, n - 1)
        and n > 1
    ):
        dlt = delta_cm.to(dtype=torch.float32).view(-1)[: n - 1].clamp_min(0.0)
        cm = torch.zeros(n, dtype=torch.float32)
        cm[1:] = torch.cumsum(dlt.cpu(), dim=0)
        picked = {}
        for j in js:
            g = int(float(cm[j].item()) / float(modulo_cm))
            if g not in picked:
                picked[g] = j
        out = [picked[g] for g in sorted(picked)]
        if js[-1] not in out:
            out.append(js[-1])
        return out
    step = modulo_sites
    if step is None or int(step) < 1:
        # window_sites is the IBS radius, not a chip stride (IMPUTE5 unions
        # every typed group). Stride only when modulo_sites / modulo_cm is set.
        step = 1
    picked = js[:: int(step)]
    # Always keep the last chip site so a right-hand IBS cluster is not dropped
    # when the stride skips the window tail (IMPUTE5 unions every group).
    if js[-1] not in picked:
        picked.append(js[-1])
    return picked


def uniform_keep_sites(sites: Sequence[int], n_keep: int) -> list:
    """Keep first/last and evenly spaced sites (no left-to-right starve)."""
    js = [int(j) for j in sites]
    if not js:
        return []
    cap = max(1, int(n_keep))
    if len(js) <= cap:
        return js
    if cap == 1:
        return [js[-1]]
    denom = cap - 1
    picked = []
    seen = set()
    for i in range(cap):
        idx = int(round(i * (len(js) - 1) / float(denom)))
        j = js[idx]
        if j not in seen:
            seen.add(j)
            picked.append(j)
    if js[0] not in seen:
        picked.insert(0, js[0])
    if js[-1] not in seen:
        picked.append(js[-1])
    return picked


def uniform_keep_coords(sites: Sequence[int], n_keep: int) -> list:
    """Keep first/last and sites evenly spaced in coordinate (not list rank).

    Rare sites cluster; list-index keep still piles on the dense end and
    drops isolated mid-chr / MHC rares.
    """
    js = sorted(set(int(j) for j in sites))
    if not js:
        return []
    cap = max(1, int(n_keep))
    if len(js) <= cap:
        return js
    if cap == 1:
        return [js[-1]]
    lo, hi = js[0], js[-1]
    span = float(hi - lo)
    picked = []
    seen = set()
    for i in range(cap):
        target = lo + int(round(i * span / float(cap - 1)))
        j = min(js, key=lambda x: (abs(x - target), x))
        if j not in seen:
            seen.add(j)
            picked.append(j)
    if js[0] not in seen:
        picked.insert(0, js[0])
        seen.add(js[0])
    if js[-1] not in seen:
        picked.append(js[-1])
        seen.add(js[-1])
    while len(picked) < cap:
        rem = [j for j in js if j not in seen]
        if not rem:
            break
        best = max(rem, key=lambda x: min(abs(x - p) for p in picked))
        seen.add(best)
        picked.append(best)
    return sorted(picked)


def resolve_storerare_leftover_frac(
    ginc_params: Optional[Dict[str, Any]] = None,
) -> float:
    """Fraction of leftover hap slots reserved for storeRare dump.

    Env ``GINC_PBWT_STORERARE_LEFTOVER_FRAC`` (default 0.5 = legacy half).
    Ideal uses a lower share so rare-IBS / chip-union get more under ``k_max``.
    Always at least first+last dump bookends when leftover≥2.
    """
    g = ginc_params or {}
    raw = g.get("pbwt_storerare_leftover_frac")
    if raw is None or raw == "":
        raw = os.environ.get("GINC_PBWT_STORERARE_LEFTOVER_FRAC", "")
    if raw is None or str(raw).strip() == "":
        # Align Ideal shell dump_frac=0.25 when local-union is on.
        return 0.25 if resolve_local_union_on(g) else 0.5
    try:
        frac = float(raw)
    except (TypeError, ValueError):
        return 0.25 if resolve_local_union_on(g) else 0.5
    return min(max(float(frac), 0.0), 1.0)


def leftover_union_slots(global_k: int, knobs: Dict[str, Any]) -> Optional[int]:
    """``k_max - K`` extras (None = uncapped; 0 = no union extras)."""
    k_max = knobs.get("k_max")
    if k_max is None:
        return None
    return max(0, int(k_max) - max(0, int(global_k)))


def split_leftover_for_storerare(
    leftover: int,
    n_dump: int,
    has_other: bool,
    ginc_params: Optional[Dict[str, Any]] = None,
) -> int:
    """Dump slots from leftover so chip-union rank-0 cannot evict storeRare.

    ``leftover==1`` keeps the dump (cap=1 last carrier). ``leftover>=2``
    keeps at least first+last dump ids; share is
    ``GINC_PBWT_STORERARE_LEFTOVER_FRAC`` of leftover (default 0.5).
    Remaining extras stay with chip/IBS union.
    """
    leftover = max(0, int(leftover))
    n_dump = max(0, int(n_dump))
    if leftover < 1 or n_dump < 1:
        return 0
    if not has_other:
        return min(n_dump, leftover)
    min_dump = 2 if leftover >= 2 and n_dump >= 2 else 1
    frac = resolve_storerare_leftover_frac(ginc_params)
    n_dump_keep = int(round(float(leftover) * float(frac)))
    if n_dump_keep < min_dump:
        n_dump_keep = min(min_dump, leftover)
    return min(n_dump, n_dump_keep)


def resolve_union_ibs_frac(
    ginc_params: Optional[Dict[str, Any]] = None,
) -> float:
    """Fraction of (leftover − dump) for rare-IBS vs chip-union.

    Env ``GINC_PBWT_UNION_IBS_FRAC`` (default 0.5 = equal split). Ideal uses
    a higher share so typed rare windows beat generic chip sites under ``k_max``.
    """
    g = ginc_params or {}
    raw = g.get("pbwt_union_ibs_frac")
    if raw is None or raw == "":
        raw = os.environ.get("GINC_PBWT_UNION_IBS_FRAC", "")
    if raw is None or str(raw).strip() == "":
        # Align Ideal shell ibs_frac=0.75 when local-union is on.
        return 0.75 if resolve_local_union_on(g) else 0.5
    try:
        frac = float(raw)
    except (TypeError, ValueError):
        return 0.75 if resolve_local_union_on(g) else 0.5
    return min(max(float(frac), 0.0), 1.0)


def resolve_ld_merge_k_max(
    ginc_params: Optional[Dict[str, Any]] = None,
    *,
    n_blocks: int = 1,
    union_k_cap: Optional[int] = None,
) -> Optional[int]:
    """K cap when merging per-LD-block TopK IDs for soft Prefer-DS.

    Env ``GINC_PBWT_LD_MERGE_K_MAX`` / ``pbwt_ld_merge_k_max``. When unset:
    single block → ``union_k_cap``; multi-block + local-union → Ideal default
    1024 so rare-IBS packed per genetic LD window is not reclaimed to the
    per-block leftover cap (768). Export 2048 only with enough host RAM.
    ``None`` → merge uses union/legacy cap.
    """
    g = ginc_params or {}
    raw = g.get("pbwt_ld_merge_k_max")
    if raw is None or raw == "":
        raw = os.environ.get("GINC_PBWT_LD_MERGE_K_MAX", "")
    if raw is not None and str(raw).strip() != "":
        try:
            v = int(float(raw))
        except (TypeError, ValueError):
            v = 0
        if v <= 0:
            return None
        return max(1, v)
    uk = None if union_k_cap is None else max(1, int(union_k_cap))
    if int(n_blocks) <= 1:
        return uk
    if resolve_local_union_on(g):
        # Soft Prefer-DS across genetic LD splits (Ideal shell default 1024;
        # 2048 packed rare better but OOM'd Alliance --mem=128G ×4 workers).
        ideal = 1024
        return ideal if uk is None else max(uk, ideal)
    return uk


def resolve_ld_merge_primary_cap(
    ginc_params: Optional[Dict[str, Any]] = None,
    *,
    k_cap: int,
    n_blocks: int,
) -> Optional[int]:
    """Max LD-block rank-0 IDs before rare/union tails in Prefer-DS merge.

    Fairwin with thr=0.5 produced ~171 blocks; admitting every block's
    primary flooded K_merge with chip-agree majors → cover↑ but soft rare
    R²↓ (γ dilution). Env:

    - ``GINC_PBWT_LD_MERGE_PRIMARY_CAP`` — absolute cap
    - ``GINC_PBWT_LD_MERGE_PRIMARY_FRAC`` — fraction of ``k_cap``

    Unset + multi-block: Ideal frac 0.25. ``None`` → one primary per block
    (legacy). Single-block → ``None``.
    """
    if int(n_blocks) <= 1:
        return None
    g = ginc_params or {}
    raw_cap = g.get("pbwt_ld_merge_primary_cap")
    if raw_cap is None or raw_cap == "":
        raw_cap = os.environ.get("GINC_PBWT_LD_MERGE_PRIMARY_CAP", "")
    if raw_cap is not None and str(raw_cap).strip() != "":
        try:
            v = int(float(raw_cap))
        except (TypeError, ValueError):
            v = 0
        if v <= 0:
            return None
        return max(1, min(int(v), int(k_cap), int(n_blocks)))
    raw_frac = g.get("pbwt_ld_merge_primary_frac")
    if raw_frac is None or raw_frac == "":
        raw_frac = os.environ.get("GINC_PBWT_LD_MERGE_PRIMARY_FRAC", "")
    if raw_frac is None or str(raw_frac).strip() == "":
        # Ideal: many genetic LD windows (fairwin ~171) each contributed a
        # rank-0 primary before storeRare tails — frac×K_merge alone is a
        # no-op when n_blocks ≤ 0.25×K (171 < 256). Soft-cap primaries so
        # Prefer-DS keeps room for rare/union tails.
        return max(1, min(int(n_blocks), max(32, int(k_cap) // 16)))
    else:
        try:
            frac = float(raw_frac)
        except (TypeError, ValueError):
            return max(1, min(int(n_blocks), max(32, int(k_cap) // 16)))
    if frac < 0:
        return None
    frac = min(max(float(frac), 0.0), 1.0)
    return max(1, min(int(round(int(k_cap) * frac)), int(k_cap), int(n_blocks)))


def resolve_ld_merge_rerank_on(
    ginc_params: Optional[Dict[str, Any]] = None,
    *,
    n_blocks: int = 1,
) -> bool:
    """Post-merge chip-IBS re-rank of LD-merged TopK (soft Prefer-DS dilution).

    Env ``GINC_PBWT_LD_MERGE_RERANK``. Unset → Ideal off (fairwin RERANK=1
    hurt ultra vs mono/pri64). Multi-block required when enabled.
    """
    if int(n_blocks) <= 1:
        return False
    g = ginc_params or {}
    raw = g.get("pbwt_ld_merge_rerank")
    if raw is None or raw == "":
        raw = os.environ.get("GINC_PBWT_LD_MERGE_RERANK", "0")
    if isinstance(raw, str):
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(raw)


def resolve_ld_merge_core_k(
    ginc_params: Optional[Dict[str, Any]] = None,
    *,
    k_cap: int,
) -> int:
    """Chip-IBS core size after rare-carrier keep (``GINC_PBWT_LD_MERGE_CORE_K``).

    Unset → ``CORE_FRAC`` × k_cap; Ideal frac unset → 256 capped by k_cap.
    """
    g = ginc_params or {}
    raw = g.get("pbwt_ld_merge_core_k")
    if raw is None or raw == "":
        raw = os.environ.get("GINC_PBWT_LD_MERGE_CORE_K", "")
    if raw is not None and str(raw).strip() != "":
        try:
            v = int(float(raw))
        except (TypeError, ValueError):
            v = 0
        if v > 0:
            return max(1, min(int(v), int(k_cap)))
    raw_frac = g.get("pbwt_ld_merge_core_frac")
    if raw_frac is None or raw_frac == "":
        raw_frac = os.environ.get("GINC_PBWT_LD_MERGE_CORE_FRAC", "")
    if raw_frac is not None and str(raw_frac).strip() != "":
        try:
            frac = float(raw_frac)
        except (TypeError, ValueError):
            frac = 0.0
        if frac > 0:
            return max(1, min(int(round(int(k_cap) * frac)), int(k_cap)))
    # Ideal: mono-like Prefer-DS width under LD-merge packing budget.
    return max(1, min(256, int(k_cap)))


def resolve_ld_merge_rare_keep(
    ginc_params: Optional[Dict[str, Any]] = None,
) -> Optional[int]:
    """Cap uncovered-rare inject after chip-IBS core (``GINC_PBWT_LD_MERGE_RARE_KEEP``).

    Unset → Ideal 64. ``0`` → no rare inject (core only).
    """
    g = ginc_params or {}
    raw = g.get("pbwt_ld_merge_rare_keep")
    if raw is None or raw == "":
        raw = os.environ.get("GINC_PBWT_LD_MERGE_RARE_KEEP", "64")
    if raw is None or str(raw).strip() == "":
        return 64
    try:
        v = int(float(raw))
    except (TypeError, ValueError):
        return 64
    if v < 0:
        return 64
    return int(v)


def split_leftover_pair(
    leftover: int,
    want_first: bool,
    want_second: bool,
    ginc_params: Optional[Dict[str, Any]] = None,
    first_frac: Optional[float] = None,
) -> Tuple[int, int]:
    """Split leftover between two extra sources (first = rare-IBS when both)."""
    leftover = max(0, int(leftover))
    if leftover < 1:
        return 0, 0
    if want_first and want_second:
        if first_frac is None:
            first_frac = resolve_union_ibs_frac(ginc_params)
        first = int(round(float(leftover) * float(first_frac)))
        first = min(max(first, 0), leftover)
        if leftover >= 2:
            if first >= leftover:
                first = leftover - 1
            if first < 1:
                first = 1
        return first, leftover - first
    if want_first:
        return leftover, 0
    if want_second:
        return 0, leftover
    return 0, 0


def union_leftover_budget(
    leftover: Optional[int],
    want_dump: bool,
    want_ibs: bool,
    want_chip: bool,
    ginc_params: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """How many leftover slots dump / rare-IBS / chip-union may occupy.

    ``leftover is None``: uncapped (caller keeps all sites). ``leftover==1``:
    typed rare IBS first (per-target), else dump, else chip. ``leftover>=2``:
    dump keeps bookends (+ frac share); remainder splits IBS vs chip.
    """
    if leftover is None:
        return None, None, None
    leftover = max(0, int(leftover))
    if leftover < 1:
        return 0, 0, 0
    if leftover == 1:
        if want_ibs:
            return 0, 1, 0
        if want_dump:
            return 1, 0, 0
        if want_chip:
            return 0, 0, 1
        return 0, 0, 0
    n_dump = 0
    if want_dump:
        n_dump = split_leftover_for_storerare(
            leftover, leftover, want_ibs or want_chip, ginc_params=ginc_params
        )
    n_other = leftover - n_dump
    n_ibs, n_chip = split_leftover_pair(
        n_other, want_ibs, want_chip, ginc_params=ginc_params
    )
    return n_dump, n_ibs, n_chip


def union_site_keep_count(
    n_sites: int,
    global_k: int,
    knobs: Dict[str, Any],
) -> int:
    """How many local sites can contribute before ``k_max`` fills."""
    if n_sites < 1:
        return 0
    cap = knobs.get("site_cap")
    if cap is not None and int(cap) > 0:
        return min(int(n_sites), int(cap))
    k_max = knobs.get("k_max")
    if k_max is None:
        return int(n_sites)
    leftover = max(0, int(k_max) - max(0, int(global_k)))
    if leftover < 1:
        return 0
    return min(int(n_sites), leftover)


def interleave_union_extras(parts: Sequence[torch.Tensor]) -> torch.Tensor:
    """Rank-major cat: site0-Top1, site1-Top1, ... then Top2 (fair k_max)."""
    usable = [p for p in parts if p is not None and int(p.numel()) > 0 and p.dim() == 2]
    if not usable:
        raise ValueError("interleave_union_extras: empty parts")
    if len(usable) == 1:
        return usable[0]
    l_max = max(int(p.shape[1]) for p in usable)
    padded = []
    for p in usable:
        if int(p.shape[1]) == l_max:
            padded.append(p)
            continue
        if int(p.shape[1]) < 1:
            continue
        pad = p[:, -1:].expand(-1, l_max - int(p.shape[1]))
        padded.append(torch.cat([p, pad], dim=1))
    stacked = torch.stack(padded, dim=2)
    t, l_m, n_s = stacked.shape
    return stacked.reshape(t, l_m * n_s)


def merge_topk_append_unique(
    base: torch.Tensor,
    extra: torch.Tensor,
    k_max: Optional[int] = None,
    return_k_real: bool = False,
):
    """Append extra hap ids onto TopK; unique per target; optional K cap.

    Short rows are padded by repeating the last id so the tensor is rectangular.
    Those pads must not receive soft Prefer-DS γ — pass ``return_k_real=True``
    to also get per-target unique counts before pad.
    """
    if extra.numel() == 0 or int(extra.shape[1]) < 1:
        if return_k_real:
            t0 = int(base.shape[0])
            k0 = int(base.shape[1])
            return base, torch.full((t0,), k0, dtype=torch.long)
        return base
    t = int(base.shape[0])
    cap = None if k_max is None else max(1, int(k_max))
    # CPU Python unique is faster than GPU .item() loops on wide extras.
    b = base.detach().to(dtype=torch.int64).cpu()
    e = extra.detach().to(dtype=torch.int64).cpu()
    rows = []
    max_k = 0
    for i in range(t):
        seen = set()
        ids = []
        for src in (b[i].tolist(), e[i].tolist()):
            for vi in src:
                vi = int(vi)
                if vi in seen:
                    continue
                seen.add(vi)
                ids.append(vi)
                if cap is not None and len(ids) >= cap:
                    break
            if cap is not None and len(ids) >= cap:
                break
        if not ids:
            ids = [int(b[i, 0].item())]
        rows.append(ids)
        max_k = max(max_k, len(ids))
    out = torch.empty(t, max_k, dtype=base.dtype)
    k_real = torch.empty(t, dtype=torch.long)
    for i, ids in enumerate(rows):
        k_real[i] = len(ids)
        pad = ids[-1]
        if len(ids) < max_k:
            ids = ids + [pad] * (max_k - len(ids))
        out[i] = torch.tensor(ids, dtype=base.dtype)
    out = out.to(device=base.device)
    if return_k_real:
        return out, k_real
    return out


def split_union_suffix(
    topk: torch.Tensor,
    global_k: int,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Split global TopK prefix from union-appended ids.

    Inject / IBD replace write the trailing slots of *current* K. After local
    union those slots are the extras (IMPUTE5 storeCommon). Keep the suffix
    out of replace so rare cover is not evicted.
    """
    gk = max(1, int(global_k))
    if int(topk.shape[1]) <= gk:
        return topk, None
    return topk[:, :gk], topk[:, gk:]


def stitch_union_suffix(
    prefix: torch.Tensor,
    suffix: Optional[torch.Tensor],
    k_max: Optional[int] = None,
    return_k_real: bool = False,
):
    """Reattach union extras after inject; unique per target; optional K cap."""
    if suffix is None or int(suffix.numel()) == 0:
        if return_k_real:
            t0 = int(prefix.shape[0])
            k0 = int(prefix.shape[1])
            return prefix, torch.full((t0,), k0, dtype=torch.long)
        return prefix
    return merge_topk_append_unique(
        prefix, suffix, k_max=k_max, return_k_real=return_k_real
    )


def reserve_k_max_for_inject(
    k_max: Optional[int],
    inject_slots: int,
    global_k: int,
) -> Optional[int]:
    """Stitch/union cap leaving room for post-union append inject.

    Ideal LOCAL_UNION often fills ``K_max`` before inject; append+``[:, :K_max]``
    then drops the inject tail. Reserve up to ``inject_slots`` so set-cover
    carriers can land inside the final budget.
    """
    if k_max is None:
        return None
    cap = max(1, int(k_max))
    slots = max(0, int(inject_slots))
    if slots < 1:
        return cap
    gk = max(1, int(global_k))
    # Keep at least global_k (PBWT core); never reserve below that floor.
    room = max(0, cap - gk)
    reserve = min(slots, room)
    return max(gk, cap - reserve)


def cap_topk_prefer_tail(
    topk: torch.Tensor,
    k_pre: int,
    k_max: Optional[int],
) -> Tuple[torch.Tensor, int, int]:
    """Truncate TopK to ``k_max`` while keeping columns appended after ``k_pre``.

    Post-union rare inject appends carriers at the tail. A naive
    ``topk[:, :k_max]`` drops them when union already saturated the budget.
    Returns ``(capped, n_tail_kept, n_tail_dropped)``.
    """
    if k_max is None:
        return topk, 0, 0
    cap = max(1, int(k_max))
    k_now = int(topk.shape[1])
    if k_now <= cap:
        n_tail = max(0, k_now - max(0, int(k_pre)))
        return topk, n_tail, 0
    k_pre_i = max(0, min(int(k_pre), k_now))
    n_tail = max(0, k_now - k_pre_i)
    if n_tail < 1:
        return topk[:, :cap], 0, 0
    # Leave ≥1 head column when possible so chip-PBWT core is not emptied.
    n_keep_tail = min(n_tail, max(0, cap - 1))
    n_head = cap - n_keep_tail
    head = topk[:, :n_head]
    tail = topk[:, k_pre_i : k_pre_i + n_keep_tail]
    # Unique merge: shortened head + inject tail (inject cannot be prefix-dropped).
    out = merge_topk_append_unique(head, tail, k_max=cap)
    return out, int(n_keep_tail), int(n_tail - n_keep_tail)


def store_rare_local_l(rare_depth: int, n_ref: int) -> int:
    """SHAPEIT storeRare L at a rare site: 2×depth, not chip-union L.

    Empty ``GINC_PBWT_UNION_L`` makes chip L default to global K. Taking
    ``max(L_chip, 2×depth)`` then queried K neighbors per rare window so
    rank-2+ extras were common-chip noise, not local rare carriers.
    """
    depth = max(0, int(rare_depth))
    if depth < 1 or int(n_ref) < 1:
        return 0
    return max(1, min(int(n_ref), 2 * depth))


def rare_store_sites(
    ref_block: torch.Tensor,
    maf_max: float,
) -> list:
    """Panel rare sites with ≥1 minor carrier (Job C ultra-rare AF bins).

    Singleton carriers still enter dump / local IBS; PBWT neighbors around
    that carrier remain useful even when a second panel copy is absent.
    """
    if ref_block.dim() != 2:
        return []
    h, d = int(ref_block.shape[0]), int(ref_block.shape[1])
    if h < 2 or d < 1:
        return []
    af = ref_block.float().mean(dim=0)
    maf = torch.minimum(af, 1.0 - af)
    rare = maf <= float(maf_max)
    minor_is_one = af <= 0.5
    ref01 = ref_block >= 0.5
    n_min = torch.where(minor_is_one, ref01.sum(dim=0), (~ref01).sum(dim=0))
    keep = rare & (n_min >= 1)
    return [int(j) for j in keep.nonzero(as_tuple=False).view(-1).tolist()]


def unique_preserve_ids(ids: Sequence[int]) -> list:
    seen = set()
    out = []
    for raw in ids:
        i = int(raw)
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def rare_minor_carrier_ids(ref_block: torch.Tensor, site: int) -> list:
    """Hap ids carrying the panel minor at ``site`` (full-block AF)."""
    if ref_block.dim() != 2:
        return []
    j = int(site)
    if j < 0 or j >= int(ref_block.shape[1]):
        return []
    col = ref_block[:, j]
    af = float(col.float().mean().item())
    if af <= 0.5:
        hits = (col >= 0.5).nonzero(as_tuple=False).view(-1)
    else:
        hits = (col < 0.5).nonzero(as_tuple=False).view(-1)
    return [int(x) for x in hits.tolist()]


def storerare_site_spaced_ids(
    ref_block: torch.Tensor,
    rare_js: Sequence[int],
    n_keep: Optional[int],
    rare_depth: int,
    maf_max: float,
) -> Tuple[list, int]:
    """Dump carriers at genomically spaced rare sites (not scan-order haps).

    Scan-order ``store_rare_neighbor_ids`` fills unique ids from the left.
    ``uniform_keep_sites`` on that list still undersamples mid-chr / MHC
    rares. Space the *sites* first, then one minor carrier per site, then
    prefix neighbors into leftover slots.
    """
    if not rare_js:
        return [], 0
    if n_keep is not None and int(n_keep) < 1:
        return [], 0
    sites = list(rare_js)
    if n_keep is not None and int(n_keep) < len(sites):
        sites = uniform_keep_coords(sites, int(n_keep))
    cover = []
    for j in sites:
        cs = rare_minor_carrier_ids(ref_block, j)
        if cs:
            cover.append(cs[0])
    cover = unique_preserve_ids(cover)
    neigh = store_rare_neighbor_ids(
        ref_block,
        rare_depth,
        maf_max,
        window_sites=0,
        sites=sites,
    )
    ids = unique_preserve_ids(cover + neigh)
    n_all = len(ids)
    if n_keep is None:
        return ids, n_all
    keep = int(n_keep)
    if len(cover) >= keep:
        return uniform_keep_sites(cover, keep), n_all
    seen = set(cover)
    extra = [i for i in ids if i not in seen]
    return cover + extra[: keep - len(cover)], n_all


def _pbwt_prefix_order(ref_win: torch.Tensor) -> torch.Tensor:
    """Permutation after a 0-then-1 PBWT scan of the window (prefix at last col)."""
    h = int(ref_win.shape[0])
    a = torch.arange(h, device=ref_win.device)
    for d in range(int(ref_win.shape[1])):
        col = ref_win[a, d]
        z = torch.where(col < 0.5)[0]
        o = torch.where(col >= 0.5)[0]
        a = torch.cat([a[z], a[o]])
    return a


def store_rare_neighbor_ids(
    ref_block: torch.Tensor,
    rare_depth: int,
    maf_max: float,
    window_sites: int = 0,
    sites: Optional[Sequence[int]] = None,
) -> list:
    """SHAPEIT5 storeRare: carriers plus 2×depth prefix neighbors at rare sites.

    Neighbors are taken in the local PBWT order around each minor-allele
    carrier (not a query-vs-window TopK). Same extra ids apply to every target.
    ``sites`` restricts the dump (empty-chip rare windows); default = all
    ``rare_store_sites``.
    """
    depth = int(rare_depth)
    if depth < 1:
        return []
    if sites is None:
        sites = rare_store_sites(ref_block, maf_max)
    else:
        sites = [int(j) for j in sites]
    if not sites:
        return []
    h, ell = int(ref_block.shape[0]), int(ref_block.shape[1])
    af = ref_block.float().mean(dim=0)
    win = max(0, int(window_sites))
    seen = set()
    ids = []

    def _add_from_order(order: torch.Tensor, j: int) -> None:
        pos = torch.empty(h, dtype=torch.long, device=ref_block.device)
        pos[order] = torch.arange(h, device=ref_block.device)
        col = ref_block[:, int(j)]
        if float(af[int(j)].item()) <= 0.5:
            carriers = (col >= 0.5).nonzero(as_tuple=False).view(-1)
        else:
            carriers = (col < 0.5).nonzero(as_tuple=False).view(-1)
        for c in carriers.tolist():
            p = int(pos[int(c)].item())
            lo_i = max(0, p - depth)
            hi_i = min(h, p + depth + 1)
            for hid in order[lo_i:hi_i].tolist():
                hid = int(hid)
                if hid not in seen:
                    seen.add(hid)
                    ids.append(hid)

    if win <= 0:
        # One prefix scan (SHAPEIT5 storeRare at site j), not per-site rebuild.
        rare_set = set(int(j) for j in sites)
        a = torch.arange(h, device=ref_block.device)
        for d in range(ell):
            col = ref_block[a, d]
            z = torch.where(col < 0.5)[0]
            o = torch.where(col >= 0.5)[0]
            a = torch.cat([a[z], a[o]])
            if d in rare_set:
                _add_from_order(a, d)
        return ids
    for j in sites:
        lo = max(0, int(j) - win)
        hi = min(ell, int(j) + win + 1)
        if hi <= lo:
            continue
        _add_from_order(_pbwt_prefix_order(ref_block[:, lo:hi]), int(j))
    return ids


def span_has_typed_chip(
    chip_mask: Optional[torch.Tensor],
    lo: int,
    hi: int,
) -> bool:
    """True if the SNP span has at least one typed chip column.

    ``chip_agree`` on an empty span returns all-zero scores → arbitrary TopK.
    storeRare centers are WGS rare sites; a SNP-radius window can miss chip.
    """
    if chip_mask is None:
        return True
    if int(hi) <= int(lo):
        return False
    sl = chip_mask[:, int(lo) : int(hi)]
    return bool((sl > 0.5).any().item())


def union_local_pbwt_ids(
    topk: torch.Tensor,
    ref_block: torch.Tensor,
    target_block: torch.Tensor,
    chip_mask: Optional[torch.Tensor],
    ginc_params: Optional[Dict[str, Any]] = None,
    delta_cm: Optional[torch.Tensor] = None,
    rare_kw: Optional[Dict[str, Any]] = None,
    default_l: Optional[int] = None,
) -> torch.Tensor:
    """Union local PBWT Top-L (IMPUTE5 Fig 1) onto global TopK.

    Optional extra picks at rare sites (SHAPEIT5 storeRare / ``rare_depth``).
    """
    if not resolve_local_union_on(ginc_params) and int(
        resolve_local_union_params(ginc_params)["rare_depth"] or 0
    ) <= 0:
        return topk
    from pbwt import pbwt_query_batch_vectorized

    knobs = resolve_local_union_params(ginc_params)
    h, ell = int(ref_block.shape[0]), int(ref_block.shape[1])
    t = int(target_block.shape[0])
    if h < 2 or ell < 1 or t < 1:
        return topk
    chip_col = None
    if chip_mask is not None:
        chip_col = (chip_mask > 0.5).any(dim=0)
    sites = []
    if resolve_local_union_on(ginc_params):
        sites.extend(
            local_union_selection_sites(
                ell,
                chip_col,
                delta_cm,
                knobs["modulo_cm"],
                knobs["modulo_sites"],
                knobs["window_sites"],
            )
        )
    # unique, stable
    seen_s = set()
    uniq_sites = []
    for j in sites:
        if 0 <= int(j) < ell and int(j) not in seen_s:
            seen_s.add(int(j))
            uniq_sites.append(int(j))
    n_chip_sel = len(uniq_sites)
    chip_all = list(uniq_sites)
    win = int(knobs["window_sites"])
    raw_l = int(knobs["local_l"] or 0)
    if raw_l < 1 and resolve_local_union_on(ginc_params):
        raw_l = int(default_l or 0) or int(topk.shape[1])
    l_common = max(0, min(raw_l, h))
    extra_parts = []
    n_rare_parts = 0
    dump_tensor = None
    rkw = rare_kw or {}

    def _window_for_site(j: int, *, expand_to_chip: bool) -> Tuple[int, int]:
        lo = max(0, int(j) - win)
        hi = min(ell, int(j) + win + 1)
        if (
            expand_to_chip
            and win > 0
            and not span_has_typed_chip(chip_mask, lo, hi)
        ):
            rad = int(win)
            while rad < ell and not span_has_typed_chip(
                chip_mask, max(0, int(j) - rad), min(ell, int(j) + rad + 1)
            ):
                rad = min(ell, rad * 2 if rad > 0 else 1)
            lo = max(0, int(j) - rad)
            hi = min(ell, int(j) + rad + 1)
        return lo, hi

    def _append_local_queries(
        js, l_loc: int, *, expand_to_chip: bool = False
    ) -> None:
        if int(l_loc) < 1:
            return
        for j in js:
            lo, hi = _window_for_site(int(j), expand_to_chip=expand_to_chip)
            if hi <= lo:
                continue
            chip_w = None if chip_mask is None else chip_mask[:, lo:hi]
            extra_parts.append(
                pbwt_query_batch_vectorized(
                    ref_block[:, lo:hi],
                    target_block[:, lo:hi],
                    K=int(l_loc),
                    chip_mask=chip_w,
                    ginc_params=ginc_params,
                    **rkw,
                )
            )

    rare_depth = int(knobs["rare_depth"])
    n_rare_sites = 0
    n_rare_empty = 0
    n_storerare_dump = 0
    n_storerare_all = 0
    l_rare = 0
    depth_keep = 0
    rare_site_budget: Optional[int] = None
    union_on = resolve_local_union_on(ginc_params)
    leftover = leftover_union_slots(int(topk.shape[1]), knobs)
    rare_js = []
    maf_max = float(resolve_cover_params(ginc_params)["maf_max"])
    if rare_depth > 0:
        rare_js = rare_store_sites(ref_block, maf_max)
    want_dump = rare_depth > 0 and bool(rare_js)
    want_ibs = union_on and want_dump
    want_chip = union_on and bool(chip_all)
    n_dump_keep, n_ibs_keep, n_chip_keep = union_leftover_budget(
        leftover, want_dump, want_ibs, want_chip, ginc_params=ginc_params
    )

    def _cap_union_sites(js, n_keep):
        if not js:
            return []
        if n_keep is None:
            cap = union_site_keep_count(len(js), int(topk.shape[1]), knobs)
        else:
            cap = int(n_keep)
        site_cap = knobs.get("site_cap")
        if site_cap is not None and int(site_cap) > 0:
            cap = min(cap, int(site_cap))
        if cap < 1:
            return []
        if cap < len(js):
            return uniform_keep_coords(js, cap)
        return list(js)

    if rare_depth > 0 and rare_js:
        depth_keep = 0
        rare_site_budget = None
        n_rare_sites = len(rare_js)
        dump_ids, n_storerare_all = storerare_site_spaced_ids(
            ref_block, rare_js, n_dump_keep, rare_depth, maf_max
        )
        n_storerare_dump = len(dump_ids)
        if dump_ids:
            dump_tensor = (
                topk.new_tensor(dump_ids).view(1, -1).expand(t, -1).contiguous()
            )
    uniq_sites = _cap_union_sites(chip_all, n_chip_keep)
    _append_local_queries(uniq_sites, l_common)
    n_dump = 0 if dump_tensor is None else int(dump_tensor.shape[1])
    k_max = knobs["k_max"]
    k0 = int(topk.shape[1])
    rare_parts = extra_parts[:n_rare_parts]
    chip_parts = extra_parts[n_rare_parts:]
    # Rare IBS first: rank-major across (rare+chip) fills k_max with Top-1
    # only when many sites (Alliance: 160+160 → L_rare=32 never lands).
    out = topk
    rare_cap = k0
    chip_cap = k0
    if k_max is None:
        if rare_parts:
            out = merge_topk_append_unique(
                out, interleave_union_extras(rare_parts), k_max=None
            )
        if chip_parts:
            out = merge_topk_append_unique(
                out, interleave_union_extras(chip_parts), k_max=None
            )
        if n_dump > 0:
            out = merge_topk_append_unique(out, dump_tensor, k_max=None)
    else:
        k_cap = max(k0, int(k_max))
        dump_slots = min(n_dump, max(0, k_cap - k0))
        extra_budget = max(0, k_cap - k0 - dump_slots)
        if rare_parts and chip_parts:
            rare_slots, chip_slots = split_leftover_pair(
                extra_budget, True, True, ginc_params=ginc_params
            )
        elif rare_parts:
            rare_slots, chip_slots = extra_budget, 0
        else:
            rare_slots, chip_slots = 0, extra_budget
        rare_cap = k0 + int(rare_slots)
        chip_cap = rare_cap + int(chip_slots)
        if rare_parts and rare_slots > 0:
            out = merge_topk_append_unique(
                out, interleave_union_extras(rare_parts), k_max=rare_cap
            )
        if chip_parts and chip_slots > 0:
            out = merge_topk_append_unique(
                out, interleave_union_extras(chip_parts), k_max=chip_cap
            )
        if n_dump > 0:
            out = merge_topk_append_unique(out, dump_tensor, k_max=k_cap)
    print(
        f"  pbwt_local_union: sites={len(uniq_sites)}/{n_chip_sel} "
        f"L={l_common} L_rare={l_rare} rare_depth={rare_depth} "
        f"rare_sites={n_rare_sites} rare_empty_chip={n_rare_empty} "
        f"storerare_dump={n_storerare_dump}/{n_storerare_all} win={win} "
        f"rare_cap={rare_cap} chip_cap={chip_cap} "
        f"n_ibs={n_ibs_keep} depth_keep={depth_keep} "
        f"site_budget={rare_site_budget} "
        f"k={k0}->{int(out.shape[1])}"
    )
    return out
