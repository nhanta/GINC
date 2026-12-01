"""Ideal-Impute Li–Stephens FB → smoothed γ allele decode (chip-conditioned).

Map transitions stay fixed (scale via config); emission is chip Bernoulli with
mutation ε. Missing loci contribute zero emission so β from the right chip
sites informs gaps (Agent A).

I4: MLM→emission coupling removed; decode uses chip LS emission only.
I6: Ideal ``interp=bridge`` (+ optional ``log_e_gap`` for rare-gap extras on
non-chip sites). Job C CHIP_HMM windows need map flanks via env
``GINC_CHUNK_BUFFER_SITES`` / ``GINC_SMOKE_BP_BUFFER`` /
``GINC_IMPUTE_BUFFER_BP`` (see ``suggest_train_pos_window``) so bridges have
chip anchors outside the scored core.
I9: default Prefer-DS soft ``∑ γ R``; pin typed chip alleles on export.
"""

from __future__ import annotations

import gc
import math
import os
import time
from typing import Any, Dict, Optional

import torch

import HMM as HMM_mod
from copying_refine_generator import alleles_from_donor_posterior
from utils import posterior_log_gamma


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return float(default)
    return float(raw)


def _as_bool_knob(raw: Any, default: bool) -> bool:
    if raw is None or raw == "":
        return bool(default)
    if isinstance(raw, str):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return bool(raw)


def resolve_ls_chip_hmm(
    ginc_params: Dict[str, Any],
    mlm_scale: float,
    gap_bias: float,
    carrier_ibd: float,
) -> bool:
    """IMPUTE5 HMM-on-chip when gap emission is unused.

    Empty ``GINC_LS_CHIP_HMM``: on iff MLM/gap/carrier-IBD emit scales are 0
    (chip-first). Explicit 0/1 always wins. Not a product K/AF.
    """
    raw = ginc_params.get("ls_chip_hmm")
    if raw is None or raw == "":
        raw = os.environ.get("GINC_LS_CHIP_HMM", "")
    if raw is not None and str(raw).strip() != "":
        return _as_bool_knob(raw, False)
    if abs(float(mlm_scale)) > 1e-15:
        return False
    if abs(float(gap_bias)) > 1e-15:
        return False
    if abs(float(carrier_ibd)) > 1e-15:
        return False
    return True


def resolve_ls_chip_hmm_interp(ginc_params: Dict[str, Any]) -> str:
    raw = ginc_params.get("ls_chip_hmm_interp")
    if raw is None or raw == "":
        raw = os.environ.get("GINC_LS_CHIP_HMM_INTERP", "bridge")
    mode = str(raw or "bridge").strip().lower()
    if mode in ("bridge", "ls", "fb", "forward_backward"):
        return "bridge"
    if mode in ("nearest", "copy", "step"):
        return "nearest"
    return "linear"


def resolve_uncov_agree_batch(
    n_j: int,
    n: int,
    h: int,
    ginc_params: Optional[Dict[str, Any]] = None,
) -> int:
    """How many ultra sites share one DIST_POW GEMM (env, no genetics knobs).

    Empty ``GINC_LS_UNCOV_AGREE_BATCH``: pack as many centers as fit in
    ~2^24 (N,H) cells so Alliance CPU uncov is one BLAS call per page, not
    one GEMM per rare site (Ideal ``DIST_POW>0`` + ``RADIUS_ULTRA=0``).
    """
    gp = ginc_params or {}
    raw = gp.get("ls_uncov_agree_batch")
    if raw is None or raw == "":
        raw = os.environ.get("GINC_LS_UNCOV_AGREE_BATCH", "")
    if raw not in (None, ""):
        try:
            forced = int(float(raw))
        except (TypeError, ValueError):
            forced = 0
        if forced > 0:
            return max(1, min(int(n_j), forced))
    cells = max(1, int(n) * int(h))
    auto = max(1, (1 << 24) // cells)
    return max(1, min(max(0, int(n_j)), auto))


def weighted_chip_panel_agree(
    obs01: torch.Tensor,
    chip: torch.Tensor,
    ref01: torch.Tensor,
    maf: torch.Tensor,
    lo: int,
    hi: int,
    centers,
    chip_maf_pow: float,
    dist_pow: float,
    dist_radius: float = 0.0,
) -> torch.Tensor:
    """Typed-site IBD (N,H) or (B,N,H); same scores as per-site two-GEMM.

    ``centers`` is a locus index or a 1-d tensor of loci (batch). Chip columns
    only. DIST_POW reweights columns; batching only stacks those weights.
    """
    n = int(obs01.shape[0])
    h_ref = int(ref01.shape[0])
    device = obs01.device
    win = chip[:, int(lo) : int(hi)]
    col = (win > 0.5).any(dim=0).nonzero(as_tuple=False).view(-1)
    ctr = centers
    if torch.is_tensor(ctr):
        ctr = ctr.to(device=device).reshape(-1)
        n_b = int(ctr.numel())
        # Always (B,N,H) for tensor centers — B=1 must not collapse to (N,H)
        # or ultra uncov does agree_b[0] → (H,) and IndexError on car_mask.
        batched = True
    else:
        n_b = 1
        batched = False
    if int(col.numel()) == 0:
        if batched:
            return torch.zeros(n_b, n, h_ref, device=device, dtype=torch.float32)
        return torch.zeros(n, h_ref, device=device, dtype=torch.float32)
    abs_j = col + int(lo)
    n_c = int(abs_j.numel())
    w_maf = torch.ones(n_c, device=device, dtype=torch.float32)
    if float(chip_maf_pow) > 0.0:
        w_maf = w_maf * (
            maf.index_select(0, abs_j).clamp_min(1e-6) ** (-float(chip_maf_pow))
        )
    m_base = chip.index_select(1, abs_j) * w_maf.unsqueeze(0)
    q = obs01.index_select(1, abs_j)
    r = ref01.index_select(1, abs_j)
    rt = r.transpose(0, 1).contiguous()
    r1t = (1.0 - r).transpose(0, 1).contiguous()
    if batched:
        c = ctr.to(dtype=torch.float32)
        if float(dist_pow) > 0.0:
            delta = (abs_j.to(dtype=torch.float32).unsqueeze(0) - c.unsqueeze(1)).abs()
            w = (1.0 + delta) ** (-float(dist_pow))
        else:
            delta = (abs_j.to(dtype=torch.float32).unsqueeze(0) - c.unsqueeze(1)).abs()
            w = torch.ones(n_b, n_c, device=device, dtype=torch.float32)
        if float(dist_radius) > 0.0:
            w = w * (delta <= float(dist_radius)).to(dtype=w.dtype)
        m = m_base.unsqueeze(0) * w.unsqueeze(1)
        mf = m.reshape(n_b * n, n_c)
        qf = q.unsqueeze(0).expand(n_b, -1, -1).reshape(n_b * n, n_c)
        out = (mf * qf).matmul(rt) + (mf * (1.0 - qf)).matmul(r1t)
        return out.view(n_b, n, h_ref)
    if torch.is_tensor(ctr):
        j_center = float(ctr.reshape(-1)[0].item())
    else:
        j_center = float(ctr)
    w_dist = torch.ones(n_c, device=device, dtype=torch.float32)
    delta_1 = (abs_j.to(dtype=torch.float32) - j_center).abs()
    if float(dist_pow) > 0.0:
        w_dist = w_dist * ((1.0 + delta_1) ** (-float(dist_pow)))
    if float(dist_radius) > 0.0:
        w_dist = w_dist * (delta_1 <= float(dist_radius)).to(dtype=w_dist.dtype)
    m = m_base * w_dist.unsqueeze(0)
    return (m * q).matmul(rt) + (m * (1.0 - q)).matmul(r1t)


def resolve_uncov_gamma_cover(
    ginc_params: Optional[Dict[str, Any]] = None,
) -> bool:
    """Whether uncov treats TopK cover via γ-mass (vs presence-only).

    Env ``GINC_LS_RARE_UNCOV_GAMMA_COVER`` (default on = legacy). Ideal soft
    Prefer-DS + MMSE uses presence-only so sites with a carrier template are
    not re-opened for uncov paste (CHIP_HMM γ often sits on majors).
    """
    gp = ginc_params or {}
    raw = gp.get("ls_rare_uncov_gamma_cover")
    if raw is None or raw == "":
        raw = os.environ.get("GINC_LS_RARE_UNCOV_GAMMA_COVER", "1")
    if isinstance(raw, str):
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(raw)


def resolve_rare_hmm_vs_nc(ginc_params: Optional[Dict[str, Any]] = None) -> bool:
    """Whether HMM STATE_SLOTS must beat best non-carrier chip-IBD.

    Env ``GINC_LS_RARE_HMM_VS_NC`` (default on = legacy / same as uncov).
    Ideal soft+bridge sets off so rare carriers enter K and γ chooses;
    uncov paste keeps its own vs-nc gate.
    """
    gp = ginc_params or {}
    raw = gp.get("ls_rare_hmm_vs_nc")
    if raw is None or raw == "":
        raw = os.environ.get("GINC_LS_RARE_HMM_VS_NC", "1")
    if isinstance(raw, str):
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(raw)


def resolve_rare_state_slots(ginc_params: Optional[Dict[str, Any]] = None) -> int:
    """Extra LS states for chip-IBD rare carriers (Beagle/IMPUTE keep them in HMM).

    Explicit ``GINC_LS_RARE_STATE_SLOTS`` wins (0 = off). Empty → product
    lean default **16** (same as Ideal shell). Override with ``pbwt_rare_depth``
    when set; union-on storeRare depth still available via that path.
    """
    gp = ginc_params or {}
    raw = gp.get("ls_rare_state_slots")
    if raw is None or raw == "":
        raw = os.environ.get("GINC_LS_RARE_STATE_SLOTS", "")
    if raw is not None and str(raw).strip() != "":
        try:
            return max(0, int(float(raw)))
        except (TypeError, ValueError):
            return 0
    depth = gp.get("pbwt_rare_depth")
    if depth is None or depth == "":
        # Lean product: do not follow LOCAL_UNION rare_depth (0 when union off).
        return 16
    try:
        return max(0, int(float(depth or 0)))
    except (TypeError, ValueError):
        return 0


def resolve_ls_decode_params(ginc_params: Dict[str, Any]) -> Dict[str, float]:
    """All knobs from ginc_params / env — no magic numbers in call sites."""
    default_ne = float(HMM_mod.DEFAULT_NE)
    n_e = ginc_params.get("ls_n_e")
    if n_e is None or n_e == "":
        n_e = _env_float("GINC_LS_NE", default_ne)
    map_scale = ginc_params.get("ls_map_scale")
    if map_scale is None or map_scale == "":
        map_scale = _env_float("GINC_LS_MAP_SCALE", 1.0)
    cm_per = ginc_params.get("ls_cm_per_morgan")
    if cm_per is None or cm_per == "":
        cm_per = _env_float("GINC_LS_CM_PER_MORGAN", 100.0)
    eps = ginc_params.get("ls_emit_eps")
    if eps is None or eps == "":
        eps = _env_float("GINC_LS_EMIT_EPS", 1e-3)
    hybrid_mode = str(
        ginc_params.get("ls_hybrid_emit")
        or os.environ.get("GINC_LS_HYBRID_EMIT", "off")
    ).strip().lower()
    hybrid_sigma = ginc_params.get("ls_hybrid_sigma")
    if hybrid_sigma is None or hybrid_sigma == "":
        hybrid_sigma = _env_float("GINC_LS_HYBRID_SIGMA", 4.0)
    hybrid_sigma_mode = str(
        ginc_params.get("ls_hybrid_sigma_mode")
        or os.environ.get("GINC_LS_HYBRID_SIGMA_MODE", "fixed")
    ).strip().lower()
    hybrid_sigma_grid = str(
        ginc_params.get("ls_hybrid_sigma_grid")
        or os.environ.get("GINC_LS_HYBRID_SIGMA_GRID", "1,2,4,8,16,32,inf")
    )
    mlm_scale = ginc_params.get("ls_mlm_emit_scale")
    if mlm_scale is None or mlm_scale == "":
        mlm_scale = _env_float("GINC_LS_MLM_EMIT_SCALE", 0.0)
    gap_only_raw = ginc_params.get("ls_mlm_emit_gap_only")
    if gap_only_raw is None or gap_only_raw == "":
        gap_only_raw = os.environ.get("GINC_LS_MLM_EMIT_GAP_ONLY", "1")
    if isinstance(gap_only_raw, str):
        gap_only = gap_only_raw.strip().lower() in ("1", "true", "yes", "on")
    else:
        gap_only = bool(gap_only_raw)
    decode_mode = ginc_params.get("ls_decode_mode")
    if decode_mode is None or decode_mode == "":
        decode_mode = os.environ.get("GINC_LS_DECODE_MODE", "soft")
    rare_maf = ginc_params.get("ls_rare_map_maf_max")
    if rare_maf is None or rare_maf == "":
        rare_maf = _env_float("GINC_LS_RARE_MAP_MAF_MAX", 0.01)
    gap_bias = ginc_params.get("ls_rare_gap_emit_bias")
    if gap_bias is None or gap_bias == "":
        gap_bias = _env_float("GINC_LS_RARE_GAP_EMIT_BIAS", 0.0)
    carrier_ibd = ginc_params.get("ls_rare_carrier_ibd_emit_scale")
    if carrier_ibd is None or carrier_ibd == "":
        carrier_ibd = _env_float("GINC_LS_RARE_CARRIER_IBD_EMIT_SCALE", 0.0)
    uncov_raw = ginc_params.get("ls_rare_uncov_fill")
    if uncov_raw is None or uncov_raw == "":
        uncov_raw = os.environ.get("GINC_LS_RARE_UNCOV_FILL", "0")
    if isinstance(uncov_raw, str):
        uncov_fill = uncov_raw.strip().lower() in ("1", "true", "yes", "on")
    else:
        uncov_fill = bool(uncov_raw)
    radius = ginc_params.get("ls_rare_uncov_radius")
    if radius is None or radius == "":
        radius = _env_float("GINC_LS_RARE_UNCOV_RADIUS", 64.0)
    radius_ultra = ginc_params.get("ls_rare_uncov_radius_ultra")
    if radius_ultra is None or radius_ultra == "":
        radius_ultra = _env_float("GINC_LS_RARE_UNCOV_RADIUS_ULTRA", float(radius))
    maf_ultra = ginc_params.get("ls_rare_uncov_maf_ultra")
    if maf_ultra is None or maf_ultra == "":
        maf_ultra = _env_float("GINC_LS_RARE_UNCOV_MAF_ULTRA", 0.01)
    margin = ginc_params.get("ls_rare_uncov_margin")
    if margin is None or margin == "":
        margin = _env_float("GINC_LS_RARE_UNCOV_MARGIN", 0.0)
    chip_maf_pow = ginc_params.get("ls_rare_uncov_chip_maf_pow")
    if chip_maf_pow is None or chip_maf_pow == "":
        chip_maf_pow = _env_float("GINC_LS_RARE_UNCOV_CHIP_MAF_POW", 0.0)
    dist_pow = ginc_params.get("ls_rare_uncov_dist_pow")
    if dist_pow is None or dist_pow == "":
        dist_pow = _env_float("GINC_LS_RARE_UNCOV_DIST_POW", 0.0)
    soft_raw = ginc_params.get("ls_rare_uncov_soft")
    if soft_raw is None or soft_raw == "":
        soft_raw = os.environ.get("GINC_LS_RARE_UNCOV_SOFT", "0")
    if isinstance(soft_raw, str):
        soft = soft_raw.strip().lower() in ("1", "true", "yes", "on")
    else:
        soft = bool(soft_raw)
    soft_tau = ginc_params.get("ls_rare_uncov_soft_tau")
    if soft_tau is None or soft_tau == "":
        soft_tau = _env_float("GINC_LS_RARE_UNCOV_SOFT_TAU", 1.0)
    tx_raw = ginc_params.get("ls_rare_uncov_transplant")
    if tx_raw is None or tx_raw == "":
        tx_raw = os.environ.get("GINC_LS_RARE_UNCOV_TRANSPLANT", "0")
    if isinstance(tx_raw, str):
        transplant = tx_raw.strip().lower() in ("1", "true", "yes", "on")
    else:
        transplant = bool(tx_raw)
    rare_emit = ginc_params.get("ls_mlm_emit_rare_scale")
    if rare_emit is None or rare_emit == "":
        # Ideal default 0: rare gaps stay Prefer-DS / uncov (config/env only).
        rare_emit = _env_float("GINC_LS_MLM_EMIT_RARE_SCALE", 0.0)
    cov_only_raw = ginc_params.get("ls_mlm_emit_rare_covered_only")
    if cov_only_raw is None or cov_only_raw == "":
        cov_only_raw = os.environ.get("GINC_LS_MLM_EMIT_RARE_COVERED_ONLY", "0")
    if isinstance(cov_only_raw, str):
        rare_covered_only = cov_only_raw.strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
    else:
        rare_covered_only = bool(cov_only_raw)
    lsm_raw = ginc_params.get("ls_mlm_emit_logsoftmax")
    if lsm_raw is None or lsm_raw == "":
        lsm_raw = os.environ.get("GINC_LS_MLM_EMIT_LOGSOFTMAX", "0")
    if isinstance(lsm_raw, str):
        emit_logsoftmax = lsm_raw.strip().lower() in ("1", "true", "yes", "on")
    else:
        emit_logsoftmax = bool(lsm_raw)
    rescue_raw = ginc_params.get("ls_rare_uncov_rescue")
    if rescue_raw is None or rescue_raw == "":
        rescue_raw = os.environ.get("GINC_LS_RARE_UNCOV_RESCUE", "0")
    if isinstance(rescue_raw, str):
        rescue = rescue_raw.strip().lower() in ("1", "true", "yes", "on")
    else:
        rescue = bool(rescue_raw)
    car_bonus = ginc_params.get("ls_rare_uncov_carrier_bonus")
    if car_bonus is None or car_bonus == "":
        car_bonus = _env_float("GINC_LS_RARE_UNCOV_CARRIER_BONUS", 0.0)
    nc_q = ginc_params.get("ls_rare_uncov_nc_quantile")
    if nc_q is None or nc_q == "":
        nc_q = _env_float("GINC_LS_RARE_UNCOV_NC_QUANTILE", 1.0)
    nc_pool_raw = ginc_params.get("ls_rare_uncov_nc_pool")
    if nc_pool_raw is None or nc_pool_raw == "":
        nc_pool_raw = os.environ.get("GINC_LS_RARE_UNCOV_NC_POOL", "panel")
    nc_pool = str(nc_pool_raw).strip().lower()
    car_only_raw = ginc_params.get("ls_rare_map_carrier_only")
    if car_only_raw is None or car_only_raw == "":
        car_only_raw = os.environ.get("GINC_LS_RARE_MAP_CARRIER_ONLY", "0")
    if isinstance(car_only_raw, str):
        carrier_only = car_only_raw.strip().lower() in ("1", "true", "yes", "on")
    else:
        carrier_only = bool(car_only_raw)
    state_slots = resolve_rare_state_slots(ginc_params)
    mmse_raw = ginc_params.get("ls_rare_mmse")
    if mmse_raw is None or mmse_raw == "":
        mmse_raw = os.environ.get("GINC_LS_RARE_MMSE", "0")
    if isinstance(mmse_raw, str):
        rare_mmse = mmse_raw.strip().lower() in ("1", "true", "yes", "on")
    else:
        rare_mmse = bool(mmse_raw)
    mmse_co_raw = ginc_params.get("ls_rare_mmse_carrier_only")
    if mmse_co_raw is None or mmse_co_raw == "":
        mmse_co_raw = os.environ.get("GINC_LS_RARE_MMSE_CARRIER_ONLY", "0")
    if isinstance(mmse_co_raw, str):
        mmse_carrier_only = mmse_co_raw.strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
    else:
        mmse_carrier_only = bool(mmse_co_raw)
    mmse_blend_raw = ginc_params.get("ls_rare_mmse_carrier_blend")
    if mmse_blend_raw is None or mmse_blend_raw == "":
        mmse_carrier_blend = _env_float("GINC_LS_RARE_MMSE_CARRIER_BLEND", 0.0)
    else:
        mmse_carrier_blend = float(mmse_blend_raw)
    mmse_carrier_blend = max(0.0, min(1.0, float(mmse_carrier_blend)))
    # Full carrier-only == blend 1.0 (legacy flag still wins when on).
    if mmse_carrier_only and mmse_carrier_blend <= 0.0:
        mmse_carrier_blend = 1.0
    mmse_min_mass_raw = ginc_params.get("ls_rare_mmse_carrier_min_mass")
    if mmse_min_mass_raw is None or mmse_min_mass_raw == "":
        mmse_carrier_min_mass = _env_float(
            "GINC_LS_RARE_MMSE_CARRIER_MIN_MASS", 0.0
        )
    else:
        mmse_carrier_min_mass = float(mmse_min_mass_raw)
    mmse_carrier_min_mass = max(0.0, float(mmse_carrier_min_mass))
    gamma_boost_raw = ginc_params.get("ls_rare_carrier_gamma_boost")
    if gamma_boost_raw is None or gamma_boost_raw == "":
        carrier_gamma_boost = _env_float(
            "GINC_LS_RARE_CARRIER_GAMMA_BOOST", 1.0
        )
    else:
        carrier_gamma_boost = float(gamma_boost_raw)
    carrier_gamma_boost = max(0.0, float(carrier_gamma_boost))
    # Floor mass on rare TopK carriers before boost (default 0 = no-op).
    # Needed when CHIP_HMM puts ~0 γ on carriers so min_mass would skip boost.
    gamma_floor_raw = ginc_params.get("ls_rare_carrier_gamma_floor")
    if gamma_floor_raw is None or gamma_floor_raw == "":
        carrier_gamma_floor = _env_float(
            "GINC_LS_RARE_CARRIER_GAMMA_FLOOR", 0.0
        )
    else:
        carrier_gamma_floor = float(gamma_floor_raw)
    carrier_gamma_floor = max(0.0, min(1.0, float(carrier_gamma_floor)))
    gamma_max_frac_raw = ginc_params.get("ls_rare_carrier_gamma_max_frac")
    if gamma_max_frac_raw is None or gamma_max_frac_raw == "":
        carrier_gamma_max_frac = _env_float(
            "GINC_LS_RARE_CARRIER_GAMMA_MAX_FRAC", 1.0
        )
    else:
        carrier_gamma_max_frac = float(gamma_max_frac_raw)
    carrier_gamma_max_frac = max(0.0, float(carrier_gamma_max_frac))
    chip_agree_raw = ginc_params.get("ls_rare_carrier_chip_agree_min")
    if chip_agree_raw is None or chip_agree_raw == "":
        carrier_chip_agree_min = _env_float(
            "GINC_LS_RARE_CARRIER_CHIP_AGREE_MIN", 0.0
        )
    else:
        carrier_chip_agree_min = float(chip_agree_raw)
    carrier_chip_agree_min = max(0.0, float(carrier_chip_agree_min))
    mlm_car_raw = ginc_params.get("ls_mlm_emit_rare_carrier_scale")
    if mlm_car_raw is None or mlm_car_raw == "":
        mlm_rare_carrier_scale = _env_float(
            "GINC_LS_MLM_EMIT_RARE_CARRIER_SCALE", 0.0
        )
    else:
        mlm_rare_carrier_scale = float(mlm_car_raw)
    chip_ibs_pow_raw = ginc_params.get("ls_chip_ibs_gamma_pow")
    if chip_ibs_pow_raw is None or chip_ibs_pow_raw == "":
        chip_ibs_gamma_pow = _env_float("GINC_LS_CHIP_IBS_GAMMA_POW", 0.0)
    else:
        chip_ibs_gamma_pow = float(chip_ibs_pow_raw)
    chip_ibs_gamma_pow = max(0.0, float(chip_ibs_gamma_pow))
    chip_hmm = resolve_ls_chip_hmm(
        ginc_params, float(mlm_scale), float(gap_bias), float(carrier_ibd)
    )
    chip_interp = resolve_ls_chip_hmm_interp(ginc_params)
    return {
        "ls_n_e": float(n_e),
        "ls_map_scale": float(map_scale),
        "ls_cm_per_morgan": float(cm_per),
        "ls_emit_eps": float(eps),
        "default_ne": default_ne,
        "ls_chip_hmm": chip_hmm,
        "ls_chip_hmm_interp": chip_interp,
        "ls_hybrid_emit": hybrid_mode,
        "ls_hybrid_sigma": float(hybrid_sigma),
        "ls_hybrid_sigma_mode": hybrid_sigma_mode,
        "ls_hybrid_sigma_grid": hybrid_sigma_grid,
        "ls_mlm_emit_scale": float(mlm_scale),
        "ls_mlm_emit_gap_only": gap_only,
        "ls_mlm_emit_rare_scale": float(rare_emit),
        "ls_mlm_emit_rare_covered_only": rare_covered_only,
        "ls_mlm_emit_rare_carrier_scale": float(mlm_rare_carrier_scale),
        "ls_decode_mode": str(decode_mode).strip().lower(),
        "ls_rare_map_maf_max": float(rare_maf),
        "ls_rare_map_carrier_only": carrier_only,
        "ls_rare_gap_emit_bias": float(gap_bias),
        "ls_rare_carrier_ibd_emit_scale": float(carrier_ibd),
        "ls_rare_uncov_fill": uncov_fill,
        "ls_rare_uncov_radius": float(radius),
        "ls_rare_uncov_radius_ultra": float(radius_ultra),
        "ls_rare_uncov_maf_ultra": float(maf_ultra),
        "ls_rare_uncov_margin": float(margin),
        "ls_rare_uncov_chip_maf_pow": float(chip_maf_pow),
        "ls_rare_uncov_dist_pow": float(dist_pow),
        "ls_rare_uncov_soft": soft,
        "ls_rare_uncov_soft_tau": float(soft_tau),
        "ls_rare_uncov_transplant": transplant,
        "ls_rare_uncov_rescue": rescue,
        "ls_rare_uncov_carrier_bonus": float(car_bonus),
        "ls_rare_uncov_nc_quantile": float(nc_q),
        "ls_rare_uncov_nc_pool": nc_pool,
        "ls_rare_state_slots": int(state_slots),
        "ls_rare_mmse": rare_mmse,
        "ls_rare_mmse_carrier_only": mmse_carrier_only,
        "ls_rare_mmse_carrier_blend": float(mmse_carrier_blend),
        "ls_rare_mmse_carrier_min_mass": float(mmse_carrier_min_mass),
        "ls_rare_carrier_gamma_boost": float(carrier_gamma_boost),
        "ls_rare_carrier_gamma_floor": float(carrier_gamma_floor),
        "ls_rare_carrier_gamma_max_frac": float(carrier_gamma_max_frac),
        "ls_rare_carrier_chip_agree_min": float(carrier_chip_agree_min),
        "ls_chip_ibs_gamma_pow": float(chip_ibs_gamma_pow),
        "ls_rare_uncov_gamma_cover": resolve_uncov_gamma_cover(ginc_params),
        "panel_site_af": ginc_params.get("panel_site_af"),
    }


def check_fb_joint_invariant(
    log_alpha: torch.Tensor,
    log_beta: torch.Tensor,
    *,
    tol: Optional[float] = None,
    label: str = "T4.2",
) -> Dict[str, float]:
    """Theorem 4.2: ``log ∑_k α_{k,j} β_{k,j}`` constant across sites j.

    Env ``GINC_LS_FB_JOINT_TOL`` (default 1e-2 in float32). Returns dict with
    ``drift``, ``tol``, ``pass`` (1.0/0.0). Logs ``T4.2_FB_JOINT=PASS/FAIL``.
    """
    if tol is None:
        tol = float(os.environ.get("GINC_LS_FB_JOINT_TOL", "1e-2"))
    # log_alpha/log_beta: (B, D, K)
    joint = torch.logsumexp(log_alpha + log_beta, dim=-1)  # (B, D)
    drift = float((joint.max(dim=-1).values - joint.min(dim=-1).values).max().item())
    ok = drift <= float(tol)
    status = "PASS" if ok else "FAIL"
    print(
        f"  {label}_FB_JOINT={status} drift={drift:.4g} tol={float(tol):.4g}",
        flush=True,
    )
    return {"drift": drift, "tol": float(tol), "pass": 1.0 if ok else 0.0}


def coerce_panel_site_af(
    raw: Any,
    n_sites: int,
    device=None,
) -> Optional[torch.Tensor]:
    """Full-panel allele-1 frequency (D,), or None if missing / length mismatch."""
    if raw is None:
        return None
    af = torch.as_tensor(raw, dtype=torch.float32).view(-1)
    if int(af.numel()) != int(n_sites):
        return None
    if device is not None:
        af = af.to(device=device)
    return af


def topk_minor_cover_mask(
    R: torch.Tensor,
    site_maf: torch.Tensor,
    rare_maf_max: float,
    panel_af: Optional[torch.Tensor] = None,
    gamma: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """(B, D) True where TopK contains a *usable* panel-minor carrier.

    ``panel_af`` is allele-1 frequency (full panel). If omitted, fall back to
    TopK AF — that flips “minor” after union/slots fill carriers (AF>0.5) and
    wrongly marks the site uncovered (MMSE off → hard MAP DS).

    ``gamma``: when set, a dump/union hap that merely *carries* the minor
    does not count. Cover holds only if minor-carrying states have more γ
    mass than major-carrying states (false storeRare cover → uncov can fill).
    """
    if R.dim() == 2:
        R_b = R.unsqueeze(0)
    else:
        R_b = R
    maf = site_maf.to(device=R_b.device, dtype=torch.float32).view(-1)
    rare = maf <= float(rare_maf_max)
    if panel_af is not None:
        paf = panel_af.to(device=R_b.device, dtype=torch.float32).view(-1)
        if int(paf.numel()) != int(R_b.shape[-1]):
            paf = None
    else:
        paf = None
    if paf is not None:
        minor_is_one = (paf <= 0.5).view(1, 1, -1).expand_as(R_b)
    else:
        af = R_b.float().mean(dim=1)
        minor_is_one = (af <= 0.5).unsqueeze(1)
    R01 = R_b >= 0.5
    carries = torch.where(minor_is_one, R01, ~R01)
    has = carries.any(dim=1)
    if gamma is not None:
        g = gamma.to(device=R_b.device, dtype=torch.float32)
        if g.dim() == 2:
            g = g.unsqueeze(0)
        # FB γ is (B, D, K); R / carries are (B, K, D).
        if (
            g.shape[0] == R_b.shape[0]
            and g.shape[1] == R_b.shape[2]
            and g.shape[2] == R_b.shape[1]
        ):
            g = g.transpose(1, 2).contiguous()
        if tuple(g.shape) == tuple(R_b.shape):
            car_w = carries.to(dtype=g.dtype)
            car_mass = (g * car_w).sum(dim=1)
            nc_mass = (g * (1.0 - car_w)).sum(dim=1)
            has = has & (car_mass > nc_mass)
    return has & rare.view(1, -1).to(device=has.device)


def merge_chip_and_mlm_log_emission(
    chip_log_e: torch.Tensor,
    mlm_log_e: Optional[torch.Tensor],
    M_chip: torch.Tensor,
    mlm_scale: float,
    gap_only: bool,
    site_maf: Optional[torch.Tensor] = None,
    rare_maf_max: float = 0.01,
    rare_scale: float = 1.0,
    R: Optional[torch.Tensor] = None,
    rare_covered_only: bool = False,
    panel_af: Optional[torch.Tensor] = None,
    rare_carrier_scale: float = 0.0,
) -> torch.Tensor:
    """Deprecated stub: MLM→emission coupling removed.

    Always returns chip LS ``log e``. Arguments are ignored (kept so old
    call sites / tests keep importing). Prefer not passing MLM emit scores.
    """
    del (
        mlm_log_e,
        M_chip,
        mlm_scale,
        gap_only,
        site_maf,
        rare_maf_max,
        rare_scale,
        R,
        rare_covered_only,
        panel_af,
        rare_carrier_scale,
    )
    return chip_log_e



def _topk_minor_carries(
    R: torch.Tensor,
    panel_af: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Bool (B, D, K): TopK donor carries panel minor at each site."""
    if R.dim() == 2:
        R_b = R.unsqueeze(0)
    else:
        R_b = R
    R_f = R_b.float()
    d = int(R_f.shape[-1])
    paf = coerce_panel_site_af(panel_af, d, R_f.device)
    if paf is not None:
        minor_is_one = (paf <= 0.5).view(1, -1).expand(R_f.shape[0], -1)
    else:
        af = R_f.mean(dim=1)
        minor_is_one = af <= 0.5
    R_td = R_f.transpose(1, 2)  # (B, D, K)
    return torch.where(
        minor_is_one.unsqueeze(-1),
        R_td >= 0.5,
        R_td < 0.5,
    )


def mlm_rare_carrier_gap_emit(
    mlm_log_e: torch.Tensor,
    R: torch.Tensor,
    M_chip: torch.Tensor,
    site_maf: torch.Tensor,
    rare_maf_max: float,
    scale: float,
    panel_af: Optional[torch.Tensor] = None,
    gap_only: bool = True,
) -> torch.Tensor:
    """Deprecated stub: MLM rare-carrier gap emit removed with coupling."""
    del R, M_chip, site_maf, rare_maf_max, scale, panel_af, gap_only
    return torch.zeros_like(mlm_log_e)



def boost_gamma_rare_carriers(
    gamma: torch.Tensor,
    R: torch.Tensor,
    site_maf: Optional[torch.Tensor],
    rare_maf_max: float = 0.01,
    boost: float = 1.0,
    min_mass: float = 0.0,
    floor: float = 0.0,
    panel_af: Optional[torch.Tensor] = None,
    max_frac: float = 1.0,
    obs: Optional[torch.Tensor] = None,
    M_chip: Optional[torch.Tensor] = None,
    min_chip_agree: float = 0.0,
    return_stats: bool = False,
):
    """Multiply Prefer-DS γ on rare TopK carriers by ``boost``, then renorm.

    Safer than hard carrier-only MMSE: majors keep residual mass. Dump carriers
    with ``pre`` carrier mass ``< min_mass`` are skipped for both floor and
    boost (min_mass is evaluated **before** floor — otherwise floor invents
    mass and defeats the dump gate; see Round5 21409087 mean/rare crush).
    Optional ``max_frac`` (<1) clamps post-boost carrier mass on **eligible**
    sites only (21415239: clamping all ``use`` crushed Prefer-DS-native mass).
    Optional ``min_chip_agree`` (>0): also admit diluted sites where TopK
    carriers beat majors on typed chip IBS (CHIP_HMM γ≈0 but mosaic OK).
    Defaults keep Ideal no-op. Env ``GINC_LS_RARE_CARRIER_GAMMA_*`` /
    ``GINC_LS_RARE_MMSE_CARRIER_MIN_MASS`` / ``GINC_LS_RARE_CARRIER_CHIP_AGREE_MIN``.

    If ``return_stats``, returns ``(gamma, stats)`` with eligibility counts.
    """
    empty_stats = {
        "n_use": 0.0,
        "n_mass_ok": 0.0,
        "n_chip_ok": 0.0,
        "n_eligible": 0.0,
        "n_max_frac_clamp": 0.0,
    }
    b = float(boost)
    fl = float(floor)
    mf = float(max_frac)
    mca = float(min_chip_agree)
    # No-op only when every Round5 lever is off (incl. chip-agree admit).
    if (
        gamma is None
        or site_maf is None
        or (
            b <= 1.0 + 1e-12
            and fl <= 0.0
            and mf >= 1.0 - 1e-12
            and mca <= 0.0
        )
    ):
        return (gamma, empty_stats) if return_stats else gamma
    if R.dim() == 2:
        R_b = R.unsqueeze(0).expand(int(gamma.shape[0]), -1, -1)
    else:
        R_b = R
    maf = site_maf.to(device=gamma.device, dtype=torch.float32).view(-1)
    if maf.numel() != int(gamma.shape[1]):
        raise ValueError(
            f"site_maf length {maf.numel()} != D={gamma.shape[1]}"
        )
    rare = maf <= float(rare_maf_max)
    carries = _topk_minor_carries(R_b, panel_af=panel_af)
    has_carrier = carries.any(dim=-1)
    use = rare.view(1, -1).to(device=has_carrier.device) & has_carrier
    if not bool(use.any().item()):
        return (gamma, empty_stats) if return_stats else gamma
    car_w = carries.to(dtype=gamma.dtype)
    g = gamma.clone()
    car_mass = (g * car_w).sum(dim=-1)
    # Prefer-DS trust: γ mass and/or typed chip-IBS margin vs majors.
    mass_ok = (
        car_mass >= float(min_mass)
        if float(min_mass) > 0.0
        else torch.ones_like(use)
    )
    chip_ok = torch.zeros_like(use)
    if mca > 0.0 and obs is not None and M_chip is not None:
        chip = (M_chip > 0.5).to(device=gamma.device, dtype=torch.float32)
        n_chip = chip.sum(dim=-1).clamp_min(1.0)
        obs01 = (obs >= 0.5).to(device=gamma.device, dtype=torch.float32)
        R01 = (R_b >= 0.5).to(device=gamma.device, dtype=torch.float32)
        match = R01 * obs01.unsqueeze(1) + (1.0 - R01) * (
            1.0 - obs01.unsqueeze(1)
        )
        agree = (match * chip.unsqueeze(1)).sum(dim=-1) / n_chip.unsqueeze(1)
        # carries (B,D,K); agree (B,K) → broadcast over D
        agree_bkd = agree.unsqueeze(1).expand_as(carries)
        neg = torch.full_like(agree_bkd, -1e9)
        agree_car = torch.where(carries, agree_bkd, neg).max(dim=-1).values
        agree_maj = torch.where(~carries, agree_bkd, neg).max(dim=-1).values
        chip_ok = (agree_car - agree_maj) >= mca
    if float(min_mass) > 0.0 and mca > 0.0:
        eligible = use & (mass_ok | chip_ok)
    elif float(min_mass) > 0.0:
        eligible = use & mass_ok
    elif mca > 0.0:
        eligible = use & chip_ok
    else:
        eligible = use
    stats = {
        "n_use": float(use.sum().item()),
        "n_mass_ok": float((use & mass_ok).sum().item()),
        "n_chip_ok": float((use & chip_ok).sum().item()) if mca > 0.0 else 0.0,
        "n_eligible": float(eligible.sum().item()),
        "n_max_frac_clamp": 0.0,
    }
    if not bool(eligible.any().item()) and mf >= 1.0 - 1e-12:
        return (gamma, stats) if return_stats else gamma
    touched = False
    # Optional floor: only among eligible sites (CHIP_HMM dilution, not dump).
    if fl > 0.0 and bool(eligible.any().item()):
        need = eligible & (car_mass < fl)
        if bool(need.any().item()):
            n_car = car_w.sum(dim=-1).clamp_min(1.0)
            deficit = (fl - car_mass).clamp_min(0.0)
            add = torch.where(
                carries,
                (deficit / n_car).unsqueeze(-1).expand_as(g),
                torch.zeros_like(g),
            )
            add = torch.where(need.unsqueeze(-1), add, torch.zeros_like(g))
            major_w = (1.0 - car_w).clamp_min(0.0)
            major_mass = (g * major_w).sum(dim=-1).clamp_min(1e-12)
            sub = torch.where(
                major_w > 0.5,
                g * major_w * (deficit / major_mass).unsqueeze(-1),
                torch.zeros_like(g),
            )
            sub = torch.where(need.unsqueeze(-1), sub, torch.zeros_like(g))
            g = (g + add - sub).clamp_min(0.0)
            g = g / g.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            car_mass = (g * car_w).sum(dim=-1)
            touched = True
    if b > 1.0 + 1e-12 and bool(eligible.any().item()):
        boost_w = torch.where(carries, torch.full_like(g, b), torch.ones_like(g))
        g = torch.where(eligible.unsqueeze(-1), g * boost_w, g)
        g = g / g.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        car_mass = (g * car_w).sum(dim=-1)
        touched = True
    # Safety clamp: cap carrier mass only on sites we floored/boosted.
    if 0.0 < mf < 1.0 - 1e-12 and bool(eligible.any().item()):
        over = eligible & (car_mass > mf)
        if bool(over.any().item()):
            stats["n_max_frac_clamp"] = float(over.sum().item())
            n_car = car_w.sum(dim=-1).clamp_min(1.0)
            major_w = (1.0 - car_w).clamp_min(0.0)
            g_new = torch.where(
                carries,
                (mf / n_car).unsqueeze(-1).expand_as(g),
                g * major_w,
            )
            maj_sum = (g_new * major_w).sum(dim=-1, keepdim=True).clamp_min(1e-12)
            g_new = torch.where(
                carries,
                g_new,
                g_new * ((1.0 - mf) / maj_sum),
            )
            g = torch.where(over.unsqueeze(-1), g_new, g)
            g = g / g.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            touched = True
    out = g if touched else gamma
    return (out, stats) if return_stats else out


def summarize_rare_carrier_gamma_mass(
    gamma: torch.Tensor,
    R: torch.Tensor,
    site_maf: Optional[torch.Tensor],
    rare_maf_max: float = 0.01,
    min_mass: float = 0.0,
    panel_af: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Observability: γ mass on rare TopK carriers (cover-present sites)."""
    empty = {
        "n_rare_covered": 0.0,
        "mean_carrier_frac": 0.0,
        "frac_below_min_mass": 0.0,
        # R7-L0 / R6-L6: mean over rare sites of across-sample Var(carrier frac).
        "mean_site_frac_var": 0.0,
    }
    if gamma is None or site_maf is None:
        return empty
    if R.dim() == 2:
        R_b = R.unsqueeze(0).expand(int(gamma.shape[0]), -1, -1)
    else:
        R_b = R
    maf = site_maf.to(device=gamma.device, dtype=torch.float32).view(-1)
    if maf.numel() != int(gamma.shape[1]):
        return empty
    rare = maf <= float(rare_maf_max)
    carries = _topk_minor_carries(R_b, panel_af=panel_af)
    has_carrier = carries.any(dim=-1)
    use = rare.view(1, -1).to(device=has_carrier.device) & has_carrier
    n = int(use.sum().item())
    if n <= 0:
        return empty
    car_w = carries.to(dtype=gamma.dtype)
    car_mass = (gamma * car_w).sum(dim=-1)
    tot = gamma.sum(dim=-1).clamp_min(1e-12)
    frac_bd = car_mass / tot
    frac = frac_bd[use]
    below = (
        float((car_mass[use] < float(min_mass)).float().mean().item())
        if float(min_mass) > 0.0
        else 0.0
    )
    # Per-site across-sample variance of carrier frac (Pearson site-r² proxy).
    use_f = use.to(dtype=frac_bd.dtype)
    cnt = use_f.sum(dim=0).clamp_min(1.0)
    sum_f = (frac_bd * use_f).sum(dim=0)
    sum_f2 = ((frac_bd * frac_bd) * use_f).sum(dim=0)
    site_var = (sum_f2 / cnt) - (sum_f / cnt).pow(2)
    site_ok = use.any(dim=0) & (cnt >= 2.0)
    mean_site_var = (
        float(site_var[site_ok].mean().item()) if bool(site_ok.any()) else 0.0
    )
    return {
        "n_rare_covered": float(n),
        "mean_carrier_frac": float(frac.mean().item()),
        "frac_below_min_mass": below,
        "mean_site_frac_var": mean_site_var,
    }


from hybrid_emission import hybrid_gap_log_emission


def chip_ls_log_emission(
    R: torch.Tensor,
    obs: torch.Tensor,
    M_chip: torch.Tensor,
    emit_eps: float,
) -> torch.Tensor:
    """Bernoulli LS emission masked to chip sites, shape (B, K, D).

    R: (B, K, D) or (K, D); obs/M_chip: (B, D).
    Chip: log(1-ε) match / log(ε) mismatch. Non-chip: 0 (flat).
    """
    if R.dim() == 2:
        R_b = R.unsqueeze(0).expand(obs.shape[0], -1, -1)
    else:
        R_b = R
    eps = min(max(float(emit_eps), 1e-12), 0.5 - 1e-12)
    log_match = math.log(1.0 - eps)
    log_mis = math.log(eps)
    obs_b = (obs >= 0.5).to(dtype=R_b.dtype).unsqueeze(1)  # (B,1,D)
    R01 = (R_b >= 0.5).to(dtype=R_b.dtype)
    match = R01 * obs_b + (1.0 - R01) * (1.0 - obs_b)
    log_e = torch.where(match > 0.5, log_match, log_mis)
    chip = (M_chip > 0.5).to(dtype=log_e.dtype).unsqueeze(1)
    return log_e * chip


def rare_gap_minor_emit_bias(
    R: torch.Tensor,
    M_chip: torch.Tensor,
    site_maf: Optional[torch.Tensor],
    maf_max: float,
    bias: float,
    panel_af: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Log-emission boost for donors carrying the panel minor on rare gaps.

    Without chip evidence, flat gap emission never selects rare ALT carriers;
    this prior (config ``ls_rare_gap_emit_bias``) restores cover → decode.
    """
    if R.dim() == 2:
        R_b = R.unsqueeze(0)
    else:
        R_b = R
    B, K, D = R_b.shape
    out = torch.zeros(B, K, D, device=R_b.device, dtype=torch.float32)
    if site_maf is None or abs(float(bias)) < 1e-15:
        return out
    maf = site_maf.to(device=R_b.device, dtype=torch.float32).view(-1)
    if maf.numel() != D:
        raise ValueError(f"site_maf length {maf.numel()} != D={D}")
    rare = maf <= float(maf_max)
    gap = (M_chip < 0.5).to(dtype=torch.float32)
    if not bool(rare.any().item()):
        return out
    # Full-panel AF when given; TopK mean flips after union/slots fill carriers.
    paf = coerce_panel_site_af(panel_af, D, R_b.device)
    af = R_b.float().mean(dim=(0, 1)) if paf is None else paf
    minor_is_one = af <= 0.5
    R01 = (R_b >= 0.5).to(dtype=torch.float32)
    carries = torch.where(
        minor_is_one.view(1, 1, -1).expand_as(R01),
        R01,
        1.0 - R01,
    )
    mask = rare.to(dtype=torch.float32).view(1, 1, -1) * gap.unsqueeze(1)
    return out + float(bias) * carries * mask


def rare_carrier_ibd_emit_bonus(
    R: torch.Tensor,
    obs: torch.Tensor,
    M_chip: torch.Tensor,
    site_maf: Optional[torch.Tensor],
    maf_max: float,
    scale: float,
    ref_full: Optional[torch.Tensor] = None,
    panel_af: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Log-emission boost for TopK minor carriers proportional to chip IBD agree.

    Unlike ``rare_gap_minor_emit_bias`` (uniform prior) or uncover paste, this only
    helps donors already in TopK that both carry the rare minor and match the
    target's typed chip — so LS γ can prefer mosaic-compatible rare carriers.

    Minor polarity from ``ref_full`` panel AF when available (TopK AF is inject-biased).

    Env / params: ``GINC_LS_RARE_CARRIER_IBD_EMIT_SCALE`` (0 = off).
    """
    if R.dim() == 2:
        R_b = R.unsqueeze(0).expand(obs.shape[0], -1, -1)
    else:
        R_b = R
    B, K, D = R_b.shape
    out = torch.zeros(B, K, D, device=R_b.device, dtype=torch.float32)
    if site_maf is None or abs(float(scale)) < 1e-15:
        return out
    maf = site_maf.to(device=R_b.device, dtype=torch.float32).view(-1)
    if maf.numel() != D:
        raise ValueError(f"site_maf length {maf.numel()} != D={D}")
    rare = maf <= float(maf_max)
    if not bool(rare.any().item()):
        return out
    gap = (M_chip < 0.5).to(dtype=torch.float32)
    chip = (M_chip > 0.5).to(dtype=torch.float32)
    obs01 = (obs >= 0.5).to(dtype=torch.float32)
    R01 = (R_b >= 0.5).to(dtype=torch.float32)
    paf = coerce_panel_site_af(panel_af, D, R_b.device)
    if paf is not None:
        af = paf
    elif ref_full is not None:
        af = ref_full.to(device=R_b.device, dtype=torch.float32).mean(dim=0)
    else:
        af = R_b.float().mean(dim=(0, 1))
    minor_is_one = af <= 0.5
    carries = torch.where(
        minor_is_one.view(1, 1, -1).expand_as(R01),
        R01,
        1.0 - R01,
    )
    # Per-(target, donor) typed chip agreement in [0, 1].
    match = R01 * obs01.unsqueeze(1) + (1.0 - R01) * (1.0 - obs01.unsqueeze(1))
    agree = (match * chip.unsqueeze(1)).sum(dim=-1)  # (B, K)
    denom = chip.sum(dim=-1).clamp_min(1.0).unsqueeze(1)
    agree = agree / denom
    site_mask = rare.to(dtype=torch.float32).view(1, 1, -1) * gap.unsqueeze(1)
    return out + float(scale) * carries * agree.unsqueeze(-1) * site_mask


def effective_recomb_rate(
    delta_cm: torch.Tensor,
    ls_n_e: float,
    ls_map_scale: float,
    default_ne: float,
    cm_per_morgan: Optional[float] = None,
) -> torch.Tensor:
    """Scale map intervals so CopyingHMM (fixed DEFAULT_NE) matches Ne × map_scale.

    Oxford ``Genetic_Map(cM)`` diffs are centiMorgans. Li–Stephens stay
    ``exp(-4 Ne r / K)`` takes ``r`` in Morgans. Passing raw ΔcM makes γ
    forget the chip donor inside WGS gaps (rare + low-LD). ``cm_per_morgan``
    is the map unit (env ``GINC_LS_CM_PER_MORGAN``); not a product K/AF.
    """
    r_cm = delta_cm.detach().float().clamp(min=0.0)
    if cm_per_morgan is None:
        unit = _env_float("GINC_LS_CM_PER_MORGAN", 100.0)
    else:
        unit = float(cm_per_morgan)
    unit = max(float(unit), 1e-12)
    r = r_cm / unit
    scale = float(ls_map_scale) * (float(ls_n_e) / max(float(default_ne), 1e-12))
    return r * scale


def chip_hmm_site_index(M_chip: torch.Tensor) -> torch.Tensor:
    """Typed-chip columns (any target), for IMPUTE-style HMM-on-chip."""
    if M_chip.dim() != 2:
        raise ValueError(f"M_chip dim {M_chip.dim()} != 2")
    typed = M_chip > 0.5
    return typed.any(dim=0).nonzero(as_tuple=False).view(-1).to(dtype=torch.long).cpu()


def pin_observed_chip_alleles(
    hat: torch.Tensor,
    obs: torch.Tensor,
    M_chip: torch.Tensor,
) -> torch.Tensor:
    """Keep typed chip alleles exact (Minimac/IMPUTE/Beagle observed markers).

    Soft γ at chip can drift off 0/1; Job C and dose.hap must not rewrite
    typed sites. Per-target mask: only cells with ``M_chip > 0.5``.
    """
    if hat.shape != obs.shape or hat.shape != M_chip.shape:
        raise ValueError(
            f"pin_observed_chip_alleles shape mismatch "
            f"hat={tuple(hat.shape)} obs={tuple(obs.shape)} "
            f"M_chip={tuple(M_chip.shape)}"
        )
    chip = M_chip > 0.5
    obs01 = (obs >= 0.5).to(device=hat.device, dtype=hat.dtype)
    return torch.where(chip, obs01, hat)


def collapse_delta_to_sites(
    delta_cm: torch.Tensor,
    site_idx: torch.Tensor,
) -> torch.Tensor:
    """Sum ΔcM between consecutive selected sites (chip HMM intervals)."""
    idx = site_idx.to(device=delta_cm.device, dtype=torch.long)
    n_keep = int(idx.numel())
    if n_keep < 2:
        return delta_cm.new_zeros((0,))
    n_sites = int(delta_cm.numel()) + 1
    if int(idx.min()) < 0 or int(idx.max()) >= n_sites:
        raise ValueError(
            f"site_idx range [{int(idx.min())},{int(idx.max())}] vs D={n_sites}"
        )
    cm = torch.zeros(n_sites, device=delta_cm.device, dtype=torch.float32)
    cm[1:] = delta_cm.detach().float().clamp(min=0.0).cumsum(0)
    return cm.index_select(0, idx[1:]) - cm.index_select(0, idx[:-1])


def ls_stay_jump_from_r(
    r_eff: torch.Tensor,
    k: int,
    n_e: float,
) -> tuple:
    """Li–Stephens stay/jump from effective r (same formula as CopyingHMM)."""
    kk = max(1, int(k))
    r = r_eff.to(dtype=torch.float32).clamp(min=1e-8)
    stay = torch.exp(-4.0 * float(n_e) * r / float(kk))
    jump = (1.0 - stay) / float(kk)
    return stay, jump


def _ls_transition_forward(
    log_alpha: torch.Tensor,
    log_stay: torch.Tensor,
    log_jump: torch.Tensor,
) -> torch.Tensor:
    """One Li–Stephens O(K) forward transition (no emission). ``log_alpha`` (B,K)."""
    log_sum = torch.logsumexp(log_alpha, dim=-1, keepdim=True)
    m1 = log_alpha + log_stay
    m2 = log_sum + log_jump
    return torch.logsumexp(torch.stack([m1, m2.expand_as(m1)], dim=0), dim=0)


def _ls_transition_backward(
    log_u: torch.Tensor,
    log_stay: torch.Tensor,
    log_jump: torch.Tensor,
) -> torch.Tensor:
    """One Li–Stephens O(K) backward step from ``u = emit+β_next`` (B,K)."""
    log_sum = torch.logsumexp(log_u, dim=-1, keepdim=True)
    m1 = log_u + log_stay
    m2 = log_sum + log_jump
    return torch.logsumexp(torch.stack([m1, m2.expand_as(m1)], dim=0), dim=0)


def bridge_gamma_along_map(
    log_a_chip: torch.Tensor,
    log_b_chip: torch.Tensor,
    log_e_chip: torch.Tensor,
    chip_idx: torch.Tensor,
    n_sites: int,
    delta_cm: torch.Tensor,
    *,
    n_e: float,
    map_scale: float,
    default_ne: float,
    cm_per_morgan: float,
    log_e_gap: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """LS α/β bridge between chip anchors.

    Default flat emit on gaps. Optional ``log_e_gap`` (B,K,D) applies rare
    gap / carrier-IBD priors on non-chip sites — CHIP_HMM collapses emit to
    typed columns so bias on Rb_e is a no-op without this path.
    """
    if log_a_chip.dim() != 3 or log_b_chip.dim() != 3:
        raise ValueError("log_a/b_chip must be (B,C,K)")
    if log_e_chip.dim() != 3:
        raise ValueError("log_e_chip must be (B,K,C)")
    b, n_chip, k = log_a_chip.shape
    device = log_a_chip.device
    dtype = log_a_chip.dtype
    idx = chip_idx.to(device=device, dtype=torch.long)
    if int(idx.numel()) != n_chip:
        raise ValueError(f"chip_idx length {int(idx.numel())} != C={n_chip}")
    if n_chip == 0:
        raise ValueError("bridge_gamma_along_map: no chip sites")
    gap_e = None
    if log_e_gap is not None:
        gap_e = log_e_gap.to(device=device, dtype=dtype)
        if (
            gap_e.dim() != 3
            or int(gap_e.shape[0]) != b
            or int(gap_e.shape[1]) != k
            or int(gap_e.shape[2]) != int(n_sites)
        ):
            raise ValueError(
                f"log_e_gap shape {tuple(gap_e.shape)} != {(b, k, int(n_sites))}"
            )

    def _gap_emit(site: int, fallback: torch.Tensor) -> torch.Tensor:
        if gap_e is None:
            return fallback
        return gap_e[:, :, int(site)]

    r_full = effective_recomb_rate(
        delta_cm.to(device=device),
        n_e,
        map_scale,
        default_ne,
        cm_per_morgan=cm_per_morgan,
    )
    stay, jump = ls_stay_jump_from_r(r_full, k, float(default_ne))
    log_stay = torch.log(stay.clamp(min=1e-12))
    log_jump = torch.log(jump.clamp(min=1e-12))

    out = torch.zeros((b, int(n_sites), k), device=device, dtype=dtype)
    # Exact chip posteriors
    out.index_copy_(
        1,
        idx,
        posterior_log_gamma(log_a_chip, log_b_chip).exp().to(dtype=dtype),
    )
    first = int(idx[0].item())
    last = int(idx[-1].item())

    # Prefix (0..first-1): flat-emit forward from uniform + β from first chip.
    # Copying first-chip γ here kills rare-carrier mass near chunk edges.
    if first > 0:
        log_uniform = torch.full(
            (b, k), -math.log(float(k)), device=device, dtype=dtype
        )
        beta_cur = log_b_chip[:, 0, :]
        betas_pre = {}
        zero_e = torch.zeros((b, k), device=device, dtype=dtype)
        for j in range(first - 1, -1, -1):
            if j + 1 == first:
                emit_next = log_e_chip[:, :, 0]
            else:
                emit_next = _gap_emit(j + 1, zero_e)
            log_u = emit_next + beta_cur
            beta_cur = _ls_transition_backward(
                log_u, log_stay[j], log_jump[j]
            )
            betas_pre[j] = beta_cur
        alpha_cur = log_uniform
        for site in range(0, first):
            if site > 0:
                alpha_cur = _ls_transition_forward(
                    alpha_cur, log_stay[site - 1], log_jump[site - 1]
                )
            alpha_site = (
                alpha_cur + gap_e[:, :, site] if gap_e is not None else alpha_cur
            )
            g = posterior_log_gamma(
                alpha_site.unsqueeze(1), betas_pre[site].unsqueeze(1)
            ).exp().squeeze(1)
            out[:, site, :] = g.to(dtype=dtype)

    # Suffix (last+1..D-1): forward from last chip; no future chip emit → β=0.
    if last + 1 < int(n_sites):
        alpha_cur = log_a_chip[:, -1, :]
        zero_beta = torch.zeros((b, k), device=device, dtype=dtype)
        for j in range(last, int(n_sites) - 1):
            alpha_cur = _ls_transition_forward(
                alpha_cur, log_stay[j], log_jump[j]
            )
            site = j + 1
            alpha_site = (
                alpha_cur + gap_e[:, :, site] if gap_e is not None else alpha_cur
            )
            g = posterior_log_gamma(
                alpha_site.unsqueeze(1), zero_beta.unsqueeze(1)
            ).exp().squeeze(1)
            out[:, site, :] = g.to(dtype=dtype)

    for ci in range(n_chip - 1):
        left = int(idx[ci].item())
        right = int(idx[ci + 1].item())
        if right <= left + 1:
            continue
        # Backward β for sites right-1 .. left+1
        beta_cur = log_b_chip[:, ci + 1, :]
        betas = {}
        zero_e = torch.zeros_like(beta_cur)
        for j in range(right - 1, left, -1):
            if j + 1 == right:
                emit_next = log_e_chip[:, :, ci + 1]
            else:
                emit_next = _gap_emit(j + 1, zero_e)
            log_u = emit_next + beta_cur
            beta_cur = _ls_transition_backward(
                log_u, log_stay[j], log_jump[j]
            )
            betas[j] = beta_cur
        # Forward α into gaps; combine with β
        alpha_cur = log_a_chip[:, ci, :]
        for j in range(left, right - 1):
            alpha_cur = _ls_transition_forward(
                alpha_cur, log_stay[j], log_jump[j]
            )
            site = j + 1
            if site >= right:
                break
            alpha_site = (
                alpha_cur + gap_e[:, :, site] if gap_e is not None else alpha_cur
            )
            g = posterior_log_gamma(
                alpha_site.unsqueeze(1), betas[site].unsqueeze(1)
            ).exp().squeeze(1)
            out[:, site, :] = g.to(dtype=dtype)
    return out


def interpolate_gamma_along_map(
    gamma_chip: torch.Tensor,
    chip_idx: torch.Tensor,
    n_sites: int,
    delta_cm: torch.Tensor,
    mode: str = "linear",
) -> torch.Tensor:
    """Scatter chip γ to WGS sites (Minimac/IMPUTE interpolate copying probs).

    ``linear``: mix flanking chip posteriors by cumulative cM.
    ``nearest``: copy the closer chip (tie → right).
    Prefer ``bridge`` via ``bridge_gamma_along_map`` for low-LD rare gaps.
    """
    if gamma_chip.dim() != 3:
        raise ValueError(f"gamma_chip dim {gamma_chip.dim()} != 3")
    _b, n_chip, _k = gamma_chip.shape
    device = gamma_chip.device
    idx = chip_idx.to(device=device, dtype=torch.long)
    if int(idx.numel()) != n_chip:
        raise ValueError(
            f"chip_idx length {int(idx.numel())} != C={n_chip}"
        )
    if n_chip == 0:
        raise ValueError("interpolate_gamma_along_map: no chip sites")
    if n_chip == 1:
        return (
            gamma_chip[:, :1, :]
            .expand(_b, int(n_sites), _k)
            .contiguous()
        )
    cm = torch.zeros(int(n_sites), device=device, dtype=torch.float32)
    if int(n_sites) > 1:
        dc = delta_cm.to(device=device, dtype=torch.float32).clamp(min=0.0)
        if int(dc.numel()) != int(n_sites) - 1:
            raise ValueError(
                f"delta_cm length {int(dc.numel())} != D-1={int(n_sites) - 1}"
            )
        cm[1:] = dc.cumsum(0)
    sites = torch.arange(int(n_sites), device=device)
    right = torch.searchsorted(idx, sites, right=False).clamp(max=n_chip - 1)
    left = (right - 1).clamp(min=0)
    cm_l = cm.index_select(0, idx.index_select(0, left))
    cm_r = cm.index_select(0, idx.index_select(0, right))
    span = (cm_r - cm_l).clamp(min=1e-12)
    w = ((cm - cm_l) / span).clamp(0.0, 1.0)
    mode_l = str(mode or "linear").strip().lower()
    if mode_l in ("nearest", "copy", "step"):
        w = (w >= 0.5).to(dtype=w.dtype)
    mixed = (1.0 - w).view(1, int(n_sites), 1) * gamma_chip.index_select(
        1, left
    ) + w.view(1, int(n_sites), 1) * gamma_chip.index_select(1, right)
    mixed = mixed.clone()
    mixed[:, idx, :] = gamma_chip
    return mixed


def alleles_from_map_donor(
    posterior: torch.Tensor,
    R: torch.Tensor,
) -> torch.Tensor:
    """MAP donor allele: posterior (B,D,K), R (B,K,D) → (B,D)."""
    k_star = posterior.argmax(dim=-1)  # (B, D)
    R_td = R.float().transpose(1, 2)  # (B, D, K)
    return torch.gather(R_td, 2, k_star.unsqueeze(-1)).squeeze(-1)


def alleles_from_map_rare_carrier(
    posterior: torch.Tensor,
    R: torch.Tensor,
    panel_af: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """MAP among TopK minor carriers when any exist; else ordinary MAP.

    posterior (B,D,K), R (B,K,D) → (B,D). Minor allele from full-panel AF
    when given; TopK AF flips after union/slots fill carriers.
    """
    hard = alleles_from_map_donor(posterior, R)
    R_f = R.float()
    d = int(R_f.shape[-1])
    paf = coerce_panel_site_af(panel_af, d, R_f.device)
    if paf is not None:
        minor_is_one = (paf <= 0.5).view(1, -1).expand(R_f.shape[0], -1)
    else:
        af = R_f.mean(dim=1)
        minor_is_one = af <= 0.5
    R_td = R_f.transpose(1, 2)  # (B, D, K)
    carries = torch.where(
        minor_is_one.unsqueeze(-1),
        R_td >= 0.5,
        R_td < 0.5,
    )
    has_carrier = carries.any(dim=-1)  # (B, D)
    if not bool(has_carrier.any().item()):
        return hard
    post_c = posterior * carries.to(dtype=posterior.dtype)
    # Uncovered sites: restore full posterior so argmax == ordinary MAP.
    post_c = torch.where(has_carrier.unsqueeze(-1), post_c, posterior)
    k_star = post_c.argmax(dim=-1)
    out = torch.gather(R_td, 2, k_star.unsqueeze(-1)).squeeze(-1)
    return torch.where(has_carrier, out, hard)


def alleles_from_soft_rare_carrier(
    posterior: torch.Tensor,
    R: torch.Tensor,
    site_maf: torch.Tensor,
    rare_maf_max: float = 0.01,
    panel_af: Optional[torch.Tensor] = None,
    blend: float = 1.0,
    min_mass: float = 0.0,
) -> torch.Tensor:
    """Soft Prefer-DS with γ renormalized onto rare-carrier states.

    Full-K soft MMSE dilutes rare ALT when many major donors share chip-IBD.
    On rare sites that have ≥1 TopK/slot minor carrier, dosage uses only those
    states (Beagle-like DS among carriers). Other sites keep full soft DS.

    ``blend`` in [0,1] mixes full-K soft with carrier-renorm
    (``GINC_LS_RARE_MMSE_CARRIER_BLEND``; ``MMSE_CARRIER_ONLY=1`` ⇒ 1.0).
    ``min_mass`` / ``GINC_LS_RARE_MMSE_CARRIER_MIN_MASS``: skip renorm when
    carrier γ mass is below the floor (dump carriers with near-zero posterior).
    """
    soft = alleles_from_donor_posterior(posterior, R)
    alpha = max(0.0, min(1.0, float(blend)))
    if alpha <= 1e-12:
        return soft
    maf = site_maf.to(device=soft.device, dtype=soft.dtype).view(1, -1)
    rare = maf <= float(rare_maf_max)
    if R.dim() == 2:
        R_b = R.unsqueeze(0).expand(int(posterior.shape[0]), -1, -1)
    else:
        R_b = R
    R_f = R_b.float()
    carries = _topk_minor_carries(R_f, panel_af=panel_af)
    has_carrier = carries.any(dim=-1)
    use = rare.expand_as(has_carrier) & has_carrier
    if not bool(use.any().item()):
        return soft
    post_c = posterior * carries.to(dtype=posterior.dtype)
    mass = post_c.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    if float(min_mass) > 0.0:
        use = use & (mass.squeeze(-1) >= float(min_mass))
        if not bool(use.any().item()):
            return soft
    post_c = post_c / mass
    R_td = R_f.transpose(1, 2)  # (B, D, K)
    soft_c = (post_c * R_td).sum(dim=-1)
    if alpha >= 1.0 - 1e-12:
        mixed = soft_c
    else:
        mixed = (1.0 - alpha) * soft + alpha * soft_c
    return torch.where(use, mixed, soft)


def reweight_gamma_by_chip_ibs(
    gamma: torch.Tensor,
    R: torch.Tensor,
    obs: torch.Tensor,
    M_chip: torch.Tensor,
    pow: float,
) -> torch.Tensor:
    """Reweight Prefer-DS γ by chip-IBS^pow (anti-dilution without dropping K).

    ``gamma`` (B, D, K), ``R`` (B, K, D). Global typed-site agreement per donor
    multiplies every locus's γ, then renorm over K. ``pow<=0`` → no-op.
    Keeps rare-carrier presence for cover/uncov while soft DS prefers
    chip-matched donors (LD-merge majors otherwise dilute mid-gap).
    """
    p = float(pow)
    if p <= 0.0 or gamma is None:
        return gamma
    if R.dim() == 2:
        R_b = R.unsqueeze(0).expand(int(gamma.shape[0]), -1, -1)
    else:
        R_b = R
    chip = (M_chip > 0.5).to(device=gamma.device, dtype=torch.float32)
    n_chip = chip.sum(dim=-1).clamp_min(1.0)
    obs01 = (obs >= 0.5).to(device=gamma.device, dtype=torch.float32)
    R01 = (R_b >= 0.5).to(device=gamma.device, dtype=torch.float32)
    match = R01 * obs01.unsqueeze(1) + (1.0 - R01) * (1.0 - obs01.unsqueeze(1))
    agree = (match * chip.unsqueeze(1)).sum(dim=-1) / n_chip.unsqueeze(1)
    w = agree.clamp_min(0.0).pow(p)
    # If every donor scores 0 (no chip), keep γ unchanged.
    if not bool((w.sum(dim=-1) > 1e-12).any().item()):
        return gamma
    g = gamma * w.unsqueeze(1)
    s = g.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return g / s


def decode_from_gamma(
    gamma: torch.Tensor,
    R: torch.Tensor,
    mode: str,
    site_maf: Optional[torch.Tensor] = None,
    rare_maf_max: float = 0.01,
    carrier_only: bool = False,
    rare_mmse: bool = False,
    panel_af: Optional[torch.Tensor] = None,
    mmse_carrier_only: bool = False,
    mmse_carrier_blend: float = 0.0,
    mmse_carrier_min_mass: float = 0.0,
) -> torch.Tensor:
    """soft MMSE | map | rare_map (MAP on rare panel-MAF sites only).

    ``carrier_only``: on rare sites, MAP among TopK minor carriers when cover
    holds (env ``GINC_LS_RARE_MAP_CARRIER_ONLY``).
    ``rare_mmse``: on rare sites that TopK already covers, use γ dosage
    (Minimac/IMPUTE/Beagle DS) instead of hard MAP. Uncovered rare stay MAP
    so uncov fill can still gate. Env ``GINC_LS_RARE_MMSE``.
    ``mmse_carrier_only`` / ``mmse_carrier_blend``: soft DS mixed toward
    carrier-renorm on rare covered sites (``GINC_LS_RARE_MMSE_CARRIER_*``).
    ``mmse_carrier_min_mass``: skip carrier renorm below γ-mass floor.
    """
    mode = str(mode or "soft").strip().lower()
    blend = float(mmse_carrier_blend)
    if mmse_carrier_only and blend <= 0.0:
        blend = 1.0
    if (
        blend > 1e-12
        and site_maf is not None
        and mode in ("soft", "mmse", "gamma", "rare_map", "hybrid_rare", "soft_rare_map")
    ):
        soft = alleles_from_soft_rare_carrier(
            gamma,
            R,
            site_maf,
            rare_maf_max,
            panel_af=panel_af,
            blend=blend,
            min_mass=float(mmse_carrier_min_mass),
        )
    else:
        soft = alleles_from_donor_posterior(gamma, R)
    if mode in ("soft", "mmse", "gamma"):
        return soft
    if carrier_only and mode in (
        "map",
        "hard",
        "viterbi_allele",
        "rare_map",
        "hybrid_rare",
        "soft_rare_map",
    ):
        hard = alleles_from_map_rare_carrier(gamma, R, panel_af=panel_af)
    else:
        hard = alleles_from_map_donor(gamma, R)
    if mode in ("map", "hard", "viterbi_allele"):
        return hard
    if mode in ("rare_map", "hybrid_rare", "soft_rare_map"):
        if site_maf is None:
            return soft
        maf = site_maf.to(device=soft.device, dtype=soft.dtype).view(1, -1)
        rare = (maf <= float(rare_maf_max)).to(dtype=soft.dtype)
        mixed = soft * (1.0 - rare) + hard * rare
        if rare_mmse:
            # Presence-only: Job C DS = γ whenever an ALT template exists
            # (Minimac/IMPUTE). γ-mass cover is for uncov, so a dump hap
            # with no mass does not block IBD fill.
            covered = topk_minor_cover_mask(
                R, site_maf, rare_maf_max, panel_af=panel_af
            ).to(dtype=soft.dtype)
            use_ds = rare * covered
            mixed = mixed * (1.0 - use_ds) + soft * use_ds
        return mixed
    raise ValueError(f"unknown ls_decode_mode={mode!r}")


def rare_topk_allele_transplant(
    R: torch.Tensor,
    ref_full: torch.Tensor,
    obs: torch.Tensor,
    M_chip: torch.Tensor,
    site_maf: torch.Tensor,
    maf_max: float,
    ginc_params: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """Write best IBD rare-carrier allele into trailing TopK slot (pre-LS).

    Lets ``rare_map`` MAP see a minor allele when PBWT TopK lacked a carrier.
    Uses the same chip-IBD gate as ``rare_uncov_allele_fill`` (radius / weights).
    """
    if R.dim() == 2:
        R_b = R.unsqueeze(0).clone()
    else:
        R_b = R.clone()
    N, K, D = R_b.shape
    if K < 1:
        return R_b
    H = int(ref_full.shape[0])
    maf = site_maf.to(device=R_b.device, dtype=torch.float32).view(-1)
    rare = maf <= float(maf_max)
    if not bool(rare.any().item()):
        return R_b
    gp = ginc_params or {}

    def _gp_float(key: str, env_key: str, default: float) -> float:
        if key in gp and gp[key] is not None and gp[key] != "":
            return float(gp[key])
        return _env_float(env_key, default)

    radius = _gp_float("ls_rare_uncov_radius", "GINC_LS_RARE_UNCOV_RADIUS", 64.0)
    radius_ultra = _gp_float(
        "ls_rare_uncov_radius_ultra", "GINC_LS_RARE_UNCOV_RADIUS_ULTRA", radius
    )
    maf_ultra = _gp_float("ls_rare_uncov_maf_ultra", "GINC_LS_RARE_UNCOV_MAF_ULTRA", 0.01)
    margin = _gp_float("ls_rare_uncov_margin", "GINC_LS_RARE_UNCOV_MARGIN", 0.0)
    chip_maf_pow = _gp_float(
        "ls_rare_uncov_chip_maf_pow", "GINC_LS_RARE_UNCOV_CHIP_MAF_POW", 0.0
    )
    dist_pow = _gp_float("ls_rare_uncov_dist_pow", "GINC_LS_RARE_UNCOV_DIST_POW", 0.0)

    paf = coerce_panel_site_af(gp.get("panel_site_af"), D, R_b.device)
    af = ref_full.float().mean(dim=0) if paf is None else paf
    minor_is_one = af <= 0.5
    gap = M_chip < 0.5
    obs01 = (obs >= 0.5).to(dtype=torch.float32)
    chip = (M_chip > 0.5).to(dtype=torch.float32)
    ref01 = (ref_full >= 0.5).to(dtype=torch.float32)
    R01 = (R_b >= 0.5).to(dtype=torch.float32)
    n_tx = 0
    for j in range(D):
        if not bool(rare[j].item()):
            continue
        want_one = bool(minor_is_one[j].item())
        if want_one:
            topk_has = (R01[:, :, j] >= 0.5).any(dim=1)
            carrier = ref01[:, j] >= 0.5
            minor_allele = 1.0
        else:
            topk_has = (R01[:, :, j] < 0.5).any(dim=1)
            carrier = ref01[:, j] < 0.5
            minor_allele = 0.0
        if not bool(carrier.any().item()):
            continue
        need = gap[:, j] & (~topk_has)
        if not bool(need.any().item()):
            continue
        use_ultra = float(maf[j].item()) <= float(maf_ultra)
        radius_i = int(radius_ultra if use_ultra else radius)
        lo = 0 if radius_i <= 0 else max(0, j - radius_i)
        hi = D if radius_i <= 0 else min(D, j + radius_i + 1)
        agree = torch.zeros(N, H, device=R_b.device, dtype=torch.float32)
        chip_w = chip[:, lo:hi]
        obs_w = obs01[:, lo:hi]
        w_site = torch.ones(hi - lo, device=R_b.device, dtype=torch.float32)
        if float(chip_maf_pow) > 0.0:
            w_site = w_site * (maf[lo:hi].clamp_min(1e-6) ** (-float(chip_maf_pow)))
        if float(dist_pow) > 0.0:
            dist = torch.arange(lo, hi, device=R_b.device, dtype=torch.float32)
            w_site = w_site * ((1.0 + (dist - float(j)).abs()) ** (-float(dist_pow)))
        site_w = chip_w * w_site.unsqueeze(0)
        bs = max(1, min(256, H))
        for s in range(0, H, bs):
            sl = slice(s, min(s + bs, H))
            block = ref01[sl, lo:hi]
            match = block.unsqueeze(0) * obs_w.unsqueeze(1) + (
                1.0 - block.unsqueeze(0)
            ) * (1.0 - obs_w.unsqueeze(1))
            agree[:, sl] = (match * site_w.unsqueeze(1)).sum(dim=-1)
        car_mask = carrier.to(dtype=torch.bool)
        for n in need.nonzero(as_tuple=False).view(-1).tolist():
            scores = agree[n]
            c_best = float(scores[car_mask].max().item())
            nc = ~car_mask
            nc_best = (
                float(scores[nc].max().item()) if bool(nc.any().item()) else -1e9
            )
            if c_best >= nc_best + float(margin):
                R_b[n, K - 1, j] = minor_allele
                n_tx += 1
    if n_tx > 0:
        print(f"  rare_topk_transplant: sites_written={n_tx} slot=K-1")
    return R_b


def rare_uncov_allele_fill(
    hat: torch.Tensor,
    R: torch.Tensor,
    ref_full: torch.Tensor,
    obs: torch.Tensor,
    M_chip: torch.Tensor,
    site_maf: torch.Tensor,
    maf_max: float,
    ginc_params: Optional[Dict[str, Any]] = None,
    cover_mask: Optional[torch.Tensor] = None,
    gamma: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """IBD-gated rare minor calls (uncovered TopK or failed major decode).

    Pasting the panel minor for every rare gap over-calls ALT. Call minor only
    if the best full-panel **carrier** matches the target's chip better than
    the best **non-carrier** by a margin (local window).

    Candidates:
      1) gap + rare + TopK has no usable minor carrier (classic uncover;
         ``cover_mask`` / ``gamma`` ignore dump haps with no γ mass)
      2) gap + rare + hat is major + panel has a carrier (rescue failed MAP)

    Env: ``GINC_LS_RARE_UNCOV_RADIUS``, ``GINC_LS_RARE_UNCOV_MARGIN``,
    ``GINC_LS_RARE_UNCOV_RESCUE`` (default 0; hotspot over-called when on),
    ``GINC_LS_RARE_UNCOV_RADIUS_ULTRA`` / ``GINC_LS_RARE_UNCOV_MAF_ULTRA``
    (wider IBD window for ultra-rare sites; rare alleles hitch longer haplotypes),
    ``GINC_LS_RARE_UNCOV_CHIP_MAF_POW`` (weight typed chip sites ∝ MAF^{-pow}),
    ``GINC_LS_RARE_UNCOV_DIST_POW`` (weight ∝ (1+|Δsite|)^{-pow} toward locus),
    ``GINC_LS_RARE_UNCOV_SOFT`` / ``GINC_LS_RARE_UNCOV_SOFT_TAU`` (sigmoid
    dosage from carrier−noncarrier IBD gap instead of hard minor paste).
    """
    if R.dim() == 2:
        R_b = R.unsqueeze(0).expand(hat.shape[0], -1, -1)
    else:
        R_b = R
    N, _K, D = R_b.shape
    H = int(ref_full.shape[0])
    maf = site_maf.to(device=hat.device, dtype=torch.float32).view(-1)
    rare = maf <= float(maf_max)
    if not bool(rare.any().item()):
        return hat
    gp = ginc_params or {}
    # Alliance block-2 crash: LS FB leaves ~76 GiB on the GPU, then uncov
    # allocated one (N,H) per ultra site (DIST_POW>0). Always finish uncov
    # on CPU — same scores, no extra GPU peak.
    if hat.is_cuda and not gp.get("_uncov_cpu_done"):
        torch.cuda.empty_cache()
        cpu_gp = dict(gp)
        cpu_gp["_uncov_cpu_done"] = True
        filled = rare_uncov_allele_fill(
            hat.detach().cpu(),
            R.detach().cpu(),
            ref_full.detach().cpu(),
            obs.detach().cpu(),
            M_chip.detach().cpu(),
            site_maf.detach().cpu(),
            maf_max,
            ginc_params=cpu_gp,
            cover_mask=(
                None if cover_mask is None else cover_mask.detach().cpu()
            ),
            gamma=None if gamma is None else gamma.detach().cpu(),
        )
        return filled.to(device=hat.device, dtype=hat.dtype)
    if "ls_rare_uncov_radius" in gp:
        radius = float(gp["ls_rare_uncov_radius"])
    else:
        radius = _env_float("GINC_LS_RARE_UNCOV_RADIUS", 64.0)
    if "ls_rare_uncov_radius_ultra" in gp:
        radius_ultra = float(gp["ls_rare_uncov_radius_ultra"])
    else:
        radius_ultra = _env_float("GINC_LS_RARE_UNCOV_RADIUS_ULTRA", radius)
    if "ls_rare_uncov_maf_ultra" in gp:
        maf_ultra = float(gp["ls_rare_uncov_maf_ultra"])
    else:
        maf_ultra = _env_float("GINC_LS_RARE_UNCOV_MAF_ULTRA", 0.01)
    if "ls_rare_uncov_margin" in gp:
        margin = float(gp["ls_rare_uncov_margin"])
    else:
        margin = _env_float("GINC_LS_RARE_UNCOV_MARGIN", 0.0)
    if "ls_rare_uncov_chip_maf_pow" in gp:
        chip_maf_pow = float(gp["ls_rare_uncov_chip_maf_pow"])
    else:
        chip_maf_pow = _env_float("GINC_LS_RARE_UNCOV_CHIP_MAF_POW", 0.0)
    if "ls_rare_uncov_dist_pow" in gp:
        dist_pow = float(gp["ls_rare_uncov_dist_pow"])
    else:
        dist_pow = _env_float("GINC_LS_RARE_UNCOV_DIST_POW", 0.0)
    if "ls_rare_uncov_soft" in gp:
        soft = bool(gp["ls_rare_uncov_soft"])
    else:
        soft_raw = os.environ.get("GINC_LS_RARE_UNCOV_SOFT", "0")
        soft = str(soft_raw).strip().lower() in ("1", "true", "yes", "on")
    if "ls_rare_uncov_soft_tau" in gp:
        soft_tau = float(gp["ls_rare_uncov_soft_tau"])
    else:
        soft_tau = _env_float("GINC_LS_RARE_UNCOV_SOFT_TAU", 1.0)
    soft_tau = max(1e-6, float(soft_tau))
    if "ls_rare_uncov_rescue" in gp:
        rescue = bool(gp["ls_rare_uncov_rescue"])
    else:
        rescue_raw = os.environ.get("GINC_LS_RARE_UNCOV_RESCUE", "0")
        rescue = str(rescue_raw).strip().lower() in ("1", "true", "yes", "on")
    if "ls_rare_mmse" in gp and gp["ls_rare_mmse"] != "":
        mmse_raw = gp["ls_rare_mmse"]
        if isinstance(mmse_raw, str):
            mmse_on = mmse_raw.strip().lower() in ("1", "true", "yes", "on")
        else:
            mmse_on = bool(mmse_raw)
    else:
        mmse_raw = os.environ.get("GINC_LS_RARE_MMSE", "0")
        mmse_on = str(mmse_raw).strip().lower() in ("1", "true", "yes", "on")
    if "ls_rare_uncov_rescue_covered" in gp and gp["ls_rare_uncov_rescue_covered"] != "":
        rc_raw = gp["ls_rare_uncov_rescue_covered"]
        if isinstance(rc_raw, str):
            rescue_covered = rc_raw.strip().lower() in ("1", "true", "yes", "on")
        else:
            rescue_covered = bool(rc_raw)
    else:
        env_rc = os.environ.get("GINC_LS_RARE_UNCOV_RESCUE_COVERED", "")
        if env_rc.strip() != "":
            rescue_covered = env_rc.strip().lower() in ("1", "true", "yes", "on")
        else:
            # Job C soft MMSE: do not hard-paste over covered soft DS.
            # Presence cover + RESCUE_COVERED=1 lifted HLA leftovers but hurt
            # HGDP hotspot mean (0.91→0.87) — Ideal keeps this off; A/B via env.
            rescue_covered = bool(rescue) and not mmse_on
    if "ls_rare_uncov_carrier_bonus" in gp:
        carrier_bonus = float(gp["ls_rare_uncov_carrier_bonus"])
    else:
        carrier_bonus = _env_float("GINC_LS_RARE_UNCOV_CARRIER_BONUS", 0.0)
    if "ls_rare_uncov_nc_quantile" in gp:
        nc_quantile = float(gp["ls_rare_uncov_nc_quantile"])
    else:
        nc_quantile = _env_float("GINC_LS_RARE_UNCOV_NC_QUANTILE", 1.0)
    if "ls_rare_uncov_nc_pool" in gp:
        nc_pool = str(gp["ls_rare_uncov_nc_pool"]).strip().lower()
    else:
        nc_pool = os.environ.get("GINC_LS_RARE_UNCOV_NC_POOL", "panel").strip().lower()
    paf = coerce_panel_site_af(gp.get("panel_site_af"), D, hat.device)
    af = ref_full.float().mean(dim=0) if paf is None else paf
    minor_is_one = af <= 0.5
    cover_all = cover_mask
    if cover_all is None and gamma is not None:
        cover_all = topk_minor_cover_mask(
            R_b, maf, maf_max, panel_af=paf, gamma=gamma
        )
    if cover_all is not None:
        cover_all = cover_all.to(device=hat.device)
        if cover_all.dim() == 1:
            cover_all = cover_all.unsqueeze(0)
        if int(cover_all.shape[-1]) != D or int(cover_all.shape[0]) != N:
            cover_all = None
    gap = M_chip < 0.5
    out = hat.clone()
    obs01 = (obs >= 0.5).to(dtype=torch.float32)
    chip = (M_chip > 0.5).to(dtype=torch.float32)
    ref01 = (ref_full >= 0.5).to(dtype=torch.float32)
    R01 = (R_b >= 0.5).to(dtype=torch.float32)
    hat01 = (out >= 0.5).to(dtype=torch.float32)

    n_minor = 0
    n_cand = 0
    n_rescue = 0
    n_ultra = 0
    n_soft = 0

    def _nc_ref(scores: torch.Tensor, nc_mask: torch.Tensor) -> float:
        if not bool(nc_mask.any().item()):
            return -1e9
        nc_scores = scores[nc_mask]
        q = float(nc_quantile)
        if 0.0 < q < 1.0:
            return float(torch.quantile(nc_scores.float(), q).item())
        return float(nc_scores.max().item())

    def _nc_best(
        n: int,
        j: int,
        minor_allele: float,
        panel_scores: torch.Tensor,
        car_mask: torch.Tensor,
        topk_scores: Optional[torch.Tensor],
    ) -> float:
        panel_nc = _nc_ref(panel_scores, ~car_mask)
        if nc_pool != "topk" or topk_scores is None:
            return panel_nc
        if float(minor_allele) >= 0.5:
            topk_nc = R01[n, :, j] < 0.5
        else:
            topk_nc = R01[n, :, j] >= 0.5
        if not bool(topk_nc.any().item()):
            return panel_nc
        return _nc_ref(topk_scores[n], topk_nc)

    def _site_weights(lo: int, hi: int, j_center: int) -> torch.Tensor:
        w_site = torch.ones(hi - lo, device=hat.device, dtype=torch.float32)
        if float(chip_maf_pow) > 0.0:
            w_site = w_site * (maf[lo:hi].clamp_min(1e-6) ** (-float(chip_maf_pow)))
        if float(dist_pow) > 0.0:
            dist = torch.arange(lo, hi, device=hat.device, dtype=torch.float32)
            w_site = w_site * (
                (1.0 + (dist - float(j_center)).abs()) ** (-float(dist_pow))
            )
        return w_site

    def _agree_topk_window(lo: int, hi: int, j_center: int) -> torch.Tensor:
        """Chip-IBD of current TopK donors (N,K) — competitor pool when nc_pool=topk."""
        chip_w = chip[:, lo:hi]
        obs_w = obs01[:, lo:hi]
        w_site = _site_weights(lo, hi, j_center)
        site_w = chip_w * w_site.unsqueeze(0)
        block = R01[:, :, lo:hi]
        match = block * obs_w.unsqueeze(1) + (1.0 - block) * (
            1.0 - obs_w.unsqueeze(1)
        )
        return (match * site_w.unsqueeze(1)).sum(dim=-1)

    def _agree_for_window(
        lo: int,
        hi: int,
        j_center: int,
    ) -> torch.Tensor:
        """Weighted typed-site match (N,H) via two GEMMs; chip columns only."""
        return weighted_chip_panel_agree(
            obs01,
            chip,
            ref01,
            maf,
            lo,
            hi,
            j_center,
            chip_maf_pow,
            dist_pow,
        )

    def _agree_for_centers(lo: int, hi: int, js: torch.Tensor) -> torch.Tensor:
        """(B,N,H) — same per-center scores as ``_agree_for_window``."""
        return weighted_chip_panel_agree(
            obs01,
            chip,
            ref01,
            maf,
            lo,
            hi,
            js,
            chip_maf_pow,
            dist_pow,
        )

    # Collect rare sites that need a fill decision (Alliance: avoid empty work).
    jobs = []
    for j in range(D):
        if not bool(rare[j].item()):
            continue
        want_one = bool(minor_is_one[j].item())
        if want_one:
            topk_has = (R01[:, :, j] >= 0.5).any(dim=1)
            carrier = ref01[:, j] >= 0.5
            minor_allele = 1.0
            major_allele = 0.0
            hat_is_major = hat01[:, j] < 0.5
        else:
            topk_has = (R01[:, :, j] < 0.5).any(dim=1)
            carrier = ref01[:, j] < 0.5
            minor_allele = 0.0
            major_allele = 1.0
            hat_is_major = hat01[:, j] >= 0.5
        if cover_all is not None:
            topk_has = cover_all[:, j].to(dtype=torch.bool)
        if not bool(carrier.any().item()):
            continue
        uncover = gap[:, j] & (~topk_has)
        if rescue_covered:
            need = uncover | (gap[:, j] & hat_is_major & topk_has)
        else:
            need = uncover
        if not bool(need.any().item()):
            continue
        use_ultra = float(maf[j].item()) <= float(maf_ultra)
        radius_i = int(radius_ultra if use_ultra else radius)
        lo = 0 if radius_i <= 0 else max(0, j - radius_i)
        hi = D if radius_i <= 0 else min(D, j + radius_i + 1)
        jobs.append(
            (
                j,
                need,
                carrier,
                topk_has,
                hat_is_major,
                minor_allele,
                major_allele,
                use_ultra,
                lo,
                hi,
            )
        )

    def _apply_uncov_job(job, agree: torch.Tensor, agree_k: Optional[torch.Tensor]) -> None:
        nonlocal n_cand, n_ultra, n_minor, n_soft, n_rescue
        (
            j,
            need,
            carrier,
            topk_has,
            hat_is_major,
            minor_allele,
            major_allele,
            use_ultra,
            _lo,
            _hi,
        ) = job
        n_cand += int(need.sum().item())
        if use_ultra:
            n_ultra += int(need.sum().item())
        car_mask = carrier.to(dtype=torch.bool)
        for n in need.nonzero(as_tuple=False).view(-1).tolist():
            scores = agree[n]
            c_best = float(scores[car_mask].max().item()) + float(carrier_bonus)
            nc_best = _nc_best(
                n, int(j), float(minor_allele), scores, car_mask, agree_k
            )
            delta = c_best - nc_best
            if soft:
                p_car = 1.0 / (1.0 + math.exp(-delta / soft_tau))
                out[n, j] = float(minor_allele) * p_car + float(major_allele) * (
                    1.0 - p_car
                )
                n_soft += 1
                if p_car >= 0.5:
                    n_minor += 1
            elif c_best >= nc_best + float(margin):
                was_rescue = bool(topk_has[n].item()) and bool(
                    hat_is_major[n].item()
                )
                out[n, j] = minor_allele
                n_minor += 1
                if was_rescue:
                    n_rescue += 1

    # Full-block ultra (radius<=0): one (N,H) when dist_pow=0; else batched
    # (B,N,H) GEMMs (Alliance: thousands of rares × one GEMM/site was hour-scale).
    ultra_jobs = [t for t in jobs if int(t[8]) == 0 and int(t[9]) == D]
    other_jobs = [t for t in jobs if not (int(t[8]) == 0 and int(t[9]) == D)]
    agree_batch_used = 0

    if ultra_jobs:
        lo, hi = 0, D
        if float(dist_pow) <= 0.0:
            agree_acc = _agree_for_window(lo, hi, 0)
            agree_k = (
                _agree_topk_window(lo, hi, 0) if nc_pool == "topk" else None
            )
            for job in ultra_jobs:
                _apply_uncov_job(job, agree_acc, agree_k)
            del agree_acc
            agree_batch_used = 1
        else:
            agree_batch_used = resolve_uncov_agree_batch(len(ultra_jobs), N, H, gp)
            for s in range(0, len(ultra_jobs), agree_batch_used):
                sl = ultra_jobs[s : s + agree_batch_used]
                js = torch.tensor(
                    [int(t[0]) for t in sl],
                    device=hat.device,
                    dtype=torch.long,
                )
                agree_b = _agree_for_centers(lo, hi, js)
                for bi, job in enumerate(sl):
                    agree_k = (
                        _agree_topk_window(lo, hi, int(job[0]))
                        if nc_pool == "topk"
                        else None
                    )
                    _apply_uncov_job(job, agree_b[bi], agree_k)
                del agree_b

    # Cache agree for repeated (lo,hi) when dist_pow==0 (local radius sites).
    agree_cache = {}
    for (
        j,
        need,
        carrier,
        topk_has,
        hat_is_major,
        minor_allele,
        major_allele,
        use_ultra,
        lo,
        hi,
    ) in other_jobs:
        n_cand += int(need.sum().item())
        if use_ultra:
            n_ultra += int(need.sum().item())
        if float(dist_pow) <= 0.0:
            key = (int(lo), int(hi))
            if key not in agree_cache:
                agree_cache[key] = _agree_for_window(lo, hi, j)
            agree = agree_cache[key]
        else:
            agree = _agree_for_window(lo, hi, j)
        agree_k = _agree_topk_window(lo, hi, j) if nc_pool == "topk" else None
        car_mask = carrier.to(dtype=torch.bool)
        for n in need.nonzero(as_tuple=False).view(-1).tolist():
            scores = agree[n]
            c_best = float(scores[car_mask].max().item()) + float(carrier_bonus)
            nc_best = _nc_best(
                n, int(j), float(minor_allele), scores, car_mask, agree_k
            )
            delta = c_best - nc_best
            if soft:
                p_car = 1.0 / (1.0 + math.exp(-delta / soft_tau))
                out[n, j] = float(minor_allele) * p_car + float(major_allele) * (
                    1.0 - p_car
                )
                n_soft += 1
                if p_car >= 0.5:
                    n_minor += 1
            elif c_best >= nc_best + float(margin):
                was_rescue = bool(topk_has[n].item()) and bool(hat_is_major[n].item())
                out[n, j] = minor_allele
                n_minor += 1
                if was_rescue:
                    n_rescue += 1
    if n_cand > 0:
        print(
            f"  rare_uncov_fill: candidates={n_cand} minor_calls={n_minor} "
            f"rescue={n_rescue} ultra_cands={n_ultra} soft={n_soft} "
            f"radius={int(radius)} radius_ultra={int(radius_ultra)} "
            f"maf_ultra={maf_ultra} margin={margin} "
            f"chip_maf_pow={chip_maf_pow} dist_pow={dist_pow} "
            f"soft_mode={int(soft)} tau={soft_tau} "
            f"car_bonus={carrier_bonus} nc_q={nc_quantile} nc_pool={nc_pool} "
            f"agree_batch={agree_batch_used} rescue_covered={int(rescue_covered)}"
        )
    return out


def resolve_rare_hmm_k_pick(
    gp: Optional[Dict[str, Any]],
    *,
    h: int,
    slots: int,
) -> int:
    """Carrier-rank pool size for ``append_rare_carrier_hmm_states``.

    ``0`` / unset → full panel ``H``. Env ``GINC_LS_RARE_HMM_K_PICK`` wins when
    ``ginc_params['ls_rare_hmm_k_pick']`` is missing or ≤0 (setdefault 0 used
    to block the env — Ideal **21494809** logged ``k_pick=5008``).
    """
    gp = gp or {}
    raw = gp.get("ls_rare_hmm_k_pick")
    try:
        cap = int(float(raw)) if raw is not None and raw != "" else 0
    except (TypeError, ValueError):
        cap = 0
    if cap <= 0:
        try:
            cap = int(float(os.environ.get("GINC_LS_RARE_HMM_K_PICK", "0") or 0))
        except (TypeError, ValueError):
            cap = 0
    if cap <= 0:
        return min(int(h), max(int(slots), int(h)))
    return max(int(slots), min(int(h), int(cap)))


def resolve_rare_hmm_agree_device(
    ginc_params: Optional[Dict[str, Any]] = None,
) -> torch.device:
    """Device for rare_hmm ``agree sites`` GEMMs (fill still on ``R.device``).

    Empty / ``auto`` → CUDA when available. ``cpu`` forces host; ``cuda`` /
    ``gpu`` request CUDA and fall back to CPU if unavailable. Env
    ``GINC_LS_RARE_HMM_AGREE_DEVICE``; param ``ls_rare_hmm_agree_device``.
    """
    gp = ginc_params or {}
    raw = gp.get("ls_rare_hmm_agree_device")
    if raw is None or raw == "":
        raw = os.environ.get("GINC_LS_RARE_HMM_AGREE_DEVICE", "")
    s = str(raw).strip().lower() if raw is not None else ""
    if s in ("cpu", "host"):
        return torch.device("cpu")
    want_cuda = s in ("cuda", "gpu") or s in ("", "auto")
    if want_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def resolve_rare_hmm_agree_sparse(
    ginc_params: Optional[Dict[str, Any]] = None,
    *,
    vs_nc: bool,
) -> bool:
    """Score only rare-carrier panel rows in agree GEMMs.

    Safe / equivalent when ``VS_NC=0`` (Ideal carrier-rank): non-carriers never
    enter ``win``. Forced off when ``VS_NC=1`` (need full-H scores for nc gate).
    Env ``GINC_LS_RARE_HMM_AGREE_SPARSE`` (default on); param
    ``ls_rare_hmm_agree_sparse``.
    """
    if vs_nc:
        return False
    gp = ginc_params or {}
    raw = gp.get("ls_rare_hmm_agree_sparse")
    if raw is None or raw == "":
        raw = os.environ.get("GINC_LS_RARE_HMM_AGREE_SPARSE", "1")
    if isinstance(raw, str):
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(raw)


def append_rare_carrier_hmm_states(
    R: torch.Tensor,
    ref_full: torch.Tensor,
    obs: torch.Tensor,
    M_chip: torch.Tensor,
    site_maf: torch.Tensor,
    maf_max: float,
    n_slots: int,
    ginc_params: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """Grow TopK with per-target chip-IBD rare-carrier haplotypes (LS states).

    Beagle / IMPUTE5 / Minimac keep rare carriers in the HMM so γ can select
    them. Ideal TopK often has no carrier; this appends ``n_slots`` extra
    states instead of relying only on post-hoc uncov paste.
    """
    slots = max(0, int(n_slots))
    if slots <= 0:
        return R
    if R.dim() == 2:
        r_b = R.unsqueeze(0).expand(obs.shape[0], -1, -1).contiguous()
    else:
        r_b = R.contiguous()
    n_t, k0, d = r_b.shape
    ref = ref_full.to(device=r_b.device, dtype=torch.float32)
    h = int(ref.shape[0])
    if h < 1 or d < 1 or int(ref.shape[1]) != d:
        return r_b
    maf = site_maf.to(device=r_b.device, dtype=torch.float32).view(-1)
    if int(maf.numel()) != d:
        return r_b
    rare = maf <= float(maf_max)
    if not bool(rare.any().item()):
        return r_b
    gp = ginc_params or {}
    paf = coerce_panel_site_af(gp.get("panel_site_af"), d, r_b.device)
    af = ref.mean(dim=0) if paf is None else paf
    minor_is_one = af <= 0.5
    ref01 = (ref >= 0.5).to(dtype=torch.float32)
    hap_minor = torch.where(
        minor_is_one.unsqueeze(0), ref01 >= 0.5, ref01 < 0.5
    )
    if "ls_rare_uncov_chip_maf_pow" in gp:
        chip_maf_pow = float(gp["ls_rare_uncov_chip_maf_pow"])
    else:
        chip_maf_pow = _env_float("GINC_LS_RARE_UNCOV_CHIP_MAF_POW", 0.0)
    if "ls_rare_uncov_dist_pow" in gp:
        dist_pow = float(gp["ls_rare_uncov_dist_pow"])
    else:
        dist_pow = _env_float("GINC_LS_RARE_UNCOV_DIST_POW", 0.0)
    if "ls_rare_uncov_radius" in gp and gp["ls_rare_uncov_radius"] not in (None, ""):
        radius = float(gp["ls_rare_uncov_radius"])
    else:
        radius = _env_float("GINC_LS_RARE_UNCOV_RADIUS", 0.0)
    if "ls_rare_uncov_radius_ultra" in gp and gp["ls_rare_uncov_radius_ultra"] not in (
        None,
        "",
    ):
        radius_ultra = float(gp["ls_rare_uncov_radius_ultra"])
    else:
        radius_ultra = _env_float("GINC_LS_RARE_UNCOV_RADIUS_ULTRA", radius)
    if "ls_rare_uncov_maf_ultra" in gp and gp["ls_rare_uncov_maf_ultra"] not in (
        None,
        "",
    ):
        maf_ultra = float(gp["ls_rare_uncov_maf_ultra"])
    else:
        maf_ultra = _env_float("GINC_LS_RARE_UNCOV_MAF_ULTRA", 0.01)
    obs01 = (obs >= 0.5).to(device=r_b.device, dtype=torch.float32)
    chip = (M_chip > 0.5).to(device=r_b.device, dtype=torch.float32)
    # Carriers of *untyped* rare minors only (typed rare AF is already observed).
    rare_gap = rare.unsqueeze(0) & (chip < 0.5)
    if not bool(rare_gap.any().item()):
        return r_b
    carry_th = rare_gap.to(dtype=torch.float32).matmul(
        hap_minor.to(dtype=torch.float32).transpose(0, 1)
    ) > 0.5
    if not bool(carry_th.any().item()):
        return r_b
    if "ls_rare_uncov_margin" in gp:
        margin = float(gp["ls_rare_uncov_margin"])
    else:
        margin = _env_float("GINC_LS_RARE_UNCOV_MARGIN", 0.0)
    vs_nc = resolve_rare_hmm_vs_nc(gp)
    agree_sparse = resolve_rare_hmm_agree_sparse(gp, vs_nc=vs_nc)
    host = r_b.device
    agree_dev = resolve_rare_hmm_agree_device(gp)
    extra = torch.zeros(n_t, slots, d, device=host, dtype=r_b.dtype)
    n_filled = 0
    used_counts: list = []
    # Rank enough panel rows to skip TopK duplicates; full H is correct but
    # O(N·H log H) per call. Cap via params/env (0 / unset = full H).
    k_pick = resolve_rare_hmm_k_pick(gp, h=h, slots=slots)
    gate_note = "IBD gate" if vs_nc else "carrier-rank"
    t_rh0 = time.perf_counter()
    # Agree GEMMs on GPU when available (R / fill stay on host to avoid OOM).
    if agree_dev != host:
        obs01_a = obs01.to(device=agree_dev, non_blocking=True)
        chip_a = chip.to(device=agree_dev, non_blocking=True)
        ref01_a = ref01.to(device=agree_dev, non_blocking=True)
        maf_a = maf.to(device=agree_dev, non_blocking=True)
        hap_minor_a = hap_minor.to(device=agree_dev, non_blocking=True)
        carry_th_a = carry_th.to(device=agree_dev, non_blocking=True)
        rare_a = rare.to(device=agree_dev, non_blocking=True)
        rare_gap_a = rare_gap.to(device=agree_dev, non_blocking=True)
    else:
        obs01_a = obs01
        chip_a = chip
        ref01_a = ref01
        maf_a = maf
        hap_minor_a = hap_minor
        carry_th_a = carry_th
        rare_a = rare
        rare_gap_a = rare_gap
    print(
        f"  rare_hmm_states: start N={n_t} H={h} D={d} slots={slots} "
        f"k_pick={k_pick} agree_device={agree_dev} sparse={int(agree_sparse)} "
        f"({gate_note}; progress below)",
        flush=True,
    )
    # Progress cadence from params/env (0 = auto ≈ 5 ticks over N).
    _log_every_raw = gp.get("ls_rare_hmm_log_every")
    if _log_every_raw is None or _log_every_raw == "":
        _log_every_raw = os.environ.get("GINC_LS_RARE_HMM_LOG_EVERY", "0")
    try:
        _log_every = int(float(_log_every_raw))
    except (TypeError, ValueError):
        _log_every = 0
    if _log_every <= 0:
        _log_every = max(1, int(n_t) // 5)
    # Match uncov: mid-rare uses RADIUS; ultra uses RADIUS_ULTRA
    # (Ideal 0 = full-block IBD). Old code always hard-masked to RADIUS
    # and starved HMM states when chip was farther than 64 sites.
    gate_note = "local IBD" if vs_nc else "local carrier-rank"
    rare_js = []
    car_rows = []
    radius_js = []
    for j in rare_a.nonzero(as_tuple=False).view(-1).tolist():
        if not bool(rare_gap_a[:, int(j)].any().item()):
            continue
        car_j = hap_minor_a[:, int(j)]
        if not bool(car_j.any().item()):
            continue
        use_ultra = float(maf_a[int(j)].item()) <= float(maf_ultra)
        radius_i = float(radius_ultra if use_ultra else radius)
        rare_js.append(int(j))
        car_rows.append(car_j)
        radius_js.append(radius_i)
    if not rare_js:
        if agree_dev.type == "cuda":
            del obs01_a, chip_a, ref01_a, maf_a, hap_minor_a, carry_th_a
            del rare_a, rare_gap_a
            torch.cuda.empty_cache()
        return r_b
    js = torch.tensor(rare_js, device=agree_dev, dtype=torch.long)
    rad = torch.tensor(radius_js, device=agree_dev, dtype=torch.float32)
    car_bh = torch.stack(car_rows, dim=0)
    best = torch.full((n_t, h), -1e9, device=agree_dev)
    eligible = torch.zeros(n_t, h, dtype=torch.bool, device=agree_dev)
    n_j = int(js.numel())
    bsz = resolve_uncov_agree_batch(n_j, n_t, h, gp)
    for start in range(0, n_j, bsz):
        if start > 0 and (start // bsz) % max(1, (n_j // bsz) // 5 or 1) == 0:
            print(
                f"  rare_hmm_states: agree sites {start}/{n_j} "
                f"elapsed={time.perf_counter() - t_rh0:.1f}s "
                f"device={agree_dev} sparse={int(agree_sparse)}",
                flush=True,
            )
        sl = slice(start, start + bsz)
        js_b = js[sl]
        rad_b = rad[sl]
        # Batch agree needs one dist_radius; split ultra (full) vs local.
        ultra_m = rad_b <= 0.0
        for is_ultra, mask_b in ((True, ultra_m), (False, ~ultra_m)):
            if not bool(mask_b.any().item()):
                continue
            idx_b = mask_b.nonzero(as_tuple=False).view(-1)
            js_g = js_b.index_select(0, idx_b)
            rad_g = rad_b.index_select(0, idx_b)
            dist_r = 0.0 if is_ultra else float(rad_g.max().item())
            car_b = car_bh[sl].index_select(0, idx_b).to(dtype=torch.bool)
            if is_ultra or dist_r <= 0.0:
                has_chip = (
                    chip_a.any(dim=1).unsqueeze(0).expand(int(js_g.numel()), -1)
                )
            else:
                pos = torch.arange(d, device=agree_dev, dtype=torch.float32)
                # Per-center radius (may differ within local group).
                near = (
                    pos.unsqueeze(0) - js_g.to(dtype=torch.float32).unsqueeze(1)
                ).abs() <= rad_g.unsqueeze(1)
                has_chip = (
                    chip_a.unsqueeze(0) * near.unsqueeze(1)
                ).sum(dim=-1) > 0
            if agree_sparse:
                # VS_NC=0: only carrier columns; scatter back to full H.
                hap_idx = car_b.any(dim=0).nonzero(as_tuple=False).reshape(-1)
                if int(hap_idx.numel()) < 1:
                    continue
                ref_sub = ref01_a.index_select(0, hap_idx)
                agree_sub = weighted_chip_panel_agree(
                    obs01_a,
                    chip_a,
                    ref_sub,
                    maf_a,
                    0,
                    d,
                    js_g,
                    chip_maf_pow,
                    dist_pow,
                    dist_radius=dist_r,
                )
                car_sub = car_b.index_select(1, hap_idx)
                win_sub = car_sub.unsqueeze(1) & has_chip.unsqueeze(-1)
                sc_sub = agree_sub.masked_fill(~win_sub, -1e9)
                sc_n = sc_sub.max(dim=0).values
                best_cols = best.index_select(1, hap_idx)
                best.index_copy_(1, hap_idx, torch.maximum(best_cols, sc_n))
                elig_sub = win_sub.any(dim=0)
                elig_cols = eligible.index_select(1, hap_idx)
                eligible.index_copy_(1, hap_idx, elig_cols | elig_sub)
            else:
                agree_b = weighted_chip_panel_agree(
                    obs01_a,
                    chip_a,
                    ref01_a,
                    maf_a,
                    0,
                    d,
                    js_g,
                    chip_maf_pow,
                    dist_pow,
                    dist_radius=dist_r,
                )
                if vs_nc:
                    nc = agree_b.masked_fill(
                        car_b.unsqueeze(1), -1e9
                    ).max(dim=-1).values
                    # Local DIST_POW: strict > avoids false ties.
                    # Ultra/full-block: same >= as uncov.
                    if is_ultra or dist_r <= 0.0:
                        ibd_ok = agree_b >= (
                            nc.unsqueeze(-1) + float(margin)
                        )
                    else:
                        ibd_ok = agree_b > (
                            nc.unsqueeze(-1) + float(margin)
                        )
                    win = (
                        car_b.unsqueeze(1)
                        & has_chip.unsqueeze(-1)
                        & ibd_ok
                    )
                else:
                    win = car_b.unsqueeze(1) & has_chip.unsqueeze(-1)
                sc = agree_b.masked_fill(~win, -1e9)
                best = torch.maximum(best, sc.max(dim=0).values)
                eligible = eligible | win.any(dim=0)
    pick_vals = best.masked_fill(~eligible, -1e9)
    pick_nc = torch.zeros(n_t, device=agree_dev)
    # Fill / TopK stay on host (R_work CPU for Alliance OOM); sync agree first.
    if pick_vals.device != host:
        pick_vals = pick_vals.to(device=host)
        pick_nc = pick_nc.to(device=host)
    if agree_dev.type == "cuda":
        del obs01_a, chip_a, ref01_a, maf_a, hap_minor_a, carry_th_a
        del rare_a, rare_gap_a
        if "agree_raw" in locals():
            del agree_raw
        if "agree" in locals():
            del agree
        if "nc_agree" in locals():
            del nc_agree
        if "best" in locals():
            del best
        if "eligible" in locals():
            del eligible
        if "car_bh" in locals():
            del car_bh
        torch.cuda.empty_cache()
    print(
        f"  rare_hmm_states: agree_rank done in {time.perf_counter() - t_rh0:.1f}s "
        f"agree_device={agree_dev} sparse={int(agree_sparse)} — filling slots "
        f"over N={n_t} (batched topk k_pick={k_pick})",
        flush=True,
    )
    vals_all, idx_all = torch.topk(pick_vals, k=k_pick, dim=1, largest=True)
    for ti in range(n_t):
        if ti > 0 and ti % _log_every == 0:
            print(
                f"  rare_hmm_states: fill {ti}/{n_t} "
                f"elapsed={time.perf_counter() - t_rh0:.1f}s "
                f"mean_filled_so_far={n_filled / max(ti, 1):.2f}",
                flush=True,
            )
        vals = vals_all[ti]
        idx = idx_all[ti]
        used = 0
        nc = float(pick_nc[ti].item())
        for i in range(int(idx.numel())):
            sc = float(vals[i].item())
            if sc <= -1e8:
                break
            # Same IBD gate as uncov when vs_nc on; carrier-rank skips nc test.
            if (
                vs_nc
                and float(dist_pow) <= 0.0
                and sc < nc + float(margin)
            ):
                continue
            cand = ref[int(idx[i].item())]
            already = (r_b[ti] - cand.unsqueeze(0)).abs().sum(dim=-1) < 1e-5
            if bool(already.any().item()):
                continue
            if used > 0:
                dup = (extra[ti, :used] - cand.unsqueeze(0)).abs().sum(dim=-1) < 1e-5
                if bool(dup.any().item()):
                    continue
            extra[ti, used] = cand
            used += 1
            if used >= slots:
                break
        used_counts.append(used)
        n_filled += used
    if n_filled == 0:
        if isinstance(gp, dict):
            gp.pop("_rare_hmm_used", None)
            gp.pop("_rare_hmm_k0", None)
            gp.pop("_rare_hmm_max_u", None)
        print(
            f"  rare_hmm_states: slots={slots} mean_filled=0.00 k={k0} ({gate_note})"
        )
        return r_b
    # Soft+bridge: never pad unused slots with TopK[-1] majors or last-fill
    # rare twins (FB absorbs rare γ then post-mask discards it). Empty→zeros;
    # emit mask + γ fold/zero keep Prefer-DS mass on real fills.
    max_u = max(int(u) for u in used_counts)
    packed = torch.zeros(n_t, max_u, d, device=r_b.device, dtype=r_b.dtype)
    for ti in range(n_t):
        u = int(used_counts[ti])
        if u < 1:
            continue
        packed[ti, :u] = extra[ti, :u]
    out = torch.cat([r_b, packed], dim=1)
    # Drop ranking temps before LS FB (21493481 OOM ~160G right after fill).
    del extra, packed, vals_all, idx_all, pick_vals, pick_nc
    if "agree_raw" in locals():
        del agree_raw
    if "agree" in locals():
        del agree
    if "nc_agree" in locals():
        del nc_agree
    gc.collect()
    if isinstance(gp, dict):
        gp["_rare_hmm_used"] = list(used_counts)
        gp["_rare_hmm_k0"] = int(k0)
        gp["_rare_hmm_max_u"] = int(max_u)
    print(
        f"  rare_hmm_states: slots={slots} "
        f"mean_filled={n_filled / max(n_t, 1):.2f} max_u={max_u} "
        f"k={k0}->{int(out.shape[1])} ({gate_note}) "
        f"elapsed={time.perf_counter() - t_rh0:.1f}s",
        flush=True,
    )
    return out


def _mask_empty_rare_hmm_emit(
    log_e: torch.Tensor,
    params: Dict[str, Any],
    batch_lo: int,
    batch_hi: int,
) -> torch.Tensor:
    """Set -inf emit on unused STATE_SLOTS so FB/bridge cannot steal Prefer-DS γ."""
    used_all = params.get("_rare_hmm_used")
    k0 = params.get("_rare_hmm_k0")
    max_u = params.get("_rare_hmm_max_u")
    if used_all is None or k0 is None or max_u is None or int(max_u) < 1:
        return log_e
    k0_i = int(k0)
    max_u_i = int(max_u)
    if int(log_e.shape[1]) != k0_i + max_u_i:
        return log_e
    out = log_e
    for li, gi in enumerate(range(int(batch_lo), int(batch_hi))):
        u = int(used_all[gi]) if gi < len(used_all) else 0
        if u < max_u_i:
            if out is log_e:
                out = log_e.clone()
            out[li, k0_i + u :, ...] = -1e30
    return out


def _mask_pbwt_pad_emit(
    log_e: torch.Tensor,
    params: Dict[str, Any],
    batch_lo: int,
    batch_hi: int,
) -> torch.Tensor:
    """-inf emit on batch-aligned duplicate TopK pads (Prefer-DS γ).

    ``pad_rep_haps_to_k`` repeats the last donor so torch.cat works when union
    K differs across target batches; those clones must not split soft γ.
    """
    k_real = params.get("_pbwt_rep_k_real")
    k_pad = params.get("_pbwt_rep_k_pad")
    if k_real is None or k_pad is None:
        return log_e
    k_pad_i = int(k_pad)
    if k_pad_i < 1 or int(log_e.shape[1]) < k_pad_i:
        return log_e
    out = log_e
    for li, gi in enumerate(range(int(batch_lo), int(batch_hi))):
        if gi >= int(len(k_real)):
            continue
        kr = int(k_real[gi])
        if kr < k_pad_i:
            if out is log_e:
                out = log_e.clone()
            out[li, kr:k_pad_i, ...] = -1e30
    return out


def _fold_empty_rare_hmm_gamma(
    gamma: torch.Tensor,
    params: Dict[str, Any],
    batch_lo: int,
    batch_hi: int,
) -> torch.Tensor:
    """Fold unused-slot γ onto last real rare fill, then zero (Prefer-DS)."""
    used_all = params.get("_rare_hmm_used")
    k0 = params.get("_rare_hmm_k0")
    max_u = params.get("_rare_hmm_max_u")
    if (
        used_all is None
        or k0 is None
        or max_u is None
        or int(max_u) < 1
        or int(gamma.shape[-1]) != int(k0) + int(max_u)
    ):
        return gamma
    k0_i = int(k0)
    max_u_i = int(max_u)
    out = gamma
    for li, gi in enumerate(range(int(batch_lo), int(batch_hi))):
        u = int(used_all[gi]) if gi < len(used_all) else 0
        if u >= max_u_i:
            continue
        if out is gamma:
            out = gamma.clone()
        if u > 0:
            out[li, :, k0_i + u - 1] = out[li, :, k0_i + u - 1] + out[
                li, :, k0_i + u :
            ].sum(dim=-1)
        out[li, :, k0_i + u :] = 0.0
        denom = out[li].sum(dim=-1, keepdim=True).clamp_min(1e-12)
        out[li] = out[li] / denom
    return out


def _fold_pbwt_pad_gamma(
    gamma: torch.Tensor,
    params: Dict[str, Any],
    batch_lo: int,
    batch_hi: int,
) -> torch.Tensor:
    """Zero γ on TopK pad slots after -inf emit (Prefer-DS)."""
    k_real = params.get("_pbwt_rep_k_real")
    k_pad = params.get("_pbwt_rep_k_pad")
    if k_real is None or k_pad is None:
        return gamma
    k_pad_i = int(k_pad)
    if k_pad_i < 1 or int(gamma.shape[-1]) < k_pad_i:
        return gamma
    out = gamma
    for li, gi in enumerate(range(int(batch_lo), int(batch_hi))):
        if gi >= int(len(k_real)):
            continue
        kr = int(k_real[gi])
        if kr >= k_pad_i:
            continue
        if out is gamma:
            out = gamma.clone()
        if kr > 0:
            out[li, :, kr - 1] = out[li, :, kr - 1] + out[li, :, kr:k_pad_i].sum(
                dim=-1
            )
        out[li, :, kr:k_pad_i] = 0.0
        denom = out[li].sum(dim=-1, keepdim=True).clamp_min(1e-12)
        out[li] = out[li] / denom
    return out


def ls_fb_bytes_per_hap(k: int, d: int) -> int:
    """Peak bytes per target in one FB+bridge step (R+emit+α+β+γ+scratch).

    CHIP_HMM bridge keeps full-D ``(B,D,K)`` γ plus ``(B,K,D)`` R on device;
    under-counting here over-batches and OOMs after large-K local-union.
    """
    return max(1, int(k) * int(d) * 4 * 12)


def auto_ls_eval_batch(
    n: int,
    k: int,
    d: int,
    device: torch.device,
) -> int:
    """Largest FB batch that fits a fraction of free VRAM.

    Empty ``GINC_MLM_EVAL_BATCH_SIZE`` used to pick ~all N once R stayed on
    CPU (free≈full card) and OOM in ``hmm_forward_backward``. Cap via
    ``GINC_LS_FB_BATCH`` or ``GINC_LS_FB_VRAM_FRAC`` (default 0.25).
    """
    raw = os.environ.get("GINC_LS_FB_BATCH", "")
    if raw is not None and str(raw).strip() != "":
        return max(1, min(int(n), int(raw)))
    if getattr(device, "type", "") != "cuda":
        return max(1, min(int(n), 32))
    try:
        free_b, _tot = torch.cuda.mem_get_info(device)
    except Exception:
        free_b = 2 * 1024 * 1024 * 1024
    frac_raw = os.environ.get("GINC_LS_FB_VRAM_FRAC", "")
    try:
        frac = float(frac_raw) if frac_raw not in (None, "") else 0.25
    except ValueError:
        frac = 0.25
    frac = min(max(frac, 0.05), 0.90)
    per = ls_fb_bytes_per_hap(k, d)
    bs = int(float(free_b) * frac) // per
    return max(1, min(int(n), max(1, bs)))


@torch.no_grad()
def ls_gamma_impute_alleles(
    R: torch.Tensor,
    obs: torch.Tensor,
    M_chip: torch.Tensor,
    delta_cm: torch.Tensor,
    ginc_params: Optional[Dict[str, Any]] = None,
    batch_size: int = 0,
    mlm_log_emission: Optional[torch.Tensor] = None,
    site_maf: Optional[torch.Tensor] = None,
    ref_full: Optional[torch.Tensor] = None,
    shard_gpus: bool = True,
    hybrid_xhat: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Alleles from smoothed γ (soft / MAP / rare_map via ``ls_decode_mode``).

    R: (N,K,D) or (K,D); obs/M_chip: (N,D); delta_cm: (D-1,) genetic intervals.
    ``mlm_log_emission`` optional (N,K,D): MLM donor log-scores in emission slot.
    ``site_maf`` optional (D,): panel MAF for rare_map decode.
    ``ref_full`` optional (H,D): full panel for ``GINC_LS_RARE_UNCOV_FILL``.
    """
    params = resolve_ls_decode_params(ginc_params or {})
    # Preserve STATE_SLOTS fill metadata across resolve / multi-GPU shards.
    gp_in = ginc_params or {}
    for key in (
        "_rare_hmm_used",
        "_rare_hmm_k0",
        "_rare_hmm_max_u",
        "_pbwt_rep_k_real",
        "_pbwt_rep_k_pad",
    ):
        if key in gp_in:
            params[key] = gp_in[key]
    device = obs.device
    obs = obs.to(device=device)
    M_chip = M_chip.to(device=device, dtype=obs.dtype)
    if R.dim() == 2:
        R_work = R.unsqueeze(0).expand(obs.shape[0], -1, -1).contiguous()
    else:
        R_work = R
    # Full N×K×D stays on CPU; FB uploads one batch (Alliance OOM: 76 GiB).
    # Keep host float16 early — upcasting to f32 before rare_hmm doubled RSS
    # with MLM emit (21303595 OOM ~133G at --mem=128G after emit assemble).
    R_work = R_work.detach().cpu().contiguous()
    N, K, D = R_work.shape
    _r0 = int(R_work.numel()) * int(R_work.element_size())
    if R_work.dtype != torch.float16 and _r0 >= (2 << 30):
        R_work = R_work.to(dtype=torch.float16).contiguous()
        print(
            f"  ls_gamma_impute: R_work float16 early "
            f"({int(R_work.numel()) * 2 / 1e9:.2f} GB host; was {_r0 / 1e9:.2f})",
            flush=True,
        )
        N, K, D = R_work.shape
    if int(delta_cm.numel()) != D - 1:
        raise ValueError(
            f"delta_cm length {int(delta_cm.numel())} != D-1={D - 1}"
        )
    print(
        f"  ls_gamma_impute: enter N={N} K={K} D={D} "
        f"(rare_hmm slots then LS FB; large K×D is slow after PBWT gather_ok)",
        flush=True,
    )
    print(
        f"  ls_emit_effective: mlm_scale={float(params.get('ls_mlm_emit_scale') or 0.0):.4g} "
        f"rare_scale={float(params.get('ls_mlm_emit_rare_scale') or 0.0):.4g} "
        f"rare_carrier_scale={float(params.get('ls_mlm_emit_rare_carrier_scale') or 0.0):.4g} "
        f"gamma_boost={float(params.get('ls_rare_carrier_gamma_boost') or 1.0):.4g} "
        f"gamma_floor={float(params.get('ls_rare_carrier_gamma_floor') or 0.0):.4g} "
        f"gamma_max_frac={float(params.get('ls_rare_carrier_gamma_max_frac') or 1.0):.4g} "
        f"carrier_min_mass={float(params.get('ls_rare_mmse_carrier_min_mass') or 0.0):.4g} "
        f"mmse_blend={float(params.get('ls_rare_mmse_carrier_blend') or 0.0):.4g}",
        flush=True,
    )

    # Keep full N×K×D MLM emit on CPU (same as R_work); upload per FB batch.
    # Do not upcast host f16→f32 for the full tensor (21303595 OOM).
    mlm_full = None
    if mlm_log_emission is not None:
        mlm_full = mlm_log_emission.detach().cpu().contiguous()
        if mlm_full.dim() == 2:
            mlm_full = mlm_full.unsqueeze(0).expand(N, -1, -1).contiguous()
        _m0 = int(mlm_full.numel()) * int(mlm_full.element_size())
        if mlm_full.dtype != torch.float16 and _m0 >= (2 << 30):
            mlm_full = mlm_full.to(dtype=torch.float16).contiguous()
            print(
                f"  ls_gamma_impute: mlm_log_emission float16 host "
                f"({int(mlm_full.numel()) * 2 / 1e9:.2f} GB; was {_m0 / 1e9:.2f})",
                flush=True,
            )

    maf_t = None
    if site_maf is not None:
        maf_t = torch.as_tensor(site_maf, device=device, dtype=torch.float32)
        if maf_t.numel() != D:
            raise ValueError(f"site_maf length {maf_t.numel()} != D={D}")

    extra_slots = int(params.get("ls_rare_state_slots") or 0)
    if extra_slots > 0 and ref_full is not None and maf_t is not None:
        print(
            f"  ls_gamma_impute: rare_hmm append slots={extra_slots} "
            f"(chip-IBD carriers; agree on CUDA if available, fill on host)",
            flush=True,
        )
        R_work = append_rare_carrier_hmm_states(
            R_work,
            ref_full.detach().cpu().to(dtype=torch.float32),
            obs.detach().cpu(),
            M_chip.detach().cpu(),
            maf_t.detach().cpu(),
            params["ls_rare_map_maf_max"],
            extra_slots,
            ginc_params=params,
        )
        R_work = R_work.detach().cpu().contiguous()
        N, K, D = R_work.shape
        # Re-assert host f16 after K grew by STATE_SLOTS (21493481 OOM).
        _r1 = int(R_work.numel()) * int(R_work.element_size())
        if R_work.dtype != torch.float16 and _r1 >= (2 << 30):
            R_work = R_work.to(dtype=torch.float16).contiguous()
            print(
                f"  ls_gamma_impute: R_work float16 post-rare_hmm "
                f"({int(R_work.numel()) * 2 / 1e9:.2f} GB; was {_r1 / 1e9:.2f})",
                flush=True,
            )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if mlm_full is not None:
        if mlm_full.shape[1] < K:
            pad = torch.zeros(
                N,
                K - int(mlm_full.shape[1]),
                D,
                device="cpu",
                dtype=mlm_full.dtype,
            )
            mlm_full = torch.cat([mlm_full, pad], dim=1)
        if tuple(mlm_full.shape) != (N, K, D):
            raise ValueError(
                f"mlm_log_emission shape {tuple(mlm_full.shape)} != {(N, K, D)}"
            )

    if (
        params.get("ls_rare_uncov_transplant")
        and ref_full is not None
        and maf_t is not None
    ):
        R_work = rare_topk_allele_transplant(
            R_work,
            ref_full.detach().cpu().to(dtype=torch.float32),
            obs.detach().cpu(),
            M_chip.detach().cpu(),
            maf_t.detach().cpu(),
            params["ls_rare_map_maf_max"],
            ginc_params=params,
        )
        R_work = R_work.detach().cpu().contiguous()

    # Host peak: alleles are 0/1 — float16 halves N×K×D RSS (~37GB→~19GB on GAsP).
    # FB batches cast back to float32 on device (line below in loop).
    # Prefer early convert above; keep this as a late safety net after rare_hmm.
    _r_bytes = int(R_work.numel()) * int(R_work.element_size())
    if _r_bytes >= (2 << 30) and R_work.dtype == torch.float32:
        R_work = R_work.to(dtype=torch.float16).contiguous()
        print(
            f"  ls_gamma_impute: R_work float16 "
            f"({int(R_work.numel()) * 2 / 1e9:.2f} GB host; was {_r_bytes / 1e9:.2f})",
            flush=True,
        )

    use_chip_hmm = bool(params.get("ls_chip_hmm"))
    hybrid_mode = str(params.get("ls_hybrid_emit") or "off")
    if hybrid_mode != "off" and hybrid_xhat is not None:
        if use_chip_hmm:
            raise ValueError(
                "hybrid emission needs GINC_LS_CHIP_HMM=0: chip-collapsed FB "
                "cannot see gap evidence"
            )
        print(
            f"  ls_hybrid_emit: mode={hybrid_mode} "
            f"sigma={params['ls_hybrid_sigma']:.4g} D={D}",
            flush=True,
        )
    chip_idx = None
    if use_chip_hmm:
        chip_idx = chip_hmm_site_index(M_chip.detach().cpu())
        if int(chip_idx.numel()) == 0:
            use_chip_hmm = False
            chip_idx = None
    hmm = None
    n_chip = 0
    if use_chip_hmm:
        n_chip = int(chip_idx.numel())
        if n_chip >= 2:
            r_eff = effective_recomb_rate(
                collapse_delta_to_sites(delta_cm, chip_idx),
                params["ls_n_e"],
                params["ls_map_scale"],
                params["default_ne"],
                cm_per_morgan=params.get("ls_cm_per_morgan"),
            )
            hmm = HMM_mod.CopyingHMM(
                k=K,
                d=n_chip,
                recombination_rate=r_eff,
                learnable_r=False,
                learnable_sigma=False,
            ).to(device)
        fb_d = n_chip
    else:
        r_eff = effective_recomb_rate(
            delta_cm.to(device=device),
            params["ls_n_e"],
            params["ls_map_scale"],
            params["default_ne"],
            cm_per_morgan=params.get("ls_cm_per_morgan"),
        )
        hmm = HMM_mod.CopyingHMM(
            k=K,
            d=D,
            recombination_rate=r_eff,
            learnable_r=False,
            learnable_sigma=False,
        ).to(device)
        fb_d = D

    bs = int(batch_size or 0)
    if bs <= 0:
        # CHIP_HMM FB uses n_chip, but bridge materializes γ as (B,D,K).
        # Sizing on n_chip alone over-batches and OOMs after large-K PBWT.
        peak_d = int(D)
        if use_chip_hmm:
            interp = str(params.get("ls_chip_hmm_interp") or "bridge").lower()
            if interp not in ("bridge", "ls", "fb", "forward_backward"):
                peak_d = int(fb_d)
        bs = auto_ls_eval_batch(N, K, peak_d, device)
    bs = max(1, min(bs, N))
    n_gpu = 0
    if shard_gpus:
        try:
            from pbwt import visible_cuda_count

            n_gpu = visible_cuda_count("GINC_LS_FB_GPUS")
        except Exception:
            n_gpu = 0
    if n_gpu > 1 and device.type == "cuda" and N >= n_gpu * 2:
        print(
            f"  ls_fb multi-gpu={n_gpu} N={N} K={K} D={D} batch={bs} "
            f"chip_hmm={n_chip if use_chip_hmm else 'off'}",
            flush=True,
        )
        from pbwt import map_cuda_shards

        def _shard(lo, hi, dev):
            # Parent already appended rare HMM states; do not double-append.
            # Keep _rare_hmm_* so empty-slot emit/γ cleanup still runs on shards.
            shard_gp = dict(params)
            shard_gp["ls_rare_state_slots"] = 0
            used = params.get("_rare_hmm_used")
            if used is not None:
                shard_gp["_rare_hmm_used"] = list(used[lo:hi])
            k_real = params.get("_pbwt_rep_k_real")
            if k_real is not None:
                shard_gp["_pbwt_rep_k_real"] = k_real[lo:hi]
            return ls_gamma_impute_alleles(
                R_work[lo:hi].to(dev, non_blocking=True),
                obs[lo:hi].to(dev, non_blocking=True),
                M_chip[lo:hi].to(dev, non_blocking=True),
                delta_cm.to(device=dev),
                ginc_params=shard_gp,
                batch_size=bs,
                mlm_log_emission=(
                    None
                    if mlm_full is None
                    else mlm_full[lo:hi].to(dev, non_blocking=True)
                ),
                site_maf=None if maf_t is None else maf_t.to(dev),
                ref_full=(
                    None
                    if ref_full is None
                    else ref_full.to(device=dev, dtype=torch.float32)
                ),
                shard_gpus=False,
                hybrid_xhat=None if hybrid_xhat is None else hybrid_xhat[lo:hi],
            ).to(device, non_blocking=True)

        parts = map_cuda_shards(N, n_gpu, _shard)
        if device.type == "cuda":
            torch.cuda.synchronize()
        return torch.cat(parts, dim=0)
    print(
        f"  ls_fb device={device} R=cpu/{R_work.dtype} N={N} K={K} D={D} batch={bs} "
        f"chip_hmm={n_chip if use_chip_hmm else 'off'}",
        flush=True,
    )
    panel_af = coerce_panel_site_af(params.get("panel_site_af"), D)
    # Decoded alleles on CPU — avoid holding N×D on GPU across long FB.
    out = torch.empty(N, D, device="cpu", dtype=torch.float32)
    want_cover = bool(params.get("ls_rare_uncov_fill"))
    cover_eff = (
        torch.zeros(N, D, dtype=torch.bool, device="cpu") if want_cover else None
    )
    _car_mass_n = 0.0
    _car_mass_sum = 0.0
    _car_mass_below = 0.0
    _car_mass_var = 0.0
    _car_mass_n_post = 0.0
    _car_mass_sum_post = 0.0
    _car_mass_below_post = 0.0
    _car_mass_var_post = 0.0
    _boost_elig_n = 0.0
    _boost_mass_ok = 0.0
    _boost_chip_ok = 0.0
    _boost_eligible = 0.0
    _boost_clamp = 0.0
    for start in range(0, N, bs):
        sl = slice(start, min(start + bs, N))
        if start == 0 or (start // bs) % 5 == 0 or start + bs >= N:
            print(
                f"  ls_fb batch {start}:{min(start + bs, N)}/{N} "
                f"K={K} D={D}",
                flush=True,
            )
        Rb = R_work[sl].to(device=device, dtype=torch.float32)
        ob = obs[sl]
        mb = M_chip[sl]
        mlm_b = (
            None
            if mlm_full is None
            else mlm_full[sl].to(device=device, dtype=torch.float32, non_blocking=True)
        )
        if use_chip_hmm:
            cidx = chip_idx.to(device=device)
            Rb_e = Rb.index_select(-1, cidx)
            ob_e = ob.index_select(-1, cidx)
            mb_e = mb.index_select(-1, cidx)
            maf_e = None if maf_t is None else maf_t.index_select(0, cidx)
            mlm_e = None if mlm_b is None else mlm_b.index_select(-1, cidx)
            paf_e = None
            if panel_af is not None:
                paf_e = panel_af.to(device=device).index_select(0, cidx)
        else:
            Rb_e, ob_e, mb_e, maf_e, mlm_e = Rb, ob, mb, maf_t, mlm_b
            paf_e = panel_af
        hy = torch.zeros_like(ob_e)
        log_e = chip_ls_log_emission(Rb_e, ob_e, mb_e, params["ls_emit_eps"])
        log_e = log_e + rare_gap_minor_emit_bias(
            Rb_e,
            mb_e,
            maf_e,
            params["ls_rare_map_maf_max"],
            params["ls_rare_gap_emit_bias"],
            panel_af=paf_e,
        )
        ref_emit = None
        if (
            ref_full is not None
            and abs(float(params["ls_rare_carrier_ibd_emit_scale"])) > 1e-15
        ):
            if use_chip_hmm:
                ref_emit = ref_full.index_select(
                    -1, cidx.to(device=ref_full.device)
                )
            else:
                ref_emit = ref_full
        log_e = log_e + rare_carrier_ibd_emit_bonus(
            Rb_e,
            ob_e,
            mb_e,
            maf_e,
            params["ls_rare_map_maf_max"],
            params["ls_rare_carrier_ibd_emit_scale"],
            ref_full=ref_emit,
            panel_af=paf_e,
        )
        log_e = merge_chip_and_mlm_log_emission(
            log_e,
            mlm_e,
            mb_e,
            params["ls_mlm_emit_scale"],
            params["ls_mlm_emit_gap_only"],
            site_maf=maf_e,
            rare_maf_max=params["ls_rare_map_maf_max"],
            rare_scale=params["ls_mlm_emit_rare_scale"],
            R=Rb_e,
            rare_covered_only=bool(params.get("ls_mlm_emit_rare_covered_only")),
            panel_af=paf_e,
            rare_carrier_scale=float(
                params.get("ls_mlm_emit_rare_carrier_scale") or 0.0
            ),
        )
        if hybrid_mode != "off" and hybrid_xhat is not None:
            if paf_e is None and hybrid_mode == "gauss_prior":
                raise ValueError("gauss_prior needs panel_site_af")
            log_e = log_e + hybrid_gap_log_emission(
                Rb_e,
                hybrid_xhat[sl].to(device=device, dtype=torch.float32),
                mb_e,
                float(params["ls_hybrid_sigma"]),
                hybrid_mode,
                panel_af=paf_e,
            )
        log_e = _mask_empty_rare_hmm_emit(
            log_e, params, int(sl.start), int(sl.stop)
        )
        log_e = _mask_pbwt_pad_emit(
            log_e, params, int(sl.start), int(sl.stop)
        )
        if hmm is None:
            if use_chip_hmm and n_chip == 1:
                # Single typed chip: no CopyingHMM (needs ≥2 sites). Still build
                # α=uniform+emit, β=0 so bridge can diffuse prefix/suffix instead
                # of copying the anchor γ across the whole window.
                log_a = (
                    log_e.transpose(1, 2).contiguous()
                    - math.log(float(max(K, 1)))
                )
                log_b = torch.zeros_like(log_a)
                gamma_fb = posterior_log_gamma(log_a, log_b).exp()
            else:
                gamma_fb = torch.softmax(log_e, dim=1).transpose(1, 2).contiguous()
                log_a = log_b = None
        else:
            t_fb0 = time.perf_counter()
            print(
                f"  ls_fb hmm_forward_backward start "
                f"batch={start}:{min(start + bs, N)} "
                f"K_eff={int(Rb_e.shape[1])} D_eff={int(Rb_e.shape[2])} "
                f"(CHIP_HMM → typed sites only until bridge)",
                flush=True,
            )
            log_a, log_b = HMM_mod.hmm_forward_backward(
                hmm,
                Rb_e,
                hy,
                detach_sigma=True,
                detach_rate=True,
                log_emission=log_e,
            )
            gamma_fb = posterior_log_gamma(log_a, log_b).exp()
            print(
                f"  ls_fb hmm_forward_backward done "
                f"batch={start}:{min(start + bs, N)} "
                f"in {time.perf_counter() - t_fb0:.1f}s",
                flush=True,
            )
            # Theorem 4.2: env-gated joint invariant (default off — hot path).
            # When on: first FB batch + last batch (catches late drift; still cheap).
            _fb_chk = str(
                params.get(
                    "ls_fb_joint_check",
                    os.environ.get("GINC_LS_FB_JOINT_CHECK", "0"),
                )
            ).strip().lower() in ("1", "true", "yes", "on")
            _fb_last = start + bs >= N
            if _fb_chk and (start == 0 or _fb_last):
                check_fb_joint_invariant(
                    log_a,
                    log_b,
                    label=("T4.2" if start == 0 else "T4.2_last"),
                )
        if use_chip_hmm:
            interp = str(params.get("ls_chip_hmm_interp") or "bridge").lower()
            if interp in ("bridge", "ls", "fb", "forward_backward") and \
                    log_a is not None and log_b is not None:
                # CHIP_HMM chip-collapsed emit makes gap / MLM a no-op on
                # non-chip sites; rebuild full-D emit for the bridge.
                log_e_gap = None
                need_gap = abs(float(params["ls_mlm_emit_scale"])) > 1e-15 and (
                    mlm_b is not None
                )
                if abs(float(params.get("ls_mlm_emit_rare_carrier_scale") or 0.0)) > 1e-15 and (
                    mlm_b is not None
                ):
                    need_gap = True
                if maf_t is not None and (
                    abs(float(params["ls_rare_gap_emit_bias"])) > 1e-15
                    or abs(float(params["ls_rare_carrier_ibd_emit_scale"]))
                    > 1e-15
                ):
                    need_gap = True
                if need_gap:
                    log_e_gap = rare_gap_minor_emit_bias(
                        Rb,
                        mb,
                        maf_t,
                        params["ls_rare_map_maf_max"],
                        params["ls_rare_gap_emit_bias"],
                        panel_af=panel_af,
                    )
                    log_e_gap = log_e_gap + rare_carrier_ibd_emit_bonus(
                        Rb,
                        ob,
                        mb,
                        maf_t,
                        params["ls_rare_map_maf_max"],
                        params["ls_rare_carrier_ibd_emit_scale"],
                        ref_full=ref_full,
                        panel_af=panel_af,
                    )
                    log_e_gap = merge_chip_and_mlm_log_emission(
                        log_e_gap,
                        mlm_b,
                        mb,
                        params["ls_mlm_emit_scale"],
                        params["ls_mlm_emit_gap_only"],
                        site_maf=maf_t,
                        rare_maf_max=params["ls_rare_map_maf_max"],
                        rare_scale=params["ls_mlm_emit_rare_scale"],
                        R=Rb,
                        rare_covered_only=bool(
                            params.get("ls_mlm_emit_rare_covered_only")
                        ),
                        panel_af=panel_af,
                        rare_carrier_scale=float(
                            params.get("ls_mlm_emit_rare_carrier_scale") or 0.0
                        ),
                    )
                    log_e_gap = _mask_empty_rare_hmm_emit(
                        log_e_gap, params, int(sl.start), int(sl.stop)
                    )
                    log_e_gap = _mask_pbwt_pad_emit(
                        log_e_gap, params, int(sl.start), int(sl.stop)
                    )
                gamma = bridge_gamma_along_map(
                    log_a,
                    log_b,
                    log_e,
                    chip_idx,
                    D,
                    delta_cm,
                    n_e=params["ls_n_e"],
                    map_scale=params["ls_map_scale"],
                    default_ne=params["default_ne"],
                    cm_per_morgan=float(params.get("ls_cm_per_morgan") or 100.0),
                    log_e_gap=log_e_gap,
                )
            else:
                gamma = interpolate_gamma_along_map(
                    gamma_fb,
                    chip_idx,
                    D,
                    delta_cm,
                    mode=interp,
                )
            del log_a, log_b, gamma_fb
        else:
            gamma = gamma_fb
            if log_a is not None:
                del log_a, log_b
        gamma = _fold_empty_rare_hmm_gamma(
            gamma, params, int(sl.start), int(sl.stop)
        )
        gamma = _fold_pbwt_pad_gamma(
            gamma, params, int(sl.start), int(sl.stop)
        )
        gamma = reweight_gamma_by_chip_ibs(
            gamma,
            Rb,
            ob,
            mb,
            float(params.get("ls_chip_ibs_gamma_pow") or 0.0),
        )
        car_min = float(params.get("ls_rare_mmse_carrier_min_mass") or 0.0)
        if maf_t is not None:
            stats = summarize_rare_carrier_gamma_mass(
                gamma,
                Rb,
                maf_t,
                float(params["ls_rare_map_maf_max"]),
                min_mass=car_min,
                panel_af=panel_af,
            )
            n_cov = float(stats["n_rare_covered"])
            if n_cov > 0.0:
                _car_mass_n += n_cov
                _car_mass_sum += float(stats["mean_carrier_frac"]) * n_cov
                _car_mass_below += float(stats["frac_below_min_mass"]) * n_cov
                _car_mass_var += float(stats.get("mean_site_frac_var") or 0.0) * n_cov
        _mf_raw = params.get("ls_rare_carrier_gamma_max_frac")
        _max_frac = 1.0 if _mf_raw is None else float(_mf_raw)
        gamma, _bst = boost_gamma_rare_carriers(
            gamma,
            Rb,
            maf_t,
            rare_maf_max=float(params["ls_rare_map_maf_max"]),
            boost=float(params.get("ls_rare_carrier_gamma_boost") or 1.0),
            min_mass=car_min,
            floor=float(params.get("ls_rare_carrier_gamma_floor") or 0.0),
            panel_af=panel_af,
            max_frac=_max_frac,
            obs=ob,
            M_chip=mb,
            min_chip_agree=float(
                params.get("ls_rare_carrier_chip_agree_min") or 0.0
            ),
            return_stats=True,
        )
        _elig_n = float(_bst.get("n_use") or 0.0)
        if _elig_n > 0.0:
            _boost_elig_n += _elig_n
            _boost_mass_ok += float(_bst.get("n_mass_ok") or 0.0)
            _boost_chip_ok += float(_bst.get("n_chip_ok") or 0.0)
            _boost_eligible += float(_bst.get("n_eligible") or 0.0)
            _boost_clamp += float(_bst.get("n_max_frac_clamp") or 0.0)
        if maf_t is not None:
            stats_post = summarize_rare_carrier_gamma_mass(
                gamma,
                Rb,
                maf_t,
                float(params["ls_rare_map_maf_max"]),
                min_mass=car_min,
                panel_af=panel_af,
            )
            n_cov_p = float(stats_post["n_rare_covered"])
            if n_cov_p > 0.0:
                _car_mass_n_post += n_cov_p
                _car_mass_sum_post += (
                    float(stats_post["mean_carrier_frac"]) * n_cov_p
                )
                _car_mass_below_post += (
                    float(stats_post["frac_below_min_mass"]) * n_cov_p
                )
                _car_mass_var_post += (
                    float(stats_post.get("mean_site_frac_var") or 0.0) * n_cov_p
                )
        if cover_eff is not None and maf_t is not None:
            # Presence-only when Ideal Prefer-DS MMSE: CHIP_HMM γ often sits on
            # majors even if TopK/slots carry the rare allele — γ-mass "cover"
            # falsely re-opens uncov and overwrites soft DS.
            g_cover = gamma if bool(params.get("ls_rare_uncov_gamma_cover", True)) else None
            cover_eff[sl] = topk_minor_cover_mask(
                Rb,
                maf_t,
                params["ls_rare_map_maf_max"],
                panel_af=panel_af,
                gamma=g_cover,
            ).detach().cpu()
        out[sl] = decode_from_gamma(
            gamma,
            Rb,
            params["ls_decode_mode"],
            site_maf=maf_t,
            rare_maf_max=params["ls_rare_map_maf_max"],
            carrier_only=bool(params.get("ls_rare_map_carrier_only")),
            rare_mmse=bool(params.get("ls_rare_mmse")),
            panel_af=panel_af,
            mmse_carrier_only=bool(params.get("ls_rare_mmse_carrier_only")),
            mmse_carrier_blend=float(params.get("ls_rare_mmse_carrier_blend") or 0.0),
            mmse_carrier_min_mass=car_min,
        ).detach().cpu()
        del log_e, gamma, Rb, hy
        if use_chip_hmm and (start // max(bs, 1)) % 5 == 0:
            print(
                f"  ls_fb bridge+decode done batch={start}:{min(start + bs, N)}",
                flush=True,
            )
    print(
        f"  ls_gamma_impute: all FB batches done N={N} — "
        f"uncov_fill={int(bool(params.get('ls_rare_uncov_fill')))} "
        f"then pin chip",
        flush=True,
    )
    if _car_mass_n > 0.0:
        print(
            f"  rare_carrier_gamma: n_covered={int(_car_mass_n)} "
            f"mean_frac_pre={_car_mass_sum / _car_mass_n:.4f} "
            f"frac_below_min_pre={_car_mass_below / _car_mass_n:.4f} "
            f"mean_site_frac_var_pre={_car_mass_var / _car_mass_n:.6g} "
            f"boost={float(params.get('ls_rare_carrier_gamma_boost') or 1.0):.4g} "
            f"floor={float(params.get('ls_rare_carrier_gamma_floor') or 0.0):.4g}",
            flush=True,
        )
        if _car_mass_n_post > 0.0:
            print(
                f"  rare_carrier_gamma_post: n_covered={int(_car_mass_n_post)} "
                f"mean_frac={_car_mass_sum_post / _car_mass_n_post:.4f} "
                f"frac_below_min={_car_mass_below_post / _car_mass_n_post:.4f} "
                f"mean_site_frac_var={_car_mass_var_post / _car_mass_n_post:.6g}",
                flush=True,
            )
        if _boost_elig_n > 0.0:
            print(
                f"  rare_carrier_boost_elig: n_use={int(_boost_elig_n)} "
                f"frac_mass_ok={_boost_mass_ok / _boost_elig_n:.4f} "
                f"frac_chip_ok={_boost_chip_ok / _boost_elig_n:.4f} "
                f"frac_eligible={_boost_eligible / _boost_elig_n:.4f} "
                f"n_max_frac_clamp={int(_boost_clamp)}",
                flush=True,
            )
    else:
        print(
            "  rare_carrier_gamma: n_covered=0 (no rare TopK carriers in batch)",
            flush=True,
        )
    if device.type == "cuda":
        torch.cuda.empty_cache()
    need_uncov = (
        bool(params.get("ls_rare_uncov_fill"))
        and ref_full is not None
        and maf_t is not None
    )
    if not need_uncov:
        # Drop N×K×D host panel ASAP (main RSS driver after FB).
        del R_work
        R_work = None
    else:
        print("  ls_gamma_impute: rare_uncov_fill start", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        R_uncov = (
            R_work
            if R_work.dtype == torch.float32
            else R_work.to(dtype=torch.float32)
        )
        try:
            out = rare_uncov_allele_fill(
                out,
                R_uncov,
                ref_full.detach().cpu().to(dtype=torch.float32),
                obs.detach().cpu(),
                M_chip.detach().cpu(),
                maf_t.detach().cpu(),
                params["ls_rare_map_maf_max"],
                ginc_params=params,
                cover_mask=cover_eff,
            )
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            print("  rare_uncov_fill: OOM — retry lighter CPU path", flush=True)
            cpu_gp = dict(params)
            cpu_gp["_uncov_cpu_done"] = True
            out = rare_uncov_allele_fill(
                out.detach().cpu(),
                R_uncov.detach().cpu(),
                ref_full.detach().cpu().to(dtype=torch.float32),
                obs.detach().cpu(),
                M_chip.detach().cpu(),
                maf_t.detach().cpu(),
                params["ls_rare_map_maf_max"],
                ginc_params=cpu_gp,
                cover_mask=(
                    None if cover_eff is None else cover_eff.detach().cpu()
                ),
            )
        del R_work, R_uncov
        R_work = None
        print("  ls_gamma_impute: rare_uncov_fill done", flush=True)
    # Typed markers stay observed (tool DS/GT at chip); γ only imputes gaps.
    print("  ls_gamma_impute: pin_observed_chip_alleles", flush=True)
    out = pin_observed_chip_alleles(
        out,
        obs.detach().cpu(),
        M_chip.detach().cpu(),
    )
    # Always return CPU: N×D .to(cuda) after FB hung Ideal TRAIN 21217575
    # (diagnose second LS) with ~77GiB VRAM still holding R_sml / emit.
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("  ls_gamma_impute: return decoded (cpu)", flush=True)
    return out.cpu() if out.device.type != "cpu" else out


def is_ls_gamma_eval_mode(mode: str) -> bool:
    return str(mode or "").strip().lower() in (
        "ls_gamma",
        "ls-fb",
        "ls_fb",
        "ideal_impute",
        "ideal-impute",
        "gamma",
    )
