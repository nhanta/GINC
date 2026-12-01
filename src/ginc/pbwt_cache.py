"""Disk cache for Ideal PBWT TopK tensor ``R_sml`` (N, K, D).

Reuse across tool-template softblend exports (Beagle / Minimac / Impute5):
A1/B1 + PBWT depend on panel+chip only; only the export template changes.

Env (via ``apply_mlm_env_overrides`` / ginc_params):
  GINC_PBWT_CACHE_DIR   — default: mlm_ckpt_dir or ./ginc_checkpoints
  GINC_PBWT_CACHE_SAVE  — 1/0 (default 1): write after compute
  GINC_PBWT_CACHE_LOAD  — 1/0 (default 0): try load before PBWT
                          Also auto-tries when mlm_skip_finetune and file exists
                          unless GINC_PBWT_CACHE_LOAD=0.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

import torch


def _as_bool(raw: Any, default: bool = False) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    s = str(raw).strip().lower()
    if s == "":
        return default
    return s in ("1", "true", "yes", "on", "y")


def resolve_pbwt_cache_dir(ginc_params: Optional[Dict[str, Any]] = None) -> str:
    g = ginc_params or {}
    raw = g.get("pbwt_cache_dir")
    if raw is None or str(raw).strip() == "":
        raw = os.environ.get("GINC_PBWT_CACHE_DIR", "").strip()
    if raw:
        return str(raw)
    ckpt = g.get("mlm_ckpt_dir") or os.environ.get("GINC_MLM_CKPT_DIR") or "./ginc_checkpoints"
    return str(ckpt)


def pbwt_rsml_cache_path(
    ginc_params: Optional[Dict[str, Any]] = None,
    ld_start: int = 0,
) -> str:
    d = resolve_pbwt_cache_dir(ginc_params)
    return os.path.join(d, f"pbwt_rsml_block_{int(ld_start)}.pt")


def resolve_cache_ld_start(ginc_params: Optional[Dict[str, Any]] = None) -> int:
    """Absolute **core** SNP start for ``*_block_{ld_start}.pt`` names.

    Stream jobs set ``ld_block=(load_lo, load_hi)`` (IMPUTE flank window). Using
    ``load_lo`` as the cache key collides when two cores share the same load
    origin (e.g. core ``[0,20000)`` and ``[20000,40000)`` both load from 0) and
    overwrites ``*_block_0.pt``. Prefer ``core_block=(start, end)``; else
    ``load_lo + core_slice[0]``; else fall back to ``ld_block[0]``.
    """
    g = ginc_params or {}
    cb = g.get("core_block")
    if cb is not None:
        try:
            return int(cb[0])
        except (TypeError, ValueError, IndexError):
            pass
    cs = g.get("core_slice")
    lb = g.get("ld_block")
    if cs is not None and lb is not None:
        try:
            return int(lb[0]) + int(cs[0])
        except (TypeError, ValueError, IndexError):
            pass
    if lb is not None:
        try:
            return int(lb[0])
        except (TypeError, ValueError, IndexError):
            pass
    return 0


def pbwt_cache_save_enabled(ginc_params: Optional[Dict[str, Any]] = None) -> bool:
    g = ginc_params or {}
    if "pbwt_cache_save" in g:
        return _as_bool(g.get("pbwt_cache_save"), True)
    return _as_bool(os.environ.get("GINC_PBWT_CACHE_SAVE"), True)


def pbwt_cache_load_enabled(ginc_params: Optional[Dict[str, Any]] = None) -> bool:
    """Explicit LOAD=1, or auto when skipping B1 train and LOAD not forced off."""
    g = ginc_params or {}
    if "pbwt_cache_load" in g and g.get("pbwt_cache_load") is not None:
        raw = g.get("pbwt_cache_load")
        if str(raw).strip() != "":
            return _as_bool(raw, False)
    env = os.environ.get("GINC_PBWT_CACHE_LOAD")
    if env is not None and str(env).strip() != "":
        return _as_bool(env, False)
    # Auto: emit-only / SKIP_FINETUNE often wants cached R_sml.
    skip = g.get("mlm_skip_finetune")
    if skip is None:
        skip = os.environ.get("GINC_MLM_SKIP_FINETUNE", "")
    return _as_bool(skip, False)


def try_load_pbwt_rsml(
    ginc_params: Optional[Dict[str, Any]] = None,
    ld_start: int = 0,
    expect_n: Optional[int] = None,
    expect_d: Optional[int] = None,
    expect_k: Optional[int] = None,
) -> Optional[torch.Tensor]:
    if not pbwt_cache_load_enabled(ginc_params):
        return None
    path = pbwt_rsml_cache_path(ginc_params, ld_start)
    if not os.path.isfile(path):
        print(f"PBWT cache miss (no file): {path}", flush=True)
        return None
    try:
        blob = torch.load(path, map_location="cpu")
        if isinstance(blob, dict):
            R = blob.get("R_sml")
            meta_k = blob.get("K")
            meta_ld = blob.get("ld_start")
        else:
            R = blob
            meta_k = None
            meta_ld = None
        if not isinstance(R, torch.Tensor) or R.dim() != 3:
            print(f"WARNING: PBWT cache bad tensor in {path}", flush=True)
            return None
        if expect_n is not None and int(R.shape[0]) != int(expect_n):
            print(
                f"WARNING: PBWT cache N mismatch file={int(R.shape[0])} "
                f"expect={expect_n} — recompute ({path})",
                flush=True,
            )
            return None
        if expect_d is not None and int(R.shape[2]) != int(expect_d):
            print(
                f"WARNING: PBWT cache D mismatch file={int(R.shape[2])} "
                f"expect={expect_d} — recompute ({path})",
                flush=True,
            )
            return None
        if expect_k is not None and int(R.shape[1]) != int(expect_k):
            print(
                f"WARNING: PBWT cache K mismatch file={int(R.shape[1])} "
                f"expect={expect_k} — recompute ({path})",
                flush=True,
            )
            return None
        if meta_ld is not None and int(meta_ld) != int(ld_start):
            print(
                f"WARNING: PBWT cache ld_start={meta_ld} != {ld_start} — recompute",
                flush=True,
            )
            return None
        R = R.detach().float().contiguous()
        k_info = f"K={int(R.shape[1])}" + (f" (meta {meta_k})" if meta_k is not None else "")
        print(
            f"PBWT cache LOAD: {path} shape={tuple(R.shape)} {k_info}",
            flush=True,
        )
        return R
    except Exception as exc:
        print(f"WARNING: PBWT cache load failed ({path}): {exc}", flush=True)
        return None


def save_pbwt_rsml(
    R_sml: torch.Tensor,
    ginc_params: Optional[Dict[str, Any]] = None,
    ld_start: int = 0,
) -> Optional[str]:
    if not pbwt_cache_save_enabled(ginc_params):
        return None
    if not isinstance(R_sml, torch.Tensor) or R_sml.dim() != 3:
        print("WARNING: PBWT cache save skipped (bad R_sml)", flush=True)
        return None
    path = pbwt_rsml_cache_path(ginc_params, ld_start)
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    R_cpu = R_sml.detach().float().cpu().contiguous()
    blob = {
        "R_sml": R_cpu,
        "ld_start": int(ld_start),
        "K": int(R_cpu.shape[1]),
        "N": int(R_cpu.shape[0]),
        "D": int(R_cpu.shape[2]),
    }
    torch.save(blob, path)
    print(f"PBWT cache SAVE: {path} shape={tuple(R_cpu.shape)}", flush=True)
    return path
