"""Disk cache for Ideal Prefer-DS / LS γ decoded haplotypes (before tool softblend).

``decoded`` is GINC alleles on the chunk (N, D) after B1+LS. Softblend onto
Beagle/Minimac/Impute5 only needs this + a new tool template.

Env:
  GINC_LS_HAP_CACHE_DIR   — default: same as PBWT/MLM ckpt dir
  GINC_LS_HAP_CACHE_SAVE  — 1/0 (default 1)
  GINC_LS_HAP_CACHE_LOAD  — 1/0 (default 0); auto when SKIP_FINETUNE unless =0
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import torch

from pbwt_cache import _as_bool, resolve_pbwt_cache_dir


def resolve_ls_hap_cache_dir(ginc_params: Optional[Dict[str, Any]] = None) -> str:
    g = ginc_params or {}
    raw = g.get("ls_hap_cache_dir")
    if raw is None or str(raw).strip() == "":
        raw = os.environ.get("GINC_LS_HAP_CACHE_DIR", "").strip()
    if raw:
        return str(raw)
    return resolve_pbwt_cache_dir(ginc_params)


def ls_hap_cache_path(
    ginc_params: Optional[Dict[str, Any]] = None,
    ld_start: int = 0,
) -> str:
    d = resolve_ls_hap_cache_dir(ginc_params)
    return os.path.join(d, f"ls_hap_ginc_block_{int(ld_start)}.pt")


def ls_hap_cache_save_enabled(ginc_params: Optional[Dict[str, Any]] = None) -> bool:
    g = ginc_params or {}
    if "ls_hap_cache_save" in g and g.get("ls_hap_cache_save") is not None:
        if str(g.get("ls_hap_cache_save")).strip() != "":
            return _as_bool(g.get("ls_hap_cache_save"), True)
    return _as_bool(os.environ.get("GINC_LS_HAP_CACHE_SAVE"), True)


def ls_hap_cache_load_enabled(ginc_params: Optional[Dict[str, Any]] = None) -> bool:
    g = ginc_params or {}
    if "ls_hap_cache_load" in g and g.get("ls_hap_cache_load") is not None:
        if str(g.get("ls_hap_cache_load")).strip() != "":
            return _as_bool(g.get("ls_hap_cache_load"), False)
    env = os.environ.get("GINC_LS_HAP_CACHE_LOAD")
    if env is not None and str(env).strip() != "":
        return _as_bool(env, False)
    skip = g.get("mlm_skip_finetune")
    if skip is None:
        skip = os.environ.get("GINC_MLM_SKIP_FINETUNE", "")
    return _as_bool(skip, False)


def try_load_ls_hap_ginc(
    ginc_params: Optional[Dict[str, Any]] = None,
    ld_start: int = 0,
    expect_n: Optional[int] = None,
    expect_d: Optional[int] = None,
) -> Optional[Tuple[torch.Tensor, str]]:
    """Return ``(decoded, decode_chosen)`` or None."""
    if not ls_hap_cache_load_enabled(ginc_params):
        return None
    path = ls_hap_cache_path(ginc_params, ld_start)
    if not os.path.isfile(path):
        print(f"LS hap cache miss (no file): {path}", flush=True)
        return None
    try:
        blob = torch.load(path, map_location="cpu")
        if isinstance(blob, dict):
            decoded = blob.get("decoded")
            chosen = str(blob.get("decode_chosen") or "cache_ls_hap")
            meta_ld = blob.get("ld_start")
        else:
            decoded = blob
            chosen = "cache_ls_hap"
            meta_ld = None
        if not isinstance(decoded, torch.Tensor) or decoded.dim() != 2:
            print(f"WARNING: LS hap cache bad tensor in {path}", flush=True)
            return None
        if expect_n is not None and int(decoded.shape[0]) != int(expect_n):
            print(
                f"WARNING: LS hap cache N mismatch file={int(decoded.shape[0])} "
                f"expect={expect_n} — recompute ({path})",
                flush=True,
            )
            return None
        if expect_d is not None and int(decoded.shape[1]) != int(expect_d):
            print(
                f"WARNING: LS hap cache D mismatch file={int(decoded.shape[1])} "
                f"expect={expect_d} — recompute ({path})",
                flush=True,
            )
            return None
        if meta_ld is not None and int(meta_ld) != int(ld_start):
            print(
                f"WARNING: LS hap cache ld_start={meta_ld} != {ld_start} — recompute",
                flush=True,
            )
            return None
        decoded = decoded.detach().float().contiguous()
        print(
            f"LS hap cache LOAD: {path} shape={tuple(decoded.shape)} "
            f"decode={chosen}",
            flush=True,
        )
        return decoded, chosen
    except Exception as exc:
        print(f"WARNING: LS hap cache load failed ({path}): {exc}", flush=True)
        return None


def save_ls_hap_ginc(
    decoded: torch.Tensor,
    ginc_params: Optional[Dict[str, Any]] = None,
    ld_start: int = 0,
    decode_chosen: str = "ls_gamma",
) -> Optional[str]:
    if not ls_hap_cache_save_enabled(ginc_params):
        return None
    if not isinstance(decoded, torch.Tensor) or decoded.dim() != 2:
        print("WARNING: LS hap cache save skipped (bad decoded)", flush=True)
        return None
    path = ls_hap_cache_path(ginc_params, ld_start)
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    dec_cpu = decoded.detach().float().cpu().contiguous()
    blob = {
        "decoded": dec_cpu,
        "ld_start": int(ld_start),
        "N": int(dec_cpu.shape[0]),
        "D": int(dec_cpu.shape[1]),
        "decode_chosen": str(decode_chosen or "ls_gamma"),
    }
    torch.save(blob, path)
    print(
        f"LS hap cache SAVE: {path} shape={tuple(dec_cpu.shape)} "
        f"decode={blob['decode_chosen']}",
        flush=True,
    )
    return path
