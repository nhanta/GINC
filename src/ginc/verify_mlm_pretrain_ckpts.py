#!/usr/bin/env python3
"""Verify A1 pretrain checkpoints exist and match job MLM params before B1."""

from __future__ import annotations

import glob
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


def _expected_from_env() -> tuple[Optional[str], Optional[float]]:
    scheme = os.environ.get("GINC_MLM_MASK_SCHEME")
    frac_raw = os.environ.get("GINC_MLM_MASK_FRAC")
    frac: Optional[float] = None
    if frac_raw not in (None, ""):
        try:
            frac = float(frac_raw)
        except ValueError:
            print(f"WARNING: ignore invalid GINC_MLM_MASK_FRAC={frac_raw!r}")
    return (
        str(scheme).strip().lower() if scheme else None,
        frac,
    )


def load_ckpt_snapshot(path: str) -> Dict[str, Any]:
    import torch

    blob = torch.load(path, map_location="cpu")
    snap = blob.get("params_snapshot")
    return dict(snap) if isinstance(snap, dict) else {}


def verify_ckpt_params(
    paths: Sequence[str],
    expected_scheme: Optional[str],
    expected_frac: Optional[float],
    frac_tol: float = 1e-6,
) -> List[str]:
    """Return mismatch messages; empty if OK or nothing to compare."""
    if not paths:
        return []
    issues: List[str] = []
    for p in paths:
        try:
            snap = load_ckpt_snapshot(p)
        except Exception as exc:
            issues.append(f"{p}: cannot read params_snapshot ({exc})")
            continue
        if not snap:
            issues.append(
                f"{p}: missing params_snapshot — re-run A1 with current mlm_pretrain.py"
            )
            continue
        scheme = str(snap.get("mlm_mask_scheme", "")).strip().lower()
        if expected_scheme and scheme and scheme != expected_scheme:
            issues.append(
                f"{p}: mask_scheme={scheme!r} != job GINC_MLM_MASK_SCHEME={expected_scheme!r}"
            )
        if expected_frac is not None and "mlm_mask_frac" in snap:
            try:
                frac = float(snap["mlm_mask_frac"])
            except (TypeError, ValueError):
                issues.append(f"{p}: invalid mlm_mask_frac in snapshot")
                continue
            if abs(frac - expected_frac) > frac_tol:
                issues.append(
                    f"{p}: mask_frac={frac} != job GINC_MLM_MASK_FRAC={expected_frac}"
                )
    return issues


def main() -> int:
    ckpt_dir = os.environ.get("GINC_MLM_CKPT_DIR", "./ginc_checkpoints")
    pattern = os.path.join(ckpt_dir, "mlm_pretrain_block_*.pt")
    paths = sorted(glob.glob(pattern))
    exp_scheme, exp_frac = _expected_from_env()
    skip_pre = os.environ.get("GINC_MLM_SKIP_PRETRAIN", "").strip() in (
        "1",
        "true",
        "yes",
        "on",
    )

    print(f"GINC_MLM_CKPT_DIR={ckpt_dir}")
    print(f"pretrain_ckpts={len(paths)}")
    if exp_scheme or exp_frac is not None:
        print(
            f"expected A1 params: mask_scheme={exp_scheme or '(unset)'} "
            f"mask_frac={exp_frac if exp_frac is not None else '(unset)'}"
        )
    for p in paths[:8]:
        print(f"  {p}")
    if len(paths) > 8:
        print(f"  ... +{len(paths) - 8} more")

    if not paths:
        print(
            "ERROR: no mlm_pretrain_block_*.pt — A1 did not write checkpoints",
            file=sys.stderr,
        )
        return 1

    bad_size = [p for p in paths if Path(p).stat().st_size < 1024]
    if bad_size:
        print(f"ERROR: suspiciously small ckpt(s): {bad_size[:3]}", file=sys.stderr)
        return 1

    param_issues = verify_ckpt_params(paths, exp_scheme, exp_frac)
    if param_issues:
        for msg in param_issues:
            print(f"ERROR: {msg}", file=sys.stderr)
        if skip_pre:
            print(
                "ERROR: GINC_MLM_SKIP_PRETRAIN=1 but ckpts mismatch job MLM params "
                "(likely M0/M1 ckpts with M2 job). Re-run A1 or fix env.",
                file=sys.stderr,
            )
            return 1
        print(
            "WARNING: ckpt params mismatch job env — B1 will load stale A1 unless "
            "you re-run pretrain.",
            file=sys.stderr,
        )

    try:
        snap = load_ckpt_snapshot(paths[0])
        if snap:
            print(
                "A1 ckpt snapshot (block 0): "
                f"mask_scheme={snap.get('mlm_mask_scheme', '?')} "
                f"mask_frac={snap.get('mlm_mask_frac', '?')} "
                f"seq_len={snap.get('mlm_seq_len', '?')}"
            )
    except Exception as exc:
        print(f"WARNING: could not read ckpt snapshot: {exc}", file=sys.stderr)

    print("A1 checkpoint verify OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
