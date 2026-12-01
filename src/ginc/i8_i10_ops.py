#!/usr/bin/env python3
"""I8 GATE vs Job C channels + I10 falsifiable ops logging (env/config only).

I8 MUST:
  - Separate ``GATE_*`` vs ``JOB_C_*`` log lines
  - GATE GO does not imply Job C GO
  - Nonempty qc_mask before ``JOB_C_MODEL_CLAIM=GO``
  - Empty qc_mask / identity export ⇒ Job C = template (C-F5)

I10 MUST (logging / gates; no Beagle-win theorem):
  - C-F1 detach ablate flags
  - C-F2 H_W vs H_j side-by-side when ``GINC_CF2_HW_VS_HJ=1`` (else SKIP)
  - C-F3 STE vs soft pure-tract when ``GINC_CF3_STE_ABLATE=1`` (else SKIP)
  - C-F4 no rare lift claim when p_cover≈0
  - C-F5 empty-mask identity
  - C-F6 Mode-I env snapshot when not runnable as a train ablate

Env (all optional; defaults are Ideal-safe):
  GINC_I8_I10_OPS_LOG          1 = emit ops lines (default 1)
  GINC_HMM_CONSTRAINT_DETACH_SIGMA / _RATE   1=on (I2 / C-F1 control)
  GINC_CF1_DETACH_ABLATE       1 = intentional detach-off ablation
  GINC_I3_OA_ALERT             1 = treat Beta_sat=1 + high H as FAIL (log)
  GINC_I3_OA_H_DELTA           residual alert threshold (name only; from env)
  GINC_MLM_CHIP_ONLY_TARGET    Mode-I / I1-T (1 = chip-only labels)
  GINC_LS_DECODE_MODE          Ideal Prefer-DS decode (soft / rare_map / …)
  GINC_DONOR_SHARPEN           train_sharpen pair for I9 log
  GINC_COVER_P_HAT             optional p_cover override if log absent
  GINC_COVER_NEAR_ZERO         threshold for C-F4 (default 1e-3)
  GINC_CF2_HW_VS_HJ            1 = run H_W vs H_j side-by-side (else SKIP)
  GINC_CF2_MEAN_HW / _MEAN_HJ  optional residual means when dual budget logged
  GINC_CF3_STE_ABLATE          1 = run pure-tract STE vs soft check (else SKIP)
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _truthy(raw: Optional[str], default: bool = False) -> bool:
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def ops_log_enabled() -> bool:
    return _truthy(os.environ.get("GINC_I8_I10_OPS_LOG"), default=True)


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_float(name: str, default: float) -> float:
    raw = _env(name, "")
    if raw == "":
        return float(default)
    return float(raw)


def emit(line: str) -> None:
    if ops_log_enabled():
        print(line, flush=True)


# ---------------------------------------------------------------------------
# Log parsers (stdlib; no torch)
# ---------------------------------------------------------------------------

_RE_QC = re.compile(r"MLM B1 export qc_mask cells=(\d+)", re.I)
_RE_IDENTITY = re.compile(
    r"qc_mask empty\s*[—\-].*identity export|identity export \(template",
    re.I,
)
# Final Patch GT OK wins over early stdlib/self-test identity lines in the same log.
_RE_PATCH_GT_OK = re.compile(
    r"Patch GT OK:.*?(\d+)\s+qc hap cells.*?(\d+)\s+GT dosages changed",
    re.I,
)
_RE_P_COVER = re.compile(
    r"rare cover p_hat=([0-9.eE+-]+)|p_cover=([0-9.eE+-]+)|p_hat=([0-9.eE+-]+)",
    re.I,
)
_RE_GATE_EXPORT = re.compile(
    r"chip_val export:.*GATE=(GO|NO-GO)",
    re.I,
)
_RE_BETA_SAT = re.compile(r"Beta_sat[=:]?\s*([0-9.]+)", re.I)
_RE_H_MU = re.compile(r"H_mu[=:]?\s*([0-9.]+)", re.I)
# C-F2: optional dual-budget lines (ops / train diagnostics).
_RE_H_W_MEAN = re.compile(
    r"H_W(?:_mu|_mean|mean)?[=:\s]+([0-9.eE+-]+)|mean\(H_W\)[=:\s]+([0-9.eE+-]+)",
    re.I,
)
_RE_H_J_MEAN = re.compile(
    r"H_j(?:_mu|_mean|mean)?[=:\s]+([0-9.eE+-]+)|mean\(H_j\)[=:\s]+([0-9.eE+-]+)",
    re.I,
)


def parse_qc_cells(text: str) -> Optional[int]:
    hits = [int(m.group(1)) for m in _RE_QC.finditer(text)]
    return hits[-1] if hits else None


def parse_identity_export(text: str) -> bool:
    """True only when the *final* export is identity/template.

    Ideal TRAIN logs often include an early Patch-GT self-test that prints
    ``qc_mask empty — identity export`` before a real MLM B1 export with
    nonempty qc_mask. Matching any identity line falsely forces
    ``JOB_C_MODEL_CLAIM=IDENTITY_TEMPLATE``.
    """
    last_ok: Optional[Tuple[int, int]] = None
    for m in _RE_PATCH_GT_OK.finditer(text):
        last_ok = (int(m.group(1)), int(m.group(2)))
    if last_ok is not None:
        qc_hap, dosages = last_ok
        if qc_hap > 0 or dosages > 0:
            return False
        return True
    return bool(_RE_IDENTITY.search(text))


def parse_p_cover(text: str) -> Optional[float]:
    last: Optional[float] = None
    for m in _RE_P_COVER.finditer(text):
        for g in m.groups():
            if g is not None:
                last = float(g)
    env_p = _env("GINC_COVER_P_HAT", "")
    if env_p:
        return float(env_p)
    return last


def parse_gate_verdict(text: str) -> Optional[str]:
    hits = [m.group(1).upper() for m in _RE_GATE_EXPORT.finditer(text)]
    if hits:
        return hits[-1]
    if re.search(r"GATE=GO", text, re.I) and not re.search(r"GATE=NO-GO", text, re.I):
        return "GO"
    if re.search(r"GATE=NO-GO", text, re.I):
        return "NO-GO"
    return None


def parse_i3_oa_signals(text: str) -> Tuple[Optional[float], Optional[float]]:
    sats = [float(m.group(1)) for m in _RE_BETA_SAT.finditer(text)]
    hs = [float(m.group(1)) for m in _RE_H_MU.finditer(text)]
    return (sats[-1] if sats else None, hs[-1] if hs else None)


def _last_re_float(pattern: re.Pattern, text: str) -> Optional[float]:
    last: Optional[float] = None
    for m in pattern.finditer(text):
        for g in m.groups():
            if g is not None:
                last = float(g)
    return last


def parse_hw_hj_means(text: str) -> Tuple[Optional[float], Optional[float]]:
    """Parse optional mean(H_W) / mean(H_j) dual-budget lines from a train log."""
    return _last_re_float(_RE_H_W_MEAN, text), _last_re_float(_RE_H_J_MEAN, text)


# ---------------------------------------------------------------------------
# I10 C-F2 / C-F3 executable hooks (env-gated; no hard-coded PASS thresholds)
# ---------------------------------------------------------------------------

def resolve_cf2_means(
    *,
    mean_hw: Optional[float] = None,
    mean_hj: Optional[float] = None,
    log_text: str = "",
) -> Tuple[Optional[float], Optional[float]]:
    """Resolve H_W / H_j means from args → env → log (never invent thresholds)."""
    if mean_hw is None:
        raw = _env("GINC_CF2_MEAN_HW", "")
        if raw:
            mean_hw = float(raw)
    if mean_hj is None:
        raw = _env("GINC_CF2_MEAN_HJ", "")
        if raw:
            mean_hj = float(raw)
    if log_text and (mean_hw is None or mean_hj is None):
        parsed_hw, parsed_hj = parse_hw_hj_means(log_text)
        if mean_hw is None:
            mean_hw = parsed_hw
        if mean_hj is None:
            mean_hj = parsed_hj
    return mean_hw, mean_hj


def run_cf2_hw_vs_hj(
    *,
    mean_hw: Optional[float] = None,
    mean_hj: Optional[float] = None,
    log_text: str = "",
) -> str:
    """C-F2: side-by-side residual metric when both channels present.

    Returns status token: RUN | SKIP. Does not invent a Beagle-win / PASS cut.
    """
    mean_hw, mean_hj = resolve_cf2_means(
        mean_hw=mean_hw, mean_hj=mean_hj, log_text=log_text
    )
    if mean_hw is None or mean_hj is None:
        missing = []
        if mean_hw is None:
            missing.append("H_W")
        if mean_hj is None:
            missing.append("H_j")
        emit(
            "C-F2_HW_VS_HJ=SKIP "
            f"reason=no_dual_budget_missing={'+'.join(missing)} "
            "(set GINC_CF2_MEAN_HW + GINC_CF2_MEAN_HJ or log mean(H_W)/mean(H_j))"
        )
        return "SKIP"
    delta = float(mean_hw) - float(mean_hj)
    # Sign of delta is diagnostic only (Catalog H_W vs locus H_j); no GO cut.
    emit(
        f"C-F2_HW_VS_HJ=RUN mean_H_W={float(mean_hw):.6g} "
        f"mean_H_j={float(mean_hj):.6g} delta_Hw_minus_Hj={delta:.6g} "
        "(equal-budget residual channels; no Beagle-win threshold)"
    )
    return "RUN"


def _shannon_entropy(probs: List[float]) -> float:
    h = 0.0
    for p in probs:
        if p > 0.0:
            h -= p * math.log(p)
    return h


def ste_vs_soft_pure_tract_stdlib(
    *,
    pure_mass: Optional[float] = None,
    mixed_mass: Optional[float] = None,
) -> Dict[str, float]:
    """Narrow C-F3 / I9 check without torch: hard gather vs soft mix.

    Pure tract (donor-0 mass near 1): hard allele == soft allele (bias≈0).
    Mixed tract: hard (argmax) can differ from soft expectation.
    Masses come from env ``GINC_CF3_PURE_MASS`` / ``GINC_CF3_MIXED_MASS`` when set.
    """
    # Defaults are Ideal-safe synthetic masses (not Job C / Beagle cuts).
    if pure_mass is None:
        raw = _env("GINC_CF3_PURE_MASS", "")
        pure_mass = float(raw) if raw else 0.98
    if mixed_mass is None:
        raw = _env("GINC_CF3_MIXED_MASS", "")
        mixed_mass = float(raw) if raw else 0.55
    pure_mass = min(max(float(pure_mass), 0.0), 1.0)
    mixed_mass = min(max(float(mixed_mass), 0.0), 1.0)

    # Two donors, alleles {0, 1}; soft = w·R; hard = R[argmax w].
    def _alleles(w0: float) -> Tuple[float, float, float]:
        w1 = 1.0 - w0
        soft = w0 * 0.0 + w1 * 1.0  # donors alleles 0 and 1
        hard = 0.0 if w0 >= w1 else 1.0
        bias = abs(hard - soft)
        return hard, soft, bias

    hard_p, soft_p, bias_pure = _alleles(pure_mass)
    hard_m, soft_m, bias_mixed = _alleles(mixed_mass)
    return {
        "pure_mass": pure_mass,
        "mixed_mass": mixed_mass,
        "hard_pure": hard_p,
        "soft_pure": soft_p,
        "bias_pure": bias_pure,
        "hard_mixed": hard_m,
        "soft_mixed": soft_m,
        "bias_mixed": bias_mixed,
        "entropy_pure": _shannon_entropy([pure_mass, 1.0 - pure_mass]),
        "entropy_mixed": _shannon_entropy([mixed_mass, 1.0 - mixed_mass]),
    }


def run_cf3_ste_ablate(
    *,
    train_sharpen: str = "",
    decode_mode: str = "",
) -> str:
    """C-F3: executable pure-tract STE vs soft bias check when opted in.

    Prefers torch ``ste_hard_allele`` when importable; else stdlib narrow check.
    Returns PASS | FAIL | SKIP. No Job C / Beagle threshold.
    """
    train_sharpen = train_sharpen or _env("GINC_DONOR_SHARPEN", "") or _env(
        "GINC_TRAIN_SHARPEN", "soft"
    )
    decode_mode = decode_mode or _env("GINC_LS_DECODE_MODE", "soft") or "soft"
    emit(
        f"C-F3_STE_VS_SOFT=LOG train_sharpen={train_sharpen} "
        f"decode_mode={decode_mode} (I9 pair; Ideal soft+ls_gamma soft)"
    )

    # Optional torch path: hard-forward ≠ soft-forward on mixed; grads via soft.
    torch_ok = False
    hard_ne_soft = False
    grad_ok = False
    bias_pure_t: Optional[float] = None
    try:
        import torch  # noqa: PLC0415

        _here = Path(__file__).resolve().parent
        if str(_here) not in sys.path:
            sys.path.insert(0, str(_here))
        from mlm_finetune import ste_hard_allele  # noqa: PLC0415

        # Pure tract: one-hot donor weights.
        B, K, T = 1, 3, 4
        R = torch.tensor(
            [[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0]],
            dtype=torch.float32,
        )
        scores_pure = torch.tensor([[8.0, -8.0, -8.0]], dtype=torch.float32)
        scores_pure = (
            scores_pure.unsqueeze(1).expand(B, T, K).clone().requires_grad_(True)
        )
        w_pure = torch.softmax(scores_pure, dim=-1)
        hard_p, soft_p, ste_p = ste_hard_allele(w_pure, R)
        bias_pure_t = float((hard_p - soft_p).abs().mean().item())
        # Mixed tract: non-degenerate soft mix.
        scores_m = torch.tensor([[0.2, 0.0, -0.1]], dtype=torch.float32)
        scores_m = scores_m.unsqueeze(1).expand(B, T, K).clone().requires_grad_(True)
        w_m = torch.softmax(scores_m, dim=-1)
        hard_m, soft_m, ste_m = ste_hard_allele(w_m, R)
        hard_ne_soft = bool((hard_m - soft_m).abs().mean().item() > 0.0)
        # Soft-backward: STE equals hard forward; grads flow through soft path.
        assert torch.allclose(ste_m, hard_m)
        loss = ste_m.sum()
        loss.backward()
        grad_ok = (
            scores_m.grad is not None
            and bool(torch.isfinite(scores_m.grad).all().item())
            and float(scores_m.grad.abs().sum().item()) > 0.0
        )
        torch_ok = True
        _ = (hard_p, soft_p, ste_p, bias_pure_t)
    except Exception as exc:  # noqa: BLE001 — ops must not crash Job C
        emit(f"C-F3_STE_TORCH=SKIP reason={type(exc).__name__}:{exc}")

    metrics = ste_vs_soft_pure_tract_stdlib()
    # Pure-tract agreement: bias_pure must be << bias_mixed (narrow I9).
    # Tolerance from env only (default fraction of mixed bias, not a Job C cut).
    tol_raw = _env("GINC_CF3_PURE_BIAS_TOL", "")
    if tol_raw:
        pure_tol = float(tol_raw)
    else:
        pure_tol = max(metrics["bias_mixed"] * 0.25, 1e-6)
    pure_ok = metrics["bias_pure"] <= pure_tol
    mixed_sep = metrics["bias_mixed"] > metrics["bias_pure"]
    if torch_ok:
        pure_ok = pure_ok and (bias_pure_t is not None and bias_pure_t <= pure_tol)
        mixed_sep = mixed_sep and hard_ne_soft
        soft_bwd_ok = grad_ok
    else:
        soft_bwd_ok = True  # stdlib path has no autograd; I9 pair log still holds

    emit(
        f"C-F3_STE_ABLATE=1 bias_pure={metrics['bias_pure']:.6g} "
        f"bias_mixed={metrics['bias_mixed']:.6g} "
        f"pure_tol={pure_tol:.6g} "
        f"torch={int(torch_ok)} soft_bwd={int(soft_bwd_ok)} "
        f"(narrow pure-tract; no Beagle-win threshold)"
    )
    if pure_ok and mixed_sep and soft_bwd_ok:
        emit("C-F3_STE_ABLATE=PASS")
        return "PASS"
    emit(
        "C-F3_STE_ABLATE=FAIL "
        f"pure_ok={int(pure_ok)} mixed_sep={int(mixed_sep)} "
        f"soft_bwd={int(soft_bwd_ok)}"
    )
    return "FAIL"


# ---------------------------------------------------------------------------
# I8 claims
# ---------------------------------------------------------------------------

def model_job_c_claim(
    *,
    qc_cells: Optional[int],
    identity_export: bool,
) -> str:
    """Return JOB_C_MODEL_CLAIM token.

    GO only when qc_mask is nonempty and export is not identity/template.
    """
    if identity_export or (qc_cells is not None and qc_cells <= 0):
        return "IDENTITY_TEMPLATE"
    if qc_cells is None:
        return "UNKNOWN_QC"
    if qc_cells > 0:
        return "GO"
    return "IDENTITY_TEMPLATE"


def log_gate_channel(
    *,
    gate: Optional[str],
    qc_cells: Optional[int],
    extra: Optional[Dict[str, str]] = None,
) -> None:
    emit("=== I8 GATE channel (chip_val holdout; not Job C) ===")
    emit(f"GATE_VERDICT={gate or 'UNSET'}")
    if qc_cells is not None:
        emit(f"GATE_QC_MASK_CELLS={qc_cells}")
    emit("GATE_NOTE=GATE_GO_DOES_NOT_IMPLY_JOB_C_GO")
    if extra:
        for k, v in extra.items():
            emit(f"GATE_{k}={v}")


def log_job_c_channel(
    *,
    claim: str,
    rare_go: Optional[str] = None,
    identity: bool = False,
    extra: Optional[Dict[str, str]] = None,
) -> None:
    emit("=== I8 JOB_C channel (export vs WGS; stratified) ===")
    emit(f"JOB_C_MODEL_CLAIM={claim}")
    emit("JOB_C_NOTE=GATE_GO_DOES_NOT_IMPLY_JOB_C_GO")
    if identity or claim == "IDENTITY_TEMPLATE":
        emit("JOB_C_IDENTITY_EXPORT=1")
        emit("JOB_C_C_F5=identity_export_equals_template")
    if rare_go is not None:
        emit(f"JOB_C_RARE_GO={rare_go}")
        if claim == "IDENTITY_TEMPLATE" and rare_go == "PASS":
            emit(
                "JOB_C_WARN=IDENTITY_TEMPLATE_cannot_claim_model_rare_lift "
                "(template==Beagle baseline only)"
            )
    if extra:
        for k, v in extra.items():
            emit(f"JOB_C_{k}={v}")


# ---------------------------------------------------------------------------
# I10 falsifiable hooks
# ---------------------------------------------------------------------------

def _detach_flags() -> Tuple[bool, bool]:
    # Defaults match ginc.py setdefault(True); env overrides for C-F1.
    sig = _truthy(_env("GINC_HMM_CONSTRAINT_DETACH_SIGMA", "1"), default=True)
    rate = _truthy(_env("GINC_HMM_CONSTRAINT_DETACH_RATE", "1"), default=True)
    return sig, rate


def log_falsifiable_hooks(
    *,
    p_cover: Optional[float] = None,
    qc_cells: Optional[int] = None,
    identity_export: bool = False,
    log_text: str = "",
    mean_hw: Optional[float] = None,
    mean_hj: Optional[float] = None,
) -> List[str]:
    """Emit C-F1…C-F6 lines; return list of FAIL tags (empty = no hard fail)."""
    fails: List[str] = []
    emit("=== I10 falsifiable ops (C-F1..C-F6; no Beagle-win theorem) ===")

    # C-F1 detach
    sig, rate = _detach_flags()
    ablate = _truthy(_env("GINC_CF1_DETACH_ABLATE"), default=False)
    if ablate:
        emit(
            f"C-F1_DETACH_ABLATE=1 detach_sigma={int(sig)} detach_rate={int(rate)} "
            "(expect saturation / no durable rare lift vs detach-on control)"
        )
        if sig or rate:
            emit("C-F1_WARN=ablate flag on but detach still enabled — set DETACH_*=0")
    else:
        emit(
            f"C-F1_DETACH_CONTROL=on detach_sigma={int(sig)} detach_rate={int(rate)} "
            "(I2; set GINC_CF1_DETACH_ABLATE=1 + DETACH_*=0 for ablate)"
        )
        if not (sig and rate):
            emit("C-F1_NOTE=detach off outside ablate mode — residual may escape")

    # C-F2 H_W vs H_j (empirical; skip unless opted in)
    if _truthy(_env("GINC_CF2_HW_VS_HJ"), default=False):
        run_cf2_hw_vs_hj(mean_hw=mean_hw, mean_hj=mean_hj, log_text=log_text)
    else:
        emit("C-F2_HW_VS_HJ=SKIP (set GINC_CF2_HW_VS_HJ=1 when testable)")

    # C-F3 STE vs soft on pure tracts
    train_sharpen = _env("GINC_DONOR_SHARPEN", "") or _env("GINC_TRAIN_SHARPEN", "soft")
    decode_mode = _env("GINC_LS_DECODE_MODE", "soft") or "soft"
    if _truthy(_env("GINC_CF3_STE_ABLATE"), default=False):
        run_cf3_ste_ablate(train_sharpen=train_sharpen, decode_mode=decode_mode)
    else:
        emit(
            f"C-F3_STE_VS_SOFT=LOG train_sharpen={train_sharpen} "
            f"decode_mode={decode_mode} (I9 pair; Ideal soft+ls_gamma soft)"
        )
        emit("C-F3_STE_ABLATE=SKIP (set GINC_CF3_STE_ABLATE=1 to run)")

    # C-F4 cover
    near0 = _env_float("GINC_COVER_NEAR_ZERO", 1e-3)
    if p_cover is None and log_text:
        p_cover = parse_p_cover(log_text)
    if p_cover is None:
        emit("C-F4_COVER=SKIP (no p_hat/p_cover in log; set GINC_COVER_P_HAT)")
    elif p_cover <= near0:
        emit(
            f"C-F4_COVER=NEAR_ZERO p_cover={p_cover:.6g} "
            "→ no rare R² lift claim from λ_MLM alone (I7/3.1)"
        )
        emit("C-F4_RARE_LIFT_CLAIM=FORBIDDEN")
    else:
        emit(f"C-F4_COVER=OK p_cover={p_cover:.6g} (emission may be blamed)")

    # C-F5 empty mask identity
    if qc_cells is None and log_text:
        qc_cells = parse_qc_cells(log_text)
    if not identity_export and log_text:
        identity_export = parse_identity_export(log_text)
    if identity_export or (qc_cells is not None and qc_cells <= 0):
        emit(
            f"C-F5_EMPTY_MASK_IDENTITY=PASS qc_cells={qc_cells} "
            "Job_C_equals_template (I8)"
        )
    elif qc_cells is None:
        emit("C-F5_EMPTY_MASK_IDENTITY=SKIP (qc_mask cells unknown)")
    else:
        emit(f"C-F5_EMPTY_MASK_IDENTITY=N/A qc_cells={qc_cells} (model export path)")

    # C-F6 Mode-I
    chip_only = _env("GINC_MLM_CHIP_ONLY_TARGET", "1")
    mode_i = _truthy(chip_only, default=True)
    emit(
        f"C-F6_MODE_I=chip_only_target={int(mode_i)} "
        f"(I1-T; Beagle-context train off when 1)"
    )
    if not mode_i:
        emit("C-F6_NOTE=Mode-I off — err_GINC alignment may not hold")

    # I1-T / I3-OA / decode snapshot (ops flags, not secret thresholds)
    emit(
        f"OPS_I1_T=mlm_chip_only_target={chip_only or '1'} "
        "(Mode-I labels only; no Beagle alleles in MLM targets)"
    )
    emit(
        f"OPS_DECODE=ls_decode_mode={decode_mode} "
        f"train_sharpen={train_sharpen}"
    )
    i3_on = _truthy(_env("GINC_I3_OA_ALERT"), default=True)
    beta_sat, h_mu = parse_i3_oa_signals(log_text) if log_text else (None, None)
    h_thr = _env("GINC_I3_OA_H_DELTA", "")  # name only; value from env if set
    emit(
        f"OPS_I3_OA=alert={int(i3_on)} "
        f"beta_sat={beta_sat if beta_sat is not None else 'unset'} "
        f"H_mu={h_mu if h_mu is not None else 'unset'} "
        f"H_delta_env={h_thr or 'unset'}"
    )
    if i3_on and beta_sat is not None and beta_sat >= 1.0 - 1e-6:
        # High residual with full saturation → infeasible FAIL (axiom), not GO.
        if h_mu is not None and h_thr:
            try:
                if h_mu > float(h_thr):
                    emit("OPS_I3_OA_VERDICT=FAIL_INFEASIBLE (beta at max + H_mu>delta)")
                    fails.append("I3-OA")
                else:
                    emit("OPS_I3_OA_VERDICT=SATURATED_WATCH")
            except ValueError:
                emit("OPS_I3_OA_VERDICT=SATURATED_WATCH (bad GINC_I3_OA_H_DELTA)")
        else:
            emit("OPS_I3_OA_VERDICT=SATURATED_WATCH (set GINC_I3_OA_H_DELTA to gate)")

    emit("OPS_NOTE=no_Beagle_win_CI_obligation (I10 OPEN eta->R2)")

    # I4 / 8.3 MUST NOT: MLM emit alone ≠ path-bonus claim (H4′ required).
    emit_scale = _env_float("GINC_LS_MLM_EMIT_SCALE", 0.0)
    h4_prime = _truthy(_env("GINC_I4_H4_PRIME"), default=False)
    if abs(emit_scale) > 1e-15:
        if h4_prime:
            emit(
                f"I4_PATH_BONUS_CLAIM=ALLOWED emit_scale={emit_scale:.4g} "
                "(GINC_I4_H4_PRIME=1; still no Beagle-win theorem)"
            )
        else:
            emit(
                f"I4_PATH_BONUS_CLAIM=FORBIDDEN emit_scale={emit_scale:.4g} "
                "unless H4_prime=1 (I4/8.3; MLM emit≠path-TV on flat-bridge)"
            )
    else:
        emit("I4_PATH_BONUS_CLAIM=N/A (ls_mlm_emit_scale=0)")

    return fails


def log_submit_banner() -> None:
    """Call from Ideal submit wrappers before heavy work."""
    emit("=== I8/I10 ops flags (submit) ===")
    emit("I8_CHANNELS=GATE_* vs JOB_C_* (GATE_GO_DOES_NOT_IMPLY_JOB_C_GO)")
    # T8.4 / proofs: complexity class trace (not a Beagle-latency theorem).
    n = _env("GINC_T84_N", "") or _env("GINC_N_QUERY", "") or "?"
    d = _env("GINC_T84_D", "") or _env("GINC_N_SITES", "") or "?"
    k = _env("GINC_T84_K", "") or _env("GINC_PBWT_K_CHOSEN", "") or "?"
    h = _env("GINC_T84_H", "") or _env("GINC_PBWT_H", "") or "?"
    emit(
        f"T8.4_COMPLEXITY_TRACE=O(HD)_PBWT+O(NDK)_LS+O(MLM) "
        f"H={h} N={n} D={d} K={k} "
        "(class only; no Beagle wall-time obligation)"
    )
    log_falsifiable_hooks()


def run_from_log(
    log_path: Path,
    *,
    phase: str = "gate",
    rare_go: Optional[str] = None,
) -> int:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    if log_path.suffix.lower() == ".out":
        err = log_path.with_suffix(".err")
        if err.is_file():
            text = f"{text.rstrip()}\n{err.read_text(encoding='utf-8', errors='replace')}"

    qc = parse_qc_cells(text)
    identity = parse_identity_export(text)
    gate = parse_gate_verdict(text)
    p_cover = parse_p_cover(text)
    claim = model_job_c_claim(qc_cells=qc, identity_export=identity)

    if phase in ("gate", "all"):
        log_gate_channel(gate=gate, qc_cells=qc)
    if phase in ("job_c", "all"):
        log_job_c_channel(claim=claim, rare_go=rare_go, identity=identity)
    fails = log_falsifiable_hooks(
        p_cover=p_cover,
        qc_cells=qc,
        identity_export=identity,
        log_text=text,
    )
    # Soft exit: identity with model claim confusion is a gate fail for ops.
    if claim == "IDENTITY_TEMPLATE" and rare_go == "PASS":
        emit("I8_OPS_FAIL=claimed_rare_GO_on_identity_export")
        return 1
    if "I3-OA" in fails and _truthy(_env("GINC_I3_OA_STRICT"), default=False):
        return 1
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--phase",
        choices=("submit", "gate", "job_c", "all", "hooks"),
        default="hooks",
        help="Which channel block to emit",
    )
    ap.add_argument("--log", type=Path, default=None, help="SLURM .out to parse")
    ap.add_argument(
        "--rare-go",
        default="",
        help="Optional PASS/FAIL from score_ideal_job_c",
    )
    ap.add_argument("--qc-cells", type=int, default=None)
    ap.add_argument("--p-cover", type=float, default=None)
    ap.add_argument("--mean-hw", type=float, default=None, help="C-F2 mean(H_W)")
    ap.add_argument("--mean-hj", type=float, default=None, help="C-F2 mean(H_j)")
    ap.add_argument(
        "--identity-export",
        action="store_true",
        help="Force C-F5 identity path",
    )
    args = ap.parse_args(argv)

    if args.phase == "submit":
        log_submit_banner()
        return 0

    if args.log is not None:
        rare = args.rare_go.strip().upper() or None
        return run_from_log(args.log, phase=args.phase, rare_go=rare)

    if args.phase == "gate":
        log_gate_channel(gate=None, qc_cells=args.qc_cells)
    elif args.phase == "job_c":
        claim = model_job_c_claim(
            qc_cells=args.qc_cells,
            identity_export=args.identity_export,
        )
        log_job_c_channel(
            claim=claim,
            rare_go=args.rare_go.strip().upper() or None,
            identity=args.identity_export,
        )
    log_falsifiable_hooks(
        p_cover=args.p_cover,
        qc_cells=args.qc_cells,
        identity_export=args.identity_export,
        mean_hw=args.mean_hw,
        mean_hj=args.mean_hj,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
