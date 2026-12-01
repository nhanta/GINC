"""
Imputation confidence → suspicion scores for refine QC (hap layout).

Reads imputed VCF via bcftools (single streaming pass).

Sample FORMAT priority (field-based, not tool-name hard-code):
  AP1/AP2 → HDS → DS → GP
so Beagle (AP), Minimac (HDS), IMPUTE5 (DS+GP) and future tools share one rule.

Per-locus INFO R² (DR2/R2/RSQ/…) is merged with sample suspicion via max().
"""

from __future__ import annotations

import re
import shutil
import subprocess
import time
from typing import Literal, Optional, Tuple

import numpy as np

ImputeToolProfile = Literal["beagle", "minimac", "none"]
SampleSuspicionSource = Literal["AP1/AP2", "HDS", "DS", "GP", ""]

_INFO_R2_KEYS = ("R2", "RSQ", "Rsq", "ER2", "DR2")


def suspicion_from_gp_max(gp_max: np.ndarray) -> np.ndarray:
    """gp_max in [0, 1]: max genotype probability (Beagle GP)."""
    return np.clip(1.0 - np.asarray(gp_max, dtype=np.float32), 0.0, 1.0)


def suspicion_from_diploid_dosage_fraction(ds: np.ndarray) -> np.ndarray:
    """
    Minimac/IMPUTE: DS is expected alt count in [0, 2].
    High suspicion when DS is far from integers 0, 1, 2 (e.g. 0.5, 1.5).
    DS=1 (confident het dosage) → suspicion 0.
    """
    ds = np.asarray(ds, dtype=np.float32)
    dist = np.minimum(np.minimum(np.abs(ds), np.abs(ds - 1.0)), np.abs(ds - 2.0))
    return np.clip(2.0 * dist, 0.0, 1.0)


def suspicion_from_hap_dosage(dosage: np.ndarray) -> np.ndarray:
    """Beagle AP / Minimac HDS: per-hap alt allele probability in [0, 1]; peak near 0.5."""
    dosage = np.asarray(dosage, dtype=np.float32)
    return np.clip(1.0 - 2.0 * np.abs(dosage - 0.5), 0.0, 1.0)


def suspicion_from_info_r2(r2: np.ndarray) -> np.ndarray:
    """Variant-level INFO R2/DR2 → suspicion ``1-R²`` (NaN where R² missing)."""
    arr = np.asarray(r2, dtype=np.float32)
    out = np.full_like(arr, np.nan, dtype=np.float32)
    ok = np.isfinite(arr)
    if ok.any():
        out[ok] = np.clip(1.0 - arr[ok], 0.0, 1.0)
    return out


def expand_diploid_to_hap(diploid: np.ndarray, n_hap: int) -> np.ndarray:
    """Repeat each diploid column twice (sample → two haplotypes)."""
    d = np.asarray(diploid, dtype=np.float32)
    if d.ndim == 1:
        d = d[:, None]
    out = np.repeat(d, 2, axis=1)
    if out.shape[1] > n_hap:
        return out[:, :n_hap]
    if out.shape[1] < n_hap:
        pad = np.zeros((out.shape[0], n_hap - out.shape[1]), dtype=np.float32)
        return np.concatenate([out, pad], axis=1)
    return out


def resolve_sample_suspicion_source(
    has_ap: bool,
    has_hds: bool,
    has_ds: bool,
    has_gp: bool,
) -> SampleSuspicionSource:
    """Field priority shared by all imputers: AP1/AP2 → HDS → DS → GP."""
    if has_ap:
        return "AP1/AP2"
    if has_hds:
        return "HDS"
    if has_ds:
        return "DS"
    if has_gp:
        return "GP"
    return ""


def detect_impute_profile(
    format_ids: set[str],
    info_ids: set[str],
    override: str = "auto",
) -> ImputeToolProfile:
    """
    Label for INFO-key preference / logging. Sample FORMAT selection is
    ``resolve_sample_suspicion_source`` (not this override).

    ``none`` only when the VCF has no usable FORMAT/INFO suspicion fields.
    """
    if override not in ("auto", "beagle", "minimac", "impute"):
        raise ValueError(
            f"impute_tool must be auto, beagle, minimac, or impute; got {override!r}"
        )

    has_gp = "GP" in format_ids
    has_ap = "AP1" in format_ids and "AP2" in format_ids
    has_hds = "HDS" in format_ids
    has_ds = "DS" in format_ids
    has_info_r2 = any(k in info_ids for k in _INFO_R2_KEYS)
    usable = has_ap or has_hds or has_ds or has_gp or has_info_r2
    if not usable:
        return "none"

    if override == "beagle":
        return "beagle"
    if override in ("minimac", "impute"):
        return "minimac"
    # auto: label only (AP → beagle-like INFO preference; else minimac-like).
    if has_ap:
        return "beagle"
    if has_hds or has_ds:
        return "minimac"
    return "beagle" if has_gp else "minimac"


def _parse_vcf_header_text(text: str) -> tuple[set[str], set[str]]:
    format_ids: set[str] = set()
    info_ids: set[str] = set()
    for line in text.splitlines():
        if line.startswith("##FORMAT=<ID="):
            m = re.search(r"##FORMAT=<ID=([^,>]+)", line)
            if m:
                format_ids.add(m.group(1))
        elif line.startswith("##INFO=<ID="):
            m = re.search(r"##INFO=<ID=([^,>]+)", line)
            if m:
                info_ids.add(m.group(1))
        elif line.startswith("#CHROM"):
            cols = line.split("\t")
            if len(cols) > 8 and cols[8]:
                format_ids.update(x for x in cols[8].split(":") if x)
    return format_ids, info_ids


def _suspicion_from_gp_text(value: str) -> float:
    if not value or value == ".":
        return 0.0
    parts = []
    for token in value.split(","):
        token = token.strip()
        if not token or token == ".":
            continue
        try:
            parts.append(float(token))
        except ValueError:
            continue
    if not parts:
        return 0.0
    return float(suspicion_from_gp_max(np.array([max(parts[:3])], dtype=np.float32))[0])


def _suspicion_from_ds_fraction_text(value: str) -> float:
    if not value or value == ".":
        return 0.0
    try:
        ds = float(value)
    except ValueError:
        return 0.0
    return float(suspicion_from_diploid_dosage_fraction(np.array([ds], dtype=np.float32))[0])


def _run_bcftools(args: list[str]) -> str:
    proc = subprocess.run(args, check=True, capture_output=True, text=True)
    return proc.stdout


def _bcftools_header(vcf_path: str) -> tuple[set[str], set[str]]:
    return _parse_vcf_header_text(_run_bcftools(["bcftools", "view", "-h", vcf_path]))


def _bcftools_variant_count(vcf_path: str) -> int:
    try:
        return int(_run_bcftools(["bcftools", "index", "-n", vcf_path]).strip())
    except (subprocess.CalledProcessError, ValueError):
        count = 0
        proc = subprocess.Popen(
            ["bcftools", "view", "-H", vcf_path],
            stdout=subprocess.PIPE,
            text=True,
        )
        assert proc.stdout is not None
        for _ in proc.stdout:
            count += 1
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f"bcftools view -H failed for {vcf_path}")
        return count


def _bcftools_n_samples(vcf_path: str) -> int:
    return len(_run_bcftools(["bcftools", "query", "-l", vcf_path]).splitlines())


def _parse_info_float(text: str) -> float:
    text = text.strip()
    if not text or text == ".":
        return float("nan")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _info_keys_for_profile(info_ids: set[str], profile: ImputeToolProfile) -> list[str]:
    keys = [k for k in _INFO_R2_KEYS if k in info_ids]
    if profile == "beagle":
        beagle_first = [k for k in ("DR2", "R2", "RSQ", "Rsq", "ER2") if k in info_ids]
        return beagle_first if beagle_first else keys
    return keys


def _build_query_expr(
    sample_source: SampleSuspicionSource,
    info_keys: list[str],
) -> tuple[str, list[str]]:
    """Build bcftools -f expression for INFO keys + one sample FORMAT source."""
    prefix_parts = [f"%INFO/{k}" for k in info_keys]
    sample_fields: list[str] = []
    sources: list[str] = []

    if sample_source == "AP1/AP2":
        sample_fields.append("%AP1:%AP2")
        sources.append("AP1/AP2")
    elif sample_source == "HDS":
        sample_fields.append("%HDS")
        sources.append("HDS")
    elif sample_source == "DS":
        sample_fields.append("%DS")
        sources.append("DS")
    elif sample_source == "GP":
        sample_fields.append("%GP")
        sources.append("GP")

    sources.extend(f"INFO/{k}" for k in info_keys)

    expr_parts = prefix_parts[:]
    if sample_fields:
        expr_parts.append(f"[{':'.join(sample_fields)}\t]")
    expr = "\t".join(expr_parts)
    if expr and not expr.endswith("\n"):
        expr += "\n"
    return expr, sources


def _stream_bcftools_lines(vcf_path: str, query_expr: str):
    proc = subprocess.Popen(
        ["bcftools", "query", "-f", query_expr, vcf_path],
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            yield line.rstrip("\n")
    finally:
        proc.stdout.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"bcftools query failed (exit {rc}) for {vcf_path}")


def _parse_beagle_sample_row(
    sample_blob: str,
    n_samples: int,
    n_hap: int,
    has_gp: bool,
    has_ap: bool,
) -> np.ndarray:
    """GP → same suspicion on both haps; AP1/AP2 → native hap columns."""
    row = np.zeros(n_hap, dtype=np.float32)
    if not sample_blob:
        return row

    for s_idx, sample_val in enumerate(sample_blob.rstrip("\t").split("\t")):
        if s_idx >= n_samples:
            break
        parts = sample_val.split(":")
        offset = 0
        if has_gp:
            if offset < len(parts):
                gp_sus = _suspicion_from_gp_text(parts[offset])
                if 2 * s_idx < n_hap:
                    row[2 * s_idx] = max(row[2 * s_idx], gp_sus)
                if 2 * s_idx + 1 < n_hap:
                    row[2 * s_idx + 1] = max(row[2 * s_idx + 1], gp_sus)
            offset += 1
        if has_ap:
            ap_idx = offset
            if ap_idx + 1 < len(parts):
                try:
                    ap1 = float(parts[ap_idx])
                    ap2 = float(parts[ap_idx + 1])
                except ValueError:
                    continue
                if 2 * s_idx < n_hap:
                    row[2 * s_idx] = max(
                        row[2 * s_idx], float(suspicion_from_hap_dosage(ap1))
                    )
                if 2 * s_idx + 1 < n_hap:
                    row[2 * s_idx + 1] = max(
                        row[2 * s_idx + 1], float(suspicion_from_hap_dosage(ap2))
                    )
    return row


def _suspicion_from_hds_text(value: str) -> tuple[float, float] | None:
    """Minimac HDS usually stores two haploid alternate dosages: h1,h2."""
    if not value or value == ".":
        return None
    parts = value.replace("|", ",").split(",")
    if len(parts) < 2:
        return None
    try:
        h1 = float(parts[0])
        h2 = float(parts[1])
    except ValueError:
        return None
    s1 = float(suspicion_from_hap_dosage(np.array([h1], dtype=np.float32))[0])
    s2 = float(suspicion_from_hap_dosage(np.array([h2], dtype=np.float32))[0])
    return s1, s2


def _parse_minimac_sample_row(
    sample_blob: str,
    n_samples: int,
    n_hap: int,
    source: str,
) -> np.ndarray:
    """HDS gives hap-level uncertainty; GP/DS fall back to diploid uncertainty."""
    row = np.zeros(n_hap, dtype=np.float32)
    if not sample_blob:
        return row

    for s_idx, sample_val in enumerate(sample_blob.rstrip("\t").split("\t")):
        if s_idx >= n_samples:
            break
        value = sample_val.strip()
        if source == "HDS":
            hds = _suspicion_from_hds_text(value)
            if hds is None:
                continue
            h1_sus, h2_sus = hds
            if 2 * s_idx < n_hap:
                row[2 * s_idx] = max(row[2 * s_idx], h1_sus)
            if 2 * s_idx + 1 < n_hap:
                row[2 * s_idx + 1] = max(row[2 * s_idx + 1], h2_sus)
        elif source == "GP":
            gp_sus = _suspicion_from_gp_text(value)
            if 2 * s_idx < n_hap:
                row[2 * s_idx] = max(row[2 * s_idx], gp_sus)
            if 2 * s_idx + 1 < n_hap:
                row[2 * s_idx + 1] = max(row[2 * s_idx + 1], gp_sus)
        else:
            ds_sus = _suspicion_from_ds_fraction_text(value)
            if 2 * s_idx < n_hap:
                row[2 * s_idx] = max(row[2 * s_idx], ds_sus)
            if 2 * s_idx + 1 < n_hap:
                row[2 * s_idx + 1] = max(row[2 * s_idx + 1], ds_sus)
    return row


def load_vcf_suspicion_matrix(
    vcf_path: str,
    n_hap: Optional[int] = None,
    impute_tool: str = "auto",
) -> Tuple[np.ndarray, dict]:
    """
    Build (n_var, n_hap) suspicion matrix from an imputed VCF via bcftools query.

    Sample FORMAT: AP1/AP2 → HDS → DS → GP. Locus INFO R² merged via max().
    """
    if not shutil.which("bcftools"):
        raise RuntimeError(
            "bcftools is required to parse imputation VCF confidence fields. "
            "Load the bcftools module or pass a precomputed -impute_confidence sidecar."
        )

    format_ids, info_ids = _bcftools_header(vcf_path)
    profile = detect_impute_profile(format_ids, info_ids, override=impute_tool)
    n_var = _bcftools_variant_count(vcf_path)
    n_samples = _bcftools_n_samples(vcf_path)
    inferred_n_hap = 2 * n_samples if n_hap is None else n_hap

    has_gp = "GP" in format_ids
    has_ds = "DS" in format_ids
    has_ap = "AP1" in format_ids and "AP2" in format_ids
    has_hds = "HDS" in format_ids
    sample_source = resolve_sample_suspicion_source(has_ap, has_hds, has_ds, has_gp)
    info_keys = _info_keys_for_profile(info_ids, profile)

    empty_meta = {
        "profile": profile,
        "has_gp": has_gp,
        "has_ds": has_ds,
        "has_ap": has_ap,
        "has_hds": has_hds,
        "sample_source": sample_source,
        "info_keys": info_keys,
        "sources": [],
        "n_var": n_var,
        "n_hap": inferred_n_hap,
        "n_r2": 0,
        "info_r2_raw": np.full(n_var, np.nan, dtype=np.float32),
    }

    if profile == "none" or (not sample_source and not info_keys):
        return np.zeros((n_var, inferred_n_hap), dtype=np.float32), empty_meta

    query_expr, sources = _build_query_expr(sample_source, info_keys)
    mat = np.zeros((n_var, inferred_n_hap), dtype=np.float32)
    info_r2_raw = np.full(n_var, np.nan, dtype=np.float32)
    info_r2_sites = 0
    t0 = time.time()
    log_every = max(1, int(n_var // 10)) if n_var > 0 else 1
    print(
        f"impute_confidence: streaming VCF suspicion n_var={n_var} n_hap={inferred_n_hap} "
        f"profile={profile} sample_source={sample_source or 'none'} sources={sources}",
        flush=True,
    )

    for var_idx, line in enumerate(_stream_bcftools_lines(vcf_path, query_expr)):
        if var_idx >= n_var:
            break
        cols = line.split("\t")
        info_start = 0
        for k_i, _key in enumerate(info_keys):
            if k_i >= len(cols):
                break
            r2 = _parse_info_float(cols[k_i])
            if np.isfinite(r2):
                r2_c = float(np.clip(r2, 0.0, 1.0))
                # Keep first finite INFO R² key as raw DR2/R2 for α gate.
                if not np.isfinite(info_r2_raw[var_idx]):
                    info_r2_raw[var_idx] = r2_c
                sus = float(suspicion_from_info_r2(np.array([r2_c], dtype=np.float32))[0])
                mat[var_idx, :] = np.maximum(mat[var_idx, :], sus)
                info_r2_sites += 1
            info_start = k_i + 1

        if sample_source and info_start < len(cols):
            sample_blob = "\t".join(cols[info_start:])
            if sample_source == "AP1/AP2":
                row = _parse_beagle_sample_row(
                    sample_blob,
                    n_samples,
                    inferred_n_hap,
                    has_gp=False,
                    has_ap=True,
                )
            elif sample_source == "GP":
                row = _parse_beagle_sample_row(
                    sample_blob,
                    n_samples,
                    inferred_n_hap,
                    has_gp=True,
                    has_ap=False,
                )
            else:
                # HDS or DS
                row = _parse_minimac_sample_row(
                    sample_blob, n_samples, inferred_n_hap, sample_source
                )
            mat[var_idx, :] = np.maximum(mat[var_idx, :], row)

        if (var_idx + 1) % log_every == 0 or (var_idx + 1) == n_var:
            print(
                f"impute_confidence: {var_idx + 1}/{n_var} variants "
                f"elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    meta = {
        **empty_meta,
        "sources": sources,
        "n_r2": info_r2_sites,
        "info_r2_raw": info_r2_raw,
    }
    print(
        f"impute_confidence: done n_var={n_var} elapsed={time.time() - t0:.1f}s "
        f"mean={float(mat.mean()):.4f}",
        flush=True,
    )
    return mat, meta


def load_confidence_sidecar(path: str) -> np.ndarray:
    """Load (n_var, n_hap) suspicion sidecar; same layout as .hap (space-separated)."""
    arr = np.loadtxt(path, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    return np.clip(arr, 0.0, 1.0)


def load_info_r2_values(path: str) -> np.ndarray:
    """Load raw (n_var,) INFO R² / DR2 values in [0, 1] (one row per variant)."""
    arr = np.loadtxt(path, dtype=np.float32)
    return np.clip(np.asarray(arr, dtype=np.float32).reshape(-1), 0.0, 1.0)


def load_info_r2_sidecar(path: str) -> np.ndarray:
    """Load (n_var,) INFO R2 values; converted to suspicion = 1 - R2 for Q merge."""
    return suspicion_from_info_r2(load_info_r2_values(path))


def load_vcf_info_r2_vector(
    vcf_path: str,
    impute_tool: str = "auto",
) -> np.ndarray:
    """Stream INFO DR2/R2/… only → (n_var,) raw R² (NaN where missing)."""
    if not shutil.which("bcftools"):
        raise RuntimeError(
            "bcftools is required to parse INFO R2/DR2 from an imputed VCF."
        )
    _format_ids, info_ids = _bcftools_header(vcf_path)
    profile = detect_impute_profile(_format_ids, info_ids, override=impute_tool)
    n_var = _bcftools_variant_count(vcf_path)
    info_keys = _info_keys_for_profile(info_ids, profile)
    out = np.full(n_var, np.nan, dtype=np.float32)
    if not info_keys:
        print(
            f"impute_confidence: WARNING no INFO R2 keys on {vcf_path} "
            f"(profile={profile})",
            flush=True,
        )
        return out
    # Query only the first INFO R2 key (profile order already prefers DR2 for Beagle).
    key = info_keys[0]
    query_expr = f"%INFO/{key}\n"
    print(
        f"impute_confidence: streaming INFO {key} n_var={n_var} from {vcf_path}",
        flush=True,
    )
    n_ok = 0
    for var_idx, line in enumerate(_stream_bcftools_lines(vcf_path, query_expr)):
        if var_idx >= n_var:
            break
        r2 = _parse_info_float(line.strip())
        if np.isfinite(r2):
            out[var_idx] = float(np.clip(r2, 0.0, 1.0))
            n_ok += 1
    print(
        f"impute_confidence: INFO {key} done finite={n_ok}/{n_var}",
        flush=True,
    )
    return out


def merge_tool_suspicion(
    sample_block: Optional[np.ndarray],
    info_r2_block: Optional[np.ndarray],
    n_hap: int,
) -> Optional[np.ndarray]:
    """
    Combine optional (n_var, n_hap) sample suspicion with optional (n_var,) INFO R2.

    Returns (n_var, n_hap) or None if both inputs are None.

    INFO R² suspicion is merged only on **finite** loci. IMPUTE (no DR2/R2)
    yields an all-NaN INFO vector; ``np.maximum(DS, NaN)`` would poison the
    whole matrix and collapse tool_topk to empty (AF0-only Q). Historical
    IMPUTE +0.57 needs flat DS top-β ∪ AF0, so NaN INFO must not wipe DS.
    """
    out = None
    if sample_block is not None:
        block = np.asarray(sample_block, dtype=np.float32)
        if block.ndim == 1:
            block = block[:, None]
        if block.shape[1] == 1 and n_hap > 1:
            block = np.broadcast_to(block, (block.shape[0], n_hap)).copy()
        elif block.shape[1] != n_hap:
            block = expand_diploid_to_hap(block, n_hap) if block.shape[1] * 2 >= n_hap else block
            if block.shape[1] != n_hap:
                raise ValueError(
                    f"Confidence block columns {block.shape[1]} != n_hap {n_hap}"
                )
        out = np.clip(np.nan_to_num(block, nan=0.0), 0.0, 1.0)

    if info_r2_block is not None:
        r2 = np.asarray(info_r2_block, dtype=np.float32).reshape(-1)
        finite = np.isfinite(r2)
        if not bool(finite.any()):
            # No usable INFO R² (typical IMPUTE) — keep sample DS/GP alone.
            pass
        elif r2.size == 1 and out is not None:
            out = np.maximum(out, float(r2[0]))
        else:
            sus_locus = np.clip(np.nan_to_num(r2, nan=0.0), 0.0, 1.0)
            if out is None:
                out = np.broadcast_to(
                    sus_locus[:, None], (sus_locus.shape[0], n_hap)
                ).copy()
                # Zero loci with missing R² so they do not fake high suspicion.
                out[~finite, :] = 0.0
            else:
                n = min(out.shape[0], r2.shape[0])
                idx = np.nonzero(finite[:n])[0]
                if idx.size:
                    out[idx, :] = np.maximum(out[idx, :], sus_locus[idx, None])

    return out
