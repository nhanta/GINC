#!/usr/bin/env python3
"""Exp paper figures + tables (R²-first contract; Fig 1–5).

Shared by Exp A/B/C/D via --exp-label / --fig-prefix. Contract:
  1  rare ΔR² | ΔIQS heatmaps (R² left; independent colourbars)
  2  rare ΔR² grouped bars + bootstrap 95% CI
  3  all-sites ΔR² | ΔIQS heatmaps
  4  rare ΔR² vs ΔIQS disagreement (heatmaps R²-left + scatter)
  5  scatter baseline rare R² vs ΔR² (ceiling)
  +  IMPUTE5 per-site ΔR² hist 0–1 vs 1–5 (H3 diagnostic)
  +  maf_delta TSV (dr2, diqs, dcr, dfscore) / Job C table

Concordance (CR) is table-only (Δ too small for heatmaps). Outputs under
results/exp_*/{paper,tables}/. Does not overwrite debug/*_with_GINC.png.

Example (from src/visualization):
  python exp_c_paper_figures.py \\
    --path ../../data/GAsP_chr19 \\
    --file-name GAsP_chr19_10kb_omni_filled_tags.imputed \\
    --output-root ../../results/exp_c \\
    --docs-tables ../../docs/experiments/tables \\
    --region chr19:240677-1432169 \\
    --recipe-tag nested_ginc \\
    --fig-prefix c
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

# Reuse loaders / constants from existing GINC comparison scripts.
from r2_comparison_with_ginc import (
    DEFAULT_BINS,
    DEFAULT_COLORS,
    DEFAULT_LABELS,
    MAF_COLUMN,
    PLOT_R2_COLUMN,
    TOOL_DISPLAY,
    display_phase,
    display_tool,
    find_result_file,
    load_all_data as load_r2_long,
    resolve_ginc_folder,
    resolve_metric_column,
    resolve_subdir_case_insensitive,
)
from IQS_comparison_with_ginc import (
    METRIC_COLUMN as IQS_COLUMN,
    load_all_data as load_iqs_long,
)

RARE_BIN = "0-1"
MID_LOW_BIN = "1-5"
ULTRA_MAF = 0.001  # Job C ultra threshold (fraction)
CR_COLUMN = "concordance_P0"
FSCORE_COLUMN = "F-score"

EXP_LABEL = "Experiment C"
COHORT_LABEL = "GAsP chromosome 19"
TITLE_DESIGN = "strong ancestry mismatch"
FIG_PREFIX = "c"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build paper figures (C1–C5 pack) and LaTeX/TSV tables for one experiment."
    )
    p.add_argument("--path", default="../../data/GAsP_chr19")
    p.add_argument(
        "--file-name", default="GAsP_chr19_10kb_omni_filled_tags.imputed"
    )
    p.add_argument("--tools", nargs="+", default=["beagle", "impute", "minimac"])
    p.add_argument(
        "--phasing-tools", nargs="+", default=["beagle", "eagle", "shapeit"]
    )
    p.add_argument("--ginc-dir", default="ginc")
    p.add_argument(
        "--ginc-layout", choices=["auto", "nested", "sibling"], default="auto"
    )
    p.add_argument("--metric", choices=["auto", "dosage_r2", "r2"], default="auto")
    p.add_argument(
        "--output-root",
        default="../../results/exp_c",
        help="Creates paper/ and tables/ underneath.",
    )
    p.add_argument(
        "--docs-tables",
        default="../../docs/experiments/tables",
        help="Also write maf_delta / job_c tables here (empty to skip).",
    )
    p.add_argument("--region", default="chr19:240677-1432169")
    p.add_argument(
        "--recipe-tag",
        default="nested_ginc",
        help="Softblend / recipe label drawn on figures (no hard-coded α).",
    )
    p.add_argument(
        "--exp-label",
        default=None,
        help="Figure/table experiment label (default: Experiment C).",
    )
    p.add_argument(
        "--cohort-label",
        default=None,
        help="Figure/table cohort label (default: GAsP chromosome 19).",
    )
    p.add_argument(
        "--design-label",
        default=None,
        help="Short design phrase in captions (default: strong ancestry mismatch).",
    )
    p.add_argument(
        "--fig-prefix",
        default="c",
        help="Filename prefix for paper PNGs (c→fig_c1_…; d→fig_d1_…; b→fig_b1_…).",
    )
    p.add_argument(
        "--paper-delta-tex",
        default="",
        help="Optional path for polished rare/all ΔIQS/ΔR²/ΔCR booktabs table.",
    )
    p.add_argument(
        "--paper-delta-label",
        default="tab:exp_c_delta_rare_all",
        help="LaTeX \\label{} for --paper-delta-tex.",
    )
    p.add_argument("--bootstrap", type=int, default=200, help="B for rare Δ CI.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dpi", type=int, default=200)
    return p.parse_args()


def ensure_dirs(root: str) -> Tuple[str, str]:
    paper = os.path.join(root, "paper")
    tables = os.path.join(root, "tables")
    os.makedirs(paper, exist_ok=True)
    os.makedirs(tables, exist_ok=True)
    return paper, tables


# Typography sized for ~6.5 in text width after includegraphics[width=\textwidth]
# (figure widths ~10–11 in → ticks land ~10–11 pt on the page).
FS_SUPTITLE = 22
FS_SUBTITLE = 17
FS_PANEL_TITLE = 18
FS_AXIS = 17
FS_TICK = 16
FS_CELL = 18
FS_LEGEND = 15
FS_CBAR = 15
FS_FOOTER = 13
FS_PANEL_LETTER = 18
FS_BAR_LABEL = 15
# The sizes above suit the large per-experiment report figures. Manuscript
# figures are drawn at print width: call use_print_sizes() first
# (see paper_print_style.py).


def use_print_sizes() -> None:
    """Switch the module font sizes to the print sizes of paper_print_style."""
    from paper_print_style import FS

    g = globals()
    g.update(
        FS_SUPTITLE=FS.TITLE, FS_SUBTITLE=FS.LABEL, FS_PANEL_TITLE=FS.TITLE,
        FS_AXIS=FS.LABEL, FS_TICK=FS.TICK, FS_CELL=FS.CELL, FS_LEGEND=FS.LEGEND,
        FS_CBAR=FS.LABEL, FS_FOOTER=FS.NOTE, FS_PANEL_LETTER=FS.LETTER,
        FS_BAR_LABEL=FS.CELL,
    )


def _new_figure(
    nrows,
    ncols,
    figsize,
    width_ratios=None,
    top=0.62,
    bottom=0.10,
    left=0.12,
    right=0.96,
    wspace=None,
):
    """Figure with headroom for title/subtitle (no title–axis clash)."""
    kw = {}
    if width_ratios is not None:
        kw["gridspec_kw"] = {"width_ratios": width_ratios}
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, **kw)
    fig.subplots_adjust(
        left=left,
        right=right,
        top=top,
        bottom=bottom,
        wspace=0.40 if wspace is None and ncols > 1 else (wspace if wspace is not None else 0.25),
        hspace=0.35,
    )
    return fig, axes


def fig_paper_title(fig, subtitle: str = "") -> None:
    """Short experiment label in figure coords; full wording lives in LaTeX captions."""
    # Leave vertical gap between title and subtitle so they do not touch in print.
    head = EXP_LABEL
    if subtitle:
        fig.text(0.5, 0.995, head, ha="center", va="top", fontsize=FS_SUPTITLE, fontweight="bold")
        fig.text(
            0.5, 0.935, subtitle, ha="center", va="top",
            fontsize=FS_SUBTITLE, color="#222222",
        )
    else:
        fig.text(0.5, 0.985, head, ha="center", va="top", fontsize=FS_SUPTITLE, fontweight="bold")


def fig_footer(fig, region: str, n_note: str = "", y: float = 0.02) -> None:
    """Optional region/n note. Prefer LaTeX captions; keep out of cramped PNGs."""
    # Intentionally no-op for paper figures: region/n live in .tex captions and
    # .meta.txt so they cannot collide with axis ticks when scaled.
    return


def write_fig_meta(
    png_path: str,
    file_name: str,
    recipe_tag: str,
    region: str,
    extra: str = "",
) -> None:
    meta = png_path.rsplit(".", 1)[0] + ".meta.txt"
    with open(meta, "w", encoding="utf-8") as f:
        f.write(f"exp={EXP_LABEL}\n")
        f.write(f"cohort={COHORT_LABEL}\n")
        f.write(f"region={region}\n")
        f.write(f"data_name={file_name}\n")
        f.write(f"recipe_tag={recipe_tag}\n")
        if extra:
            f.write(extra.rstrip() + "\n")


def add_panel_letter(ax, letter: str) -> None:
    # Offset from the axes corner in points (scales with figure size/DPI, not data coords).
    ax.annotate(
        f"({letter})",
        xy=(0.0, 1.0),
        xycoords="axes fraction",
        xytext=(-10, 6),
        textcoords="offset points",
        fontsize=FS_PANEL_LETTER,
        fontweight="bold",
        va="bottom",
        ha="right",
        annotation_clip=False,
        zorder=10,
    )


# Diverging scale from the architecture drawing: blue headers ↔ gold boxes.
PAPER_CMAP = LinearSegmentedColormap.from_list(
    "ginc_arch",
    ["#1588c1", "#f7f4ea", "#e3b631"],
)


def _cell_text_color(v: float, vmax: float) -> str:
    if not np.isfinite(v) or vmax <= 0:
        return "black"
    t = 0.5 + 0.5 * float(np.clip(v / vmax, -1.0, 1.0))
    r, g, b, _ = PAPER_CMAP(t)
    # Relative luminance: gold/mint stays dark text; deep blue uses white.
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if lum < 0.45 else "black"


def save_fig(
    fig,
    path: str,
    dpi: int,
    file_name: str = "",
    recipe_tag: str = "",
    region: str = "",
    meta_extra: str = "",
    close: bool = True,
) -> None:
    fig.savefig(
        path, dpi=dpi, bbox_inches="tight", facecolor="white", pad_inches=0.20,
    )
    if close:
        plt.close(fig)
    print(f"[OK] {path}")
    if file_name or recipe_tag:
        write_fig_meta(path, file_name, recipe_tag, region, meta_extra)


def fig_suptitle(fig, region: str, file_name: str, recipe_tag: str) -> None:
    fig_paper_title(fig)
    fig_footer(fig, region)


# ---------------------------------------------------------------------------
# Paired site-level frames (for correct site-mean Δ + bootstrap)
# ---------------------------------------------------------------------------


def _load_paired_site_table(
    root_path: str,
    file_name: str,
    tool: str,
    phasing: str,
    ginc_dir: str,
    ginc_layout: str,
    metric: str,
) -> Optional[pd.DataFrame]:
    """Return columns: position, WGS_MAF, r2_base, r2_ginc, iqs_base, iqs_ginc."""
    ginc_dir_r = resolve_subdir_case_insensitive(root_path, ginc_dir)
    base_folder = os.path.join(root_path, tool, phasing)
    ginc_folder = resolve_ginc_folder(
        root_path, tool, phasing, ginc_dir_r, ginc_layout
    )
    base_file = find_result_file(base_folder, file_name, prefer_ginc=False)
    ginc_file = find_result_file(ginc_folder, file_name, prefer_ginc=True)
    if not base_file or not ginc_file:
        return None

    b = pd.read_csv(base_file, sep="\t")
    g = pd.read_csv(ginc_file, sep="\t")
    if MAF_COLUMN not in b.columns or MAF_COLUMN not in g.columns:
        return None
    key = "position" if "position" in b.columns and "position" in g.columns else "SNP"
    if key not in b.columns or key not in g.columns:
        return None

    r2_b = resolve_metric_column(b, metric, base_file)
    r2_g = resolve_metric_column(g, metric, ginc_file)
    keep_b = [key, MAF_COLUMN, r2_b]
    keep_g = [key, r2_g]
    rename_b = {r2_b: "r2_base"}
    rename_g = {r2_g: "r2_ginc"}
    for src, dst_b, dst_g in (
        (IQS_COLUMN, "iqs_base", "iqs_ginc"),
        (CR_COLUMN, "cr_base", "cr_ginc"),
        (FSCORE_COLUMN, "fscore_base", "fscore_ginc"),
    ):
        if src in b.columns:
            keep_b.append(src)
            rename_b[src] = dst_b
        if src in g.columns:
            keep_g.append(src)
            rename_g[src] = dst_g

    bb = b[keep_b].rename(columns=rename_b)
    gg = g[keep_g].rename(columns=rename_g)
    m = bb.merge(gg, on=key, how="inner", suffixes=("", "_g"))
    m["tool"] = tool
    m["phasing_tool"] = phasing
    m["dr2"] = m["r2_ginc"] - m["r2_base"]
    if "iqs_base" in m.columns and "iqs_ginc" in m.columns:
        m["diqs"] = m["iqs_ginc"] - m["iqs_base"]
    else:
        m["diqs"] = np.nan
    if "cr_base" in m.columns and "cr_ginc" in m.columns:
        m["dcr"] = m["cr_ginc"] - m["cr_base"]
    else:
        m["dcr"] = np.nan
    if "fscore_base" in m.columns and "fscore_ginc" in m.columns:
        m["dfscore"] = m["fscore_ginc"] - m["fscore_base"]
    else:
        m["dfscore"] = np.nan
    return m


def load_all_paired(
    root_path: str,
    file_name: str,
    tools: List[str],
    phasing_tools: List[str],
    ginc_dir: str,
    ginc_layout: str,
    metric: str,
) -> pd.DataFrame:
    rows = []
    for tool in tools:
        for ph in phasing_tools:
            tab = _load_paired_site_table(
                root_path, file_name, tool, ph, ginc_dir, ginc_layout, metric
            )
            if tab is None:
                print(f"[WARN] No paired sites for {tool}/{ph}")
                continue
            rows.append(tab)
            print(f"[INFO] Paired {tool}/{ph}: n={len(tab)}")
    if not rows:
        raise ValueError("No paired site tables loaded.")
    return pd.concat(rows, ignore_index=True)


def assign_maf_bin(maf: pd.Series, bins: List[float], labels: List[str]) -> pd.Series:
    return pd.cut(
        maf, bins=bins, labels=labels, include_lowest=True, right=True
    )


# ---------------------------------------------------------------------------
# Aggregates
# ---------------------------------------------------------------------------


def _nanmean_col(g: pd.DataFrame, col: str) -> float:
    if col not in g.columns or not g[col].notna().any():
        return np.nan
    return float(np.nanmean(g[col]))


def _maf_delta_row(
    tool: str, ph: str, maf_bin: str, g: pd.DataFrame
) -> Dict[str, object]:
    return {
        "imputer": tool,
        "phaser": ph,
        "maf_bin": str(maf_bin),
        "n_sites": int(len(g)),
        "r2_base": _nanmean_col(g, "r2_base"),
        "r2_ginc": _nanmean_col(g, "r2_ginc"),
        "dr2": _nanmean_col(g, "dr2"),
        "iqs_base": _nanmean_col(g, "iqs_base"),
        "iqs_ginc": _nanmean_col(g, "iqs_ginc"),
        "diqs": _nanmean_col(g, "diqs"),
        "cr_base": _nanmean_col(g, "cr_base"),
        "cr_ginc": _nanmean_col(g, "cr_ginc"),
        "dcr": _nanmean_col(g, "dcr"),
        "fscore_base": _nanmean_col(g, "fscore_base"),
        "fscore_ginc": _nanmean_col(g, "fscore_ginc"),
        "dfscore": _nanmean_col(g, "dfscore"),
    }


def build_maf_delta_tsv(paired: pd.DataFrame) -> pd.DataFrame:
    data = paired.copy()
    data["maf_bin"] = assign_maf_bin(data[MAF_COLUMN], DEFAULT_BINS, DEFAULT_LABELS)
    rows = []
    for (tool, ph, maf_bin), g in data.groupby(
        ["tool", "phasing_tool", "maf_bin"], observed=True
    ):
        rows.append(_maf_delta_row(tool, ph, str(maf_bin), g))
    for (tool, ph), g in data.groupby(["tool", "phasing_tool"], observed=True):
        rows.append(_maf_delta_row(tool, ph, "all", g))
    out = pd.DataFrame(rows)
    bin_order = DEFAULT_LABELS + ["all"]
    out["maf_bin"] = pd.Categorical(out["maf_bin"], categories=bin_order, ordered=True)
    out["imputer"] = pd.Categorical(
        out["imputer"], categories=["beagle", "impute", "minimac"], ordered=True
    )
    out["phaser"] = pd.Categorical(
        out["phaser"], categories=["beagle", "eagle", "shapeit"], ordered=True
    )
    return out.sort_values(["imputer", "phaser", "maf_bin"]).reset_index(drop=True)


def cell_matrix(
    delta_df: pd.DataFrame,
    tools: List[str],
    phasers: List[str],
    maf_bin: str,
    value_col: str = "dr2",
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (values_pct, n_sites) shaped (n_phaser, n_imputer) for heatmap.

    Rows = phasers, cols = imputers (paper-friendly).
    """
    vals = np.full((len(phasers), len(tools)), np.nan)
    ns = np.full((len(phasers), len(tools)), 0, dtype=int)
    sub = delta_df[delta_df["maf_bin"].astype(str) == maf_bin]
    for i, ph in enumerate(phasers):
        for j, tool in enumerate(tools):
            hit = sub[(sub["imputer"] == tool) & (sub["phaser"] == ph)]
            if len(hit) == 0:
                continue
            vals[i, j] = float(hit.iloc[0][value_col]) * 100.0  # percentage points
            ns[i, j] = int(hit.iloc[0]["n_sites"])
    return vals, ns


def bootstrap_rare_delta(
    paired: pd.DataFrame,
    tool: str,
    ph: str,
    B: int,
    rng: np.random.Generator,
    value_col: str = "diqs",
) -> Tuple[float, float, float, int]:
    """Site-bootstrap mean Δ (pp) in rare bin. Returns mean, lo, hi, n."""
    bins = assign_maf_bin(paired[MAF_COLUMN], DEFAULT_BINS, DEFAULT_LABELS).astype(str)
    g = paired[
        (paired["tool"] == tool) & (paired["phasing_tool"] == ph) & (bins == RARE_BIN)
    ]
    if len(g) == 0 or value_col not in g.columns:
        return np.nan, np.nan, np.nan, 0
    d = g[value_col].to_numpy(dtype=float) * 100.0
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    if B <= 0 or n < 2:
        m = float(np.mean(d))
        return m, m, m, n
    boots = np.empty(B, dtype=float)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        boots[b] = float(np.mean(d[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(np.mean(d)), float(lo), float(hi), n


# ---------------------------------------------------------------------------
# Table C1 — Job C–style aggregates from evaluation.txt (cover optional)
# ---------------------------------------------------------------------------


def _find_per_sample(folder: str, file_name: str, prefer_ginc: bool) -> Optional[str]:
    if not os.path.isdir(folder):
        return None
    if prefer_ginc:
        patterns = [
            f"{file_name}.imputed.vcf.gz_per_sample_results.txt",
            f"{file_name}.imputed.imputed.vcf.gz_per_sample_results.txt",
            f"{file_name}.imputed.vcf_per_sample_results.txt",
        ]
    else:
        patterns = [
            f"{file_name}.vcf.gz_per_sample_results.txt",
            f"{file_name}.vcf_per_sample_results.txt",
            f"{file_name}.imputed.vcf.gz_per_sample_results.txt",
        ]
    for name in patterns:
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            if prefer_ginc or ".imputed.imputed." not in os.path.basename(path):
                return path
            if prefer_ginc:
                return path
    # fallback glob via find_result_file style
    import glob

    hits = sorted(glob.glob(os.path.join(folder, f"{file_name}*per_sample_results.txt")))
    if not hits:
        return None
    if prefer_ginc:
        double = [h for h in hits if ".imputed.imputed." in os.path.basename(h)]
        return (double or hits)[0]
    single = [h for h in hits if ".imputed.imputed." not in os.path.basename(h)]
    return (single or hits)[0]


def _mean_sample_r2(path: Optional[str]) -> float:
    if not path:
        return np.nan
    df = pd.read_csv(path, sep="\t")
    col = "dosage_r2" if "dosage_r2" in df.columns else "r2"
    return float(df[col].mean())


def _try_cover_from_job_c(tool_ph_dir: str) -> float:
    """Best-effort: parse p_hat / p_cover from newest mlm_job_c_* log if present."""
    import glob
    import re

    cands = sorted(
        glob.glob(os.path.join(tool_ph_dir, "mlm_job_c_r2*")),
        key=os.path.getmtime,
        reverse=True,
    )
    for d in cands[:5]:
        for pat in ("*.log", "*.txt", "*.out"):
            for f in glob.glob(os.path.join(d, pat)):
                try:
                    text = open(f, errors="ignore").read()
                except OSError:
                    continue
                m = re.search(
                    r"(?:rare cover p_hat|p_cover|p_hat)=([0-9.eE+-]+)", text
                )
                if m:
                    return float(m.group(1))
    return np.nan


def build_table_c1(
    root_path: str,
    file_name: str,
    tools: List[str],
    phasing_tools: List[str],
    ginc_dir: str,
    ginc_layout: str,
    paired: pd.DataFrame,
) -> pd.DataFrame:
    ginc_dir_r = resolve_subdir_case_insensitive(root_path, ginc_dir)
    rows = []
    for tool in tools:
        for ph in phasing_tools:
            base_folder = os.path.join(root_path, tool, ph)
            ginc_folder = resolve_ginc_folder(
                root_path, tool, ph, ginc_dir_r, ginc_layout
            )
            base_s = _find_per_sample(base_folder, file_name, prefer_ginc=False)
            ginc_s = _find_per_sample(ginc_folder, file_name, prefer_ginc=True)
            mean_b = _mean_sample_r2(base_s)
            mean_g = _mean_sample_r2(ginc_s)

            sub = paired[
                (paired["tool"] == tool) & (paired["phasing_tool"] == ph)
            ]
            if len(sub) == 0:
                continue
            ultra = sub[sub[MAF_COLUMN] <= ULTRA_MAF]
            iqs_b = float(sub["iqs_base"].mean()) if sub["iqs_base"].notna().any() else np.nan
            iqs_g = float(sub["iqs_ginc"].mean()) if sub["iqs_ginc"].notna().any() else np.nan
            ultra_b = (
                float(ultra["r2_base"].mean()) if len(ultra) else np.nan
            )
            ultra_g = (
                float(ultra["r2_ginc"].mean()) if len(ultra) else np.nan
            )
            cover = _try_cover_from_job_c(base_folder)
            rows.append(
                {
                    "imputer": tool,
                    "phaser": ph,
                    "mean_sample_r2_base": mean_b,
                    "mean_sample_r2_ginc": mean_g,
                    "delta_mean_sample_r2": mean_g - mean_b,
                    "iqs_base": iqs_b,
                    "iqs_ginc": iqs_g,
                    "delta_iqs": iqs_g - iqs_b,
                    "ultra_r2_base": ultra_b,
                    "ultra_r2_ginc": ultra_g,
                    "delta_ultra_r2": ultra_g - ultra_b,
                    "n_ultra_sites": int(len(ultra)),
                    "p_cover": cover,
                }
            )
    return pd.DataFrame(rows)


def write_latex_table_c1(df: pd.DataFrame, path: str, region: str, recipe: str) -> None:
    """Compact booktabs-style table; values as percentages where natural."""
    lines = [
        "% Auto-generated by src/visualization/exp_c_paper_figures.py",
        f"% {EXP_LABEL} · {COHORT_LABEL} · {region} · recipe={recipe}",
        "% mean_sample / IQS / ultra = fractions (×100 in display).",
        "% p_cover left blank when not found in mlm_job_c_* logs.",
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{{EXP_LABEL} ({COHORT_LABEL}): Job~C-style aggregates. "
        r"Ultra = site $R^2$ on WGS MAF$\le 0.001$. "
        r"All-sites IQS is the mean over paired variants. "
        r"$p_{\mathrm{cover}}$ filled only when recoverable from Job~C logs.}}",
        r"\label{tab:exp_c_job_c}",
        r"\begin{tabular}{llrrrrrrc}",
        r"\toprule",
        r"Imputer & Phaser & "
        r"$\overline{R^2}_{\mathrm{samp}}$ base & "
        r"$\overline{R^2}_{\mathrm{samp}}$ GINC & "
        r"$\Delta$ & "
        r"IQS base & IQS GINC & "
        r"$\Delta$ ultra & "
        r"$p_{\mathrm{cover}}$ \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        def pct(x: float, digits: int = 2) -> str:
            if x != x:  # NaN
                return "---"
            return f"{100.0 * float(x):.{digits}f}"

        def dpp(x: float, digits: int = 3) -> str:
            if x != x:
                return "---"
            return f"{100.0 * float(x):+.{digits}f}"

        cover = "---" if r["p_cover"] != r["p_cover"] else f"{float(r['p_cover']):.3f}"
        lines.append(
            f"{display_tool(str(r['imputer']))} & {display_phase(str(r['phaser']))} & "
            f"{pct(r['mean_sample_r2_base'])} & {pct(r['mean_sample_r2_ginc'])} & "
            f"{dpp(r['delta_mean_sample_r2'])} & "
            f"{pct(r['iqs_base'])} & {pct(r['iqs_ginc'])} & "
            f"{dpp(r['delta_ultra_r2'])} & {cover} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[OK] {path}")


def _fmt_pp(x: float, digits: int = 3) -> str:
    if x != x:  # NaN
        return "---"
    return f"{100.0 * float(x):+.{digits}f}"


def write_latex_maf_delta(df: pd.DataFrame, path: str, region: str, recipe: str) -> None:
    """Rare + all-sites ΔR² / ΔIQS / ΔCR (pp); R²-first column order."""
    sub = df[df["maf_bin"].astype(str).isin([RARE_BIN, "all"])].copy()
    lines = [
        "% Auto-generated by src/visualization/exp_c_paper_figures.py",
        f"% {EXP_LABEL} site-mean Δ (GINC − baseline), percentage points.",
        "% Column order: ΔR², ΔIQS, ΔCR (rint(DS) concordance; table-only).",
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{{EXP_LABEL} ({COHORT_LABEL}, {region}): "
        r"site-mean $\Delta R^2$, $\Delta$IQS, and $\Delta$CR (percentage points). "
        r"Dosage $R^2$ is primary; IQS secondary. CR/IQS use $\mathrm{rint}(\mathrm{DS})$ genotypes (not FORMAT/GT). "
        r"All-sites = mean over variants of per-site $\Delta$, "
        r"not the mean of MAF-bin $\Delta$s. Recipe: "
        + recipe.replace("_", r"\_")
        + r".}}",
        r"\label{tab:exp_c_maf_delta}",
        r"\begin{tabular}{lllrrrrr}",
        r"\toprule",
        r"Imputer & Phaser & Bin & $n$ & "
        r"$\Delta R^2$ & $\Delta$IQS & $\Delta$CR \\",
        r"\midrule",
    ]
    for _, r in sub.iterrows():
        lines.append(
            f"{display_tool(str(r['imputer']))} & {display_phase(str(r['phaser']))} & "
            f"{r['maf_bin']} & {int(r['n_sites'])} & "
            f"{_fmt_pp(float(r['dr2']))} & "
            f"{_fmt_pp(float(r['diqs']))} & "
            f"{_fmt_pp(float(r['dcr']))} \\\\"
        )
    lines.extend(
        [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[OK] {path}")


def write_polished_delta_rare_all(
    df: pd.DataFrame,
    path: str,
    recipe: str = "",
    label: str = "tab:exp_c_delta_rare_all",
) -> None:
    """Wide rare/all table: ΔR², ΔIQS, ΔCR (pp) for manuscript paste."""
    name = {
        "beagle": "Beagle 5.5",
        "impute": "IMPUTE5",
        "minimac": "Minimac4",
    }
    ph = {"beagle": "Beagle", "eagle": "Eagle", "shapeit": "SHAPEIT"}
    rare = df[df["maf_bin"].astype(str) == RARE_BIN]
    alls = df[df["maf_bin"].astype(str) == "all"]
    n_rare = int(rare["n_sites"].iloc[0]) if len(rare) else 0
    n_all = int(alls["n_sites"].iloc[0]) if len(alls) else 0
    recipe_note = (
        f"% recipe={recipe}\n" if recipe else ""
    )
    lines = [
        "% Auto-generated by src/visualization/exp_c_paper_figures.py",
        f"% Rare (0–1%) and all-sites site-mean ΔR² / ΔIQS / ΔCR (percentage points).",
        f"% n = {n_rare} rare sites, {n_all} all paired sites.",
        recipe_note.rstrip("\n"),
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{{EXP_LABEL}: site-mean $\Delta R^2$, $\Delta$IQS, and $\Delta$CR "
        r"(GINC $-$ baseline, percentage points) for the rare bin "
        rf"(WGS MAF 0--1\%, $n{{=}}{n_rare}$) and all paired sites ($n{{=}}{n_all}$). "
        r"Dosage $R^2$ is primary; IQS secondary. CR/IQS use $\mathrm{rint}(\mathrm{DS})$ "
        r"genotypes (not FORMAT/GT). "
        r"All-sites is the mean over variants of the per-site $\Delta$, "
        r"not the mean of MAF-bin $\Delta$s.}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"Imputer & Phaser & "
        r"$\Delta R^2$ (0--1\%) & $\Delta$IQS (0--1\%) & $\Delta$CR (0--1\%) & "
        r"$\Delta R^2$ (all) & $\Delta$IQS (all) & $\Delta$CR (all) \\",
        r"\midrule",
    ]
    for imp in ["beagle", "impute", "minimac"]:
        for p in ["beagle", "eagle", "shapeit"]:
            r = rare[(rare["imputer"] == imp) & (rare["phaser"] == p)]
            a = alls[(alls["imputer"] == imp) & (alls["phaser"] == p)]
            if len(r) == 0 or len(a) == 0:
                continue
            rr, aa = r.iloc[0], a.iloc[0]
            lines.append(
                f"{name[imp]} & {ph[p]} & "
                f"${_fmt_pp(float(rr['dr2']))}$ & ${_fmt_pp(float(rr['diqs']))}$ & "
                f"${_fmt_pp(float(rr['dcr']))}$ & "
                f"${_fmt_pp(float(aa['dr2']))}$ & ${_fmt_pp(float(aa['diqs']))}$ & "
                f"${_fmt_pp(float(aa['dcr']))}$ \\\\"
            )
    lines.extend(
        [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    )
    # Drop empty recipe comment line if unused
    lines = [ln for ln in lines if ln != ""]
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[OK] {path}")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


TOOL_DISPLAY_SHORT = {
    "beagle": "Beagle",
    "impute": "IMPUTE",
    "minimac": "Minimac",
}


def _heatmap(
    ax,
    mat_pp: np.ndarray,
    n_mat: np.ndarray,
    tools: List[str],
    phasers: List[str],
    title: str,
    vlim: Optional[float],
    cbar_label: str,
    show_n: bool = False,
    ylabel: bool = True,
    colorbar: bool = True,
    panel_letter: str = "",
):
    finite = mat_pp[np.isfinite(mat_pp)]
    if vlim is None:
        vmax = float(np.max(np.abs(finite))) if len(finite) else 0.1
        vmax = max(vmax, 0.05)
    else:
        vmax = vlim
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    im = ax.imshow(mat_pp, aspect="auto", cmap=PAPER_CMAP, norm=norm)
    ax.set_xticks(range(len(tools)))
    ax.set_xticklabels(
        [TOOL_DISPLAY_SHORT.get(t, display_tool(t)) for t in tools],
        fontsize=FS_TICK,
    )
    ax.set_yticks(range(len(phasers)))
    ax.set_yticklabels([display_phase(p) for p in phasers], fontsize=FS_TICK)
    # Categorical ticks are self-explanatory; skip "Imputer"/"Phaser" to avoid
    # tick–label–footer collisions when figures are scaled to text width.
    ax.set_xlabel("")
    if ylabel:
        ax.set_ylabel("")
    else:
        ax.set_ylabel("")
        ax.tick_params(axis="y", labelleft=False)
    ax.tick_params(axis="both", labelsize=FS_TICK, pad=max(2.0, FS_TICK / 3))
    # Panel letter inside axes; title text only (no "(a)" prefix) → less headroom use.
    ax.set_title(title, fontsize=FS_PANEL_TITLE, pad=max(4.0, FS_PANEL_TITLE / 2))
    if panel_letter:
        add_panel_letter(ax, panel_letter)
    n_finite = n_mat[np.isfinite(mat_pp)]
    n_varies = show_n or (
        len(n_finite) > 0 and int(np.min(n_finite)) != int(np.max(n_finite))
    )
    for i in range(mat_pp.shape[0]):
        for j in range(mat_pp.shape[1]):
            v = mat_pp[i, j]
            if not np.isfinite(v):
                txt = "—"
                color = "black"
            elif n_varies:
                txt = f"{v:+.2f}\n(n={n_mat[i, j]})"
                color = _cell_text_color(v, vmax)
            else:
                txt = f"{v:+.2f}"
                color = _cell_text_color(v, vmax)
            ax.text(
                j, i, txt, ha="center", va="center",
                fontsize=FS_CELL, color=color, fontweight="medium",
            )
    if colorbar:
        # Side label with pad — avoids clash with top tick (title-on-bar style).
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(cbar_label, fontsize=FS_CBAR, labelpad=max(3.0, FS_CBAR / 1.5))
        cbar.ax.tick_params(labelsize=FS_TICK)
    return im, vmax


def _shared_colorbar(fig, ims, axes, label: str, vmax: float) -> None:
    """One colorbar for a row of heatmaps (avoids label/tick clash and saves width)."""
    cbar = fig.colorbar(
        ims[0], ax=list(axes), fraction=0.035, pad=0.03, shrink=0.90,
    )
    cbar.set_label(label, fontsize=FS_CBAR, labelpad=12)
    cbar.ax.tick_params(labelsize=FS_TICK)


def _n_caption(n_mat: np.ndarray) -> str:
    flat = n_mat[n_mat > 0]
    if len(flat) == 0:
        return ""
    lo, hi = int(np.min(flat)), int(np.max(flat))
    if lo == hi:
        return f"n = {lo} sites per cell"
    return f"n = {lo}–{hi} sites per cell"


def _vmax_pp(mat: np.ndarray, floor: float = 0.05) -> float:
    finite = mat[np.isfinite(mat)]
    vmax = float(np.max(np.abs(finite))) if len(finite) else floor
    return max(vmax, floor)


def plot_iqs_r2_heatmaps(
    delta_df: pd.DataFrame,
    tools: List[str],
    phasers: List[str],
    paper_dir: str,
    region: str,
    file_name: str,
    recipe: str,
    dpi: int,
    maf_bin: str,
    out_name: str,
    panel_scope: str,
) -> None:
    """Twin heatmaps: (a) ΔR² | (b) ΔIQS with independent colourbars."""
    mat_iqs, n_iqs = cell_matrix(delta_df, tools, phasers, maf_bin, "diqs")
    mat_r2, n_r2 = cell_matrix(delta_df, tools, phasers, maf_bin, "dr2")
    vmax_iqs = _vmax_pp(mat_iqs)
    vmax_r2 = _vmax_pp(mat_r2)

    fig, axes = _new_figure(
        1, 2, (11.4, 5.2), top=0.88, bottom=0.12, right=0.96, left=0.10, wspace=0.38,
    )
    fig_paper_title(fig)
    _heatmap(
        axes[0], mat_r2, n_r2, tools, phasers,
        rf"(a)  {panel_scope} $\Delta R^2$ (percentage points)", vmax_r2, r"$\Delta R^2$ (percentage points)",
        colorbar=True,
    )
    _heatmap(
        axes[1], mat_iqs, n_iqs, tools, phasers,
        rf"(b)  {panel_scope} $\Delta$IQS (percentage points)", vmax_iqs, r"$\Delta$IQS (percentage points)",
        ylabel=False, colorbar=True,
    )
    fig_footer(fig, region, _n_caption(n_r2))
    save_fig(
        fig, os.path.join(paper_dir, out_name),
        dpi, file_name, recipe, region,
    )


def plot_c1_c2(
    delta_df: pd.DataFrame,
    tools: List[str],
    phasers: List[str],
    paper_dir: str,
    region: str,
    file_name: str,
    recipe: str,
    dpi: int,
    fig_prefix: str = "c",
) -> None:
    """Lead rare + all-sites R²|IQS twins (R²-only singles kept as aliases)."""
    p = fig_prefix
    plot_iqs_r2_heatmaps(
        delta_df, tools, phasers, paper_dir, region, file_name, recipe, dpi,
        RARE_BIN,
        f"fig_{p}1_rare_delta_r2_iqs_heatmaps.png",
        r"WGS MAF 0–1%",
    )
    # Back-compat alias name from IQS-first era.
    plot_iqs_r2_heatmaps(
        delta_df, tools, phasers, paper_dir, region, file_name, recipe, dpi,
        RARE_BIN,
        f"fig_{p}1_rare_delta_iqs_r2_heatmaps.png",
        r"WGS MAF 0–1%",
    )
    plot_iqs_r2_heatmaps(
        delta_df, tools, phasers, paper_dir, region, file_name, recipe, dpi,
        "all",
        f"fig_{p}3_allsites_delta_r2_iqs_heatmaps.png",
        r"All sites",
    )
    plot_iqs_r2_heatmaps(
        delta_df, tools, phasers, paper_dir, region, file_name, recipe, dpi,
        "all",
        f"fig_{p}3_allsites_delta_iqs_r2_heatmaps.png",
        r"All sites",
    )
    # Legacy single-metric R² heatmaps (dosage companion / back-compat).
    rare_r2, n_rare = cell_matrix(delta_df, tools, phasers, RARE_BIN, "dr2")
    alls_r2, n_all = cell_matrix(delta_df, tools, phasers, "all", "dr2")
    vmax_r2 = _vmax_pp(
        np.concatenate([rare_r2[np.isfinite(rare_r2)], alls_r2[np.isfinite(alls_r2)]])
        if np.isfinite(rare_r2).any() or np.isfinite(alls_r2).any()
        else np.array([0.05])
    )
    for tag, mat, ns, title in (
        (f"fig_{p}1_rare_delta_r2_heatmap.png", rare_r2, n_rare,
         r"WGS MAF 0–1% $\Delta R^2$ (percentage points)"),
        (f"fig_{p}3_allsites_delta_r2_heatmap.png", alls_r2, n_all,
         r"All sites $\Delta R^2$ (percentage points)"),
    ):
        fig, ax = _new_figure(1, 1, (5.8, 5.2), top=0.78, bottom=0.14)
        fig_paper_title(fig)
        _heatmap(ax, mat, ns, tools, phasers, title, vmax_r2, r"$\Delta R^2$ (percentage points)")
        fig_footer(fig, region, _n_caption(ns))
        save_fig(fig, os.path.join(paper_dir, tag), dpi, file_name, recipe, region)
    # Old combined R²-only name used by earlier paper drafts.
    fig, axes = _new_figure(
        1, 2, (11.0, 5.2), top=0.88, bottom=0.12, right=0.90, left=0.14, wspace=0.30,
    )
    fig_paper_title(fig)
    im0, _ = _heatmap(
        axes[0], rare_r2, n_rare, tools, phasers,
        r"(a)  WGS MAF 0–1%", vmax_r2, r"$\Delta R^2$ (percentage points)", colorbar=False,
    )
    im1, _ = _heatmap(
        axes[1], alls_r2, n_all, tools, phasers,
        r"(b)  All sites", vmax_r2, r"$\Delta R^2$ (percentage points)",
        ylabel=False, colorbar=False,
    )
    _shared_colorbar(fig, [im0, im1], axes, r"$\Delta R^2$ (percentage points)", vmax_r2)
    save_fig(
        fig,
        os.path.join(paper_dir, f"fig_{p}1_{p}2_delta_r2_heatmaps.png"),
        dpi, file_name, recipe, region,
    )


def plot_c3(
    paired: pd.DataFrame,
    tools: List[str],
    phasers: List[str],
    paper_dir: str,
    region: str,
    file_name: str,
    recipe: str,
    B: int,
    seed: int,
    dpi: int,
    fig_prefix: str = "c",
) -> None:
    """Rare ΔR² bars with bootstrap CI (primary bar figure); IQS bars as companion."""
    p = fig_prefix
    for value_col, ylabel, out_stub in (
        ("dr2", r"Site-mean $\Delta R^2$ (percentage points)", f"fig_{p}2_rare_delta_r2_bars.png"),
        ("diqs", r"Site-mean $\Delta$IQS (percentage points)", f"fig_{p}2_rare_delta_iqs_bars.png"),
    ):
        rng = np.random.default_rng(seed)
        means = np.full((len(tools), len(phasers)), np.nan)
        los = np.full_like(means, np.nan)
        his = np.full_like(means, np.nan)
        ns = np.zeros((len(tools), len(phasers)), dtype=int)
        for j, tool in enumerate(tools):
            for i, ph in enumerate(phasers):
                m, lo, hi, n = bootstrap_rare_delta(
                    paired, tool, ph, B, rng, value_col=value_col
                )
                means[j, i] = m
                los[j, i] = lo
                his[j, i] = hi
                ns[j, i] = n

        fig, ax = _new_figure(
            1, 1, (9.0, 5.2), top=0.86, bottom=0.14, right=0.84, left=0.12
        )
        fig_paper_title(fig)
        x = np.arange(len(tools), dtype=float)
        width = 0.25
        for i, ph in enumerate(phasers):
            offset = (i - (len(phasers) - 1) / 2) * width
            y = means[:, i]
            yerr = np.vstack([y - los[:, i], his[:, i] - y])
            ax.bar(
                x + offset,
                y,
                width=width,
                color=DEFAULT_COLORS.get(ph, f"C{i}"),
                label=display_phase(ph),
                yerr=yerr,
                capsize=3,
                error_kw={"elinewidth": 1.0},
            )
            for xi, yi, lo_i, hi_i in zip(x + offset, y, los[:, i], his[:, i]):
                if not np.isfinite(yi):
                    continue
                if yi >= 0:
                    ax.text(
                        xi,
                        (hi_i if np.isfinite(hi_i) else yi) + 0.02,
                        f"{yi:+.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=FS_BAR_LABEL,
                    )
                else:
                    ax.text(
                        xi,
                        (lo_i if np.isfinite(lo_i) else yi) - 0.02,
                        f"{yi:+.2f}",
                        ha="center",
                        va="top",
                        fontsize=FS_BAR_LABEL,
                    )

        ax.axhline(0.0, color="#444", lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels([display_tool(t) for t in tools], fontsize=FS_TICK)
        ax.set_ylabel(ylabel, fontsize=FS_AXIS, labelpad=10)
        ax.tick_params(axis="both", labelsize=FS_TICK)
        ax.legend(
            title="Phaser",
            frameon=True,
            fontsize=FS_LEGEND,
            title_fontsize=FS_LEGEND,
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            borderaxespad=0.0,
        )
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ymax = float(np.nanmax(his) if np.isfinite(his).any() else np.nanmax(means))
        ymin = float(np.nanmin(los) if np.isfinite(los).any() else np.nanmin(means))
        pad = 0.08 * max(abs(ymax), abs(ymin), 0.1)
        ax.set_ylim(ymin - pad * 3.0, ymax + pad * 2.2)
        n_vals = ns[ns > 0]
        if len(n_vals) and int(np.min(n_vals)) == int(np.max(n_vals)):
            n_note = f"n = {int(n_vals[0])} rare sites (same for all bars)"
        else:
            n_note = "n rare sites vary — see tables"
        ci_note = f"{B}-site bootstrap 95% CI" if B > 0 else ""
        fig_footer(fig, region, f"{n_note}. {ci_note}".strip(". "))
        save_fig(
            fig,
            os.path.join(paper_dir, out_stub),
            dpi,
            file_name,
            recipe,
            region,
        )


def plot_c4(
    delta_df: pd.DataFrame,
    tools: List[str],
    phasers: List[str],
    paper_dir: str,
    region: str,
    file_name: str,
    recipe: str,
    dpi: int,
    fig_prefix: str = "c",
) -> None:
    """Disagreement: (a) ΔR² (b) ΔIQS independent colourbars + (c) scatter."""
    from matplotlib.lines import Line2D
    from matplotlib.gridspec import GridSpec

    rare_iqs, n_i = cell_matrix(delta_df, tools, phasers, RARE_BIN, "diqs")
    rare_r2, n_r = cell_matrix(delta_df, tools, phasers, RARE_BIN, "dr2")
    vmax_iqs = _vmax_pp(rare_iqs)
    vmax_r2 = _vmax_pp(rare_r2)
    lim = max(vmax_iqs, vmax_r2) * 1.05

    fig = plt.figure(figsize=(11.0, 8.6))
    gs = GridSpec(
        2, 4, figure=fig,
        height_ratios=[1.0, 1.05],
        width_ratios=[1.0, 0.06, 1.0, 0.06],
        left=0.08, right=0.86, top=0.92, bottom=0.08,
        wspace=0.35, hspace=0.40,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_cbar_a = fig.add_subplot(gs[0, 1])
    ax_b = fig.add_subplot(gs[0, 2])
    ax_cbar_b = fig.add_subplot(gs[0, 3])
    ax_c = fig.add_subplot(gs[1, :3])
    fig_paper_title(fig)
    im0, _ = _heatmap(
        ax_a, rare_r2, n_r, tools, phasers,
        r"(a)  Rare $\Delta R^2$ (percentage points)", vmax_r2, r"percentage points",
        colorbar=False,
    )
    im1, _ = _heatmap(
        ax_b, rare_iqs, n_i, tools, phasers,
        r"(b)  Rare $\Delta$IQS (percentage points)", vmax_iqs, r"percentage points",
        ylabel=False, colorbar=False,
    )
    cbar0 = fig.colorbar(im0, cax=ax_cbar_a)
    cbar0.set_label(r"$\Delta R^2$", fontsize=FS_CBAR, labelpad=8)
    cbar0.ax.tick_params(labelsize=FS_TICK)
    cbar1 = fig.colorbar(im1, cax=ax_cbar_b)
    cbar1.set_label(r"$\Delta$IQS", fontsize=FS_CBAR, labelpad=8)
    cbar1.ax.tick_params(labelsize=FS_TICK)

    ax = ax_c
    ax.axhline(0, color="#888", lw=0.8)
    ax.axvline(0, color="#888", lw=0.8)
    markers = {"beagle": "o", "impute": "s", "minimac": "^"}
    for i, ph in enumerate(phasers):
        for j, tool in enumerate(tools):
            if not np.isfinite(rare_r2[i, j]) or not np.isfinite(rare_iqs[i, j]):
                continue
            ax.scatter(
                rare_r2[i, j],
                rare_iqs[i, j],
                s=110,
                c=DEFAULT_COLORS.get(ph, "gray"),
                marker=markers.get(tool, "o"),
                edgecolors="k",
                linewidths=0.6,
                zorder=3,
            )
    ph_handles = [
        Line2D(
            [0], [0], marker="o", color="w",
            markerfacecolor=DEFAULT_COLORS[p], markeredgecolor="k",
            markersize=10, label=display_phase(p),
        )
        for p in phasers if p in DEFAULT_COLORS
    ]
    tool_handles = [
        Line2D(
            [0], [0], marker=markers[t], color="w",
            markerfacecolor="#666666", markeredgecolor="k",
            markersize=10, label=display_tool(t),
        )
        for t in tools if t in markers
    ]
    leg1 = ax.legend(
        handles=ph_handles, title="Phaser",
        loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0,
        fontsize=FS_LEGEND, title_fontsize=FS_LEGEND,
    )
    ax.add_artist(leg1)
    ax.legend(
        handles=tool_handles, title="Imputer",
        loc="lower left", bbox_to_anchor=(1.02, 0.0), borderaxespad=0.0,
        fontsize=FS_LEGEND, title_fontsize=FS_LEGEND,
    )
    ax.set_xlabel(r"Rare $\Delta R^2$ (percentage points)", fontsize=FS_AXIS, labelpad=10)
    ax.set_ylabel(r"Rare $\Delta$IQS (percentage points)", fontsize=FS_AXIS, labelpad=10)
    ax.tick_params(axis="both", labelsize=FS_TICK)
    ax.set_title(r"(c)  Disagreement", fontsize=FS_PANEL_TITLE, pad=8)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    fig_footer(fig, region, _n_caption(n_i))
    p = fig_prefix
    out_new = os.path.join(paper_dir, f"fig_{p}4_rare_iqs_vs_r2.png")
    out_legacy = os.path.join(paper_dir, f"fig_{p}4_rare_r2_vs_iqs.png")
    save_fig(fig, out_new, dpi, file_name, recipe, region, close=False)
    save_fig(fig, out_legacy, dpi, file_name, recipe, region)


def plot_c5(
    delta_df: pd.DataFrame,
    tools: List[str],
    phasers: List[str],
    paper_dir: str,
    region: str,
    file_name: str,
    recipe: str,
    dpi: int,
    fig_prefix: str = "c",
) -> None:
    from matplotlib.lines import Line2D

    sub = delta_df[delta_df["maf_bin"].astype(str) == RARE_BIN]
    fig, ax = _new_figure(1, 1, (6.6, 5.4), top=0.88, bottom=0.14)
    # Single in-figure title; experiment name is in the LaTeX caption.
    ax.set_title(
        r"Baseline rare $R^2$ versus rare $\Delta R^2$",
        fontsize=FS_PANEL_TITLE,
        pad=12,
    )
    markers = {"beagle": "o", "impute": "s", "minimac": "^"}
    for _, r in sub.iterrows():
        ph = str(r["phaser"])
        tool = str(r["imputer"])
        ax.scatter(
            100.0 * float(r["r2_base"]),
            100.0 * float(r["dr2"]),
            s=80,
            color=DEFAULT_COLORS.get(ph, "gray"),
            marker=markers.get(tool, "o"),
            edgecolors="k",
            linewidths=0.5,
            zorder=3,
        )
    ax.axhline(0, color="#444", lw=1.0)
    ax.set_xlabel(r"Baseline rare-bin mean site $R^2$ (%)", fontsize=FS_AXIS, labelpad=10)
    ax.set_ylabel(r"Rare $\Delta R^2$ (percentage points)", fontsize=FS_AXIS, labelpad=10)
    ax.tick_params(axis="both", labelsize=FS_TICK)
    ph_handles = [
        Line2D(
            [0], [0], marker="o", color="w",
            markerfacecolor=DEFAULT_COLORS[p], markeredgecolor="k",
            markersize=8, label=display_phase(p),
        )
        for p in phasers if p in DEFAULT_COLORS
    ]
    tool_handles = [
        Line2D(
            [0], [0], marker=markers[t], color="w",
            markerfacecolor="#666666", markeredgecolor="k",
            markersize=8, label=display_tool(t),
        )
        for t in tools if t in markers
    ]
    leg1 = ax.legend(handles=ph_handles, title="Phaser", loc="upper right", fontsize=FS_LEGEND, title_fontsize=FS_LEGEND)
    ax.add_artist(leg1)
    ax.legend(handles=tool_handles, title="Imputer", loc="lower left", fontsize=FS_LEGEND, title_fontsize=FS_LEGEND)
    ax.grid(True, linestyle="--", alpha=0.35)
    fig_footer(fig, region, )
    save_fig(
        fig,
        os.path.join(paper_dir, f"fig_{fig_prefix}5_baseline_ceiling_scatter.png"),
        dpi, file_name, recipe, region,
    )


def plot_h3_impute_hist(
    paired: pd.DataFrame,
    paper_dir: str,
    region: str,
    file_name: str,
    recipe: str,
    dpi: int,
    fig_prefix: str = "c",
) -> None:
    """Diagnostic: per-site ΔR² hist for IMPUTE5 in 0–1 vs 1–5 (all phasers)."""
    sub = paired[paired["tool"] == "impute"].copy()
    if len(sub) == 0:
        print("[WARN] No IMPUTE5 paired data for H3 hist")
        return
    sub["maf_bin"] = assign_maf_bin(
        sub[MAF_COLUMN], DEFAULT_BINS, DEFAULT_LABELS
    ).astype(str)
    fig, axes = _new_figure(1, 3, (11.5, 5.0), top=0.60, bottom=0.16, wspace=0.30)
    # share y manually
    for _ax in axes[1:]:
        _ax.sharey(axes[0])
    fig_paper_title(
        fig, r"IMPUTE5: per-site $\Delta R^2$ in MAF 0–1% versus 1–5%"
    )
    for ax, ph, letter in zip(axes, ["beagle", "eagle", "shapeit"], "abc"):
        g = sub[sub["phasing_tool"] == ph]
        for lab, color in ((RARE_BIN, "#1588c1"), (MID_LOW_BIN, "#e3b631")):
            d = g[g["maf_bin"] == lab]["dr2"] * 100.0
            d = d[np.isfinite(d)]
            if len(d) == 0:
                continue
            ax.hist(
                d, bins=40, density=True, alpha=0.45, color=color,
                label=f"{lab}% (n={len(d)}; mean={float(d.mean()):+.2f})",
            )
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(f"({letter})  {display_phase(ph)}", fontsize=FS_PANEL_TITLE, pad=8)
        ax.set_xlabel(r"Per-site $\Delta R^2$ (percentage points)", fontsize=FS_AXIS, labelpad=8)
        ax.tick_params(axis="both", labelsize=FS_TICK)
        ax.legend(fontsize=FS_LEGEND, loc="upper right")
        ax.grid(True, linestyle="--", alpha=0.3)
    axes[0].set_ylabel("Density", fontsize=FS_AXIS, labelpad=10)
    fig_footer(fig, region, )
    p = fig_prefix
    save_fig(
        fig, os.path.join(paper_dir, f"fig_{p}_h3_impute_persite_delta_hist.png"),
        dpi, file_name, recipe, region, close=False,
    )
    save_fig(
        fig, os.path.join(paper_dir, "fig_h3_impute_persite_delta_hist.png"),
        dpi, file_name, recipe, region,
    )


def write_readme(paper_dir: str, tables_dir: str, fig_prefix: str = "c") -> None:
    path = os.path.join(os.path.dirname(paper_dir), "README.md")
    p = fig_prefix
    text = f"""# Experiment results (`{os.path.basename(os.path.dirname(paper_dir)) or 'exp'}`)

Generated by `src/visualization/exp_c_paper_figures.py` (R²-first contract).

| Path | Contents |
|------|----------|
| `paper/` | Fig {p.upper()}1 rare ΔR²\\|ΔIQS; {p.upper()}2 rare ΔR² bars; {p.upper()}3 all-sites ΔR²\\|ΔIQS; {p.upper()}4 disagreement; {p.upper()}5 ceiling (+ H3) |
| `tables/` | `exp_c_maf_delta.tsv` (dr2/diqs/dcr/dfscore), `table_c1_*.tsv/.tex` |
| `debug/` | Prior absolute/heatmap PNGs (`*_with_GINC.png`) |

## Regenerate

```bash
cd src/visualization
python exp_c_paper_figures.py \\
  --path ../../data/GAsP_chr19 \\
  --file-name GAsP_chr19_10kb_omni_filled_tags.imputed \\
  --output-root ../../results/exp_c \\
  --docs-tables ../../docs/experiments/tables \\
  --region chr19:240677-1432169 \\
  --recipe-tag nested_ginc \\
  --fig-prefix {p} \\
  --bootstrap 200
```

Pass `--recipe-tag` from your Ideal/softblend recipe (do not hard-code α in scripts).
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"[OK] {path}")


def main() -> int:
    global EXP_LABEL, COHORT_LABEL, TITLE_DESIGN, FIG_PREFIX
    args = parse_args()
    if args.exp_label:
        EXP_LABEL = args.exp_label
    if args.cohort_label:
        COHORT_LABEL = args.cohort_label
    if args.design_label:
        TITLE_DESIGN = args.design_label
    FIG_PREFIX = str(args.fig_prefix or "c").strip() or "c"
    paper_dir, tables_dir = ensure_dirs(args.output_root)
    if args.docs_tables:
        os.makedirs(args.docs_tables, exist_ok=True)

    paired = load_all_paired(
        args.path,
        args.file_name,
        args.tools,
        args.phasing_tools,
        args.ginc_dir,
        args.ginc_layout,
        args.metric,
    )
    delta_df = build_maf_delta_tsv(paired)

    tsv_name = "exp_c_maf_delta.tsv"
    tsv_path = os.path.join(tables_dir, tsv_name)
    delta_df.to_csv(tsv_path, sep="\t", index=False, float_format="%.8g")
    print(f"[OK] {tsv_path}")
    if args.docs_tables:
        docs_tsv = os.path.join(args.docs_tables, tsv_name)
        delta_df.to_csv(docs_tsv, sep="\t", index=False, float_format="%.8g")
        print(f"[OK] {docs_tsv}")

    write_latex_maf_delta(
        delta_df,
        os.path.join(tables_dir, "table_exp_c_maf_delta.tex"),
        args.region,
        args.recipe_tag,
    )
    if args.paper_delta_tex:
        write_polished_delta_rare_all(
            delta_df,
            args.paper_delta_tex,
            recipe=args.recipe_tag,
            label=args.paper_delta_label,
        )

    table_c1 = build_table_c1(
        args.path,
        args.file_name,
        args.tools,
        args.phasing_tools,
        args.ginc_dir,
        args.ginc_layout,
        paired,
    )
    c1_tsv = os.path.join(tables_dir, "table_c1_job_c.tsv")
    table_c1.to_csv(c1_tsv, sep="\t", index=False, float_format="%.8g")
    print(f"[OK] {c1_tsv}")
    write_latex_table_c1(
        table_c1,
        os.path.join(tables_dir, "table_c1_job_c.tex"),
        args.region,
        args.recipe_tag,
    )
    if args.docs_tables:
        table_c1.to_csv(
            os.path.join(args.docs_tables, "table_c1_job_c.tsv"),
            sep="\t",
            index=False,
            float_format="%.8g",
        )
        write_latex_table_c1(
            table_c1,
            os.path.join(args.docs_tables, "table_c1_job_c.tex"),
            args.region,
            args.recipe_tag,
        )

    plot_c1_c2(
        delta_df,
        args.tools,
        args.phasing_tools,
        paper_dir,
        args.region,
        args.file_name,
        args.recipe_tag,
        args.dpi,
        fig_prefix=FIG_PREFIX,
    )
    plot_c3(
        paired,
        args.tools,
        args.phasing_tools,
        paper_dir,
        args.region,
        args.file_name,
        args.recipe_tag,
        args.bootstrap,
        args.seed,
        args.dpi,
        fig_prefix=FIG_PREFIX,
    )
    plot_c4(
        delta_df,
        args.tools,
        args.phasing_tools,
        paper_dir,
        args.region,
        args.file_name,
        args.recipe_tag,
        args.dpi,
        fig_prefix=FIG_PREFIX,
    )
    plot_c5(
        delta_df,
        args.tools,
        args.phasing_tools,
        paper_dir,
        args.region,
        args.file_name,
        args.recipe_tag,
        args.dpi,
        fig_prefix=FIG_PREFIX,
    )
    plot_h3_impute_hist(
        paired,
        paper_dir,
        args.region,
        args.file_name,
        args.recipe_tag,
        args.dpi,
        fig_prefix=FIG_PREFIX,
    )
    write_readme(paper_dir, tables_dir, fig_prefix=FIG_PREFIX)

    # Silence unused imports if loaders only used indirectly
    _ = (load_r2_long, load_iqs_long, PLOT_R2_COLUMN, TOOL_DISPLAY)
    return 0


if __name__ == "__main__":
    sys.exit(main())
