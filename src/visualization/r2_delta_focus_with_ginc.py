#!/usr/bin/env python3
"""GINC vs baseline: absolute R² context + ΔR² focus (small gains visible).

When absolute curves nearly overlap, the primary panel is a grouped bar chart of
ΔR² = GINC − baseline (%) by WGS MAF bin, with numeric labels. Absolute mean R²
stays as a compact context strip above. All sites is a raised horizontal-bar inset on
the right of $\Delta R^2$ (feet on the right, tips inward; site-mean $\Delta R^2$
over all variants — not the mean of MAF-bin $\Delta$s).

Baseline and GINC are **inner-joined on site** before binning (same contract as
``exp_c_paper_figures.py``). Do not subtract per-bin means over unmatched TSV
row sets — that inflates Δ when the baseline file has extra variants.

Defaults match GAsP_chr19 nested layout and prefer dosage_r2 (Job C–comparable).

Example (from src/visualization):
  python r2_delta_focus_with_ginc.py \\
    --path ../../data/GAsP_chr19 \\
    --file-name GAsP_chr19_10kb_omni_filled_tags.imputed \\
    --tools beagle \\
    --output-dir ../../figs
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from r2_comparison_with_ginc import (
    DEFAULT_BINS,
    DEFAULT_COLORS,
    DEFAULT_LABELS,
    GINC_LABEL,
    PLOT_R2_COLUMN,
    TOOL_DISPLAY,
    bold_tool_label,
    display_phase,
    extract_series,
    load_all_data_paired,
    summarize_by_bin,
)

# Typography sized for a 2×3 paper collage (each panel still readable when shrunk).
FS_MAIN = 30
FS_SUB = 20
FS_AXIS = 24
FS_TICK = 24
FS_LEGEND = 20
FS_ANNOT = 20
FS_DELTA_TITLE = 24
# Negative Δ axis: shorter empty span than positive (gains dominate).
DELTA_NEG_PAD_FRAC = 0.18
DELTA_NEG_PAD_MIN = 0.008
DELTA_NEG_SPAN_FRAC = 0.45


def delta_ylim(vmin: float, vmax: float) -> Tuple[float, float]:
    """Y-limits for Δ bars: keep bars visible, shrink unused negative headroom."""
    pad_top = max(0.040 + abs(vmax) * 0.10, 0.08)
    pad_bot = max(abs(min(vmin, 0.0)) * DELTA_NEG_PAD_FRAC, DELTA_NEG_PAD_MIN)
    ylim_hi = float(vmax) + pad_top
    ylim_lo = float(min(vmin, 0.0)) - pad_bot
    max_neg = DELTA_NEG_SPAN_FRAC * max(ylim_hi, 1e-6)
    if vmin >= -max_neg:
        ylim_lo = max(ylim_lo, -max_neg)
        if vmin < 0:
            ylim_lo = min(ylim_lo, vmin - DELTA_NEG_PAD_MIN)
    return ylim_lo, ylim_hi


def inset_delta_xlim(amin: float, amax: float) -> Tuple[float, float, List[float]]:
    """Inset x-limits: positive full span; negative side shorter when possible."""
    lim = max(0.05, float(np.ceil(amax * 20.0) / 20.0))
    if amin >= -1e-9:
        return 0.0, lim, [0.0, lim / 2.0, lim]
    neg_lim = max(abs(amin) * 1.15, 0.02)
    neg_lim = min(neg_lim, lim * DELTA_NEG_SPAN_FRAC)
    neg_lim = max(neg_lim, abs(amin) * 1.05)
    return -neg_lim, lim, [-neg_lim, 0.0, lim]
FS_OVERALL = 20
FS_LEGEND_TITLE = 20


def file_stem_tag(file_name: str) -> str:
    """Short tag from --file-name so outputs are not overwritten across cohorts."""
    tag = os.path.basename(str(file_name).strip())
    for suffix in (".imputed", ".phased", ".vcf.gz", ".vcf"):
        if tag.endswith(suffix):
            tag = tag[: -len(suffix)]
    return tag or "data"

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Plot absolute mean R² (context) and ΔR² bars (focus) "
            "for baseline vs GINC by WGS MAF bin, plus overall site-mean Δ."
        )
    )
    p.add_argument("--path", default="../data/GAsP_chr19")
    p.add_argument(
        "--file-name",
        default="GAsP_chr19_10kb_omni_filled_tags.imputed",
    )
    p.add_argument("--tools", nargs="+", default=["beagle", "impute", "minimac"])
    p.add_argument(
        "--phasing-tools",
        nargs="+",
        default=["beagle", "eagle", "shapeit"],
    )
    p.add_argument("--ginc-dir", default="ginc")
    p.add_argument(
        "--ginc-layout",
        choices=["auto", "nested", "sibling"],
        default="auto",
    )
    p.add_argument("--output-dir", default=".")
    p.add_argument(
        "--metric",
        choices=["auto", "dosage_r2", "r2"],
        default="dosage_r2",
        help="Default dosage_r2 (Job C diploid DS); auto same as dosage_r2.",
    )
    p.add_argument(
        "--annotate",
        action="store_true",
        default=True,
        help="Write Δ values on bars (default: on).",
    )
    p.add_argument(
        "--no-annotate",
        action="store_false",
        dest="annotate",
        help="Disable numeric labels on Δ bars.",
    )
    return p.parse_args()


def _delta_table(
    summary: pd.DataFrame,
    tool: str,
    phasing_tools: List[str],
    labels: List[str],
) -> pd.DataFrame:
    """Wide table: index=phasing, columns=MAF bin, values=ΔR² (%)."""
    rows = {}
    for phasing in phasing_tools:
        base = extract_series(summary, tool, phasing, False, labels)
        ginc = extract_series(summary, tool, phasing, True, labels)
        if base.notna().any() and ginc.notna().any():
            rows[phasing] = (ginc - base).reindex(labels)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).T.reindex(columns=labels)


def _overall_site_mean_delta(
    df_all: pd.DataFrame,
    tool: str,
    phasing_tools: List[str],
) -> Dict[str, Tuple[float, float, float, int]]:
    """Per phasing: (Δ_pp, base_mean_pct, ginc_mean_pct, n_sites).

    Site-mean over variants — answers whether the *total* mean improves
    (binning can overweight rare gains).
    """
    out: Dict[str, Tuple[float, float, float, int]] = {}
    for phasing in phasing_tools:
        m = (df_all["tool"] == tool) & (df_all["phasing_tool"] == phasing)
        base = df_all.loc[m & (~df_all["has_ginc"]), PLOT_R2_COLUMN]
        ginc = df_all.loc[m & (df_all["has_ginc"]), PLOT_R2_COLUMN]
        if base.empty or ginc.empty:
            continue
        b = float(base.mean() * 100.0)
        g = float(ginc.mean() * 100.0)
        n = int(min(len(base), len(ginc)))
        out[phasing] = (g - b, b, g, n)
    return out




def plot_tool_delta_focus(
    summary: pd.DataFrame,
    df_all: pd.DataFrame,
    tool: str,
    phasing_tools: List[str],
    labels: List[str],
    output_dir: str,
    annotate: bool,
    file_tag: str,
) -> None:
    delta = _delta_table(summary, tool, phasing_tools, labels)
    if delta.empty:
        print(f"[WARN] No complete baseline/GINC pairs for tool: {tool}")
        return

    overall = _overall_site_mean_delta(df_all, tool, phasing_tools)
    all_col = "All"

    # Layout matching sketch: Mean and Δ share full width (MAF sites align);
    # All = raised inset on the right of Δ (barh, feet right, tips inward).
    fig, (ax_abs, ax_delta) = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(14, 10),
        gridspec_kw={"height_ratios": [2.0, 3.2], "hspace": 0.28},
        sharex=False,
    )

    x_maf = np.arange(len(labels))
    x_lim = (-0.55, len(labels) - 0.45)

    # --- Top: absolute context ---
    for phasing in phasing_tools:
        color = DEFAULT_COLORS.get(phasing)
        base_s = extract_series(summary, tool, phasing, False, labels)
        ginc_s = extract_series(summary, tool, phasing, True, labels)
        if not (base_s.notna().any() and ginc_s.notna().any()):
            continue
        ax_abs.plot(
            x_maf,
            base_s.to_numpy(),
            linestyle="--",
            marker="o",
            markersize=8,
            linewidth=2.2,
            color=color,
            alpha=0.9,
            label=f"{display_phase(phasing)}, baseline",
        )
        ax_abs.plot(
            x_maf,
            ginc_s.to_numpy(),
            linestyle="-",
            marker="o",
            markersize=8,
            linewidth=2.6,
            color=color,
            alpha=0.9,
            label=f"{display_phase(phasing)}, {GINC_LABEL}",
        )

    ax_abs.set_xlim(*x_lim)
    ax_abs.set_xticks(x_maf)
    ax_abs.set_xticklabels(labels, fontsize=FS_TICK)
    ax_abs.tick_params(axis="both", labelsize=FS_TICK, labelbottom=True)
    ax_abs.set_ylabel("")
    ax_abs.set_title(
        rf"Mean $R^2$ by WGS MAF ({bold_tool_label(tool)})",
        fontsize=FS_MAIN,
        pad=18,
    )
    ax_abs.grid(axis="y", linestyle="--", alpha=0.45)
    y0, y1 = ax_abs.get_ylim()
    ax_abs.set_ylim(y0, y1 + 0.08 * (y1 - y0))
    ax_abs.legend(
        ncol=2,
        fontsize=FS_LEGEND + 2,
        loc="lower right",
        bbox_to_anchor=(0.98, 0.03),
        borderaxespad=0.0,
        framealpha=0.97,
        markerscale=1.35,
        borderpad=0.45,
        columnspacing=1.1,
        handlelength=2.0,
        labelspacing=0.4,
        fancybox=False,
        edgecolor="#cccccc",
    )

    # --- Bottom: ΔR² by MAF (full width = Mean); All as raised right inset ---
    delta_bins = delta.reindex(columns=labels)
    n_phase = len(delta_bins.index)
    width = min(0.78 / max(n_phase, 1), 0.26)
    offsets = (np.arange(n_phase) - (n_phase - 1) / 2.0) * width

    vals_bins = delta_bins.to_numpy(dtype=float)
    vmax = float(np.nanmax(vals_bins)) if np.isfinite(vals_bins).any() else 0.1
    vmin = float(np.nanmin(vals_bins)) if np.isfinite(vals_bins).any() else -0.05
    ylim_lo, ylim_hi = delta_ylim(vmin, vmax)

    for i, phasing in enumerate(delta_bins.index):
        color = DEFAULT_COLORS.get(phasing, f"C{i}")
        vals = delta_bins.loc[phasing].to_numpy(dtype=float)
        xpos = x_maf + offsets[i]
        bars = ax_delta.bar(
            xpos,
            vals,
            width=width * 0.92,
            color=color,
            edgecolor="white",
            linewidth=0.6,
            label=display_phase(phasing),
            zorder=3,
        )
        if annotate:
            for bar, v in zip(bars, vals):
                if not np.isfinite(v) or v < 0.015:
                    continue
                # Default: centered on bar. Only Eagle (+0.10) nudged right to clear Beagle.
                x_text = bar.get_x() + bar.get_width() / 2
                if i == 1:
                    x_text += 0.28
                ax_delta.text(
                    x_text,
                    float(v) + 0.008,
                    f"{v:+.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=FS_ANNOT,
                    color=color,
                    fontweight="medium",
                    zorder=4,
                    clip_on=False,
                )

    ax_delta.axhline(0.0, color="#444444", linewidth=1.2, zorder=2)
    ax_delta.set_xlim(*x_lim)
    ax_delta.set_xticks(x_maf)
    ax_delta.set_xticklabels(labels, fontsize=FS_TICK)
    ax_delta.set_xlabel("WGS MAF bin (%)", fontsize=FS_AXIS)
    ax_delta.set_ylabel("")
    ax_delta.tick_params(axis="both", labelsize=FS_TICK)
    ax_delta.set_title(
        rf"$\Delta R^2$ ({GINC_LABEL} $-$ baseline) by MAF",
        fontsize=FS_DELTA_TITLE,
        pad=12,
    )
    ax_delta.set_ylim(ylim_lo, ylim_hi)
    ax_delta.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    # Match Mean-panel legend size; quiet zone left of All inset.
    leg = ax_delta.legend(
        fontsize=FS_LEGEND + 2,
        title="Phasing",
        framealpha=0.97,
        loc="upper left",
        bbox_to_anchor=(0.18, 0.97),
        borderaxespad=0.2,
        handlelength=1.6,
        fancybox=False,
        edgecolor="#cccccc",
    )
    if leg.get_title() is not None:
        leg.get_title().set_fontsize(FS_LEGEND + 2)

    # All sites panel: overall site-mean ΔR² (NOT the mean of MAF-bin Δs).
    # Raised inset: ticks + site-mean label sit higher (not flush with Δ bottom).
    # All sites ≈ half the Δ-panel height (upper-right inset).
    ax_all = ax_delta.inset_axes([0.58, 0.55, 0.40, 0.28])
    phase_order = [p for p in delta_bins.index if p in overall]
    n_all = len(phase_order)
    # Tight vertical spacing; cluster near the top; little pad below last bar.
    y_all = np.arange(n_all, dtype=float) * 0.48
    all_vals = np.array([float(overall[p][0]) for p in phase_order], dtype=float)
    all_colors = [DEFAULT_COLORS.get(p, f"C{i}") for i, p in enumerate(phase_order)]
    amax = float(np.nanmax(np.abs(all_vals))) if len(all_vals) else 0.1
    ax_all.barh(
        y_all,
        all_vals,
        height=0.30,
        color=all_colors,
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
    ax_all.axvline(0.0, color="#444444", linewidth=1.1, zorder=2)
    ax_all.set_yticks([])
    ax_all.tick_params(axis="y", length=0, left=False, right=False)
    ax_all.tick_params(axis="x", labelsize=FS_TICK - 2, pad=4)
    ax_all.set_ylim(y_all[-1] + 0.42, y_all[0] - 0.38)
    ax_all.set_xlabel("")
    ax_all.set_title(
        r"All sites (site-mean $\Delta R^2$)",
        fontsize=FS_LEGEND,
        fontweight="bold",
        pad=4,
    )
    ax_all.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    # Positive left, negative right; sparse ticks so inset labels do not collide.
    amin = float(np.nanmin(all_vals)) if len(all_vals) else 0.0
    x0, x1, xticks = inset_delta_xlim(amin, amax)
    ax_all.set_xlim(x0, x1)
    ax_all.invert_xaxis()
    ax_all.set_xticks(xticks)
    # Edge ticks: ha inward so ±lim labels stay inside the inset frame.
    labels = ["0" if abs(t) < 1e-12 else f"{t:.2f}" for t in xticks]
    ax_all.set_xticklabels(labels, fontsize=FS_TICK - 2)
    for tick, t in zip(ax_all.xaxis.get_majorticklabels(), xticks):
        if abs(t - x0) < 1e-12:  # right edge after invert (negative or 0)
            tick.set_ha("right")
        elif abs(t - x1) < 1e-12 or (amin >= -1e-9 and abs(t) < 1e-12):
            # left edge: +lim (signed) or 0 (non-negative-only)
            tick.set_ha("left")
        else:
            tick.set_ha("center")
    for spine in ("left", "top"):
        ax_all.spines[spine].set_visible(False)
    ax_all.spines["right"].set_linewidth(1.4)
    ax_all.set_facecolor("white")
    ax_all.patch.set_alpha(1.0)
    if annotate:
        for yi, v, col in zip(y_all, all_vals, all_colors):
            # Tip is outward from 0 after invert: + left, − right.
            if v >= 0:
                ha, xoff = "right", -3
            else:
                ha, xoff = "left", 3
            ax_all.annotate(
                f"{v:+.2f}",
                xy=(float(v), yi),
                xytext=(xoff, 0),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=FS_ANNOT - 2,
                color=col,
                fontweight="bold",
                zorder=6,
                clip_on=False,
            )

    fig.subplots_adjust(left=0.12, right=0.98, top=0.90, bottom=0.09, hspace=0.34)
    fig.canvas.draw()
    pos_abs = ax_abs.get_position()
    pos_d = ax_delta.get_position()
    ax_delta.set_position([pos_abs.x0, pos_d.y0, pos_abs.width, pos_d.height])
    # Δ y-ticks: keep only ticks inside ylim (set_yticks on locator ticks can expand axis).
    yticks = ax_delta.get_yticks()
    yticks = yticks[(yticks >= ylim_lo - 1e-12) & (yticks <= ylim_hi + 1e-12)]
    ax_delta.set_yticks(yticks)
    ax_delta.set_yticklabels(
        [f"{t:.2f}" for t in yticks],
        fontsize=FS_TICK,
    )
    ax_delta.set_ylim(ylim_lo, ylim_hi)
    fig.text(
        0.025,
        pos_abs.y0 + 0.5 * pos_abs.height,
        r"Mean $R^2$ (%)",
        rotation=90,
        va="center",
        ha="center",
        fontsize=FS_AXIS,
    )
    fig.text(
        0.025,
        pos_d.y0 + 0.5 * pos_d.height,
        r"$\Delta R^2$ (%)",
        rotation=90,
        va="center",
        ha="center",
        fontsize=FS_AXIS,
    )

    print(f"\n=== {TOOL_DISPLAY.get(tool, tool)} Δ R² (%) by bin ===")
    print(delta.round(3).to_string())
    print(f"\n=== Overall site-mean (All) — mean over all variants ===")
    for phasing, (d_pp, b_pct, g_pct, n) in overall.items():
        print(
            f"  {phasing}: Δ={d_pp:+.4f} pp  "
            f"({b_pct:.4f} → {g_pct:.4f}, n={n})"
        )

    os.makedirs(output_dir, exist_ok=True)
    out = os.path.join(
        output_dir,
        f"r2_delta_focus_{tool}_{file_tag}_with_{GINC_LABEL}.png",
    )
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved: {out}")


def main() -> None:
    args = parse_args()
    file_tag = file_stem_tag(args.file_name)
    df_all = load_all_data_paired(
        root_path=args.path,
        file_name=args.file_name,
        tools=args.tools,
        phasing_tools=args.phasing_tools,
        ginc_dir=args.ginc_dir.strip("/\\"),
        ginc_layout=args.ginc_layout,
        metric=args.metric,
    )
    summary = summarize_by_bin(df_all, bins=DEFAULT_BINS, labels=DEFAULT_LABELS)
    for tool in args.tools:
        plot_tool_delta_focus(
            summary=summary,
            df_all=df_all,
            tool=tool,
            phasing_tools=args.phasing_tools,
            labels=DEFAULT_LABELS,
            output_dir=args.output_dir,
            annotate=args.annotate,
            file_tag=file_tag,
        )


if __name__ == "__main__":
    main()
