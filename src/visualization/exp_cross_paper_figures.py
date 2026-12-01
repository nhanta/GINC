#!/usr/bin/env python3
"""Cross-experiment paper figures (A–D mismatch ladder) from existing eval TSVs.

Does not retrain or re-emit. Reads results/exp_{a,b,c,d}/tables/*maf_delta.tsv
(and optionally reloads paired site tables for bootstrap CIs on the forest plot).

Outputs under results/paper_summary/{paper,tables}/ and optionally syncs PNGs
into docs/paper/bionformatics_latex_paper/images/.

Example (from src/visualization):
  module load scipy-stack
  python exp_cross_paper_figures.py --bootstrap 200 --sync-oup
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from exp_c_paper_figures import (
    PAPER_CMAP,
    RARE_BIN,
    TOOL_DISPLAY_SHORT,
    _cell_text_color,
    _heatmap,
    add_panel_letter,
    assign_maf_bin,
    bootstrap_rare_delta,
    cell_matrix,
    load_all_paired,
)
from r2_comparison_with_ginc import (
    DEFAULT_BINS,
    DEFAULT_LABELS,
    MAF_COLUMN,
    display_phase,
    display_tool,
)

REPO = Path(__file__).resolve().parents[2]

EXP_META: Dict[str, dict] = {
    "a": {
        "label": "A",
        "title": "Experiment A",
        "cohort": "1KGP MHC",
        "path": REPO / "data/1KGP/output_MHC/imputing",
        "file_name": "1KGP_MHC_omni.imputed",
        "tables": REPO / "results/exp_a/tables",
    },
    "b": {
        "label": "B",
        "title": "Experiment B",
        "cohort": "HGDP chr7",
        "path": REPO / "data/HGDP",
        "file_name": "HGDP_chr7_50Kb_OMNI_missing.imputed",
        "tables": REPO / "results/exp_b/tables",
    },
    "c": {
        "label": "C",
        "title": "Experiment C",
        "cohort": "GAsP chr19",
        "path": REPO / "data/GAsP_chr19",
        "file_name": "GAsP_chr19_10kb_omni_filled_tags.imputed",
        "tables": REPO / "results/exp_c/tables",
    },
    "d": {
        "label": "D",
        "title": "Experiment D",
        "cohort": "GAsP chr20",
        "path": REPO / "data/GAsP/output_omni/imputing",
        "file_name": "GAsP_chr20_20kb_omni_filled_tags.imputed",
        "tables": REPO / "results/exp_d/tables",
    },
}

TOOLS = ["beagle", "impute", "minimac"]
PHASERS = ["beagle", "eagle", "shapeit"]
# Representative cells for MAF-bin profiles (one per experiment story).
PROFILE_CELLS = {
    "a": ("beagle", "eagle"),  # matched Beagle lift
    "b": ("beagle", "beagle"),  # mild Beagle-phased headroom
    "c": ("impute", "beagle"),  # strong IMPUTE dosage lead
    "d": ("minimac", "eagle"),  # D: IQS up while rare ΔR² near 0
}

FS_TITLE = 14
FS_PANEL = 12
FS_TICK = 10
FS_CELL = 9
FS_LEGEND = 9


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output-root",
        default=str(REPO / "results/paper_summary"),
        help="Creates paper/ and tables/ underneath.",
    )
    p.add_argument("--exps", nargs="+", default=["a", "b", "c", "d"])
    p.add_argument("--bootstrap", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dpi", type=int, default=200)
    p.add_argument(
        "--skip-bootstrap",
        action="store_true",
        help="Forest uses point estimates only (no paired reload).",
    )
    p.add_argument(
        "--sync-oup",
        action="store_true",
        help="Copy PNGs into docs/paper/bionformatics_latex_paper/images/.",
    )
    return p.parse_args()


def _find_maf_delta(tables_dir: Path) -> Path:
    for name in (
        "exp_c_maf_delta.tsv",
        "exp_a_maf_delta.tsv",
        "exp_d_maf_delta.tsv",
        "exp_b_maf_delta.tsv",
    ):
        p = tables_dir / name
        if p.is_file():
            return p
    raise FileNotFoundError(f"No maf_delta TSV under {tables_dir}")


def load_deltas(exps: List[str]) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    for e in exps:
        meta = EXP_META[e]
        path = _find_maf_delta(meta["tables"])
        df = pd.read_csv(path, sep="\t")
        df["exp"] = e
        out[e] = df
        print(f"[OK] loaded {path.relative_to(REPO)}  rows={len(df)}")
    return out


def rare_matrix(df: pd.DataFrame, col: str) -> Tuple[np.ndarray, np.ndarray]:
    return cell_matrix(df, TOOLS, PHASERS, RARE_BIN, col)


def plot_ladder_heatmaps(
    deltas: Dict[str, pd.DataFrame],
    exps: List[str],
    paper_dir: Path,
    metric: str,
    outfile: str,
    cbar_label: str,
    dpi: int,
    shared_scale: bool = True,
) -> None:
    """Facet heatmaps: one panel per experiment."""
    mats = []
    ns = []
    for e in exps:
        m, n = rare_matrix(deltas[e], metric)
        mats.append(m)
        ns.append(n)

    if shared_scale:
        finite = np.concatenate([m[np.isfinite(m)] for m in mats])
        # Cap shared scale so Exp B Beagle-phased (~6 pp) does not flatten A/C/D.
        # Use 95th percentile of |Δ| across A,C,D if B is in the set, else global.
        core = [e for e in exps if e != "b"]
        if core and "b" in exps:
            core_fin = np.concatenate(
                [mats[exps.index(e)][np.isfinite(mats[exps.index(e)])] for e in core]
            )
            vmax = float(np.percentile(np.abs(core_fin), 98)) if len(core_fin) else 0.5
            vmax = max(vmax, 0.2)
        else:
            vmax = float(np.max(np.abs(finite))) if len(finite) else 0.5
            vmax = max(vmax, 0.2)
    else:
        vmax = None

    n_panel = len(exps)
    fig, axes = plt.subplots(
        1, n_panel, figsize=(3.4 * n_panel + 0.8, 3.6), constrained_layout=True
    )
    if n_panel == 1:
        axes = [axes]
    letters = "abcdefghijklmnopqrstuvwxyz"
    ims = []
    for i, e in enumerate(exps):
        ax = axes[i]
        vlim = vmax
        if e == "b" and shared_scale and vmax is not None:
            # Separate note in title; keep shared colour for cross-exp read,
            # but clip display note when |Δ| exceeds vmax (cell text still true).
            pass
        im, used = _heatmap(
            ax,
            mats[i],
            ns[i],
            TOOLS,
            PHASERS,
            EXP_META[e]["title"],
            vlim,
            cbar_label,
            show_n=False,
            ylabel=(i == 0),
            colorbar=False,
            panel_letter=letters[i],
        )
        ims.append(im)
        if e == "b" and shared_scale and vmax is not None:
            # Annotate cells that exceed shared scale (typical Beagle-phased B).
            for r in range(mats[i].shape[0]):
                for c in range(mats[i].shape[1]):
                    v = mats[i][r, c]
                    if np.isfinite(v) and abs(v) > vmax + 1e-6:
                        ax.text(
                            c,
                            r - 0.38,
                            "*",
                            ha="center",
                            va="top",
                            fontsize=11,
                            color="black",
                            fontweight="bold",
                        )
    cbar = fig.colorbar(ims[0], ax=list(axes), fraction=0.04, pad=0.02, shrink=0.85)
    cbar.set_label(cbar_label, fontsize=FS_TICK)
    cbar.ax.tick_params(labelsize=FS_TICK - 1)
    if "b" in exps and shared_scale and vmax is not None:
        fig.suptitle(
            f"Rare bin (WGS MAF 0 to 1%): site-mean {cbar_label}. "
            f"* Exp B cell exceeds shared colour scale (value still printed).",
            fontsize=FS_LEGEND,
            y=1.02,
        )
    else:
        fig.suptitle(
            f"Rare bin (WGS MAF 0 to 1%): site-mean {cbar_label}",
            fontsize=FS_LEGEND,
            y=1.02,
        )
    out = paper_dir / outfile
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out.relative_to(REPO)}")


def plot_ladder_r2_iqs(
    deltas: Dict[str, pd.DataFrame],
    exps: List[str],
    paper_dir: Path,
    dpi: int,
) -> None:
    """2-row ladder: ΔR² (top) and ΔIQS (bottom) for metric disagreement."""
    n_panel = len(exps)
    fig, axes = plt.subplots(
        2,
        n_panel,
        figsize=(3.2 * n_panel + 0.6, 6.2),
        constrained_layout=True,
    )
    letters = "abcdefghijklmnopqrstuvwxyz"
    for row, (metric, cbar_lab) in enumerate(
        (("dr2", r"$\Delta R^2$ (percentage points)"), ("diqs", r"$\Delta$IQS (percentage points)"))
    ):
        mats = [rare_matrix(deltas[e], metric)[0] for e in exps]
        ns = [rare_matrix(deltas[e], metric)[1] for e in exps]
        core = [e for e in exps if e != "b"]
        if core:
            core_fin = np.concatenate(
                [
                    mats[exps.index(e)][np.isfinite(mats[exps.index(e)])]
                    for e in core
                ]
            )
            vmax = (
                float(np.percentile(np.abs(core_fin), 98)) if len(core_fin) else 0.5
            )
            vmax = max(vmax, 0.15)
        else:
            finite = np.concatenate([m[np.isfinite(m)] for m in mats])
            vmax = float(np.max(np.abs(finite))) if len(finite) else 0.5
        ims = []
        for i, e in enumerate(exps):
            ax = axes[row, i]
            im, _ = _heatmap(
                ax,
                mats[i],
                ns[i],
                TOOLS,
                PHASERS,
                EXP_META[e]["title"] if row == 0 else "",
                vmax,
                cbar_lab,
                show_n=False,
                ylabel=(i == 0),
                colorbar=False,
                panel_letter=letters[row * n_panel + i],
            )
            ims.append(im)
            if i == 0:
                ax.set_ylabel(
                    r"$\Delta R^2$" if row == 0 else r"$\Delta$IQS",
                    fontsize=FS_PANEL,
                )
        cbar = fig.colorbar(
            ims[0], ax=list(axes[row, :]), fraction=0.035, pad=0.02, shrink=0.9
        )
        cbar.set_label(cbar_lab, fontsize=FS_TICK)
    fig.suptitle(
        "Mismatch ladder: rare-bin site-mean $\\Delta R^2$ (top) and $\\Delta$IQS (bottom). "
        "Shared colour scale excludes Exp B extremes for readability.",
        fontsize=FS_LEGEND,
    )
    out = paper_dir / "fig_ladder_rare_delta_r2_iqs.png"
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out.relative_to(REPO)}")


def _forest_rows(
    deltas: Dict[str, pd.DataFrame],
    exps: List[str],
    boot: Optional[Dict[Tuple[str, str, str], Tuple[float, float, float]]],
) -> pd.DataFrame:
    rows = []
    for e in exps:
        rare = deltas[e][deltas[e]["maf_bin"].astype(str) == RARE_BIN]
        for imp in TOOLS:
            for ph in PHASERS:
                hit = rare[(rare["imputer"] == imp) & (rare["phaser"] == ph)]
                if len(hit) == 0:
                    continue
                r = hit.iloc[0]
                mean = 100.0 * float(r["dr2"])
                diqs = 100.0 * float(r["diqs"])
                lo = hi = mean
                if boot and (e, imp, ph) in boot:
                    mean, lo, hi = boot[(e, imp, ph)]
                rows.append(
                    {
                        "exp": e,
                        "imputer": imp,
                        "phaser": ph,
                        "dr2_pp": mean,
                        "lo": lo,
                        "hi": hi,
                        "diqs_pp": diqs,
                        "cell": f"{display_tool(imp)} / {display_phase(ph)}",
                    }
                )
    return pd.DataFrame(rows)


def compute_bootstrap(
    exps: List[str], B: int, seed: int
) -> Dict[Tuple[str, str, str], Tuple[float, float, float]]:
    rng = np.random.default_rng(seed)
    out: Dict[Tuple[str, str, str], Tuple[float, float, float]] = {}
    for e in exps:
        meta = EXP_META[e]
        print(f"[INFO] bootstrap reload {e}: {meta['path']}")
        paired = load_all_paired(
            str(meta["path"]),
            meta["file_name"],
            TOOLS,
            PHASERS,
            "ginc",
            "auto",
            "auto",
        )
        for imp in TOOLS:
            for ph in PHASERS:
                m, lo, hi, n = bootstrap_rare_delta(
                    paired, imp, ph, B, rng, value_col="dr2"
                )
                out[(e, imp, ph)] = (m, lo, hi)
                print(f"  {e}/{imp}/{ph}: {m:+.3f} [{lo:+.3f},{hi:+.3f}] n={n}")
    return out


def plot_forest(
    forest_df: pd.DataFrame,
    exps: List[str],
    paper_dir: Path,
    dpi: int,
    has_ci: bool,
) -> None:
    """Horizontal forest: rare ΔR² by cell, coloured by experiment."""
    # Order cells: imputer major, phaser minor (same as tables).
    cell_order = [
        f"{display_tool(i)} / {display_phase(p)}" for i in TOOLS for p in PHASERS
    ]
    exp_colors = {
        "a": "#1588c1",
        "b": "#005070",
        "c": "#e3b631",
        "d": "#608060",
    }
    n_cells = len(cell_order)
    n_exp = len(exps)
    fig_h = max(6.0, 0.28 * n_cells * n_exp + 1.5)
    fig, ax = plt.subplots(figsize=(8.5, fig_h), constrained_layout=True)
    y = 0.0
    yticks = []
    ylabels = []
    for cell in reversed(cell_order):
        for e in reversed(exps):
            sub = forest_df[
                (forest_df["cell"] == cell) & (forest_df["exp"] == e)
            ]
            if len(sub) == 0:
                continue
            r = sub.iloc[0]
            ax.errorbar(
                r["dr2_pp"],
                y,
                xerr=(
                    [[r["dr2_pp"] - r["lo"]], [r["hi"] - r["dr2_pp"]]]
                    if has_ci
                    else None
                ),
                fmt="o",
                color=exp_colors.get(e, "black"),
                markersize=5,
                capsize=2,
                elinewidth=1.0,
                zorder=3,
            )
            yticks.append(y)
            ylabels.append(f"{EXP_META[e]['label']}  {cell}")
            y += 1.0
        y += 0.35  # gap between cells
    ax.axvline(0.0, color="0.5", lw=1.0, zorder=1)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=FS_TICK - 1)
    ax.set_xlabel(r"Rare-bin site-mean $\Delta R^2$ (percentage points)", fontsize=FS_TICK)
    ax.set_title(
        "Forest: rare $\\Delta R^2$"
        + (" with site-bootstrap 95% CI" if has_ci else " (point estimates)"),
        fontsize=FS_PANEL,
    )
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=exp_colors[e],
            markersize=8,
            label=EXP_META[e]["title"],
        )
        for e in exps
    ]
    ax.legend(handles=handles, fontsize=FS_LEGEND, loc="lower right")
    out = paper_dir / "fig_forest_rare_delta_r2.png"
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out.relative_to(REPO)}")


def plot_forest_compact(
    forest_df: pd.DataFrame,
    exps: List[str],
    paper_dir: Path,
    dpi: int,
    has_ci: bool,
) -> None:
    """One panel per imputer; y = phaser × exp — easier main-text width."""
    fig, axes = plt.subplots(
        1, 3, figsize=(11.0, 5.2), sharey=False, constrained_layout=True
    )
    exp_colors = {"a": "#1588c1", "b": "#005070", "c": "#e3b631", "d": "#608060"}
    for ax, imp in zip(axes, TOOLS):
        y = 0.0
        yticks, ylabels = [], []
        for ph in reversed(PHASERS):
            for e in reversed(exps):
                sub = forest_df[
                    (forest_df["imputer"] == imp)
                    & (forest_df["phaser"] == ph)
                    & (forest_df["exp"] == e)
                ]
                if len(sub) == 0:
                    continue
                r = sub.iloc[0]
                ax.errorbar(
                    r["dr2_pp"],
                    y,
                    xerr=(
                        [[r["dr2_pp"] - r["lo"]], [r["hi"] - r["dr2_pp"]]]
                        if has_ci
                        else None
                    ),
                    fmt="o",
                    color=exp_colors[e],
                    markersize=5,
                    capsize=2,
                )
                yticks.append(y)
                ylabels.append(f"{EXP_META[e]['label']}/{display_phase(ph)}")
                y += 1.0
            y += 0.4
        ax.axvline(0.0, color="0.5", lw=1.0)
        ax.set_yticks(yticks)
        ax.set_yticklabels(ylabels, fontsize=FS_TICK - 1)
        ax.set_title(display_tool(imp), fontsize=FS_PANEL)
        ax.set_xlabel(r"$\Delta R^2$ (percentage points)", fontsize=FS_TICK)
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=exp_colors[e],
            markersize=8,
            label=EXP_META[e]["label"],
        )
        for e in exps
    ]
    axes[-1].legend(handles=handles, fontsize=FS_LEGEND, title="Exp")
    fig.suptitle(
        "Rare-bin $\\Delta R^2$ by imputer"
        + (" (95% site-bootstrap CI)" if has_ci else ""),
        fontsize=FS_PANEL,
    )
    out = paper_dir / "fig_forest_rare_delta_r2_by_imputer.png"
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out.relative_to(REPO)}")


def plot_maf_profiles(
    deltas: Dict[str, pd.DataFrame],
    exps: List[str],
    paper_dir: Path,
    dpi: int,
) -> None:
    """ΔR² and ΔIQS vs MAF bin for one representative cell per experiment."""
    bin_order = [lab for lab in DEFAULT_LABELS if lab != "all"] + ["all"]
    # Keep only bins that exist
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    colors = {"a": "#1588c1", "b": "#005070", "c": "#e3b631", "d": "#608060"}
    markers = {"a": "o", "b": "s", "c": "D", "d": "^"}
    for e in exps:
        imp, ph = PROFILE_CELLS[e]
        df = deltas[e]
        sub = df[(df["imputer"] == imp) & (df["phaser"] == ph)].copy()
        sub["maf_bin"] = sub["maf_bin"].astype(str)
        xs, yr2, yiqs = [], [], []
        for i, b in enumerate(bin_order):
            hit = sub[sub["maf_bin"] == b]
            if len(hit) == 0:
                continue
            xs.append(i)
            yr2.append(100.0 * float(hit.iloc[0]["dr2"]))
            yiqs.append(100.0 * float(hit.iloc[0]["diqs"]))
        lab = (
            f"{EXP_META[e]['label']}: "
            f"{TOOL_DISPLAY_SHORT[imp]}/{display_phase(ph)}"
        )
        axes[0].plot(
            xs, yr2, marker=markers[e], color=colors[e], label=lab, lw=1.5
        )
        axes[1].plot(
            xs, yiqs, marker=markers[e], color=colors[e], label=lab, lw=1.5
        )
    for ax, ylab in zip(
        axes, [r"$\Delta R^2$ (percentage points)", r"$\Delta$IQS (percentage points)"]
    ):
        ax.axhline(0.0, color="0.5", lw=1.0)
        ax.set_xticks(range(len(bin_order)))
        ax.set_xticklabels(bin_order, rotation=40, ha="right", fontsize=FS_TICK - 1)
        ax.set_ylabel(ylab, fontsize=FS_TICK)
        ax.set_xlabel("WGS MAF bin", fontsize=FS_TICK)
        ax.legend(fontsize=FS_LEGEND - 1, loc="best")
    axes[0].set_title(r"(a) Dosage $\Delta R^2$", fontsize=FS_PANEL)
    axes[1].set_title(r"(b) $\Delta$IQS", fontsize=FS_PANEL)
    fig.suptitle(
        "MAF-bin profiles for one representative cell per experiment "
        "(A Beagle/Eagle; B Beagle/Beagle; C IMPUTE5/Beagle; D Minimac4/Eagle).",
        fontsize=FS_LEGEND,
    )
    out = paper_dir / "fig_maf_bin_profiles_representative.png"
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out.relative_to(REPO)}")


def write_summary_tables(
    deltas: Dict[str, pd.DataFrame],
    forest_df: pd.DataFrame,
    exps: List[str],
    tables_dir: Path,
) -> None:
    rows = []
    for e in exps:
        rare = deltas[e][deltas[e]["maf_bin"].astype(str) == RARE_BIN]
        n_pos_r2 = int((rare["dr2"] > 0).sum())
        n_neg_r2 = int((rare["dr2"] < 0).sum())
        n_pos_iqs = int((rare["diqs"] > 0).sum())
        rows.append(
            {
                "exp": e,
                "title": EXP_META[e]["title"],
                "n_rare": int(rare["n_sites"].iloc[0]),
                "mean_dr2_pp": 100.0 * float(rare["dr2"].mean()),
                "mean_diqs_pp": 100.0 * float(rare["diqs"].mean()),
                "n_pos_dr2": n_pos_r2,
                "n_neg_dr2": n_neg_r2,
                "n_pos_diqs": n_pos_iqs,
                "min_dr2_pp": 100.0 * float(rare["dr2"].min()),
                "max_dr2_pp": 100.0 * float(rare["dr2"].max()),
            }
        )
    summary = pd.DataFrame(rows)
    tsv = tables_dir / "cross_exp_rare_summary.tsv"
    summary.to_csv(tsv, sep="\t", index=False, float_format="%.6g")
    print(f"[OK] {tsv.relative_to(REPO)}")

    forest_path = tables_dir / "cross_exp_forest_rare_delta_r2.tsv"
    forest_df.to_csv(forest_path, sep="\t", index=False, float_format="%.6g")
    print(f"[OK] {forest_path.relative_to(REPO)}")

    # Wide LaTeX: rare ΔR² only across experiments (compact main-text candidate).
    lines = [
        "% Auto-generated by src/visualization/exp_cross_paper_figures.py",
        "% Rare-bin site-mean ΔR² (pp) across Experiments A–D.",
        r"\begin{tabular}{@{}ll" + "r" * len(exps) + "@{}}",
        r"\toprule",
        "Imputer & Phaser & "
        + " & ".join([rf"$\Delta R^2$ {EXP_META[e]['label']}" for e in exps])
        + r" \\",
        r"\midrule",
    ]
    for imp in TOOLS:
        for ph in PHASERS:
            cells = []
            for e in exps:
                rare = deltas[e][deltas[e]["maf_bin"].astype(str) == RARE_BIN]
                hit = rare[(rare["imputer"] == imp) & (rare["phaser"] == ph)]
                if len(hit) == 0:
                    cells.append("---")
                else:
                    v = 100.0 * float(hit.iloc[0]["dr2"])
                    cells.append(f"${v:+.3f}$")
            lines.append(
                f"{display_tool(imp)} & {display_phase(ph)} & "
                + " & ".join(cells)
                + r" \\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    tex = tables_dir / "tab_cross_exp_rare_delta_r2.tex"
    tex.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] {tex.relative_to(REPO)}")

    # Companion: rare ΔIQS when ΔR² can be negative (A/D Minimac story).
    lines2 = [
        "% Auto-generated by src/visualization/exp_cross_paper_figures.py",
        "% Rare-bin site-mean ΔIQS (pp) across Experiments A–D.",
        r"\begin{tabular}{@{}ll" + "r" * len(exps) + "@{}}",
        r"\toprule",
        "Imputer & Phaser & "
        + " & ".join([rf"$\Delta$IQS {EXP_META[e]['label']}" for e in exps])
        + r" \\",
        r"\midrule",
    ]
    for imp in TOOLS:
        for ph in PHASERS:
            cells = []
            for e in exps:
                rare = deltas[e][deltas[e]["maf_bin"].astype(str) == RARE_BIN]
                hit = rare[(rare["imputer"] == imp) & (rare["phaser"] == ph)]
                if len(hit) == 0:
                    cells.append("---")
                else:
                    v = 100.0 * float(hit.iloc[0]["diqs"])
                    cells.append(f"${v:+.3f}$")
            lines2.append(
                f"{display_tool(imp)} & {display_phase(ph)} & "
                + " & ".join(cells)
                + r" \\"
            )
    lines2.extend([r"\bottomrule", r"\end{tabular}", ""])
    tex2 = tables_dir / "tab_cross_exp_rare_delta_iqs.tex"
    tex2.write_text("\n".join(lines2), encoding="utf-8")
    print(f"[OK] {tex2.relative_to(REPO)}")

    # Win/loss summary LaTeX fragment.
    win_lines = [
        "% Auto-generated by src/visualization/exp_cross_paper_figures.py",
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"Experiment & Rare $n$ & Mean $\Delta R^2$ (percentage points) & Mean $\Delta$IQS (percentage points) & Cells $\Delta R^2{>}0$ \\",
        r"\midrule",
    ]
    for _, r in summary.iterrows():
        win_lines.append(
            f"{r['title']} & {int(r['n_rare'])} & "
            f"${r['mean_dr2_pp']:+.3f}$ & ${r['mean_diqs_pp']:+.3f}$ & "
            f"{int(r['n_pos_dr2'])}/9 \\\\"
        )
    win_lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    (tables_dir / "tab_cross_exp_win_summary.tex").write_text(
        "\n".join(win_lines), encoding="utf-8"
    )
    print(f"[OK] tables/tab_cross_exp_win_summary.tex")


def write_readme(paper_dir: Path, tables_dir: Path, has_ci: bool) -> None:
    text = f"""# Cross-experiment paper summary (A–D)

Generated by `src/visualization/exp_cross_paper_figures.py` from existing
`results/exp_*/tables/*maf_delta.tsv` (no retrain / re-emit).

## Figures (`paper/`)

| File | Role |
|------|------|
| `fig_ladder_rare_delta_r2.png` | Main-text candidate: rare ΔR² heatmaps A–D |
| `fig_ladder_rare_delta_iqs.png` | Rare ΔIQS ladder (Minimac / dosage–hard-call story) |
| `fig_ladder_rare_delta_r2_iqs.png` | Two-row co-primary ladder |
| `fig_forest_rare_delta_r2.png` | Full forest (all cells × exp){" + 95% CI" if has_ci else ""} |
| `fig_forest_rare_delta_r2_by_imputer.png` | Compact forest by imputer |
| `fig_maf_bin_profiles_representative.png` | MAF-bin ΔR² / ΔIQS for one cell per exp |

## Tables (`tables/`)

| File | Role |
|------|------|
| `cross_exp_rare_summary.tsv` | Mean / win counts per experiment |
| `cross_exp_forest_rare_delta_r2.tsv` | Forest numbers |
| `tab_cross_exp_rare_delta_r2.tex` | Wide ΔR² across A–D |
| `tab_cross_exp_rare_delta_iqs.tex` | Wide ΔIQS across A–D |
| `tab_cross_exp_win_summary.tex` | Compact win summary |

## Regenerate

```bash
cd src/visualization
module load scipy-stack
python exp_cross_paper_figures.py --bootstrap 200 --sync-oup
# faster (no paired reload):
python exp_cross_paper_figures.py --skip-bootstrap --sync-oup
```
"""
    path = paper_dir.parent / "README.md"
    path.write_text(text, encoding="utf-8")
    print(f"[OK] {path.relative_to(REPO)}")


def write_si_fragment(out_tex: Path) -> None:
    """SI fragment with captions (one source line each) for OUP paste."""
    body = r"""% Auto-generated SI fragment: cross-experiment summary figures.
% Captions follow paper-methods-prose (one physical source line per caption).
\section{Supplementary: mismatch ladder across Experiments A to D}
\label{sec:si-cross-ladder}

The main text emphasises Experiment~C as the primary strong-mismatch case. Figures~\ref{fig:si-ladder-r2} to~\ref{fig:si-maf-profiles} place Experiments~A, B, C, and~D on one rare-bin contract so that matched (A), mild (B), and strong (C/D) settings can be compared without repeating a full per-experiment figure pack. Dosage $R^2$ remains primary; $\Delta$IQS is shown when a cell has small or negative $\Delta R^2$ (notably Minimac4 under A and~D), because softblend can move continuous dosages and rounded-dosage IQS differently.

\begin{figure*}[!t]
  \centering
  \includegraphics[width=\textwidth]{fig_ladder_rare_delta_r2.png}
  \caption{Supplementary Fig.~S-ladder. Rare bin (WGS MAF 0 to 1\%): site-mean $\Delta R^2$ (GINC $-$ baseline, percentage points) for Experiments~A (matched 1KGP MHC), B (mild HGDP chr7), C (strong GAsP chr19), and~D (strong GAsP chr20). Rows are phasers and columns are imputers; colour scale is shared across A, C, and~D for readability, with Exp~B cells that exceed that scale marked by an asterisk while the printed value remains exact.}
  \label{fig:si-ladder-r2}
\end{figure*}

\begin{figure*}[!t]
  \centering
  \includegraphics[width=\textwidth]{fig_ladder_rare_delta_r2_iqs.png}
  \caption{Supplementary Fig.~S-ladder-metrics. Same rare-bin layout as Fig.~\ref{fig:si-ladder-r2} with co-primary (top) $\Delta R^2$ and (bottom) $\Delta$IQS. Cells where $\Delta R^2$ is near zero or negative while $\Delta$IQS is positive (Minimac4 under A and~D) illustrate metric disagreement under selective softblend rather than a uniform win on every score.}
  \label{fig:si-ladder-r2-iqs}
\end{figure*}

\begin{figure*}[!t]
  \centering
  \includegraphics[width=\textwidth]{fig_forest_rare_delta_r2_by_imputer.png}
  \caption{Supplementary Fig.~S-forest. Rare-bin site-mean $\Delta R^2$ with site-bootstrap 95\% confidence intervals, grouped by imputer. Each marker is one experiment$\times$phaser cell (colours distinguish Experiments~A to~D).}
  \label{fig:si-forest}
\end{figure*}

\begin{figure*}[!t]
  \centering
  \includegraphics[width=\textwidth]{fig_maf_bin_profiles_representative.png}
  \caption{Supplementary Fig.~S-maf. MAF-bin site-mean $\Delta R^2$ and $\Delta$IQS for one representative imputer$\times$phaser cell per experiment (A Beagle/Eagle; B Beagle/Beagle; C IMPUTE5/Beagle; D Minimac4/Eagle). Gains concentrate in the rare bin under strong mismatch, while the D Minimac4 profile shows IQS lifts with near-flat or slightly negative rare $\Delta R^2$.}
  \label{fig:si-maf-profiles}
\end{figure*}
"""
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text(body, encoding="utf-8")
    print(f"[OK] {out_tex.relative_to(REPO)}")


def write_deferred_note(path: Path) -> None:
    text = """# Deferred experiments (need train / emit / new jobs)

These were recommended for approve odds but **not** run in the paper_summary
GOAL (data already on disk → figures only).

| Item | Why deferred | Suggested later |
|------|----------------|-----------------|
| Softblend / Prefer-DS ablation | Needs re-export with α=0 or blend off on ≥1 C or B cell | 1–2 cells on Exp C; then one SI bar |
| α / Q-band sensitivity | Needs re-emit under alternate schedule knobs | One cell, 2–3 α values; no full 9×4 |
| Exp E (dense MHC) | New cohort staging + train | Skip unless MHC is a primary claim |
| Classical vs GINC runtime bake-off | Needs timed classical re-runs on same node | Extend `tab_exp_b_compute` with one Beagle wall-time |
| Zenodo / Code Ocean archive | Release packaging, not plotting | Before submission (Bioinformatics software rule) |
| Downstream GWAS/PRS | New analysis pipeline | Out of scope for this GOAL |

Already done from existing results (this GOAL): ladder, forest, MAF profiles,
cross-exp ΔR²/ΔIQS tables, win summary, SI caption fragment.
"""
    path.write_text(text, encoding="utf-8")
    print(f"[OK] {path.relative_to(REPO)}")


def sync_oup(paper_dir: Path) -> None:
    dest = REPO / "docs/paper/bionformatics_latex_paper/images"
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(paper_dir.glob("fig_*.png")):
        shutil.copy2(p, dest / p.name)
        n += 1
        print(f"[sync] {p.name}")
    tbl_src = paper_dir.parent / "tables"
    tbl_dst = REPO / "docs/paper/bionformatics_latex_paper/tables"
    docs_tbl = REPO / "docs/paper/tables"
    for name in (
        "tab_cross_exp_rare_delta_r2.tex",
        "tab_cross_exp_rare_delta_iqs.tex",
        "tab_cross_exp_win_summary.tex",
    ):
        src = tbl_src / name
        if src.is_file():
            shutil.copy2(src, tbl_dst / name)
            shutil.copy2(src, docs_tbl / name)
            print(f"[sync] {name}")
    print(f"[OK] synced {n} PNGs to OUP images/")


def main() -> int:
    args = parse_args()
    exps = [e.lower() for e in args.exps]
    for e in exps:
        if e not in EXP_META:
            raise SystemExit(f"Unknown exp {e}")

    out_root = Path(args.output_root)
    paper_dir = out_root / "paper"
    tables_dir = out_root / "tables"
    paper_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    deltas = load_deltas(exps)

    plot_ladder_heatmaps(
        deltas,
        exps,
        paper_dir,
        "dr2",
        "fig_ladder_rare_delta_r2.png",
        r"$\Delta R^2$ (percentage points)",
        args.dpi,
        shared_scale=True,
    )
    plot_ladder_heatmaps(
        deltas,
        exps,
        paper_dir,
        "diqs",
        "fig_ladder_rare_delta_iqs.png",
        r"$\Delta$IQS (percentage points)",
        args.dpi,
        shared_scale=True,
    )
    plot_ladder_r2_iqs(deltas, exps, paper_dir, args.dpi)
    plot_maf_profiles(deltas, exps, paper_dir, args.dpi)

    boot = None
    has_ci = False
    if not args.skip_bootstrap and args.bootstrap > 0:
        boot = compute_bootstrap(exps, args.bootstrap, args.seed)
        has_ci = True
    forest_df = _forest_rows(deltas, exps, boot)
    plot_forest(forest_df, exps, paper_dir, args.dpi, has_ci)
    plot_forest_compact(forest_df, exps, paper_dir, args.dpi, has_ci)

    write_summary_tables(deltas, forest_df, exps, tables_dir)
    write_readme(paper_dir, tables_dir, has_ci)
    write_si_fragment(REPO / "docs/paper/si_cross_exp_ladder.tex")
    write_deferred_note(out_root / "DEFERRED_EXPERIMENTS.md")

    # Also copy tables into docs/paper/tables
    docs_tbl = REPO / "docs/paper/tables"
    docs_tbl.mkdir(parents=True, exist_ok=True)
    for name in (
        "tab_cross_exp_rare_delta_r2.tex",
        "tab_cross_exp_rare_delta_iqs.tex",
        "tab_cross_exp_win_summary.tex",
    ):
        shutil.copy2(tables_dir / name, docs_tbl / name)

    if args.sync_oup:
        sync_oup(paper_dir)

    meta = paper_dir / "fig_ladder_rare_delta_r2.meta.txt"
    meta.write_text(
        "exps=" + ",".join(exps) + "\n"
        f"bootstrap={'0' if args.skip_bootstrap else args.bootstrap}\n"
        "source=results/exp_*/tables/*maf_delta.tsv\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    # Ensure sibling imports resolve when run from any cwd.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
