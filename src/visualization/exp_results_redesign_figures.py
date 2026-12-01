#!/usr/bin/env python3
"""Main-text Results redesign figures and compact tables (A→B→C→D, hero Exp B).

Reads existing results/exp_*/tables/*maf_delta.tsv and Job-C TSVs.
Does not retrain or re-emit.

Outputs under results/paper_summary/{paper,tables}/ and optionally syncs into
docs/paper/bionformatics_latex_paper/images/ and docs/paper/si_cross_exp_ladder.tex.

Example:
  cd src/visualization && module load scipy-stack
  python exp_results_redesign_figures.py --sync-oup
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import exp_c_paper_figures
from exp_c_paper_figures import (
    PAPER_CMAP,
    RARE_BIN,
    TOOL_DISPLAY_SHORT,
    _heatmap,
    cell_matrix,
)
from exp_cross_paper_figures import EXP_META, PHASERS, TOOLS
from paper_print_style import FS as PFS
from paper_print_style import apply as apply_print_style
from paper_print_style import figsize, save
from paper_print_style import panel_letter as pletter
from r2_comparison_with_ginc import DEFAULT_COLORS, DEFAULT_LABELS, display_phase, display_tool

REPO = Path(__file__).resolve().parents[2]

# Figures are drawn at their printed width; font sizes live in paper_print_style.py.
apply_print_style()
exp_c_paper_figures.use_print_sizes()

# Experiment A: exp_c_* holds the evaluation of the final export; exp_a_* predates it.
# Experiment D: both names are identical. Prefer-order must stay in this form.
MAF_DELTA_CANDIDATES = {
    "a": ("exp_c_maf_delta.tsv", "exp_a_maf_delta.tsv"),
    "b": ("exp_b_maf_delta.tsv", "exp_c_maf_delta.tsv"),
    "c": ("exp_c_maf_delta.tsv",),
    "d": ("exp_d_maf_delta.tsv", "exp_c_maf_delta.tsv"),
}

JOB_C_CANDIDATES = {
    "a": ("table_c1_job_c.tsv", "table_a1_job_c.tsv"),
    "b": ("table_c1_job_c.tsv",),
    "c": ("table_c1_job_c.tsv",),
    "d": ("table_d1_job_c.tsv", "table_c1_job_c.tsv"),
}

EXP_COLORS = {
    "a": "#1588c1",
    "b": "#b35c00",
    "c": "#2f6b4f",
    "d": "#5b4a8a",
}

PHASER_MARKERS = {"beagle": "o", "eagle": "s", "shapeit": "D"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output-root",
        default=str(REPO / "results/paper_summary"),
    )
    p.add_argument("--exps", nargs="+", default=["a", "b", "c", "d"])
    p.add_argument("--dpi", type=int, default=600)
    p.add_argument("--sync-oup", action="store_true")
    return p.parse_args()


def _first_existing(tables_dir: Path, names: Tuple[str, ...]) -> Path:
    for name in names:
        path = tables_dir / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"None of {names} under {tables_dir}")


def load_deltas(exps: List[str]) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    for e in exps:
        path = _first_existing(EXP_META[e]["tables"], MAF_DELTA_CANDIDATES[e])
        df = pd.read_csv(path, sep="\t")
        df["exp"] = e
        out[e] = df
        print(f"[OK] loaded {path.relative_to(REPO)}  rows={len(df)}")
    return out


def load_job_c(exp: str) -> Optional[pd.DataFrame]:
    try:
        path = _first_existing(EXP_META[exp]["tables"], JOB_C_CANDIDATES[exp])
    except FileNotFoundError:
        return None
    df = pd.read_csv(path, sep="\t")
    print(f"[OK] loaded Job-C {path.relative_to(REPO)}")
    return df


def rare_slice(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["maf_bin"].astype(str) == RARE_BIN].copy()


def fmt_pp(v: float, digits: int = 3) -> str:
    return f"${v:+.{digits}f}$"


def plot_overview_lollipop(
    deltas: Dict[str, pd.DataFrame],
    exps: List[str],
    paper_dir: Path,
    dpi: int,
) -> None:
    """Grouped lollipop of all rare ΔR² cells; printed at \\columnwidth."""
    rows = []
    for e in exps:
        rare = rare_slice(deltas[e])
        for ph in PHASERS:
            for imp in TOOLS:
                hit = rare[(rare["imputer"] == imp) & (rare["phaser"] == ph)]
                if len(hit) == 0:
                    continue
                rows.append(
                    {
                        "exp": e,
                        "imputer": imp,
                        "phaser": ph,
                        "dr2_pp": 100.0 * float(hit.iloc[0]["dr2"]),
                    }
                )
    df = pd.DataFrame(rows)
    n_panel = len(exps)
    fig, axes = plt.subplots(
        n_panel,
        1,
        figsize=figsize("column", 1.12 * n_panel + 0.45),
        sharex=True,
        constrained_layout=True,
    )
    if n_panel == 1:
        axes = [axes]
    # Room on the right so the label of the largest value stays inside the axes.
    xmax = float(df["dr2_pp"].max()) * 1.22
    xmin = min(-0.35, float(df["dr2_pp"].min()) * 1.15)
    order = [(ph, imp) for ph in PHASERS for imp in TOOLS]

    for i, e in enumerate(exps):
        ax = axes[i]
        sub = df[df["exp"] == e].copy()
        sub["_ord"] = sub.apply(lambda r: order.index((r["phaser"], r["imputer"])), axis=1)
        sub = sub.sort_values("_ord")
        y = np.arange(len(sub))[::-1]
        vmax_abs = float(sub["dr2_pp"].abs().max())
        for yi, r in zip(y, sub.itertuples()):
            c = EXP_COLORS[e] if abs(r.dr2_pp) >= 0.5 or (r.phaser == "beagle" and e == "b") else "#4a4a4a"
            ax.hlines(yi, 0.0, r.dr2_pp, color=c, lw=1.0, zorder=1)
            ax.plot(r.dr2_pp, yi, marker=PHASER_MARKERS.get(r.phaser, "o"), color=c,
                    markersize=4.2, zorder=2, markeredgecolor="white", markeredgewidth=0.3)
            if abs(r.dr2_pp) == vmax_abs:
                ax.annotate(
                    f"{r.dr2_pp:+.2f}",
                    xy=(r.dr2_pp, yi),
                    xytext=(4, 0) if r.dr2_pp >= 0 else (-4, 0),
                    textcoords="offset points",
                    ha="left" if r.dr2_pp >= 0 else "right",
                    va="center",
                    fontsize=PFS.CELL,
                    fontweight="bold",
                    color=c,
                    clip_on=False,
                )
        ax.axvline(0.0, color="0.45", lw=0.6, zorder=0)
        ax.grid(axis="x", color="0.90", lw=0.4)
        ax.set_ylim(-0.75, len(sub) - 0.25)
        ax.set_yticks(y)
        ax.set_yticklabels(
            [f"{display_tool(r.imputer)} / {display_phase(r.phaser)}" for r in sub.itertuples()]
        )
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(xmin, xmax)
        ax.set_xlabel(r"Rare $\Delta R^2$ (percentage points)" if i == n_panel - 1 else "")
        ax.set_title(EXP_META[e]["title"], loc="left")
    legend_elems = [
        Line2D([0], [0], marker=PHASER_MARKERS[ph], color="0.3", linestyle="None",
               markersize=4.2, label=display_phase(ph))
        for ph in PHASERS
    ]
    axes[-1].legend(handles=legend_elems, title="Phaser", loc="lower right")
    out = paper_dir / "fig_overview_rare_delta_r2_lollipop.png"
    save(fig, out, dpi=dpi)
    print(f"[OK] {out}")


def plot_b_hero(
    deltas: Dict[str, pd.DataFrame],
    paper_dir: Path,
    dpi: int,
) -> None:
    """(a) B rare ΔR² heatmap; (b) MAF-bin curves by phaser. Printed at \\textwidth."""
    df = deltas["b"]
    mat, ns = cell_matrix(df, TOOLS, PHASERS, RARE_BIN, "dr2")
    fig, axes = plt.subplots(
        1,
        2,
        figsize=figsize("text", 2.45),
        gridspec_kw={"width_ratios": [1.0, 1.25]},
        constrained_layout=True,
    )
    _heatmap(
        axes[0],
        mat,
        ns,
        TOOLS,
        PHASERS,
        r"Rare $\Delta R^2$",
        None,
        r"$\Delta R^2$ (percentage points)",
        show_n=False,
        ylabel=True,
        colorbar=True,
        panel_letter="",
    )
    axes[0].tick_params(length=0)
    axes[0].set_xticklabels([display_tool(t) for t in TOOLS])  # same names as the tables
    pletter(axes[0], "a", x=-0.16)

    ax = axes[1]
    bin_order = [lab for lab in DEFAULT_LABELS if lab != "all"]
    # One line per phaser, mean over imputers (shows Beagle-phased lift).
    phaser_colors = {"beagle": "#b35c00", "eagle": "#1588c1", "shapeit": "#2f6b4f"}
    for ph in PHASERS:
        xs, ys = [], []
        for i, b in enumerate(bin_order):
            hit = df[
                (df["phaser"] == ph)
                & (df["maf_bin"].astype(str) == b)
                & (df["imputer"].isin(TOOLS))
            ]
            if len(hit) == 0:
                continue
            xs.append(i)
            ys.append(100.0 * float(hit["dr2"].mean()))
        ax.plot(xs, ys, marker=PHASER_MARKERS[ph], color=phaser_colors[ph], label=display_phase(ph))
    ax.axhline(0.0, color="0.5", lw=0.6, zorder=0)
    ax.set_xticks(range(len(bin_order)))
    ax.set_xticklabels(bin_order)
    ax.set_ylabel(r"Mean $\Delta R^2$ (percentage points)")
    ax.set_xlabel("WGS MAF bin (%)")
    ax.set_title(r"MAF-bin $\Delta R^2$ by phaser")
    ax.grid(axis="y", color="0.92", lw=0.4)
    pletter(ax, "b", x=-0.1)
    ax.legend(loc="upper right")
    # Experiment context belongs in the LaTeX caption, not a prose suptitle.
    out = paper_dir / "fig_b_hero_rare_heatmap_maf.png"
    save(fig, out, dpi=dpi)
    print(f"[OK] {out}")


def plot_b5_ceiling(
    deltas: Dict[str, pd.DataFrame],
    paper_dir: Path,
    dpi: int,
) -> None:
    """Exp B: baseline rare R² against rare ΔR² per pair. Printed at \\columnwidth."""
    sub = rare_slice(deltas["b"])
    markers = {"beagle": "o", "impute": "s", "minimac": "^"}
    fig, ax = plt.subplots(figsize=figsize("column", 2.7), constrained_layout=True)
    for _, r in sub.iterrows():
        ph, tool = str(r["phaser"]), str(r["imputer"])
        ax.scatter(100.0 * float(r["r2_base"]), 100.0 * float(r["dr2"]), s=22,
                   color=DEFAULT_COLORS.get(ph, "gray"), marker=markers.get(tool, "o"),
                   edgecolors="k", linewidths=0.35, zorder=3)
    ax.axhline(0, color="0.45", lw=0.6, zorder=0)
    ax.set_xlabel(r"Baseline rare-bin mean site $R^2$ (%)")
    ax.set_ylabel(r"Rare $\Delta R^2$ (percentage points)")
    ax.grid(True, color="0.92", lw=0.4)
    ph_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=DEFAULT_COLORS[p],
               markeredgecolor="k", markeredgewidth=0.35, markersize=4.2, label=display_phase(p))
        for p in PHASERS if p in DEFAULT_COLORS
    ]
    tool_handles = [
        Line2D([0], [0], marker=markers[t], color="w", markerfacecolor="#888888",
               markeredgecolor="k", markeredgewidth=0.35, markersize=4.2, label=display_tool(t))
        for t in TOOLS if t in markers
    ]
    leg1 = ax.legend(handles=ph_handles, title="Phaser", loc="upper right")
    ax.add_artist(leg1)
    ax.legend(handles=tool_handles, title="Imputer", loc="center right")
    out = paper_dir / "fig_b5_baseline_ceiling_scatter.png"
    save(fig, out, dpi=dpi)
    print(f"[OK] {out}")


def plot_cd_sidebyside(
    deltas: Dict[str, pd.DataFrame],
    paper_dir: Path,
    dpi: int,
) -> None:
    """Side-by-side rare ΔR² heatmaps for C and D on a shared scale (\\textwidth)."""
    mats = []
    ns = []
    for e in ("c", "d"):
        m, n = cell_matrix(deltas[e], TOOLS, PHASERS, RARE_BIN, "dr2")
        mats.append(m)
        ns.append(n)
    finite = np.concatenate([m[np.isfinite(m)] for m in mats])
    vmax = float(np.max(np.abs(finite))) if len(finite) else 0.8
    vmax = max(vmax, 0.5)

    fig, axes = plt.subplots(1, 2, figsize=figsize("text", 2.3), constrained_layout=True)
    ims = []
    for i, (ax, title) in enumerate(zip(axes, ("Experiment C", "Experiment D"))):
        im, _ = _heatmap(
            ax,
            mats[i],
            ns[i],
            TOOLS,
            PHASERS,
            title,
            vmax,
            r"$\Delta R^2$ (percentage points)",
            show_n=False,
            ylabel=(i == 0),
            colorbar=False,
            panel_letter="",
        )
        ax.tick_params(length=0)
        ax.set_xticklabels([display_tool(t) for t in TOOLS])  # same names as the tables
        pletter(ax, "ab"[i], x=-0.16 if i == 0 else -0.04)
        ims.append(im)
    cbar = fig.colorbar(ims[0], ax=list(axes), fraction=0.04, pad=0.02, shrink=0.9)
    cbar.set_label(r"$\Delta R^2$ (percentage points)")
    # Cohort / chromosome detail lives in the LaTeX caption.
    out = paper_dir / "fig_cd_rare_delta_r2_sidebyside.png"
    save(fig, out, dpi=dpi)
    print(f"[OK] {out}")


def write_compact_tables(
    deltas: Dict[str, pd.DataFrame],
    exps: List[str],
    tables_dir: Path,
) -> None:
    # Chip--panel AF mismatch (typed loci); one value per experiment from softblend logs.
    maf_by_exp = {"a": 0.007, "b": 0.008, "c": 0.035, "d": 0.042}

    # --- Overview with max + best cell ---
    overview_rows = []
    for e in exps:
        rare = rare_slice(deltas[e])
        idx = rare["dr2"].idxmax()
        best = rare.loc[idx]
        overview_rows.append(
            {
                "exp": e,
                "title": EXP_META[e]["title"],
                "m_af": maf_by_exp.get(e),
                "n_rare": int(rare["n_sites"].iloc[0]),
                "mean_dr2_pp": 100.0 * float(rare["dr2"].mean()),
                "max_dr2_pp": 100.0 * float(best["dr2"]),
                "best_cell": (
                    f"{display_tool(best['imputer'])} / "
                    f"{display_phase(best['phaser'])}"
                ),
                "n_pos": int((rare["dr2"] > 0).sum()),
            }
        )
    overview = pd.DataFrame(overview_rows)
    overview.to_csv(
        tables_dir / "cross_exp_overview_rare.tsv",
        sep="\t",
        index=False,
        float_format="%.6g",
    )

    win_lines = [
        "% Auto-generated by exp_results_redesign_figures.py",
        r"% Mean/Max: rare-bin site-mean $\Delta R^2$ over nine cells (not all-sites).",
        r"% $M_{\mathrm{AF}}$: chip--panel AF mismatch (typed loci); same value for all nine cells within an experiment.",
        r"\begin{tabular}{@{}lrrrrlll@{}}",
        r"\toprule",
        r"Experiment & $M_{\mathrm{AF}}$ & Rare sites & Mean $\Delta R^2$ & Max $\Delta R^2$ & Best cell & Cells ${>}0$ \\",
        r"\midrule",
    ]
    for _, r in overview.iterrows():
        m_af = r["m_af"]
        m_tex = f"${m_af:.3f}$" if pd.notna(m_af) else "---"
        win_lines.append(
            f"{str(r['exp']).upper()} & {m_tex} & {int(r['n_rare'])} & "
            f"{fmt_pp(r['mean_dr2_pp'])} & {fmt_pp(r['max_dr2_pp'])} & "
            f"{r['best_cell']} & {int(r['n_pos'])}/9 \\\\"
        )
    win_lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    (tables_dir / "tab_cross_exp_win_summary.tex").write_text(
        "\n".join(win_lines), encoding="utf-8"
    )
    print("[OK] tab_cross_exp_win_summary.tex")

    # --- Compact A: rare ΔR² + ΔIQS ---
    def rare_r2_iqs_tex(exp: str, outfile: str) -> None:
        rare = rare_slice(deltas[exp])
        lines = [
            f"% Auto-generated compact rare table for Exp {exp.upper()}",
            r"\begin{tabular}{@{}llrr@{}}",
            r"\toprule",
            r"Imputer & Phaser & $\Delta R^2$ (WGS MAF $<$1\%) & $\Delta$IQS (WGS MAF $<$1\%) \\",
            r"\midrule",
        ]
        for imp in TOOLS:
            for ph in PHASERS:
                hit = rare[(rare["imputer"] == imp) & (rare["phaser"] == ph)]
                if len(hit) == 0:
                    continue
                r = hit.iloc[0]
                lines.append(
                    f"{display_tool(imp)} & {display_phase(ph)} & "
                    f"{fmt_pp(100.0 * float(r['dr2']))} & "
                    f"{fmt_pp(100.0 * float(r['diqs']))} \\\\"
                )
        lines.extend([r"\bottomrule", r"\end{tabular}", ""])
        (tables_dir / outfile).write_text("\n".join(lines), encoding="utf-8")
        print(f"[OK] {outfile}")

    rare_r2_iqs_tex("a", "tab_exp_a_rare_compact.tex")
    rare_r2_iqs_tex("c", "tab_exp_c_rare_compact.tex")
    rare_r2_iqs_tex("d", "tab_exp_d_rare_compact.tex")

    # --- Compact B: rare ΔR² + ultra ΔR² ---
    job_b = load_job_c("b")
    rare_b = rare_slice(deltas["b"])
    lines_b = [
        "% Auto-generated compact Exp B rare + ultra table",
        r"\begin{tabular}{@{}llrr@{}}",
        r"\toprule",
        r"Imputer & Phaser & $\Delta R^2$ (WGS MAF $<$1\%) & Ultra $\Delta R^2$ (WGS MAF $\le$0.1\%) \\",
        r"\midrule",
    ]
    for imp in TOOLS:
        for ph in PHASERS:
            hit = rare_b[(rare_b["imputer"] == imp) & (rare_b["phaser"] == ph)]
            if len(hit) == 0:
                continue
            dr2 = 100.0 * float(hit.iloc[0]["dr2"])
            ultra = "---"
            if job_b is not None:
                jh = job_b[(job_b["imputer"] == imp) & (job_b["phaser"] == ph)]
                if len(jh) and np.isfinite(jh.iloc[0]["delta_ultra_r2"]):
                    ultra = fmt_pp(100.0 * float(jh.iloc[0]["delta_ultra_r2"]))
            lines_b.append(
                f"{display_tool(imp)} & {display_phase(ph)} & "
                f"{fmt_pp(dr2)} & {ultra} \\\\"
            )
    lines_b.extend([r"\bottomrule", r"\end{tabular}", ""])
    (tables_dir / "tab_exp_b_rare_ultra_compact.tex").write_text(
        "\n".join(lines_b), encoding="utf-8"
    )
    print("[OK] tab_exp_b_rare_ultra_compact.tex")


def write_si_fragment(out_tex: Path) -> None:
    body = r"""% Auto-generated SI fragment for Results redesign (A→B→C→D, hero Exp B).
% Captions: one physical source line each (paper-methods-prose).
\section{Supplementary: extended Results grids for Experiments A to D}
\label{sec:si-cross-ladder}

The main text leads with a shared-axis rare $\Delta R^2$ overview and treats Experiment~B as the mild-mismatch highlight, then Experiments~C and~D as the strong-mismatch pair. Figures and tables below keep the fuller grids that were removed from the main text (shared-colour ladders, all-sites heatmaps, Job~C sample aggregates, and the Experiment~D rare compact table).

\begin{figure*}[!t]
  \centering
  \includegraphics[width=\textwidth]{fig_ladder_rare_delta_r2.png}
  \caption{Supplementary Fig.~S-ladder. Rare bin (WGS MAF 0 to 1\%): site-mean $\Delta R^2$ (GINC $-$ baseline, percentage points) for Experiments~A to~D. Colour scale is shared across A, C, and~D for readability; Exp~B cells that exceed that scale are marked by an asterisk while the printed value remains exact. Prefer the main-text lollipop for magnitude comparison.}
  \label{fig:si-ladder-r2}
\end{figure*}

\begin{figure*}[!t]
  \centering
  \includegraphics[width=\textwidth]{fig_ladder_rare_delta_r2_iqs.png}
  \caption{Supplementary Fig.~S-ladder-metrics. Same rare-bin layout with (top) $\Delta R^2$ and (bottom) $\Delta$IQS. Cells where $\Delta R^2$ is near zero or negative while $\Delta$IQS is positive (Minimac4 under A and~D) illustrate metric disagreement under selective softblend.}
  \label{fig:si-ladder-r2-iqs}
\end{figure*}

\begin{figure*}[!t]
  \centering
  \includegraphics[width=\textwidth]{fig_forest_rare_delta_r2_by_imputer.png}
  \caption{Supplementary Fig.~S-forest. Rare-bin site-mean $\Delta R^2$ with site-bootstrap 95\% confidence intervals, grouped by imputer. Colours distinguish Experiments~A to~D.}
  \label{fig:si-forest}
\end{figure*}

\begin{figure*}[!t]
  \centering
  \includegraphics[width=\textwidth]{fig_maf_bin_profiles_representative.png}
  \caption{Supplementary Fig.~S-maf. MAF-bin site-mean $\Delta R^2$ and $\Delta$IQS for one representative cell per experiment (A Beagle/Eagle; B Beagle/Beagle; C IMPUTE5/Beagle; D Minimac4/Eagle).}
  \label{fig:si-maf-profiles}
\end{figure*}

\begin{table*}[!t]
\centering
\small
\caption{Supplementary Table~S-D. Experiment~D rare bin (WGS MAF 0 to 1\%): site-mean $\Delta R^2$ and $\Delta$IQS (percentage points).}
\label{tab:si-exp-d-rare}
\input{tables/tab_exp_d_rare_compact.tex}
\end{table*}
"""
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text(body, encoding="utf-8")
    print(f"[OK] {out_tex.relative_to(REPO)}")


def sync_oup(paper_dir: Path, tables_dir: Path) -> None:
    img_dest = REPO / "docs/paper/bionformatics_latex_paper/images"
    img_dest.mkdir(parents=True, exist_ok=True)
    for name in (
        "fig_overview_rare_delta_r2_lollipop.png",
        "fig_b_hero_rare_heatmap_maf.png",
        "fig_cd_rare_delta_r2_sidebyside.png",
        "fig_b5_baseline_ceiling_scatter.png",
    ):
        src = paper_dir / name
        if src.is_file():
            shutil.copy2(src, img_dest / name)
            print(f"[sync] {name}")

    # Keep Exp A rare heatmap and B ceiling available under standard names.
    for src_name, dst_name in (
        (
            REPO / "results/exp_a/paper/fig_a1_rare_delta_r2_heatmap.png",
            "fig_a1_rare_delta_r2_heatmap.png",
        ),
    ):
        if src_name.is_file():
            shutil.copy2(src_name, img_dest / dst_name)
            print(f"[sync] {dst_name}")

    tbl_dst = REPO / "docs/paper/bionformatics_latex_paper/tables"
    docs_tbl = REPO / "docs/paper/tables"
    tbl_dst.mkdir(parents=True, exist_ok=True)
    docs_tbl.mkdir(parents=True, exist_ok=True)
    for name in (
        "tab_cross_exp_win_summary.tex",
        "tab_exp_a_rare_compact.tex",
        "tab_exp_b_rare_ultra_compact.tex",
        "tab_exp_c_rare_compact.tex",
        "tab_exp_d_rare_compact.tex",
    ):
        src = tables_dir / name
        if src.is_file():
            shutil.copy2(src, tbl_dst / name)
            shutil.copy2(src, docs_tbl / name)
            print(f"[sync] {name}")


def main() -> int:
    args = parse_args()
    exps = [e.lower() for e in args.exps]
    out_root = Path(args.output_root)
    paper_dir = out_root / "paper"
    tables_dir = out_root / "tables"
    paper_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    deltas = load_deltas(exps)
    plot_overview_lollipop(deltas, exps, paper_dir, args.dpi)
    if "b" in deltas:
        plot_b_hero(deltas, paper_dir, args.dpi)
        plot_b5_ceiling(deltas, paper_dir, args.dpi)
    if "c" in deltas and "d" in deltas:
        plot_cd_sidebyside(deltas, paper_dir, args.dpi)
    write_compact_tables(deltas, exps, tables_dir)
    write_si_fragment(REPO / "docs/paper/si_cross_exp_ladder.tex")

    if args.sync_oup:
        sync_oup(paper_dir, tables_dir)
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
