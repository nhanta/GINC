"""Supplementary Experiment A to D figures from the frozen MAF-bin tables.

Reads results/exp_{a,b,c,d}/tables/*maf_delta.tsv (no retrain or re-export).
Writes fig_si_ladder_rare_r2_iqs.png and fig_si_maf_profiles.png into the OUP
image folder. Every label follows .cursor/rules/paper-abbreviations-and-tone.mdc.

Usage: python src/visualization/si_cross_exp_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paper_print_style import TEXT_W_IN
from paper_print_style import apply as apply_print_style
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/paper/bionformatics_latex_paper/images"
TABLES = {
    "A": "results/exp_a/tables/exp_c_maf_delta.tsv",
    "B": "results/exp_b/tables/exp_c_maf_delta.tsv",
    "C": "results/exp_c/tables/exp_c_maf_delta.tsv",
    "D": "results/exp_d/tables/exp_d_maf_delta.tsv",
}
IMPUTERS = [("beagle", "Beagle 5.5"), ("impute", "IMPUTE5"), ("minimac", "Minimac4")]
PHASERS = [("beagle", "Beagle"), ("eagle", "Eagle"), ("shapeit", "SHAPEIT")]
BINS = ["0-1", "1-5", "5-10", "10-15", "15-20", "20-30", "30-100"]
PROFILE = {"A": ("beagle", "eagle"), "B": ("beagle", "beagle"), "C": ("impute", "beagle"), "D": ("minimac", "eagle")}
COLOURS = {"A": "#1588c1", "B": "#e3b631", "C": "#005070", "D": "#608060"}
MARKERS = {"A": "o", "B": "s", "C": "^", "D": "D"}
CMAP = LinearSegmentedColormap.from_list("ginc", ["#1588c1", "#f4f4f2", "#e3b631"])
INK = "#102028"

# Drawn at printed width (	extwidth); sizes from paper_print_style.py.
apply_print_style()
plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
data = {e: pd.read_csv(ROOT / p, sep="\t") for e, p in TABLES.items()}


def grid(exp, col):
    d = data[exp]
    d = d[d.maf_bin == "0-1"].set_index(["phaser", "imputer"])[col]
    return np.array([[100 * d[(p, i)] for i, _ in IMPUTERS] for p, _ in PHASERS])


def ladder():
    fig, axes = plt.subplots(2, 4, figsize=(TEXT_W_IN, 3.5), constrained_layout=True)
    for row, (col, label, vmax) in enumerate([("dr2", r"Rare $\Delta R^2$", 1.0), ("diqs", r"Rare $\Delta$IQS", 0.6)]):
        norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
        for c, exp in enumerate("ABCD"):
            ax, z = axes[row, c], grid(exp, col)
            im = ax.imshow(z, cmap=CMAP, norm=norm, aspect="auto")
            for (r, k), v in np.ndenumerate(z):
                star = "*" if abs(v) > vmax else ""
                ax.text(k, r, f"{v:+.2f}{star}", ha="center", va="center", fontsize=7)
            ax.set_xticks(range(3), [name for _, name in IMPUTERS] if row else [], fontsize=6)
            ax.set_yticks(range(3), [n for _, n in PHASERS] if c == 0 else [])
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            if row == 0:
                ax.set_title(f"Experiment {exp}", fontsize=8.5, fontweight="bold")
        fig.colorbar(im, ax=axes[row, :], shrink=0.9, label=f"{label}\n(percentage points)")
    fig.savefig(OUT / "fig_si_ladder_rare_r2_iqs.png", dpi=600)


def profiles():
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W_IN, 2.7), constrained_layout=True, sharex=True)
    for ax, col, label in [(axes[0], "dr2", r"$\Delta R^2$ (percentage points)"), (axes[1], "diqs", r"$\Delta$IQS (percentage points)")]:
        for exp, (imp, ph) in PROFILE.items():
            d = data[exp]
            d = d[(d.imputer == imp) & (d.phaser == ph)].set_index("maf_bin")
            name = f"Experiment {exp}, {dict(IMPUTERS)[imp]}/{dict(PHASERS)[ph]}"
            ax.plot(range(len(BINS)), 100 * d.loc[BINS, col].values, marker=MARKERS[exp], ms=4,
                    lw=1.4, color=COLOURS[exp], label=name)
        ax.axhline(0, color="#90a0a8", lw=0.7)
        ax.set_xticks(range(len(BINS)), [b.replace("-", " to ") for b in BINS], fontsize=6.5)
        ax.set_xlabel("WGS MAF bin (%)")
        ax.set_ylabel(label)
        ax.spines[["top", "right"]].set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=2, frameon=False, fontsize=7)
    fig.savefig(OUT / "fig_si_maf_profiles.png", dpi=600)


def forest():
    d = pd.read_csv(ROOT / "results/paper_summary/tables/cross_exp_forest_rare_delta_r2.tsv", sep="\t")
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W_IN, 4.2), constrained_layout=True, sharey=True)
    rows = [(e, p) for e in "abcd" for p, _ in PHASERS]
    ylab = [f"{e.upper()}, {dict(PHASERS)[p]}" for e, p in rows]
    for ax, (imp, title) in zip(axes, IMPUTERS):
        for y, (e, p) in enumerate(rows):
            r = d[(d.exp == e) & (d.imputer == imp) & (d.phaser == p)].iloc[0]
            c = COLOURS[e.upper()]
            ax.plot([r.lo, r.hi], [y, y], color=c, lw=1.2)
            ax.plot(r.dr2_pp, y, marker=MARKERS[e.upper()], ms=3.5, color=c)
        ax.axvline(0, color="#90a0a8", lw=0.7)
        ax.set_title(title, fontsize=8.5, fontweight="bold")
        ax.set_xlabel(r"Rare $\Delta R^2$ (percentage points)")
        ax.set_yticks(range(len(rows)), ylab, fontsize=6.5)
        ax.invert_yaxis() if ax is axes[0] else None
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "fig_si_forest_rare_r2.png", dpi=600)


ladder()
profiles()
forest()
