"""Print-size settings for data figures in the GINC manuscript (Bioinformatics, OUP).

Rule: draw every data figure at the width it is printed, so LaTeX never rescales
it and a font size here is the font size on the page.

    \\textwidth   = 526.38 pt = 7.28 in  (figure*, \\resultfig, SI full-width figures)
    \\columnwidth = 254.65 pt = 3.52 in  (GINCcolumnfigure / \\GINCcolumnfig)

(measured from ginc-manuscript.tex with \\typeout{\\the\\textwidth}, 2026-11-18).

Font sizes on the printed page:
    panel letter 9 pt bold, panel title 8 pt, axis label 7 pt,
    tick label / legend / numbers in cells 6.5 pt, footnotes 6 pt.
Never below 6 pt and never above 9 pt.

Usage:
    from paper_print_style import apply, figsize, save, FS
    apply()
    fig, ax = plt.subplots(figsize=figsize("text", 2.6), constrained_layout=True)
    ...
    save(fig, out_png)              # also writes a .pdf beside it

Do not use bbox_inches="tight": it changes the saved width, and LaTeX then
scales the figure (and every font) to fit \\textwidth again.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import matplotlib
import matplotlib.pyplot as plt

TEXT_W_IN = 526.376 / 72.27
COL_W_IN = 254.652 / 72.27


class FS:
    LETTER = 9.0
    TITLE = 8.0
    LABEL = 7.0
    TICK = 6.5
    LEGEND = 6.5
    CELL = 6.5
    NOTE = 6.0


def apply() -> None:
    """Set matplotlib defaults for print-size figures."""
    family = ["Arial", "Liberation Sans", "DejaVu Sans"]
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": family,
            "font.size": FS.LABEL,
            "axes.titlesize": FS.TITLE,
            "axes.labelsize": FS.LABEL,
            "xtick.labelsize": FS.TICK,
            "ytick.labelsize": FS.TICK,
            "legend.fontsize": FS.LEGEND,
            "legend.title_fontsize": FS.LEGEND,
            "figure.titlesize": FS.TITLE,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.pad": 2.0,
            "ytick.major.pad": 2.0,
            "axes.titlepad": 4.0,
            "axes.labelpad": 2.5,
            "lines.linewidth": 1.1,
            "lines.markersize": 3.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "savefig.dpi": 600,
            "savefig.facecolor": "white",
        }
    )


def figsize(width: Union[str, float] = "text", height_in: float = 2.6):
    """(width, height) in inches; width is "text", "column", or inches."""
    if width == "text":
        w = TEXT_W_IN
    elif width == "column":
        w = COL_W_IN
    else:
        w = float(width)
    return (w, height_in)


def panel_letter(ax, letter: str, x: float = -0.02, y: float = 1.02) -> None:
    """Bold lower-case panel letter at the top-left corner of ``ax``."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=FS.LETTER,
            fontweight="bold", ha="right", va="bottom")


def save(fig, out: Union[str, Path], dpi: int = 600, pdf: bool = True) -> None:
    """Save at exactly the figure size (no tight bbox), PNG plus optional PDF."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    if pdf:
        fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
