#!/usr/bin/env python3
"""GINC methods overview (Figure 1), drawn on a small worked example.

Panels and the links between them follow the earlier block diagram:
  a  Donor selection: reference panel R and target chip -> K donors
     (chip agreement + carriers of rare alleles).              a -> c (donors)
  b  Optional MLM (off by default, drawn dashed): trained on reference haplotypes
     with untyped loci masked; with its weights fixed it predicts X-hat at the
     untyped loci of the target.                                   b -> c (X-hat, dashed)
  c  Prefer-DS decode: copying model over the K donors, emission from the
     chip at typed loci (and X-hat at untyped loci only when the module is on),
     posterior Gamma, sum_k Gamma R.                               c -> d
  d  Softblend export: tool-imputed callset + Prefer-DS allele on Q.

The posterior in panel c is a real Li-Stephens forward-backward on the
example donors, not a hand-drawn pattern. It uses the default (core) decode,
in which the untyped emission is constant.

Output: PDF (vector) and PNG in docs/paper/bionformatics_latex_paper/images,
and a PNG copy in src/ginc/images.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT_DIRS = [
    REPO / "docs" / "paper" / "bionformatics_latex_paper" / "images",
    REPO / "src" / "ginc" / "images",
]
STEM = "ginc_methods_pipeline"

# ---------------------------------------------------------------- style
# Palette shared with the other paper figures (paper_figure_style.py):
# allele 0 blue tint, allele 1 gold, accent teal-navy.
INK = "#102028"
MUTED = "#5f6b72"
RULE = "#b4c3c8"
ACCENT = "#005070"
A0 = "#dcecf5"  # allele 0
A1 = "#e3b631"  # allele 1
BLUE = "#1588c1"  # donors by chip agreement
ROSE = "#c8414f"  # carriers of rare alleles
PATH = ACCENT  # copying path
QCOL = ROSE  # refine set Q
ALLELE_CMAP = LinearSegmentedColormap.from_list("allele", [A0, A1])
GAMMA_CMAP = LinearSegmentedColormap.from_list("gamma", ["#ffffff", "#8fc1de", ACCENT])
ENC_FILL = "#eef5f9"

plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 7,
        "text.color": INK,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)
FS = 7.0  # body
FS_S = 6.3  # small annotations
FS_P = 9.0  # panel letters

# ---------------------------------------------------------------- worked example
L = 20
TYPED = np.array([0, 3, 5, 8, 10, 13, 16, 19])
UNTYPED = np.setdiff1d(np.arange(L), TYPED)
RARE = [6, 14]
EPS = 1e-3
SIGMA = 0.35


def make_data(seed: int = 7):
    rng = np.random.default_rng(seed)
    founders = (rng.random((5, L)) < 0.38).astype(int)
    founders[:, RARE] = 0
    n_ref = 16
    ref = np.zeros((n_ref, L), dtype=int)
    for h in range(n_ref):
        a, b = rng.choice(5, 2, replace=False)
        cut = rng.integers(5, L - 4)
        ref[h, :cut] = founders[a, :cut]
        ref[h, cut:] = founders[b, cut:]
        flip = rng.random(L) < 0.04
        flip[RARE] = False
        ref[h, flip] ^= 1
    ref[:, RARE] = 0
    ref[[4, 11], 6] = 1
    ref[[11, 13], 14] = 1
    target = np.concatenate([ref[2, :10], ref[11, 10:]])
    return ref, target


def select_donors(ref, target, n_agree=5):
    agree = (ref[:, TYPED] == target[TYPED]).sum(1)
    order = np.lexsort((np.arange(len(ref)), -agree))
    chosen = list(order[:n_agree])
    kind = {h: "agree" for h in chosen}
    for j in RARE:
        for h in np.flatnonzero(ref[:, j] == 1):
            if h not in kind:
                chosen.append(h)
                kind[h] = "rare"
    return chosen, kind


def mlm_prediction(target, rng):
    """Toy X-hat: informative but not perfect, as the trained MLM is."""
    xhat = np.full(L, np.nan)
    for j in UNTYPED:
        if target[j] == 1:
            xhat[j] = 0.74 if j in RARE else rng.uniform(0.72, 0.86)
        else:
            xhat[j] = rng.uniform(0.06, 0.2)
    return xhat


def decode(donors, target, xhat=None, rho=0.08):
    """Li-Stephens forward-backward. xhat=None is the core decode (untyped
    emission constant); with xhat it is the optional Gaussian emission."""
    K = len(donors)
    e = np.ones((K, L))
    for j in range(L):
        if j in TYPED:
            e[:, j] = np.where(donors[:, j] == target[j], 1 - EPS, EPS)
        elif xhat is not None:
            e[:, j] = np.exp(-((xhat[j] - donors[:, j]) ** 2) / (2 * SIGMA**2))
    fwd = np.zeros((K, L))
    bwd = np.ones((K, L))
    fwd[:, 0] = e[:, 0] / K
    fwd[:, 0] /= fwd[:, 0].sum()
    for j in range(1, L):
        fwd[:, j] = e[:, j] * ((1 - rho) * fwd[:, j - 1] + rho / K)
        fwd[:, j] /= fwd[:, j].sum()
    for j in range(L - 2, -1, -1):
        m = e[:, j + 1] * bwd[:, j + 1]
        bwd[:, j] = (1 - rho) * m + rho * m.mean()
        bwd[:, j] /= bwd[:, j].sum()
    gamma = fwd * bwd
    gamma /= gamma.sum(0, keepdims=True)
    return gamma


# ---------------------------------------------------------------- drawing helpers
def untyped_cell(ax, x, y, w, h):
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=RULE, lw=0.45, ls=(0, (1.2, 0.8))))


def cells(ax, x0, y_top, values, cw, ch, *, lw=0.35, edge="white", skip_nan=False):
    """Draw a row (1D) or matrix (2D) of allele cells. NaN = untyped."""
    v = np.atleast_2d(np.asarray(values, dtype=float))
    for r in range(v.shape[0]):
        for c in range(v.shape[1]):
            x = x0 + c * cw
            y = y_top - (r + 1) * ch
            val = v[r, c]
            if np.isnan(val):
                if not skip_nan:
                    untyped_cell(ax, x, y, cw, ch)
            else:
                ax.add_patch(Rectangle((x, y), cw, ch, fc=ALLELE_CMAP(val), ec=edge, lw=lw))
    return x0 + v.shape[1] * cw, y_top - v.shape[0] * ch


def token_row(ax, x0, y_top, alleles, typed, tw, th):
    for c, (a, t) in enumerate(zip(alleles, typed)):
        x = x0 + c * tw
        if t:
            ax.add_patch(Rectangle((x, y_top - th), tw, th, fc=A1 if a else A0, ec="white", lw=0.5))
            s = str(int(a))
        else:
            untyped_cell(ax, x, y_top - th, tw, th)
            s = "M"
        ax.text(x + tw / 2, y_top - th / 2, s, ha="center", va="center", fontsize=5.6,
                color=MUTED if not t else INK)


def arrow(ax, pts, *, color=INK, lw=0.8, ls="-", ms=6):
    """Polyline arrow through ``pts`` (orthogonal elbows), head at the end."""
    pts = list(pts)
    if len(pts) > 2:
        xs, ys = zip(*pts[:-1])
        ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="butt")
    ax.add_patch(
        FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=ms, color=color,
                        lw=lw, ls=ls, shrinkA=0, shrinkB=0)
    )


def panel_letter(ax, x, y, letter, title):
    ax.text(x, y, letter, fontsize=FS_P, fontweight="bold", va="top", ha="left")
    ax.text(x + 4.0, y - 0.3, title, fontsize=FS + 0.7, fontweight="bold", va="top", ha="left")


def label(ax, x, y, s, *, ha="left", va="center", size=FS, color=INK, **kw):
    return ax.text(x, y, s, ha=ha, va=va, fontsize=size, color=color, **kw)


def typed_ticks(ax, x0, y, cw, loci=None):
    for j in TYPED if loci is None else loci:
        ax.plot(x0 + (j + 0.5) * cw, y, marker="v", ms=2.6, color=ACCENT, mew=0)


def encoder(ax, x, yc, w, h, *, dashed=False):
    ax.add_patch(
        FancyBboxPatch((x, yc - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.0",
                       fc=ENC_FILL, ec=ACCENT, lw=0.8, ls=(0, (3, 1.6)) if dashed else "-")
    )
    label(ax, x + w / 2, yc + 1.1, "Transformer encoder", ha="center")
    label(ax, x + w / 2, yc - 1.5, "allele + locus + frequency", ha="center", size=FS_S - 0.4, color=MUTED)


# ---------------------------------------------------------------- figure
def build(out_dirs, dpi=600):
    rng = np.random.default_rng(3)
    ref, target = make_data()
    chosen, kind = select_donors(ref, target)
    donors = ref[chosen]
    xhat = mlm_prediction(target, rng)
    gamma = decode(donors, target)  # core decode, as in every main result
    xdecode = (gamma * donors).sum(0)

    W, H = 180.0, 110.0  # mm
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    Y = 4.0  # offset of panels c, d above the legend strip
    YT = Y - 6.0  # offset of panels a, b

    # ================= a  Donor selection =================
    panel_letter(ax, 2, H - 1.5, "a", "Donor selection")
    cw, ch = 2.15, 1.7
    x0, ytop = 30.0, 100.0 + YT
    typed_ticks(ax, x0, ytop + 1.4, cw)
    for j in RARE:
        ax.plot(x0 + (j + 0.5) * cw, ytop + 1.4, marker="D", ms=2.3, color=ROSE, mew=0)
    label(ax, x0 - 1.2, ytop + 1.4, "chip loci", ha="right", size=FS_S, color=MUTED)
    cells(ax, x0, ytop, ref, cw, ch)
    yb = ytop - len(ref) * ch
    label(ax, x0 - 3.6, (ytop + yb) / 2 + 1.6, "Reference\npanel $R$", ha="right", va="center")
    for h, k in kind.items():
        col = BLUE if k == "agree" else ROSE
        y = ytop - (h + 1) * ch
        ax.add_patch(Rectangle((x0 - 0.15, y), L * cw + 0.3, ch, fc="none", ec=col, lw=0.9))
        ax.add_patch(Rectangle((x0 - 2.4, y + 0.2), 1.4, ch - 0.4, fc=col, ec="none"))
    tchip = np.full(L, np.nan)
    tchip[TYPED] = target[TYPED]
    ty = yb - 2.4
    cells(ax, x0, ty, tchip, cw, ch, edge=INK, lw=0.3)
    label(ax, x0 - 3.6, ty - ch / 2, "Target chip", ha="right")

    # ================= b  MLM =================
    bx0 = 92.0
    panel_letter(ax, 88, H - 1.5, "b", "Masked language model (optional)")
    # dashed frame: the module is off by default
    ax.add_patch(FancyBboxPatch((87.0, 64.5), 91.0, H - 1.0 - 64.5,
                                boxstyle="round,pad=0,rounding_size=1.5",
                                fc="none", ec=MUTED, lw=0.7, ls=(0, (3, 1.6))))
    n_tok = 8
    tw = th = 2.8
    typed_sub = np.isin(np.arange(n_tok), TYPED)
    ex0, ew, eh = 117.0, 28.0, 7.4  # encoder box
    ox0 = 150.0  # output row
    rows_b = [
        ("Training on reference haplotypes", ref[7, :n_tok], 99.5 + YT, "untyped loci masked (M)", False),
        ("Prediction for the target", target[:n_tok], 80.5 + YT, "target chip", True),
    ]
    enc_y = {}
    for title, alle, yt, sub, infer in rows_b:
        label(ax, bx0, yt + 6.0, title, fontweight="bold")
        label(ax, bx0, yt + 2.0, sub, size=FS_S, color=MUTED)
        token_row(ax, bx0, yt, alle, typed_sub, tw, th)
        yc = yt - th / 2
        enc_y[infer] = yc
        arrow(ax, [(bx0 + n_tok * tw + 0.8, yc), (ex0 - 0.4, yc)])
        encoder(ax, ex0, yc, ew, eh, dashed=infer)
        arrow(ax, [(ex0 + ew + 0.4, yc), (ox0 - 0.6, yc)])
        for c in range(n_tok):
            if typed_sub[c]:
                continue
            p = xhat[c] if infer else (0.86 if alle[c] else 0.1)
            ax.add_patch(Rectangle((ox0 + c * tw, yt - th), tw, th, fc=ALLELE_CMAP(p), ec="white", lw=0.5))
    label(ax, ox0, rows_b[0][2] + 2.0, r"$\Pr$(allele 1) at masked loci", size=FS_S, color=MUTED)
    label(ax, ox0, rows_b[0][2] - th - 1.6, "cross-entropy with\nthe true allele", size=FS_S, color=MUTED, va="top")
    label(ax, ox0, rows_b[1][2] + 2.0, r"$\hat X$ at untyped loci", size=FS_S, color=MUTED)
    ex_mid = ex0 + ew / 2
    arrow(ax, [(ex_mid, enc_y[False] - eh / 2 - 0.3), (ex_mid, enc_y[True] + eh / 2 + 0.3)],
          color=MUTED, ls=(0, (2.5, 1.5)))
    label(ax, ex_mid + 1.2, (enc_y[False] + enc_y[True]) / 2, "weights fixed", size=FS_S, color=MUTED)

    # ================= c  Prefer-DS decode =================
    panel_letter(ax, 2, 53.5 + Y, "c", "Decode")
    cw2, ch2 = 2.15, 2.5
    K = len(donors)
    x0c, ytop_c = x0, 36.0 + Y
    obs = np.where(np.isin(np.arange(L), TYPED), target, np.nan).astype(float)
    oy = ytop_c + 5.0
    cells(ax, x0c, oy, obs, cw2, ch2, edge=INK, lw=0.3)
    typed_ticks(ax, x0c, oy + 1.3, cw2)
    label(ax, x0c - 3.6, oy - ch2 / 2, "Target chip", ha="right")
    cells(ax, x0c, ytop_c, donors, cw2, ch2)
    for r, h in enumerate(chosen):
        col = BLUE if kind[h] == "agree" else ROSE
        ax.add_patch(Rectangle((x0c - 2.4, ytop_c - (r + 1) * ch2 + 0.3), 1.4, ch2 - 0.6, fc=col, ec="none"))
    label(ax, x0c - 3.6, ytop_c - K * ch2 / 2, "$K$ donors", ha="right")
    best = gamma.argmax(0)
    xs, ys = [], []
    for j in range(L):
        yc = ytop_c - (best[j] + 0.5) * ch2
        xs += [x0c + j * cw2 + 0.1, x0c + (j + 1) * cw2 - 0.1]
        ys += [yc, yc]
    ax.plot(xs, ys, color=PATH, lw=1.5, solid_capstyle="round", zorder=5)
    yb_c = ytop_c - K * ch2
    jt, ju = 3, 14
    for j in (jt, ju):
        ax.add_patch(Rectangle((x0c + j * cw2, yb_c), cw2, oy - yb_c, fc="none", ec=INK, lw=0.6, zorder=6))
    label(ax, x0c + (jt + 0.5) * cw2, yb_c - 1.5, r"typed: $1-\varepsilon$ or $\varepsilon$", ha="center", va="top", size=FS_S)
    label(ax, x0c + (ju + 0.5) * cw2, yb_c - 1.5, "untyped: constant\n" + r"(optional: $\mathcal{N}(\hat X_j;\,R_{kj},\,\sigma^2)$)",
          ha="center", va="top", size=FS_S)
    label(ax, x0c - 3.6, yb_c - 2.6, "emission", ha="right", size=FS_S, color=MUTED)

    gx, gw = 83.0, 1.75
    gmax = gamma.max()
    for r in range(K):
        for j in range(L):
            ax.add_patch(Rectangle((gx + j * gw, ytop_c - (r + 1) * ch2), gw, ch2,
                                   fc=GAMMA_CMAP(gamma[r, j] / gmax), ec="white", lw=0.25))
    label(ax, gx, ytop_c + 2.0, r"posterior $\Gamma_{kj}$ (forward–backward)", size=FS_S, color=MUTED)
    arrow(ax, [(x0c + L * cw2 + 1.0, ytop_c - K * ch2 / 2), (gx - 1.0, ytop_c - K * ch2 / 2)])
    ey = yb_c - 3.6
    cells(ax, gx, ey, xdecode, gw, ch2, edge=INK, lw=0.3)
    arrow(ax, [(gx + L * gw / 2, yb_c - 0.3), (gx + L * gw / 2, ey + 0.3)], ms=5)
    label(ax, gx, ey - ch2 - 1.4, r"Prefer-DS allele $\sum_k \Gamma_{kj} R_{kj}$", size=FS_S, va="top")

    # ================= d  Softblend export =================
    panel_letter(ax, 125, 53.5 + Y, "d", "Softblend export")
    cw3, ch3 = 1.85, 2.5  # all L loci of panels a and c, in the same width
    x0d, n = 127.6, L
    tool = np.where(target == 1, 0.8, 0.1).astype(float)
    Q = np.array([2, 7, 14])
    tool[[2, 7]] = [0.5, 0.42]  # uncertain tool calls
    tool[RARE] = 0.12  # the tool misses the rare allele
    tool[TYPED] = target[TYPED]
    alpha = 0.5
    out = tool.copy()
    out[Q] = (1 - alpha) * tool[Q] + alpha * xdecode[Q]
    y_tool, y_pd, y_out = 45.0 + Y, 36.0 + Y, 27.0 + Y
    for name, vals, y in [("tool-imputed", tool[:n], y_tool), ("Prefer-DS", xdecode[:n], y_pd), ("output", out[:n], y_out)]:
        cells(ax, x0d, y, vals, cw3, ch3, edge=INK, lw=0.3)
        label(ax, x0d + n * cw3 + 1.2, y - ch3 / 2, name, size=FS_S)
    typed_ticks(ax, x0d, y_tool + 1.3, cw3, loci=TYPED[TYPED < n])
    for j in Q:
        for y in (y_tool, y_pd, y_out):
            ax.add_patch(Rectangle((x0d + j * cw3 - 0.1, y - ch3 - 0.1), cw3 + 0.2, ch3 + 0.2, fc="none", ec=QCOL, lw=0.9))
    tx = 125.5
    label(ax, tx, 19.0 + Y, r"on $Q$:  $(1-\alpha)\,x^{\mathrm{tpl}} + \alpha\,\hat x$", size=FS)
    label(ax, tx, 14.0 + Y, r"$\alpha$ from $|Q|$ and chip–panel frequency mismatch", size=FS_S, color=MUTED)
    label(ax, tx, 9.8 + Y, "typed loci and cells outside $Q$ unchanged", size=FS_S, color=MUTED)

    # ================= links between panels (as in the block diagram) =================
    # a -> c : K donors
    xa = x0 - 1.7
    arrow(ax, [(xa, ty - ch - 0.8), (xa, ytop_c + 0.6)], color=ACCENT, lw=0.9)
    # b -> c : X-hat into the observation row of the decode
    xb = ox0 + 3.5 * tw
    yb_link = 61.0
    xc_in = x0c + (ju + 0.5) * cw2
    arrow(ax, [(xb, rows_b[1][2] - th - 0.6), (xb, yb_link), (xc_in, yb_link), (xc_in, oy + 2.6)],
          color=ACCENT, lw=0.9, ls=(0, (3, 1.6)))
    label(ax, (xb + xc_in) / 2, yb_link - 1.8, r"$\hat X$ (optional)", ha="center", size=FS, color=ACCENT)
    # c -> d : Prefer-DS allele
    xr = gx + L * gw
    xk = 122.5
    arrow(ax, [(xr + 0.5, ey - ch2 / 2), (xk, ey - ch2 / 2), (xk, y_pd - ch3 / 2), (x0d - 0.6, y_pd - ch3 / 2)], color=ACCENT, lw=0.9)

    # ================= legend strip =================
    lx, ly = 2.0, 2.6
    items = [
        ("cell", A0, "allele 0"),
        ("cell", A1, "allele 1"),
        ("untyped", None, "untyped locus"),
        ("tick", ACCENT, "chip locus"),
        ("diamond", ROSE, "rare-allele locus"),
        ("bar", BLUE, "donor by chip agreement"),
        ("bar", ROSE, "rare-allele carrier"),
        ("line", PATH, "copying path"),
        ("box", QCOL, "refine set $Q$"),
    ]
    renderer = fig.canvas.get_renderer()
    for kind_, col, txt in items:
        if kind_ == "cell":
            ax.add_patch(Rectangle((lx, ly - 0.8), 1.6, 1.6, fc=col, ec="none"))
        elif kind_ == "untyped":
            untyped_cell(ax, lx, ly - 0.8, 1.6, 1.6)
        elif kind_ == "tick":
            ax.plot(lx + 0.8, ly, marker="v", ms=2.6, color=col, mew=0)
        elif kind_ == "diamond":
            ax.plot(lx + 0.8, ly, marker="D", ms=2.3, color=col, mew=0)
        elif kind_ == "bar":
            ax.add_patch(Rectangle((lx + 0.1, ly - 0.8), 1.4, 1.6, fc=col, ec="none"))
        elif kind_ == "line":
            ax.plot([lx - 0.4, lx + 2.0], [ly, ly], color=col, lw=1.5)
        elif kind_ == "box":
            ax.add_patch(Rectangle((lx, ly - 0.8), 1.6, 1.6, fc="none", ec=col, lw=0.9))
        t = label(ax, lx + 2.6, ly, txt, size=FS_S)
        bb = t.get_window_extent(renderer)
        lx += 2.6 + bb.width / fig.dpi * 25.4 + 3.2

    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{STEM}.png", dpi=dpi, facecolor="white")
    fig.savefig(out_dirs[0] / f"{STEM}.pdf", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dpi", type=int, default=600)
    ap.add_argument("--out", type=Path, nargs="*", default=OUT_DIRS)
    args = ap.parse_args()
    build(args.out, dpi=args.dpi)


if __name__ == "__main__":
    main()
