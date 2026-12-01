#!/usr/bin/env python3
"""Render MLM genotype mask schedules (Fig B) — visual-first, prose in caption.

Faithful to ``src/ginc/mlm_pretrain.py`` (M0/M1/M2).
Paper style: paper_figure_style.py / paper-figure-schematics.mdc.

Output (default): src/ginc/images/mlm_mask_schemes.png
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw

from paper_figure_style import (
    A0,
    A1,
    ACCENT,
    BG,
    CARD,
    GOLD,
    INK,
    LINE,
    MASK,
    MUTED,
    PAD,
    REPO_ROOT,
    SOFT,
    down_arrow,
    draw_token_row,
    load_font,
    pt_to_px,
    round_rect,
    text,
)

W, H = 3600, 3900
DEFAULT_OUT = REPO_ROOT / "src" / "ginc" / "images" / "mlm_mask_schemes.png"

T = 20
SEED = 7
CE_IGNORE = -100
TOK_MASK = 2

# Visual encodings for the 80/10/10 fates (among selected sites)
FATE_MASK = MASK
FATE_RAND = GOLD
FATE_KEEP = PAD


def _truth_alleles(t: int = T) -> List[int]:
    rng = random.Random(0)
    return [rng.randint(0, 1) for _ in range(t)]


def _span_mask_positions(t_len, n_mask, span_len, rng):
    span = max(2, min(int(span_len), int(t_len)))
    chosen, seen, guard = [], set(), 0
    while len(chosen) < n_mask and guard < t_len * 32:
        guard += 1
        start = rng.randrange(0, t_len)
        for j in range(start, min(start + span, t_len)):
            if j in seen:
                continue
            seen.add(j)
            chosen.append(j)
            if len(chosen) >= n_mask:
                break
    if len(chosen) < n_mask:
        rest = [i for i in range(t_len) if i not in seen]
        rng.shuffle(rest)
        chosen.extend(rest[: n_mask - len(chosen)])
    return chosen[:n_mask]


def _m2_observe_positions(t_len, n_obs, rng):
    n_obs = max(1, min(int(n_obs), int(t_len)))
    binsize, rem = divmod(t_len, n_obs)
    bins, idx = [], 0
    for i in range(n_obs):
        size = binsize + (1 if i < rem else 0)
        bins.append(list(range(idx, idx + size)))
        idx += size
    picks = []
    for b in bins:
        if b:
            picks.append(b[rng.randrange(0, len(b))])
    return picks


def apply_m0_mirror(alleles, mask_frac, replace_mask, replace_random, rng, span_len=0):
    t_len = len(alleles)
    n_mask = min(t_len, max(1, int(round(float(mask_frac) * t_len))))
    input_ids = list(alleles)
    labels = [CE_IGNORE] * t_len
    idx = (
        _span_mask_positions(t_len, n_mask, span_len, rng)
        if span_len >= 2
        else rng.sample(range(t_len), n_mask)
    )
    for j in idx:
        labels[j] = int(alleles[j])
        u = rng.random()
        if u < replace_mask:
            input_ids[j] = TOK_MASK
        elif u < replace_mask + replace_random:
            input_ids[j] = rng.randint(0, 1)
    return input_ids, labels


def apply_m2_mirror(alleles, mask_frac, rng):
    t_len = len(alleles)
    n_mask = max(1, int(round(float(mask_frac) * t_len)))
    n_mask = min(n_mask, t_len - 1) if t_len > 1 else t_len
    n_obs = max(1, t_len - n_mask) if t_len > 1 else 0
    input_ids = list(alleles)
    labels = [CE_IGNORE] * t_len
    obs = set(_m2_observe_positions(t_len, n_obs, rng)) if n_obs else set()
    for j in range(t_len):
        if j in obs:
            input_ids[j] = int(alleles[j])
        else:
            input_ids[j] = TOK_MASK
            labels[j] = int(alleles[j])
    return input_ids, labels


def _try_real_corruptions(truth):
    ginc = REPO_ROOT / "src" / "ginc"
    if str(ginc) not in sys.path:
        sys.path.insert(0, str(ginc))
    try:
        import numpy as np
        import torch
        from mlm_pretrain import apply_mlm_m0, apply_mlm_m2
    except Exception:
        return None
    alleles = torch.tensor([truth], dtype=torch.long)
    m0_in, m0_lab = apply_mlm_m0(
        alleles.clone(), 0.15, 0.80, 0.10, tok_mask=2,
        rng=np.random.default_rng(SEED), span_len=0,
    )
    m1_in, m1_lab = apply_mlm_m0(
        alleles.clone(), 0.15, 0.80, 0.10, tok_mask=2,
        rng=np.random.default_rng(SEED), span_len=8,
    )
    m2_in, m2_lab = apply_mlm_m2(
        alleles.clone(), 0.90, tok_mask=2, rng=np.random.default_rng(SEED)
    )
    return {
        "backend": "mlm_pretrain",
        "m0": (m0_in[0].tolist(), m0_lab[0].tolist()),
        "m1": (m1_in[0].tolist(), m1_lab[0].tolist()),
        "m2": (m2_in[0].tolist(), m2_lab[0].tolist()),
    }


def _mirror_corruptions(truth):
    return {
        "backend": "pure_python_mirror",
        "m0": apply_m0_mirror(truth, 0.15, 0.80, 0.10, random.Random(SEED), 0),
        "m1": apply_m0_mirror(truth, 0.15, 0.80, 0.10, random.Random(SEED), 8),
        "m2": apply_m2_mirror(truth, 0.90, random.Random(SEED)),
    }


def _special_for_bert(truth, corrupted, labels):
    special = {}
    for j, (t0, c, lab) in enumerate(zip(truth, corrupted, labels)):
        if lab == CE_IGNORE or c == TOK_MASK:
            continue
        special[j] = {"dashed": True, "border": PAD if c == t0 else GOLD}
    return special


def _loss_marks(draw, labels, x0, y, cell_w, gap):
    r = 9
    for j, lab in enumerate(labels):
        if lab == CE_IGNORE:
            continue
        cx = x0 + j * (cell_w + gap) + cell_w / 2
        draw.ellipse([cx - r, y - r, cx + r, y + r], fill=ACCENT)


def _frac_bar(draw, x, y, w, h, frac_selected, *, selected_parts=None, label_f=None):
    """Window bar: light = unselected; right/left block = selected (optionally split 80/10/10)."""
    round_rect(draw, [x, y, x + w, y + h], 10, (235, 240, 244), LINE, 2)
    sel_w = max(4, int(w * frac_selected))
    if selected_parts is None:
        # solid selected (M2-style: almost all masked)
        round_rect(draw, [x, y, x + sel_w, y + h], 10, MASK, MASK, 2)
    else:
        # selected_parts: list of (frac_within_selected, color)
        cx = x
        for pf, col in selected_parts:
            pw = max(3, int(sel_w * pf))
            if cx + pw > x + sel_w:
                pw = x + sel_w - cx
            if pw > 0:
                draw.rectangle([cx, y, cx + pw, y + h], fill=col)
            cx += pw
        # outline selected region
        draw.rectangle([x, y, x + sel_w, y + h], outline=ACCENT, width=3)
    if label_f is not None:
        pct = int(round(frac_selected * 100))
        text(draw, (x + w + 64, y + h / 2), f"{pct}% of window", label_f, MUTED, "lm")


def _mini_pie(draw, cx, cy, r, parts, fonts_small):
    """Simple annular legend pie via sequential arcs approximated by pieslice."""
    # parts: [(frac, color), ...] summing ~1
    start = -90.0
    for frac, col in parts:
        end = start + 360.0 * frac
        draw.pieslice([cx - r, cy - r, cx + r, cy + r], start, end, fill=col, outline=(255, 255, 255))
        start = end
    # hole
    draw.ellipse([cx - r * 0.45, cy - r * 0.45, cx + r * 0.45, cy + r * 0.45], fill=SOFT)


def _icon_label_row(draw, items, x, y, label_f, *, icon=36, gap_icon_text=18, gap_items=56):
    """Draw [square][label] groups with measured spacing so labels never collide."""
    cx = x
    for col, lab in items:
        round_rect(draw, [cx, y, cx + icon, y + icon], 6, col)
        text(draw, (cx + icon + gap_icon_text, y + icon / 2), lab, label_f, MUTED, "lm")
        bbox = draw.textbbox((0, 0), lab, font=label_f)
        tw = bbox[2] - bbox[0]
        cx += icon + gap_icon_text + tw + gap_items
    return cx


def _panel(
    draw,
    *,
    y0,
    y1,
    title,
    badge,
    badge_col,
    badge_ink,
    frac,
    show_801010,
    truth,
    corrupted,
    labels,
    special,
    fonts,
):
    h1, body, label_f, token_f = fonts
    round_rect(draw, [80, y0, W - 80, y1], 28, CARD, LINE, 3)

    # badge + title
    bbox = draw.textbbox((0, 0), badge, font=h1)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    bw, bh = tw + 56, th + 40
    round_rect(draw, [120, y0 + 40, 120 + bw, y0 + 40 + bh], 16, badge_col)
    text(draw, (120 + bw / 2, y0 + 40 + bh / 2), badge, h1, badge_ink, "mm")
    text(draw, (120 + bw + 28, y0 + 40 + bh / 2), title, h1, INK, "lm")

    # Single horizontal band: bar | "% of window" | pie | fate legend
    bar_y = y0 + 40 + bh + 55
    bar_x = 120
    bar_w = 1100
    if show_801010:
        parts = [(0.80, FATE_MASK), (0.10, FATE_RAND), (0.10, FATE_KEEP)]
        _frac_bar(
            draw, bar_x, bar_y, bar_w, 48, frac, selected_parts=parts, label_f=None
        )
        pct = int(round(frac * 100))
        pct_lab = f"{pct}% of window"
        pct_x = bar_x + bar_w + 56
        text(draw, (pct_x, bar_y + 24), pct_lab, label_f, MUTED, "lm")
        bbox = draw.textbbox((0, 0), pct_lab, font=label_f)
        pct_w = bbox[2] - bbox[0]
        pie_r = 44
        pie_cx = pct_x + pct_w + 70 + pie_r
        _mini_pie(draw, pie_cx, bar_y + 24, pie_r, parts, label_f)
        _icon_label_row(
            draw,
            (
                (FATE_MASK, "80% mask"),
                (FATE_RAND, "10% random"),
                (FATE_KEEP, "10% keep"),
            ),
            pie_cx + pie_r + 56,
            bar_y + 4,
            label_f,
            icon=36,
            gap_icon_text=22,
            gap_items=48,
        )
    else:
        _frac_bar(
            draw, bar_x, bar_y, bar_w, 48, frac, selected_parts=None, label_f=None
        )
        pct = int(round(frac * 100))
        pct_lab = f"{pct}% of window"
        pct_x = bar_x + bar_w + 56
        text(draw, (pct_x, bar_y + 24), pct_lab, label_f, MUTED, "lm")
        bbox = draw.textbbox((0, 0), pct_lab, font=label_f)
        note_x = pct_x + (bbox[2] - bbox[0]) + 64
        text(
            draw,
            (note_x, bar_y + 24),
            "No 80/10/10  ·  sparse observed alleles",
            label_f,
            MUTED,
            "lm",
        )

    # token rows
    cell_w, cell_h, gap = 145, 92, 12
    need = T * cell_w + (T - 1) * gap
    x0 = (W - need) / 2

    lab_y = bar_y + 115
    text(draw, (120, lab_y), "True alleles", label_f, MUTED, "lt")
    row1 = lab_y + 85
    draw_token_row(draw, truth, x0, row1, cell_w, cell_h, token_f, gap=gap)

    lab2 = row1 + cell_h + 85
    text(draw, (120, lab2), "After corruption", label_f, MUTED, "lt")
    row2 = lab2 + 85
    draw_token_row(
        draw, corrupted, x0, row2, cell_w, cell_h, token_f, gap=gap, special=special
    )
    # Keep dots + caption well inside the card (clear of border + inter-panel arrows).
    dots_y = row2 + cell_h + 40
    _loss_marks(draw, labels, x0, dots_y, cell_w, gap)
    caption_y = dots_y + 52
    text(draw, (W / 2, caption_y), "Dots mark masked loci", label_f, MUTED, "mt")


def render(out_path: Path) -> Path:
    title_f = load_font("DejaVuSans-Bold.ttf", pt_to_px(12.0, W))
    sub_f = load_font("DejaVuSans.ttf", pt_to_px(7.5, W))
    h1 = load_font("DejaVuSans-Bold.ttf", pt_to_px(9.0, W))
    body = load_font("DejaVuSans.ttf", pt_to_px(6.8, W))
    label_f = load_font("DejaVuSans.ttf", pt_to_px(6.6, W))
    token_f = load_font("DejaVuSans-Bold.ttf", pt_to_px(8.0, W))
    fonts = (h1, body, label_f, token_f)

    truth = _truth_alleles()
    ex = _try_real_corruptions(truth) or _mirror_corruptions(truth)
    m0_in, m0_lab = ex["m0"]
    m1_in, m1_lab = ex["m1"]
    m2_in, m2_lab = ex["m2"]

    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    text(draw, (W / 2, 55), "MLM genotype mask schedules", title_f, INK, "mm")
    text(
        draw,
        (W / 2, 175),
        f"Reference-panel pretraining  ·  window = {T} loci",
        sub_f,
        MUTED,
        "mm",
    )

    # Compact key (visual only) — bar on its own band, labels below
    round_rect(draw, [80, 240, W - 80, 460], 22, SOFT, LINE, 3)
    text(draw, (140, 280), "Bar = window", label_f, MUTED, "lt")
    _frac_bar(
        draw,
        480,
        265,
        900,
        44,
        0.15,
        selected_parts=[(0.80, FATE_MASK), (0.10, FATE_RAND), (0.10, FATE_KEEP)],
        label_f=None,
    )
    text(draw, (1450, 287), "colored block = selected loci", label_f, MUTED, "lt")
    text(draw, (2300, 287), "colors inside block = 80/10/10", label_f, MUTED, "lt")
    text(
        draw,
        (140, 370),
        "M2 bar is almost filled (90% masked); sparse alleles stay visible in the strip below.",
        label_f,
        MUTED,
        "lt",
    )

    # Content stack ≈ badge+bar+two token rows+dots+caption; keep ~50px inside card bottom.
    panel_h = 960
    gap_y = 150
    y = 510
    panels = [
        ("M0", "BERT-style site mask", A0, (255, 255, 255), 0.15, True, m0_in, m0_lab,
         _special_for_bert(truth, m0_in, m0_lab)),
        ("M1", "Contiguous span mask", GOLD, INK, 0.15, True, m1_in, m1_lab,
         _special_for_bert(truth, m1_in, m1_lab)),
        ("M2", "Chip-density mask", MASK, (255, 255, 255), 0.90, False, m2_in, m2_lab, {}),
    ]
    for i, (badge, title, col, ink, frac, show, corrupted, labels, special) in enumerate(panels):
        _panel(
            draw,
            y0=y,
            y1=y + panel_h,
            title=title,
            badge=badge,
            badge_col=col,
            badge_ink=ink,
            frac=frac,
            show_801010=show,
            truth=truth,
            corrupted=corrupted,
            labels=labels,
            special=special,
            fonts=fonts,
        )
        if i < len(panels) - 1:
            # Arrow fully in the gap band — never crosses panel borders or caption text.
            down_arrow(
                draw, W / 2, y + panel_h + 28, y + panel_h + gap_y - 28,
                color=ACCENT, width=16, head=34,
            )
        y += panel_h + gap_y

    # footer legend — clear of last panel bottom
    ly = H - 110
    _icon_label_row(
        draw,
        (
            (A0, "ID 0"),
            (A1, "ID 1"),
            (MASK, "ID 2 mask"),
            (GOLD, "random"),
            (PAD, "identity keep"),
            (ACCENT, "masked loci"),
        ),
        160,
        ly,
        label_f,
        icon=40,
        gap_icon_text=22,
        gap_items=64,
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, "PNG", optimize=True, dpi=(300, 300))
    print(f"corruption_backend={ex['backend']}", file=sys.stderr)
    return out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args(argv)
    print(render(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
