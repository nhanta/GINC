#!/usr/bin/env python3
"""Render MLM allele vocabulary & padding schematic for the paper (Pillow).

Designed for Bioinformatics double-column width (~178 mm): fonts sized so
body labels print near >= 8 pt. Dense prose (encoding rule; why a separate
pad token) belongs in the figure caption / Methods, not in the artwork.

Palette sampled from docs/paper/bionformatics_latex_paper/images/ginc_architecture.png.

Output (default):
  src/ginc/images/mlm_embedding_vocab_pad.png

Example:
  python mlm_embedding_vocab_pad.py
  python mlm_embedding_vocab_pad.py --out /tmp/mlm_embedding_vocab_pad.png
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

# Wide canvas: at 178 mm print width → ~508 dpi (sharp); large fonts for legibility.
W, H = 3600, 2260
MASK_FRAC = 0.90
_M2_SEED = 7

BG = (255, 255, 255)
INK = (16, 32, 40)
MUTED = (28, 44, 54)
CARD = (255, 255, 255)
LINE = (180, 195, 200)
SOFT = (245, 249, 252)
ACCENT = (0, 80, 112)
A0 = (21, 136, 193)
A1 = (227, 182, 49)
MASK = (0, 80, 112)
PAD = (96, 128, 96)
A0_BG = (225, 240, 248)
A1_BG = (252, 244, 214)
MASK_BG = (224, 236, 242)
PAD_BG = (230, 242, 230)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "src" / "ginc" / "images" / "mlm_embedding_vocab_pad.png"

_FONT_CANDIDATES = (
    Path("/usr/share/fonts/dejavu-sans-fonts"),
    Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/dejavu"),
    Path("/usr/share/fonts/truetype/dejavu"),
)


def _load_font(name: str, size: int):
    for root in _FONT_CANDIDATES:
        path = root / name
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def _round_rect(draw, xy, r, fill, outline=None, width=3):
    draw.rounded_rectangle(xy, radius=r, fill=fill, outline=outline, width=width)


def _text(draw, xy, text, font, fill=INK, anchor="lt"):
    draw.text(xy, text, font=font, fill=fill, anchor=anchor)


def _circle(draw, xy, r, fill):
    x, y = xy
    draw.ellipse([x - r, y - r, x + r, y + r], fill=fill)


def _token_chip(draw, x, y, w, h, tid, color, font, ink=(255, 255, 255)):
    _round_rect(draw, [x, y, x + w, y + h], 14, color, outline=(255, 255, 255), width=3)
    _text(draw, (x + w / 2, y + h / 2), str(tid), font, ink, "mm")


def _step_dot(draw, x, y, n, font):
    _circle(draw, (x, y), 22, ACCENT)
    _text(draw, (x, y), str(n), font, (255, 255, 255), "mm")



def _down_arrow(draw, x, y0, y1, color=ACCENT, width=10, head=24):
    tip = y1
    shaft_end = y1 - head
    if shaft_end > y0:
        draw.line([(x, y0), (x, shaft_end)], fill=color, width=width)
    draw.polygon(
        [(x, tip), (x - head, tip - head), (x + head, tip - head)],
        fill=color,
    )


def _bracket(draw, x0, x1, y, color, label, font):
    draw.line([(x0, y), (x1, y)], fill=color, width=5)
    draw.line([(x0, y - 12), (x0, y + 12)], fill=color, width=5)
    draw.line([(x1, y - 12), (x1, y + 12)], fill=color, width=5)
    _text(draw, ((x0 + x1) / 2, y + 28), label, font, color, "mm")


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


def _chip_density_corruption(alleles, mask_frac, rng):
    t_len = len(alleles)
    n_mask = max(1, int(round(float(mask_frac) * t_len)))
    n_mask = min(n_mask, t_len - 1) if t_len > 1 else t_len
    n_obs = max(1, t_len - n_mask) if t_len > 1 else 0
    input_ids = list(alleles)
    labels = [-1] * t_len
    obs = set(_m2_observe_positions(t_len, n_obs, rng)) if n_obs else set()
    for j in range(t_len):
        if j in obs:
            input_ids[j] = int(alleles[j])
        else:
            input_ids[j] = 2
            labels[j] = int(alleles[j])
    return input_ids, labels


def _mask_window_bar(draw, x, y, w, h, frac, font):
    _round_rect(draw, [x, y, x + w, y + h], 10, (235, 240, 244), LINE, 3)
    mask_w = max(4, int(w * frac))
    _round_rect(draw, [x, y, x + mask_w, y + h], 10, MASK, MASK, 2)
    pct = int(round(frac * 100))
    lab1 = f"{pct}% of L loci"
    _text(draw, (x + w + 44, y + h / 2), lab1, font, MUTED, "lm")
    bbox = draw.textbbox((0, 0), lab1, font=font)
    x2 = x + w + 44 + (bbox[2] - bbox[0]) + 36
    _text(draw, (x2, y + h / 2), "sparse observed alleles", font, MUTED, "lm")


def render(out_path: Path) -> Path:
    # Target ~8–11 pt at 178 mm: px ≈ pt * (3600/178) * (25.4/72)
    # 8 pt ≈ 57 px; 10 pt ≈ 71 px; 12 pt ≈ 85 px
    title_f = _load_font("DejaVuSans-Bold.ttf", 88)
    sub_f = _load_font("DejaVuSans.ttf", 48)
    h1 = _load_font("DejaVuSans-Bold.ttf", 58)
    h2 = _load_font("DejaVuSans-Bold.ttf", 50)
    body = _load_font("DejaVuSans.ttf", 46)
    label_f = _load_font("DejaVuSans.ttf", 42)
    badge_f = _load_font("DejaVuSans-Bold.ttf", 44)
    token_f = _load_font("DejaVuSans-Bold.ttf", 48)
    step_f = _load_font("DejaVuSans-Bold.ttf", 34)

    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    _text(draw, (W / 2, 48), "Allele tokens and chip-density masking", title_f, INK, "mm")
    _text(
        draw,
        (W / 2, 155),
        "Four encoder tokens; reference-panel pretraining, then chip fine-tuning.",
        sub_f,
        MUTED,
        "mm",
    )

    # ---- Top: four token cards ----
    _round_rect(draw, [60, 200, W - 60, 720], 28, SOFT, LINE, 3)

    tokens = [
        (0, "Biological token 0", "Reference allele", A0, A0_BG, False, (255, 255, 255)),
        (1, "Biological token 1", "Alternate allele", A1, A1_BG, False, INK),
        (2, "Mask token", "Locus to predict", MASK, MASK_BG, False, (255, 255, 255)),
        (3, "Pad token", "Length filler", PAD, PAD_BG, True, (255, 255, 255)),
    ]
    card_w, card_h = 820, 480
    gap = 40
    total = 4 * card_w + 3 * gap
    start_x = (W - total) // 2
    base_y = 230

    for i, (tid, name, desc, col, fill, is_pad, ink) in enumerate(tokens):
        x = start_x + i * (card_w + gap)
        y = base_y
        _round_rect(draw, [x, y, x + card_w, y + card_h], 22, fill, col, 5)
        _round_rect(draw, [x + 30, y + 30, x + 120, y + 110], 16, col)
        _text(draw, (x + 75, y + 70), str(tid), badge_f, ink, "mm")
        _text(draw, (x + 140, y + 70), name, h1, col if tid != 1 else (150, 110, 10), "lm")
        _text(draw, (x + 30, y + 145), desc, body, INK, "lt")
        footer = "Frozen zero vector" if is_pad else "Trainable embedding"
        _text(draw, (x + 30, y + 195), footer, label_f, MUTED, "lt")

        rng = random.Random(100 + i)
        bar_x0, bar_y0 = x + 50, y + 260
        nbar, bw = 12, 50
        for j in range(nbar):
            hh = 0 if is_pad else int(50 + rng.random() * 120)
            bx = bar_x0 + j * (bw + 10)
            draw.rectangle([bx, bar_y0, bx + bw, bar_y0 + 150], fill=(255, 255, 255))
            if is_pad:
                draw.rectangle(
                    [bx, bar_y0 + 140, bx + bw, bar_y0 + 150],
                    fill=(160, 180, 160),
                )
            else:
                bar_col = col if tid != 1 else (200, 150, 30)
                draw.rectangle([bx, bar_y0 + 150 - hh, bx + bw, bar_y0 + 150], fill=bar_col)

    # ---- Bottom panels (visual only; no prose boxes) ----
    panel_y0 = 780
    panel_y1 = 2090
    mid = W // 2
    _round_rect(draw, [60, panel_y0, mid - 20, panel_y1], 28, CARD, LINE, 3)
    _round_rect(draw, [mid + 20, panel_y0, W - 60, panel_y1], 28, CARD, LINE, 3)

    # LEFT: pretraining (chronological first)
    _text(draw, (90, 810), "Reference-panel pretraining", h1, INK, "lt")

    step_x_l = 120
    content_x_l = 160
    _step_dot(draw, step_x_l, 970, 1, step_f)
    _text(draw, (content_x_l, 970), "Fill the full window with pad token (ID 3)", h2, INK, "lm")
    cw, ch = 160, 100
    cw4 = 165
    sx4 = content_x_l
    for i in range(8):
        _token_chip(draw, sx4 + i * (cw4 + 14), 1020, cw4, ch, 3, PAD, token_f)

    arrow_x_l = sx4 + 4 * (cw4 + 14) - 7
    arrow_len_l = 56
    _down_arrow(draw, arrow_x_l, 1135, 1135 + arrow_len_l, color=ACCENT, width=12, head=24)
    _step_dot(draw, step_x_l, 1235, 2, step_f)
    _text(draw, (content_x_l, 1235), "Write biological alleles into the first L loci", h2, INK, "lm")
    ids5 = [0, 1, 0, 1, 1, 0, 3, 3]
    cols5 = [A0, A1, A0, A1, A1, A0, PAD, PAD]
    inks5 = [
        (255, 255, 255),
        INK,
        (255, 255, 255),
        INK,
        INK,
        (255, 255, 255),
        (255, 255, 255),
        (255, 255, 255),
    ]
    labs5 = ["allele"] * 6 + ["pad", "pad"]
    sy5 = 1285
    for i, (t, c, lab, ink) in enumerate(zip(ids5, cols5, labs5, inks5)):
        _token_chip(draw, sx4 + i * (cw4 + 14), sy5, cw4, ch, t, c, token_f, ink=ink)
        _text(
            draw,
            (sx4 + i * (cw4 + 14) + cw4 / 2, sy5 + ch + 30),
            lab,
            label_f,
            MUTED,
            "mm",
        )
    _bracket(
        draw,
        sx4 + 6 * (cw4 + 14),
        sx4 + 8 * (cw4 + 14) - 14,
        1470,
        PAD,
        "pad tail",
        label_f,
    )

    arrow2_y0 = 1512
    _down_arrow(draw, arrow_x_l, arrow2_y0, arrow2_y0 + arrow_len_l, color=ACCENT, width=12, head=24)
    step3_cy = arrow2_y0 + arrow_len_l + 42
    _step_dot(draw, step_x_l, step3_cy, 3, step_f)
    _text(draw, (content_x_l, step3_cy), "Chip-density mask", h2, INK, "lm")
    # Mask on L biological loci only (pad ID 3 unchanged). Schematic: two sparse observed
    # alleles (one 0, one 1) at the same columns as the true row; remainder MASK.
    truth_bio = [0, 1, 0, 1, 1, 0, 1, 0, 1, 0]
    _obs_demo = {1, 2}
    corr_bio = [
        int(truth_bio[j]) if j in _obs_demo else 2 for j in range(len(truth_bio))
    ]
    truth_win = truth_bio + [3, 3]
    corr_win = corr_bio + [3, 3]
    cw10, ch10, g10 = 118, 82, 10
    block_x3 = content_x_l
    bar_x3, bar_w3 = block_x3, 480
    sx10 = content_x_l
    bar_y3 = step3_cy + 46
    _mask_window_bar(draw, bar_x3, bar_y3, bar_w3, 40, MASK_FRAC, label_f)
    y_true = bar_y3 + 40 + 72
    y_corr = y_true + ch10 + 88
    cols_tid = {0: A0, 1: A1, 2: MASK, 3: PAD}
    inks_tid = {0: (255, 255, 255), 1: INK, 2: (255, 255, 255), 3: (255, 255, 255)}
    _text(draw, (block_x3, y_true - 26), "True alleles", label_f, MUTED, "lb")
    for i, t in enumerate(truth_win):
        _token_chip(
            draw, sx10 + i * (cw10 + g10), y_true, cw10, ch10, t, cols_tid[t], token_f, ink=inks_tid[t]
        )
    _text(draw, (block_x3, y_corr - 26), "After corruption", label_f, MUTED, "lb")
    for i, t in enumerate(corr_win):
        _token_chip(
            draw, sx10 + i * (cw10 + g10), y_corr, cw10, ch10, t, cols_tid[t], token_f, ink=inks_tid[t]
        )
    step3_bottom = y_corr + ch10 + 48

    # RIGHT: fine-tuning
    _text(draw, (mid + 50, 810), "Fine-tuning with chip genotypes", h1, INK, "lt")

    step_x_r = mid + 80
    content_x_r = mid + 120
    _step_dot(draw, step_x_r, 970, 1, step_f)
    _text(
        draw,
        (content_x_r, 970),
        "Start with mask token (ID 2) on every locus",
        h2,
        INK,
        "lm",
    )
    sx, sy = content_x_r, 1020
    for i in range(6):
        _token_chip(draw, sx + i * (cw + 18), sy, cw, ch, 2, MASK, token_f)
        _text(
            draw,
            (sx + i * (cw + 18) + cw / 2, sy + ch + 30),
            f"locus {i + 1}",
            label_f,
            MUTED,
            "mm",
        )

    # Internal arrows: same length for 1→2 and 2→3, in the gap below chip labels.
    arrow_len = 58
    step_gap = 40  # tip → next step-dot center
    label_row1 = sy + ch + 58  # clear of "locus …" descenders
    arrow_x = sx + 3 * (cw + 18) - 9  # mid of 6-chip strip
    arrow1_y1 = label_row1 + arrow_len
    _down_arrow(draw, arrow_x, label_row1, arrow1_y1, color=ACCENT, width=12, head=24)
    step2_y = arrow1_y1 + step_gap
    _step_dot(draw, step_x_r, step2_y, 2, step_f)
    _text(
        draw,
        (content_x_r, step2_y),
        "Typed chip sites become biological tokens (ID 0 or 1)",
        h2,
        INK,
        "lm",
    )
    ids2 = [0, 2, 1, 2, 1, 0]
    cols2 = [A0, MASK, A1, MASK, A1, A0]
    inks2 = [(255, 255, 255), (255, 255, 255), INK, (255, 255, 255), INK, (255, 255, 255)]
    labs2 = ["typed", "mask", "typed", "mask", "typed", "typed"]
    sy2 = step2_y + 50
    for i, (t, c, lab, ink) in enumerate(zip(ids2, cols2, labs2, inks2)):
        _token_chip(draw, sx + i * (cw + 18), sy2, cw, ch, t, c, token_f, ink=ink)
        _text(
            draw,
            (sx + i * (cw + 18) + cw / 2, sy2 + ch + 30),
            lab,
            label_f,
            MUTED,
            "mm",
        )

    label_row2 = sy2 + ch + 58
    arrow2_y1 = label_row2 + arrow_len
    _down_arrow(draw, arrow_x, label_row2, arrow2_y1, color=ACCENT, width=12, head=24)
    step3_y = arrow2_y1 + step_gap
    _step_dot(draw, step_x_r, step3_y, 3, step_f)
    _text(
        draw,
        (content_x_r, step3_y),
        "Shorter windows: pad trailing positions with ID 3",
        h2,
        INK,
        "lm",
    )
    ids3 = [0, 2, 1, 2, 1, 0, 3, 3, 3, 3]
    cols3 = [A0, MASK, A1, MASK, A1, A0, PAD, PAD, PAD, PAD]
    inks3 = [
        (255, 255, 255),
        (255, 255, 255),
        INK,
        (255, 255, 255),
        INK,
        (255, 255, 255),
        (255, 255, 255),
        (255, 255, 255),
        (255, 255, 255),
        (255, 255, 255),
    ]
    cw3, sy3 = 130, step3_y + 50
    x0 = content_x_r
    for i, (t, c, ink) in enumerate(zip(ids3, cols3, inks3)):
        _token_chip(draw, x0 + i * (cw3 + 12), sy3, cw3, 90, t, c, token_f, ink=ink)
    br_y = sy3 + 130
    _bracket(
        draw,
        x0,
        x0 + 6 * (cw3 + 12) - 12,
        br_y,
        ACCENT,
        "true window",
        label_f,
    )
    _bracket(
        draw,
        x0 + 6 * (cw3 + 12),
        x0 + 10 * (cw3 + 12) - 12,
        br_y,
        PAD,
        "pad (ignored)",
        label_f,
    )
    _text(
        draw,
        (content_x_r, br_y + 120),
        "Attention skips pad positions; pad embedding stays a zero vector.",
        body,
        MUTED,
        "lt",
    )

    # Legend
    legend: Sequence[Tuple[Tuple[int, int, int], Tuple[int, int, int], str]] = (
        (A0, (255, 255, 255), "ID 0 biological"),
        (A1, INK, "ID 1 biological"),
        (MASK, (255, 255, 255), "ID 2 mask"),
        (PAD, (255, 255, 255), "ID 3 pad"),
    )
    lx = 700
    ly = panel_y1 + 52
    leg_h = 48
    for i, (c, ink, lab) in enumerate(legend):
        x = lx + i * 520
        _round_rect(draw, [x, ly, x + 56, ly + leg_h], 8, c)
        _text(draw, (x + 72, ly + leg_h / 2), lab, body, INK, "lm")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Embed 300 dpi for Word/LaTeX tools that honor it
    img.save(out_path, "PNG", optimize=True, dpi=(300, 300))
    return out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output PNG path (default: {DEFAULT_OUT})",
    )
    args = p.parse_args(argv)
    path = render(args.out)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
