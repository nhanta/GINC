#!/usr/bin/env python3
"""Stage~A chip-density MLM mask (M2 only) — paper figure.

Faithful to ``apply_mlm_m2`` in ``src/ginc/mlm_pretrain.py``.
Output (default): src/ginc/images/mlm_mask_chip_density.png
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
    INK,
    LINE,
    MASK,
    MUTED,
    REPO_ROOT,
    draw_token_row,
    load_font,
    pt_to_px,
    round_rect,
    text,
)

W = 3600
DEFAULT_OUT = REPO_ROOT / "src" / "ginc" / "images" / "mlm_mask_chip_density.png"

T = 20
SEED = 7
CE_IGNORE = -100
TOK_MASK = 2
MASK_FRAC = 0.90
WHITE = (255, 255, 255)


def _truth_alleles(t: int = T) -> List[int]:
    rng = random.Random(0)
    return [rng.randint(0, 1) for _ in range(t)]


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


def _try_m2_corruption(truth):
    ginc = REPO_ROOT / "src" / "ginc"
    if str(ginc) not in sys.path:
        sys.path.insert(0, str(ginc))
    try:
        import numpy as np
        import torch
        from mlm_pretrain import apply_mlm_m2
    except Exception:
        return None
    alleles = torch.tensor([truth], dtype=torch.long)
    inp, lab = apply_mlm_m2(
        alleles.clone(), MASK_FRAC, tok_mask=TOK_MASK, rng=np.random.default_rng(SEED)
    )
    return ("mlm_pretrain", inp[0].tolist(), lab[0].tolist())


def _frac_bar(
    draw, x, y, w, h, frac_masked, label_f
) -> Tuple[int, int]:
    """Draw bar; return (right_edge, vertical_center) for optional label placement."""
    round_rect(draw, [x, y, x + w, y + h], 10, (235, 240, 244), LINE, 2)
    mask_w = max(4, int(w * frac_masked))
    round_rect(draw, [x, y, x + mask_w, y + h], 10, MASK, MASK, 2)
    pct = int(round(frac_masked * 100))
    lab = f"{pct}% masked"
    text(draw, (x + w + 48, y + h / 2), lab, label_f, MUTED, "lm")
    bbox = draw.textbbox((0, 0), lab, font=label_f)
    right = x + w + 48 + (bbox[2] - bbox[0])
    return right, int(y + h / 2)


def _loss_marks(draw, labels, x0, y, cell_w, gap):
    r = 9
    for j, lab in enumerate(labels):
        if lab == CE_IGNORE:
            continue
        cx = x0 + j * (cell_w + gap) + cell_w / 2
        draw.ellipse([cx - r, y - r, cx + r, y + r], fill=ACCENT)


def _wrap_lines(draw, s: str, font, max_w: int) -> List[str]:
    words = s.split()
    lines: List[str] = []
    cur: List[str] = []
    for w in words:
        trial = " ".join(cur + [w])
        bbox = draw.textbbox((0, 0), trial, font=font)
        if bbox[2] - bbox[0] <= max_w:
            cur.append(w)
        else:
            if cur:
                lines.append(" ".join(cur))
            cur = [w]
    if cur:
        lines.append(" ".join(cur))
    return lines


def _draw_wrapped_center(draw, x, y0, s, font, fill, max_w: int, line_gap: int) -> int:
    lines = _wrap_lines(draw, s, font, max_w)
    y = y0
    for line in lines:
        text(draw, (x, y), line, font, fill, "mm")
        bbox = draw.textbbox((0, 0), line, font=font)
        y += (bbox[3] - bbox[1]) + line_gap
    return y


def _icon_label_row(draw, items, x, y, label_f, *, icon=36, gap_icon_text=18, gap_items=56):
    cx = x
    for col, lab in items:
        round_rect(draw, [cx, y, cx + icon, y + icon], 6, col)
        text(draw, (cx + icon + gap_icon_text, y + icon / 2), lab, label_f, MUTED, "lm")
        bbox = draw.textbbox((0, 0), lab, font=label_f)
        tw = bbox[2] - bbox[0]
        cx += icon + gap_icon_text + tw + gap_items


def render(out_path: Path) -> Path:
    title_f = load_font("DejaVuSans-Bold.ttf", pt_to_px(12.0, W))
    sub_f = load_font("DejaVuSans.ttf", pt_to_px(7.2, W))
    h1 = load_font("DejaVuSans-Bold.ttf", pt_to_px(9.0, W))
    label_f = load_font("DejaVuSans.ttf", pt_to_px(6.6, W))
    token_f = load_font("DejaVuSans-Bold.ttf", pt_to_px(8.0, W))

    truth = _truth_alleles()
    backend = "mirror"
    corrupted, labels = apply_m2_mirror(truth, MASK_FRAC, random.Random(SEED))
    real = _try_m2_corruption(truth)
    if real is not None:
        backend, corrupted, labels = real[0], real[1], real[2]

    margin_x = 100
    subtitle = (
        "Sparse observed alleles on the reference panel; other loci are MASK, as on a typed chip with gaps."
    )

    badge_txt = "Stage A"
    _measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    bbox = _measure.textbbox((0, 0), badge_txt, font=h1)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    bw, bh = tw + 56, th + 40

    cell_w, cell_h, gap = 145, 92, 12
    need = T * cell_w + (T - 1) * gap
    x0 = (W - need) / 2

    y0 = 188
    badge_y = y0 + 28
    bar_y = badge_y + bh + 36
    lab_y = bar_y + 44 + 52
    row1 = lab_y + 58
    lab2 = row1 + cell_h + 52
    row2 = lab2 + 58
    dots_y = row2 + cell_h + 28
    cap_y = dots_y + 38
    ly = cap_y + 36
    y1 = ly + 52
    crop_h = y1 + 40

    img = Image.new("RGB", (W, crop_h), BG)
    draw = ImageDraw.Draw(img)

    text(draw, (W / 2, 48), "Chip-density MLM mask", title_f, INK, "mm")
    text(draw, (W / 2, 118), subtitle, sub_f, MUTED, "mm")

    round_rect(draw, [margin_x, y0, W - margin_x, y1], 28, CARD, LINE, 3)

    round_rect(draw, [margin_x + 40, badge_y, margin_x + 40 + bw, badge_y + bh], 16, MASK, MASK, 2)
    text(draw, (margin_x + 40 + bw / 2, badge_y + bh / 2), badge_txt, h1, WHITE, "mm")
    text(
        draw,
        (margin_x + 40 + bw + 32, badge_y + bh / 2),
        "Chip-density corruption",
        h1,
        INK,
        "lm",
    )

    bar_x = margin_x + 40
    bar_w = min(1000, W - 2 * margin_x - 320)
    _frac_bar(draw, bar_x, bar_y, bar_w, 44, MASK_FRAC, label_f)

    text(draw, (margin_x + 40, lab_y), "True alleles", label_f, MUTED, "lt")
    draw_token_row(draw, truth, x0, row1, cell_w, cell_h, token_f, gap=gap)

    text(draw, (margin_x + 40, lab2), "Encoder input after corruption", label_f, MUTED, "lt")
    draw_token_row(draw, corrupted, x0, row2, cell_w, cell_h, token_f, gap=gap)

    _loss_marks(draw, labels, x0, dots_y, cell_w, gap)
    text(draw, (W / 2, cap_y), "Dots mark loci with MLM cross-entropy labels", label_f, MUTED, "mt")

    _icon_label_row(
        draw,
        ((A0, "ID 0 ref"), (A1, "ID 1 alt"), (MASK, "ID 2 MASK"), (ACCENT, "CE label")),
        margin_x + 40,
        ly,
        label_f,
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, "PNG", optimize=True, dpi=(300, 300))
    print(f"corruption_backend={backend}", file=sys.stderr)
    return out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args(argv)
    print(render(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
