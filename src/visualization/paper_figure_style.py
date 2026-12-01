"""Shared style for GINC OUP Methods schematics (Pillow).

Palette sampled from
docs/paper/bionformatics_latex_paper/images/ginc_architecture.png.
See .cursor/rules/paper-figure-schematics.mdc.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Sequence, Tuple

from PIL import ImageDraw, ImageFont

# Double-column target width (mm) for pt estimates
PRINT_WIDTH_MM = 178.0

BG = (255, 255, 255)
INK = (16, 32, 40)
# Secondary labels: dark grey near INK for print at double-column width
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
MINT = (175, 217, 170)
GOLD = (224, 176, 48)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _matplotlib_ttf_dir() -> Optional[Path]:
    """DejaVu shipped with matplotlib (reliable on Windows when mpl is installed)."""
    try:
        import matplotlib

        p = Path(matplotlib.__file__).resolve().parent / "mpl-data" / "fonts" / "ttf"
        return p if p.is_dir() else None
    except Exception:
        return None


def _font_candidate_roots() -> Tuple[Path, ...]:
    roots = [
        Path(__file__).resolve().parent / "fonts",  # optional vendored faces
        _matplotlib_ttf_dir(),
        Path("/usr/share/fonts/dejavu-sans-fonts"),
        Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/dejavu"),
        Path("/usr/share/fonts/truetype/dejavu"),
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
    ]
    return tuple(p for p in roots if p is not None)

# Map requested DejaVu faces → Windows core fonts when DejaVu is unavailable.
_WINDOWS_FONT_FALLBACK = {
    "DejaVuSans.ttf": "arial.ttf",
    "DejaVuSans-Bold.ttf": "arialbd.ttf",
    "DejaVuSans-Oblique.ttf": "ariali.ttf",
    "DejaVuSans-BoldOblique.ttf": "arialbi.ttf",
}


def load_font(name: str, size: int):
    """Load a scalable TrueType face at ``size`` px.

    Pillow's ``load_default()`` ignores size (tiny embedded face). Always prefer
    a real TTF so Methods schematics stay readable when scaled to page height.
    """
    size = max(1, int(size))
    for root in _font_candidate_roots():
        path = Path(root) / name
        if path.exists():
            return ImageFont.truetype(str(path), size)
    win = Path(r"C:\Windows\Fonts")
    for alt in (
        _WINDOWS_FONT_FALLBACK.get(name),
        "arialbd.ttf" if "Bold" in name else "arial.ttf",
        "arial.ttf",
    ):
        if not alt:
            continue
        path = win / alt
        if path.exists():
            return ImageFont.truetype(str(path), size)
    # Last resort: still pass size (Pillow ≥10 default is FreeType but tiny).
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def pt_to_px(pt: float, canvas_w: int, print_mm: float = PRINT_WIDTH_MM) -> int:
    """Pixel font size so ``pt`` prints at ``print_mm`` figure width."""
    return max(1, int(round(pt * (canvas_w / print_mm) * (25.4 / 72.0))))


def round_rect(draw, xy, r, fill, outline=None, width: int = 3) -> None:
    draw.rounded_rectangle(xy, radius=r, fill=fill, outline=outline, width=width)


def text(draw, xy, s: str, font, fill=INK, anchor: str = "lt") -> None:
    draw.text(xy, s, font=font, fill=fill, anchor=anchor)


def circle(draw, xy, r, fill) -> None:
    x, y = xy
    draw.ellipse([x - r, y - r, x + r, y + r], fill=fill)


def token_color(tid: int) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    """Return (fill, ink) for token ID 0/1/2/3.

    Allele 0/1 both use saturated fills + high-contrast ink so chips match in weight.
    """
    if tid == 0:
        return A0, (255, 255, 255)
    if tid == 1:
        return A1, INK
    if tid == 2:
        return MASK, (255, 255, 255)
    return PAD, (255, 255, 255)


def draw_token_chip(
    draw,
    x: float,
    y: float,
    w: float,
    h: float,
    tid: int,
    font,
    *,
    dashed: bool = False,
    border: Optional[Tuple[int, int, int]] = None,
    border_w: int = 3,
) -> None:
    fill, ink = token_color(int(tid))
    # Corner radius scales with chip size so the fill still covers the digit
    rad = max(8, min(14, int(min(w, h) * 0.22)))
    # Same edge weight for 0 and 1 so blue tiles do not read as hollow outlines
    edge = tuple(max(0, min(255, int(c * 0.55))) for c in fill)
    round_rect(draw, [x, y, x + w, y + h], rad, fill, outline=edge, width=3)
    if dashed or border is not None:
        col = border or GOLD
        # simple dashed outline via short segments
        x0, y0, x1, y1 = x, y, x + w, y + h
        step = 14
        for side in (
            [(x0 + i, y0, min(x0 + i + 8, x1), y0) for i in range(0, int(w), step)],
            [(x0 + i, y1, min(x0 + i + 8, x1), y1) for i in range(0, int(h), step)],
            [(x0, y0 + i, x0, min(y0 + i + 8, y1)) for i in range(0, int(h), step)],
            [(x1, y0 + i, x1, min(y0 + i + 8, y1)) for i in range(0, int(h), step)],
        ):
            for a, b, c, d in side:
                draw.line([(a, b), (c, d)], fill=col, width=border_w)
    # Same Bold face; allele 0 uses a slightly larger glyph (rounder counters) so
    # white-on-blue matches black-on-yellow visual weight.
    dig_scale = 0.74 if int(tid) == 0 else 0.68
    try:
        dig_f = load_font("DejaVuSans-Bold.ttf", max(26, int(min(w, h) * dig_scale)))
    except Exception:
        dig_f = font
    cx, cy = x + w / 2, y + h / 2
    digit = str(int(tid))
    # Allele 0: white digit + dark outline so stroke weight matches black-on-yellow 1
    if ink[0] > 200:
        outline = (8, 28, 40)
        for dx, dy in (
            (-3, 0), (3, 0), (0, -3), (0, 3),
            (-2, -2), (2, -2), (-2, 2), (2, 2),
            (-3, -1), (3, -1), (-3, 1), (3, 1),
            (-1, -3), (1, -3), (-1, 3), (1, 3),
            (-2, 0), (2, 0), (0, -2), (0, 2),
            (-1, 0), (1, 0), (0, -1), (0, 1),
        ):
            text(draw, (cx + dx, cy + dy), digit, dig_f, outline, "mm")
    text(draw, (cx, cy), digit, dig_f, ink, "mm")


def draw_token_row(
    draw,
    ids: Sequence[int],
    x0: float,
    y: float,
    cell_w: float,
    cell_h: float,
    font,
    *,
    gap: float = 10,
    special: Optional[dict] = None,
) -> None:
    """Draw a horizontal row of token chips. ``special[j]`` may set dashed/border."""
    special = special or {}
    for i, tid in enumerate(ids):
        opts = special.get(i, {})
        draw_token_chip(
            draw,
            x0 + i * (cell_w + gap),
            y,
            cell_w,
            cell_h,
            int(tid),
            font,
            dashed=bool(opts.get("dashed")),
            border=opts.get("border"),
        )


def down_arrow(
    draw,
    x: float,
    y0: float,
    y1: float,
    *,
    color: Tuple[int, int, int] = ACCENT,
    width: int = 8,
    head: int = 22,
) -> None:
    """Thick downward chevron arrow from y0 to y1 (shaft ends above the head)."""
    tip = y1
    shaft_end = y1 - head
    if shaft_end > y0:
        draw.line([(x, y0), (x, shaft_end)], fill=color, width=width)
    draw.polygon(
        [(x, tip), (x - head, tip - head), (x + head, tip - head)],
        fill=color,
    )
