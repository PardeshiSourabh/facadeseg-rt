"""Sets photos side by side with plain titles."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from facadeseg_rt.images import Rgb

Colour = tuple[int, int, int]
INK, PAPER = (22, 25, 29), (255, 255, 255)
GAP = 8


def paint(image: Rgb, marks: Sequence[tuple[NDArray[np.bool_], Colour]]) -> Rgb:
    out = image.astype(np.float32)
    for mask, colour in marks:
        out[mask] = 0.45 * out[mask] + 0.55 * np.array(colour, np.float32)
    return out.astype(np.uint8)


def titled(image: Rgb, title: str, height: int, keys: Sequence[tuple[Colour, str]] = ()) -> Rgb:
    """The picture at the given height, with a title and colour keys in a strip underneath."""
    width, size = round(image.shape[1] * height / image.shape[0]), round(height / 18)
    sheet = Image.new("RGB", (width, height + 2 * size), PAPER)
    sheet.paste(Image.fromarray(image).resize((width, height), Image.Resampling.LANCZOS))
    draw, font, x = ImageDraw.Draw(sheet), ImageFont.load_default(size=size), 2.0
    middle, half = height + size, round(0.4 * size)
    if title:
        draw.text((x, middle), title, INK, font, "lm")
        x += draw.textlength(title, font) + size
    for colour, name in keys:
        draw.rectangle((x, middle - half, x + 2 * half, middle + half), colour)
        draw.text((x + 2.8 * half, middle), name, INK, font, "lm")
        x += 2.8 * half + draw.textlength(name, font) + 0.8 * size
    return np.asarray(sheet)


def beside(panels: Sequence[Rgb]) -> Rgb:
    gap = np.full((panels[0].shape[0], GAP, 3), PAPER, np.uint8)
    return np.hstack([p for panel in panels for p in (panel, gap)][:-1])


def stacked(rows: Sequence[Rgb]) -> Rgb:
    width = max(row.shape[1] for row in rows)
    return np.vstack(
        [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
    )
