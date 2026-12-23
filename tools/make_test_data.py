"""Draws a test facade and writes a small model that knows its colours. For automated checks only.

Run: python tools/make_test_data.py FOLDER. It writes model.onnx, photo.jpg and overlapping views in flight/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import Tensor, nn

from facadeseg_rt.export import export
from facadeseg_rt.images import Rgb, write_rgb
from facadeseg_rt.model import Logits
from facadeseg_rt.runtime import ModelInfo

SKY, WALL, STAIN, WINDOW, DOOR = (120, 170, 235), (205, 200, 185), (110, 85, 50), (40, 55, 80), (60, 120, 60)


class ColourRule(nn.Module):
    """Knows each surface by its colour, and is unsure where dirt fades out. Windows look dirty to it."""

    def forward(self, image: Tensor) -> Logits:
        def like(colour: tuple[int, int, int]) -> Tensor:
            return -((image - torch.tensor(colour, dtype=torch.float32).view(1, 3, 1, 1)) ** 2).sum(1)

        nothing = torch.full_like(image[:, 0], -1e6)
        parts = [like(SKY), torch.maximum(like(WALL), like(STAIN)), like(WINDOW), like(DOOR), nothing]
        return Logits(torch.stack(parts, 1) / 400, torch.stack([like(WALL), like(STAIN)], 1) / 20_000)


def draw_facade(width: int = 2000, height: int = 608) -> Rgb:
    rng = np.random.default_rng(3)
    image = np.full((height, width, 3), WALL, np.uint8)
    for _ in range(2500):  # speckles, so that overlapping views can be matched
        x, y, size = int(rng.integers(width)), int(rng.integers(height)), int(rng.integers(3, 12))
        shade = tuple(int(c + rng.integers(-22, 22)) for c in WALL)
        cv2.rectangle(image, (x, y), (x + size, y + size), shade, -1)
    stains = np.zeros((height, width), np.float32)
    for x, y, wide, high in (
        (330, 180, 90, 60),
        (900, 400, 50, 110),
        (1500, 250, 130, 40),
        (1210, 520, 30, 30),
    ):
        cv2.ellipse(stains, (x, y), (wide, high), 0, 0, 360, 1.0, -1)
    faded = cv2.GaussianBlur(stains, (0, 0), 18)[..., None]
    image = np.asarray(image * (1 - faded) + np.array(STAIN) * faded, np.uint8)
    for x in range(60, width - 120, 260):
        cv2.rectangle(image, (x, 120), (x + 110, 260), WINDOW, -1)
        cv2.rectangle(image, (x, 350), (x + 110, 490), WINDOW, -1)
    cv2.rectangle(image, (700, 440), (790, height), DOOR, -1)
    image[:70] = SKY
    return image


def main() -> None:
    out = Path(sys.argv[1])
    info = ModelInfo("0.0.0-test", "releasable", "CC BY 4.0", (), 0.6, 0.4, 0.5, side=800)
    export(ColourRule(), info, out / "model.onnx")
    facade = draw_facade()
    for number, left in enumerate(range(0, facade.shape[1] - 799, 240)):
        write_rgb(out / "flight" / f"{number:02}.jpg", facade[:, left : left + 800])
    write_rgb(out / "photo.jpg", facade[:, 240:1040])


if __name__ == "__main__":
    main()
