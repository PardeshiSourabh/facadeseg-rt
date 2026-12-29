"""The public way to use the model from Python.

>>> from facadeseg_rt import FacadeSegmenter
>>> result = FacadeSegmenter().predict("building.jpg")
>>> result.report["summary"]["soiled_share"]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from facadeseg_rt.errors import InputError
from facadeseg_rt.images import Rgb
from facadeseg_rt.report import image_report, overlay
from facadeseg_rt.runtime import STRIDE, TILE, Device, Engine, ModelInfo, Prediction, shrink, working_size
from facadeseg_rt.weights import default_weights

MARGIN = 96
LARGEST_SIDE = 8192
# Phone panoramas and orthophotos are far beyond Pillow's default warning limit.
Image.MAX_IMAGE_PIXELS = 500_000_000


def open_image(path: Path) -> Rgb:
    """Read an image upright, whatever way the camera was held."""
    if not path.is_file():
        raise InputError(f"File not found: {path}")
    try:
        with Image.open(path) as raw:
            return np.asarray(ImageOps.exif_transpose(raw).convert("RGB"))
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise InputError(f"{path} is not a readable image: {error}") from error


def _starts(length: int, tile: int, step: int) -> list[int]:
    if length <= tile:
        return [0]
    return [*range(0, length - tile, step), length - tile]


def predict_tiled(engine: Engine, image: Rgb, tile: int = TILE, margin: int = MARGIN) -> Prediction:
    """Segment a large image piece by piece. Each piece keeps only its centre, so seams do not show."""
    height, width = image.shape[:2]
    if height <= tile and width <= tile:
        return engine.infer(image)
    out = Prediction(
        np.zeros((height, width), np.uint8),
        np.zeros((height, width), np.float32),
        np.zeros((height, width), np.float32),
    )
    tile_h, tile_w = min(tile, height), min(tile, width)
    step_h, step_w = max(STRIDE, tile_h - 2 * margin), max(STRIDE, tile_w - 2 * margin)
    for top in _starts(height, tile_h, step_h):
        for left in _starts(width, tile_w, step_w):
            piece = engine.infer(np.ascontiguousarray(image[top : top + tile_h, left : left + tile_w]))
            y0 = 0 if top == 0 else margin
            x0 = 0 if left == 0 else margin
            y1 = tile_h if top + tile_h == height else tile_h - margin
            x1 = tile_w if left + tile_w == width else tile_w - margin
            target = np.s_[top + y0 : top + y1, left + x0 : left + x1]
            for name in ("part", "confidence", "soiling"):
                getattr(out, name)[target] = getattr(piece, name)[y0:y1, x0:x1]
    return out


@dataclass(slots=True)
class FacadeResult:
    """Everything known about one image. Maps are at the resolution the model worked at."""

    image: Rgb
    maps: Prediction
    info: ModelInfo
    source: str = "image"
    _report: dict[str, Any] | None = field(default=None, repr=False)

    @property
    def report(self) -> dict[str, Any]:
        """The JSON report: totals and dirty regions in image pixels."""
        if self._report is None:
            height, width = self.image.shape[:2]
            self._report = image_report(self.source, self.maps, self.info, (height, width))
        return self._report

    def overlay(self) -> Rgb:
        return overlay(self.image, self.maps, self.info)


class FacadeSegmenter:
    """Loads a model once and segments any number of images."""

    def __init__(
        self, weights: str | Path | None = None, device: Device = "auto", offline: bool = False
    ) -> None:
        self.engine = Engine(Path(weights) if weights else default_weights(offline=offline), device)

    @property
    def info(self) -> ModelInfo:
        return self.engine.info

    def predict(self, image: str | Path | Rgb, side: int | None = None) -> FacadeResult:
        """Segment a file or an RGB array. ``side`` is the working size of the long edge in pixels."""
        source = "image" if isinstance(image, np.ndarray) else Path(image).name
        pixels = image if isinstance(image, np.ndarray) else open_image(Path(image))
        if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.dtype != np.uint8:
            raise InputError("Expected an RGB image as a uint8 array of shape (height, width, 3).")
        height, width = working_size(
            pixels.shape[0], pixels.shape[1], min(side or self.info.side, LARGEST_SIDE)
        )
        maps = predict_tiled(self.engine, shrink(pixels, height, width))
        return FacadeResult(pixels, maps, self.info, source)
