"""Random training views. Every sample depends only on the seed and its index, so runs can resume."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.utils.data import Dataset

from facadeseg_rt.data.manifest import Record
from facadeseg_rt.errors import DataError
from facadeseg_rt.images import Rgb, read_mask, read_rgb
from facadeseg_rt.taxonomy import IGNORE, Mask, Part, Soiling

Rng = np.random.Generator
Batch = tuple[Tensor, Tensor, Tensor]


@dataclass(frozen=True, slots=True)
class Source:
    """How often a dataset is drawn, and how far its photos may be zoomed (output px per stored px)."""

    name: str
    weight: float
    zoom: tuple[float, float]


def _matrix(rng: Rng, centre: tuple[float, float], zoom: float, size: int) -> NDArray[np.float64]:
    half = size / zoom / 2
    angle = np.deg2rad(rng.normal(0, 3))
    stretch = np.exp(rng.normal(0, 0.06))
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float64) * half * [stretch, 1 / stretch]
    corners += rng.uniform(-0.08, 0.08, (4, 2)) * 2 * half
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    source = corners @ turn.T + centre
    target = np.array([[0, 0], [size, 0], [size, size], [0, size]], np.float64)
    if rng.random() < 0.5:
        target[:, 0] = size - target[:, 0]
    return np.asarray(cv2.getPerspectiveTransform(source.astype(np.float32), target.astype(np.float32)))


def _shadow(rng: Rng, image: Rgb) -> Rgb:
    """A large straight-edged shadow, so that shade alone is not learned as dirt."""
    size = image.shape[0]
    angle = rng.uniform(0, 2 * np.pi)
    y, x = np.mgrid[:size, :size].astype(np.float32) / size - 0.5
    distance = x * np.cos(angle) + y * np.sin(angle) - rng.uniform(-0.3, 0.3)
    softness = rng.uniform(0.002, 0.05)
    shade = 1 - rng.uniform(0.2, 0.55) / (1 + np.exp(-np.clip(distance / softness, -30, 30)))
    return np.asarray(image * shade[..., None], np.uint8)


def photometric(rng: Rng, image: Rgb) -> Rgb:
    """Camera and light changes. Hue is left alone because a brown or green cast can look like dirt."""
    if rng.random() < 0.3:
        image = _shadow(rng, image)
    gain = np.exp(rng.normal(0, 0.18)) * np.exp(rng.normal(0, 0.03, 3))
    gamma, lift = np.exp(rng.normal(0, 0.15)), rng.normal(0, 6)
    ramp = np.arange(256)[:, None] / 255.0
    table = np.clip(255 * (ramp**gamma) * gain + lift, 0, 255).astype(np.uint8)
    image = np.asarray(cv2.LUT(image, table[:, None, :]), np.uint8)
    if rng.random() < 0.3:
        grey = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        keep = rng.uniform(0.5, 1.2)
        image = np.asarray(cv2.addWeighted(image, keep, grey, 1 - keep, 0), np.uint8)
    if rng.random() < 0.2:
        image = np.asarray(cv2.GaussianBlur(image, (0, 0), rng.uniform(0.4, 1.4)), np.uint8)
    if rng.random() < 0.1:
        length = int(rng.integers(3, 10))
        kernel = np.eye(length, dtype=np.float32) if rng.random() < 0.5 else np.ones((1, length), np.float32)
        image = np.asarray(cv2.filter2D(image, -1, kernel / kernel.sum()), np.uint8)
    if rng.random() < 0.2:
        noise = rng.normal(0, rng.uniform(2, 9), image.shape[:2]).astype(np.float32)[..., None]
        image = np.asarray(np.clip(image + noise, 0, 255), np.uint8)
    if rng.random() < 0.3:
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 90))])
        if ok:
            image = np.asarray(cv2.imdecode(data, cv2.IMREAD_COLOR), np.uint8)
    return image


_REDUCED = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4}
# Two views in a row come from the same photo, because decoding it takes longer than all other steps.
VIEWS_PER_PHOTO = 2
_recent_image = lru_cache(maxsize=2)(read_rgb)
_recent_mask = lru_cache(maxsize=2)(read_mask)


class TrainingViews(Dataset[Batch]):
    """Random crops drawn from several datasets at fixed proportions."""

    def __init__(
        self,
        records: Sequence[Record],
        sources: Sequence[Source],
        root: Path,
        *,
        size: int,
        length: int,
        seed: int,
        focus: float = 0.5,
    ) -> None:
        self.sources = list(sources)
        self.records = [[r for r in records if r.dataset == s.name and r.split == "train"] for s in sources]
        empty = [s.name for s, r in zip(sources, self.records, strict=True) if not r]
        if empty:
            raise DataError(f"no training images for {empty}")
        weights = np.array([s.weight for s in sources], np.float64)
        self.share = weights / weights.sum()
        self.root, self.size, self.length, self.seed, self.focus = root, size, length, seed, focus

    def __len__(self) -> int:
        return self.length

    def _mask(self, path: str | None, shape: tuple[int, int]) -> Mask:
        if path is None:
            return np.full(shape, IGNORE, np.uint8)
        return _recent_mask(self.root / path)

    def _centre(self, rng: Rng, record: Record, parts: Mask, soiling: Mask) -> tuple[float, float]:
        """Half of the views are centred on a scarce class, the others anywhere in the photo."""
        if rng.random() < self.focus:
            step = 8
            rare = (
                parts[::step, ::step] == Part.DOOR
                if record.parts
                else soiling[::step, ::step] == Soiling.SOILED
            )
            found = np.flatnonzero(rare)
            if len(found):
                y, x = divmod(int(rng.choice(found)), rare.shape[1])
                jitter = rng.uniform(-0.25, 0.25, 2) * self.size
                return x * step + jitter[0], y * step + jitter[1]
        return rng.uniform(0, record.width), rng.uniform(0, record.height)

    def __getitem__(self, index: int) -> Batch:
        cv2.setNumThreads(0)
        draw = np.random.default_rng((self.seed, index // VIEWS_PER_PHOTO))
        chosen = int(draw.choice(len(self.sources), p=self.share))
        source, pool = self.sources[chosen], self.records[chosen]
        record = pool[int(draw.integers(len(pool)))]
        rng = np.random.default_rng((self.seed, index, 1))
        shape = (record.height, record.width)
        parts, soiling = self._mask(record.parts, shape), self._mask(record.soiling, shape)
        zoom = float(np.exp(rng.uniform(np.log(source.zoom[0]), np.log(source.zoom[1]))))
        matrix = _matrix(rng, self._centre(rng, record, parts, soiling), zoom, self.size)
        # Decoding a JPEG at half or quarter size is cheaper and also avoids aliasing in small views.
        reduce = 4 if zoom <= 0.25 else 2 if zoom <= 0.5 else 1
        image = _recent_image(self.root / record.image, _REDUCED[reduce])
        scaled = matrix @ np.diag([record.width / image.shape[1], record.height / image.shape[0], 1.0])
        output = (self.size, self.size)
        view = np.asarray(cv2.warpPerspective(image, scaled, output, flags=cv2.INTER_LINEAR), np.uint8)
        masks = [
            cv2.warpPerspective(
                m, matrix, output, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=IGNORE
            )
            for m in (parts, soiling)
        ]
        view = photometric(rng, view)
        return torch.from_numpy(view).permute(2, 0, 1).contiguous(), *map(torch.from_numpy, masks)  # type: ignore[return-value]
