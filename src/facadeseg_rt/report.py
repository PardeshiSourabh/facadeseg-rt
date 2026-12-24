"""Turns pixel maps into a list of places to clean, in the order they matter."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from .runtime import ModelInfo, Prediction
from .taxonomy import ASSESSED_PARTS, FACADE_PARTS, PART_COLOURS, SOILED_COLOUR, UNSURE_COLOUR, Part

SCHEMA_VERSION = "1.0"
SMALLEST_REGION = 0.0002  # of the facade; anything smaller is counted in the totals but not listed


@dataclass(frozen=True, slots=True)
class Region:
    """One connected dirty area on one kind of surface."""

    rank: int
    part: str
    box: tuple[int, int, int, int]  # left, top, width, height in image pixels
    area_px: int
    share_of_facade: float
    soiling: float  # mean probability of dirt inside the region
    priority: float


@dataclass(frozen=True, slots=True)
class Summary:
    """Shares between 0 and 1. Dirt is given as a share of the surface that was judged for dirt."""

    facade_share: float
    assessed_share: float
    soiled_share: float
    unsure_share: float
    by_part: dict[str, dict[str, float | None]]


@dataclass(frozen=True, slots=True)
class States:
    """Which facade pixels are dirty, and which the model will not decide on."""

    facade: NDArray[np.bool_]
    assessed: NDArray[np.bool_]
    soiled: NDArray[np.bool_]
    unsure: NDArray[np.bool_]


def states(output: Prediction, info: ModelInfo) -> States:
    """Dirt between the two thresholds, or on a surface the model is unsure of, is flagged for a person."""
    assessed = np.isin(output.part, ASSESSED_PARTS)
    sure = output.confidence >= info.min_confidence
    soiled = assessed & sure & (output.soiling >= info.soiled_above)
    unsure = assessed & (output.soiling >= info.clean_below) & ~soiled
    return States(output.facade, assessed, soiled, unsure)


def summarise(output: Prediction, found: States) -> Summary:
    facade, assessed = max(int(found.facade.sum()), 1), max(int(found.assessed.sum()), 1)
    by_part: dict[str, dict[str, float | None]] = {}
    for part in FACADE_PARTS:
        area = output.part == part
        pixels = int(area.sum())
        if pixels:
            judged = part in ASSESSED_PARTS
            by_part[part.name.lower()] = {
                "share_of_facade": round(pixels / facade, 4),
                "soiled_share": round(int((found.soiled & area).sum()) / pixels, 4) if judged else None,
                "unsure_share": round(int((found.unsure & area).sum()) / pixels, 4) if judged else None,
            }
    return Summary(
        facade_share=round(int(found.facade.sum()) / found.facade.size, 4),
        assessed_share=round(int(found.assessed.sum()) / facade, 4),
        soiled_share=round(int(found.soiled.sum()) / assessed, 4),
        unsure_share=round(int(found.unsure.sum()) / assessed, 4),
        by_part=by_part,
    )


def regions(output: Prediction, found: States, limit: int = 200) -> list[Region]:
    """Dirty areas, largest and most certain first."""
    facade = max(int(found.facade.sum()), 1)
    listed: list[tuple[float, Part, NDArray[np.int32], float]] = []
    for part in ASSESSED_PARTS:
        area = (found.soiled & (output.part == part)).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(area, connectivity=8)
        if count < 2:
            continue
        sums = np.bincount(labels.ravel(), weights=output.soiling.ravel(), minlength=count)
        for i in range(1, count):
            pixels = int(stats[i, cv2.CC_STAT_AREA])
            if pixels >= max(4, SMALLEST_REGION * facade):
                mean = float(sums[i] / pixels)
                listed.append((mean * pixels / facade, part, stats[i], mean))
    listed.sort(key=lambda entry: -entry[0])
    return [
        Region(
            rank=rank,
            part=part.name.lower(),
            box=(int(s[0]), int(s[1]), int(s[2]), int(s[3])),
            area_px=int(s[4]),
            share_of_facade=round(int(s[4]) / facade, 5),
            soiling=round(mean, 3),
            priority=round(priority, 5),
        )
        for rank, (priority, part, s, mean) in enumerate(listed[:limit], 1)
    ]


def _scaled(region: Region, across: float, down: float) -> Region:
    left, top, width, height = region.box
    right, bottom = math.ceil((left + width) * across), math.ceil((top + height) * down)
    left, top = math.floor(left * across), math.floor(top * down)
    area = math.floor(region.area_px * across * down + 0.5)
    return replace(region, box=(left, top, right - left, bottom - top), area_px=max(area, 1))


def about(info: ModelInfo) -> dict[str, Any]:
    """The part of every report that says which model made it and how it decided."""
    return {
        "model": {"version": info.version, "track": info.track, "licence": info.licence},
        "thresholds": {
            "soiled_above": info.soiled_above,
            "clean_below": info.clean_below,
            "min_confidence": info.min_confidence,
        },
    }


def image_report(
    name: str, output: Prediction, info: ModelInfo, size: tuple[int, int] | None = None
) -> dict[str, Any]:
    """Places are given in pixels of the photo, whose height and width are ``size``."""
    found = states(output, info)
    rows, columns = output.part.shape
    height, width = size or (rows, columns)
    return {
        "schema_version": SCHEMA_VERSION,
        "source": name,
        "width": width,
        "height": height,
        **about(info),
        "summary": asdict(summarise(output, found)),
        "regions": [asdict(_scaled(r, width / columns, height / rows)) for r in regions(output, found)],
    }


def overlay(image: NDArray[np.uint8], output: Prediction, info: ModelInfo) -> NDArray[np.uint8]:
    """The photo with part outlines, dirt in red and undecided areas in amber."""
    height, width = image.shape[:2]
    found = states(output, info)
    small = output.part.shape
    tint = np.zeros((*small, 3), np.uint8)
    strength = np.zeros(small, np.uint8)
    tint[found.unsure], strength[found.unsure] = UNSURE_COLOUR, 110
    tint[found.soiled], strength[found.soiled] = SOILED_COLOUR, 150
    kernel = np.ones((3, 3), np.uint8)
    for part in (Part.WINDOW, Part.DOOR):
        edge = cv2.morphologyEx((output.part == part).astype(np.uint8), cv2.MORPH_GRADIENT, kernel) > 0
        tint[edge], strength[edge] = PART_COLOURS[part], 210
    size = (width, height)
    if small != (height, width):
        tint = np.asarray(cv2.resize(tint, size, interpolation=cv2.INTER_NEAREST), np.uint8)
        strength = np.asarray(cv2.resize(strength, size, interpolation=cv2.INTER_LINEAR), np.uint8)
    weight = cv2.merge([strength, strength, strength])
    painted = cv2.multiply(tint, weight, scale=1 / 255)
    kept = cv2.multiply(image, cv2.bitwise_not(weight), scale=1 / 255)
    return np.asarray(cv2.add(painted, kept), np.uint8)
