"""Stitches overlapping views of one facade into a single map of parts and soiling."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from functools import partial

import cv2
import numpy as np
from numpy.typing import NDArray

from .images import Rgb
from .runtime import Prediction
from .taxonomy import FACADE_PARTS, Mask, Part

Matrix = NDArray[np.float64]
LARGEST_MAP = 20_000_000  # pixels, which bounds the memory used at about 0.8 GB
# What is summed for every map pixel: colour, dirt score, weight, then one vote per class.
COLOUR, DIRT, WEIGHT, VOTES = slice(0, 3), 3, 4, slice(5, 5 + len(Part))
UNSEEN = 235  # light grey where no view reached
ROOM = 256  # spare pixels added on a side that has to grow, so that it does not grow for every view


@dataclass(slots=True)
class View:
    """One frame or photo, its labels at the same size, and where it was taken from."""

    name: str
    image: Rgb
    maps: Prediction
    seconds: float | None = None


@dataclass(slots=True)
class FacadeMap:
    """``outlines`` holds the four corners of every view that was placed, in map pixels."""

    image: Rgb
    maps: Prediction
    outlines: dict[str, list[list[float]]]
    skipped: list[str]


def _features(image: Rgb) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    points, descriptors = cv2.SIFT.create(3000).detectAndCompute(
        cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), None
    )
    if descriptors is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    return np.array([p.pt for p in points], np.float32), np.asarray(descriptors, np.float32)


def _align(new: tuple[NDArray[np.float32], ...], old: tuple[NDArray[np.float32], ...]) -> Matrix | None:
    """Homography from the new view to an old one. A facade is flat, so one transform fits all of it."""
    if min(len(new[0]), len(old[0])) < 20:
        return None
    pairs = cv2.BFMatcher().knnMatch(new[1], old[1], k=2)
    good = [m[0] for m in pairs if len(m) == 2 and m[0].distance < 0.7 * m[1].distance]
    if len(good) < 20:
        return None
    source, target = new[0][[m.queryIdx for m in good]], old[0][[m.trainIdx for m in good]]
    matrix, inliers = cv2.findHomography(source, target, cv2.RANSAC, 4.0)
    if matrix is None or inliers.sum() < max(20, 0.35 * len(good)):
        return None
    return np.asarray(matrix, np.float64)


def _corners(matrix: Matrix, width: int, height: int) -> NDArray[np.float64]:
    frame = np.array([[[0, 0]], [[width, 0]], [[width, height]], [[0, height]]], np.float64)
    return np.asarray(cv2.perspectiveTransform(frame, matrix), np.float64).reshape(4, 2)


def _growth(matrix: Matrix, width: int, height: int) -> float:
    """How many times larger the view becomes. Zero if the placement folds it over."""
    contour = _corners(matrix, width, height).astype(np.float32)
    return cv2.contourArea(contour) / (width * height) if cv2.isContourConvex(contour) else 0.0


def _plausible(step: Matrix, whole: Matrix, width: int, height: int) -> bool:
    """A drone may fly far away from the wall, but it does not jump there between two views."""
    return 0.25 < _growth(step, width, height) < 4 and 0.02 < _growth(whole, width, height) < 50


def _facade_area(part: Mask) -> tuple[slice, slice]:
    """Rows and columns of the main building, so that streets and other roofs do not fill the map."""
    facade = np.isin(part, FACADE_PARTS).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(facade, connectivity=8)
    if count < 2:
        return slice(0, part.shape[0]), slice(0, part.shape[1])
    large = stats[1:][stats[1:, cv2.CC_STAT_AREA] >= 0.2 * stats[1:, cv2.CC_STAT_AREA].max()]
    left, top = large[:, cv2.CC_STAT_LEFT], large[:, cv2.CC_STAT_TOP]
    right, bottom = left + large[:, cv2.CC_STAT_WIDTH], top + large[:, cv2.CC_STAT_HEIGHT]
    return slice(int(top.min()), int(bottom.max())), slice(int(left.min()), int(right.max()))


class _Canvas:
    """Weighted sums on an area that grows with the facade. Views are added and then forgotten."""

    def __init__(self) -> None:
        self.sums = np.zeros((0, 0, VOTES.stop), np.float32)
        self.place: Matrix = np.eye(3)  # from pixels of the first view to canvas pixels

    def _make_room(self, matrix: Matrix, width: int, height: int) -> tuple[slice, slice]:
        while True:
            rows, columns = self.sums.shape[:2]
            corners = _corners(self.place @ matrix, width, height)
            low, high = np.floor(corners.min(0)).astype(int), np.ceil(corners.max(0)).astype(int)
            before = np.where(low < 0, ROOM - low, 0)
            after = np.where(high > (columns, rows), high + ROOM - (columns, rows), 0)
            size = before + after + (columns, rows)
            if size.prod() <= LARGEST_MAP or not self.sums.size:
                break
            half = (max(1, columns // 2), max(1, rows // 2))
            # OpenCV resizes at most four channels at once.
            layers = np.moveaxis(self.sums, 2, 0)
            self.sums = np.stack([cv2.resize(x, half, interpolation=cv2.INTER_AREA) for x in layers], 2)
            self.place = np.diag([half[0] / columns, half[1] / rows, 1.0]) @ self.place
        if before.any() or after.any():
            grown = np.zeros((size[1], size[0], VOTES.stop), np.float32)
            grown[before[1] : before[1] + rows, before[0] : before[0] + columns] = self.sums
            self.sums = grown
            self.place = _move(*before) @ self.place
        return (
            slice(low[1] + before[1], high[1] + before[1]),
            slice(low[0] + before[0], high[0] + before[0]),
        )

    def add(self, view: View, matrix: Matrix) -> None:
        height, width = view.image.shape[:2]
        kept = _facade_area(view.maps.part)
        matrix = matrix @ _move(kept[1].start, kept[0].start)
        size = (kept[1].stop - kept[1].start, kept[0].stop - kept[0].start)
        rows, columns = self._make_room(matrix, *size)
        target = _move(-columns.start, -rows.start) @ self.place @ matrix
        warp = partial(
            cv2.warpPerspective, M=target, dsize=(columns.stop - columns.start, rows.stop - rows.start)
        )
        # The middle of a view is sharper than its edges, and a close view is sharper than a distant one.
        down, across = (np.minimum(np.arange(1, n + 1), np.arange(n, 0, -1)) / n for n in (height, width))
        detail = 1 / max(_growth(matrix, *size), 1e-3)
        weight = warp((np.minimum.outer(down, across) * detail)[kept].astype(np.float32))
        part = warp(view.maps.part[kept], flags=cv2.INTER_NEAREST)
        sure = warp(view.maps.confidence[kept]) * weight
        area = self.sums[rows, columns]
        area[..., COLOUR] += warp(view.image[kept]) * weight[..., None]
        area[..., DIRT] += warp(view.maps.soiling[kept]) * weight
        area[..., WEIGHT] += weight
        for value in Part:
            area[..., VOTES.start + value] += np.where(part == value, sure, 0)

    def finish(self) -> tuple[Rgb, Prediction]:
        """Crop to what was seen and turn the sums into averages."""
        seen = self.sums[..., WEIGHT] > 0
        rows, columns = np.flatnonzero(seen.any(1)), np.flatnonzero(seen.any(0))
        crop = np.s_[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
        self.place = _move(-columns[0], -rows[0]) @ self.place
        sums, covered = self.sums[crop], seen[crop]
        weight = np.where(covered, sums[..., WEIGHT], 1)
        votes = sums[..., VOTES]
        maps = Prediction(
            part=np.where(covered, votes.argmax(-1), Part.BACKGROUND).astype(np.uint8),
            confidence=np.asarray(votes.max(-1) / weight, np.float32),
            soiling=np.asarray(sums[..., DIRT] / weight, np.float32),
        )
        image = np.asarray(sums[..., COLOUR] / weight[..., None], np.uint8)
        image[~covered] = UNSEEN
        return image, maps


def _move(x: float, y: float) -> Matrix:
    return np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], np.float64)


def build_map(views: Iterable[View]) -> FacadeMap:
    """Place every view that overlaps one of the last few. Views that fit nowhere are listed as skipped."""
    canvas = _Canvas()
    recent: deque[tuple[Matrix, tuple[NDArray[np.float32], ...]]] = deque(maxlen=6)
    placed: dict[str, tuple[Matrix, int, int]] = {}
    skipped = []
    for view in views:
        features = _features(view.image)
        height, width = view.image.shape[:2]
        matrix = None if placed else np.eye(3)
        for base, known in reversed(recent):
            step = _align(features, known)
            if step is None:
                continue
            candidate = base @ step
            candidate /= candidate[2, 2]
            if _plausible(step, candidate, width, height):
                matrix = candidate
                break
        if matrix is None:
            skipped.append(view.name)
            continue
        canvas.add(view, matrix)
        recent.append((matrix, features))
        placed[view.name] = (matrix, width, height)
    if not placed:
        raise ValueError("no views were given")
    image, maps = canvas.finish()
    outlines = {
        name: np.round(_corners(canvas.place @ matrix, width, height), 1).tolist()
        for name, (matrix, width, height) in placed.items()
    }
    return FacadeMap(image, maps, outlines, skipped)
