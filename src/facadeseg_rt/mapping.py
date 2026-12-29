"""Stitches overlapping views of one facade into a single map of parts and soiling."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from functools import partial

import cv2
import numpy as np
from numpy.typing import NDArray

from facadeseg_rt.images import Rgb
from facadeseg_rt.runtime import Prediction
from facadeseg_rt.taxonomy import FACADE_PARTS, Mask, Part

Matrix = NDArray[np.float64]
Grey = NDArray[np.uint8]
LARGEST_MAP = 20_000_000  # pixels, which bounds the memory used at about 0.8 GB
# What is summed for every map pixel: colour, dirt score, weight, then one vote per class.
COLOUR, DIRT, WEIGHT, VOTES = slice(0, 3), 3, 4, slice(5, 5 + len(Part))
UNSEEN = 235  # light grey where no view reached
ROOM = 256  # spare pixels added on a side that has to grow, so that it does not grow for every view
GAP = 24  # pixels between groups of views that do not overlap
OPEN = 4  # groups that a new view is compared with
STRETCH = 4  # flights along a wall stay below 2, a camera that turns away soon goes far beyond
ALIKE = 0.3  # true overlaps in drone photos and videos scored 0.33 or more, false ones 0.15 or less


@dataclass(slots=True)
class View:
    """One frame or photo, its labels at the same size, and where it was taken from."""

    name: str
    image: Rgb
    maps: Prediction
    seconds: float | None = None


@dataclass(slots=True)
class FacadeMap:
    """``outlines`` holds the four corners of every view that was placed, in map pixels.

    Views of one group overlap each other and show the wall from a similar side. Groups lie side by side.
    """

    image: Rgb
    maps: Prediction
    outlines: dict[str, list[list[float]]]
    skipped: list[str]
    groups: int = 1


@dataclass(frozen=True, slots=True)
class Details:
    """What is needed to find the same place in another view."""

    grey: Grey
    points: NDArray[np.float32]
    descriptors: NDArray[np.float32]


def _details(image: Rgb) -> Details:
    grey = np.asarray(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), np.uint8)
    points, descriptors = cv2.SIFT.create(3000).detectAndCompute(grey, None)
    if descriptors is None:
        return Details(grey, np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32))
    return Details(grey, np.array([p.pt for p in points], np.float32), np.asarray(descriptors, np.float32))


def _align(new: Details, old: Details) -> Matrix | None:
    """Homography from the new view to an old one. A facade is flat, so one transform fits all of it."""
    if min(len(new.points), len(old.points)) < 20:
        return None
    pairs = cv2.BFMatcher().knnMatch(new.descriptors, old.descriptors, k=2)
    good = [m[0] for m in pairs if len(m) == 2 and m[0].distance < 0.7 * m[1].distance]
    if len(good) < 20:
        return None
    source, target = new.points[[m.queryIdx for m in good]], old.points[[m.trainIdx for m in good]]
    matrix, inliers = cv2.findHomography(source, target, cv2.RANSAC, 4.0)
    if matrix is None or inliers.sum() < max(20, 0.35 * len(good)):
        return None
    found = np.asarray(matrix, np.float64)
    return found if _likeness(new.grey, old.grey, found) >= ALIKE else None


def _likeness(new: Grey, old: Grey, step: Matrix) -> float:
    """How well small details match where the two views overlap, from -1 to 1.

    Single points are not enough. Two different stretches of wall below the same row of windows or solar
    panels have plenty of them in common.
    """
    size = (old.shape[1], old.shape[0])
    moved = cv2.warpPerspective(new.astype(np.float32), step, size)
    inside = cv2.warpPerspective(np.ones_like(new), step, size, flags=cv2.INTER_NEAREST)
    shared = cv2.erode(inside, np.ones((15, 15), np.uint8), borderValue=0) > 0
    if shared.mean() < 0.02:
        return 0.0
    both = [
        (cv2.GaussianBlur(x, (0, 0), 2) - cv2.GaussianBlur(x, (0, 0), 12))[shared]
        for x in (moved, old.astype(np.float32))
    ]
    if min(float(x.std()) for x in both) < 1e-3:
        return 0.0
    return float(np.corrcoef(*both)[0, 1])


def _corners(matrix: Matrix, width: int, height: int) -> NDArray[np.float64]:
    frame = np.array([[[0, 0]], [[width, 0]], [[width, height]], [[0, height]]], np.float64)
    return np.asarray(cv2.perspectiveTransform(frame, matrix), np.float64).reshape(4, 2)


def _growth(matrix: Matrix, width: int, height: int) -> float:
    """How many times larger the view becomes. Zero if the placement folds it over."""
    contour = _corners(matrix, width, height).astype(np.float32)
    return cv2.contourArea(contour) / (width * height) if cv2.isContourConvex(contour) else 0.0


def _stretch(matrix: Matrix, width: int, height: int) -> float:
    """Largest over smallest scale at the corners of the placed view. At 1 it keeps its shape."""
    scales = []
    for x, y in ((0, 0), (width, 0), (width, height), (0, height)):
        u, v, depth = matrix @ (x, y, 1)
        if depth < 1e-6:
            return float("inf")
        local = (matrix[:2, :2] - np.outer((u, v), matrix[2, :2]) / depth) / depth
        scales.append(np.linalg.svd(local, compute_uv=False))
    return float(np.max(scales) / max(np.min(scales), 1e-9))


def _plausible(step: Matrix, whole: Matrix, width: int, height: int) -> bool:
    """A drone may fly far away from the wall, but it does not jump there between two views."""
    return (
        0.25 < _growth(step, width, height) < 4
        and 0.02 < _growth(whole, width, height) < 50
        and _stretch(whole, width, height) < STRETCH
    )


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
        self.place = _move(-float(columns[0]), -float(rows[0])) @ self.place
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


class _Group:
    """Views that overlap each other, drawn on one canvas."""

    def __init__(self, number: int, first: View, details: Details) -> None:
        self.number, self.filmed = number, first.seconds is not None
        self.canvas = _Canvas()
        self.recent: deque[tuple[Matrix, Details]] = deque(maxlen=6)
        self.placed: dict[str, tuple[Matrix, int, int]] = {}
        self._add(first, details, np.eye(3))

    def _add(self, view: View, details: Details, matrix: Matrix) -> None:
        self.canvas.add(view, matrix)
        self.recent.append((matrix, details))
        self.placed[view.name] = (matrix, view.image.shape[1], view.image.shape[0])

    def join(self, view: View, details: Details) -> bool:
        """Add the view if it overlaps one of the last few."""
        height, width = view.image.shape[:2]
        for base, known in reversed(self.recent):
            step = _align(details, known)
            if step is None:
                continue
            matrix = base @ step
            matrix /= matrix[2, 2]
            if _plausible(step, matrix, width, height):
                self._add(view, details, matrix)
                return True
        return False

    def finish(self) -> FacadeMap:
        image, maps = self.canvas.finish()
        outlines = {
            name: _corners(self.canvas.place @ matrix, width, height).tolist()
            for name, (matrix, width, height) in self.placed.items()
        }
        return FacadeMap(image, maps, outlines, [])


def _shrunk(piece: FacadeMap, factor: float) -> FacadeMap:
    height, width = (max(1, round(v * factor)) for v in piece.image.shape[:2])
    image = cv2.resize(piece.image, (width, height), interpolation=cv2.INTER_AREA)
    outlines = {k: (np.array(v) * factor).tolist() for k, v in piece.outlines.items()}
    return FacadeMap(np.asarray(image, np.uint8), piece.maps.resized(height, width), outlines, [])


def _side_by_side(pieces: list[FacadeMap]) -> FacadeMap:
    """One sheet with the pieces in rows, in the order they were seen."""
    sizes = [p.image.shape[:2] for p in pieces]
    limit = max(max(w for _, w in sizes), round((1.5 * sum(h * w for h, w in sizes)) ** 0.5))
    corners, left, top, tallest = [], 0, 0, 0
    for height, width in sizes:
        if left and left + width > limit:
            left, top, tallest = 0, top + tallest + GAP, 0
        corners.append((top, left))
        left, tallest = left + width + GAP, max(tallest, height)
    shape = tuple(max(c[i] + s[i] for c, s in zip(corners, sizes, strict=True)) for i in (0, 1))
    image = np.full((*shape, 3), UNSEEN, np.uint8)
    part = np.full(shape, Part.BACKGROUND, np.uint8)
    confidence, soiling = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    outlines: dict[str, list[list[float]]] = {}
    for piece, (top, left), (height, width) in zip(pieces, corners, sizes, strict=True):
        area = np.s_[top : top + height, left : left + width]
        image[area], part[area] = piece.image, piece.maps.part
        confidence[area], soiling[area] = piece.maps.confidence, piece.maps.soiling
        outlines |= {k: np.add(v, (left, top)).tolist() for k, v in piece.outlines.items()}
    return FacadeMap(image, Prediction(part, confidence, soiling), outlines, [], len(pieces))


def build_map(views: Iterable[View]) -> FacadeMap:
    """Join the views that overlap, and lay out groups that do not overlap beside each other.

    A single video frame that fits nowhere is usually blurred, so it is left out and named.
    """
    groups: list[_Group] = []
    pieces: dict[int, FacadeMap] = {}
    lone_frames: set[int] = set()
    scale = 1.0

    def close(group: _Group) -> None:
        nonlocal scale
        piece = group.finish()
        pieces[group.number] = _shrunk(piece, scale) if scale < 1 else piece
        if group.filmed and len(group.placed) == 1:
            lone_frames.add(group.number)
        while sum(p.maps.part.size for p in pieces.values()) > LARGEST_MAP and len(pieces) > 1:
            scale /= 2
            pieces.update({n: _shrunk(p, 0.5) for n, p in pieces.items()})

    for number, view in enumerate(views):
        details = _details(view.image)
        group = next((g for g in reversed(groups) if g.join(view, details)), None)
        if group is None:
            group = _Group(number, view, details)
        else:
            groups.remove(group)
        groups.append(group)
        if len(groups) > OPEN:
            close(groups.pop(0))
    if not groups:
        raise ValueError("no views were given")
    for group in groups:
        close(group)
    skipped = lone_frames if len(lone_frames) < len(pieces) else set(sorted(pieces)[1:])
    kept = [pieces[n] for n in sorted(pieces) if n not in skipped]
    facade = kept[0] if len(kept) == 1 else _side_by_side(kept)
    facade.skipped = [name for n in sorted(skipped) for name in pieces[n].outlines]
    facade.outlines = {k: np.round(v, 1).tolist() for k, v in facade.outlines.items()}
    return facade
