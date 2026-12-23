"""Stitches overlapping views of one facade into a single map of parts and soiling."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import cv2
import numpy as np
from numpy.typing import NDArray

from .images import Rgb
from .runtime import Prediction
from .taxonomy import Part

Matrix = NDArray[np.float64]
LARGEST_MAP = 60_000_000  # pixels


@dataclass(slots=True)
class View:
    """One frame or photo, its labels at the same size, and where it was taken from."""

    name: str
    image: Rgb
    maps: Prediction
    seconds: float | None = None


@dataclass(slots=True)
class FacadeMap:
    image: Rgb
    maps: Prediction
    covered: NDArray[np.bool_]
    placed: list[str]
    outlines: dict[str, list[list[float]]]
    skipped: list[str] = field(default_factory=list)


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


def _plausible(corners: NDArray[np.float64], width: int, height: int) -> bool:
    """Reject placements that are folded over or have grown or shrunk beyond reason."""
    contour = corners.astype(np.float32)
    ratio = cv2.contourArea(contour) / (width * height)
    return bool(cv2.isContourConvex(contour)) and 0.15 < ratio < 6


def build_map(views: Iterable[View]) -> FacadeMap:
    """Place every view that overlaps an earlier one. Views that fit nowhere are listed as skipped."""
    placed: list[tuple[View, Matrix, tuple[NDArray[np.float32], ...]]] = []
    skipped = []
    for view in views:
        features = _features(view.image)
        height, width = view.image.shape[:2]
        if not placed:
            placed.append((view, np.eye(3), features))
            continue
        for _, base, known in reversed(placed[-6:]):
            step = _align(features, known)
            if step is None:
                continue
            matrix = base @ step
            matrix /= matrix[2, 2]
            if _plausible(_corners(matrix, width, height), width, height):
                placed.append((view, matrix, features))
                break
        else:
            skipped.append(view.name)
    if not placed:
        raise ValueError("no views were given")
    return _compose([(view, matrix) for view, matrix, _ in placed], skipped)


def _compose(placed: list[tuple[View, Matrix]], skipped: list[str]) -> FacadeMap:
    corners = {v.name: _corners(m, v.image.shape[1], v.image.shape[0]) for v, m in placed}
    everything = np.concatenate(list(corners.values()))
    low, high = everything.min(0), everything.max(0)
    width, height = (int(v) for v in np.ceil(high - low))
    scale = min(1.0, float(np.sqrt(LARGEST_MAP / max(width * height, 1))))
    width, height = max(1, int(width * scale)), max(1, int(height * scale))
    shift = np.diag([scale, scale, 1.0]) @ np.array([[1, 0, -low[0]], [0, 1, -low[1]], [0, 0, 1.0]])
    colour = np.zeros((height, width, 3), np.float32)
    dirt, total = np.zeros((height, width), np.float32), np.zeros((height, width), np.float32)
    votes = np.zeros((len(Part), height, width), np.float32)
    size = (width, height)
    for view, matrix in placed:
        target = shift @ matrix
        h, w = view.image.shape[:2]
        # The middle of a view is sharper and seen more squarely than its edges.
        ramp = np.minimum.outer(np.minimum(np.arange(1, h + 1), np.arange(h, 0, -1)) / h, np.ones(w))
        ramp = np.minimum(ramp, np.minimum(np.arange(1, w + 1), np.arange(w, 0, -1)) / w).astype(np.float32)
        weight = cv2.warpPerspective(ramp, target, size, flags=cv2.INTER_LINEAR)
        seen = weight > 0
        colour += cv2.warpPerspective(view.image, target, size, flags=cv2.INTER_LINEAR) * weight[..., None]
        dirt += cv2.warpPerspective(view.maps.soiling, target, size, flags=cv2.INTER_LINEAR) * weight
        sure = cv2.warpPerspective(view.maps.confidence, target, size, flags=cv2.INTER_LINEAR) * weight
        part = cv2.warpPerspective(view.maps.part, target, size, flags=cv2.INTER_NEAREST)
        for value in Part:
            votes[value] += np.where(seen & (part == value), sure, 0)
        total += weight
    covered = total > 0
    safe = np.where(covered, total, 1)
    maps = Prediction(
        part=np.where(covered, votes.argmax(0), Part.BACKGROUND).astype(np.uint8),
        confidence=np.asarray(votes.max(0) / safe, np.float32),
        soiling=np.asarray(dirt / safe, np.float32),
    )
    outlines = {
        name: np.round(cv2.perspectiveTransform(c[:, None], shift).reshape(4, 2), 1).tolist()
        for name, c in corners.items()
    }
    image = np.asarray(colour / safe[..., None], np.uint8)
    return FacadeMap(image, maps, covered, [v.name for v, _ in placed], outlines, skipped)
