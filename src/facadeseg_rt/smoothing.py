"""Steadies the labels of a video by carrying evidence from one frame to the next."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from .images import Rgb
from .runtime import Prediction

_TRACK_SIDE = 320


class Smoother:
    """Follows the camera's movement, then blends each frame with what was seen there before.

    Averaging without following the movement would smear labels across a panning facade.
    """

    def __init__(self, memory: float = 0.85) -> None:
        self.memory = memory
        self._previous: Prediction | None = None
        self._grey: NDArray[np.uint8] | None = None

    def reset(self) -> None:
        self._previous = self._grey = None

    def _movement(self, grey: NDArray[np.uint8]) -> NDArray[np.float64] | None:
        """Transform from the last frame to this one, or None after a cut or a lost track."""
        if self._grey is None or self._grey.shape != grey.shape:
            return None
        corners = cv2.goodFeaturesToTrack(self._grey, 200, 0.01, 8)
        if corners is None or len(corners) < 12:
            return None
        moved, found, _ = cv2.calcOpticalFlowPyrLK(
            self._grey, grey, corners, None, winSize=(21, 21), maxLevel=3
        )
        kept = found.ravel() == 1
        if kept.sum() < 12:
            return None
        matrix, inliers = cv2.findHomography(corners[kept], moved[kept], cv2.RANSAC, 2.0)
        if matrix is None or inliers.sum() < 0.5 * kept.sum():
            return None
        return np.asarray(matrix, np.float64)

    def __call__(self, frame: Rgb, current: Prediction) -> Prediction:
        scale = _TRACK_SIDE / max(frame.shape[:2])
        size = (round(frame.shape[1] * scale), round(frame.shape[0] * scale))
        grey = np.asarray(
            cv2.cvtColor(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY), np.uint8
        )
        matrix = self._movement(grey)
        before, self._grey = self._previous, grey
        if matrix is not None and before is not None and before.part.shape == current.part.shape:
            current = self._blend(before, current, matrix, size)
        self._previous = current
        return current

    def _blend(
        self, before: Prediction, current: Prediction, matrix: NDArray[np.float64], tracked: tuple[int, int]
    ) -> Prediction:
        height, width = current.part.shape
        grow = np.diag([width / tracked[0], height / tracked[1], 1.0])
        warp = grow @ matrix @ np.linalg.inv(grow)
        size = (width, height)
        # Areas that just came into view have no history: their old confidence arrives as zero.
        trust = cv2.warpPerspective(before.confidence, warp, size, flags=cv2.INTER_LINEAR) * self.memory
        part = cv2.warpPerspective(before.part, warp, size, flags=cv2.INTER_NEAREST)
        dirt = cv2.warpPerspective(before.soiling, warp, size, flags=cv2.INTER_LINEAR)
        known = trust > 0
        share = np.where(known, self.memory, 0).astype(np.float32)
        agree = part == current.part
        # A pixel changes class only when the new evidence beats what is left of the old.
        keep = known & ~agree & (trust > current.confidence)
        return Prediction(
            part=np.where(keep, part, current.part).astype(np.uint8),
            confidence=np.where(keep, trust, current.confidence).astype(np.float32),
            soiling=np.asarray(share * dirt + (1 - share) * current.soiling, np.float32),
        )
