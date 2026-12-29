"""Steadies the labels of a video by carrying evidence from one frame to the next."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from facadeseg_rt.images import Rgb
from facadeseg_rt.runtime import Prediction

_TRACK_SIDE = 320


def _grey(frame: Rgb) -> NDArray[np.uint8]:
    """A small grey copy to follow the camera's movement on.

    A large frame is thinned out first, because reading all of its pixels takes longer than the tracking.
    """
    scale = _TRACK_SIDE / max(frame.shape[:2])
    size = (round(frame.shape[1] * scale), round(frame.shape[0] * scale))
    if scale < 1 / 3:
        thin = (3 * size[0], 3 * size[1])
        frame = np.asarray(cv2.resize(frame, thin, interpolation=cv2.INTER_NEAREST), np.uint8)
    grey = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    return np.asarray(cv2.resize(grey, size, interpolation=cv2.INTER_AREA), np.uint8)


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
        grey = _grey(frame)
        matrix = self._movement(grey)
        before, self._grey = self._previous, grey
        if matrix is not None and before is not None and before.part.shape == current.part.shape:
            current = self._blend(before, current, matrix, (grey.shape[1], grey.shape[0]))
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
        share = (trust > 0) * np.float32(self.memory)
        # A pixel changes class only when the new evidence beats what is left of the old.
        keep = ((part != current.part) & (trust > current.confidence)).astype(np.uint8)
        return Prediction(
            part=np.asarray(cv2.copyTo(part, keep, current.part.copy()), np.uint8),
            confidence=np.asarray(cv2.copyTo(trust, keep, current.confidence.copy()), np.float32),
            soiling=np.asarray(current.soiling + share * (dirt - current.soiling), np.float32),
        )
