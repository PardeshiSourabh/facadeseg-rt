"""Measures how often labels flicker in a video, with and without smoothing. Run with --help."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from facadeseg_rt import FacadeSegmenter
from facadeseg_rt.images import Rgb
from facadeseg_rt.report import states
from facadeseg_rt.runtime import ModelInfo, Prediction
from facadeseg_rt.smoothing import Smoother
from facadeseg_rt.video import VideoReader

UNSEEN = 255


def dirt_state(maps: Prediction, info: ModelInfo) -> NDArray[np.uint8]:
    """0 for wall that looks clean, 1 for wall to look at, 2 for dirty wall, 255 for everything else."""
    found = states(maps, info)
    out = np.where(found.soiled, 2, np.where(found.unsure, 1, 0)).astype(np.uint8)
    out[~found.assessed] = UNSEEN
    return out


def movement(before: NDArray[np.uint8], now: NDArray[np.uint8]) -> NDArray[np.float64] | None:
    """How the scene moved between two frames, found from the picture and not from the labels."""
    corners = cv2.goodFeaturesToTrack(before, 1000, 0.01, 8)
    if corners is None or len(corners) < 20:
        return None
    moved, found, _ = cv2.calcOpticalFlowPyrLK(before, now, corners, None, winSize=(21, 21), maxLevel=4)
    kept = found.ravel() == 1
    if kept.sum() < 20:
        return None
    matrix, _ = cv2.findHomography(corners[kept], moved[kept], cv2.RANSAC, 1.5)
    return None if matrix is None else np.asarray(matrix, np.float64)


def flips(before: NDArray[np.uint8], now: NDArray[np.uint8], matrix: NDArray[np.float64]) -> tuple[int, int]:
    """Pixels whose label changed although they show the same spot, and all pixels compared.

    Only spots at least two pixels away from any other label count, because edges always shift a little.
    """
    size, around = (now.shape[1], now.shape[0]), np.ones((5, 5), np.uint8)
    inside = cv2.erode(before, around) == cv2.dilate(before, around)
    before = np.where(inside, before, UNSEEN).astype(np.uint8)
    moved = cv2.warpPerspective(before, matrix, size, flags=cv2.INTER_NEAREST, borderValue=UNSEEN)
    both = (moved != UNSEEN) & (now != UNSEEN)
    return int((moved[both] != now[both]).sum()), int(both.sum())


def small_grey(frame: Rgb, shape: tuple[int, int]) -> NDArray[np.uint8]:
    small = cv2.resize(frame, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    return np.asarray(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--weights", type=Path, help="model file, by default the released one")
    parser.add_argument("--start", type=float, default=0, help="seconds to skip")
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    segmenter = FacadeSegmenter(args.weights)
    smoother = Smoother()
    totals: dict[str, list[tuple[int, int]]] = defaultdict(list)
    shares: dict[str, list[float]] = defaultdict(list)
    last: dict[str, NDArray[np.uint8]] = {}
    grey: NDArray[np.uint8] | None = None
    frames = 0
    with VideoReader(args.video) as reader:
        for index, frame in enumerate(reader):
            if index < args.start * reader.fps:
                continue
            if index >= (args.start + args.seconds) * reader.fps:
                break
            frames += 1
            raw = segmenter.predict(frame).maps
            seen = small_grey(frame, raw.part.shape)
            matrix = None if grey is None else movement(grey, seen)
            for name, maps in (("without", raw), ("with", smoother(frame, raw))):
                for what, labels in (("parts", maps.part), ("dirt", dirt_state(maps, segmenter.info))):
                    key = f"{what} {name}"
                    if matrix is not None:
                        totals[key].append(flips(last[key], labels, matrix))
                    last[key] = labels
                    if what == "dirt" and (judged := labels != UNSEEN).any():
                        shares[name].append(float((labels[judged] == 2).mean()))
            grey = seen
    result = {
        "video": args.video.name,
        "model": segmenter.info.version,
        "frames": frames,
        "labels_that_flip": {
            key: round(sum(a for a, _ in found) / max(1, sum(b for _, b in found)), 5)
            for key, found in totals.items()
        },
        "dirty_share": {name: round(float(np.mean(values)), 4) for name, values in shares.items()},
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
