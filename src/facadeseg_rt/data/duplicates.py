"""Finds photos of the same scene, so they can be kept on one side of a split."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from numpy.typing import NDArray

from facadeseg_rt.data.workers import worker_pool
from facadeseg_rt.errors import DataError

if TYPE_CHECKING:
    import torch

_FEATURES = 600
_SIDE = 800
_BLOCK = 256
Features = tuple[NDArray[np.float32], NDArray[np.uint8]]


def _describe(path: Path) -> Features:
    cv2.setNumThreads(1)
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise DataError(f"could not read {path}")
    scale = _SIDE / max(image.shape)
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    points, descriptors = cv2.ORB.create(_FEATURES).detectAndCompute(image, None)
    where, codes = np.zeros((_FEATURES, 2), np.float32), np.zeros((_FEATURES, 32), np.uint8)
    count = min(len(points), _FEATURES)
    if count:
        where[:count] = [p.pt for p in points[:count]]
        codes[:count] = descriptors[:count]
    return where[:count], codes


def _signs(codes: Sequence[NDArray[np.uint8]], counts: Sequence[int]) -> NDArray[np.int8]:
    """Bits as +1 and -1, so that a matrix product gives Hamming distances. Empty slots stay 0."""
    bits = np.unpackbits(np.stack(codes), axis=2).astype(np.int8) * 2 - 1
    for i, count in enumerate(counts):
        bits[i, count:] = 0
    return bits


def _spread(points: NDArray[np.float32]) -> float:
    """Share of the frame covered by a set of points."""
    return float(cv2.contourArea(cv2.convexHull(points))) / _SIDE**2


def _same_scene(source: NDArray[np.float32], target: NDArray[np.float32], least: int) -> bool:
    transform, inliers = cv2.findHomography(source, target, cv2.RANSAC, 5.0)
    if transform is None or int(inliers.sum()) < max(least, 0.4 * len(source)):
        return False
    kept = inliers.ravel() == 1
    # On a regular window grid a transform can fit by squeezing everything into one small patch.
    a, b = _spread(source[kept]), _spread(target[kept])
    return min(a, b) > 0.03 and max(a, b) < 12 * min(a, b)


def _matches(own: torch.Tensor, block: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """For each of our features, its best partner in every other image and whether it is convincing."""
    import torch

    similarity = own @ block.transpose(1, 2)
    best = similarity.topk(2, dim=2)
    distance = (256 - best.values.float()) / 2
    # Repeated windows match many places equally well, in one direction or the other.
    distinct = distance[..., 0] < 0.75 * distance[..., 1]
    partner = best.indices[..., 0]
    back = similarity.argmax(1).gather(1, partner)
    mutual = back == torch.arange(len(own), device=own.device)
    return partner, distinct & mutual & (own != 0).any(1)


def find_duplicates(paths: Sequence[Path], min_inliers: int = 20, workers: int = 8) -> list[tuple[int, int]]:
    """Index pairs whose photos show the same scene under a consistent perspective change."""
    import torch

    if len(paths) < 2:
        return []
    with worker_pool(workers) as pool:
        features = list(pool.map(_describe, paths, chunksize=16))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kind = torch.float16 if device.type == "cuda" else torch.float32
    signs = torch.from_numpy(_signs([f[1] for f in features], [len(f[0]) for f in features])).to(device)
    pairs = []
    for i in range(len(paths) - 1):
        own = signs[i].to(kind)
        for start in range(i + 1, len(paths), _BLOCK):
            partner, good = _matches(own, signs[start : start + _BLOCK].to(kind))
            for j in torch.nonzero(good.sum(1) >= min_inliers).flatten().tolist():
                chosen = good[j].cpu().numpy().nonzero()[0]
                other = partner[j].cpu().numpy()[chosen]
                if _same_scene(features[i][0][chosen], features[start + j][0][other], min_inliers):
                    pairs.append((i, start + j))
    return pairs


def group_pairs(count: int, pairs: Sequence[tuple[int, int]]) -> list[int]:
    """Label each index with the smallest index it is connected to."""
    parent = list(range(count))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        low, high = sorted((root(a), root(b)))
        parent[high] = low
    return [root(i) for i in range(count)]
