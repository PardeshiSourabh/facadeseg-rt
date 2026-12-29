"""Scores computed from per-image counts, so that any grouping can be made afterwards."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from facadeseg_rt.taxonomy import IGNORE, Mask

Counts = NDArray[np.int64]
Floats = NDArray[np.floating[Any]]
BINS = 1000


def confusion(prediction: Mask, truth: Mask, classes: int) -> Counts:
    """Counts with truth in rows and prediction in columns. Ignored pixels are left out."""
    valid = truth != IGNORE
    index = truth[valid].astype(np.int64) * classes + prediction[valid]
    return np.bincount(index, minlength=classes * classes).reshape(classes, classes)


@dataclass(frozen=True, slots=True)
class ClassScores:
    iou: Floats
    precision: Floats
    recall: Floats
    present: NDArray[np.bool_]

    @property
    def mean_iou(self) -> float:
        """Mean over classes that occur in the labels."""
        return float(np.mean(self.iou[self.present])) if self.present.any() else float("nan")


def class_scores(matrix: Counts) -> ClassScores:
    hit = np.diag(matrix).astype(np.float64)
    truth, predicted = matrix.sum(1), matrix.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return ClassScores(
            iou=hit / (truth + predicted - hit),
            precision=hit / predicted,
            recall=hit / truth,
            present=truth > 0,
        )


def majority_baseline(matrix: Counts) -> Counts:
    """The confusion matrix of always answering with the most common true class."""
    out = np.zeros_like(matrix)
    out[:, int(np.argmax(matrix.sum(1)))] = matrix.sum(1)
    return out


def boundary_counts(prediction: Mask, truth: Mask, value: int, tolerance: int) -> NDArray[np.int64]:
    """Matched and total boundary pixels of one class: predicted hit, predicted, true hit, true."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tolerance + 1,) * 2)
    cross = np.ones((3, 3), np.uint8)
    # An edge against unlabelled pixels is not a real edge, so a margin around them is skipped.
    usable = cv2.erode((truth != IGNORE).astype(np.uint8), kernel) > 0
    edges = [
        (cv2.morphologyEx((m == value).astype(np.uint8), cv2.MORPH_GRADIENT, cross) > 0) & usable
        for m in (prediction, truth)
    ]
    near = [cv2.dilate(e.astype(np.uint8), kernel) > 0 for e in edges]
    return np.array(
        [(edges[0] & near[1]).sum(), edges[0].sum(), (edges[1] & near[0]).sum(), edges[1].sum()], np.int64
    )


def boundary_f1(counts: Counts) -> float:
    hit_p, all_p, hit_t, all_t = counts.tolist()
    if not all_t:
        return float("nan")
    precision, recall = hit_p / max(all_p, 1), hit_t / all_t
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def histogram(values: Floats, keep: NDArray[np.bool_]) -> Counts:
    """Counts of values in [0, 1] over equal bins, for pixels in ``keep``."""
    index = np.minimum((values[keep] * BINS).astype(np.int64), BINS - 1)
    return np.bincount(index, minlength=BINS)


@dataclass(frozen=True, slots=True)
class Calibration:
    """How far stated confidence is from measured accuracy, and what dropping unsure pixels buys."""

    error: float
    coverage: Floats
    accuracy: Floats

    def accuracy_at(self, coverage: float) -> float:
        return float(np.interp(coverage, self.coverage, self.accuracy))


def calibration(correct: Counts, wrong: Counts, groups: int = 20) -> Calibration:
    total = correct + wrong
    centre = (np.arange(BINS) + 0.5) / BINS
    size = BINS // groups
    count = total.reshape(groups, size).sum(1)
    accuracy = correct.reshape(groups, size).sum(1) / np.maximum(count, 1)
    confidence = (total * centre).reshape(groups, size).sum(1) / np.maximum(count, 1)
    error = float((np.abs(accuracy - confidence) * count).sum() / max(total.sum(), 1))
    kept, right = np.cumsum(total[::-1]), np.cumsum(correct[::-1])
    used = kept > 0
    return Calibration(error, kept[used] / total.sum(), right[used] / kept[used])


@dataclass(frozen=True, slots=True)
class Detection:
    """Recall and false alarms of a yes/no output at every threshold."""

    threshold: Floats
    recall: Floats
    false_alarm: Floats
    precision: Floats

    @property
    def average_precision(self) -> float:
        # Thresholds run from high to low, so recall rises along the curve.
        return float(np.sum(np.diff(self.recall, prepend=0.0) * self.precision))

    def at_false_alarm(self, rate: float) -> tuple[float, float]:
        """Highest recall whose false-alarm rate does not exceed ``rate``, and its threshold."""
        index = int(np.searchsorted(self.false_alarm, rate, side="right")) - 1
        return (0.0, 1.0) if index < 0 else (float(self.recall[index]), float(self.threshold[index]))


def detection(positive: Counts, negative: Counts) -> Detection:
    """``positive`` and ``negative`` are score histograms of truly positive and negative pixels."""
    tp, fp = np.cumsum(positive[::-1]), np.cumsum(negative[::-1])
    return Detection(
        threshold=np.arange(BINS)[::-1] / BINS,
        recall=tp / max(int(positive.sum()), 1),
        false_alarm=fp / max(int(negative.sum()), 1),
        precision=np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 1.0),
    )


def ranking(positive: Counts, other: Counts) -> float:
    """Chance that a random pixel of the first kind scores above one of the second. 0.5 is guessing."""
    if not positive.sum() or not other.sum():
        return float("nan")
    a, b = positive / positive.sum(), other / other.sum()
    return float((a * (np.cumsum(b) - b / 2)).sum())


def bootstrap(
    per_group: Sequence[Counts], statistic: Any, rounds: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """95% interval of a statistic of summed counts, resampling whole groups (buildings or flights)."""
    stacked = np.stack(per_group)
    rng = np.random.default_rng(seed)
    draws = [statistic(stacked[rng.integers(0, len(stacked), len(stacked))].sum(0)) for _ in range(rounds)]
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return float(low), float(high)
