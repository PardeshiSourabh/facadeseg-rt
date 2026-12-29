"""Scores any predictor on labelled images and summarises the result with its uncertainty."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from facadeseg_rt.data.manifest import Record
from facadeseg_rt.images import Rgb, read_mask, read_rgb
from facadeseg_rt.metrics import (
    BINS,
    Counts,
    bootstrap,
    boundary_counts,
    boundary_f1,
    calibration,
    class_scores,
    confusion,
    detection,
    histogram,
    majority_baseline,
    ranking,
)
from facadeseg_rt.report import states
from facadeseg_rt.runtime import ModelInfo, Prediction
from facadeseg_rt.taxonomy import ASSESSED_PARTS, IGNORE, Mask, Part, Soiling

Predictor = Callable[[Rgb], Prediction]
FALSE_ALARM_RATES = (0.01, 0.02, 0.05)
COVERAGES = (1.0, 0.95, 0.9, 0.8, 0.7)
FEWEST_GROUPS = 8
BOUNDARY_TOLERANCE = 0.0025  # of the image diagonal, about 10 px in a 3072 px photo


@dataclass(slots=True)
class ImageScore:
    id: str
    group: str
    parts: Counts | None = None
    boundaries: Counts | None = None
    right: Counts | None = None
    wrong: Counts | None = None
    soiled: Counts | None = None
    clean: Counts | None = None
    unlabelled: Counts | None = None
    windows: Counts | None = None
    placed: Counts | None = None
    shown: Counts | None = None


def score(
    output: Prediction,
    record: Record,
    parts: Mask | None,
    soiling: Mask | None,
    info: ModelInfo | None = None,
) -> ImageScore:
    result = ImageScore(record.id, record.group)
    output = output.resized(record.height, record.width)
    if parts is not None:
        result.parts = confusion(output.part, parts, len(Part))
        tolerance = max(2, round(BOUNDARY_TOLERANCE * float(np.hypot(record.height, record.width))))
        result.boundaries = np.stack([boundary_counts(output.part, parts, p, tolerance) for p in Part])
        valid, correct = parts != IGNORE, output.part == parts
        result.right = histogram(output.confidence, valid & correct)
        result.wrong = histogram(output.confidence, valid & ~correct)
    # Where parts are labelled too, windows are scored on their own.
    counted = np.isin(parts, ASSESSED_PARTS) if parts is not None else np.ones(output.part.shape, bool)
    if soiling is not None:
        dirty, clean = soiling == Soiling.SOILED, soiling == Soiling.CLEAN
        result.soiled = histogram(output.soiling, counted & dirty)
        result.clean = histogram(output.soiling, counted & clean)
        result.unlabelled = histogram(output.soiling, counted & (soiling == IGNORE))
        found_wall = np.isin(output.part, ASSESSED_PARTS)
        result.placed = np.array([(counted & dirty & found_wall).sum(), (counted & dirty).sum()], np.int64)
        if parts is not None:
            glass = parts == Part.WINDOW
            result.windows = np.stack([histogram(output.soiling, glass & t) for t in (dirty, clean)])
    if info:
        found = states(output, info)
        answers = (found.soiled, found.unsure, ~(found.soiled | found.unsure))
        truth = np.full(output.part.shape, IGNORE, np.uint8) if soiling is None else soiling
        result.shown = np.array(
            [
                [(a & counted & (truth == t)).sum() for a in answers]
                for t in (Soiling.SOILED, Soiling.CLEAN, IGNORE)
            ],
            np.int64,
        )
    return result


def _one(record: Record, root: Path, predict: Predictor, info: ModelInfo | None) -> ImageScore:
    parts = read_mask(root / record.parts) if record.parts else None
    soiling = read_mask(root / record.soiling) if record.soiling else None
    return score(predict(read_rgb(root / record.image)), record, parts, soiling, info)


def run(
    predict: Predictor,
    records: Sequence[Record],
    root: Path,
    workers: int = 8,
    info: ModelInfo | None = None,
) -> list[ImageScore]:
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(partial(_one, root=root, predict=predict, info=info), records))


def _by_group(scores: Sequence[ImageScore], name: str) -> list[Counts]:
    groups: dict[str, list[Counts]] = defaultdict(list)
    for s in scores:
        groups[s.group].append(getattr(s, name))
    return [np.sum(g, axis=0) for g in groups.values()]


def _round(value: float) -> float | None:
    return None if np.isnan(value) else round(float(value), 4)


def _interval(per_group: list[Counts], statistic: Callable[[Counts], float]) -> list[float | None] | None:
    """No interval for a handful of groups: photos of one flight are too alike to count as separate."""
    if len(per_group) < FEWEST_GROUPS:
        return None
    return [_round(v) for v in bootstrap(per_group, statistic)]


def _spread(values: Sequence[float]) -> dict[str, float | None]:
    kept = [v for v in values if not np.isnan(v)]
    if not kept:
        return {}
    return {
        name: _round(float(np.percentile(kept, q))) for name, q in (("p10", 10), ("median", 50), ("p90", 90))
    }


def summarise_parts(scores: Sequence[ImageScore]) -> dict[str, Any]:
    scores = [s for s in scores if s.parts is not None]
    total = np.sum([s.parts for s in scores], axis=0)
    result, baseline = class_scores(total), class_scores(majority_baseline(total))
    edges = np.sum([s.boundaries for s in scores], axis=0)
    sure = calibration(np.sum([s.right for s in scores], axis=0), np.sum([s.wrong for s in scores], axis=0))

    def mean_iou(counts: Counts) -> float:
        return class_scores(counts).mean_iou

    return {
        "images": len(scores),
        "groups": len({s.group for s in scores}),
        "miou": _round(result.mean_iou),
        "miou_95": _interval(_by_group(scores, "parts"), mean_iou),
        "majority_miou": _round(baseline.mean_iou),
        "pixel_accuracy": _round(float(np.diag(total).sum()) / float(total.sum())),
        "classes": {
            part.name.lower(): {
                "iou": _round(result.iou[part]),
                "precision": _round(result.precision[part]),
                "recall": _round(result.recall[part]),
                "boundary_f1": _round(boundary_f1(edges[part])),
                "majority_iou": _round(baseline.iou[part]),
            }
            for part in Part
            if result.present[part]
        },
        "per_image_miou": _spread([mean_iou(s.parts) for s in scores if s.parts is not None]),
        "calibration_error": _round(sure.error),
        "accuracy_at_coverage": {str(c): _round(sure.accuracy_at(c)) for c in COVERAGES},
    }


def soiled_iou(counts: Counts, threshold: float) -> float:
    """IoU of the soiled class from stacked (soiled, clean) score histograms."""
    cut = round(threshold * BINS)
    hit, miss, false = (int(c.sum()) for c in (counts[0, cut:], counts[0, :cut], counts[1, cut:]))
    return hit / (hit + miss + false) if hit + miss + false else float("nan")


def summarise_soiling(scores: Sequence[ImageScore], threshold: float) -> dict[str, Any]:
    scores = [s for s in scores if s.soiled is not None]
    stacked = [
        np.stack(pair) for pair in zip(_by_group(scores, "soiled"), _by_group(scores, "clean"), strict=True)
    ]
    total = np.sum(stacked, axis=0)
    curve, cut = detection(total[0], total[1]), round(threshold * BINS)
    hit, false = int(total[0, cut:].sum()), int(total[1, cut:].sum())
    if not total[1].any():
        return _dirt_only(scores, hit / max(int(total[0].sum()), 1), threshold)
    positives, negatives = int(total[0].sum()), int(total[1].sum())
    on_wall, dirty = np.sum([s.placed for s in scores], axis=0)
    clean_iou = (negatives - false) / max(negatives + positives - hit, 1)
    iou = soiled_iou(total, threshold)
    return {
        "images": len(scores),
        "groups": len(stacked),
        "soiled_share": _round(positives / (positives + negatives)),
        "threshold": round(threshold, 3),
        "soiled_iou": _round(iou),
        "soiled_iou_95": _interval(stacked, lambda c: soiled_iou(c, threshold)),
        "miou": _round((iou + clean_iou) / 2),
        "majority_miou": _round(negatives / (positives + negatives) / 2),
        "precision": _round(hit / max(hit + false, 1)),
        "recall": _round(hit / max(positives, 1)),
        "false_alarm_rate": _round(false / negatives),
        "average_precision": _round(curve.average_precision),
        "ranking": _round(ranking(total[0], total[1])),
        "calibration_error": _round(calibration(total[0], total[1]).error),
        "recall_at_false_alarm": {
            str(rate): _round(curve.at_false_alarm(rate)[0]) for rate in FALSE_ALARM_RATES
        },
        # Dirt is only ever reported on a wall or door, so a wall that is not recognised hides its dirt.
        "dirt_on_recognised_wall": _round(int(on_wall) / max(int(dirty), 1)),
        "per_image_iou": _spread(
            [
                soiled_iou(np.stack([s.soiled, s.clean]), threshold)
                for s in scores
                if s.soiled is not None and s.soiled.sum()
            ]
        ),
    }


def _dirt_only(scores: Sequence[ImageScore], recall: float, threshold: float) -> dict[str, Any]:
    """For datasets that label some dirt but leave other dirt unmarked, so clean areas are unknown."""
    other = np.sum([s.unlabelled for s in scores], axis=0)
    ranks = [
        ranking(s.soiled, s.unlabelled) for s in scores if s.soiled is not None and s.unlabelled is not None
    ]
    return {
        "images": len(scores),
        "groups": len({s.group for s in scores}),
        "threshold": round(threshold, 3),
        "recall": _round(recall),
        "flagged_share_of_unlabelled": _round(
            int(other[round(threshold * BINS) :].sum()) / max(int(other.sum()), 1)
        ),
        "mean_ranking_against_unlabelled": _round(float(np.nanmean(ranks))),
        "per_image_ranking": _spread(ranks),
    }


def _shown(scores: Sequence[ImageScore]) -> dict[str, Any]:
    """What becomes of dirty, clean and all other pixels in the output a user sees.

    The others are left out of every score. In BFDD they are damage, such as cracks and peeling paint, and in
    datasets without dirt labels they are the whole wall. A cleaning crew sees marks there all the same.
    """
    total = np.sum([s.shown for s in scores if s.shown is not None], axis=0)
    names = ("reported_dirty", "flagged_unsure", "not_reported")
    kinds = ("dirty_pixels", "clean_pixels", "other_pixels")
    shares: dict[str, Any] = {
        kind: {name: _round(int(v) / int(row.sum())) for name, v in zip(names, row, strict=True)}
        for kind, row in zip(kinds, total, strict=True)
        if row.sum()
    }
    marked = total[:, 0]
    if marked.any():
        shares["reported_dirty_consists_of"] = {
            kind: _round(int(v) / int(marked.sum())) for kind, v in zip(kinds, marked, strict=True)
        }
    return shares


def evaluate(
    predict: Predictor,
    threshold: float,
    records: Sequence[Record],
    root: Path,
    workers: int = 8,
    info: ModelInfo | None = None,
) -> dict[str, Any]:
    """Every score this project reports, for one set of images."""
    scores = run(predict, records, root, workers, info)
    result: dict[str, Any] = {}
    if any(s.parts is not None for s in scores):
        result["parts"] = summarise_parts(scores)
    if any(s.soiled is not None for s in scores):
        result["soiling"] = summarise_soiling(scores, threshold)
        if info:
            result["soiling"]["shown_to_user"] = _shown(scores)
    elif info:
        result["wall_shown_to_user"] = _shown(scores).get("other_pixels")
    if any(s.windows is not None and s.windows.any() for s in scores):
        glass = np.sum([s.windows for s in scores if s.windows is not None], axis=0)
        result["dirt_on_windows"] = {
            "average_precision": _round(detection(glass[0], glass[1]).average_precision),
            "soiled_share": _round(int(glass[0].sum()) / int(glass.sum())),
        }
    return result


def soiling_curve(scores: Sequence[ImageScore]) -> tuple[Counts, Counts]:
    chosen = [s for s in scores if s.soiled is not None]
    return np.sum([s.soiled for s in chosen], axis=0), np.sum([s.clean for s in chosen], axis=0)
