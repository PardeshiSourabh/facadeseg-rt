"""Writes a copy of the prepared manifests in which a teacher has filled the missing labels."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ..download import sha256_file
from ..errors import DataError
from ..evaluate import Predictor, run
from ..metrics import BINS, Counts, detection
from ..teacher import Cutoffs, TeacherPredictor, fill_missing_labels
from ..train import load_model, pick_device
from .manifest import Record, read_manifest, write_manifest

log = logging.getLogger(__name__)
PART_ACCURACY = 0.97
SOILED_FALSE_ALARMS = 0.005
CLEAN_MISSES = 0.05


def _confidence_for(right: Counts, wrong: Counts, accuracy: float) -> float:
    """Lowest confidence above which predictions are at least this accurate."""
    kept, correct = np.cumsum((right + wrong)[::-1]), np.cumsum(right[::-1])
    good: NDArray[np.intp] = np.flatnonzero((kept > 0) & (correct >= accuracy * kept))
    return 1.0 if not len(good) else float(1 - (good[-1] + 1) / BINS)


def choose_cutoffs(predict: Predictor, records: Sequence[Record], root: Path) -> Cutoffs:
    """Cut-offs measured on validation images, strict enough that most teacher labels are right."""
    scores = run(predict, [r for r in records if r.split == "val"], root, workers=2)
    parts = [s for s in scores if s.right is not None]
    dirt = [s for s in scores if s.clean is not None and s.clean.any()]
    if not parts or not dirt:
        raise DataError("teacher labels need validation images for parts and for soiling")
    curve = detection(np.sum([s.soiled for s in dirt], axis=0), np.sum([s.clean for s in dirt], axis=0))
    found = Cutoffs(
        part_confidence=_confidence_for(
            np.sum([s.right for s in parts], axis=0), np.sum([s.wrong for s in parts], axis=0), PART_ACCURACY
        ),
        clean_below=float(curve.threshold[int(np.searchsorted(curve.recall, 1 - CLEAN_MISSES))]),
        soiled_above=curve.at_false_alarm(SOILED_FALSE_ALARMS)[1],
    )
    log.info("teacher cut-offs: %s", found)
    return found


def relabel(checkpoint: Path, datasets: Sequence[str], root: Path) -> Path:
    """Fill the training images of ``datasets`` and return the folder of the new manifests."""
    device = pick_device("auto")
    model, facts = load_model(checkpoint, device)
    predict = TeacherPredictor(model, device)
    name: str = facts["config"].name
    records = {d: read_manifest(root / "manifests" / f"{d}.jsonl") for d in datasets}
    cutoffs = choose_cutoffs(predict, [r for group in records.values() for r in group], root)
    target = root / "manifests" / name
    target.mkdir(parents=True, exist_ok=True)
    for dataset, group in records.items():
        filled = fill_missing_labels(predict, group, root, f"processed/{name}", cutoffs)
        write_manifest(filled, target / f"{dataset}.jsonl")
        log.info("%s: teacher labels written", dataset)
    origin = {
        "checkpoint_sha256": sha256_file(checkpoint),
        "track": facts["track"],
        "datasets": facts["datasets"],
        "cutoffs": asdict(cutoffs),
    }
    (target / "teacher.json").write_text(json.dumps(origin, indent=2), encoding="utf-8")
    return target
