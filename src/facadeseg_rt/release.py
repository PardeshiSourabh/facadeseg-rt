"""Prepares a trained checkpoint for release: calibrate, choose thresholds, export, check."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from facadeseg_rt.calibrate import fit
from facadeseg_rt.data.manifest import Record, read_manifest
from facadeseg_rt.download import sha256_file
from facadeseg_rt.evaluate import Predictor, run, soiling_curve
from facadeseg_rt.export import compare, export, weights_licence
from facadeseg_rt.images import read_rgb
from facadeseg_rt.metrics import Counts, detection
from facadeseg_rt.registry import Track, enforce, load_registry
from facadeseg_rt.runtime import Engine, ModelInfo
from facadeseg_rt.train import load_model, pick_device, torch_predictor

log = logging.getLogger(__name__)
FALSE_ALARM_RATE = 0.02
MISS_RATE = 0.15
MIN_CONFIDENCE = 0.6


def choose_thresholds(positive: Counts, negative: Counts) -> tuple[float, float]:
    """Dirt is claimed at a fixed false-alarm rate, and ruled out only where few dirty pixels are lost."""
    curve = detection(positive, negative)
    _, upper = curve.at_false_alarm(FALSE_ALARM_RATE)
    lower = float(curve.threshold[int(np.searchsorted(curve.recall, 1 - MISS_RATE))])
    return round(upper, 3), round(min(lower, upper), 3)


def tune(predict: Predictor, records: Sequence[Record], root: Path) -> tuple[float, float]:
    """Thresholds from validation images that carry both dirty and clean labels."""
    scores = run(predict, [r for r in records if r.soiling], root)
    return choose_thresholds(*soiling_curve([s for s in scores if s.clean is not None and s.clean.any()]))


def export_checkpoint(
    checkpoint: Path, out: Path, data: Path, registry: Path, version: str
) -> dict[str, Any]:
    device = pick_device("auto")
    model, facts = load_model(checkpoint, device)
    config = facts["config"]
    known = load_registry(registry)
    datasets = tuple(facts["datasets"])
    enforce(Track(facts["track"]), known, datasets, config.test)
    held_out: list[Record] = []
    for name in datasets:
        held_out += [r for r in read_manifest(data / "manifests" / f"{name}.jsonl") if r.split == "val"]
    scaling = fit(model, device, config.side, held_out, data)
    upper, lower = tune(torch_predictor(model, device, config.side, scaling), held_out, data)
    info = ModelInfo(
        version=version,
        track=facts["track"],
        licence=weights_licence(datasets, known),
        datasets=datasets,
        soiled_above=upper,
        clean_below=lower,
        min_confidence=MIN_CONFIDENCE,
        side=config.side,
    )
    module = export(model, info, out, scaling)
    engine = Engine(out, "cpu")
    images = [read_rgb(data / r.image) for r in held_out[:: max(1, len(held_out) // 12)]]
    parity = compare(module, engine, images, config.side)
    parity.check()
    return {
        "file": str(out),
        "sha256": sha256_file(out),
        "info": asdict(info),
        "calibration": asdict(scaling),
        "parity": asdict(parity),
    }
