"""Checks that faster versions of a model still give the same answers. Run with --help."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from facadeseg_rt import evaluate
from facadeseg_rt.data.manifest import read_manifest
from facadeseg_rt.images import Rgb
from facadeseg_rt.metrics import class_scores, detection
from facadeseg_rt.paths import DATA
from facadeseg_rt.runtime import Engine, Prediction
from steadiness import dirt_state

FRAME = (576, 1024)


@dataclass
class Beside:
    """Answers with ``other``, and notes how far each answer is from the original model on the processor."""

    original: Engine
    other: Engine
    notes: list[tuple[float, float, float, float]] = field(default_factory=list)

    def __call__(self, image: Rgb) -> Prediction:
        expected, found = self.original.predict(image), self.other.predict(image)
        gap = np.abs(expected.soiling - found.soiling)
        same_dirt = dirt_state(expected, self.original.info) == dirt_state(found, self.original.info)
        self.notes.append(
            (
                float((expected.part == found.part).mean()),
                float(same_dirt.mean()),
                float(gap.mean()),
                float(gap.max()),
            )
        )
        return found


def milliseconds(engines: Sequence[Engine], turns: int = 10, frames: int = 30) -> list[dict[str, float]]:
    """Time for the network alone, on frames of a widescreen video.

    A graphics card changes its own clock speed from one second to the next. So the engines take turns, and
    only the fastest tenth of the runs, done at full speed, is fit for comparing them.
    """
    frame = np.random.default_rng(0).integers(0, 256, (*FRAME, 3), np.uint8)
    spent: list[list[float]] = [[] for _ in engines]
    for turn in range(turns + 1):
        for engine, times in zip(engines, spent, strict=True):
            for _ in range(frames):
                started = time.perf_counter()
                engine.infer(frame)
                if turn:  # the first one includes setup in the driver
                    times.append((time.perf_counter() - started) * 1000)
    return [{f"p{q}": round(float(np.percentile(times, q)), 2) for q in (10, 50, 95)} for times in spent]


def compare(original: Engine, engine: Engine, data: Path) -> dict[str, Any]:
    beside = Beside(original, engine)
    found = {}
    for name in ("hznu", "bfdd"):
        photos = [r for r in read_manifest(data / "manifests" / f"{name}.jsonl") if r.split == "test"]
        found[name] = evaluate.run(beside, photos, data)
    dirt = detection(*evaluate.soiling_curve(found["bfdd"]))
    parts = np.sum([s.parts for s in found["hznu"]], axis=0)
    same_part, same_dirt, mean_gap, largest_gap = zip(*beside.notes, strict=True)
    return {
        "device": engine.device,
        "file": engine.path.name,
        "photos": len(beside.notes),
        "same_part": round(float(np.mean(same_part)), 5),
        "same_dirt_state": round(float(np.mean(same_dirt)), 5),
        "mean_gap": round(float(np.mean(mean_gap)), 5),
        "largest_gap": round(max(largest_gap), 4),
        "parts_miou": round(class_scores(parts).mean_iou, 4),
        "dirt_recall_at_2_percent": round(dirt.at_false_alarm(0.02)[0], 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--eight-bit", type=Path, help="copy made by tools/quantize.py")
    parser.add_argument("--devices", nargs="+", default=["cuda", "tensorrt"])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    original = Engine(args.weights, "cpu")
    faster = [Engine(args.weights, device) for device in args.devices]
    if args.eight_bit:
        faster.append(Engine(args.eight_bit, args.devices[-1]))
    result = [compare(original, engine, args.data) for engine in (original, *faster)]
    for found, spent in zip(result, milliseconds([original]) + milliseconds(faster), strict=True):
        found["network_ms"] = spent
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
