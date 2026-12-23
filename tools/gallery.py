"""Draws the photos a model handles worst, beside their labels. Run: python tools/gallery.py --help"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from facadeseg_rt.data.manifest import Record, read_manifest
from facadeseg_rt.evaluate import ImageScore, run, soiled_iou
from facadeseg_rt.images import Rgb, read_mask, read_rgb, write_rgb
from facadeseg_rt.metrics import class_scores
from facadeseg_rt.report import states
from facadeseg_rt.runtime import Engine
from facadeseg_rt.taxonomy import IGNORE, PART_COLOURS, SOILED_COLOUR, UNSURE_COLOUR, Part, Soiling

HEIGHT = 420
MISSED = PART_COLOURS[Part.WINDOW]


def _value(score: ImageScore, task: str, threshold: float) -> float:
    if task == "parts" and score.parts is not None:
        return class_scores(score.parts).mean_iou
    if task == "soiling" and score.soiled is not None and score.clean is not None:
        return soiled_iou(np.stack([score.soiled, score.clean]), threshold)
    return float("nan")


def _paint(image: Rgb, masks: Sequence[tuple[NDArray[np.bool_], tuple[int, int, int]]]) -> Rgb:
    out = image.astype(np.float32)
    for mask, colour in masks:
        out[mask] = 0.45 * out[mask] + 0.55 * np.array(colour, np.float32)
    return out.astype(np.uint8)


def draw(record: Record, root: Path, engine: Engine, task: str, value: float) -> Rgb:
    image = read_rgb(root / record.image)
    maps = engine.predict(image).resized(*image.shape[:2])
    truth = read_mask(root / str(getattr(record, task)))
    if task == "parts":
        shown = [
            _paint(image, [(mask == part, colour) for part, colour in PART_COLOURS.items()])
            for mask in (truth, maps.part)
        ]
        titles = ["photo", "label", "prediction"]
    else:
        said, dirty = states(maps, engine.info).soiled, truth == Soiling.SOILED
        known = truth != IGNORE
        marks = [
            (said & dirty, SOILED_COLOUR),
            (said & ~dirty & known, UNSURE_COLOUR),
            (dirty & ~said, MISSED),
        ]
        shown = [_paint(image, [(dirty, SOILED_COLOUR)]), _paint(image, marks)]
        titles = ["photo", "label", "red: found, amber: false alarm, blue: missed"]
    tiles = []
    for panel, title in zip([image, *shown], titles, strict=True):
        size = (round(panel.shape[1] * HEIGHT / panel.shape[0]), HEIGHT)
        tile = np.asarray(cv2.resize(panel, size, interpolation=cv2.INTER_AREA), np.uint8)
        bar = np.full((30, size[0], 3), 255, np.uint8)
        cv2.putText(bar, title, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1, cv2.LINE_AA)
        tiles.append(np.vstack([tile, bar]))
    cv2.putText(tiles[0], f"{record.id}  IoU {value:.2f}", (70, HEIGHT + 20), 0, 0.45, (30, 30, 30), 1)
    return np.hstack(tiles)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--task", choices=["parts", "soiling"], required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--ids", nargs="*", help="draw these photos instead of the worst ones")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    engine = Engine(args.weights)
    records = [
        r for r in read_manifest(args.data / "manifests" / f"{args.dataset}.jsonl") if r.split == args.split
    ]
    by_id = {r.id: r for r in records}
    if args.ids:
        records = [by_id[i] for i in args.ids]
    scores = run(engine.predict, records, args.data)
    ranked = sorted(
        (v, s.id) for s in scores if not np.isnan(v := _value(s, args.task, engine.info.soiled_above))
    )
    for number, (value, name) in enumerate(ranked[: args.count], 1):
        path = args.out / f"{args.task}-{args.dataset}-{number}.jpg"
        write_rgb(path, draw(by_id[name], args.data, engine, args.task, value), quality=86)
        print(f"{path}  {name}  IoU {value:.3f}")


if __name__ == "__main__":
    main()
