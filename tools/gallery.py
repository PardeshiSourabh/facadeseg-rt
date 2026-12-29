"""Draws the photos a model handles worst, beside their labels. Run: python tools/gallery.py --help"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from facadeseg_rt.data.manifest import Record, read_manifest
from facadeseg_rt.evaluate import ImageScore, run, soiled_iou
from facadeseg_rt.images import Rgb, read_mask, read_rgb, write_rgb
from facadeseg_rt.metrics import BINS, class_scores
from facadeseg_rt.paths import DATA
from facadeseg_rt.report import states
from facadeseg_rt.runtime import Engine
from facadeseg_rt.taxonomy import IGNORE, PART_COLOURS, SOILED_COLOUR, UNSURE_COLOUR, Part, Soiling
from figures import beside, paint, titled

HEIGHT = 400
MISSED = PART_COLOURS[Part.WINDOW]
DAMAGE = (35, 39, 46)  # peeling, erosion and cracks, which count neither for nor against a model


def rank(scores: Sequence[ImageScore], task: str, threshold: float) -> list[tuple[float, str]]:
    """Overlap with the label and the photo's name, worst first. Photos without labelled dirt are left out.

    Many photos can share an overlap of zero. Among those, the one with the most wrong pixels is the worst.
    """
    cut, found = round(threshold * BINS), []
    for s in scores:
        if task == "parts" and s.parts is not None:
            found.append((class_scores(s.parts).mean_iou, int(np.trace(s.parts) - s.parts.sum()), s.id))
        if task == "soiling" and s.soiled is not None and s.clean is not None and s.soiled.any():
            wrong = int(s.soiled[:cut].sum() + s.clean[cut:].sum())
            found.append((soiled_iou(np.stack([s.soiled, s.clean]), threshold), -wrong, s.id))
    return [(overlap, name) for overlap, _, name in sorted(found)]


def draw(record: Record, root: Path, engine: Engine, task: str, title: str) -> Rgb:
    """The photo, its label and the model's answer."""
    image = read_rgb(root / record.image)
    maps = engine.predict(image).resized(*image.shape[:2])
    truth = read_mask(root / str(getattr(record, task)))
    if task == "parts":
        label, answer = (
            paint(image, [(mask == part, colour) for part, colour in PART_COLOURS.items()])
            for mask in (truth, maps.part)
        )
        keys = [(colour, part.name.lower()) for part, colour in PART_COLOURS.items()]
        label_keys = []
    else:
        said, dirty, damaged = states(maps, engine.info).soiled, truth == Soiling.SOILED, truth == IGNORE
        label = paint(image, [(dirty, SOILED_COLOUR), (damaged, DAMAGE)])
        answer = paint(
            image,
            [
                (said & dirty, SOILED_COLOUR),
                (said & (truth == Soiling.CLEAN), UNSURE_COLOUR),
                (said & damaged, DAMAGE),
                (dirty & ~said, MISSED),
            ],
        )
        label_keys = [(SOILED_COLOUR, "dirt"), (DAMAGE, "damage")]
        keys = [(SOILED_COLOUR, "found"), (MISSED, "missed"), (UNSURE_COLOUR, "not in the label")]
    return beside(
        [
            titled(image, title, HEIGHT),
            titled(label, "Label", HEIGHT, label_keys),
            titled(answer, "Model", HEIGHT, keys),
        ]
    )


def largest_false_alarms(
    records: Sequence[Record], root: Path, engine: Engine, count: int
) -> list[tuple[float, str, tuple[int, int, int, int]]]:
    """The largest areas marked as dirty where the label says clean, at most one per photo.

    Returns the share of the photo, the photo's name and a box around the area.
    """
    found = []
    for record in records:
        image, truth = read_rgb(root / record.image), read_mask(root / str(record.soiling))
        said = states(engine.predict(image).resized(*truth.shape), engine.info).soiled
        # Thin links between separate spots are cut first.
        wrong = cv2.morphologyEx(
            (said & (truth == Soiling.CLEAN)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
        )
        _, _, stats, _ = cv2.connectedComponentsWithStats(wrong, connectivity=8)
        if len(stats) > 1:
            left, top, width, height, area = (int(v) for v in max(stats[1:], key=lambda s: s[4]))
            found.append((area / truth.size, record.id, (left, top, width, height)))
    return sorted(found, reverse=True)[:count]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--task", choices=["parts", "soiling"], required=True)
    parser.add_argument("--data", type=Path, default=DATA)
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
    ranked = rank(scores, args.task, engine.info.soiled_above)
    for number, (value, name) in enumerate(ranked[: args.count], 1):
        path = args.out / f"{args.task}-{args.dataset}-{number}.jpg"
        write_rgb(path, draw(by_id[name], args.data, engine, args.task, f"Overlap {value:.0%}"), quality=86)
        print(f"{path}  {name}  IoU {value:.3f}")


if __name__ == "__main__":
    main()
