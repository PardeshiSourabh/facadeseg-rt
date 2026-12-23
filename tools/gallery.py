"""Draws the photos a model handles worst, beside their labels. Run: python tools/gallery.py --help"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from facadeseg_rt.data.manifest import Record, read_manifest
from facadeseg_rt.evaluate import ImageScore, run, soiled_iou
from facadeseg_rt.images import Rgb, read_mask, read_rgb, write_rgb
from facadeseg_rt.metrics import class_scores
from facadeseg_rt.report import states
from facadeseg_rt.runtime import Engine
from facadeseg_rt.taxonomy import IGNORE, PART_COLOURS, SOILED_COLOUR, UNSURE_COLOUR, Part, Soiling
from figures import beside, paint, titled

HEIGHT = 400
MISSED = PART_COLOURS[Part.WINDOW]


def rank(scores: Sequence[ImageScore], task: str, threshold: float) -> list[tuple[float, str]]:
    """Overlap with the label and the photo's name, worst first. Photos without labelled dirt are left out."""

    def value(score: ImageScore) -> float:
        if task == "parts" and score.parts is not None:
            return class_scores(score.parts).mean_iou
        if task == "soiling" and score.soiled is not None and score.clean is not None and score.soiled.any():
            return soiled_iou(np.stack([score.soiled, score.clean]), threshold)
        return float("nan")

    return sorted((v, s.id) for s in scores if not np.isnan(v := value(s)))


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
    else:
        said, dirty = states(maps, engine.info).soiled, truth == Soiling.SOILED
        label = paint(image, [(dirty, SOILED_COLOUR)])
        wrong = said & ~dirty & (truth != IGNORE)
        answer = paint(
            image, [(said & dirty, SOILED_COLOUR), (wrong, UNSURE_COLOUR), (dirty & ~said, MISSED)]
        )
        keys = [(SOILED_COLOUR, "found"), (UNSURE_COLOUR, "not in the label"), (MISSED, "missed")]
    return beside(
        [
            titled(image, title, HEIGHT),
            titled(label, "Published Label", HEIGHT),
            titled(answer, "Model", HEIGHT, keys),
        ]
    )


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
    ranked = rank(scores, args.task, engine.info.soiled_above)
    for number, (value, name) in enumerate(ranked[: args.count], 1):
        path = args.out / f"{args.task}-{args.dataset}-{number}.jpg"
        write_rgb(path, draw(by_id[name], args.data, engine, args.task, f"Overlap {value:.0%}"), quality=86)
        print(f"{path}  {name}  IoU {value:.3f}")


if __name__ == "__main__":
    main()
