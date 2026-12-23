"""Makes every picture in the README from one model file. Run: python tools/make_media.py --help"""

from __future__ import annotations

import argparse
import io
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from facadeseg_rt import FacadeSegmenter
from facadeseg_rt.data.manifest import read_manifest
from facadeseg_rt.download import fetch
from facadeseg_rt.evaluate import run
from facadeseg_rt.images import Rgb, read_rgb
from facadeseg_rt.inspection import inspect
from facadeseg_rt.registry import SourceFile
from facadeseg_rt.report import overlay
from facadeseg_rt.smoothing import Smoother
from facadeseg_rt.taxonomy import PART_COLOURS, SOILED_COLOUR, UNSURE_COLOUR, Part
from facadeseg_rt.video import VideoReader
from figures import beside, stacked, titled
from gallery import draw, rank

OUT = Path(__file__).parents[1] / "docs" / "media"
# "Bhimganj High School-Drone Shot" by MD Abu Siyam, CC BY 4.0. No dataset used for training contains it.
FOOTAGE = SourceFile(
    "https://upload.wikimedia.org/wikipedia/commons/a/af/Bhimganj_High_School-Drone_Shot.webm",
    "footage/school.webm",
    "85b9315675cded0af9fd1d0162b53b5fa1b50e19d5381a90bd241cc8616eddca",
)
SECONDS, FPS, HEIGHT = 10, 12, 270
LARGEST = 4_800_000  # bytes, so that the README loads quickly
KEYS = [
    (PART_COLOURS[Part.WINDOW], "window"),
    (PART_COLOURS[Part.DOOR], "door"),
    (SOILED_COLOUR, "dirty"),
    (UNSURE_COLOUR, "look closer"),
]


def save_photo(path: Path, image: Rgb) -> None:
    Image.fromarray(image).save(path, quality=88, optimize=True)


def make_demo(segmenter: FacadeSegmenter, video: Path) -> None:
    """The video beside its result. Every frame is processed, because smoothing needs them all."""
    smoother, frames = Smoother(), []
    with VideoReader(video) as reader:
        for index, frame in enumerate(reader):
            if index >= SECONDS * reader.fps:
                break
            maps = smoother(frame, segmenter.predict(frame).maps)
            if index % (reader.fps / FPS) < 1:
                shown = overlay(frame, maps, segmenter.info)
                panels = [titled(frame, "Drone Video", HEIGHT), titled(shown, "Result", HEIGHT, KEYS)]
                frames.append(Image.fromarray(beside(panels)))
    frames[len(frames) // 4].save(OUT / "demo-still.jpg", quality=88, optimize=True)
    for quality in range(70, 9, -10):
        buffer = io.BytesIO()
        frames[0].save(
            buffer,
            "WEBP",
            save_all=True,
            append_images=frames[1:],
            duration=round(1000 / FPS),
            loop=0,
            quality=quality,
            method=4,
        )
        if buffer.tell() <= LARGEST:
            break
    (OUT / "demo.webp").write_bytes(buffer.getvalue())


def make_map(segmenter: FacadeSegmenter, video: Path) -> None:
    with tempfile.TemporaryDirectory() as folder:
        inspect(segmenter, video, Path(folder))
        image = Image.fromarray(read_rgb(Path(folder) / "map_overlay.jpg"))
    image.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
    save_photo(OUT / "map.jpg", np.asarray(image))


def make_examples(segmenter: FacadeSegmenter, data: Path) -> list[str]:
    """Test photos chosen by rank and not by eye: the best tenth, the middle and the worst tenth."""
    records = {r.id: r for r in read_manifest(data / "manifests" / "bfdd.jsonl") if r.split == "test"}
    ranked = rank(
        run(segmenter.engine.predict, list(records.values()), data), "soiling", segmenter.info.soiled_above
    )
    places = [("Best Tenth", 0.9), ("Middle", 0.5), ("Worst Tenth", 0.1)]
    chosen = [(title, *ranked[round(q * (len(ranked) - 1))]) for title, q in places]
    rows = [
        draw(records[name], data, segmenter.engine, "soiling", f"{title}, overlap {value:.0%}")
        for title, value, name in chosen
    ]
    save_photo(OUT / "examples.jpg", stacked(rows))
    return [name for _, _, name in chosen]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="model file, by default the released one")
    parser.add_argument("--data", type=Path, default=Path("data"), help="needs the prepared BFDD dataset")
    args = parser.parse_args()
    segmenter = FacadeSegmenter(args.weights)
    video = fetch(FOOTAGE, args.data)
    OUT.mkdir(parents=True, exist_ok=True)
    make_demo(segmenter, video)
    make_map(segmenter, video)
    chosen = make_examples(segmenter, args.data)
    made = {
        "model": segmenter.info.version,
        "footage": FOOTAGE.url,
        "footage_sha256": FOOTAGE.sha256,
        "examples": chosen,
    }
    (OUT / "source.json").write_text(json.dumps(made, indent=2) + "\n", encoding="utf-8")
    for path in sorted(OUT.iterdir()):
        print(f"{path}  {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
