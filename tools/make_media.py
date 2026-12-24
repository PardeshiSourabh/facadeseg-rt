"""Makes every picture in the README from one model file. Run: python tools/make_media.py --help"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from facadeseg_rt import FacadeSegmenter
from facadeseg_rt.data.manifest import Record, read_manifest
from facadeseg_rt.evaluate import run
from facadeseg_rt.images import Rgb, read_rgb
from facadeseg_rt.inspection import best_view, image_files, number_regions
from facadeseg_rt.mapping import UNSEEN, View, build_map
from facadeseg_rt.report import overlay, regions, states
from facadeseg_rt.taxonomy import PART_COLOURS, SOILED_COLOUR, UNSURE_COLOUR, Part
from figures import INK, PAPER, beside, stacked, titled
from gallery import draw, largest_false_alarms, rank

OUT = Path(__file__).parents[1] / "docs" / "media"
# Photos taken one after the other along the edge of a roof, on a flight that is only used for testing.
FLIGHT = ("DJI_20250626183307_0064", "DJI_20250626183633_0085")
# One test photo with windows, clear dirt and places in doubt.
EXAMPLE = "DJI_20250626183307_0064"
BFDD = (
    "BFDD by Lai Wei, Hong Huang, Xiang Nie and Qian Wang, CC BY 4.0, https://doi.org/10.17632/9ych7czvyg.1"
)
HZNU = (
    "Hznu Facade by Shuchang Xu, Fan Wu, Junjie Cheng and Wenzhen Yang, CC BY 4.0, "
    "https://doi.org/10.1016/j.dib.2025.111950"
)
KEYS = [
    (PART_COLOURS[Part.WINDOW], "window"),
    (PART_COLOURS[Part.DOOR], "door"),
    (SOILED_COLOUR, "dirty"),
    (UNSURE_COLOUR, "look closer"),
]
WIDTH, MAP_WIDTH, LINE = 968, 590, 26  # pixels
STEP, HOLD = 330, 3200  # milliseconds


def save_photo(path: Path, image: Rgb) -> None:
    Image.fromarray(image).save(path, quality=88, optimize=True)


def _scaled(image: Rgb, width: int) -> Image.Image:
    height = round(image.shape[0] * width / image.shape[1])
    return Image.fromarray(image).resize((width, height), Image.Resampling.LANCZOS)


def make_demo(segmenter: FacadeSegmenter, photos: Path) -> None:
    """The flight photo by photo, beside the part of the finished map it has covered so far."""
    info, views = segmenter.info, []
    for path in image_files(photos):
        image = read_rgb(path)
        maps = segmenter.predict(image).maps
        size = (maps.part.shape[1], maps.part.shape[0])
        views.append(View(path.name, np.asarray(cv2.resize(image, size), np.uint8), maps))
    facade = build_map(views)
    ranked = regions(facade.maps, states(facade.maps, info))
    result = overlay(facade.image, facade.maps, info)
    finished = _scaled(number_regions(result, ranked[:20]), MAP_WIDTH)
    side = WIDTH - MAP_WIDTH - 16
    small, large = ImageFont.load_default(size=17), ImageFont.load_default(size=20)

    def sheet(right: Image.Image) -> tuple[Image.Image, ImageDraw.ImageDraw]:
        page = Image.new("RGB", (WIDTH, 2 * (side * 4 // 5 + LINE + 6)), PAPER)
        page.paste(right, (side + 16, 0))
        pen, x, y = ImageDraw.Draw(page), float(side + 16), right.height + 20
        for colour, name in KEYS:
            pen.rectangle((x, y - 7, x + 14, y + 7), colour)
            pen.text((x + 20, y), name, INK, small, "lm")
            x += 44 + pen.textlength(name, small)
        return page, pen

    frames, seen = [], np.zeros(facade.maps.part.shape, np.uint8)
    for number, view in enumerate(views, 1):
        cv2.fillConvexPoly(seen, np.round(facade.outlines[view.name]).astype(np.int32), 1)
        page, pen = sheet(_scaled(np.where(seen[..., None] > 0, result, np.uint8(UNSEEN)), MAP_WIDTH))
        top = 0
        for title, picture in (
            (f"Drone photo {number} of {len(views)}", view.image),
            ("Result", overlay(view.image, view.maps, info)),
        ):
            shown = _scaled(picture, side)
            page.paste(shown, (0, top))
            pen.text((0, top + shown.height + 4), title, INK, small)
            top += shown.height + LINE + 6
        frames.append(page)
    page, pen = sheet(finished)
    pen.text((0, 0), "Where to clean first", INK, large)
    names = [v.name for v in views]
    for number, r in enumerate(ranked[:12], 1):
        line = f"{r.rank}.  {r.part.capitalize()} in photo {names.index(best_view(r, facade)) + 1}"
        pen.text((0, 8 + number * LINE), line, INK, small)
    page.save(OUT / "demo-still.jpg", quality=90, optimize=True)
    frames[0].save(
        OUT / "demo.webp",
        save_all=True,
        append_images=[*frames[1:], page],
        duration=[STEP] * len(frames) + [HOLD],
        loop=0,
        quality=75,
        method=6,
    )


def make_example(segmenter: FacadeSegmenter, photo: Path) -> None:
    image = read_rgb(photo)
    shown = overlay(image, segmenter.predict(image).maps, segmenter.info)
    keys = [key for key in KEYS if key[1] != "door"]
    save_photo(OUT / "result.jpg", beside([titled(image, "Photo", 380), titled(shown, "Result", 380, keys)]))


def _tested(data: Path, dataset: str) -> list[Record]:
    return [r for r in read_manifest(data / "manifests" / f"{dataset}.jsonl") if r.split == "test"]


def make_galleries(segmenter: FacadeSegmenter, data: Path) -> dict[str, list[str]]:
    """Test photos chosen by rank and not by eye. Returns their names, so that a later model can be
    drawn on the same ones."""
    engine, chosen = segmenter.engine, {}
    for dataset, task in (("bfdd", "soiling"), ("hznu", "parts")):
        records = {r.id: r for r in _tested(data, dataset)}
        ranked = rank(run(engine.predict, list(records.values()), data), task, engine.info.soiled_above)
        galleries = {f"worst-{task}.jpg": [("Worst", *found) for found in ranked[:3]]}
        if task == "soiling":
            places = [("Best Tenth", 0.9), ("Middle", 0.5), ("Worst Tenth", 0.1)]
            galleries["examples.jpg"] = [
                (title, *ranked[round(q * (len(ranked) - 1))]) for title, q in places
            ]
        for file, photos in galleries.items():
            rows = [
                draw(records[name], data, engine, task, f"{title}, overlap {value:.0%}")
                for title, value, name in photos
            ]
            save_photo(OUT / file, stacked(rows))
            chosen[file] = [name for _, _, name in photos]
    return chosen


def make_disagreements(segmenter: FacadeSegmenter, data: Path) -> list[str]:
    """Where model and label disagree most, so that readers can judge which of the two is right."""
    records = {r.id: r for r in _tested(data, "bfdd")}
    found = largest_false_alarms(list(records.values()), data, segmenter.engine, 8)
    tiles: list[Rgb] = []
    for _, name, (left, top, width, height) in found:
        image = read_rgb(data / records[name].image).copy()
        cv2.rectangle(image, (left, top), (left + width, top + height), SOILED_COLOUR, 3)
        tiles.append(titled(image, f"Photo {len(tiles) + 1}", 300))
    save_photo(OUT / "disagreements.jpg", stacked([beside(tiles[i : i + 4]) for i in range(0, 8, 4)]))
    return [name for _, name, _ in found]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="model file, by default the released one")
    parser.add_argument("--data", type=Path, default=Path("data"), help="needs prepared BFDD and Hznu photos")
    args = parser.parse_args()
    segmenter = FacadeSegmenter(args.weights)
    photos = {Path(r.image).stem: args.data / r.image for r in _tested(args.data, "bfdd")}
    flight = args.data / "flight"
    shutil.rmtree(flight, ignore_errors=True)
    flight.mkdir()
    names = [n for n in sorted(photos) if FLIGHT[0] <= n <= FLIGHT[1]]
    for name in names:
        shutil.copy(photos[name], flight)
    OUT.mkdir(parents=True, exist_ok=True)
    make_demo(segmenter, flight)
    make_example(segmenter, photos[EXAMPLE])
    chosen = {"demo.webp": names, "result.jpg": [EXAMPLE], **make_galleries(segmenter, args.data)}
    chosen["disagreements.jpg"] = make_disagreements(segmenter, args.data)
    credit = {file: HZNU if file == "worst-parts.jpg" else BFDD for file in chosen}
    made = {"model": segmenter.info.version, "photos": chosen, "photos_from": credit}
    (OUT / "source.json").write_text(json.dumps(made, indent=2) + "\n", encoding="utf-8")
    for path in sorted(OUT.iterdir()):
        print(f"{path}  {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
