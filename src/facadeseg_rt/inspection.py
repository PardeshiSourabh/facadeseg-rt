"""Builds the cleaning plan: one stitched map per facade and a ranked list of dirty areas."""

from __future__ import annotations

import csv
import json
import logging
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from facadeseg_rt.errors import InputError
from facadeseg_rt.images import Rgb, write_raw, write_rgb
from facadeseg_rt.mapping import FacadeMap, View, build_map
from facadeseg_rt.predict import FacadeSegmenter, open_image
from facadeseg_rt.report import SCHEMA_VERSION, Region, States, about, overlay, regions, states, summarise
from facadeseg_rt.taxonomy import IGNORE, Soiling
from facadeseg_rt.video import VIDEO_SUFFIXES, VideoReader

log = logging.getLogger(__name__)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def image_files(folder: Path) -> list[Path]:
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise InputError(f"No images found in {folder}")
    return files


def read_views(segmenter: FacadeSegmenter, source: Path, every: float = 0.5) -> Iterator[View]:
    def view(name: str, image: Rgb, seconds: float | None) -> View:
        maps = segmenter.predict(image).maps
        height, width = maps.part.shape
        small = np.asarray(cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA), np.uint8)
        return View(name, small, maps, seconds)

    if source.is_dir():
        for path in image_files(source):
            yield view(path.name, open_image(path), None)
    elif source.suffix.lower() in VIDEO_SUFFIXES:
        with VideoReader(source) as reader:
            gap = max(1, round(reader.fps * every))
            for index, frame in enumerate(reader):
                if index % gap == 0:
                    yield view(f"{index / reader.fps:.2f}s", frame, index / reader.fps)
    else:
        yield view(source.name, open_image(source), None)


def best_view(region: Region, facade: FacadeMap) -> str:
    """The view that shows this region closest to the middle of its frame."""
    left, top, width, height = region.box
    centre = np.array([left + width / 2, top + height / 2])
    distance = {name: float(np.hypot(*(np.mean(o, axis=0) - centre))) for name, o in facade.outlines.items()}
    return min(distance, key=lambda name: distance[name])


def state_mask(found: States) -> NDArray[np.uint8]:
    """0 clean, 1 soiled, 255 undecided or not judged."""
    mask = np.full(found.assessed.shape, IGNORE, np.uint8)
    mask[found.assessed] = Soiling.CLEAN
    mask[found.soiled] = Soiling.SOILED
    mask[found.unsure] = IGNORE
    return mask


def inspect(segmenter: FacadeSegmenter, source: Path, out: Path, every: float = 0.5) -> dict[str, Any]:
    """Inspect a photo, a folder of photos or a video, and write the plan to ``out``.

    Memory use depends on the size of the facade, not on the length of the video.
    """
    if not source.exists():
        raise InputError(f"File not found: {source}")
    info = segmenter.info
    views: list[dict[str, Any]] = []

    def recorded() -> Iterator[View]:
        for number, view in enumerate(read_views(segmenter, source, every), 1):
            shares = summarise(view.maps, states(view.maps, info))
            image = f"views/{number:04}.jpg"
            write_rgb(out / image, overlay(view.image, view.maps, info), 80)
            views.append(
                {
                    "name": view.name,
                    "seconds": view.seconds,
                    "image": image,
                    "soiled_share": shares.soiled_share,
                    "unsure_share": shares.unsure_share,
                }
            )
            yield view

    facade = build_map(recorded())
    if facade.groups > 1:
        log.warning(
            "Not all views fit together. The map shows %d separate pieces, and a place may be on two of them",
            facade.groups,
        )
    if facade.skipped:
        log.warning("%d video frames fit nowhere and are not on the map", len(facade.skipped))
    found = states(facade.maps, info)
    ranked = regions(facade.maps, found)
    height, width = facade.maps.part.shape
    plan = {
        "schema_version": SCHEMA_VERSION,
        "source": source.name,
        "width": width,
        "height": height,
        **about(info),
        "summary": asdict(summarise(facade.maps, found)),
        "regions": [{**asdict(r), "best_view": best_view(r, facade)} for r in ranked],
        "views": [{**v, "outline": facade.outlines.get(v["name"])} for v in views],
    }
    write_rgb(out / "map.jpg", facade.image)
    write_rgb(out / "map_overlay.jpg", number_regions(overlay(facade.image, facade.maps, info), ranked[:20]))
    write_raw(out / "map_parts.png", facade.maps.part)
    write_raw(out / "map_soiling.png", state_mask(found))
    write_raw(out / "map_heat.png", np.asarray(facade.maps.soiling * found.assessed * 255, np.uint8))
    (out / "inspection.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    with (out / "cleaning_list.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            ["rank", "part", "share_of_facade", "soiling", "left", "top", "width", "height", "best_view"]
        )
        for r in ranked:
            writer.writerow([r.rank, r.part, r.share_of_facade, r.soiling, *r.box, best_view(r, facade)])
    return plan


def number_regions(image: Rgb, ranked: list[Region]) -> Rgb:
    out = image.copy()
    size = max(0.4, max(image.shape[:2]) / 2200)
    line = max(1, round(size * 2))
    # Where areas crowd together, the most important number stays readable.
    for r in reversed(ranked):
        left, top, width, height = r.box
        cv2.rectangle(out, (left, top), (left + width, top + height), (255, 255, 255), line)
        text, _ = cv2.getTextSize(str(r.rank), cv2.FONT_HERSHEY_SIMPLEX, size, line)
        cv2.rectangle(out, (left, top - text[1] - 8), (left + text[0] + 8, top), (255, 255, 255), -1)
        at = (left + 4, top - 4)
        cv2.putText(out, str(r.rank), at, cv2.FONT_HERSHEY_SIMPLEX, size, (20, 20, 20), line, cv2.LINE_AA)
    return out
