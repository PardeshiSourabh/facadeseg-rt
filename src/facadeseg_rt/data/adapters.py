"""One adapter per dataset. Each reads the publisher's files and yields the project's own classes."""

from __future__ import annotations

import io
import json
import math
import tarfile
import zipfile
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps

from facadeseg_rt.errors import DataError
from facadeseg_rt.taxonomy import IGNORE, Mask, Part, Soiling, remap

Rgb = NDArray[np.uint8]


@dataclass(slots=True)
class Loaded:
    image: Rgb
    parts: Mask | None = None
    soiling: Mask | None = None


@dataclass(frozen=True, slots=True)
class Item:
    """One image that has not been read yet. ``load`` runs in a worker, so it has to pickle."""

    key: str
    group: str
    view: str
    load: Callable[[], Loaded | None]
    split: str | None = None


Adapter = Callable[[Path], Iterator[Item]]


def _read_rgb(data: bytes, max_side: int) -> tuple[Rgb, float]:
    """Decode upright, shrink to ``max_side``, and return the scale that was applied."""
    with Image.open(io.BytesIO(data)) as raw:
        scale = min(1.0, max_side / max(raw.size))
        # Decoding a large JPEG straight to half size takes a quarter of the memory.
        raw.draft("RGB", (math.ceil(raw.width * scale), math.ceil(raw.height * scale)))
        image = np.asarray(ImageOps.exif_transpose(raw).convert("RGB"))
    left = max_side / max(image.shape[:2])
    if left < 1:
        image = cv2.resize(image, None, fx=left, fy=left, interpolation=cv2.INTER_AREA)
    return image, scale


def _fill(mask: Mask, polygon: NDArray[np.floating[Any]], value: int) -> None:
    # Four fractional bits keep window edges from drifting by a pixel when polygons are scaled down.
    cv2.fillPoly(mask, [np.round(polygon * 16).astype(np.int32)], int(value), lineType=cv2.LINE_8, shift=4)


HZNU_SIDE = 3072
# Drawn in this order. The sky polygon runs behind buildings, and trees and cars stand in front of them.
HZNU_LAYERS: dict[str, Part] = {
    "sky": Part.BACKGROUND,
    "building": Part.WALL,
    "window": Part.WINDOW,
    "door": Part.DOOR,
    "tree": Part.OBSTRUCTION,
    "car": Part.OBSTRUCTION,
}
HZNU_UNDEFINED = {"56"}  # one polygon in c_0134
HZNU_EXCLUDED = {"c_0310"}  # labels belong to a different framing of the photo


def _mark_ground(mask: Mask, image: Rgb) -> None:
    """Large unlabelled areas that reach the bottom edge are road, grass or fences.

    The authors also blacked out neighbouring buildings. Those pixels stay ignored.
    """
    size = max(3, max(mask.shape) // 68)
    kernel = np.ones((size, size), np.uint8)
    black = cv2.morphologyEx((image.max(axis=2) <= 6).astype(np.uint8), cv2.MORPH_OPEN, kernel)
    black = cv2.dilate(black, np.ones((size // 2, size // 2), np.uint8))
    free = ((mask == IGNORE) & (black == 0)).astype(np.uint8)
    # Pad so that opening does not erode the regions away from the frame they touch.
    padded = cv2.copyMakeBorder(free, size, size, size, size, cv2.BORDER_REPLICATE)
    opened = cv2.morphologyEx(padded, cv2.MORPH_OPEN, kernel)[size:-size, size:-size]
    _, regions = cv2.connectedComponents(opened)
    ground = np.setdiff1d(np.unique(regions[-1]), [0])
    mask[np.isin(regions, ground)] = Part.BACKGROUND
    mask[black == 1] = IGNORE


def _load_hznu(archive: Path, stem: str) -> Loaded:
    with zipfile.ZipFile(archive) as handle:
        image, scale = _read_rgb(handle.read(f"{stem}.jpg"), HZNU_SIDE)
        shapes = json.loads(handle.read(f"{stem}.json"))["shapes"]
    unknown = {s["label"] for s in shapes} - HZNU_LAYERS.keys() - HZNU_UNDEFINED
    if unknown:
        raise DataError(f"{stem}: labels {sorted(unknown)} are not mapped to any class")
    mask = np.full(image.shape[:2], IGNORE, np.uint8)
    for label, part in HZNU_LAYERS.items():
        for shape in shapes:
            if shape["label"] == label:
                _fill(mask, np.asarray(shape["points"], np.float64) * scale, part)
    _mark_ground(mask, image)
    for shape in shapes:
        if shape["label"] in HZNU_UNDEFINED:
            _fill(mask, np.asarray(shape["points"], np.float64) * scale, IGNORE)
    return Loaded(image, parts=mask)


def hznu(raw: Path) -> Iterator[Item]:
    archive = raw / "hznu/original.zip"
    with zipfile.ZipFile(archive) as handle:
        stems = sorted(n[:-4] for n in handle.namelist() if n.endswith(".jpg"))
    for stem in stems:
        key = stem.rpartition("/")[2]
        if key not in HZNU_EXCLUDED:
            view = "drone" if key.startswith("d") else "ground"
            yield Item(key, key, view, partial(_load_hznu, archive, stem))


# The archive has no class key. docs/dataset-audit.md explains how these IDs were identified.
BFDD_SOILING = {
    0: Soiling.CLEAN,
    1: IGNORE,  # crack
    2: IGNORE,  # erosion or whitish run marks
    3: IGNORE,  # hollow area
    4: IGNORE,  # peeling
    5: Soiling.SOILED,
}
# Whole flights go to one split. The test flight is on a day of its own.
BFDD_FLIGHTS = (
    ("20250624", "0624", "train"),
    ("202506251", "0625a", "train"),
    ("20250626", "0626", "test"),
    ("20250628", "0628", "val"),
)
BFDD_FLIGHT_BREAK = 183000  # on 25 June the second flight starts at 18:38


def bfdd_flight(name: str) -> tuple[str, str]:
    _, stamp, _ = name.split("_")
    if stamp.startswith("20250625") and int(stamp[8:]) > BFDD_FLIGHT_BREAK:
        return "0625b", "val"
    for prefix, flight, split in BFDD_FLIGHTS:
        if stamp.startswith(prefix):
            return flight, split
    raise DataError(f"{name}: capture date does not belong to a known flight")


def _load_bfdd(folder: Path, name: str) -> Loaded:
    image, _ = _read_rgb((folder / f"RGB/{name}.JPG").read_bytes(), 640)
    labels = cv2.imread(str(folder / f"Label/{name}.png"), cv2.IMREAD_UNCHANGED)
    if labels is None or labels.shape != image.shape[:2]:
        raise DataError(f"{name}: label is missing or has the wrong size")
    return Loaded(image, soiling=remap(labels, BFDD_SOILING, name))


def bfdd(raw: Path) -> Iterator[Item]:
    folder = raw / "bfdd/Dataset_1x"
    if not folder.exists():
        with tarfile.open(raw / "bfdd/BFDD_1x_20260408.tar.gz") as archive:
            archive.extractall(folder.parent, filter="data")
    for path in sorted((folder / "RGB").glob("*.JPG")):
        flight, split = bfdd_flight(path.stem)
        yield Item(path.stem, flight, "drone", partial(_load_bfdd, folder, path.stem), split)


CIF_SIDE = 2048
# Dark staining is visible in these photos but never labelled, so anything unlabelled is ignored.
CIF_SOILING = {
    1: Soiling.SOILED,  # algae
    4: Soiling.SOILED,  # mineral deposits along cracks
    5: Soiling.SOILED,  # rust
    2: IGNORE,  # crack
    3: IGNORE,  # net-crack
    6: IGNORE,  # spalling
}


@lru_cache(maxsize=1)
def _cif_rows(shard: Path, row_group: int) -> Any:
    """Neighbouring photos share a block of the file, so the last block is kept."""
    import pyarrow.parquet as pq

    return pq.ParquetFile(shard).read_row_group(row_group, columns=["image", "width", "objects"])


def _load_cif(shard: Path, row_group: int, row: int) -> Loaded | None:
    import pyarrow as pa

    record = _cif_rows(shard, row_group).slice(row, 1).to_pylist()[0]
    # Arrow keeps memory it no longer needs, which adds up to gigabytes over several workers.
    pa.default_memory_pool().release_unused()
    image, _ = _read_rgb(record["image"]["bytes"], CIF_SIDE)
    scale = image.shape[1] / record["width"]
    objects = record["objects"]
    unknown = set(objects["category_id"]) - CIF_SOILING.keys()
    if unknown:
        raise DataError(f"{shard.name}: categories {sorted(unknown)} are not mapped to any class")
    mask = np.full(image.shape[:2], IGNORE, np.uint8)
    pairs = list(zip(objects["category_id"], objects["segmentation"], strict=True))
    # Damage is drawn last: rust on an exposed bar inside spalling is not dirt to be cleaned.
    for category, polygons in sorted(pairs, key=lambda p: CIF_SOILING[p[0]]):
        for polygon in polygons:
            _fill(mask, np.asarray(polygon, np.float64).reshape(-1, 2) * scale, CIF_SOILING[category])
    return Loaded(image, soiling=mask) if (mask == Soiling.SOILED).any() else None


# The published splits share bridges, so whole source collections are assigned here instead.
CIF_SPLITS = {
    "Copenhagen municipality": "train",
    "Sund & Bælt": "train",
    "Sund & Bælt anchorage": "train",
    "Defects in the wild v1": "val",
    "Defects in the wild V2": "val",
    "Trafikverket": "test",
    "Trafikverket R11/R12": "test",
}


def cif(raw: Path) -> Iterator[Item]:
    import pyarrow.parquet as pq

    for shard in sorted((raw / "cif").glob("*.parquet")):
        published = shard.name.partition("_")[0]
        file = pq.ParquetFile(shard)
        for index in range(file.num_row_groups):
            table = file.read_row_group(
                index, columns=["image_id", "source_collection", "objects.category_id"]
            )
            for row, r in enumerate(table.to_pylist()):
                if any(CIF_SOILING.get(c) == Soiling.SOILED for c in r["objects"]["category_id"]):
                    group = r["source_collection"]
                    if group not in CIF_SPLITS:
                        raise DataError(f"{shard.name}: collection {group!r} has no split")
                    load = partial(_load_cif, shard, index, row)
                    yield Item(f"{published}-{r['image_id']}", group, "mixed", load, CIF_SPLITS[group])


# One facade is labelled in each photo, and its neighbours count as background although they are buildings
# too. So nothing outside that facade is scored. Balconies, blinds and shop fronts mix glass, wall and signs,
# and the training labels treat them differently, so they are left out as well.
CMP_PARTS = {
    1: IGNORE,  # background
    2: Part.WALL,
    3: Part.WINDOW,
    4: Part.DOOR,
    5: Part.WALL,  # cornice
    6: Part.WALL,  # sill
    7: IGNORE,  # balcony
    8: IGNORE,  # blind
    9: Part.WALL,  # decoration
    10: Part.WALL,  # molding
    11: Part.WALL,  # pillar
    12: IGNORE,  # shop
}


def _load_cmp(archive: Path, stem: str) -> Loaded:
    with zipfile.ZipFile(archive) as handle:
        image, _ = _read_rgb(handle.read(f"{stem}.jpg"), 1024)
        with Image.open(io.BytesIO(handle.read(f"{stem}.png"))) as raw:
            labels = np.asarray(raw)
    if labels.shape != image.shape[:2]:
        raise DataError(f"{stem}: label has the wrong size")
    return Loaded(image, parts=remap(labels, CMP_PARTS, stem))


def cmp(raw: Path) -> Iterator[Item]:
    for name in ("base", "extended"):
        archive = raw / f"cmp/CMP_facade_DB_{name}.zip"
        with zipfile.ZipFile(archive) as handle:
            stems = sorted(n[:-4] for n in handle.namelist() if n.endswith(".jpg"))
        for stem in stems:
            key = stem.rpartition("/")[2]
            yield Item(key, key, "ground", partial(_load_cmp, archive, stem), "test")


ADAPTERS: Mapping[str, Adapter] = {"hznu": hznu, "bfdd": bfdd, "cif": cif, "cmp": cmp}
