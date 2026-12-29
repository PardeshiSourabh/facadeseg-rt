"""Converts a dataset to image and mask files plus a manifest, and checks it for leaks."""

from __future__ import annotations

import csv
import logging
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from facadeseg_rt.data.adapters import ADAPTERS, Item
from facadeseg_rt.data.duplicates import find_duplicates, group_pairs
from facadeseg_rt.data.manifest import SPLITS, Record, write_manifest
from facadeseg_rt.data.splits import assign_splits, check_leakage, drop_overlaps
from facadeseg_rt.data.workers import worker_pool
from facadeseg_rt.download import fetch, sha256_file
from facadeseg_rt.errors import DataError
from facadeseg_rt.images import read_mask, read_rgb, write_raw, write_rgb
from facadeseg_rt.registry import Dataset
from facadeseg_rt.taxonomy import IGNORE, PART_COLOURS, SOILED_COLOUR, Mask, Part, Soiling

log = logging.getLogger(__name__)
SHARES = (0.70, 0.12, 0.18)
SEED = 20261223


def _convert(dataset: str, root: Path, item: Item) -> Record | None:
    cv2.setNumThreads(1)
    loaded = item.load()
    if loaded is None:
        return None
    base = Path("processed") / dataset
    image = base / "images" / f"{item.key}.jpg"
    write_rgb(root / image, loaded.image, quality=95)
    paths: dict[str, str | None] = {"parts": None, "soiling": None}
    hashes: dict[str, str | None] = {"parts": None, "soiling": None}
    for task in paths:
        mask: Mask | None = getattr(loaded, task)
        if mask is not None:
            path = base / task / f"{item.key}.png"
            write_raw(root / path, mask)
            hashes[task] = sha256_file(root / path)
            paths[task] = path.as_posix()
    height, width = loaded.image.shape[:2]
    return Record(
        id=f"{dataset}/{item.key}",
        dataset=dataset,
        group=item.group,
        split=item.split or "",
        view=item.view,
        image=image.as_posix(),
        parts=paths["parts"],
        soiling=paths["soiling"],
        width=width,
        height=height,
        image_sha256=sha256_file(root / image),
        parts_sha256=hashes["parts"],
        soiling_sha256=hashes["soiling"],
    )


def _read_splits(path: Path) -> dict[str, tuple[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["id"]: (row["group"], row["split"]) for row in csv.DictReader(handle)}


def _write_splits(records: Sequence[Record], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["id", "group", "split"])
        writer.writerows((r.id, r.group, r.split) for r in records)


def _split(records: list[Record], pairs: Sequence[tuple[int, int]], path: Path) -> list[Record]:
    """Use the committed split if there is one. Otherwise group look-alikes, assign, and save it."""
    if not path.exists():
        roots = group_pairs(len(records), pairs)
        records = [replace(r, group=records[root].group) for r, root in zip(records, roots, strict=True)]
        splits = assign_splits(Counter(r.group for r in records), SHARES, SEED)
        records = [replace(r, split=splits[r.group]) for r in records]
        _write_splits(records, path)
        return records
    saved = _read_splits(path)
    if saved.keys() != {r.id for r in records}:
        raise DataError(f"{path} does not list exactly the images that were prepared")
    return [replace(r, group=saved[r.id][0], split=saved[r.id][1]) for r in records]


def balance(
    records: Sequence[Record], root: Path, *, one_sided: bool = True
) -> dict[str, dict[str, dict[str, float]]]:
    """Share of labelled pixels per class, for each split and task.

    Without ``one_sided``, photos where dirt was marked but clean areas were not are left out. They say
    nothing about how common dirt is.
    """
    classes: Mapping[str, type[Part] | type[Soiling]] = {"parts": Part, "soiling": Soiling}
    out: dict[str, dict[str, dict[str, float]]] = {}
    for split in SPLITS:
        chosen = [r for r in records if r.split == split]
        for task, kind in classes.items():
            totals = np.zeros(256, np.int64)
            for r in chosen:
                if path := getattr(r, task):
                    counts = np.bincount(read_mask(root / path)[::2, ::2].ravel(), minlength=256)
                    if one_sided or task == "parts" or counts[Soiling.CLEAN]:
                        totals += counts
            pixels, ignored = int(totals.sum()), int(totals[IGNORE])
            if pixels:
                labelled = max(1, pixels - ignored)
                shares = {c.name.lower(): round(float(totals[c] / labelled), 4) for c in kind}
                shares["ignored"] = round(ignored / pixels, 4)
                out.setdefault(split, {})[task] = shares
    return out


def overlay_sheet(
    records: Sequence[Record], root: Path, path: Path, count: int = 20, side: int = 480
) -> None:
    """A page of random labelled images, for checking labels by eye."""
    rng = random.Random(SEED)
    tiles = []
    for r in rng.sample(list(records), min(count, len(records))):
        image = read_rgb(root / r.image)
        scale = side / max(image.shape[:2])
        image = np.asarray(
            cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), np.uint8
        )
        for task, colours in (("parts", PART_COLOURS), ("soiling", {Soiling.SOILED: SOILED_COLOUR})):
            if mask_path := getattr(r, task):
                size = (image.shape[1], image.shape[0])
                mask = cv2.resize(read_mask(root / mask_path), size, interpolation=cv2.INTER_NEAREST)
                for value, rgb in colours.items():
                    area = mask == value
                    image[area] = (0.5 * image[area] + 0.5 * np.array(rgb)).astype(np.uint8)
        tile = np.full((side, side, 3), 255, np.uint8)
        tile[: image.shape[0], : image.shape[1]] = image
        cv2.putText(tile, f"{r.id} {r.split}", (6, side - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        tiles.append(tile)
    while len(tiles) % 5:
        tiles.append(np.full((side, side, 3), 255, np.uint8))
    rows = [np.hstack(tiles[i : i + 5]) for i in range(0, len(tiles), 5)]
    write_rgb(path, np.vstack(rows), quality=88)


def prepare(dataset: Dataset, root: Path, splits: Path, *, workers: int = 8, connections: int = 4) -> Path:
    """Download, convert, split and check one dataset. Returns the manifest path."""
    raw = root / "raw"
    for source in dataset.files:
        fetch(source, raw, connections)
    items = list(ADAPTERS[dataset.name](raw))
    log.info("%s: converting %d images", dataset.name, len(items))
    with worker_pool(workers) as pool:
        converted = pool.map(partial(_convert, dataset.name, root), items, chunksize=4)
        records = [r for r in converted if r is not None]
    records.sort(key=lambda r: r.id)
    pairs = find_duplicates([root / r.image for r in records], workers=workers)
    log.info("%s: %d near-duplicate pairs", dataset.name, len(pairs))
    if not all(r.split for r in records):
        records = _split(records, pairs, splits / f"{dataset.name}.csv")
    manifest = root / "manifests" / f"{dataset.name}.jsonl"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    named = [(records[a].id, records[b].id) for a, b in pairs]
    kept = drop_overlaps(records, named)
    if len(kept) < len(records):
        log.info(
            "%s: left out %d images that repeat a held-out scene", dataset.name, len(records) - len(kept)
        )
    records = kept
    check_leakage(records, named)
    write_manifest(records, manifest)
    overlay_sheet(records, root, root / "reports" / f"{dataset.name}.jpg")
    for split, tasks in balance(records, root).items():
        for task, shares in tasks.items():
            log.info("%s %s %s: %s", dataset.name, split, task, shares)
    return manifest
