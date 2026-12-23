"""Turns finished hand-drawn masks into a test set. Run: python tools/label_soiling/collect.py"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from facadeseg_rt.data.manifest import read_manifest, write_manifest
from facadeseg_rt.download import sha256_file
from facadeseg_rt.images import read_mask
from facadeseg_rt.taxonomy import ASSESSED_PARTS, IGNORE, Mask, Part, Soiling


def agreement(first: Mask, second: Mask, parts: Mask, where: tuple[Part, ...]) -> np.ndarray:
    """Pixels marked soiled in both passes and in either, where neither pass was unsure."""
    known = (first != IGNORE) & (second != IGNORE) & np.isin(parts, where)
    a, b = (first == Soiling.SOILED) & known, (second == Soiling.SOILED) & known
    return np.array([(a & b).sum(), (a | b).sum()], np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    folder = args.data / "labels" / "soiling"
    progress = json.loads((folder / "progress.json").read_text(encoding="utf-8"))
    done = {key for key, entry in progress.items() if entry["done"]}
    records = {r.id.rpartition("/")[2]: r for r in read_manifest(args.data / "manifests" / "hznu.jsonl")}

    hand, totals = [], np.zeros((2, 2), np.int64)
    for stage, split in (("pilot", "val"), ("test", "test")):
        for name in sorted(key.partition("-")[2] for key in done if key.startswith(f"{stage}-")):
            path = folder / stage / f"{name}.png"
            stored = path.relative_to(args.data).as_posix()
            record = replace(records[name], dataset="hand", id=f"hand/{name}", split=split)
            hand.append(replace(record, soiling=stored, soiling_sha256=sha256_file(path)))
    for name in sorted(key.partition("-")[2] for key in done if key.startswith("repeat-")):
        parts = read_mask(args.data / str(records[name].parts))
        first, second = (read_mask(folder / stage / f"{name}.png") for stage in ("pilot", "repeat"))
        totals[0] += agreement(first, second, parts, ASSESSED_PARTS)
        totals[1] += agreement(first, second, parts, (Part.WINDOW,))
    if not hand:
        raise SystemExit("No photo is marked as done yet.")
    write_manifest(hand, args.data / "manifests" / "hand.jsonl")
    print(f"{len(hand)} photos written to {args.data / 'manifests' / 'hand.jsonl'}")
    for name, (both, either) in zip(("walls and doors", "windows"), totals.tolist(), strict=True):
        if either:
            print(f"Second pass on {name}: overlap (IoU) with the first pass is {both / either:.2f}")


if __name__ == "__main__":
    main()
