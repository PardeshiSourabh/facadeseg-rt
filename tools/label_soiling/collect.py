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
from facadeseg_rt.paths import DATA
from facadeseg_rt.taxonomy import ASSESSED_PARTS, IGNORE, Mask, Part, Soiling

# Dataset, name of the new set, and the split of each stage.
SETS = (("hznu", "hand", {"pilot": "val", "test": "test"}), ("bfdd", "hand_drone", {"drone": "test"}))


def agreement(first: Mask, second: Mask, parts: Mask, where: tuple[Part, ...]) -> np.ndarray:
    """Pixels marked soiled in both passes and in either, where neither pass was unsure."""
    known = (first != IGNORE) & (second != IGNORE) & np.isin(parts, where)
    a, b = (first == Soiling.SOILED) & known, (second == Soiling.SOILED) & known
    return np.array([(a & b).sum(), (a | b).sum()], np.int64)


def read_done(folder: Path) -> dict[str, list[str]]:
    """Names of the finished photos in each stage."""
    done: dict[str, list[str]] = {}
    progress = json.loads((folder / "progress.json").read_text(encoding="utf-8"))
    for key in sorted(k for k, entry in progress.items() if entry["done"]):
        stage, _, name = key.partition("-")
        done.setdefault(stage, []).append(name)
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    folder, manifests = args.data / "labels" / "soiling", args.data / "manifests"
    done = read_done(folder)
    if not set(done) - {"repeat"}:
        raise SystemExit("No photo is marked as done yet.")

    known = {}
    for source, target, stages in SETS:
        if not any(stage in done for stage in stages):
            continue
        known[target] = {r.id.rpartition("/")[2]: r for r in read_manifest(manifests / f"{source}.jsonl")}
        hand = []
        for stage, split in stages.items():
            for name in done.get(stage, []):
                path = folder / stage / f"{name}.png"
                record = replace(known[target][name], dataset=target, id=f"{target}/{name}", split=split)
                stored = path.relative_to(args.data).as_posix()
                hand.append(replace(record, soiling=stored, soiling_sha256=sha256_file(path)))
        write_manifest(hand, manifests / f"{target}.jsonl")
        print(f"{len(hand)} photos written to {manifests / f'{target}.jsonl'}")

    totals = np.zeros((2, 2), np.int64)
    for name in done.get("repeat", []):
        parts = read_mask(args.data / str(known["hand"][name].parts))
        first, second = (read_mask(folder / stage / f"{name}.png") for stage in ("pilot", "repeat"))
        totals[0] += agreement(first, second, parts, ASSESSED_PARTS)
        totals[1] += agreement(first, second, parts, (Part.WINDOW,))
    for name, (both, either) in zip(("walls and doors", "windows"), totals.tolist(), strict=True):
        if either:
            print(f"Second pass on {name}: overlap (IoU) with the first pass is {both / either:.2f}")

    drawn = theirs = shared = 0
    for name in done.get("drone", []):
        mine = read_mask(folder / "drone" / f"{name}.png")
        published = read_mask(args.data / str(known["hand_drone"][name].soiling))
        scored = (mine != IGNORE) & (published != IGNORE)
        a, b = (mine == Soiling.SOILED) & scored, (published == Soiling.SOILED) & scored
        drawn, theirs, shared = drawn + int(a.sum()), theirs + int(b.sum()), shared + int((a & b).sum())
    if drawn and theirs:
        print(f"BFDD's own labels cover {shared / drawn:.0%} of the dirt drawn by hand on its photos,")
        print(f"and {shared / theirs:.0%} of what they mark was also drawn by hand")


if __name__ == "__main__":
    main()
