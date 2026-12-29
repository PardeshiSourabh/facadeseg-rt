"""Group-aware splitting and the leakage check that runs before every use of a manifest."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence

from facadeseg_rt.data.manifest import SPLITS, Record
from facadeseg_rt.errors import DataError


def assign_splits(groups: Mapping[str, int], shares: Sequence[float], seed: int) -> dict[str, str]:
    """Give each group to one split so that image counts approach ``shares`` (train, val, test)."""
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda g: -groups[g])
    total = sum(groups.values())
    room = {split: share * total for split, share in zip(SPLITS, shares, strict=True)}
    out = {}
    for group in order:
        split = max(room, key=lambda s: room[s])
        out[group] = split
        room[split] -= groups[group]
    return out


def drop_overlaps(records: Iterable[Record], duplicates: Iterable[tuple[str, str]]) -> list[Record]:
    """Leave out images that show the same scene as one in a later split, so held-out sets stay whole."""
    records = list(records)
    split_of = {r.id: r.split for r in records}
    dropped = set()
    for pair in duplicates:
        early, late = sorted(pair, key=lambda i: SPLITS.index(split_of[i]))
        if split_of[early] != split_of[late]:
            dropped.add(early)
    return [r for r in records if r.id not in dropped]


def check_leakage(records: Iterable[Record], duplicates: Iterable[tuple[str, str]] = ()) -> None:
    """Fail if a group, an identical file or a near-duplicate pair appears in two splits."""
    records = list(records)
    by_group: dict[tuple[str, str], set[str]] = defaultdict(set)
    by_hash: dict[str, set[str]] = defaultdict(set)
    split_of = {r.id: r.split for r in records}
    for r in records:
        if r.split not in SPLITS:
            raise DataError(f"{r.id}: unknown split {r.split!r}")
        by_group[(r.dataset, r.group)].add(r.split)
        by_hash[r.image_sha256].add(r.split)
    found = [f"group {d}/{g} is in {sorted(s)}" for (d, g), s in by_group.items() if len(s) > 1]
    found += [f"identical image {h[:12]} is in {sorted(s)}" for h, s in by_hash.items() if len(s) > 1]
    found += [
        f"near-duplicates {a} ({split_of[a]}) and {b} ({split_of[b]})"
        for a, b in duplicates
        if a in split_of and b in split_of and split_of[a] != split_of[b]
    ]
    if found:
        raise DataError(f"{len(found)} split leaks:\n  " + "\n  ".join(sorted(found)[:20]))
