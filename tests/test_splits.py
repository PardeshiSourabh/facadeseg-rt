from dataclasses import replace

import pytest

from facadeseg_rt.data.manifest import Record
from facadeseg_rt.data.splits import assign_splits, check_leakage, drop_overlaps
from facadeseg_rt.errors import DataError


def record(name: str, group: str, split: str) -> Record:
    return Record(
        name, "d", group, split, "drone", f"{name}.jpg", None, None, 10, 10, f"hash-{name}", None, None
    )


CLEAN = [
    record("a", "g1", "train"),
    record("b", "g1", "train"),
    record("c", "g2", "val"),
    record("d", "g3", "test"),
]


def test_clean_split_passes() -> None:
    check_leakage(CLEAN, [("a", "b")])


def test_group_in_two_splits_fails() -> None:
    with pytest.raises(DataError, match="group d/g1"):
        check_leakage([*CLEAN, record("e", "g1", "test")])


def test_identical_file_in_two_splits_fails() -> None:
    with pytest.raises(DataError, match="identical image"):
        check_leakage([*CLEAN, replace(record("e", "g4", "test"), image_sha256="hash-a")])


def test_near_duplicates_in_two_splits_fail() -> None:
    with pytest.raises(DataError, match="near-duplicates a"):
        check_leakage(CLEAN, [("a", "d")])


def test_unknown_split_fails() -> None:
    with pytest.raises(DataError, match="unknown split"):
        check_leakage([record("a", "g", "holdout")])


def test_overlaps_are_dropped_from_the_earlier_split() -> None:
    kept = drop_overlaps(CLEAN, [("d", "a"), ("c", "d"), ("a", "b")])
    assert [r.id for r in kept] == ["b", "d"]


def test_groups_stay_whole_and_shares_are_close() -> None:
    groups = {f"g{i}": 1 + i % 4 for i in range(200)}
    splits = assign_splits(groups, (0.7, 0.12, 0.18), seed=3)
    assert splits == assign_splits(dict(reversed(groups.items())), (0.7, 0.12, 0.18), seed=3)
    total = sum(groups.values())
    for split, share in (("train", 0.7), ("val", 0.12), ("test", 0.18)):
        assert sum(n for g, n in groups.items() if splits[g] == split) / total == pytest.approx(
            share, abs=0.01
        )
