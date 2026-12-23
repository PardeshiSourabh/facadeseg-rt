"""The common record every dataset is converted to."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

SPLITS = ("train", "val", "test")


@dataclass(frozen=True, slots=True)
class Record:
    id: str
    dataset: str
    group: str  # building, flight or site; never shared between splits
    split: str
    view: str  # drone, ground or mixed
    image: str
    parts: str | None
    soiling: str | None
    width: int
    height: int
    image_sha256: str
    parts_sha256: str | None
    soiling_sha256: str | None


def write_manifest(records: Iterable[Record], path: Path) -> None:
    lines = [json.dumps(asdict(r), sort_keys=True) for r in sorted(records, key=lambda r: r.id)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_manifest(path: Path) -> list[Record]:
    return [Record(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line]
