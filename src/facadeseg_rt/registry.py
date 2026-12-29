"""Dataset licences, and the check that keeps restricted data out of releasable models."""

from __future__ import annotations

import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from pathlib import Path

from facadeseg_rt.errors import LicenceError


class Track(StrEnum):
    RELEASABLE = "releasable"
    RESEARCH = "research"


@dataclass(frozen=True, slots=True)
class SourceFile:
    url: str
    path: str
    sha256: str
    # Some hosts wrap the file in a zip built on request. Only the member inside has a stable hash.
    member: str | None = None


@dataclass(frozen=True, slots=True)
class Dataset:
    name: str
    title: str
    url: str
    licence: str
    commercial_use: bool
    share_alike: bool
    credit: str
    checked: date | None = None
    derived_from: tuple[str, ...] = ()
    files: tuple[SourceFile, ...] = field(default=(), repr=False)


Registry = Mapping[str, Dataset]


def load_registry(path: Path) -> dict[str, Dataset]:
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    out = {}
    for name, entry in raw.items():
        files = tuple(SourceFile(**item) for item in entry.pop("files", []))
        out[name] = Dataset(
            name=name, files=files, derived_from=tuple(entry.pop("derived_from", [])), **entry
        )
    return out


def _problems(name: str, registry: Registry, training: bool) -> Iterable[str]:
    dataset = registry.get(name)
    if dataset is None:
        yield f"{name}: not in the registry"
        return
    if dataset.checked is None:
        yield f"{name}: licence not verified at the source"
    if not dataset.commercial_use:
        yield f"{name}: {dataset.licence} does not allow commercial use"
    if training and dataset.share_alike:
        yield f"{name}: {dataset.licence} is share-alike, so it may be used for testing only"
    # A copy can state a looser licence than its source, so the source's terms are checked too.
    for parent in dataset.derived_from:
        for problem in _problems(parent, registry, training):
            yield f"{name} is derived from {problem}"


def enforce(track: Track, registry: Registry, train: Iterable[str], test: Iterable[str] = ()) -> None:
    """Raise if any dataset may not be used on this track. The research track only needs known names."""
    if track is Track.RESEARCH:
        found = [f"{n}: not in the registry" for n in (*train, *test) if n not in registry]
    else:
        found = [p for n in train for p in _problems(n, registry, True)]
        found += [p for n in test for p in _problems(n, registry, False)]
    if found:
        raise LicenceError(f"Not allowed on the {track} track:\n  " + "\n  ".join(dict.fromkeys(found)))
