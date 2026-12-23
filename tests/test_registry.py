from datetime import date
from pathlib import Path

import pytest

from facadeseg_rt.errors import LicenceError
from facadeseg_rt.registry import Dataset, Track, enforce, load_registry


def dataset(name: str, **changes: object) -> Dataset:
    facts: dict[str, object] = {
        "title": name,
        "url": "https://example.org",
        "licence": "CC BY 4.0",
        "commercial_use": True,
        "share_alike": False,
        "credit": "Someone",
        "checked": date(2026, 1, 1),
    }
    return Dataset(name=name, **{**facts, **changes})  # type: ignore[arg-type]


REGISTRY = {
    d.name: d
    for d in (
        dataset("open"),
        dataset("closed", commercial_use=False, licence="CC BY-NC 4.0"),
        dataset("copyleft", share_alike=True, licence="CC BY-SA 4.0"),
        dataset("unchecked", checked=None),
        dataset("copy", derived_from=("closed",)),
    )
}


def test_open_data_passes() -> None:
    enforce(Track.RELEASABLE, REGISTRY, ["open"], ["open", "copyleft"])


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("closed", "does not allow commercial use"),
        ("copyleft", "share-alike"),
        ("unchecked", "licence not verified"),
        ("copy", "derived from closed"),
        ("missing", "not in the registry"),
    ],
)
def test_releasable_run_with_a_blocked_licence_fails(name: str, reason: str) -> None:
    with pytest.raises(LicenceError, match=reason):
        enforce(Track.RELEASABLE, REGISTRY, ["open", name])


def test_research_track_accepts_known_data_only() -> None:
    enforce(Track.RESEARCH, REGISTRY, ["closed", "copyleft"])
    with pytest.raises(LicenceError, match="not in the registry"):
        enforce(Track.RESEARCH, REGISTRY, ["missing"])


def test_shipped_registry_is_consistent() -> None:
    registry = load_registry(Path(__file__).parents[1] / "configs" / "datasets.toml")
    enforce(Track.RELEASABLE, registry, ["hznu", "bfdd", "cif"], ["cmp"])
    for blocked in ("cmp", "dacl10k", "lib-hsi"):
        with pytest.raises(LicenceError):
            enforce(Track.RELEASABLE, registry, [blocked])
    assert all(len(f.sha256) == 64 for d in registry.values() for f in d.files)
