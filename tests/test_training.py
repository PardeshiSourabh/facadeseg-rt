from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from facadeseg_rt.data.loader import Source, TrainingViews
from facadeseg_rt.data.manifest import read_manifest
from facadeseg_rt.errors import DataError, LicenceError
from facadeseg_rt.registry import Track
from facadeseg_rt.taxonomy import IGNORE
from facadeseg_rt.train import TrainConfig, load_config, train

REGISTRY = """
[{name}]
title = "Drawn"
url = "https://example.org"
licence = "{licence}"
commercial_use = {commercial}
share_alike = false
checked = 2026-01-01
credit = "Test"
"""

CONFIG = TrainConfig(
    name="run",
    track=Track.RELEASABLE,
    sources=(Source("drawn", 1.0, (0.9, 1.1)),),
    test=(),
    pretrained=False,
    width=32,
    size=128,
    side=128,
    batch=4,
    steps=6,
    warmup=2,
    lr=3e-3,
    encoder_lr_scale=1.0,
    ema=0.9,
    check_every=3,
    workers=0,
)


@pytest.fixture
def registry(tmp_path: Path) -> Path:
    path = tmp_path / "datasets.toml"
    path.write_text(REGISTRY.format(name="drawn", licence="CC BY 4.0", commercial="true"))
    return path


def run(config: TrainConfig, root: Path, registry: Path, runs: Path, **options: object) -> Path:
    return train(config, root=root, runs=runs, registry=registry, device="cpu", **options)  # type: ignore[arg-type]


def test_model_overfits_a_tiny_drawn_set(
    make_dataset: Callable[..., Path], registry: Path, tmp_path: Path
) -> None:
    root = make_dataset("drawn", count=4)
    config = replace(CONFIG, steps=90, warmup=10, check_every=90)
    best = run(config, root, registry, tmp_path / "runs")
    scores = torch.load(best, weights_only=True)["scores"]
    assert scores["drawn_miou"] > 0.7
    assert scores["drawn_soiling_ap"] > 0.7


def test_resumed_run_ends_with_the_same_weights(
    make_dataset: Callable[..., Path], registry: Path, tmp_path: Path
) -> None:
    root = make_dataset("drawn")
    run(CONFIG, root, registry, tmp_path / "whole")
    run(CONFIG, root, registry, tmp_path / "parts", stop_after=3)
    run(CONFIG, root, registry, tmp_path / "parts", resume=True)
    whole, parts = (
        torch.load(tmp_path / name / "run" / "last.pt", weights_only=True) for name in ("whole", "parts")
    )
    assert whole["step"] == parts["step"] == 6
    for key, value in whole["average"].items():
        assert torch.allclose(value.float(), parts["average"][key].float(), atol=1e-6), key


def test_existing_run_is_not_overwritten(
    make_dataset: Callable[..., Path], registry: Path, tmp_path: Path
) -> None:
    root = make_dataset("drawn")
    config = replace(CONFIG, steps=1, check_every=1)
    run(config, root, registry, tmp_path / "runs")
    with pytest.raises(DataError, match="already holds a run"):
        run(config, root, registry, tmp_path / "runs")


def test_blocked_licence_stops_a_releasable_run(make_dataset: Callable[..., Path], tmp_path: Path) -> None:
    registry = tmp_path / "datasets.toml"
    registry.write_text(REGISTRY.format(name="drawn", licence="CC BY-NC 4.0", commercial="false"))
    with pytest.raises(LicenceError):
        run(CONFIG, make_dataset("drawn"), registry, tmp_path / "runs")


def test_checkpoint_records_track_and_datasets(
    make_dataset: Callable[..., Path], registry: Path, tmp_path: Path
) -> None:
    best = run(replace(CONFIG, steps=1, check_every=1), make_dataset("drawn"), registry, tmp_path / "runs")
    state = torch.load(best, weights_only=True)
    assert state["track"] == "releasable"
    assert state["datasets"] == ["drawn"]
    assert len(state["manifests"]["drawn"]) == 64


def test_views_depend_only_on_seed_and_index(make_dataset: Callable[..., Path]) -> None:
    root = make_dataset("drawn")
    records = read_manifest(root / "manifests" / "drawn.jsonl")
    sources = [Source("drawn", 1.0, (0.5, 2.0))]
    first, second = (TrainingViews(records, sources, root, size=96, length=50, seed=5) for _ in range(2))
    for a, b in zip(first[17], second[17], strict=True):
        assert torch.equal(a, b)
    assert not torch.equal(first[16][0], first[17][0])  # two views of one photo
    assert not torch.equal(first[17][0], first[18][0])


def test_missing_label_type_is_ignored_not_clean(make_dataset: Callable[..., Path]) -> None:
    root = make_dataset("walls", soiling=False)
    records = read_manifest(root / "manifests" / "walls.jsonl")
    views = TrainingViews(records, [Source("walls", 1.0, (0.8, 1.2))], root, size=64, length=5, seed=1)
    assert all((views[i][2] == IGNORE).all() for i in range(5))
    assert any((np.asarray(views[i][1]) != IGNORE).any() for i in range(5))


def test_config_with_a_typo_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_text(
        'name="x"\ntrack="releasable"\ntest=[]\nstepz=3\n[[sources]]\nname="a"\nweight=1\nzoom=[1,2]\n'
    )
    with pytest.raises(DataError, match="stepz"):
        load_config(path)


def test_shipped_configs_load() -> None:
    for path in (Path(__file__).parents[1] / "configs" / "train").glob("*.toml"):
        assert load_config(path).name == path.stem
