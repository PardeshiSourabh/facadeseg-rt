import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from facadeseg_rt.data.loader import Source
from facadeseg_rt.data.manifest import read_manifest, write_manifest
from facadeseg_rt.data.relabel import _confidence_for
from facadeseg_rt.errors import DataError, LicenceError
from facadeseg_rt.images import read_mask
from facadeseg_rt.model import FacadeNet
from facadeseg_rt.runtime import Prediction
from facadeseg_rt.taxonomy import ASSESSED_PARTS, IGNORE, Part, Soiling
from facadeseg_rt.teacher import Cutoffs, TeacherPredictor, _starts, fill_missing_labels
from facadeseg_rt.train import train
from test_training import CONFIG, REGISTRY

CUTOFFS = Cutoffs(part_confidence=0.9, clean_below=0.2, soiled_above=0.8)


def fake(image: np.ndarray) -> Prediction:
    shape = image.shape[:2]
    part, sure = np.full(shape, Part.DOOR, np.uint8), np.full(shape, 0.95, np.float32)
    sure[:10] = 0.5
    dirt = np.tile(np.linspace(0, 1, shape[1], dtype=np.float32), (shape[0], 1))
    return Prediction(part, sure, dirt)


def test_only_missing_training_labels_are_filled(make_dataset: Callable[..., Path]) -> None:
    root = make_dataset("walls", soiling=False)
    records = read_manifest(root / "manifests/walls.jsonl")
    filled = fill_missing_labels(fake, records, root, "processed/t", CUTOFFS)
    for before, after in zip(records, filled, strict=True):
        assert after.parts == before.parts
        assert (after.soiling is not None) == (before.split == "train")


def test_unsure_and_unjudged_pixels_stay_ignored(make_dataset: Callable[..., Path]) -> None:
    root = make_dataset("walls", soiling=False)
    first = fill_missing_labels(fake, read_manifest(root / "manifests/walls.jsonl"), root, "p/t", CUTOFFS)[0]
    labels, parts = read_mask(root / str(first.soiling)), read_mask(root / str(first.parts))
    judged = np.isin(parts, ASSESSED_PARTS)
    assert (labels[~judged] == IGNORE).all()
    assert set(np.unique(labels[:, :20][judged[:, :20]])) == {Soiling.CLEAN}
    assert set(np.unique(labels[:, 110:][judged[:, 110:]])) == {Soiling.SOILED}
    assert (labels[:, 55:70] == IGNORE).all()


def test_part_labels_need_confidence(make_dataset: Callable[..., Path]) -> None:
    root = make_dataset("stains", parts=False)
    first = fill_missing_labels(fake, read_manifest(root / "manifests/stains.jsonl"), root, "p/t", CUTOFFS)[0]
    labels = read_mask(root / str(first.parts))
    assert (labels[:10] == IGNORE).all() and (labels[10:] == Part.DOOR).all()


def test_lowest_confidence_that_is_accurate_enough() -> None:
    right, wrong = np.zeros(1000, np.int64), np.zeros(1000, np.int64)
    right[900], wrong[500] = 98, 10
    assert _confidence_for(right, wrong, 0.97) == pytest.approx(0.501)
    wrong[950] = 100
    assert _confidence_for(right, wrong, 0.97) == 1.0


@pytest.mark.parametrize(("length", "tile"), [(100, 128), (128, 128), (129, 128), (1000, 256)])
def test_tiles_cover_everything(length: int, tile: int) -> None:
    covered = np.zeros(length, bool)
    for start in _starts(length, tile):
        covered[start : start + tile] = True
    assert covered.all()


def test_predictor_handles_photos_of_any_shape() -> None:
    torch.manual_seed(0)
    model = FacadeNet(width=32, pretrained=False)
    predict = TeacherPredictor(model, torch.device("cpu"), (128,), (128, 256), tile=128)
    output = predict(np.random.default_rng(0).integers(0, 256, (90, 230, 3), np.uint8))
    assert output.part.shape == output.confidence.shape == output.soiling.shape
    assert output.soiling.min() >= 0 and output.soiling.max() <= 1
    assert np.isfinite(output.confidence).all()


def _teacher_manifest(root: Path, datasets: list[str]) -> None:
    folder = root / "manifests/big"
    folder.mkdir()
    write_manifest(read_manifest(root / "manifests/drawn.jsonl"), folder / "drawn.jsonl")
    (folder / "teacher.json").write_text(json.dumps({"datasets": datasets}))


def test_student_inherits_the_limits_of_its_teacher(
    make_dataset: Callable[..., Path], tmp_path: Path
) -> None:
    root = make_dataset("drawn")
    registry = tmp_path / "datasets.toml"
    free = REGISTRY.format(name="drawn", licence="CC BY 4.0", commercial="true")
    blocked = REGISTRY.format(name="limited", licence="CC BY-NC 4.0", commercial="false")
    registry.write_text(free + blocked)
    config = replace(
        CONFIG, teacher="big", steps=1, check_every=1, sources=(Source("drawn", 1.0, (1.0, 1.1)),)
    )
    options = {"root": root, "runs": tmp_path / "runs", "registry": registry, "device": "cpu"}
    with pytest.raises(DataError, match=r"teacher\.json"):
        train(config, **options)  # type: ignore[arg-type]
    _teacher_manifest(root, ["drawn", "limited"])
    with pytest.raises(LicenceError, match="limited"):
        train(config, **options)  # type: ignore[arg-type]
    (root / "manifests/big/teacher.json").write_text(json.dumps({"datasets": ["drawn"]}))
    state = torch.load(train(config, **options), weights_only=True)  # type: ignore[arg-type]
    assert state["datasets"] == ["drawn"]
