import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from facadeseg_rt.data.duplicates import find_duplicates, group_pairs
from facadeseg_rt.data.manifest import read_manifest
from facadeseg_rt.data.prepare import prepare
from facadeseg_rt.errors import DataError
from facadeseg_rt.registry import Dataset


def scene(seed: int, size: int = 700) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = np.full((size, size, 3), 170, np.uint8)
    for _ in range(260):
        x, y, w, h = (int(v) for v in rng.integers((0, 0, 8, 8), (size, size, 70, 70)))
        cv2.rectangle(image, (x, y), (x + w, y + h), tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
    return image


def seen_from_the_side(image: np.ndarray) -> np.ndarray:
    size = image.shape[0]
    corners = np.array([[0, 0], [size, 0], [size, size], [0, size]], np.float32)
    moved = corners + np.array([[40, 30], [-60, 10], [-20, -50], [15, -10]], np.float32)
    warped = cv2.warpPerspective(image, cv2.getPerspectiveTransform(corners, moved), (size, size))
    return cv2.convertScaleAbs(warped, alpha=0.8, beta=20)


def test_same_scene_is_found_in_another_view(tmp_path: Path) -> None:
    images = [scene(1), scene(2), seen_from_the_side(scene(1)), scene(3)]
    paths = [tmp_path / f"{i}.jpg" for i in range(4)]
    for path, image in zip(paths, images, strict=True):
        cv2.imwrite(str(path), image)
    assert find_duplicates(paths, workers=2) == [(0, 2)]


def test_a_repeated_window_grid_is_not_a_match(tmp_path: Path) -> None:
    def grid(step: int, seed: int) -> np.ndarray:
        image = np.full((700, 700, 3), 200, np.uint8)
        for y in range(20, 680, step):
            for x in range(20, 680, step):
                cv2.rectangle(image, (x, y), (x + step // 2, y + step // 2), (60, 50, 40), -1)
        noise = np.random.default_rng(seed).normal(0, 3, image.shape)
        return np.clip(image + noise, 0, 255).astype(np.uint8)

    paths = [tmp_path / f"{i}.jpg" for i in range(2)]
    for path, image in zip(paths, (grid(44, 1), grid(52, 2)), strict=True):
        cv2.imwrite(str(path), image)
    assert find_duplicates(paths, workers=2) == []


def test_pairs_are_joined_into_groups() -> None:
    assert group_pairs(6, [(4, 5), (0, 2), (2, 4)]) == [0, 1, 0, 3, 0, 0]


@pytest.fixture
def raw(tmp_path: Path) -> Path:
    """Twelve photos in the layout of the Hznu archive. Two of them show the same building."""
    shapes = [{"label": "building", "points": [[50, 50], [650, 50], [650, 650], [50, 650]]}]
    (tmp_path / "raw/hznu").mkdir(parents=True)
    with zipfile.ZipFile(tmp_path / "raw/hznu/original.zip", "w") as archive:
        for i in range(12):
            image = seen_from_the_side(scene(0)) if i == 7 else scene(i)
            archive.writestr(f"d/c_{i:04}.jpg", cv2.imencode(".jpg", image)[1].tobytes())
            archive.writestr(f"d/c_{i:04}.json", json.dumps({"shapes": shapes}))
    return tmp_path


def test_prepare_is_repeatable_and_keeps_buildings_together(raw: Path) -> None:
    dataset = Dataset("hznu", "Hznu", "", "CC BY 4.0", True, False, "")
    first = read_manifest(prepare(dataset, raw, raw / "splits", workers=2))
    by_id = {r.id: r for r in first}
    assert len(first) == 12
    assert by_id["hznu/c_0000"].group == by_id["hznu/c_0007"].group
    assert by_id["hznu/c_0000"].split == by_id["hznu/c_0007"].split
    assert {r.split for r in first} == {"train", "val", "test"}
    again = read_manifest(prepare(dataset, raw, raw / "splits", workers=2))
    assert first == again
    assert (raw / "reports/hznu.jpg").exists()


def test_a_split_file_for_other_images_is_refused(raw: Path) -> None:
    (raw / "splits").mkdir()
    (raw / "splits/hznu.csv").write_text("id,group,split\nhznu/x,hznu/x,train\n")
    dataset = Dataset("hznu", "Hznu", "", "CC BY 4.0", True, False, "")
    with pytest.raises(DataError, match="does not list exactly"):
        prepare(dataset, raw, raw / "splits", workers=2)
