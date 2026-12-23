from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest

from facadeseg_rt.data.manifest import Record, write_manifest
from facadeseg_rt.taxonomy import IGNORE, Part, Soiling


def facade(rng: np.random.Generator, size: int = 128) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A drawn wall with sky, windows and brown stains. For tests only."""
    image = np.full((size, size, 3), (205, 200, 185), np.uint8)
    parts = np.full((size, size), Part.WALL, np.uint8)
    soiling = np.full((size, size), Soiling.CLEAN, np.uint8)
    sky = size // 5
    image[:sky], parts[:sky] = (120, 170, 235), Part.BACKGROUND
    for x in range(size // 8, size - size // 6, size // 3):
        y = int(rng.integers(sky + 4, size // 2))
        cv2.rectangle(image, (x, y), (x + size // 6, y + size // 4), (40, 55, 80), -1)
        cv2.rectangle(parts, (x, y), (x + size // 6, y + size // 4), int(Part.WINDOW), -1)
    x, y = (int(v) for v in rng.integers(size // 4, 3 * size // 4, 2))
    cv2.ellipse(image, (x, y), (size // 9, size // 6), 0, 0, 360, (95, 70, 45), -1)
    cv2.ellipse(soiling, (x, y), (size // 9, size // 6), 0, 0, 360, int(Soiling.SOILED), -1)
    noise = rng.normal(0, 4, image.shape)
    return np.clip(image + noise, 0, 255).astype(np.uint8), parts, soiling


@pytest.fixture
def make_dataset(tmp_path: Path) -> Callable[..., Path]:
    """Writes a small drawn dataset in the project's prepared format."""

    def build(
        name: str, *, parts: bool = True, soiling: bool = True, count: int = 8, size: int = 128
    ) -> Path:
        rng = np.random.default_rng(len(name))
        records = []
        for i in range(count):
            image, part_mask, soiling_mask = facade(rng, size)
            folder = tmp_path / "processed" / name
            for sub in ("images", "parts", "soiling"):
                (folder / sub).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(folder / f"images/{i}.png"), image[..., ::-1])
            cv2.imwrite(str(folder / f"parts/{i}.png"), part_mask)
            cv2.imwrite(str(folder / f"soiling/{i}.png"), soiling_mask)
            base = f"processed/{name}"
            records.append(
                Record(
                    id=f"{name}/{i}",
                    dataset=name,
                    group=f"building-{i}",
                    split="train" if i < count - 2 else "val",
                    view="ground",
                    image=f"{base}/images/{i}.png",
                    parts=f"{base}/parts/{i}.png" if parts else None,
                    soiling=f"{base}/soiling/{i}.png" if soiling else None,
                    width=size,
                    height=size,
                    image_sha256=f"{name}-{i}",
                    parts_sha256=None,
                    soiling_sha256=None,
                )
            )
        (tmp_path / "manifests").mkdir(exist_ok=True)
        write_manifest(records, tmp_path / "manifests" / f"{name}.jsonl")
        return tmp_path

    return build


@pytest.fixture
def ignore_all() -> np.ndarray:
    return np.full((8, 8), IGNORE, np.uint8)


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An untrained model file, enough to exercise everything around the network."""
    torch = pytest.importorskip("torch")
    from facadeseg_rt.export import export
    from facadeseg_rt.model import FacadeNet
    from facadeseg_rt.runtime import ModelInfo

    torch.manual_seed(3)
    info = ModelInfo("0.0.1", "releasable", "CC BY 4.0", ("drawn",), 0.6, 0.4, 0.2, 256)
    path = tmp_path_factory.mktemp("model") / "tiny.onnx"
    export(FacadeNet(width=32, pretrained=False), info, path)
    return path
