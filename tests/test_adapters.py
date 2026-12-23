import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from facadeseg_rt.data.adapters import BFDD_SOILING, CIF_SOILING, CMP_PARTS, bfdd, bfdd_flight, cif, cmp, hznu
from facadeseg_rt.errors import DataError
from facadeseg_rt.taxonomy import IGNORE, Part, Soiling


def jpeg(image: np.ndarray, orientation: int | None = None) -> bytes:
    buffer, exif = io.BytesIO(), Image.Exif()
    if orientation:
        exif[274] = orientation
    Image.fromarray(image).save(buffer, "JPEG", exif=exif, quality=95)
    return buffer.getvalue()


def box(left: int, top: int, right: int, bottom: int) -> list[list[int]]:
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def hznu_archive(raw: Path, shapes: list[tuple[str, list[list[int]]]], image: bytes) -> None:
    (raw / "hznu").mkdir(parents=True)
    with zipfile.ZipFile(raw / "hznu/original.zip", "w") as archive:
        archive.writestr("all/d_0001.jpg", image)
        entries = [{"label": label, "points": points} for label, points in shapes]
        archive.writestr("all/d_0001.json", json.dumps({"shapes": entries}))


def test_hznu_draws_layers_in_front_to_back_order(tmp_path: Path) -> None:
    shapes = [
        ("tree", box(0, 300, 60, 340)),
        ("window", box(100, 100, 140, 140)),
        ("building", box(40, 60, 380, 340)),
        ("sky", box(0, 0, 399, 200)),
    ]
    hznu_archive(tmp_path, shapes, jpeg(np.full((400, 400, 3), 150, np.uint8)))
    (item,) = hznu(tmp_path)
    loaded = item.load()
    assert loaded is not None and loaded.parts is not None
    mask = loaded.parts
    assert item.view == "drone"
    assert mask[150, 20] == Part.BACKGROUND
    assert mask[150, 300] == Part.WALL  # the loose sky polygon runs behind the building
    assert mask[120, 120] == Part.WINDOW
    assert mask[320, 50] == Part.OBSTRUCTION
    assert mask[390, 200] == Part.BACKGROUND  # unlabelled ground at the bottom edge
    assert mask[250, 10] != Part.WALL


def test_hznu_applies_the_rotation_stored_in_the_photo(tmp_path: Path) -> None:
    stored = np.full((200, 400, 3), 150, np.uint8)
    hznu_archive(tmp_path, [("building", box(0, 0, 200, 400))], jpeg(stored, orientation=6))
    (item,) = hznu(tmp_path)
    loaded = item.load()
    assert loaded is not None and loaded.parts is not None
    assert loaded.parts.shape == (400, 200)
    assert (loaded.parts == Part.WALL).mean() > 0.95


def test_hznu_ignores_black_padding_and_rejects_new_labels(tmp_path: Path) -> None:
    image = np.full((400, 400, 3), 150, np.uint8)
    image[:, 250:] = 0
    hznu_archive(tmp_path / "a", [("building", box(0, 0, 250, 300))], jpeg(image))
    loaded = next(hznu(tmp_path / "a")).load()
    assert loaded is not None and loaded.parts is not None
    assert (loaded.parts[:, 270:] == IGNORE).all()
    hznu_archive(tmp_path / "b", [("balcony", box(0, 0, 9, 9))], jpeg(image))
    with pytest.raises(DataError, match="balcony"):
        next(hznu(tmp_path / "b")).load()


def test_bfdd_keeps_other_defects_out_of_clean(tmp_path: Path) -> None:
    folder = tmp_path / "bfdd/Dataset_1x"
    for sub in ("RGB", "Label"):
        (folder / sub).mkdir(parents=True)
    name = "DJI_20250626181900_0001"
    (folder / f"RGB/{name}.JPG").write_bytes(jpeg(np.zeros((512, 640, 3), np.uint8)))
    labels = np.zeros((512, 640), np.uint8)
    for value in range(1, 6):
        labels[value * 50] = value
    cv2.imwrite(str(folder / f"Label/{name}.png"), labels)
    (item,) = bfdd(tmp_path)
    loaded = item.load()
    assert loaded is not None and loaded.soiling is not None
    assert loaded.parts is None
    assert (item.group, item.split) == ("0626", "test")
    assert loaded.soiling[250, 0] == Soiling.SOILED
    assert all(loaded.soiling[v * 50, 0] == IGNORE for v in (1, 2, 3, 4))
    assert loaded.soiling[0, 0] == Soiling.CLEAN


def test_bfdd_flights() -> None:
    assert bfdd_flight("DJI_20250625173150_0001") == ("0625a", "train")
    assert bfdd_flight("DJI_20250625183855_0001") == ("0625b", "val")
    with pytest.raises(DataError):
        bfdd_flight("DJI_20250701183855_0001")


def test_cif_marks_only_labelled_dirt(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    def row(name: str, categories: list[int]) -> dict[str, object]:
        polygons = [[[10.0, 10.0, 60.0, 10.0, 60.0, 60.0, 10.0, 60.0]], [[40, 40, 90, 40, 90, 90, 40, 90.0]]]
        return {
            "image_id": name,
            "image": {"bytes": jpeg(np.full((100, 100, 3), 90, np.uint8))},
            "width": 100,
            "source_collection": "Trafikverket",
            "objects": {"category_id": categories, "segmentation": polygons[: len(categories)]},
        }

    (tmp_path / "cif").mkdir()
    table = pa.Table.from_pylist([row("1", [5, 6]), row("2", [2])])
    pq.write_table(table, tmp_path / "cif/train_full-0.parquet")
    (item,) = cif(tmp_path)
    loaded = item.load()
    assert item.split == "test"
    assert loaded is not None and loaded.soiling is not None
    assert loaded.soiling[20, 20] == Soiling.SOILED
    assert loaded.soiling[50, 50] == IGNORE  # rust inside spalling is damage, not dirt
    assert loaded.soiling[5, 5] == IGNORE  # unlabelled is unknown, never clean


def test_cmp_is_held_out_as_a_whole(tmp_path: Path) -> None:
    (tmp_path / "cmp").mkdir()
    for name in ("base", "extended"):
        with zipfile.ZipFile(tmp_path / f"cmp/CMP_facade_DB_{name}.zip", "w") as archive:
            archive.writestr(f"{name}/{name}1.jpg", jpeg(np.zeros((40, 40, 3), np.uint8)))
            buffer = io.BytesIO()
            Image.fromarray(np.tile(np.arange(1, 11, dtype=np.uint8), (40, 4))).save(buffer, "PNG")
            archive.writestr(f"{name}/{name}1.png", buffer.getvalue())
    items = list(cmp(tmp_path))
    assert [i.split for i in items] == ["test", "test"]
    loaded = items[0].load()
    assert loaded is not None and loaded.parts is not None
    expected = [
        Part.BACKGROUND,
        Part.WALL,
        Part.WINDOW,
        Part.DOOR,
        Part.WALL,
        Part.WALL,
        IGNORE,
        IGNORE,
        1,
        1,
    ]
    assert loaded.parts[0, :10].tolist() == expected


def test_mappings_never_turn_a_defect_into_clean() -> None:
    assert [k for k, v in BFDD_SOILING.items() if v == Soiling.CLEAN] == [0]
    assert Soiling.CLEAN not in CIF_SOILING.values()
    assert Part.OBSTRUCTION not in CMP_PARTS.values()
