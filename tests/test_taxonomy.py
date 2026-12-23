import json
from pathlib import Path

import numpy as np
import pytest

from facadeseg_rt import taxonomy
from facadeseg_rt.errors import DataError
from facadeseg_rt.taxonomy import IGNORE, Part, Soiling, remap


def test_remap_translates_every_value() -> None:
    labels = np.array([[0, 5], [3, 0]], np.uint8)
    assert remap(labels, {0: 0, 3: IGNORE, 5: 1}, "x").tolist() == [[0, 1], [IGNORE, 0]]


def test_remap_rejects_unmapped_values() -> None:
    with pytest.raises(DataError, match=r"photo-7: label values \[4\]"):
        remap(np.array([[0, 4]], np.uint8), {0: 0}, "photo-7")


def test_published_class_list_matches_the_code() -> None:
    folder = Path(taxonomy.__file__).parent / "schema"
    published = json.loads((folder / "classes-1.0.json").read_text(encoding="utf-8"))
    colours = {p: "#{:02x}{:02x}{:02x}".format(*c) for p, c in taxonomy.PART_COLOURS.items()}
    assert published["parts"] == [
        {
            "id": int(part),
            "name": part.name.lower(),
            "colour": colours[part],
            "facade": part in taxonomy.FACADE_PARTS,
            "judged_for_dirt": part in taxonomy.ASSESSED_PARTS,
        }
        for part in Part
    ]
    assert [entry.get("colour") for entry in published["soiling"]] == [
        None,
        "#{:02x}{:02x}{:02x}".format(*taxonomy.SOILED_COLOUR),
        "#{:02x}{:02x}{:02x}".format(*taxonomy.UNSURE_COLOUR),
    ]
    assert [entry["id"] for entry in published["soiling"]] == [Soiling.CLEAN, Soiling.SOILED, IGNORE]
