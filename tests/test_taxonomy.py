import numpy as np
import pytest

from facadeseg_rt.errors import DataError
from facadeseg_rt.taxonomy import IGNORE, remap


def test_remap_translates_every_value() -> None:
    labels = np.array([[0, 5], [3, 0]], np.uint8)
    assert remap(labels, {0: 0, 3: IGNORE, 5: 1}, "x").tolist() == [[0, 1], [IGNORE, 0]]


def test_remap_rejects_unmapped_values() -> None:
    with pytest.raises(DataError, match=r"photo-7: label values \[4\]"):
        remap(np.array([[0, 4]], np.uint8), {0: 0}, "photo-7")
