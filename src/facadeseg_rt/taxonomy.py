"""Classes for the two outputs, and the rule that turns dataset labels into them."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import IntEnum

import numpy as np
from numpy.typing import NDArray

from facadeseg_rt.errors import DataError

IGNORE = 255

Mask = NDArray[np.uint8]


class Part(IntEnum):
    BACKGROUND = 0
    WALL = 1
    WINDOW = 2
    DOOR = 3
    OBSTRUCTION = 4


class Soiling(IntEnum):
    CLEAN = 0
    SOILED = 1


FACADE_PARTS = (Part.WALL, Part.WINDOW, Part.DOOR)
# No training data labels dirt on glass, and dark or reflecting panes look much like it. Until such
# labels exist, windows are found but not judged.
ASSESSED_PARTS = (Part.WALL, Part.DOOR)

# Checked for colour-blind readers: the three hues against each other, and red against amber.
PART_COLOURS: dict[Part, tuple[int, int, int]] = {
    Part.BACKGROUND: (84, 92, 102),
    Part.WALL: (196, 189, 174),
    Part.WINDOW: (42, 120, 214),
    Part.DOOR: (181, 71, 159),
    Part.OBSTRUCTION: (59, 154, 78),
}
SOILED_COLOUR = (214, 48, 49)
UNSURE_COLOUR = (224, 161, 0)


def among(mask: Mask, parts: Sequence[Part]) -> NDArray[np.bool_]:
    """Where the mask shows one of these parts. Much faster than ``numpy.isin`` on a video frame."""
    found = np.zeros(mask.shape, np.bool_)
    for part in parts:
        found |= mask == part
    return found


def remap(labels: NDArray[np.integer], table: Mapping[int, int], source: str) -> Mask:
    """Translate a dataset's own IDs. An ID missing from the table is an error, never a guess."""
    present = np.unique(labels)
    unknown = [int(v) for v in present if int(v) not in table]
    if unknown:
        raise DataError(f"{source}: label values {unknown} are not mapped to any class")
    lut = np.full(int(present.max()) + 1, IGNORE, dtype=np.uint8)
    for value in present:
        lut[int(value)] = table[int(value)]
    return np.asarray(lut[labels], np.uint8)
