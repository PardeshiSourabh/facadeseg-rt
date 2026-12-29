"""Reading and writing image files, with errors a user can act on."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from facadeseg_rt.errors import DataError
from facadeseg_rt.taxonomy import Mask

Rgb = NDArray[np.uint8]


def read_rgb(path: Path, flags: int = cv2.IMREAD_COLOR) -> Rgb:
    image = cv2.imread(str(path), flags)
    if image is None:
        raise DataError(f"could not read {path}")
    return np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), np.uint8)


def read_mask(path: Path) -> Mask:
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise DataError(f"could not read {path}")
    return np.asarray(mask, np.uint8)


def write_rgb(path: Path, image: Rgb, quality: int = 92) -> None:
    write_raw(path, np.asarray(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), np.uint8), quality)


def write_raw(path: Path, image: NDArray[np.uint8], quality: int = 92) -> None:
    """Write a mask, or an image that is already in OpenCV's channel order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    options = [cv2.IMWRITE_JPEG_QUALITY, quality] if path.suffix.lower() in {".jpg", ".jpeg"} else []
    if not cv2.imwrite(str(path), image, options):
        raise OSError(f"could not write {path}")
