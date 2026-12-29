"""Finds the default model: a local cache first, then a versioned release, always checked by hash."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from facadeseg_rt.download import fetch, sha256_file
from facadeseg_rt.errors import WeightsError
from facadeseg_rt.registry import SourceFile

# The hash is what makes a download trustworthy. It changes with every released model.
MODEL_VERSION = "0.1.0"
MODEL_FILE = f"facadeseg-rt-{MODEL_VERSION}.onnx"
MODEL_URL = f"https://github.com/PardeshiSourabh/facadeseg-rt/releases/download/v{MODEL_VERSION}/{MODEL_FILE}"
MODEL_SHA256 = "08f51d4d75af48e082a482f3b48d3ca06e709d9e9b83800fb5c074eb5928e1ec"


def cache_folder() -> Path:
    if override := os.environ.get("FACADESEG_RT_CACHE"):
        return Path(override)
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "facadeseg-rt"


def default_weights(*, offline: bool = False) -> Path:
    folder = cache_folder()
    path = folder / MODEL_FILE
    if path.exists() and sha256_file(path) == MODEL_SHA256:
        return path
    if offline:
        raise WeightsError(
            f"No verified model in {folder} and --offline was given. "
            f"Download {MODEL_URL} on another machine and put it there."
        )
    path.unlink(missing_ok=True)
    return fetch(SourceFile(MODEL_URL, MODEL_FILE, MODEL_SHA256), folder)
