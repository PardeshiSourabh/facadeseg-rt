"""Runs an exported model. Needs ONNX Runtime only, so predicting never requires PyTorch."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from .errors import MissingExtraError, ResourceError, WeightsError
from .images import Rgb
from .taxonomy import FACADE_PARTS, Mask

log = logging.getLogger(__name__)
Map = NDArray[np.float32]
Device = Literal["auto", "cpu", "cuda"]
STRIDE = 32
METADATA_KEY = "facadeseg_rt"


@dataclass(slots=True)
class Prediction:
    """What the model says about each pixel, at the resolution it worked at."""

    part: Mask
    confidence: Map
    soiling: Map

    def resized(self, height: int, width: int) -> Prediction:
        if self.part.shape == (height, width):
            return self
        size = (width, height)
        return Prediction(
            part=np.asarray(cv2.resize(self.part, size, interpolation=cv2.INTER_NEAREST), np.uint8),
            confidence=np.asarray(
                cv2.resize(self.confidence, size, interpolation=cv2.INTER_LINEAR), np.float32
            ),
            soiling=np.asarray(cv2.resize(self.soiling, size, interpolation=cv2.INTER_LINEAR), np.float32),
        )

    @property
    def facade(self) -> NDArray[np.bool_]:
        return np.isin(self.part, FACADE_PARTS)


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """Facts stored inside the model file, so that weights always travel with their terms."""

    version: str
    track: str
    licence: str
    datasets: tuple[str, ...]
    soiled_above: float
    clean_below: float
    min_confidence: float
    side: int

    @classmethod
    def from_json(cls, text: str) -> ModelInfo:
        raw: Mapping[str, Any] = json.loads(text)
        return cls(**{**raw, "datasets": tuple(raw["datasets"])})


def working_size(height: int, width: int, side: int) -> tuple[int, int]:
    """Shape for a long side of about ``side``, in multiples the network can handle."""
    scale = side / max(height, width)
    return tuple(max(STRIDE, round(v * scale / STRIDE) * STRIDE) for v in (height, width))  # type: ignore[return-value]


def shrink(image: Rgb, height: int, width: int) -> Rgb:
    """The one resize used in training checks, evaluation and prediction, so that they cannot differ."""
    if image.shape[:2] == (height, width):
        return image
    smaller = height * width < image.shape[0] * image.shape[1]
    mode = cv2.INTER_AREA if smaller else cv2.INTER_LINEAR
    return np.asarray(cv2.resize(image, (width, height), interpolation=mode), np.uint8)


def _providers(device: Device) -> list[Any]:
    try:
        import onnxruntime as ort
    except ImportError as error:
        raise MissingExtraError(
            'ONNX Runtime is missing. Install "facadeseg-rt[cpu]", or "facadeseg-rt[gpu]" for NVIDIA GPUs.'
        ) from error
    if device == "cpu":
        return ["CPUExecutionProvider"]
    available = "CUDAExecutionProvider" in ort.get_available_providers()
    if available and hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    if device == "cuda" and not available:
        raise ResourceError(
            'CUDA was requested but is not available. Install "facadeseg-rt[gpu]" and a driver.'
        )
    cuda = ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"})
    return [cuda, "CPUExecutionProvider"] if available else ["CPUExecutionProvider"]


class Engine:
    """One loaded model."""

    def __init__(self, weights: Path, device: Device = "auto") -> None:
        providers = _providers(device)
        import onnxruntime as ort

        if not weights.is_file():
            raise WeightsError(f"Model file not found: {weights}")
        options = ort.SessionOptions()
        options.log_severity_level = 3

        def start(chosen: list[Any]) -> Any:
            # ONNX Runtime can fall back by itself, but prints internal errors to the screen when it does.
            return ort.InferenceSession(str(weights), options, providers=chosen, enable_fallback=0)

        try:
            try:
                self.session = start(providers)
            except Exception:
                self.session = start(["CPUExecutionProvider"])
        except Exception as error:
            raise WeightsError(f"{weights} could not be loaded as a model: {error}") from error
        stored = self.session.get_modelmeta().custom_metadata_map.get(METADATA_KEY)
        if stored is None:
            raise WeightsError(f"{weights} is not a facadeseg-rt model")
        self.path = weights
        self.info = ModelInfo.from_json(stored)
        self._one_at_a_time = Lock()
        self.device = "cuda" if self.session.get_providers()[0].startswith("CUDA") else "cpu"
        if device == "cuda" and self.device != "cuda":
            raise ResourceError("CUDA was requested but ONNX Runtime could not start it. Check the driver.")
        if self.device == "cpu" and len(providers) > 1:
            log.warning("The NVIDIA GPU cannot be used, so this runs on the processor, which is slower")

    def infer(self, image: Rgb) -> Prediction:
        """Segment an image whose sides are already multiples of 32."""
        batch = image.transpose(2, 0, 1)[None].astype(np.float32)
        try:
            # On CUDA, overlapping calls into one session return corrupted maps without any error.
            with self._one_at_a_time:
                part, confidence, soiling = self.session.run(
                    ["part", "confidence", "soiling"], {"image": batch}
                )
        except Exception as error:
            if "memory" in str(error).lower():
                raise ResourceError("Out of memory. Try a smaller --side or --device cpu.") from error
            raise
        return Prediction(part[0], confidence[0], soiling[0])

    def predict(self, image: Rgb, side: int | None = None) -> Prediction:
        height, width = working_size(image.shape[0], image.shape[1], side or self.info.side)
        return self.infer(shrink(image, height, width))
