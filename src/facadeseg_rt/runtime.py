"""Runs an exported model. Needs ONNX Runtime only, so predicting never requires PyTorch."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from threading import Lock
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from facadeseg_rt.download import sha256_file
from facadeseg_rt.errors import InputError, MissingExtraError, ResourceError, WeightsError
from facadeseg_rt.images import Rgb
from facadeseg_rt.taxonomy import FACADE_PARTS, Mask, among
from facadeseg_rt.weights import cache_folder

log = logging.getLogger(__name__)
Map = NDArray[np.float32]
Device = Literal["auto", "cpu", "cuda", "tensorrt"]
TILE = 1024
STRIDE = 32
METADATA_KEY = "facadeseg_rt"
_DEVICES = {"TensorrtExecutionProvider": "tensorrt", "CUDAExecutionProvider": "cuda"}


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
        return among(self.part, FACADE_PARTS)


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


def _tensorrt(weights: Path) -> tuple[str, dict[str, Any]]:
    """Building an engine takes minutes, so it is kept, in a folder that belongs to this very model."""
    with suppress(ImportError):  # NVIDIA's pip package. On a Jetson the libraries belong to the system.
        import_module("tensorrt_libs")
    folder = cache_folder() / "tensorrt" / sha256_file(weights)[:16]
    folder.mkdir(parents=True, exist_ok=True)
    options = {
        "trt_fp16_enable": True,
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(folder),
        # One engine for all picture sizes. Without a range, every new size would be built again.
        "trt_profile_min_shapes": f"image:1x3x{STRIDE}x{STRIDE}",
        "trt_profile_opt_shapes": f"image:1x3x{TILE * 9 // 16}x{TILE}",
        "trt_profile_max_shapes": f"image:1x3x{TILE}x{TILE}",
    }
    return "TensorrtExecutionProvider", options


def _providers(device: Device, weights: Path) -> list[Any]:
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
    if device == "tensorrt":
        if "TensorrtExecutionProvider" not in ort.get_available_providers():
            raise ResourceError("This copy of ONNX Runtime has no TensorRT support. See docs/edge.md.")
        return [_tensorrt(weights), cuda, "CPUExecutionProvider"]
    return [cuda, "CPUExecutionProvider"] if available else ["CPUExecutionProvider"]


class Engine:
    """One loaded model."""

    def __init__(self, weights: Path, device: Device = "auto") -> None:
        if not weights.is_file():
            raise WeightsError(f"Model file not found: {weights}")
        providers = _providers(device, weights)
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.log_severity_level = 3

        # ONNX Runtime would round the bias values of an 8-bit model as well, which TensorRT cannot run.
        skipped = ["WeightBiasQuantization"] if device == "tensorrt" else None

        def start(chosen: list[Any]) -> Any:
            # ONNX Runtime can fall back by itself, but prints internal errors to the screen when it does.
            return ort.InferenceSession(
                str(weights), options, providers=chosen, enable_fallback=0, disabled_optimizers=skipped
            )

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
        self.device = _DEVICES.get(self.session.get_providers()[0], "cpu")
        if device == "tensorrt" and self.device != "tensorrt":
            raise ResourceError("TensorRT was requested but its libraries could not start. See docs/edge.md.")
        if device == "cuda" and self.device != "cuda":
            raise ResourceError("CUDA was requested but ONNX Runtime could not start it. Check the driver.")
        if self.device == "cpu" and len(providers) > 1:
            log.warning("The NVIDIA GPU cannot be used, so this runs on the processor, which is slower")

    def infer(self, image: Rgb) -> Prediction:
        """Segment an image whose sides are already multiples of 32."""
        if self.device == "tensorrt" and max(image.shape[:2]) > TILE:
            raise InputError(f"TensorRT works on pieces of up to {TILE} px. Use a smaller --side.")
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
