import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from facadeseg_rt import FacadeSegmenter
from facadeseg_rt.errors import InputError, ResourceError, WeightsError
from facadeseg_rt.predict import open_image, predict_tiled
from facadeseg_rt.runtime import Engine, ModelInfo, Prediction
from facadeseg_rt.weights import default_weights

ROTATE_90 = 6


class Echo:
    """Stands in for the network: soiling is the red channel, so any seam or shift is visible."""

    info = ModelInfo("0", "releasable", "CC BY 4.0", (), 0.5, 0.3, 0.4, 256)
    device = "cpu"

    def __init__(self) -> None:
        self.shapes: set[tuple[int, ...]] = set()

    def infer(self, image: np.ndarray) -> Prediction:
        self.shapes.add(image.shape[:2])
        red = image[..., 0].astype(np.float32) / 255
        return Prediction((image[..., 1] % 5).astype(np.uint8), red, red)


@pytest.mark.parametrize("shape", [(96, 96), (160, 416), (512, 480), (416, 96)])
def test_tiles_join_without_seams(shape: tuple[int, int]) -> None:
    image = np.random.default_rng(0).integers(0, 256, (*shape, 3), np.uint8)
    engine = Echo()
    out = predict_tiled(engine, image, tile=160, margin=32)  # type: ignore[arg-type]
    assert np.array_equal(out.part, image[..., 1] % 5)
    assert np.allclose(out.soiling, image[..., 0] / 255)
    assert all(h <= 160 and w <= 160 for h, w in engine.shapes)


def test_photo_is_turned_upright(tmp_path: Path) -> None:
    pixels = np.zeros((40, 80, 3), np.uint8)
    pixels[:, :40] = 255
    exif = Image.Exif()
    exif[274] = ROTATE_90
    Image.fromarray(pixels).save(tmp_path / "a.jpg", exif=exif, quality=95)
    image = open_image(tmp_path / "a.jpg")
    assert image.shape == (80, 40, 3)
    assert image[:35].mean() > 240 and image[45:].mean() < 15


@pytest.mark.parametrize("content", [b"", b"not an image", b"\xff\xd8\xff\xe0truncated"])
def test_damaged_files_give_a_clear_error(tmp_path: Path, content: bytes) -> None:
    (tmp_path / "bad.jpg").write_bytes(content)
    with pytest.raises(InputError, match="not a readable image"):
        open_image(tmp_path / "bad.jpg")


def test_result_reports_in_image_pixels(tiny_model: Path) -> None:
    image = np.random.default_rng(0).integers(0, 256, (300, 500, 3), np.uint8)
    result = FacadeSegmenter(tiny_model, "cpu").predict(image)
    assert (result.report["height"], result.report["width"]) == (300, 500)
    assert result.overlay().shape == image.shape


def test_wrong_array_is_rejected(tiny_model: Path) -> None:
    with pytest.raises(InputError, match="RGB image"):
        FacadeSegmenter(tiny_model, "cpu").predict(np.zeros((10, 10), np.uint8))


def test_other_onnx_files_are_rejected(tmp_path: Path) -> None:
    (tmp_path / "x.onnx").write_bytes(b"junk")
    with pytest.raises(WeightsError, match="could not be loaded"):
        Engine(tmp_path / "x.onnx", "cpu")


def test_a_gpu_that_cannot_start_is_reported_in_one_line(
    tiny_model: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import onnxruntime as ort

    start = ort.InferenceSession

    def without_gpu(path: str, options: Any, providers: list[Any], **more: Any) -> Any:
        if providers != ["CPUExecutionProvider"]:
            raise RuntimeError("no CUDA-capable device is detected")
        return start(path, options, providers=providers, **more)

    both = [("CUDAExecutionProvider", {}), "CPUExecutionProvider"]
    monkeypatch.setattr("facadeseg_rt.runtime._providers", lambda device, weights: both)
    monkeypatch.setattr(ort, "InferenceSession", without_gpu)
    assert Engine(tiny_model).device == "cpu"
    assert [r.message for r in caplog.records] == [
        "The NVIDIA GPU cannot be used, so this runs on the processor, which is slower"
    ]
    with pytest.raises(ResourceError, match="CUDA was requested"):
        Engine(tiny_model, "cuda")


def test_tensorrt_never_falls_back_unnoticed(
    tiny_model: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FACADESEG_RT_CACHE", str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(ResourceError, match="TensorRT"):
        Engine(tiny_model, "tensorrt")


def test_a_picture_beyond_the_range_of_the_tensorrt_engine_is_refused(tiny_model: Path) -> None:
    engine = Engine(tiny_model, "cpu")
    engine.device = "tensorrt"
    with pytest.raises(InputError, match="--side"):
        engine.infer(np.zeros((32, 1056, 3), np.uint8))


def test_offline_without_a_cached_model_explains_what_to_do(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FACADESEG_RT_CACHE", str(tmp_path))
    with pytest.raises(WeightsError, match="--offline"):
        default_weights(offline=True)


def test_threads_never_overlap_inside_one_session(tiny_model: Path) -> None:
    engine = Engine(tiny_model, device="cpu")
    session, inside, most = engine.session, 0, 0

    class Watched:
        def run(self, *args: Any) -> Any:
            nonlocal inside, most
            inside += 1
            most = max(most, inside)
            time.sleep(0.01)
            try:
                return session.run(*args)
            finally:
                inside -= 1

    engine.session = Watched()
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(engine.infer, [np.zeros((64, 64, 3), np.uint8)] * 8))
    assert most == 1
