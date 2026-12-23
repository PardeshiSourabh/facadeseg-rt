from pathlib import Path

import numpy as np
import onnx
import pytest

from facadeseg_rt.errors import WeightsError
from facadeseg_rt.export import Parity, compare, export, weights_licence
from facadeseg_rt.model import Scaling
from facadeseg_rt.networks import build
from facadeseg_rt.registry import load_registry
from facadeseg_rt.runtime import Engine, ModelInfo, working_size

INFO = ModelInfo("1.2.3", "releasable", "CC BY 4.0", ("a", "b"), 0.5, 0.3, 0.4, 256)


def photos() -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    return [rng.integers(0, 256, (h, w, 3), np.uint8) for h, w in ((300, 400), (512, 256), (333, 777))]


@pytest.mark.parametrize("encoder", ["mobilenetv3_large_100.ra_in1k", "pidnet-s"])
def test_exported_model_matches_pytorch_at_several_sizes(encoder: str, tmp_path: Path) -> None:
    model = build(encoder, 32, pretrained=False).eval()
    module = export(model, INFO, tmp_path / "m.onnx", Scaling(1.3, 0.8, -0.5))
    parity = compare(module, Engine(tmp_path / "m.onnx", "cpu"), photos(), 256)
    assert parity.largest_gap < 1e-3
    parity.check()


def test_file_says_nothing_about_the_computer_that_made_it(tiny_model: Path) -> None:
    content = tiny_model.read_bytes()
    assert b"stack_trace" not in content and str(Path.home()).encode() not in content
    names = [node.name for node in onnx.load(str(tiny_model)).graph.node]
    assert len(set(names)) == len(names)
    assert any(name.startswith("encoder") for name in names)


def test_facts_travel_with_the_model(tiny_model: Path) -> None:
    info = Engine(tiny_model, "cpu").info
    assert (info.version, info.track, info.datasets) == ("0.0.1", "releasable", ("drawn",))


def test_poor_parity_is_an_error() -> None:
    with pytest.raises(WeightsError, match="does not match"):
        Parity(0.98, 1.0, 0.001).check()


def test_working_size_is_a_multiple_of_32_and_keeps_shape() -> None:
    assert working_size(1080, 1920, 1024) == (576, 1024)
    assert working_size(4000, 3000, 1024) == (1024, 768)
    assert working_size(10, 5000, 1024) == (32, 1024)


def test_licence_of_weights_follows_the_data() -> None:
    registry = load_registry(Path(__file__).parents[1] / "configs" / "datasets.toml")
    assert weights_licence(["hznu", "bfdd"], registry) == "CC BY 4.0"
    assert weights_licence(["hznu", "dacl10k"], registry) == "Research only, trained on dacl10k"
