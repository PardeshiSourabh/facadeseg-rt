"""Turns a checkpoint into one self-describing ONNX file and proves that it behaves the same."""

from __future__ import annotations

import ast
import json
import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from facadeseg_rt.errors import WeightsError
from facadeseg_rt.images import Rgb
from facadeseg_rt.model import Deployed, Scaling
from facadeseg_rt.registry import Registry
from facadeseg_rt.runtime import METADATA_KEY, Engine, ModelInfo, shrink, working_size

log = logging.getLogger(__name__)
OPSET = 20


@dataclass(frozen=True, slots=True)
class Parity:
    """Largest differences found between PyTorch and the exported file."""

    parts_agreement: float
    soiling_agreement: float
    largest_gap: float

    def check(self) -> None:
        if min(self.parts_agreement, self.soiling_agreement) < 0.999 or self.largest_gap > 0.02:
            raise WeightsError(f"The exported model does not match PyTorch: {self}")


def compare(module: Deployed, engine: Engine, images: Sequence[Rgb], side: int) -> Parity:
    device = next(module.parameters()).device
    parts, soiling, gaps = [], [], []
    for image in images:
        height, width = working_size(image.shape[0], image.shape[1], side)
        small = shrink(image, height, width)
        with torch.inference_mode():
            batch = torch.from_numpy(small.transpose(2, 0, 1)[None].copy()).to(device).float()
            part, confidence, dirt = (t[0].cpu().numpy() for t in module(batch))
        other = engine.infer(small)
        cut = engine.info.soiled_above
        parts.append(float((part == other.part).mean()))
        soiling.append(float(((dirt >= cut) == (other.soiling >= cut)).mean()))
        gaps.append(
            float(max(np.abs(dirt - other.soiling).max(), np.abs(confidence - other.confidence).max()))
        )
    return Parity(min(parts), min(soiling), max(gaps))


def weights_licence(datasets: Sequence[str], registry: Registry) -> str:
    """The licence text shown with the weights: CC BY 4.0, unless a dataset forbids commercial use."""
    blocked = [d for d in datasets if not registry[d].commercial_use]
    return f"Research only, trained on {', '.join(blocked)}" if blocked else "CC BY 4.0"


def _tidy(file: Any) -> None:
    """Name every step after the module it came from, and drop the exporter's notes.

    Those notes hold stack traces with the folder names of the computer that made the file.
    """
    for index, node in enumerate(file.graph.node):
        notes = {p.key: p.value for p in node.metadata_props}
        scopes = [
            s
            for s in ast.literal_eval(notes.get("pkg.torch.onnx.name_scopes", "[]"))
            if s.startswith("model.")
        ]
        place = scopes[-1].removeprefix("model.") if scopes else "output"
        node.name = f"{place}/{node.op_type}/{index}"
    for item in (file, file.graph, *file.graph.node, *file.graph.value_info, *file.graph.initializer):
        del item.metadata_props[:]
        item.doc_string = ""


def export(model: nn.Module, info: ModelInfo, path: Path, scaling: Scaling | None = None) -> Deployed:
    """Write ``path``. Height and width stay free, in multiples of 32."""
    import onnx

    module = Deployed(model.float().cpu(), scaling).eval()
    example = torch.zeros(1, 3, 256, 320)
    axes = {0: "batch", 2: "height", 3: "width"}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        module,
        (example,),
        str(path),
        input_names=["image"],
        output_names=["part", "confidence", "soiling"],
        opset_version=OPSET,
        dynamo=True,
        external_data=False,
        dynamic_shapes={"image": dict.fromkeys(axes, torch.export.Dim.DYNAMIC)},
        verbose=False,
    )
    graph = onnx.load(str(path))
    _tidy(graph)
    entry = graph.metadata_props.add()
    entry.key, entry.value = METADATA_KEY, json.dumps(asdict(info))
    onnx.checker.check_model(graph)
    onnx.save(graph, str(path))
    return module
