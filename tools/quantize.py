"""Makes an 8-bit copy of a model for small devices, calibrated on training photos only. Run with --help."""

from __future__ import annotations

import argparse
import json
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.calibrate import CalibrationDataReader
from onnxruntime.quantization.shape_inference import quant_pre_process

from facadeseg_rt.data.manifest import Record, read_manifest
from facadeseg_rt.images import read_rgb
from facadeseg_rt.paths import DATA
from facadeseg_rt.runtime import METADATA_KEY, ModelInfo, shrink, working_size


class Photos(CalibrationDataReader):  # type: ignore[misc]
    def __init__(self, records: list[Record], root: Path, side: int) -> None:
        self.batches = self._read(records, root, side)

    @staticmethod
    def _read(records: list[Record], root: Path, side: int) -> Iterator[dict[str, Any]]:
        for record in records:
            image = read_rgb(root / record.image)
            small = shrink(image, *working_size(*image.shape[:2], side))
            yield {"image": small.transpose(2, 0, 1)[None].astype(np.float32)}

    def get_next(self) -> dict[str, Any] | None:
        return next(self.batches, None)


def training_photos(info: ModelInfo, root: Path, count: int) -> list[Record]:
    """Evenly spaced photos from every dataset the model was trained on."""
    chosen = []
    for name in info.datasets:
        photos = [r for r in read_manifest(root / "manifests" / f"{name}.jsonl") if r.split == "train"]
        each = min(len(photos), count // len(info.datasets))
        chosen += [photos[i * len(photos) // each] for i in range(each)]
    return chosen


def left_alone(graph: Any) -> list[str]:
    """Layers that stay in half precision.

    Rounding the encoder costs far too much accuracy, and rounding the layers right before the scores moves
    the thresholds.
    """
    made_by = {name: node for node in graph.node for name in node.output}
    found = [node.name for node in graph.node if node.name.startswith("encoder")]
    for node in graph.node:
        if node.op_type == "Softmax":
            while node.op_type != "Conv":
                node = made_by[node.input[0]]
            found.append(node.name)
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--photos", type=int, default=64)
    args = parser.parse_args()
    model = onnx.load(str(args.weights))
    stored = next(p.value for p in model.metadata_props if p.key == METADATA_KEY)
    info = ModelInfo.from_json(stored)
    with tempfile.TemporaryDirectory() as folder:
        ready = Path(folder) / "ready.onnx"
        quant_pre_process(str(args.weights), str(ready), skip_symbolic_shape=True)
        quantize_static(
            str(ready),
            str(args.out),
            Photos(training_photos(info, args.data, args.photos), args.data, info.side),
            quant_format=QuantFormat.QDQ,
            op_types_to_quantize=["Conv"],
            per_channel=True,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            nodes_to_exclude=left_alone(onnx.load(str(ready)).graph),
            calibrate_method=CalibrationMethod.MinMax,
            # TensorRT accepts no offsets and no rounded bias, and wants the weights rounded inside the graph.
            extra_options={
                "ActivationSymmetric": True,
                "WeightSymmetric": True,
                "QuantizeBias": False,
                "AddQDQPairToWeight": True,
                "CalibMovingAverage": True,
            },
        )
    small = onnx.load(str(args.out))
    if not any(p.key == METADATA_KEY for p in small.metadata_props):
        entry = small.metadata_props.add()
        entry.key, entry.value = METADATA_KEY, stored
        onnx.save(small, str(args.out))
    print(json.dumps({"file": str(args.out), "megabytes": round(args.out.stat().st_size / 1e6, 1)}))


if __name__ == "__main__":
    main()
