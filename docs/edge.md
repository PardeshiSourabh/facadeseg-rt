# Faster on NVIDIA Hardware

`--device tensorrt` runs the model through [TensorRT](https://developer.nvidia.com/tensorrt), NVIDIA's compiler
for neural networks, in half precision. TensorRT is proprietary software that you install yourself. Nothing
else in this project depends on it.

## Desktop

Install FacadeSeg-RT as in the [quickstart](../README.md#quickstart), with `[gpu]` instead of `[cpu]`. Then add
TensorRT:

```sh
pip install tensorrt-cu13-libs==10.16.1.11 --extra-index-url https://pypi.nvidia.com
facadeseg-rt benchmark video.mp4 --device tensorrt
```

ONNX Runtime 1.32 needs TensorRT 10 for CUDA 13. The first start builds an engine for your graphics card, which
takes a few minutes. The engine is kept in the cache folder, so later starts take about a second. If TensorRT
cannot start, the command stops and says so.

[The results](results/README.md#faster-versions-of-the-same-model) compare its answers and its speed with the
original.

To see whether the speed lasts, feed frames at the pace of a camera for ten minutes:

```sh
facadeseg-rt benchmark video.mp4 --device tensorrt --live 30 --seconds 600 --out result.json
```

The result file holds the typical and slowest frame times, the number of dropped frames, the power draw and the
highest temperature.

## An 8-Bit Copy

`tools/quantize.py` makes a copy of the model whose decoder works with 8-bit numbers, calibrated on training
photos. The encoder stays as it is, because rounding it cost far too much accuracy. The copy is meant for
hardware that is faster with 8-bit numbers. On the desktop it was no faster than the original, so it is not part
of the release:

```sh
python tools/quantize.py --weights facadeseg-rt-0.1.0.onnx --out facadeseg-rt-0.1.0-int8.onnx
```

## Drone Computers

No drone computer has been measured yet, so this project makes no speed claim for one.
