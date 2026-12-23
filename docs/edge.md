# Faster on NVIDIA Hardware

`--device tensorrt` runs the model through [TensorRT](https://developer.nvidia.com/tensorrt), NVIDIA's compiler
for neural networks, in half precision. TensorRT is proprietary software that you install yourself. Nothing
else in this project depends on it.

## Desktop

```sh
pip install "facadeseg-rt[gpu]"
pip install tensorrt-cu13-libs==10.16.1.11 --extra-index-url https://pypi.nvidia.com
facadeseg-rt benchmark video.mp4 --device tensorrt
```

ONNX Runtime 1.32 needs TensorRT 10 for CUDA 13. The first start builds an engine for your graphics card, which
takes a few minutes. The engine is kept in the cache folder, so later starts take about a second. If TensorRT
cannot start, the command stops and says so.

To see whether the speed lasts, feed frames at the pace of a camera for ten minutes:

```sh
facadeseg-rt benchmark video.mp4 --device tensorrt --live 30 --seconds 600 --out result.json
```

The result file holds the typical and slowest frame times, the number of dropped frames, the power draw and the
highest temperature.

## Drone Computers

No drone computer has been measured yet, so this project makes no speed claim for one.
