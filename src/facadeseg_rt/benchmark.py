"""Measures the whole path from encoded video to finished overlay, not just the network."""

from __future__ import annotations

import platform
import shutil
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from facadeseg_rt.errors import InputError
from facadeseg_rt.predict import FacadeSegmenter, predict_tiled
from facadeseg_rt.report import overlay
from facadeseg_rt.runtime import shrink, working_size
from facadeseg_rt.smoothing import Smoother
from facadeseg_rt.video import VideoReader


def _command(*parts: str) -> str:
    if shutil.which(parts[0]) is None:
        return ""
    done = subprocess.run(parts, capture_output=True, text=True, timeout=20, check=False)
    return done.stdout.strip() if done.returncode == 0 else ""


def hardware() -> dict[str, str]:
    """Names of the processor and graphics card, for printing beside every speed figure."""
    cpu = platform.processor() or platform.machine()
    info = Path("/proc/cpuinfo")
    if info.exists():
        names = [
            line.partition(":")[2].strip() for line in info.read_text().splitlines() if "model name" in line
        ]
        cpu = names[0] if names else cpu
    model = Path("/proc/device-tree/model")
    out = {"cpu": cpu, "system": f"{platform.system()} {platform.release()}"}
    if model.exists():
        out["board"] = model.read_text().strip("\x00\n ")
    if gpu := _command("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"):
        out["gpu"], _, out["driver"] = gpu.splitlines()[0].partition(", ")
    return out


def _power() -> tuple[float, float] | None:
    """Watts and degrees Celsius of the first NVIDIA card."""
    text = _command("nvidia-smi", "--query-gpu=power.draw,temperature.gpu", "--format=csv,noheader,nounits")
    try:
        watts, celsius = text.splitlines()[0].split(",")
        return float(watts), float(celsius)
    except (IndexError, ValueError):
        return None


def _percentiles(values: list[float]) -> dict[str, float]:
    return {
        name: round(float(np.percentile(values, q)), 2) for name, q in (("p50", 50), ("p95", 95), ("p99", 99))
    }


def benchmark(
    segmenter: FacadeSegmenter,
    video: Path,
    *,
    seconds: float = 30,
    side: int | None = None,
    smooth: bool = True,
    live_fps: float | None = None,
) -> dict[str, Any]:
    """Process a video for ``seconds``, looping it if needed.

    With ``live_fps`` frames arrive on a clock, as from a camera. A frame that arrives while an
    earlier one is still in work is dropped and counted.
    """
    side = side or segmenter.info.side
    stages: dict[str, list[float]] = defaultdict(list)
    totals: list[float] = []
    readings: list[tuple[float, float]] = []
    smoother = Smoother()
    dropped, warm, size = 0, 0, (0, 0)
    started = checked = time.perf_counter()
    while time.perf_counter() - started < seconds:
        with VideoReader(video) as reader:
            smoother.reset()
            before = len(totals) + warm
            while time.perf_counter() - started < seconds:
                marks = [time.perf_counter()]
                frame = reader.read()
                if frame is None:
                    break
                marks.append(time.perf_counter())
                size = (frame.shape[1], frame.shape[0])
                small = shrink(frame, *working_size(frame.shape[0], frame.shape[1], side))
                marks.append(time.perf_counter())
                maps = predict_tiled(segmenter.engine, small)
                marks.append(time.perf_counter())
                if smooth:
                    maps = smoother(frame, maps)
                marks.append(time.perf_counter())
                overlay(frame, maps, segmenter.info, out=frame)
                marks.append(time.perf_counter())
                spent = (marks[-1] - marks[0]) * 1000
                if warm < 20:  # the first frames include one-off setup in the driver
                    warm += 1
                    started = checked = time.perf_counter()
                    continue
                names = ("decode", "resize", "network", "smoothing", "overlay")
                for name, a, b in zip(names, marks, marks[1:], strict=False):
                    stages[name].append((b - a) * 1000)
                totals.append(spent)
                if live_fps:
                    gap = 1000 / live_fps
                    missed = int(spent // gap)
                    dropped += missed
                    time.sleep(max(0.0, ((missed + 1) * gap - spent) / 1000))
                if time.perf_counter() - checked > 5:
                    checked = time.perf_counter()
                    if reading := _power():
                        readings.append(reading)
            if len(totals) + warm == before:
                raise InputError(f"{video} has no readable frames")
    result: dict[str, Any] = {
        "hardware": hardware(),
        "device": segmenter.engine.device,
        "model": segmenter.info.version,
        "video": {"name": video.name, "width": size[0], "height": size[1]},
        "working_side": side,
        "frames": len(totals),
        "seconds": round(time.perf_counter() - started, 1),
        "latency_ms": _percentiles(totals),
        "fps": round(1000 / float(np.mean(totals)), 1),
        "stages_ms": {name: _percentiles(values) for name, values in stages.items()},
    }
    if live_fps:
        result["live"] = {"camera_fps": live_fps, "dropped": dropped, "arrived": len(totals) + dropped}
    if readings:
        watts, celsius = zip(*readings, strict=True)
        result["power"] = {"mean_watts": round(float(np.mean(watts)), 1), "peak_celsius": max(celsius)}
    return result
