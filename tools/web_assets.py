"""Fills web/public/data with a model, an inspection and a photo. Run: python tools/web_assets.py --help"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

from facadeseg_rt import FacadeSegmenter
from facadeseg_rt.images import write_rgb
from facadeseg_rt.inspection import inspect
from facadeseg_rt.predict import open_image

OUT = Path(__file__).parents[1] / "web" / "public" / "data"


def write_json(path: Path, content: dict[str, Any]) -> None:
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="model file, by default the released one")
    parser.add_argument("--inspect", type=Path, required=True, help="video or folder of photos to show first")
    parser.add_argument("--every", type=float, default=0.5, help="seconds between frames taken from a video")
    parser.add_argument(
        "--photo", type=Path, required=True, help="sample for the page where visitors try one"
    )
    args = parser.parse_args()
    segmenter = FacadeSegmenter(args.weights)
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    shutil.copyfile(segmenter.engine.path, OUT / "model.onnx")
    write_json(OUT / "model.json", asdict(segmenter.info))
    plan = inspect(segmenter, args.inspect, OUT / "example", args.every)
    sample = open_image(args.photo)
    write_rgb(OUT / "sample.jpg", sample)
    # The browser runs the same model on the same photo, so its answer can be checked against this one.
    write_json(OUT / "sample.json", segmenter.predict(OUT / "sample.jpg").report)
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e6
    print(f"{len(plan['views'])} views and {len(plan['regions'])} dirty areas, {size:.0f} MB in {OUT}")


if __name__ == "__main__":
    main()
