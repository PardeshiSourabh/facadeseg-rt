"""The ``facadeseg-rt`` command."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from facadeseg_rt.errors import FacadeSegError, InputError, MissingExtraError
from facadeseg_rt.paths import CONFIGS, DATA, RUNS
from facadeseg_rt.version import __version__

log = logging.getLogger("facadeseg_rt")
DEVICES = ("auto", "cpu", "cuda", "tensorrt")
TRAIN_HINT = 'This command needs the training packages. Install "facadeseg-rt[train,compare]".'


class _JsonLines(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(record.created)),
            "level": record.levelname.lower(),
            "message": record.getMessage(),
        }
        return json.dumps(entry)


def _logging(level: str, as_json: bool) -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_JsonLines() if as_json else logging.Formatter("%(message)s"))
    log.handlers[:] = [handler]
    log.setLevel(level.upper())
    log.propagate = False


def _show(data: Any) -> None:
    print(json.dumps(data, indent=2, default=str))


def _percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def _segmenter(args: argparse.Namespace) -> Any:
    from facadeseg_rt.predict import FacadeSegmenter

    return FacadeSegmenter(args.weights, args.device, args.offline)


def _predict_video(segmenter: Any, path: Path, args: argparse.Namespace) -> dict[str, Any]:
    from dataclasses import asdict

    from facadeseg_rt.report import SCHEMA_VERSION, about, overlay, states, summarise
    from facadeseg_rt.smoothing import Smoother
    from facadeseg_rt.video import VideoReader, VideoWriter

    smoother = Smoother() if not args.no_smoothing else None
    timeline: list[dict[str, Any]] = []
    soiled = unsure = 0.0
    count = 0
    target = args.out / f"{path.stem}_overlay.mp4"
    with VideoReader(path) as reader, VideoWriter(target, reader.fps) as writer:
        for index, frame in enumerate(reader):
            maps = segmenter.predict(frame, args.side).maps
            if smoother:
                maps = smoother(frame, maps)
            writer.write(overlay(frame, maps, segmenter.info, out=frame))
            summary = summarise(maps, states(maps, segmenter.info))
            soiled, unsure, count = soiled + summary.soiled_share, unsure + summary.unsure_share, count + 1
            if index % max(1, round(reader.fps)) == 0:
                timeline.append({"seconds": round(index / reader.fps, 2), **asdict(summary)})
        fps = reader.fps
    if not count:
        raise InputError(f"{path} has no readable frames")
    return {
        "schema_version": SCHEMA_VERSION,
        "source": path.name,
        "frames": count,
        "fps": round(fps, 3),
        **about(segmenter.info),
        "summary": {"soiled_share": round(soiled / count, 4), "unsure_share": round(unsure / count, 4)},
        "timeline": timeline,
    }


def _predict_image(segmenter: Any, path: Path, args: argparse.Namespace) -> dict[str, Any]:
    from facadeseg_rt.images import write_raw, write_rgb
    from facadeseg_rt.inspection import state_mask
    from facadeseg_rt.report import states

    result = segmenter.predict(path, args.side)
    full = result.maps.resized(*result.image.shape[:2])
    found = states(full, segmenter.info)
    write_rgb(args.out / f"{path.stem}_overlay.jpg", result.overlay())
    write_raw(args.out / f"{path.stem}_parts.png", full.part)
    write_raw(args.out / f"{path.stem}_soiling.png", state_mask(found))
    report: dict[str, Any] = result.report
    return report


def predict(args: argparse.Namespace) -> None:
    from facadeseg_rt.inspection import IMAGE_SUFFIXES, image_files
    from facadeseg_rt.video import VIDEO_SUFFIXES

    source: Path = args.source
    if not source.exists():
        raise InputError(f"File not found: {source}")
    files = image_files(source) if source.is_dir() else [source]
    suffix = files[0].suffix.lower()
    if suffix not in IMAGE_SUFFIXES | VIDEO_SUFFIXES:
        known = ", ".join(sorted(IMAGE_SUFFIXES | VIDEO_SUFFIXES))
        raise InputError(f"{source}: unsupported file type. Supported: {known}")
    segmenter = _segmenter(args)
    args.out.mkdir(parents=True, exist_ok=True)
    for path in files:
        handler = _predict_video if path.suffix.lower() in VIDEO_SUFFIXES else _predict_image
        report = handler(segmenter, path, args)
        (args.out / f"{path.stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        totals = report["summary"]
        dirty, unsure = _percent(totals["soiled_share"]), _percent(totals["unsure_share"])
        print(f"{path.name}: {dirty} of the walls and doors is dirty, {unsure} needs a closer look")
    print(f"Results are in {args.out}")


def inspect(args: argparse.Namespace) -> None:
    from facadeseg_rt.inspection import inspect as run

    plan = run(_segmenter(args), args.source, args.out, args.every)
    dirty, unsure = (_percent(plan["summary"][k]) for k in ("soiled_share", "unsure_share"))
    print(f"{dirty} of the mapped walls and doors is dirty, {unsure} needs a closer look")
    for r in plan["regions"][:5]:
        share = _percent(r["share_of_facade"])
        print(f"{r['rank']}. {r['part']}, {share} of the facade, best seen in {r['best_view']}")
    print(f"The map and cleaning list are in {args.out}")


def prepare(args: argparse.Namespace) -> None:
    from facadeseg_rt.data.adapters import ADAPTERS
    from facadeseg_rt.data.prepare import prepare as run
    from facadeseg_rt.registry import load_registry

    registry = load_registry(args.registry)
    for name in args.dataset:
        if name not in ADAPTERS:
            raise InputError(f"Unknown dataset {name}. Known: {', '.join(ADAPTERS)}")
    for name in args.dataset:
        print(run(registry[name], args.data, args.splits, workers=args.workers))


def train(args: argparse.Namespace) -> None:
    from facadeseg_rt.train import load_config
    from facadeseg_rt.train import train as run

    paths = {"root": args.data, "runs": args.runs, "registry": args.registry}
    print(run(load_config(args.config), **paths, device=args.device, resume=args.resume))


def _contender(args: argparse.Namespace) -> tuple[str, Any, float, Any]:
    """Name, predictor and dirt threshold of whatever is being scored."""
    from facadeseg_rt.runtime import Engine

    if args.weights:
        engine = Engine(args.weights, args.device)
        info = engine.info
        return info.version, lambda image: engine.predict(image, args.side), info.soiled_above, info
    if args.device == "tensorrt":
        raise InputError("--device tensorrt needs an exported model, given with --weights")
    from facadeseg_rt.comparators import COMPARATORS
    from facadeseg_rt.data.manifest import read_manifest
    from facadeseg_rt.release import tune
    from facadeseg_rt.train import pick_device

    model = COMPARATORS[args.comparator](pick_device(args.device))
    # Tuned on the same validation images and by the same rule as our own model.
    tuning = [r for r in read_manifest(args.data / "manifests" / f"{args.tune_on}.jsonl") if r.split == "val"]
    return model.name, model, tune(model, tuning, args.data)[0], None


def evaluate(args: argparse.Namespace) -> None:
    from facadeseg_rt.data.manifest import read_manifest
    from facadeseg_rt.evaluate import evaluate as run

    chosen = {}
    for name in args.dataset:
        path = args.data / "manifests" / f"{name}.jsonl"
        if not path.exists():
            raise InputError(f"{name} is not prepared. Run: facadeseg-rt prepare {name}")
        chosen[name] = [r for r in read_manifest(path) if r.split == args.split]
        if not chosen[name]:
            raise InputError(f"{name} has no {args.split} images")
    model, predict, threshold, info = _contender(args)
    results: dict[str, Any] = {"model": model}
    for name, records in chosen.items():
        results[f"{name}/{args.split}"] = run(predict, threshold, records, args.data, info=info)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    _show(results)


def export(args: argparse.Namespace) -> None:
    from facadeseg_rt.release import export_checkpoint

    _show(export_checkpoint(args.checkpoint, args.out, args.data, args.registry, args.version))


def benchmark(args: argparse.Namespace) -> None:
    from facadeseg_rt.benchmark import benchmark as run

    result = run(
        _segmenter(args),
        args.source,
        seconds=args.seconds,
        side=args.side,
        smooth=not args.no_smoothing,
        live_fps=args.live,
    )
    if args.out:
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    _show(result)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="facadeseg-rt",
        description="Segments building facades and maps where they are dirty.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--log-level", default="info", choices=["debug", "info", "warning", "error"])
    parser.add_argument("--log-json", action="store_true", help="write log lines as JSON")
    parser.add_argument("--debug", action="store_true", help="show the full error trace")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    model = argparse.ArgumentParser(add_help=False)
    model.add_argument("--weights", type=Path, help="model file; the released model is used by default")
    model.add_argument("--device", default="auto", choices=DEVICES)
    model.add_argument("--offline", action="store_true", help="never download, use the cached model only")
    model.add_argument("--side", type=int, help="working size of the long edge in pixels")
    data = argparse.ArgumentParser(add_help=False)
    data.add_argument("--data", type=Path, default=DATA)
    data.add_argument("--registry", type=Path, default=CONFIGS / "datasets.toml")

    p = commands.add_parser("predict", parents=[model], help="segment an image, a video or a folder")
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, default=Path("facade-results"))
    p.add_argument("--no-smoothing", action="store_true", help="label each video frame on its own")
    p.set_defaults(run=predict)

    p = commands.add_parser("inspect", parents=[model], help="stitch a facade map and rank what to clean")
    p.add_argument("source", type=Path, help="video, folder of overlapping photos, or one photo")
    p.add_argument("--out", type=Path, default=Path("facade-inspection"))
    p.add_argument("--every", type=float, default=0.5, help="seconds between video frames used for the map")
    p.set_defaults(run=inspect)

    p = commands.add_parser("prepare", parents=[data], help="download and convert training datasets")
    p.add_argument("dataset", nargs="+")
    p.add_argument("--splits", type=Path, default=CONFIGS / "splits")
    p.add_argument("--workers", type=int, default=8)
    p.set_defaults(run=prepare)

    p = commands.add_parser("train", parents=[data], help="train from a config file")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--runs", type=Path, default=RUNS)
    p.add_argument("--device", default="auto")
    p.add_argument("--resume", action="store_true")
    p.set_defaults(run=train)

    p = commands.add_parser("evaluate", parents=[data], help="score a model on a prepared dataset")
    p.add_argument("dataset", nargs="+")
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--weights", type=Path)
    which.add_argument("--comparator", choices=["clipseg", "grounded-sam"], help="an off-the-shelf model")
    p.add_argument("--tune-on", default="bfdd", help="dataset that sets the comparator's dirt threshold")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--device", default="auto", choices=DEVICES)
    p.add_argument("--side", type=int)
    p.add_argument("--out", type=Path)
    p.set_defaults(run=evaluate)

    p = commands.add_parser("export", parents=[data], help="calibrate a checkpoint and write an ONNX model")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--version", required=True)
    p.set_defaults(run=export)

    p = commands.add_parser("benchmark", parents=[model], help="measure end-to-end video speed")
    p.add_argument("source", type=Path)
    p.add_argument("--seconds", type=float, default=30)
    p.add_argument("--live", type=float, metavar="FPS", help="feed frames on a clock and count dropped ones")
    p.add_argument("--no-smoothing", action="store_true")
    p.add_argument("--out", type=Path)
    p.set_defaults(run=benchmark)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    _logging("debug" if args.debug else args.log_level, args.log_json)
    try:
        args.run(args)
    except ImportError as error:
        if args.debug:
            raise
        name = (error.name or "").partition(".")[0]
        if name not in {"torch", "timm", "onnx", "onnxscript", "pyarrow", "transformers"}:
            raise
        log.error("%s", TRAIN_HINT)
        return MissingExtraError.exit_code
    except FacadeSegError as error:
        if args.debug:
            raise
        log.error("%s", error)
        return error.exit_code
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        if args.debug:
            raise
        log.error("Unexpected problem: %s. Run again with --debug for details.", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
