"""Trains the two-headed network from a config file, with resumable checkpoints and a run record."""

from __future__ import annotations

import json
import logging
import platform
import subprocess
import time
import tomllib
from collections.abc import Callable, Iterator, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Sampler

from . import evaluate
from .data.loader import Batch, Source, TrainingViews
from .data.manifest import Record, read_manifest
from .data.prepare import balance
from .data.splits import check_leakage
from .download import sha256_file
from .errors import DataError, ResourceError
from .images import Rgb
from .losses import class_weights
from .metrics import class_scores
from .model import Deployed, Scaling
from .networks import build, training_loss
from .registry import Track, enforce, load_registry
from .runtime import Prediction, shrink, working_size
from .taxonomy import Part, Soiling

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TrainConfig:
    name: str
    track: Track
    sources: tuple[Source, ...]
    test: tuple[str, ...]
    # Name of a set of teacher labels made by ``prepare --teacher``. They only fill what people left blank.
    teacher: str | None = None
    seed: int = 1
    encoder: str = "mobilenetv3_large_100.ra_in1k"
    width: int = 128
    pretrained: bool = True
    size: int = 512
    batch: int = 16
    steps: int = 12000
    lr: float = 1e-3
    encoder_lr_scale: float = 0.3
    weight_decay: float = 0.02
    warmup: int = 500
    ema: float = 0.999
    soiling_weight: float = 1.0
    side: int = 1024
    check_every: int = 1000
    patience: int = 5
    workers: int = 8


def load_config(path: Path) -> TrainConfig:
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    sources = tuple(Source(s["name"], s["weight"], (s["zoom"][0], s["zoom"][1])) for s in raw.pop("sources"))
    unknown = raw.keys() - TrainConfig.__dataclass_fields__.keys()
    if unknown:
        raise DataError(f"{path}: unknown settings {sorted(unknown)}")
    return TrainConfig(sources=sources, track=Track(raw.pop("track")), test=tuple(raw.pop("test")), **raw)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise ResourceError("CUDA was requested but PyTorch cannot use it. Install a CUDA build of PyTorch.")
    return torch.device(name)


class _FromStep(Sampler[int]):
    """Sample indices in order from a given step, so a resumed run sees exactly the data it would have."""

    def __init__(self, start: int, stop: int) -> None:
        self.start, self.stop = start, stop

    def __iter__(self) -> Iterator[int]:
        return iter(range(self.start, self.stop))

    def __len__(self) -> int:
        return self.stop - self.start


def torch_predictor(
    model: nn.Module, device: torch.device, side: int, scaling: Scaling | None = None
) -> evaluate.Predictor:
    """The same steps as the exported model, run by PyTorch."""
    module, lock = Deployed(model, scaling), Lock()

    def predict(image: Rgb) -> Prediction:
        height, width = working_size(image.shape[0], image.shape[1], side)
        batch = torch.from_numpy(shrink(image, height, width).transpose(2, 0, 1)[None].copy())
        with (
            lock,
            torch.inference_mode(),
            torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"),
        ):
            part, confidence, soiling = (t[0].cpu().numpy() for t in module(batch.to(device).float()))
            return Prediction(part, confidence, soiling)

    return predict


def validate(predict: evaluate.Predictor, records: Sequence[Record], root: Path) -> dict[str, float]:
    """One number per task, averaged over datasets: mean IoU for parts and average precision for soiling.

    Without clean labels there is no precision, so there it is how often marked dirt is rated above the rest
    of its own photo.
    """
    parts, soiling = [], []
    out: dict[str, float] = {}
    for name in sorted({r.dataset for r in records}):
        scores = evaluate.run(predict, [r for r in records if r.dataset == name], root)
        if any(s.parts is not None for s in scores):
            total = np.sum([s.parts for s in scores if s.parts is not None], axis=0)
            out[f"{name}_miou"] = class_scores(total).mean_iou
            parts.append(out[f"{name}_miou"])
        if any(s.soiled is not None for s in scores):
            summary = evaluate.summarise_soiling(scores, threshold=0.5)
            two_sided = "average_precision" in summary
            out[f"{name}_soiling"] = float(
                summary["average_precision" if two_sided else "mean_ranking_against_unlabelled"]
            )
            soiling.append(out[f"{name}_soiling"])
    out["score"] = float(np.mean([*(parts and [np.mean(parts)]), *(soiling and [np.mean(soiling)])]))
    return out


def _versions() -> dict[str, str]:
    import timm

    return {"python": platform.python_version(), "torch": torch.__version__, "timm": timm.__version__}


def _commit() -> str:
    try:
        run = subprocess.run(
            ["git", "describe", "--always", "--dirty"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return run.stdout.strip()


def _save(state: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def _groups(model: nn.Module, config: TrainConfig) -> list[dict[str, Any]]:
    """Normalisation layers and biases are not decayed; pretrained layers learn more slowly."""
    groups: dict[tuple[bool, bool], list[Tensor]] = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            groups.setdefault((name.startswith("encoder."), parameter.ndim > 1), []).append(parameter)
    return [
        {
            "params": parameters,
            "lr": config.lr * (config.encoder_lr_scale if encoder else 1.0),
            "weight_decay": config.weight_decay if decay else 0.0,
        }
        for (encoder, decay), parameters in groups.items()
    ]


@torch.no_grad()
def _follow(average: nn.Module, model: nn.Module, step: int, limit: float) -> None:
    """Moving average that starts fast, so early checks do not still contain the random initial weights.

    All tensors are updated in one call, so that the processor does not wait for the GPU at each of them.
    """
    decay = min(limit, (1 + step) / (10 + step)) if step else 0.0
    both = zip(average.state_dict().values(), model.state_dict().values(), strict=True)
    kept, current = zip(*[(a, b) for a, b in both if a.is_floating_point()], strict=True)
    torch._foreach_lerp_(kept, current, 1 - decay)


def _schedule(config: TrainConfig) -> Callable[[int], float]:
    def scale(step: int) -> float:
        if step < config.warmup:
            return (step + 1) / config.warmup
        progress = (step - config.warmup) / max(1, config.steps - config.warmup)
        return float(0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * min(1.0, progress))))

    return scale


def _datasets(config: TrainConfig, root: Path) -> list[str]:
    """Everything the weights are derived from, which includes whatever the teacher was trained on."""
    names = [s.name for s in config.sources]
    if config.teacher:
        path = root / "manifests" / config.teacher / "teacher.json"
        if not path.exists():
            raise DataError(f"{path} is missing, so the origin of the teacher labels is unknown")
        names += json.loads(path.read_text(encoding="utf-8"))["datasets"]
    return list(dict.fromkeys(names))


def load_records(config: TrainConfig, root: Path) -> tuple[list[Record], dict[str, str]]:
    records, hashes = [], {}
    folder = root / "manifests" / (config.teacher or "")
    for name in [s.name for s in config.sources]:
        path = folder / f"{name}.jsonl"
        if not path.exists():
            option = f" --teacher runs/{config.teacher}/best.pt" if config.teacher else ""
            raise DataError(f"{path} is missing. Run: facadeseg-rt prepare {name}{option}")
        records += read_manifest(path)
        hashes[name] = sha256_file(path)
    check_leakage(records)
    return records, hashes


def train(
    config: TrainConfig,
    *,
    root: Path,
    runs: Path,
    registry: Path,
    device: str = "auto",
    resume: bool = False,
    stop_after: int | None = None,
) -> Path:
    """Run to the end, or to ``stop_after`` steps, and return the path of the best weights."""
    datasets = _datasets(config, root)
    enforce(config.track, load_registry(registry), datasets, config.test)
    target = pick_device(device)
    records, hashes = load_records(config, root)
    folder = runs / config.name
    folder.mkdir(parents=True, exist_ok=True)
    last, best = folder / "last.pt", folder / "best.pt"
    if last.exists() and not resume:
        raise DataError(
            f"{folder} already holds a run. Pass --resume to continue it, or choose another name."
        )

    torch.manual_seed(config.seed)
    pretrained = config.pretrained and not (resume and last.exists())
    model = build(config.encoder, config.width, pretrained).to(target)
    average = deepcopy(model).eval().requires_grad_(False)
    optimiser = torch.optim.AdamW(_groups(model, config))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, _schedule(config))
    step, top, stale, history = 0, -1.0, 0, []
    if resume and last.exists():
        state = torch.load(last, map_location=target, weights_only=True)
        model.load_state_dict(state["model"])
        average.load_state_dict(state["average"])
        optimiser.load_state_dict(state["optimiser"])
        schedule.load_state_dict(state["schedule"])
        step, top, stale, history = state["step"], state["top"], state["stale"], state["history"]
        torch.set_rng_state(state["rng"].cpu())
        log.info("resumed at step %d", step)

    shares = balance([r for r in records if r.split == "train"], root, one_sided=False)["train"]
    weights = {
        "parts": class_weights(shares["parts"], [p.name.lower() for p in Part]).to(target),
        "soiling": class_weights(shares["soiling"], [s.name.lower() for s in Soiling]).to(target),
    }
    facts = {
        "config": json.dumps(asdict(config)),
        "datasets": datasets,
        "track": str(config.track),
        "manifests": hashes,
    }
    record = {
        **facts,
        "config": asdict(config),
        "commit": _commit(),
        "versions": _versions(),
        "class_shares": shares,
    }
    record["device"] = torch.cuda.get_device_name() if target.type == "cuda" else platform.processor()
    (folder / "run.json").write_text(json.dumps(record, indent=2, default=str))

    views = TrainingViews(
        records, config.sources, root, size=config.size, length=config.steps * config.batch, seed=config.seed
    )
    loader: DataLoader[Batch] = DataLoader(
        views,
        config.batch,
        sampler=_FromStep(step * config.batch, config.steps * config.batch),
        num_workers=config.workers,
        drop_last=True,
        pin_memory=target.type == "cuda",
        multiprocessing_context="spawn" if config.workers else None,
        prefetch_factor=3 if config.workers else None,
        # Its own generator: otherwise restarting the loader would shift the random stream dropout uses.
        generator=torch.Generator(),
    )
    held_out = [r for r in records if r.split == "val"]
    model.train()
    started, seen = time.perf_counter(), step
    limit = min(config.steps, stop_after or config.steps)
    if step >= limit:
        return best
    for images, parts, soiling in loader:
        loss, terms = training_loss(
            model,
            images.to(target, non_blocking=True).float(),
            parts.to(target, non_blocking=True),
            soiling.to(target, non_blocking=True),
            weights,
            config.soiling_weight,
        )
        optimiser.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        nn.utils.clip_grad_norm_([p for p in model.parameters() if p.grad is not None], 5.0)
        optimiser.step()
        schedule.step()
        _follow(average, model, step, config.ema)
        step += 1
        if step % 100 == 0:
            if not torch.isfinite(loss):
                raise DataError(f"loss is {loss.item()} at step {step}")
            speed = (step - seen) / (time.perf_counter() - started)
            shown = " ".join(f"{k} {v.item():.3f}" for k, v in terms.items())
            log.info("step %d loss %.3f %s, %.1f steps/s", step, loss.item(), shown, speed)
        finished = step == limit
        if step % config.check_every == 0 or finished:
            scores = validate(torch_predictor(average, target, config.side), held_out, root)
            history.append({"step": step, **scores})
            log.info("check at %d: %s", step, " ".join(f"{k} {v:.4f}" for k, v in scores.items()))
            if scores["score"] > top:
                top, stale = scores["score"], 0
                _save({**facts, "model": average.state_dict(), "step": step, "scores": scores}, best)
            else:
                stale += 1
            _save(
                {
                    "model": model.state_dict(),
                    "average": average.state_dict(),
                    "optimiser": optimiser.state_dict(),
                    "schedule": schedule.state_dict(),
                    "step": step,
                    "top": top,
                    "stale": stale,
                    "history": history,
                    "rng": torch.get_rng_state(),
                },
                last,
            )
            (folder / "history.json").write_text(json.dumps(history, indent=1))
            if stale >= config.patience:
                log.info("stopped early: no improvement in %d checks", stale)
                break
            started, seen = time.perf_counter(), step
        if finished:
            break
    return best


def load_model(path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    """Weights and facts from a checkpoint written by ``train``."""
    state = torch.load(path, map_location=device, weights_only=True)
    raw = json.loads(state["config"])
    raw["sources"] = tuple(Source(s["name"], s["weight"], tuple(s["zoom"])) for s in raw["sources"])
    config = replace(
        TrainConfig(**{**raw, "track": Track(raw["track"]), "test": tuple(raw["test"])}), pretrained=False
    )
    model = build(config.encoder, config.width, pretrained=False).to(device).eval()
    model.load_state_dict(state["model"])
    return model, {**state, "config": config}
