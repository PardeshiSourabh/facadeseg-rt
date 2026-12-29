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

from facadeseg_rt import evaluate
from facadeseg_rt.data.loader import Batch, Source, TrainingViews
from facadeseg_rt.data.manifest import Record, read_manifest
from facadeseg_rt.data.prepare import balance
from facadeseg_rt.data.splits import check_leakage
from facadeseg_rt.download import sha256_file
from facadeseg_rt.errors import DataError, ResourceError
from facadeseg_rt.images import Rgb
from facadeseg_rt.losses import class_weights
from facadeseg_rt.metrics import class_scores
from facadeseg_rt.model import Deployed, Scaling
from facadeseg_rt.networks import build, training_loss
from facadeseg_rt.paths import PROJECT_ROOT
from facadeseg_rt.registry import Track, enforce, load_registry
from facadeseg_rt.runtime import Prediction, shrink, working_size
from facadeseg_rt.taxonomy import Part, Soiling

log = logging.getLogger(__name__)
LOG_EVERY = 100  # steps between log lines, each of which also checks that the loss is finite
MAX_GRADIENT_NORM = 5.0

_Losses = tuple[Tensor, dict[str, Tensor]]


@dataclass(frozen=True, slots=True)
class TrainConfig:
    name: str
    track: Track
    sources: tuple[Source, ...]
    test: tuple[str, ...]
    # Name of an earlier run whose answers are imitated on every pixel, labelled or not.
    teacher: str | None = None
    teacher_weight: float = 4.0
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


@dataclass(frozen=True, slots=True)
class _Teacher:
    """A finished run whose answers are imitated, and what has to be recorded about it."""

    model: nn.Module
    datasets: list[str]
    sha256: str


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
            ["git", "describe", "--always", "--dirty"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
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


def load_records(config: TrainConfig, root: Path) -> tuple[list[Record], dict[str, str]]:
    records, hashes = [], {}
    for name in [s.name for s in config.sources]:
        path = root / "manifests" / f"{name}.jsonl"
        if not path.exists():
            raise DataError(f"{path} is missing. Run: facadeseg-rt prepare {name}")
        records += read_manifest(path)
        hashes[name] = sha256_file(path)
    check_leakage(records)
    return records, hashes


def _load_teacher(config: TrainConfig, runs: Path, device: torch.device) -> _Teacher | None:
    if not config.teacher:
        return None
    path = runs / config.teacher / "best.pt"
    if not path.exists():
        raise DataError(f"{path} is missing. Train {config.teacher} first.")
    model, learnt = load_model(path, device)
    model.requires_grad_(False)
    return _Teacher(model, learnt["datasets"], sha256_file(path))


def _task_weights(shares: dict[str, Any], device: torch.device) -> dict[str, Tensor]:
    return {
        "parts": class_weights(shares["parts"], [p.name.lower() for p in Part]).to(device),
        "soiling": class_weights(shares["soiling"], [s.name.lower() for s in Soiling]).to(device),
    }


def _loader(
    config: TrainConfig, records: list[Record], root: Path, step: int, device: torch.device
) -> DataLoader[Batch]:
    views = TrainingViews(
        records, config.sources, root, size=config.size, length=config.steps * config.batch, seed=config.seed
    )
    return DataLoader(
        views,
        config.batch,
        sampler=_FromStep(step * config.batch, config.steps * config.batch),
        num_workers=config.workers,
        drop_last=True,
        pin_memory=device.type == "cuda",
        multiprocessing_context="spawn" if config.workers else None,
        prefetch_factor=3 if config.workers else None,
        # Its own generator: otherwise restarting the loader would shift the random stream dropout uses.
        generator=torch.Generator(),
    )


class _Run:
    """Everything that changes while training, and how it is saved and restored."""

    def __init__(self, config: TrainConfig, folder: Path, device: torch.device, resume: bool) -> None:
        self.config, self.folder, self.device = config, folder, device
        self.last, self.best = folder / "last.pt", folder / "best.pt"
        resuming = resume and self.last.exists()
        self.model = build(config.encoder, config.width, config.pretrained and not resuming).to(device)
        self.average = deepcopy(self.model).eval().requires_grad_(False)
        self.optimiser = torch.optim.AdamW(_groups(self.model, config))
        self.schedule = torch.optim.lr_scheduler.LambdaLR(self.optimiser, _schedule(config))
        self.step, self.top, self.stale = 0, -1.0, 0
        self.history: list[dict[str, Any]] = []
        if resuming:
            self._restore()

    def _restore(self) -> None:
        state = torch.load(self.last, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state["model"])
        self.average.load_state_dict(state["average"])
        self.optimiser.load_state_dict(state["optimiser"])
        self.schedule.load_state_dict(state["schedule"])
        self.step, self.top = state["step"], state["top"]
        self.stale, self.history = state["stale"], state["history"]
        torch.set_rng_state(state["rng"].cpu())
        log.info("resumed at step %d", self.step)

    def update(self, batch: Batch, weights: dict[str, Tensor], teacher: _Teacher | None) -> _Losses:
        """One optimiser step. Returns the total loss and its parts."""
        images, parts, soiling = batch
        loss, terms = training_loss(
            self.model,
            images.to(self.device, non_blocking=True).float(),
            parts.to(self.device, non_blocking=True),
            soiling.to(self.device, non_blocking=True),
            weights,
            self.config.soiling_weight,
            teacher.model if teacher else None,
            self.config.teacher_weight,
        )
        self.optimiser.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.grad is not None], MAX_GRADIENT_NORM
        )
        self.optimiser.step()
        self.schedule.step()
        _follow(self.average, self.model, self.step, self.config.ema)
        self.step += 1
        return loss, terms

    def check(self, held_out: list[Record], root: Path, facts: dict[str, Any]) -> bool:
        """Score the averaged weights, keep the best and save the state. False once patience has run out."""
        scores = validate(torch_predictor(self.average, self.device, self.config.side), held_out, root)
        self.history.append({"step": self.step, **scores})
        log.info("check at %d: %s", self.step, " ".join(f"{k} {v:.4f}" for k, v in scores.items()))
        if scores["score"] > self.top:
            self.top, self.stale = scores["score"], 0
            _save(
                {**facts, "model": self.average.state_dict(), "step": self.step, "scores": scores}, self.best
            )
        else:
            self.stale += 1
        state = {
            "model": self.model.state_dict(),
            "average": self.average.state_dict(),
            "optimiser": self.optimiser.state_dict(),
            "schedule": self.schedule.state_dict(),
            "step": self.step,
            "top": self.top,
            "stale": self.stale,
            "history": self.history,
            "rng": torch.get_rng_state(),
        }
        _save(state, self.last)
        (self.folder / "history.json").write_text(json.dumps(self.history, indent=1))
        return self.stale < self.config.patience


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
    target = pick_device(device)
    teacher = _load_teacher(config, runs, target)
    # Whatever limits the teacher's data also limits what learns from its answers.
    datasets = list(
        dict.fromkeys([*(s.name for s in config.sources), *(teacher.datasets if teacher else [])])
    )
    enforce(config.track, load_registry(registry), datasets, config.test)
    records, hashes = load_records(config, root)
    folder = runs / config.name
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "last.pt").exists() and not resume:
        raise DataError(
            f"{folder} already holds a run. Pass --resume to continue it, or choose another name."
        )

    torch.manual_seed(config.seed)
    run = _Run(config, folder, target, resume)
    shares = balance([r for r in records if r.split == "train"], root, one_sided=False)["train"]
    weights = _task_weights(shares, target)
    facts = {
        "config": json.dumps(asdict(config)),
        "datasets": datasets,
        "track": str(config.track),
        "manifests": hashes,
    }
    record = {
        **facts,
        **({"teacher_sha256": teacher.sha256} if teacher else {}),
        "config": asdict(config),
        "commit": _commit(),
        "versions": _versions(),
        "class_shares": shares,
        "device": torch.cuda.get_device_name() if target.type == "cuda" else platform.processor(),
    }
    (folder / "run.json").write_text(json.dumps(record, indent=2, default=str))

    loader = _loader(config, records, root, run.step, target)
    held_out = [r for r in records if r.split == "val"]
    limit = min(config.steps, stop_after or config.steps)
    if run.step >= limit:
        return run.best
    run.model.train()
    started, seen = time.perf_counter(), run.step
    for batch in loader:
        loss, terms = run.update(batch, weights, teacher)
        if run.step % LOG_EVERY == 0:
            if not torch.isfinite(loss):
                raise DataError(f"loss is {loss.item()} at step {run.step}")
            speed = (run.step - seen) / (time.perf_counter() - started)
            shown = " ".join(f"{k} {v.item():.3f}" for k, v in terms.items())
            log.info("step %d loss %.3f %s, %.1f steps/s", run.step, loss.item(), shown, speed)
        finished = run.step == limit
        if run.step % config.check_every == 0 or finished:
            if not run.check(held_out, root, facts):
                log.info("stopped early: no improvement in %d checks", run.stale)
                break
            # Checks take time but no steps, so the speed is measured afresh after each.
            started, seen = time.perf_counter(), run.step
        if finished:
            break
    return run.best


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
