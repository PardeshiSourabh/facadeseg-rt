"""Makes stated confidence match measured accuracy, using held-out validation images only."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from facadeseg_rt.data.manifest import Record
from facadeseg_rt.images import read_mask, read_rgb
from facadeseg_rt.model import Scaling, upsample
from facadeseg_rt.runtime import shrink, working_size
from facadeseg_rt.taxonomy import IGNORE, Soiling

log = logging.getLogger(__name__)
PIXELS_PER_IMAGE = 5000


def _minimise(start: Tensor, loss: Callable[[Tensor], Tensor]) -> list[float]:
    values = start.clone().requires_grad_(True)
    optimiser = torch.optim.LBFGS([values], max_iter=100, line_search_fn="strong_wolfe")

    def step() -> Tensor:
        optimiser.zero_grad()
        found = loss(values)
        found.backward()  # type: ignore[no-untyped-call]
        return found

    optimiser.step(step)  # type: ignore[no-untyped-call]
    return [float(v) for v in values.detach()]


def fit_temperature(logits: Tensor, labels: Tensor) -> float:
    """One number that all class scores are divided by. It never changes which class wins."""
    logits, labels = logits.double(), labels.long()
    (log_value,) = _minimise(torch.zeros(1).double(), lambda v: F.cross_entropy(logits / v.exp(), labels))
    return float(np.exp(log_value))


def fit_line(margin: Tensor, labels: Tensor) -> tuple[float, float]:
    """Scale and shift for a yes/no score. The shift undoes the extra weight dirt had in training."""
    margin, labels = margin.double(), labels.double()
    start = torch.tensor([1.0, 0.0]).double()
    scale, shift = _minimise(
        start, lambda v: F.binary_cross_entropy_with_logits(margin * v[0] + v[1], labels)
    )
    return scale, shift


def fit(model: nn.Module, device: torch.device, side: int, records: Sequence[Record], root: Path) -> Scaling:
    rng = np.random.default_rng(0)
    parts: list[tuple[Tensor, Tensor]] = []
    soiling: list[tuple[Tensor, Tensor]] = []
    for record in records:
        image = read_rgb(root / record.image)
        height, width = working_size(image.shape[0], image.shape[1], side)
        batch = torch.from_numpy(shrink(image, height, width).transpose(2, 0, 1)[None].copy())
        with torch.inference_mode():
            logits = model(batch.to(device).float())
        for path, scores, found in (
            (record.parts, logits.parts, parts),
            (record.soiling, logits.soiling, soiling),
        ):
            if path is None:
                continue
            mask = cv2.resize(read_mask(root / path), (width, height), interpolation=cv2.INTER_NEAREST)
            labelled = np.flatnonzero(mask != IGNORE)
            # Some datasets label dirt but never clean areas. They would push the fit towards "dirty".
            one_sided = found is soiling and not (mask == Soiling.CLEAN).any()
            if len(labelled) and not one_sided:
                chosen = rng.choice(labelled, min(PIXELS_PER_IMAGE, len(labelled)), replace=False)
                full = upsample(scores.float(), (height, width))[0].flatten(1).T.cpu()
                found.append((full[torch.from_numpy(chosen)], torch.from_numpy(mask.ravel()[chosen])))
    result = {}
    if parts:
        result["parts_temperature"] = fit_temperature(*map(torch.cat, zip(*parts, strict=True)))
    if soiling:
        scores, labels = map(torch.cat, zip(*soiling, strict=True))
        margin = scores[:, Soiling.SOILED] - scores[:, Soiling.CLEAN]
        result["soiling_scale"], result["soiling_shift"] = fit_line(margin, labels)
    scaling = Scaling(**result)
    log.info("calibration: %s", scaling)
    return scaling
