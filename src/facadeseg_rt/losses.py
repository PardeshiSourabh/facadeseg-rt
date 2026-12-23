"""Training loss for labels that cover only one task or part of an image."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from .model import Logits
from .taxonomy import IGNORE


def segmentation_loss(logits: Tensor, target: Tensor, class_weights: Tensor | None = None) -> Tensor:
    """Cross-entropy plus Dice over labelled pixels.

    A batch without any labels gives exactly zero with a valid gradient, so one head can go
    untrained for a step without turning the whole loss into NaN.
    """
    logits = logits.float()
    valid = target != IGNORE
    if not valid.any():
        return logits.sum() * 0.0
    target = target.long()
    pixel = F.cross_entropy(logits, target, weight=class_weights, ignore_index=IGNORE, reduction="sum")
    weight_sum = valid.sum() if class_weights is None else class_weights[target[valid]].sum()
    probabilities = logits.softmax(1) * valid.unsqueeze(1)
    truth = F.one_hot(target.masked_fill(~valid, 0), logits.shape[1]).movedim(-1, 1) * valid.unsqueeze(1)
    overlap = (probabilities * truth).sum((0, 2, 3))
    size = (probabilities + truth).sum((0, 2, 3))
    present = truth.sum((0, 2, 3)) > 0
    dice = 1 - (2 * overlap[present] / size[present].clamp_min(1e-6)).mean()
    return pixel / weight_sum + dice


def combined_loss(
    logits: Logits,
    parts: Tensor,
    soiling: Tensor,
    *,
    soiling_weight: float = 1.0,
    parts_class_weights: Tensor | None = None,
    soiling_class_weights: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    terms = {
        "parts": segmentation_loss(logits.parts, parts, parts_class_weights),
        "soiling": segmentation_loss(logits.soiling, soiling, soiling_class_weights),
    }
    return terms["parts"] + soiling_weight * terms["soiling"], {k: v.detach() for k, v in terms.items()}


def class_weights(shares: dict[str, float], order: list[str], power: float = 0.5) -> Tensor:
    """Give rare classes more weight, softened by ``power`` and normalised to a mean of one."""
    values = torch.tensor([max(shares.get(name, 0.0), 1e-4) for name in order]) ** -power
    return values / values.mean()
