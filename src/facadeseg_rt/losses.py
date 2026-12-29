"""Training loss for labels that cover only one task or part of an image."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from facadeseg_rt.model import Logits
from facadeseg_rt.taxonomy import IGNORE, Soiling


def segmentation_loss(logits: Tensor, target: Tensor, class_weights: Tensor | None = None) -> Tensor:
    """Cross-entropy plus Dice over labelled pixels.

    A batch without any labels gives exactly zero with a valid gradient, so one head can go
    untrained for a step without turning the whole loss into NaN. Nothing here depends on the values of the
    labels, because a GPU has to finish all earlier work before such a question can be answered.
    """
    logits = logits.float()
    valid = target != IGNORE
    known = target.long().masked_fill(~valid, 0)
    pixel = F.cross_entropy(logits, target.long(), weight=class_weights, ignore_index=IGNORE, reduction="sum")
    weight = valid.float() if class_weights is None else class_weights[known] * valid
    probabilities = logits.softmax(1) * valid.unsqueeze(1)
    truth = F.one_hot(known, logits.shape[1]).movedim(-1, 1) * valid.unsqueeze(1)
    overlap = (probabilities * truth).sum((0, 2, 3))
    size = (probabilities + truth).sum((0, 2, 3))
    present = truth.sum((0, 2, 3)) > 0
    dice = (1 - 2 * overlap / size.clamp_min(1e-6)) * present
    return pixel / weight.sum().clamp_min(1e-6) + dice.sum() / present.sum().clamp_min(1)


def soiling_loss(logits: Tensor, target: Tensor, class_weights: Tensor | None = None) -> Tensor:
    """Loss for dirt, for photos with full labels and for photos where only dirt was marked.

    Photos of the second kind are only asked to rate the marked area above the rest of the same photo.
    Taking the marks as plain labels would teach that such photos are dirty everywhere, because nothing
    in them says "clean".
    """
    marked, rest = target == Soiling.SOILED, target == IGNORE
    one_sided = marked.any((1, 2)) & rest.any((1, 2)) & ~(target == Soiling.CLEAN).any((1, 2))
    both = segmentation_loss(logits, target.masked_fill(one_sided[:, None, None], IGNORE), class_weights)
    logits = logits.float()
    score = logits[:, Soiling.SOILED] - logits[:, Soiling.CLEAN]
    level = (score * rest).sum((1, 2)) / rest.sum((1, 2)).clamp_min(1)
    below = F.softplus(level[:, None, None] - score) * marked
    photos = below.sum((1, 2)) / marked.sum((1, 2)).clamp_min(1)
    return both + (photos * one_sided).sum() / one_sided.sum().clamp_min(1)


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
        "soiling": soiling_loss(logits.soiling, soiling, soiling_class_weights),
    }
    return terms["parts"] + soiling_weight * terms["soiling"], {k: v.detach() for k, v in terms.items()}


def imitation_loss(ours: Logits, teacher: Logits) -> Tensor:
    """How far the answers are from the teacher's, on every pixel, labelled or not (Kullback-Leibler)."""
    size = teacher.parts.shape[-2:]
    return torch.stack(
        [
            F.kl_div(
                F.interpolate(a.float(), size=size, mode="bilinear", align_corners=False).log_softmax(1),
                b.float().log_softmax(1),
                reduction="none",
                log_target=True,
            )
            .sum(1)
            .mean()
            for a, b in zip(ours, teacher, strict=True)
        ]
    ).sum()


def class_weights(shares: dict[str, float], order: list[str], power: float = 0.5) -> Tensor:
    """Give rare classes more weight, softened by ``power`` and normalised to a mean of one."""
    values = torch.tensor([max(shares.get(name, 0.0), 1e-4) for name in order]) ** -power
    return values / values.mean()
