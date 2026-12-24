"""Builds a network from the name of its encoder, and its training loss."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor, nn

from .losses import combined_loss, imitation_loss, segmentation_loss
from .model import FacadeNet, Logits, upsample
from .pidnet import PidNet, boundary_loss
from .taxonomy import IGNORE
from .teacher import TeacherNet


def build(encoder: str, width: int, pretrained: bool = True) -> nn.Module:
    if encoder == "pidnet-s":
        return PidNet(width, pretrained)
    if "dinov2" in encoder:
        return TeacherNet(encoder, width, pretrained)
    return FacadeNet(encoder, width, pretrained)


def training_loss(
    model: nn.Module,
    images: Tensor,
    parts: Tensor,
    soiling: Tensor,
    class_weights: Mapping[str, Tensor],
    soiling_weight: float = 1.0,
    teacher: nn.Module | None = None,
    teacher_weight: float = 1.0,
) -> tuple[Tensor, dict[str, Tensor]]:
    size = (images.shape[-2], images.shape[-1])

    def compare(logits: Logits) -> tuple[Tensor, dict[str, Tensor]]:
        return combined_loss(
            Logits(*(upsample(x.float(), size) for x in logits)),
            parts,
            soiling,
            soiling_weight=soiling_weight,
            parts_class_weights=class_weights["parts"],
            soiling_class_weights=class_weights["soiling"],
        )

    with torch.autocast(images.device.type, torch.bfloat16, enabled=images.device.type == "cuda"):
        early, edges = None, None
        if isinstance(model, PidNet):
            main, early, edges = model.training_outputs(images)
        else:
            main = model(images)
        with torch.no_grad():
            example = teacher(images) if teacher else None
    loss, terms = compare(main)
    if example:
        copied = imitation_loss(main, example)
        loss, terms = loss + teacher_weight * copied, {**terms, "teacher": copied.detach()}
    if early is None or edges is None:
        return loss, terms
    # The extra terms and their weights follow section 3.4 of the PIDNet paper.
    edges = upsample(edges.float(), size)
    outline = boundary_loss(edges, parts)
    near_edges = parts.masked_fill(edges[:, 0].sigmoid() < 0.8, IGNORE)
    focused = segmentation_loss(upsample(main.parts.float(), size), near_edges, class_weights["parts"])
    loss = loss + 0.4 * compare(early)[0] + 20 * outline + focused
    return loss, {**terms, "outline": outline.detach()}
