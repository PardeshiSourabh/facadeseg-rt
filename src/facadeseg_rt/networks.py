"""Builds a network from the name of its encoder, and its training loss."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor, nn

from facadeseg_rt.losses import combined_loss, imitation_loss
from facadeseg_rt.model import FacadeNet, Logits, upsample
from facadeseg_rt.teacher import TeacherNet


def build(encoder: str, width: int, pretrained: bool = True) -> nn.Module:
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
    with torch.autocast(images.device.type, torch.bfloat16, enabled=images.device.type == "cuda"):
        ours = model(images)
        with torch.no_grad():
            example = teacher(images) if teacher else None
    size = (images.shape[-2], images.shape[-1])
    loss, terms = combined_loss(
        Logits(*(upsample(x.float(), size) for x in ours)),
        parts,
        soiling,
        soiling_weight=soiling_weight,
        parts_class_weights=class_weights["parts"],
        soiling_class_weights=class_weights["soiling"],
    )
    if example:
        copied = imitation_loss(ours, example)
        loss, terms = loss + teacher_weight * copied, {**terms, "teacher": copied.detach()}
    return loss, terms
