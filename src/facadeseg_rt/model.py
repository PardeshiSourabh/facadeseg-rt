"""The segmentation network: a pretrained encoder, a light multi-scale decoder and two heads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import timm
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from facadeseg_rt.taxonomy import Part, Soiling

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Logits(NamedTuple):
    parts: Tensor
    soiling: Tensor


class Normalise(nn.Module):
    """Part of the network so that no caller can get the input statistics wrong. Expects RGB, 0 to 255."""

    mean: Tensor
    std: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1) * 255, persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1) * 255, persistent=False)

    def forward(self, image: Tensor) -> Tensor:
        return (image - self.mean) / self.std


def conv(inputs: int, outputs: int, kernel: int = 1, groups: int = 1, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, stride, kernel // 2, groups=groups, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
    )


def separable(channels: int, kernel: int = 5) -> nn.Sequential:
    return nn.Sequential(conv(channels, channels, kernel, groups=channels), conv(channels, channels))


class _Head(nn.Sequential):
    def __init__(self, channels: int, classes: int) -> None:
        super().__init__(separable(channels), nn.Dropout2d(0.1), nn.Conv2d(channels, classes, 1))


class FacadeNet(nn.Module):
    """Two label maps from one image. Logits come out at a quarter of the input size."""

    def __init__(
        self, encoder: str = "mobilenetv3_large_100.ra_in1k", width: int = 128, pretrained: bool = True
    ):
        super().__init__()
        self.normalise = Normalise()
        self.encoder = timm.create_model(
            encoder, pretrained=pretrained, features_only=True, out_indices=(1, 2, 3, 4)
        )
        channels = self.encoder.feature_info.channels()
        self.lateral = nn.ModuleList(conv(c, width) for c in channels)
        self.context = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels[-1], width, 1), nn.Sigmoid())
        self.smooth = nn.ModuleList(separable(width) for _ in channels[:-1])
        self.parts = _Head(width, len(Part))
        self.soiling = _Head(width, len(Soiling))

    def forward(self, image: Tensor) -> Logits:
        features = self.encoder(self.normalise(image))
        x = self.lateral[-1](features[-1]) * self.context(features[-1])
        for level in range(len(features) - 2, -1, -1):
            skip = self.lateral[level](features[level])
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = self.smooth[level](x + skip)
        return Logits(self.parts(x), self.soiling(x))


def upsample(logits: Tensor, size: tuple[int, int]) -> Tensor:
    return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)


@dataclass(frozen=True, slots=True)
class Scaling:
    """Corrections that make the stated confidence match how often the model is right."""

    parts_temperature: float = 1.0
    soiling_scale: float = 1.0
    soiling_shift: float = 0.0


class Deployed(nn.Module):
    """A network with its last steps built in, so that checks and exported files cannot differ.

    Returns the part, the confidence in that part and the probability of dirt for every input pixel.
    """

    def __init__(self, model: nn.Module, scaling: Scaling | None = None) -> None:
        super().__init__()
        self.model = model
        self.scaling = scaling or Scaling()

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        size = (image.shape[-2], image.shape[-1])
        logits = self.model(image)
        parts = upsample(logits.parts.float(), size) / self.scaling.parts_temperature
        soiling = upsample(logits.soiling.float(), size)
        margin = soiling[:, Soiling.SOILED] - soiling[:, Soiling.CLEAN]
        confidence, part = parts.softmax(1).max(1)
        dirt = (margin * self.scaling.soiling_scale + self.scaling.soiling_shift).sigmoid()
        return part.to(torch.uint8), confidence, dirt
