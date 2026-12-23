"""PIDNet-S with two output heads, as a challenger to the default network.

Adapted from https://github.com/XuJiacong/PIDNet, Copyright (c) 2022 Jiacong Xu, MIT License.
Paper: https://arxiv.org/abs/2206.02066
"""

from __future__ import annotations

import re
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .download import fetch
from .errors import WeightsError
from .model import Logits, Normalise
from .registry import SourceFile
from .taxonomy import IGNORE, Part, Soiling
from .weights import cache_folder

IMAGENET = SourceFile(
    url="https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/pidnet/pidnet-s_imagenet1k_20230306-715e6273.pth",
    path="pidnet-s_imagenet1k.pth",
    sha256="715e62734f95057f18edb286d830bee09bba08b0ecfca42420506d1d7aba97de",
)


def _conv(inputs: int, outputs: int, kernel: int = 1, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, stride, kernel // 2, bias=False), nn.BatchNorm2d(outputs)
    )


def _pre(inputs: int, outputs: int, kernel: int = 1, groups: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.BatchNorm2d(inputs),
        nn.ReLU(),
        nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2, groups=groups, bias=False),
    )


def _grow(x: Tensor, like: Tensor) -> Tensor:
    return F.interpolate(x, size=like.shape[-2:], mode="bilinear", align_corners=False)


class _Block(nn.Module):
    """Residual block. The last one of a stage leaves its output unrectified."""

    def __init__(
        self, inputs: int, width: int, stride: int = 1, *, wide: bool = False, relu: bool = True
    ) -> None:
        super().__init__()
        outputs = width * 2 if wide else width
        if wide:
            self.body = nn.Sequential(
                _conv(inputs, width),
                nn.ReLU(),
                _conv(width, width, 3, stride),
                nn.ReLU(),
                _conv(width, outputs),
            )
        else:
            self.body = nn.Sequential(_conv(inputs, width, 3, stride), nn.ReLU(), _conv(width, width, 3))
        same = stride == 1 and inputs == outputs
        self.shortcut = nn.Identity() if same else _conv(inputs, outputs, 1, stride)
        self.relu = nn.ReLU() if relu else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.relu(self.body(x) + self.shortcut(x))  # type: ignore[no-any-return]


def _stage(inputs: int, width: int, count: int, stride: int = 1, *, wide: bool = False) -> nn.Sequential:
    outputs = width * 2 if wide else width
    blocks = [_Block(inputs, width, stride, wide=wide, relu=not wide)]
    blocks += [_Block(outputs, width, wide=wide, relu=not wide and i < count - 1) for i in range(1, count)]
    return nn.Sequential(*blocks)


class _Pag(nn.Module):
    """Lets the detailed branch take context only where the two branches agree."""

    def __init__(self, channels: int, middle: int) -> None:
        super().__init__()
        self.detail, self.context = _conv(channels, middle), _conv(channels, middle)

    def forward(self, detail: Tensor, context: Tensor) -> Tensor:
        match = self.detail(detail) * _grow(self.context(context), detail)
        agreement: Tensor = match.sum(1, keepdim=True).sigmoid()
        return (1 - agreement) * detail + agreement * _grow(context, detail)


class _Pappm(nn.Module):
    """Pools context at five scales side by side."""

    def __init__(self, inputs: int, middle: int, outputs: int) -> None:
        super().__init__()
        self.scales = nn.ModuleList(
            nn.Sequential(pool, _pre(inputs, middle))
            for pool in (
                nn.Identity(),
                nn.AvgPool2d(5, 2, 2),
                nn.AvgPool2d(9, 4, 4),
                nn.AvgPool2d(17, 8, 8),
                nn.AdaptiveAvgPool2d(1),
            )
        )
        self.mix = _pre(middle * 4, middle * 4, 3, groups=4)
        self.compress = _pre(middle * 5, outputs)
        self.shortcut = _pre(inputs, outputs)

    def forward(self, x: Tensor) -> Tensor:
        first = self.scales[0](x)
        others = torch.cat([_grow(scale(x), x) + first for scale in list(self.scales)[1:]], 1)
        return self.compress(torch.cat([first, self.mix(others)], 1)) + self.shortcut(x)  # type: ignore[no-any-return]


class _Head(nn.Module):
    def __init__(self, inputs: int, middle: int, outputs: int) -> None:
        super().__init__()
        self.first = _pre(inputs, middle, 3)
        self.last = nn.Sequential(nn.BatchNorm2d(middle), nn.ReLU(), nn.Conv2d(middle, outputs, 1))

    def forward(self, x: Tensor) -> Tensor:
        return self.last(self.first(x))  # type: ignore[no-any-return]


class PidNet(nn.Module):
    """Three branches: detail, context and boundary. Logits come out at an eighth of the input size."""

    def __init__(self, width: int = 32, pretrained: bool = True) -> None:
        super().__init__()
        w = width
        self.normalise = Normalise()
        self.stem = nn.Sequential(
            nn.Conv2d(3, w, 3, 2, 1),
            nn.BatchNorm2d(w),
            nn.ReLU(),
            nn.Conv2d(w, w, 3, 2, 1),
            nn.BatchNorm2d(w),
            nn.ReLU(),
        )
        self.layer1, self.layer2 = _stage(w, w, 2), _stage(w, w * 2, 2, 2)
        self.context = nn.ModuleList(
            [_stage(w * 2, w * 4, 3, 2), _stage(w * 4, w * 8, 3, 2), _stage(w * 8, w * 8, 2, 2, wide=True)]
        )
        self.detail = nn.ModuleList(
            [_stage(w * 2, w * 2, 2), _stage(w * 2, w * 2, 2), _stage(w * 2, w * 2, 1, wide=True)]
        )
        self.boundary = nn.ModuleList(
            [_Block(w * 2, w, relu=False), _stage(w, w, 1, wide=True), _stage(w * 2, w * 2, 1, wide=True)]
        )
        self.compress = nn.ModuleList([_conv(w * 4, w * 2), _conv(w * 8, w * 2)])
        self.pag = nn.ModuleList([_Pag(w * 2, w), _Pag(w * 2, w)])
        self.difference = nn.ModuleList([_conv(w * 4, w, 3), _conv(w * 8, w * 2, 3)])
        self.pool = _Pappm(w * 16, 96, w * 4)
        self.bag = nn.ModuleList([_conv(w * 4, w * 4), _conv(w * 4, w * 4)])
        self.parts, self.soiling = _Head(w * 4, 128, len(Part)), _Head(w * 4, 128, len(Soiling))
        self.aux_parts, self.aux_soiling = _Head(w * 2, 128, len(Part)), _Head(w * 2, 128, len(Soiling))
        self.aux_boundary = _Head(w * 2, w, 1)
        if pretrained:
            load_imagenet(self)

    def _branches(self, image: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        x = F.relu(self.layer2(F.relu(self.layer1(self.stem(self.normalise(image))))))
        detail, boundary = self.detail[0](x), self.boundary[0](x)
        x = F.relu(self.context[0](x))
        detail = self.pag[0](detail, self.compress[0](x))
        boundary = boundary + _grow(self.difference[0](x), boundary)
        early_detail = detail
        x = F.relu(self.context[1](x))
        detail = self.pag[1](self.detail[1](F.relu(detail)), self.compress[1](x))
        boundary = self.boundary[1](F.relu(boundary))
        boundary = boundary + _grow(self.difference[1](x), boundary)
        late_boundary = boundary
        detail, boundary = self.detail[2](F.relu(detail)), self.boundary[2](F.relu(boundary))
        context = _grow(self.pool(self.context[2](x)), detail)
        edge = boundary.sigmoid()
        fused = self.bag[0]((1 - edge) * context + detail) + self.bag[1](context + edge * detail)
        return fused, early_detail, late_boundary

    def forward(self, image: Tensor) -> Logits:
        fused, _, _ = self._branches(image)
        return Logits(self.parts(fused), self.soiling(fused))

    def training_outputs(self, image: Tensor) -> tuple[Logits, Logits, Tensor]:
        """Main outputs, the detail branch's own guess, and the boundary branch's edges."""
        fused, detail, boundary = self._branches(image)
        main = Logits(self.parts(fused), self.soiling(fused))
        return main, Logits(self.aux_parts(detail), self.aux_soiling(detail)), self.aux_boundary(boundary)


def boundary_loss(logits: Tensor, parts: Tensor) -> Tensor:
    """Teaches the boundary branch where parts meet, as the original training recipe does."""
    target = parts.float()[:, None]
    low, high = -F.max_pool2d(-target, 5, 1, 2), F.max_pool2d(target, 5, 1, 2)
    known = high[:, 0] != IGNORE
    if not known.any():
        return logits.sum() * 0.0
    edge = (low != high)[:, 0].float()
    share = edge[known].mean().clamp(0.01, 0.99)
    weight = torch.where(edge > 0, 1 - share, share)
    loss = F.binary_cross_entropy_with_logits(logits.float()[:, 0], edge, weight, reduction="none")
    return loss[known].mean()


# Published names on the left, ours on the right. The boundary branch was never pretrained.
_STAGES = (
    (r"^stem\.0\.conv", "stem.0"),
    (r"^stem\.0\.bn", "stem.1"),
    (r"^stem\.1\.conv", "stem.3"),
    (r"^stem\.1\.bn", "stem.4"),
    (r"^stem\.2", "layer1"),
    (r"^stem\.4", "layer2"),
    (r"^i_branch_layers", "context"),
    (r"^p_branch_layers", "detail"),
    (r"^compression_1", "compress.0"),
    (r"^compression_2", "compress.1"),
    (r"^pag_1\.f_p", "pag.0.detail"),
    (r"^pag_1\.f_i", "pag.0.context"),
    (r"^pag_2\.f_p", "pag.1.detail"),
    (r"^pag_2\.f_i", "pag.1.context"),
)
_LAYERS = {"conv1": "body.0", "conv2": "body.2", "conv3": "body.4", "downsample": "shortcut"}


def _translate(key: str) -> str:
    for pattern, ours in _STAGES:
        key, changed = re.subn(pattern, ours, key)
        if changed:
            break
    for theirs, ours in _LAYERS.items():
        key = key.replace(f".{theirs}.", f".{ours}.")
    return key.replace(".conv.", ".0.").replace(".bn.", ".1.")


def load_imagenet(model: PidNet, path: Path | None = None) -> int:
    """Copy the ImageNet weights into the shared layers and return how many tensors matched."""
    path = path or fetch(IMAGENET, cache_folder(), connections=8)
    raw = torch.load(path, map_location="cpu", weights_only=True)
    own = model.state_dict()
    found = {_translate(k): v for k, v in raw.items()}
    lost = [k for k, v in found.items() if k not in own or own[k].shape != v.shape]
    if lost:
        raise WeightsError(f"{len(lost)} pretrained tensors do not fit the network, such as {lost[0]}")
    model.load_state_dict(found, strict=False)
    return len(found)
