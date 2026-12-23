"""A large, slow network that is only used offline, to label what the datasets leave unlabelled."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .data.manifest import Record
from .images import Rgb, read_mask, read_rgb, write_raw
from .model import Logits, Normalise, conv, separable, upsample
from .runtime import Prediction, working_size
from .taxonomy import ASSESSED_PARTS, IGNORE, Part, Soiling

PATCH = 14


class TeacherNet(nn.Module):
    """A frozen DINOv2 encoder, a small convolutional branch for fine detail, and a trained decoder.

    The encoder has seen far more kinds of buildings than any dataset here. Keeping it frozen stops it
    from memorising the few that are labelled.
    """

    def __init__(
        self, encoder: str = "vit_base_patch14_dinov2.lvd142m", width: int = 256, pretrained: bool = True
    ) -> None:
        super().__init__()
        self.normalise = Normalise()
        self.encoder = timm.create_model(
            encoder,
            pretrained=pretrained,
            features_only=True,
            out_indices=(2, 5, 8, 11),
            dynamic_img_size=True,
        )
        self.encoder.requires_grad_(False)
        channels = sum(self.encoder.feature_info.channels())
        self.reduce = nn.Sequential(nn.BatchNorm2d(channels), nn.Dropout2d(0.1), conv(channels, width))
        self.detail = nn.Sequential(conv(3, 32, 3, stride=2), conv(32, 64, 3, stride=2), conv(64, 64, 3))
        self.fuse = nn.Sequential(conv(width + 64, width, 3), separable(width), separable(width))
        self.parts = nn.Conv2d(width, len(Part), 1)
        self.soiling = nn.Conv2d(width, len(Soiling), 1)

    def train(self, mode: bool = True) -> TeacherNet:
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, image: Tensor) -> Logits:
        x = self.normalise(image)
        height, width = (max(1, round(v / PATCH)) * PATCH for v in x.shape[-2:])
        with torch.no_grad():
            patches = F.interpolate(
                x, size=(height, width), mode="bilinear", align_corners=False, antialias=True
            )
            tokens = torch.cat(self.encoder(patches), 1)
        detail = self.detail(x)
        coarse = F.interpolate(
            self.reduce(tokens), size=detail.shape[-2:], mode="bilinear", align_corners=False
        )
        fused = self.fuse(torch.cat([coarse, detail], 1))
        return Logits(self.parts(fused), self.soiling(fused))


class TeacherPredictor:
    """Runs the teacher at several zoom levels, tile by tile, on the photo and its mirror image.

    Parts need the whole building in view. Stains only show close to the photo's own resolution.
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        parts_sides: Sequence[int] = (1024, 1536),
        soiling_sides: Sequence[int] = (2048, 3072),
        tile: int = 1024,
    ) -> None:
        self.model, self.device, self.tile = model.eval(), device, tile
        self.parts_sides, self.soiling_sides = tuple(parts_sides), tuple(soiling_sides)

    def _tile(self, image: Tensor) -> tuple[Tensor, Tensor]:
        size = (image.shape[-2], image.shape[-1])
        with torch.autocast(self.device.type, torch.bfloat16, enabled=self.device.type == "cuda"):
            logits = self.model(torch.cat([image, image.flip(-1)]))
        both = [upsample(x.float(), size).softmax(1) for x in logits]
        parts, soiling = ((x[0] + x[1].flip(-1)) / 2 for x in both)
        return parts, soiling[Soiling.SOILED]

    def _whole(self, image: Tensor, side: int) -> tuple[Tensor, Tensor]:
        height, width = working_size(image.shape[-2], image.shape[-1], side)
        small = F.interpolate(
            image, size=(height, width), mode="bilinear", align_corners=False, antialias=True
        )
        parts = torch.zeros((len(Part), height, width), device=self.device)
        soiling, seen = (torch.zeros((height, width), device=self.device) for _ in range(2))
        for top in _starts(height, self.tile):
            for left in _starts(width, self.tile):
                area = np.s_[..., top : top + self.tile, left : left + self.tile]
                found = self._tile(small[area])
                parts[area] += found[0]
                soiling[area] += found[1]
                seen[area] += 1
        return parts / seen, soiling / seen

    @torch.inference_mode()
    def __call__(self, image: Rgb) -> Prediction:
        largest = max(image.shape[:2])
        size = working_size(image.shape[0], image.shape[1], min(largest, max(self.parts_sides)))
        tensor = torch.from_numpy(image.transpose(2, 0, 1)[None].copy()).to(self.device).float()

        def average(sides: Sequence[int], index: int) -> Tensor:
            # Small photos are enlarged at most to twice their size.
            used = sorted({min(side, 2 * largest) for side in sides})
            maps = [self._whole(tensor, side)[index] for side in used]
            maps = [m if m.ndim == 3 else m[None] for m in maps]
            return torch.stack([upsample(m[None], size)[0] for m in maps]).mean(0)

        confidence, part = average(self.parts_sides, 0).max(0)
        soiling = average(self.soiling_sides, 1)[0]
        return Prediction(part.byte().cpu().numpy(), confidence.cpu().numpy(), soiling.cpu().numpy())


def _starts(length: int, tile: int) -> list[int]:
    return [0] if length <= tile else [*range(0, length - tile, tile * 3 // 4), length - tile]


@dataclass(frozen=True, slots=True)
class Cutoffs:
    """How sure the teacher must be before its answer is used as a label."""

    part_confidence: float
    clean_below: float
    soiled_above: float


def fill_missing_labels(
    predict: Callable[[Rgb], Prediction],
    records: Sequence[Record],
    root: Path,
    folder: str,
    cutoffs: Cutoffs,
) -> list[Record]:
    """Give each training image a teacher label for the task its dataset does not cover.

    Labels made by people are never changed. Validation and test images are never touched, and
    whatever the teacher is unsure of stays ignored.
    """

    def one(record: Record) -> Record:
        if record.split != "train" or (record.parts and record.soiling):
            return record
        task = "soiling" if record.parts else "parts"
        target = root / folder / task / f"{record.id}.png"
        if not target.exists():
            output = predict(read_rgb(root / record.image)).resized(record.height, record.width)
            mask = np.full(output.part.shape, IGNORE, np.uint8)
            if task == "soiling":
                mask[output.soiling <= cutoffs.clean_below] = Soiling.CLEAN
                mask[output.soiling >= cutoffs.soiled_above] = Soiling.SOILED
                mask[~np.isin(read_mask(root / str(record.parts)), ASSESSED_PARTS)] = IGNORE
            else:
                sure = output.confidence >= cutoffs.part_confidence
                mask[sure] = output.part[sure]
            write_raw(target, mask)
        stored = target.relative_to(root).as_posix()
        return replace(record, soiling=stored) if task == "soiling" else replace(record, parts=stored)

    with ThreadPoolExecutor(3) as pool:
        return list(pool.map(one, records))
