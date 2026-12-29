"""A large, slow network that only helps to train the small one."""

from __future__ import annotations

import timm
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from facadeseg_rt.model import Logits, Normalise, conv, separable
from facadeseg_rt.taxonomy import Part, Soiling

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
