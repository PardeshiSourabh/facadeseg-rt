"""Writes an untrained model and a noise image, for checking an installation in CI."""

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from facadeseg_rt.export import export
from facadeseg_rt.model import FacadeNet
from facadeseg_rt.runtime import ModelInfo

torch.manual_seed(0)
info = ModelInfo("0.0.0-test", "releasable", "CC BY 4.0", (), 0.6, 0.4, 0.2, 512)
export(FacadeNet(width=32, pretrained=False), info, Path(sys.argv[1]))
noise = np.random.default_rng(0).integers(0, 256, (480, 640, 3), np.uint8)
Image.fromarray(noise).save(sys.argv[2])
