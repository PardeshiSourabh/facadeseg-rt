"""Off-the-shelf, text-prompted models scored on the same images as ours. Needs the ``compare`` extra."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from threading import Lock
from typing import Any

import cv2
import numpy as np
import torch
from numpy.typing import NDArray

from .images import Rgb
from .runtime import Prediction
from .taxonomy import Part

PART_PROMPTS: dict[Part, tuple[str, ...]] = {
    Part.BACKGROUND: ("sky", "road"),
    Part.WALL: ("building wall",),
    Part.WINDOW: ("window",),
    Part.DOOR: ("door",),
    Part.OBSTRUCTION: ("tree", "car"),
}
DIRT_PROMPTS = ("dirt stain", "mold", "rust stain")


def _tiles(image: Rgb, grid: int) -> list[tuple[slice, slice]]:
    height, width = image.shape[:2]
    rows, columns = (np.linspace(0, v, grid + 1).round().astype(int) for v in (height, width))
    return [
        (slice(rows[i], rows[i + 1]), slice(columns[j], columns[j + 1]))
        for i in range(grid)
        for j in range(grid)
    ]


class ClipSeg:
    """CLIPSeg scores every pixel against every prompt. ``grid`` splits the photo so small parts are seen."""

    name = "CLIPSeg"

    def __init__(self, device: torch.device, grid: int = 1) -> None:
        from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

        source = "CIDAS/clipseg-rd64-refined"
        self.processor: Any = CLIPSegProcessor.from_pretrained(source)
        self.model: Any = CLIPSegForImageSegmentation.from_pretrained(source).to(device).eval()
        self.device, self.grid, self.lock = device, grid, Lock()
        self.prompts = [p for words in PART_PROMPTS.values() for p in words] + list(DIRT_PROMPTS)

    def _scores(self, image: Rgb) -> NDArray[np.float32]:
        inputs = self.processor(
            text=self.prompts, images=[image] * len(self.prompts), padding=True, return_tensors="pt"
        )
        with self.lock, torch.inference_mode():
            logits = self.model(**inputs.to(self.device)).logits
        return np.asarray(logits.sigmoid().float().cpu().numpy(), np.float32)

    def __call__(self, image: Rgb) -> Prediction:
        height, width = image.shape[:2]
        scores = np.zeros((len(self.prompts), height, width), np.float32)
        for rows, columns in _tiles(image, self.grid):
            piece = image[rows, columns]
            for i, plane in enumerate(self._scores(piece)):
                size = (piece.shape[1], piece.shape[0])
                scores[i, rows, columns] = cv2.resize(plane, size, interpolation=cv2.INTER_LINEAR)
        parts, start = [], 0
        for words in PART_PROMPTS.values():
            parts.append(scores[start : start + len(words)].max(0))
            start += len(words)
        stacked = np.stack(parts)
        return Prediction(
            part=stacked.argmax(0).astype(np.uint8),
            confidence=np.asarray(stacked.max(0) / stacked.sum(0).clip(1e-6), np.float32),
            soiling=scores[start:].max(0),
        )


class GroundedSam:
    """Grounding DINO finds boxes for each prompt and SAM 2.1 cuts out the object inside each box."""

    name = "Grounding DINO + SAM 2.1"

    def __init__(self, device: torch.device, grid: int = 1, box_threshold: float = 0.25) -> None:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor

        detector, cutter = "IDEA-Research/grounding-dino-tiny", "facebook/sam2.1-hiera-small"
        self.find_inputs: Any = AutoProcessor.from_pretrained(detector)
        self.find: Any = AutoModelForZeroShotObjectDetection.from_pretrained(detector).to(device).eval()
        self.cut_inputs: Any = Sam2Processor.from_pretrained(cutter)
        self.cut: Any = Sam2Model.from_pretrained(cutter).to(device).eval()
        self.device, self.grid, self.box_threshold, self.lock = device, grid, box_threshold, Lock()

    def _boxes(self, image: Rgb, words: Sequence[str]) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        text = ". ".join(words) + "."
        inputs = self.find_inputs(images=image, text=text, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            found = self.find(**inputs)
        result = self.find_inputs.post_process_grounded_object_detection(
            found,
            inputs.input_ids,
            threshold=self.box_threshold,
            text_threshold=0.2,
            target_sizes=[image.shape[:2]],
        )[0]
        return result["boxes"].cpu().numpy(), result["scores"].cpu().numpy()

    def _mask(self, image: Rgb, words: Sequence[str]) -> NDArray[np.float32]:
        """For every pixel, the score of the best box whose cut-out covers it."""
        out = np.zeros(image.shape[:2], np.float32)
        boxes, scores = self._boxes(image, words)
        for start in range(0, len(boxes), 32):
            some = boxes[start : start + 32]
            inputs = self.cut_inputs(images=image, input_boxes=[some.tolist()], return_tensors="pt").to(
                self.device
            )
            with torch.inference_mode():
                masks = self.cut(**inputs, multimask_output=False).pred_masks
            cut = self.cut_inputs.post_process_masks(masks.cpu(), inputs["original_sizes"].cpu())[0]
            for mask, value in zip(cut[:, 0].numpy(), scores[start : start + 32], strict=True):
                out = np.maximum(out, np.where(mask, value, 0)).astype(np.float32)
        return out

    def __call__(self, image: Rgb) -> Prediction:
        order = (Part.WALL, Part.WINDOW, Part.DOOR, Part.OBSTRUCTION)
        part = np.zeros(image.shape[:2], np.uint8)
        confidence = np.full(image.shape[:2], 0.5, np.float32)
        soiling = np.zeros(image.shape[:2], np.float32)
        with self.lock:
            for rows, columns in _tiles(image, self.grid):
                piece = image[rows, columns]
                # Later parts sit in front of earlier ones, as windows sit in walls.
                for value in order:
                    words = ("building",) if value is Part.WALL else PART_PROMPTS[value]
                    score = self._mask(piece, words)
                    part[rows, columns][score > 0] = value
                    confidence[rows, columns][score > 0] = score[score > 0]
                soiling[rows, columns] = self._mask(piece, DIRT_PROMPTS)
        return Prediction(part, confidence, soiling)


COMPARATORS: dict[str, Callable[[torch.device], ClipSeg | GroundedSam]] = {
    "clipseg": ClipSeg,
    "grounded-sam": GroundedSam,
}
