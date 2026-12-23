import cv2
import numpy as np
import pytest

from facadeseg_rt import mapping
from facadeseg_rt.mapping import View, build_map
from facadeseg_rt.runtime import Prediction
from facadeseg_rt.smoothing import Smoother
from facadeseg_rt.taxonomy import Part


def textured_wall(height: int = 500, width: int = 900) -> np.ndarray:
    rng = np.random.default_rng(4)
    image = np.full((height, width, 3), 180, np.uint8)
    for _ in range(500):
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        colour = tuple(int(c) for c in rng.integers(0, 255, 3))
        cv2.rectangle(image, (x, y), (x + int(rng.integers(5, 40)), y + int(rng.integers(5, 40))), colour, -1)
    return image


WALL = textured_wall()


def view(name: str, left: int, dirt: np.ndarray, size: int = 400) -> View:
    height, width = 500, size
    maps = Prediction(
        np.full((height, width), Part.WALL, np.uint8),
        np.full((height, width), 0.9, np.float32),
        dirt[:, left : left + width].astype(np.float32),
    )
    return View(name, WALL[:, left : left + width].copy(), maps)


def test_views_are_stitched_and_dirt_stays_in_place() -> None:
    dirt = np.zeros((500, 900))
    dirt[200:300, 600:700] = 1
    facade = build_map(view(str(x), x, dirt) for x in (0, 150, 300, 500))
    assert list(facade.outlines) == ["0", "150", "300", "500"]
    assert facade.outlines["300"][0] == pytest.approx([300, 0], abs=3)
    assert facade.maps.part.shape == pytest.approx((500, 900), abs=6)
    ys, xs = np.nonzero(facade.maps.soiling > 0.5)
    assert (ys.min(), ys.max(), xs.min(), xs.max()) == pytest.approx((200, 299, 600, 699), abs=6)


def test_view_of_another_wall_is_skipped_and_named() -> None:
    other = view("other", 0, np.zeros((500, 900)))
    other.image = np.full_like(other.image, 90)
    clean = np.zeros((500, 900))
    facade = build_map([view("a", 0, clean), other, view("b", 150, clean)])
    assert list(facade.outlines) == ["a", "b"]
    assert facade.skipped == ["other"]


def test_close_views_decide_where_a_distant_view_overlaps_them() -> None:
    dirt = np.zeros((500, 900))
    distant = view("distant", 0, np.ones((500, 900)), size=900)
    distant.image = cv2.resize(distant.image, (450, 250), interpolation=cv2.INTER_AREA)
    distant.maps = distant.maps.resized(250, 450)
    facade = build_map([view("0", 0, dirt), view("150", 150, dirt), distant])
    assert facade.skipped == []
    assert facade.maps.soiling[250, 200:350].max() < 0.35
    assert facade.maps.soiling[250, 700:850].min() > 0.9


def test_surroundings_are_left_off_the_map() -> None:
    street = view("a", 0, np.zeros((500, 900)))
    street.maps.part[:100] = Part.BACKGROUND
    street.maps.part[:, 300:] = Part.OBSTRUCTION
    street.maps.part[450:480, 340:380] = Part.WALL  # a small building next door
    assert build_map([street]).image.shape == (400, 300, 3)


def test_map_that_outgrows_its_limit_gets_coarser_and_keeps_its_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mapping, "LARGEST_MAP", 700_000)
    monkeypatch.setattr(mapping, "ROOM", 17)  # an odd size does not halve evenly
    dirt = np.zeros((500, 900))
    dirt[200:300, 600:700] = 1
    # Right to left, so the canvas also has to grow towards the origin.
    facade = build_map(view(str(x), x, dirt) for x in (500, 300, 150, 0))
    height, width = facade.maps.part.shape
    assert height * width <= 700_000
    assert width / height == pytest.approx(900 / 500, abs=0.05)
    ys, xs = np.nonzero(facade.maps.soiling > 0.5)
    found = np.array([ys.min(), ys.max(), xs.min(), xs.max()]) * 900 / width
    assert found == pytest.approx((200, 299, 600, 699), abs=10)


def frame_maps(value: float, part: Part = Part.WALL, confidence: float = 0.6) -> Prediction:
    shape = (256, 384)
    return Prediction(
        np.full(shape, part, np.uint8),
        np.full(shape, confidence, np.float32),
        np.full(shape, value, np.float32),
    )


def test_smoothing_calms_a_flickering_score() -> None:
    smoother, frame = Smoother(), WALL[:400, :600]
    raw = [0.2, 0.8] * 8
    calm = [float(smoother(frame, frame_maps(v)).soiling[128, 192]) for v in raw]
    assert np.abs(np.diff(calm[6:])).max() < 0.5 * np.abs(np.diff(raw)).max()
    assert np.mean(calm[6:]) == pytest.approx(0.5, abs=0.1)


def test_one_weak_frame_does_not_change_the_class_but_strong_evidence_does() -> None:
    smoother, frame = Smoother(), WALL[:400, :600]
    smoother(frame, frame_maps(0, Part.WINDOW, 0.95))
    assert smoother(frame, frame_maps(0, Part.WALL, 0.4)).part[128, 192] == Part.WINDOW
    assert smoother(frame, frame_maps(0, Part.WALL, 0.9)).part[128, 192] == Part.WALL


def test_smoothing_follows_the_camera() -> None:
    smoother = Smoother()
    first, second = frame_maps(0.0), frame_maps(0.0)
    first.soiling[:, 192:] = 1.0
    second.soiling[:, 160:] = 1.0
    smoother(WALL[:400, :600], first)
    # The camera moved right by 50 px of 600, which is 32 px at the size of the maps.
    out = smoother(WALL[:400, 50:650], second)
    assert out.soiling[128, 150] < 0.1
    assert out.soiling[128, 170] > 0.9


def test_a_cut_clears_the_memory() -> None:
    smoother = Smoother()
    smoother(WALL[:400, :600], frame_maps(1.0))
    noise = np.random.default_rng(1).integers(0, 255, (400, 600, 3), np.uint8)
    assert smoother(noise, frame_maps(0.0)).soiling.max() == 0
