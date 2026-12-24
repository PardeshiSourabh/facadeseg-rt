import cv2
import numpy as np
import pytest

from facadeseg_rt import mapping
from facadeseg_rt.mapping import GAP, View, build_map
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


def other_wall(name: str, seed: int, seconds: float | None = None) -> View:
    spots = np.random.default_rng(seed).integers(0, 255, (25, 20, 3), np.uint8)
    found = view(name, 0, np.ones((500, 900)))
    found.image = cv2.resize(spots, (400, 500), interpolation=cv2.INTER_NEAREST)
    found.seconds = seconds
    return found


def test_photos_that_do_not_overlap_share_one_sheet() -> None:
    clean = np.zeros((500, 900))
    photos = [view("a", 0, clean), other_wall("other", 1), view("b", 150, clean)]
    facade = build_map(photos)
    assert facade.groups == 2 and facade.skipped == []
    joined, alone = (np.array(facade.outlines[name]) for name in ("b", "other"))
    assert joined[0] == pytest.approx([150, 0], abs=3)
    assert alone[0] == pytest.approx([0, 500 + GAP], abs=3)
    assert facade.maps.soiling[:500].max() < 0.1
    assert facade.maps.soiling[500 + GAP + 5 :, 5:395].min() > 0.9


def test_a_camera_that_turns_away_starts_a_new_piece() -> None:
    """Each view is squeezed a little more than the last, as when a drone flies around a corner."""
    clean, views = np.zeros((500, 900)), []
    for number, width in enumerate((400, 250, 156, 98)):
        turned = view(str(number), 0, clean)
        squeezed = cv2.resize(turned.image, (width, 500), interpolation=cv2.INTER_AREA)
        turned.image = cv2.copyMakeBorder(squeezed, 0, 0, 0, 400 - width, cv2.BORDER_REPLICATE)
        views.append(turned)
    sheet = build_map(views)
    assert sheet.groups == 2 and sheet.skipped == []
    right = [np.array(outline)[1:3, 0].max() for outline in sheet.outlines.values()]
    assert max(right) < 400 * mapping.STRETCH


def test_stretch_measures_the_shape_and_not_the_size() -> None:
    assert mapping._stretch(np.diag([5.0, 5.0, 1.0]), 640, 512) == pytest.approx(1)
    assert mapping._stretch(np.diag([3.0, 1.0, 1.0]), 640, 512) == pytest.approx(3)
    tilted = np.array([[1, 0, 0], [0, 1, 0], [-0.9 / 640, 0, 1]])
    assert mapping._stretch(tilted, 640, 512) > 50


def test_two_walls_below_the_same_row_of_panels_are_not_joined() -> None:
    clean = np.zeros((500, 900))
    first, second = view("a", 0, clean), other_wall("b", 1)
    second.image[:200] = first.image[:200]
    facade = build_map([first, second])
    assert facade.groups == 2


def test_lone_video_frame_that_fits_nowhere_is_left_out_and_named() -> None:
    clean = np.zeros((500, 900))
    first, second = view("a", 0, clean), view("b", 150, clean)
    first.seconds, second.seconds = 0.0, 1.0
    facade = build_map([first, other_wall("blurred", 1, 0.5), second])
    assert facade.groups == 1 and list(facade.outlines) == ["a", "b"]
    assert facade.skipped == ["blurred"]


def test_many_separate_photos_stay_within_the_size_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mapping, "LARGEST_MAP", 700_000)
    facade = build_map(other_wall(str(seed), seed) for seed in range(9))
    assert facade.groups == 9 and list(facade.outlines) == [str(seed) for seed in range(9)]
    height, width = facade.maps.part.shape
    assert height * width < 1_100_000 and 0.8 < width / height < 2.5
    sizes = {tuple(np.ptp(corners, axis=0)) for corners in facade.outlines.values()}
    assert len(sizes) == 1
    share = facade.maps.soiling.mean()
    assert 0.6 < share < 1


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
