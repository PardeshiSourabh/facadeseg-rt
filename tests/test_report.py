import base64
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from facadeseg_rt.report import STRIP, image_report, overlay, regions, states, summarise
from facadeseg_rt.runtime import ModelInfo, Prediction
from facadeseg_rt.taxonomy import Part

INFO = ModelInfo("0", "releasable", "CC BY 4.0", (), 0.6, 0.3, 0.5, side=256)


def wall_and_sky() -> Prediction:
    part = np.full((100, 100), Part.WALL, np.uint8)
    part[:20] = Part.BACKGROUND
    return Prediction(part, np.full((100, 100), 0.9, np.float32), np.zeros((100, 100), np.float32))


def test_dirt_off_the_facade_is_not_reported() -> None:
    output = wall_and_sky()
    output.soiling[:20] = 1.0
    summary = summarise(output, states(output, INFO))
    assert summary.soiled_share == 0
    assert summary.facade_share == 0.8


def test_in_between_scores_are_flagged_not_guessed() -> None:
    output = wall_and_sky()
    output.soiling[40:50] = 0.45
    found = states(output, INFO)
    assert not found.soiled.any()
    assert found.unsure[40:50].all() and found.unsure.sum() == 1000


def test_dirt_on_an_uncertain_surface_is_flagged() -> None:
    output = wall_and_sky()
    output.soiling[40:50], output.confidence[40:50] = 0.95, 0.4
    found = states(output, INFO)
    assert found.unsure[40:50].all() and not found.soiled.any()


def test_windows_are_found_but_not_judged_for_dirt() -> None:
    output = wall_and_sky()
    output.part[60:80] = Part.WINDOW
    output.soiling[60:80] = 0.95
    report = image_report("a.jpg", output, INFO)
    assert report["regions"] == []
    assert report["summary"]["by_part"]["window"] == {
        "share_of_facade": 0.25,
        "soiled_share": None,
        "unsure_share": None,
    }
    assert report["summary"]["assessed_share"] == 0.75


def test_regions_are_ranked_by_size_and_certainty() -> None:
    output = wall_and_sky()
    output.part[60:, 60:90] = Part.DOOR
    output.soiling[30:40, 10:20] = 0.9  # 100 px on the wall
    output.soiling[65:85, 65:85] = 0.8  # 400 px on the door
    output.soiling[95, 5] = 0.9  # a single pixel is not worth listing
    listed = regions(output, states(output, INFO))
    assert [(r.rank, r.part, r.area_px) for r in listed] == [(1, "door", 400), (2, "wall", 100)]
    assert listed[0].box == (65, 65, 20, 20)
    assert listed[0].share_of_facade == 0.05


def test_report_totals_match_the_maps() -> None:
    output = wall_and_sky()
    output.soiling[20:28] = 0.99
    report = image_report("a.jpg", output, INFO)
    assert report["summary"]["soiled_share"] == 0.1
    assert report["summary"]["by_part"]["wall"]["soiled_share"] == 0.1


def test_overlay_only_changes_what_it_marks() -> None:
    image = np.random.default_rng(0).integers(0, 256, (100, 100, 3), np.uint8)
    output = wall_and_sky()
    assert np.abs(overlay(image, output, INFO).astype(int) - image).max() <= 1
    output.soiling[40:50] = 0.95
    changed = np.abs(overlay(image, output, INFO).astype(int) - image).max(axis=2) > 1
    assert changed[40:50].mean() > 0.95
    assert not changed[:40].any() and not changed[50:].any()


def test_drawing_into_the_photo_itself_gives_the_same_picture() -> None:
    photo = np.random.default_rng(0).integers(0, 255, (3 * STRIP + 7, 200, 3), np.uint8)
    maps = Prediction(
        np.full((104, 64), Part.WALL, np.uint8),
        np.ones((104, 64), np.float32),
        np.zeros((104, 64), np.float32),
    )
    maps.soiling[10:90, 5:40], maps.part[30:60, 45:60] = 0.99, Part.WINDOW
    before, drawn = photo.copy(), overlay(photo, maps, INFO)
    assert (photo == before).all() and (drawn != photo).any()
    assert overlay(photo, maps, INFO, out=photo) is photo
    assert (photo == drawn).all()


def test_places_are_given_in_pixels_of_the_photo() -> None:
    output = wall_and_sky()
    output.soiling[30:40, 10:30] = 0.9
    small = image_report("a.jpg", output, INFO)
    large = image_report("a.jpg", output, INFO, (250, 400))
    assert (large["width"], large["height"]) == (400, 250)
    assert large["regions"][0]["box"] == (40, 75, 80, 25)
    assert large["regions"][0]["area_px"] == 10 * small["regions"][0]["area_px"]
    assert large["summary"] == small["summary"]


# The web app repeats this logic in TypeScript. Both are tested against the same file.
SHARED = Path(__file__).parent / "fixtures" / "report.json"
PHOTO = (300, 410)  # height and width, a little wider than the maps so that no side is a round multiple


def write_shared_fixture() -> None:
    """Run ``python tests/test_report.py`` after a deliberate change to the report."""
    rng = np.random.default_rng(7)

    def field(blur: float) -> np.ndarray:
        noise = cv2.GaussianBlur(rng.normal(size=(96, 128)).astype(np.float32), (0, 0), blur)
        return cv2.normalize(noise, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    maps = {"part": field(9) // 52, "confidence": 255 - field(6) // 2, "soiling": field(4)}
    stored = {name: base64.b64encode(m.tobytes()).decode() for name, m in maps.items()}
    size = {"width": 128, "height": 96}
    report = image_report("shared.jpg", decode({**size, **stored}), INFO, PHOTO)
    SHARED.parent.mkdir(exist_ok=True)
    SHARED.write_text(json.dumps({**size, "info": asdict(INFO), **stored, "report": report}, indent=1) + "\n")


def decode(raw: dict) -> Prediction:
    part, confidence, soiling = (
        np.frombuffer(base64.b64decode(raw[k]), np.uint8).reshape(raw["height"], raw["width"])
        for k in ("part", "confidence", "soiling")
    )
    return Prediction(part, confidence / np.float32(255), soiling / np.float32(255))


def test_report_matches_the_fixture_shared_with_the_web_app() -> None:
    shared = json.loads(SHARED.read_text())
    report = json.loads(json.dumps(image_report("shared.jpg", decode(shared), INFO, PHOTO)))
    assert report == shared["report"]
    assert len(report["regions"]) > 5


if __name__ == "__main__":
    write_shared_fixture()
