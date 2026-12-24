import numpy as np
import pytest

from facadeseg_rt.data.manifest import Record
from facadeseg_rt.evaluate import _shown, score, summarise_parts, summarise_soiling
from facadeseg_rt.metrics import ranking
from facadeseg_rt.runtime import ModelInfo, Prediction
from facadeseg_rt.taxonomy import IGNORE, Part, Soiling

INFO = ModelInfo("0", "releasable", "CC BY 4.0", (), 0.6, 0.3, 0.5, side=256)


def record(size: int = 40) -> Record:
    return Record("a/1", "a", "g", "test", "ground", "", None, None, size, size, "", None, None)


def output(soiling: np.ndarray, part: int = Part.WALL) -> Prediction:
    shape = soiling.shape
    return Prediction(
        np.full(shape, part, np.uint8), np.full(shape, 0.9, np.float32), soiling.astype(np.float32)
    )


def test_perfect_parts_beat_the_majority_baseline() -> None:
    truth = np.full((40, 40), Part.WALL, np.uint8)
    truth[:10] = Part.WINDOW
    prediction = Prediction(truth.copy(), np.ones((40, 40), np.float32), np.zeros((40, 40), np.float32))
    result = summarise_parts([score(prediction, record(), truth, None)])
    assert result["miou"] == 1.0
    assert result["majority_miou"] == 0.375  # 0.75 for wall, 0 for window
    assert result["miou_95"] is None  # one building says nothing about the spread


def test_soiling_scores_match_a_hand_count() -> None:
    truth = np.full((40, 40), Soiling.CLEAN, np.uint8)
    truth[:10] = Soiling.SOILED  # 400 px
    truth[39] = IGNORE
    scores = np.zeros((40, 40))
    scores[5:15] = 0.9  # 200 px hit, 200 px false alarm
    result = summarise_soiling([score(output(scores), record(), None, truth)], threshold=0.5)
    assert result["recall"] == 0.5
    assert result["precision"] == 0.5
    assert result["soiled_iou"] == pytest.approx(200 / 600, abs=1e-4)
    assert result["false_alarm_rate"] == pytest.approx(200 / 1160, abs=1e-4)


def test_dirt_on_a_wall_that_was_not_recognised_is_counted() -> None:
    truth = np.full((40, 40), Soiling.CLEAN, np.uint8)
    truth[:10] = Soiling.SOILED
    prediction = output(np.zeros((40, 40)))
    prediction.part[:, :10] = Part.BACKGROUND
    result = summarise_soiling([score(prediction, record(), None, truth)], threshold=0.5)
    assert result["dirt_on_recognised_wall"] == 0.75


def test_dirt_only_labels_never_claim_a_false_alarm_rate() -> None:
    truth = np.full((40, 40), IGNORE, np.uint8)
    truth[:10] = Soiling.SOILED
    scores = np.full((40, 40), 0.2)
    scores[:20] = 0.8
    result = summarise_soiling([score(output(scores), record(), None, truth)], threshold=0.5)
    assert result["recall"] == 1.0
    assert "false_alarm_rate" not in result and "precision" not in result
    assert result["flagged_share_of_unlabelled"] == pytest.approx(1 / 3, abs=1e-3)
    assert result["mean_ranking_against_unlabelled"] == pytest.approx(1 / 2 / 3 + 2 / 3, abs=1e-3)


def test_dirt_on_windows_is_kept_apart() -> None:
    parts = np.full((40, 40), Part.WALL, np.uint8)
    parts[20:] = Part.WINDOW
    truth = np.full((40, 40), Soiling.SOILED, np.uint8)
    result = score(output(np.ones((40, 40))), record(), parts, truth)
    assert result.soiled is not None and result.windows is not None
    assert result.soiled.sum() == 800
    assert result.windows[0].sum() == 800


def test_shown_output_follows_the_predicted_part() -> None:
    truth = np.full((40, 40), Soiling.SOILED, np.uint8)
    truth[30:] = Soiling.CLEAN
    prediction = output(np.full((40, 40), 0.9))
    prediction.part[:15] = Part.WINDOW  # half of the dirt is mistaken for glass and so not judged
    shown = _shown([score(prediction, record(), None, truth, INFO)])
    assert shown["dirty_pixels"] == {"reported_dirty": 0.5, "flagged_unsure": 0.0, "not_reported": 0.5}
    assert shown["clean_pixels"]["reported_dirty"] == 1.0
    assert "other_pixels" not in shown


def test_marks_on_walls_without_dirt_labels_are_counted_too() -> None:
    parts = np.full((40, 40), Part.WALL, np.uint8)
    parts[20:] = Part.WINDOW
    likelihood = np.zeros((40, 40))
    likelihood[:5] = 0.9
    shown = _shown([score(output(likelihood), record(), parts, None, INFO)])
    assert shown["other_pixels"] == {"reported_dirty": 0.25, "flagged_unsure": 0.0, "not_reported": 0.75}


def test_damage_reported_as_dirt_is_counted_apart() -> None:
    truth = np.full((40, 40), IGNORE, np.uint8)
    truth[:10], truth[10:20] = Soiling.SOILED, Soiling.CLEAN
    likelihood = np.zeros((40, 40))
    likelihood[:5], likelihood[20:35] = 0.9, 0.9
    shown = _shown([score(output(likelihood), record(), None, truth, INFO)])
    assert shown["other_pixels"]["reported_dirty"] == 0.75
    assert shown["reported_dirty_consists_of"] == {
        "dirty_pixels": 0.25,
        "clean_pixels": 0.0,
        "other_pixels": 0.75,
    }


def test_ranking() -> None:
    low, high = np.zeros(1000, np.int64), np.zeros(1000, np.int64)
    low[100], high[900] = 5, 7
    assert ranking(high, low) == 1.0
    assert ranking(low, high) == 0.0
    assert ranking(low, low) == 0.5
    assert np.isnan(ranking(low, np.zeros(1000, np.int64)))
