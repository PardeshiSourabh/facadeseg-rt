import numpy as np
import pytest

from facadeseg_rt.metrics import (
    BINS,
    bootstrap,
    boundary_counts,
    boundary_f1,
    calibration,
    class_scores,
    confusion,
    detection,
    histogram,
    majority_baseline,
)
from facadeseg_rt.taxonomy import IGNORE


def test_scores_match_a_hand_worked_example() -> None:
    truth = np.array([[0, 0, 0, 1], [1, 1, IGNORE, IGNORE]], np.uint8)
    guess = np.array([[0, 0, 1, 1], [1, 0, 0, 1]], np.uint8)
    matrix = confusion(guess, truth, 3)
    assert matrix.tolist() == [[2, 1, 0], [1, 2, 0], [0, 0, 0]]
    scores = class_scores(matrix)
    # Class 0: 2 right, 1 missed, 1 wrongly claimed, so IoU is 2 / 4.
    assert scores.iou[:2] == pytest.approx([0.5, 0.5])
    assert scores.precision[:2] == pytest.approx([2 / 3, 2 / 3])
    assert scores.recall[:2] == pytest.approx([2 / 3, 2 / 3])
    assert scores.mean_iou == pytest.approx(0.5)  # class 2 never occurs, so it is not averaged


def test_ignored_pixels_do_not_change_the_score() -> None:
    truth = np.array([[0, 1, IGNORE]], np.uint8)
    a = confusion(np.array([[0, 1, 0]], np.uint8), truth, 2)
    b = confusion(np.array([[0, 1, 1]], np.uint8), truth, 2)
    assert (a == b).all()


def test_majority_baseline_answers_with_the_most_common_class() -> None:
    baseline = class_scores(majority_baseline(np.array([[5, 1], [1, 3]])))
    assert baseline.iou.tolist() == pytest.approx([0.6, 0.0])
    assert baseline.mean_iou == pytest.approx(0.3)


def test_boundary_score_allows_a_small_shift_only() -> None:
    truth = np.zeros((64, 64), np.uint8)
    truth[16:48, 16:48] = 1
    near, far = np.roll(truth, 1, axis=1), np.roll(truth, 8, axis=1)
    assert boundary_f1(boundary_counts(truth, truth, 1, 2)) == 1.0
    assert boundary_f1(boundary_counts(near, truth, 1, 2)) == 1.0
    assert boundary_f1(boundary_counts(far, truth, 1, 2)) < 0.7


def test_boundary_against_unlabelled_area_is_not_counted() -> None:
    truth = np.zeros((32, 32), np.uint8)
    truth[:, 16:] = IGNORE
    assert boundary_counts(np.zeros_like(truth), truth, 0, 2)[1:].tolist() == [0, 0, 0]


def test_detection_curve() -> None:
    soiled = histogram(np.array([0.9, 0.8, 0.3, 0.1]), np.ones(4, bool))
    clean = histogram(np.array([0.7, 0.2, 0.2, 0.0]), np.ones(4, bool))
    curve = detection(soiled, clean)
    assert curve.at_false_alarm(0.0)[0] == pytest.approx(0.5)
    recall, threshold = curve.at_false_alarm(0.25)
    assert recall == pytest.approx(0.75)
    assert 0.2 < threshold <= 0.3
    # Ranked: hit, hit, miss, hit, then two false alarms before the last hit.
    assert curve.average_precision == pytest.approx((1 + 1 + 3 / 4 + 4 / 7) / 4)


def test_calibration_of_a_perfectly_honest_model_is_zero() -> None:
    right, wrong = np.zeros(BINS, np.int64), np.zeros(BINS, np.int64)
    right[749], wrong[749] = 749_500, 250_500
    result = calibration(right, wrong)
    assert result.error == pytest.approx(0.0, abs=1e-9)
    assert result.accuracy_at(1.0) == pytest.approx(0.7495)


def test_dropping_unsure_pixels_raises_accuracy() -> None:
    right, wrong = np.zeros(BINS, np.int64), np.zeros(BINS, np.int64)
    right[990], wrong[990], right[400], wrong[400] = 90, 0, 5, 5
    result = calibration(right, wrong)
    assert result.accuracy_at(0.9) == pytest.approx(1.0)
    assert result.accuracy_at(1.0) == pytest.approx(0.95)


def test_bootstrap_brackets_the_estimate() -> None:
    groups = [np.array([i, 10]) for i in range(10)]
    low, high = bootstrap(groups, lambda c: c[0] / c[1])
    assert low < 0.45 < high
