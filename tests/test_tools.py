import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))

from facadeseg_rt.evaluate import ImageScore
from facadeseg_rt.metrics import BINS
from figures import PAPER, beside, titled
from gallery import rank
from results import fill
from steadiness import UNSEEN, flips


def test_flicker_is_zero_for_steady_labels_and_exact_for_planted_ones() -> None:
    labels = np.zeros((200, 300), np.uint8)
    labels[40:120, 60:200] = 1
    movement = np.array([[1.0, 0.01, 7.0], [-0.01, 1.0, -4.0], [0.0, 0.0, 1.0]])
    moved = cv2.warpPerspective(
        labels,
        movement,
        (300, 200),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=UNSEEN,
    )
    changed, compared = flips(labels, moved, movement)
    assert changed == 0 and compared > 50_000
    moved[60:70, 100:120] = 3
    assert flips(labels, moved, movement)[0] == 200


def test_only_the_text_between_the_marks_is_replaced() -> None:
    table = {"title": "T", "meaning": "What it means.", "columns": ["A", "B"], "rows": [["x", "1"]]}
    text = "before\n<!-- table speed -->\nold\n<!-- end table -->\nafter"
    done = fill(text, {"speed": table})
    assert done.startswith("before\n") and done.endswith("\nafter")
    assert "old" not in done and "| x | 1 |" in done
    assert fill(done, {"speed": table}) == done


def test_colour_keys_move_to_the_next_line_instead_of_being_cut_off() -> None:
    image, keys = (
        np.zeros((400, 260, 3), np.uint8),
        [((200, 0, 0), "background"), ((0, 0, 200), "obstruction")],
    )
    narrow, plain = titled(image, "Model", 400, keys), titled(image, "Label", 400)
    assert narrow.shape[0] > plain.shape[0]
    assert (narrow[400:, -1] == PAPER).all()
    for colour, _ in keys:
        assert (narrow[400:] == colour).all(-1).any()
    assert beside([plain, narrow]).shape[0] == narrow.shape[0]


def test_among_equally_bad_photos_the_one_with_more_mistakes_is_worse() -> None:
    def scores(name: str, dirty: int, seen: float) -> ImageScore:
        soiled, clean = (np.zeros(BINS, np.int64) for _ in range(2))
        soiled[round(seen * BINS)], clean[0] = dirty, 100
        return ImageScore(name, "flight", soiled=soiled, clean=clean)

    photos = [scores("few missed", 2, 0.1), scores("many missed", 9, 0.1), scores("found", 5, 0.9)]
    assert rank(photos, "soiling", threshold=0.5) == [
        (0.0, "many missed"),
        (0.0, "few missed"),
        (1.0, "found"),
    ]
