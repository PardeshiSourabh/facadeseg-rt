"""Writes every results table from the measured files, so that words and numbers cannot drift apart.

Run: python tools/results.py. With --check it changes nothing and fails if a document is out of date.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parents[1]
FOLDER = ROOT / "docs" / "results"
DOCUMENTS = ("README.md", "docs/model-card.md", "docs/results/README.md")
MODELS = {"model": "FacadeSeg-RT", "grounded-sam": "Grounding DINO + SAM 2.1", "clipseg": "CLIPSeg"}
PARTS = {
    "background": "Surroundings",
    "wall": "Wall",
    "window": "Window",
    "door": "Door",
    "obstruction": "In the way",
}
STAGES = {
    "decode": "Read",
    "resize": "Shrink",
    "network": "Network",
    "smoothing": "Smooth",
    "overlay": "Draw",
}
RUNS_ON = {"cpu": "Processor", "cuda": "Graphics card", "tensorrt": "Graphics card, TensorRT"}
VIDEOS = {"school.webm": "School, close flight", "san-jose.webm": "Church, slow flight"}
# Neighbouring BFDD photos that overlap, compared with each other. docs/dataset-audit.md has the details.
LABEL_AGREEMENT = 0.48
Table = dict[str, Any]


def _prose(text: str) -> str:
    return " ".join(text.split())


def _share(value: float | None, digits: int = 0) -> str:
    return "not measured" if value is None else f"{100 * value:.{digits}f}%"


def _score(value: float | None) -> str:
    return "not measured" if value is None else f"{value:.2f}"


def _get(data: dict[str, Any], *path: str) -> Any:
    value: Any = data
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    return value


def summary(found: dict[str, dict[str, Any]]) -> Table:
    names = [n for n in MODELS if n in found]

    def row(text: str, cell: Any, constant: str) -> list[str]:
        return [text, *(cell(found[n]) for n in names), constant]

    parts, dirt = ("parts", "miou"), ("bfdd/test", "soiling")
    ours = found["model"]
    return {
        "title": "Results at a Glance",
        "meaning": _prose("""
            All photos show buildings or flights that were not used for training. Overlap is the shared area
            divided by the combined area of answer and label, so 1.00 is a perfect match. The last column is
            what you get by always giving the most common answer.
        """),
        "columns": ["Measured on held-out photos", *(MODELS[n] for n in names), "Constant answer"],
        "rows": [
            row(
                "Facade parts in Hangzhou (Hznu Facade), mean overlap (mIoU)",
                lambda d: _score(_get(d, "hznu/test", *parts)),
                _score(_get(ours, "hznu/test", "parts", "majority_miou")),
            ),
            row(
                "Facade parts in other countries (CMP), mean overlap (mIoU)",
                lambda d: _score(_get(d, "cmp/test", *parts)),
                _score(_get(ours, "cmp/test", "parts", "majority_miou")),
            ),
            row(
                "Labelled dirt found (BFDD) when 2% of clean wall is flagged (recall)",
                lambda d: _share(_get(d, *dirt, "recall_at_false_alarm", "0.02")),
                "2%",
            ),
            row(
                "Dirt (BFDD), overlap with the label (IoU). "
                f"Two labels of one place reach {LABEL_AGREEMENT:.2f}",
                lambda d: _score(_get(d, *dirt, "soiled_iou")),
                "0.00",
            ),
        ],
    }


def parts(found: dict[str, dict[str, Any]], dataset: str, title: str, note: str) -> Table:
    names = [n for n in MODELS if _get(found.get(n, {}), dataset, "parts")]
    ours = _get(found["model"], dataset, "parts")
    rows = []
    for key, scores in ours["classes"].items():
        others = [_score(_get(found[n], dataset, "parts", "classes", key, "iou")) for n in names[1:]]
        cells = [_score(scores[k]) for k in ("iou", "precision", "recall", "boundary_f1")]
        rows.append([PARTS[key], *cells, *others, _score(scores["majority_iou"])])
    others = [_score(_get(found[n], dataset, "parts", "miou")) for n in names[1:]]
    rows.append(["Mean", _score(ours["miou"]), "", "", "", *others, _score(ours["majority_miou"])])
    spread = ours["per_image_miou"]
    likely = ""
    if interval := ours["miou_95"]:
        low, high = interval
        likely = (
            f"With other buildings the mean would fall between {low:.2f} and {high:.2f} in 19 of 20 cases."
        )
    return {
        "title": title,
        "meaning": _prose(f"""
            {ours["images"]} photos. {note} Precision is how much of the marked area is right, recall is how
            much of the true area was marked, and edges is how much of the outline is in the right place.
            {likely} Half of the photos score above {spread["median"]:.2f}, and one in ten scores below
            {spread["p10"]:.2f}.
        """),
        "columns": [
            "Part",
            "Overlap (IoU)",
            "Precision",
            "Recall",
            "Edges (F1)",
            *(f"{MODELS[n]}, overlap" for n in names[1:]),
            "Constant answer, overlap",
        ],
        "rows": rows,
    }


def soiling(found: dict[str, dict[str, Any]]) -> Table:
    names = [n for n in MODELS if _get(found.get(n, {}), "bfdd/test", "soiling")]
    each = {n: found[n]["bfdd/test"]["soiling"] for n in names}
    ours = each["model"]

    def row(text: str, cell: Any, constant: str) -> list[str]:
        return [text, *(cell(each[n]) for n in names), constant]

    def recall(rate: str) -> Any:
        return lambda d: _share(d["recall_at_false_alarm"][rate])

    return {
        "title": "Dirt on Painted and Rendered Walls",
        "meaning": _prose(f"""
            {ours["images"]} close-up drone photos from one flight on a day of its own. The labels mark
            {_share(ours["soiled_share"], 1)} of the area as dirt and leave out some dirt that is plainly
            visible, so part of what counts as a false alarm here is real dirt. Where photos overlap, their
            labels agree with each other only to {LABEL_AGREEMENT:.2f}. A model with that overlap would be as
            good as labelling by hand.
        """),
        "columns": ["Measure", *(MODELS[n] for n in names), "Constant answer"],
        "rows": [
            row("Dirt found when 1% of clean area is flagged (recall)", recall("0.01"), "1%"),
            row("Dirt found when 2% of clean area is flagged (recall)", recall("0.02"), "2%"),
            row("Dirt found when 5% of clean area is flagged (recall)", recall("0.05"), "5%"),
            row("Overlap with the label (IoU)", lambda d: _score(d["soiled_iou"]), "0.00"),
            row(
                "Mean precision over all thresholds (average precision)",
                lambda d: _score(d["average_precision"]),
                _score(ours["soiled_share"]),
            ),
            row(
                "Chance that a dirty spot is rated dirtier than a clean one (ranking)",
                lambda d: _share(d["ranking"]),
                "50%",
            ),
        ],
    }


def soiling_elsewhere(found: dict[str, dict[str, Any]]) -> Table:
    each = {n: d for n in MODELS if (d := _get(found.get(n, {}), "cif/test", "soiling"))}
    return {
        "title": "Dirt on Concrete Bridges",
        "meaning": _prose(f"""
            {each["model"]["images"]} photos of algae, rust and mineral deposits. Only some dirt is labelled
            and nothing is labelled as clean, so the score is how often labelled dirt is rated above the rest
            of its own photo (ranking).
        """),
        "columns": ["Rated by", "Ranking"],
        "rows": [
            *([MODELS[n], _share(d["mean_ranking_against_unlabelled"])] for n, d in each.items()),
            ["Guessing", "50%"],
        ],
    }


def shown(found: dict[str, dict[str, Any]]) -> Table:
    kinds = {
        "dirty_pixels": "Labelled as dirt",
        "other_pixels": "Labelled as damage, such as peeling paint, erosion and cracks",
        "clean_pixels": "Labelled as clean",
    }
    states = ("reported_dirty", "flagged_unsure", "not_reported")
    data = found["model"]["bfdd/test"]["soiling"]["shown_to_user"]
    parts = data["reported_dirty_consists_of"]
    rows = [[text, *(_share(data[kind][s]) for s in states)] for kind, text in kinds.items()]
    for dataset, place in (("hznu/test", "Hangzhou"), ("cmp/test", "other countries")):
        wall = found["model"][dataset]["wall_shown_to_user"]
        rows.append([f"Whole buildings in {place}, dirt not labelled", *(_share(wall[s], 1) for s in states)])
    return {
        "title": "What a User Sees",
        "meaning": _prose(f"""
            The same test photos at the settings the model ships with. An area that is neither clearly dirty
            nor clearly clean is shown as needing a closer look. Damage is left out of all other scores,
            because the labels do not say whether it is dirty as well. Of the area shown as dirty,
            {_share(parts["dirty_pixels"])} is labelled as dirt, {_share(parts["other_pixels"])} as damage
            and {_share(parts["clean_pixels"])} as clean. On whole buildings nobody labelled dirt, so the last
            two rows show how the model behaves there and not whether it is right.
        """),
        "columns": ["Area", "Shown as dirty", "Shown as needing a closer look", "Not marked"],
        "rows": rows,
    }


def coverage(found: dict[str, dict[str, Any]]) -> Table:
    near, far = (found["model"][d]["parts"] for d in ("hznu/test", "cmp/test"))
    off_near, off_far = (f"{100 * d['calibration_error']:.1f}" for d in (near, far))
    return {
        "title": "How Far the Confidence Can Be Trusted",
        "meaning": _prose(f"""
            Share of pixels with the right part, as the least certain ones are left out. The confidence was
            adjusted on photos from Hangzhou. There it is off by {off_near} percentage points on average, in
            other countries by {off_far}.
        """),
        "columns": ["Pixels kept", "Right in Hangzhou", "Right in other countries"],
        "rows": [
            [_share(float(kept)), _share(value, 1), _share(far["accuracy_at_coverage"][kept], 1)]
            for kept, value in near["accuracy_at_coverage"].items()
        ],
    }


def _setting(run: dict[str, Any]) -> list[str]:
    return [f"{run['video']['width']} x {run['video']['height']}", RUNS_ON[run["device"]]]


def speed(runs: list[dict[str, Any]]) -> Table:
    runs = [r for r in runs if "live" not in r]
    first = runs[0]
    stages = list(first["stages_ms"])
    graphics = first["hardware"].get("gpu", "no graphics card")
    return {
        "title": "Speed on a Desktop",
        "meaning": _prose(f"""
            Time from reading a video frame to the finished picture, in milliseconds. A camera at 30 frames
            per second leaves 33 ms for each. Measured on a desktop with {graphics} and
            {first["hardware"]["cpu"]}, with a browser and an editor open, not on a drone.
        """),
        "columns": [
            "Video",
            "Runs on",
            "Frames per second",
            "Typical frame (p50)",
            "95% of frames within (p95)",
            *(STAGES[s] for s in stages),
        ],
        "rows": [
            [
                *_setting(r),
                f"{r['fps']:.0f}",
                f"{r['latency_ms']['p50']:.1f}",
                f"{r['latency_ms']['p95']:.1f}",
                *(f"{r['stages_ms'][s]['p50']:.1f}" for s in stages),
            ]
            for r in runs
        ],
    }


def outcome(speed: Table, runs: list[dict[str, Any]]) -> Table:
    """The speed table without the single steps, and what happens at the pace of a camera, for the README."""
    kept = len(speed["columns"]) - len(STAGES)
    skipped = " and ".join(
        f"{r['live']['dropped'] / r['live']['arrived']:.0%} of the frames of {_setting(r)[0]}"
        for r in runs
        if "live" in r
    )
    return {
        **speed,
        "meaning": f"{speed['meaning']} At the pace of such a camera, the graphics card skipped {skipped}.",
        "columns": speed["columns"][:kept],
        "rows": [row[:kept] for row in speed["rows"]],
    }


def sustained(runs: list[dict[str, Any]]) -> Table:
    runs = [r for r in runs if "live" in r]
    return {
        "title": "At the Pace of a Camera",
        "meaning": _prose(f"""
            Frames arrive {runs[0]["live"]["camera_fps"]:.0f} times per second, as from a camera on a drone. A
            frame that arrives while the last one is still in work is dropped. Times are in milliseconds, from
            reading the frame to the finished picture. Same desktop as above.
        """),
        "columns": [
            "Video",
            "Runs on",
            "Minutes",
            "Frames",
            "Dropped",
            "Typical frame (p50)",
            "95% of frames within (p95)",
            "99% of frames within (p99)",
            "Mean power",
            "Highest temperature",
        ],
        "rows": [
            [
                *_setting(r),
                f"{r['seconds'] / 60:.0f}",
                f"{r['live']['arrived']:,}",
                f"{r['live']['dropped']:,}",
                *(f"{r['latency_ms'][q]:.1f}" for q in ("p50", "p95", "p99")),
                f"{r['power']['mean_watts']:.0f} W",
                f"{r['power']['peak_celsius']:.0f} °C",
            ]
            for r in runs
        ],
    }


def versions(runs: list[dict[str, Any]]) -> Table:
    first = runs[0]

    def name(run: dict[str, Any]) -> str:
        return RUNS_ON[run["device"]] + (", 8-bit" if run["file"] != first["file"] else "")

    return {
        "title": "Faster Versions of the Same Model",
        "meaning": _prose(f"""
            The {first["photos"]} test photos of Hangzhou and of painted walls, compared with the original on
            the processor. The first two shares say how much of a photo gets the same facade part and the same
            answer about dirt. Time is for the network alone, on frames of 1024 x 576 pixels. The card changes
            its clock speed all the time, so the fastest tenth of the runs is compared.
        """),
        "columns": [
            "Version",
            "Same facade part",
            "Same answer about dirt",
            "Largest difference in dirt likelihood",
            "Facade parts, mean overlap (mIoU)",
            "Dirt found when 2% of clean wall is flagged",
            "Time at full clock speed",
        ],
        "rows": [
            [
                name(r),
                _share(r["same_part"], 2),
                _share(r["same_dirt_state"], 2),
                _score(r["largest_gap"]),
                f"{r['parts_miou']:.3f}",
                _share(r["dirt_recall_at_2_percent"], 1),
                f"{r['network_ms']['p10']:.1f} ms",
            ]
            for r in runs
        ],
    }


def steadiness(runs: list[dict[str, Any]]) -> Table:
    return {
        "title": "Flicker in Video",
        "meaning": _prose("""
            Share of the picture whose answer changes from one frame to the next, although it shows the same
            spot. The movement of the camera is measured from the picture and taken out first. Smoothing over
            time is on by default.
        """),
        "columns": [
            "Video",
            "Facade part, each frame alone",
            "Facade part, smoothed",
            "Dirt, each frame alone",
            "Dirt, smoothed",
        ],
        "rows": [
            [
                VIDEOS[r["video"]],
                *(
                    _share(r["labels_that_flip"][key], 2)
                    for key in ("parts without", "parts with", "dirt without", "dirt with")
                ),
            ]
            for r in runs
        ],
    }


def _runs(folder: Path, kind: str) -> list[dict[str, Any]]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob(f"{kind}-*.json"))]


def build(folder: Path) -> dict[str, Table]:
    found = {
        n: json.loads(p.read_text(encoding="utf-8")) for n in MODELS if (p := folder / f"{n}.json").exists()
    }
    timed = sorted(
        _runs(folder, "speed"), key=lambda r: (r["video"]["width"], list(RUNS_ON).index(r["device"]))
    )
    speeds = speed(timed)
    return {
        "summary": summary(found),
        "parts": parts(
            found, "hznu/test", "Facade Parts in Hangzhou", "Each one shows a different building."
        ),
        "parts-elsewhere": parts(
            found,
            "cmp/test",
            "Facade Parts in Other Countries",
            "FacadeSeg-RT learned from facade parts labelled in Hangzhou only.",
        ),
        "soiling": soiling(found),
        "soiling-elsewhere": soiling_elsewhere(found),
        "shown": shown(found),
        "coverage": coverage(found),
        "speed": speeds,
        "speed-outcome": outcome(speeds, timed),
        "sustained": sustained(timed),
        "versions": versions(json.loads((folder / "versions.json").read_text(encoding="utf-8"))),
        "steadiness": steadiness(_runs(folder, "steadiness")),
    }


def markdown(table: Table) -> str:
    lines = [table["columns"], ["---"] * len(table["columns"]), *table["rows"]]
    return f"{table['meaning']}\n\n" + "\n".join(f"| {' | '.join(line)} |" for line in lines)


def fill(text: str, tables: dict[str, Table]) -> str:
    """Replace what stands between ``<!-- table NAME -->`` and ``<!-- end table -->``."""

    def put(match: re.Match[str]) -> str:
        return f"{match[1]}\n\n{markdown(tables[match[2]])}\n\n{match[3]}"

    return re.sub(r"(<!-- table ([a-z-]+) -->).*?(<!-- end table -->)", put, text, flags=re.DOTALL)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    tables = build(FOLDER)
    wanted = {FOLDER / "tables.json": json.dumps(tables, indent=2) + "\n"}
    for name in DOCUMENTS:
        wanted[ROOT / name] = fill((ROOT / name).read_text(encoding="utf-8"), tables)
    stale = [p for p, text in wanted.items() if not p.exists() or p.read_text(encoding="utf-8") != text]
    if args.check and stale:
        sys.exit(f"Out of date, run tools/results.py: {', '.join(p.name for p in stale)}")
    for path in stale:
        path.write_text(wanted[path], encoding="utf-8")
        print(f"updated {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
