import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from jsonschema import validate

import facadeseg_rt
from facadeseg_rt.cli import main

SCHEMA = json.loads((Path(facadeseg_rt.__file__).parent / "schema" / "report-1.0.json").read_text())


@pytest.fixture
def photo(tmp_path: Path) -> Path:
    path = tmp_path / "wall.jpg"
    cv2.imwrite(str(path), np.random.default_rng(0).integers(0, 256, (240, 320, 3), np.uint8))
    return path


@pytest.fixture
def clip(tmp_path: Path) -> Path:
    path = tmp_path / "flight.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 10, (320, 240))
    wall = np.random.default_rng(0).integers(0, 256, (24, 60, 3), np.uint8)
    wall = cv2.resize(wall, (600, 240), interpolation=cv2.INTER_NEAREST)
    for i in range(12):
        writer.write(wall[:, i * 10 : i * 10 + 320])
    writer.release()
    return path


def test_predict_image(
    photo: Path, tiny_model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    assert (
        main(["predict", str(photo), "--weights", str(tiny_model), "--device", "cpu", "--out", str(out)]) == 0
    )
    assert {p.name for p in out.iterdir()} == {
        "wall.json",
        "wall_overlay.jpg",
        "wall_parts.png",
        "wall_soiling.png",
    }
    validate(json.loads((out / "wall.json").read_text()), SCHEMA)
    assert cv2.imread(str(out / "wall_parts.png"), cv2.IMREAD_UNCHANGED).shape == (240, 320)
    assert "of the walls and doors is dirty" in capsys.readouterr().out


def test_predict_folder(photo: Path, tiny_model: Path, tmp_path: Path) -> None:
    (tmp_path / "wall2.png").write_bytes(cv2.imencode(".png", cv2.imread(str(photo)))[1].tobytes())
    out = tmp_path / "out"
    assert (
        main(["predict", str(tmp_path), "--weights", str(tiny_model), "--device", "cpu", "--out", str(out)])
        == 0
    )
    assert (out / "wall.json").exists() and (out / "wall2.json").exists()


def test_predict_video(clip: Path, tiny_model: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert (
        main(["predict", str(clip), "--weights", str(tiny_model), "--device", "cpu", "--out", str(out)]) == 0
    )
    report = json.loads((out / "flight.json").read_text())
    validate(report, SCHEMA)
    assert report["frames"] == 12
    assert [t["seconds"] for t in report["timeline"]] == [0.0, 1.0]
    made = cv2.VideoCapture(str(out / "flight_overlay.mp4"))
    assert made.get(cv2.CAP_PROP_FRAME_COUNT) == 12


def test_inspect_video(clip: Path, tiny_model: Path, tmp_path: Path) -> None:
    out = tmp_path / "plan"
    args = [
        "inspect",
        str(clip),
        "--weights",
        str(tiny_model),
        "--device",
        "cpu",
        "--out",
        str(out),
        "--every",
        "0.3",
    ]
    assert main(args) == 0
    plan = json.loads((out / "inspection.json").read_text())
    validate(plan, SCHEMA)
    assert sum(v["outline"] is not None for v in plan["views"]) >= 3
    assert [v["seconds"] for v in plan["views"]] == sorted(v["seconds"] for v in plan["views"])
    assert all((out / v["image"]).exists() for v in plan["views"])
    assert plan["width"] > 256
    assert (out / "cleaning_list.csv").read_text().startswith("rank,part,share_of_facade")


@pytest.mark.parametrize(
    ("name", "content", "code", "message"),
    [
        ("missing.jpg", None, 3, "File not found"),
        ("notes.txt", b"hello", 3, "unsupported file type"),
        ("bad.jpg", b"hello", 3, "not a readable image"),
        ("bad.mp4", b"hello", 3, "not a readable video"),
    ],
)
def test_user_mistakes_give_one_line_and_an_exit_code(
    name: str,
    content: bytes | None,
    code: int,
    message: str,
    tiny_model: Path,
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
) -> None:
    if content is not None:
        (tmp_path / name).write_bytes(content)
    args = ["predict", str(tmp_path / name), "--weights", str(tiny_model), "--device", "cpu"]
    assert main([*args, "--out", str(tmp_path / "out")]) == code
    shown = capfd.readouterr().err
    assert message in shown
    assert "Traceback" not in shown


def test_missing_weights(photo: Path, tmp_path: Path) -> None:
    assert (
        main(["predict", str(photo), "--weights", str(tmp_path / "none.onnx"), "--out", str(tmp_path)]) == 4
    )


def test_logs_can_be_json(photo: Path, tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    main(["--log-json", "predict", str(tmp_path / "none.jpg")])
    entry = json.loads(capfd.readouterr().err.strip())
    assert entry["level"] == "error" and "File not found" in entry["message"]


def test_benchmark_reports_every_stage(
    clip: Path, tiny_model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["benchmark", str(clip), "--weights", str(tiny_model), "--device", "cpu", "--seconds", "1.5"]
    assert main([*args, "--live", "30"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert set(result["stages_ms"]) == {"decode", "resize", "network", "smoothing", "overlay"}
    assert result["latency_ms"]["p50"] <= result["latency_ms"]["p95"] <= result["latency_ms"]["p99"]
    assert result["live"]["arrived"] == result["frames"] + result["live"]["dropped"]
