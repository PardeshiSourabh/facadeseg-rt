import http.client
import json
import sys
import threading
import zlib
from collections.abc import Callable, Iterator
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "tools" / "label_soiling"))
import server as tool

from facadeseg_rt.data.manifest import read_manifest, write_manifest
from facadeseg_rt.taxonomy import ASSESSED_PARTS, Part


@pytest.fixture
def address(make_dataset: Callable[..., Path]) -> Iterator[tuple[int, Path]]:
    root = make_dataset("hznu", soiling=False)
    flight = make_dataset("bfdd", parts=False) / "manifests" / "bfdd.jsonl"
    write_manifest([replace(r, split="test") for r in read_manifest(flight)], flight)

    class Handler(tool.Handler):
        store = tool.Store(root)
        page = Path(tool.__file__).with_name("page.html")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1], root
    server.shutdown()


def send(port: int, method: str, path: str, body: bytes = b"", **headers: str) -> tuple[int, bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    named = {k.replace("_", "-"): v for k, v in headers.items()}
    connection.request(method, path, body, {"X-Seconds": "3", "X-Done": "1", **named})
    reply = connection.getresponse()
    return reply.status, reply.read()


def test_a_saved_mask_is_what_was_drawn(address: tuple[int, Path]) -> None:
    port, root = address
    key = json.loads(send(port, "GET", "/items")[1])[0]["key"]
    drawn = np.zeros((128, 128), np.uint8)
    drawn[10:20, 30:50], drawn[60:70] = 1, 255
    assert send(port, "POST", f"/mask/{key}", zlib.compress(drawn.tobytes()))[0] == 200
    stage, _, name = key.partition("-")
    stored = cv2.imread(str(root / "labels/soiling" / stage / f"{name}.png"), cv2.IMREAD_UNCHANGED)
    assert np.array_equal(stored, drawn)
    assert json.loads(send(port, "GET", "/items")[1])[0]["done"] is True


def test_bad_values_are_refused(address: tuple[int, Path]) -> None:
    port, _ = address
    key = json.loads(send(port, "GET", "/items")[1])[0]["key"]
    assert send(port, "POST", f"/mask/{key}", zlib.compress(bytes([7]) * 128 * 128))[0] == 400
    assert send(port, "POST", f"/mask/{key}", b"junk")[0] == 400


def test_other_websites_and_unknown_files_are_refused(address: tuple[int, Path]) -> None:
    port, _ = address
    assert send(port, "GET", "/items", Origin="https://example.org")[0] == 403
    assert send(port, "GET", "/items", Host="example.org")[0] == 403
    assert send(port, "GET", "/image/../../secret")[0] == 404


def test_finished_masks_become_a_test_set(
    address: tuple[int, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import collect

    port, root = address
    items = json.loads(send(port, "GET", "/items")[1])
    drawn = np.zeros((128, 128), np.uint8)
    drawn[60:100] = 1
    for item in items:
        send(port, "POST", f"/mask/{item['key']}", zlib.compress(drawn.tobytes()))
    monkeypatch.setattr(sys, "argv", ["collect.py", "--data", str(root)])
    collect.main()
    buildings, flight = (read_manifest(root / f"manifests/{name}.jsonl") for name in ("hand", "hand_drone"))
    assert len(buildings) == len([i for i in items if i["stage"] == "pilot"])
    assert {r.split for r in buildings} == {"val"}  # the drawn buildings have no test photos
    assert all(r.parts and r.soiling and (root / r.soiling).exists() for r in buildings)
    assert len(flight) == 8 and {r.split for r in flight} == {"test"}
    assert all(r.soiling and "labels/soiling/drone" in r.soiling for r in flight)
    assert "BFDD's own labels cover" in capsys.readouterr().out


def test_drone_photos_count_everywhere(address: tuple[int, Path]) -> None:
    port, _ = address
    key = next(i["key"] for i in json.loads(send(port, "GET", "/items")[1]) if i["stage"] == "drone")
    image = np.frombuffer(send(port, "GET", f"/parts/{key}")[1], np.uint8)
    assert np.unique(cv2.imdecode(image, cv2.IMREAD_UNCHANGED)).tolist() == [Part.WALL]


def test_agreement_leaves_out_unsure_pixels_and_other_parts() -> None:
    import collect

    first, second = np.zeros((10, 10), np.uint8), np.zeros((10, 10), np.uint8)
    parts = np.full((10, 10), Part.WALL, np.uint8)
    first[:4], second[2:6] = 1, 1
    assert collect.agreement(first, second, parts, ASSESSED_PARTS).tolist() == [20, 60]
    second[5], parts[0] = 255, Part.WINDOW
    assert collect.agreement(first, second, parts, ASSESSED_PARTS).tolist() == [20, 40]
