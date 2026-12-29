"""Local page for drawing soiling masks. Run: python tools/label_soiling/server.py

Serves only on this machine. Masks are saved after every stroke to data/labels/soiling.
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import zlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import cv2
import numpy as np

from facadeseg_rt.data.manifest import Record, read_manifest
from facadeseg_rt.paths import DATA
from facadeseg_rt.taxonomy import Part

SEED = 7
PILOT, REPEAT, DRONE, TEST = 20, 5, 20, 100
VALUES = {0, 1, 255}


def choose(records: list[Record], flight: list[Record]) -> list[tuple[str, Record]]:
    """One photo per building, plus close-up photos spread evenly over the drone flight kept for testing.

    The pilot comes from validation data, the rest from test data.
    """
    rng = random.Random(SEED)

    def pick(split: str, count: int) -> list[Record]:
        by_building: dict[str, list[Record]] = {}
        for r in records:
            if r.split == split:
                by_building.setdefault(r.group, []).append(r)
        singles = [rng.choice(group) for _, group in sorted(by_building.items())]
        return rng.sample(singles, min(count, len(singles)))

    pilot = pick("val", PILOT)
    repeat = rng.sample(pilot[: PILOT - REPEAT], min(REPEAT, max(0, len(pilot) - REPEAT)))
    held_out = sorted((r for r in flight if r.split == "test"), key=lambda r: r.id)
    spread = np.linspace(0, len(held_out) - 1, min(DRONE, len(held_out))).round().astype(int)
    stages = {
        "pilot": pilot,
        "repeat": repeat,
        "drone": [held_out[i] for i in spread],
        "test": pick("test", TEST),
    }
    return [(stage, r) for stage, chosen in stages.items() for r in chosen]


class Store:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.folder = root / "labels" / "soiling"
        self.lock = threading.Lock()
        flight = root / "manifests" / "bfdd.jsonl"
        chosen = choose(
            read_manifest(root / "manifests" / "hznu.jsonl"), read_manifest(flight) if flight.exists() else []
        )
        self.items = {f"{stage}-{r.id.rpartition('/')[2]}": (stage, r) for stage, r in chosen}
        self.log = self.folder / "progress.json"
        self.progress = json.loads(self.log.read_text()) if self.log.exists() else {}

    def listing(self) -> list[dict[str, object]]:
        return [
            {
                "key": key,
                "stage": stage,
                "width": r.width,
                "height": r.height,
                "seconds": self.progress.get(key, {}).get("seconds", 0),
                "done": self.progress.get(key, {}).get("done", False),
            }
            for key, (stage, r) in self.items.items()
        ]

    def mask_path(self, key: str) -> Path:
        stage, record = self.items[key]
        return self.folder / stage / f"{record.id.rpartition('/')[2]}.png"

    def save(self, key: str, body: bytes, seconds: float, done: bool) -> None:
        _, record = self.items[key]
        mask = np.frombuffer(zlib.decompress(body), np.uint8).reshape(record.height, record.width)
        if not set(np.unique(mask).tolist()) <= VALUES:
            raise ValueError("unexpected label value")
        ok, data = cv2.imencode(".png", mask)
        if not ok:
            raise ValueError("could not encode the mask")
        with self.lock:
            path = self.mask_path(key)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_bytes(data.tobytes())
            temporary.replace(path)
            self.progress[key] = {"seconds": round(seconds), "done": done}
            temporary = self.log.with_suffix(".tmp")
            temporary.write_text(json.dumps(self.progress, indent=1))
            temporary.replace(self.log)


class Handler(BaseHTTPRequestHandler):
    store: Store
    page: Path

    def log_message(self, *_: object) -> None:
        pass

    def _reply(self, data: bytes, kind: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _local(self) -> bool:
        """Refuse requests that another website makes through the browser."""
        host = (self.headers.get("Host") or "").rpartition(":")[0]
        origin = self.headers.get("Origin")
        return host in {"127.0.0.1", "localhost"} and origin in {None, f"http://{self.headers['Host']}"}

    def do_GET(self) -> None:
        name, _, key = unquote(self.path).lstrip("/").partition("/")
        store = self.store
        if not self._local():
            self._reply(b"", "text/plain", HTTPStatus.FORBIDDEN)
        elif not name:
            self._reply(self.page.read_bytes(), "text/html; charset=utf-8")
        elif name == "items":
            self._reply(json.dumps(store.listing()).encode(), "application/json")
        elif key in store.items and name in {"image", "parts"}:
            record = store.items[key][1]
            if name == "image":
                self._reply((store.root / record.image).read_bytes(), "image/jpeg")
            elif record.parts:
                self._reply((store.root / record.parts).read_bytes(), "image/png")
            else:
                everything = np.full((record.height, record.width), Part.WALL, np.uint8)
                self._reply(cv2.imencode(".png", everything)[1].tobytes(), "image/png")
        elif key in store.items and name == "mask":
            path = store.mask_path(key)
            self._reply(path.read_bytes() if path.exists() else b"", "image/png")
        else:
            self._reply(b"", "text/plain", HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        name, _, key = unquote(self.path).lstrip("/").partition("/")
        if not self._local() or name != "mask" or key not in self.store.items:
            self._reply(b"", "text/plain", HTTPStatus.FORBIDDEN)
            return
        body = self.rfile.read(int(self.headers["Content-Length"]))
        try:
            self.store.save(key, body, float(self.headers["X-Seconds"]), self.headers["X-Done"] == "1")
        except (ValueError, zlib.error) as error:
            self._reply(str(error).encode(), "text/plain", HTTPStatus.BAD_REQUEST)
            return
        self._reply(b"saved", "text/plain")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--port", type=int, default=8795)
    args = parser.parse_args()
    Handler.store = Store(args.data)
    Handler.page = Path(__file__).with_name("page.html")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Open http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
