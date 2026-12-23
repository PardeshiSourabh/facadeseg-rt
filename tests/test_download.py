import hashlib
import io
import threading
import zipfile
from collections.abc import Iterator
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from facadeseg_rt.download import fetch
from facadeseg_rt.errors import WeightsError
from facadeseg_rt.registry import SourceFile


@pytest.fixture
def served(tmp_path: Path) -> Iterator[tuple[Path, str]]:
    folder = tmp_path / "server"
    folder.mkdir()
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(folder)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield folder, f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_download_is_checked_and_cached(served: tuple[Path, str], tmp_path: Path) -> None:
    folder, url = served
    (folder / "a.bin").write_bytes(b"weights")
    source = SourceFile(f"{url}/a.bin", "x/a.bin", digest(b"weights"))
    assert fetch(source, tmp_path / "cache").read_bytes() == b"weights"
    (folder / "a.bin").unlink()
    assert fetch(source, tmp_path / "cache").read_bytes() == b"weights"


def test_wrong_hash_leaves_nothing_behind(served: tuple[Path, str], tmp_path: Path) -> None:
    folder, url = served
    (folder / "a.bin").write_bytes(b"tampered")
    with pytest.raises(WeightsError, match="expected"):
        fetch(SourceFile(f"{url}/a.bin", "a.bin", digest(b"weights")), tmp_path / "cache")
    assert not list((tmp_path / "cache").iterdir())


def test_damaged_cache_is_reported(served: tuple[Path, str], tmp_path: Path) -> None:
    (tmp_path / "a.bin").write_bytes(b"half")
    with pytest.raises(WeightsError, match="Delete it"):
        fetch(SourceFile(f"{served[1]}/a.bin", "a.bin", digest(b"whole")), tmp_path)


def test_member_of_a_wrapping_zip(served: tuple[Path, str], tmp_path: Path) -> None:
    folder, url = served
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("deep/real.bin", b"inside")
    (folder / "bundle.zip").write_bytes(buffer.getvalue())
    source = SourceFile(f"{url}/bundle.zip", "real.bin", digest(b"inside"), member="deep/real.bin")
    assert fetch(source, tmp_path / "cache").read_bytes() == b"inside"


def test_missing_file_is_a_clear_error(served: tuple[Path, str], tmp_path: Path) -> None:
    with pytest.raises(WeightsError, match="Could not download"):
        fetch(SourceFile(f"{served[1]}/none.bin", "none.bin", digest(b"")), tmp_path)
