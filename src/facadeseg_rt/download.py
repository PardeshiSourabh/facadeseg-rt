"""Verified downloads. A file is only ever visible at its final path once its hash has matched."""

from __future__ import annotations

import hashlib
import logging
import shutil
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from facadeseg_rt.errors import WeightsError
from facadeseg_rt.registry import SourceFile

log = logging.getLogger(__name__)
_CHUNK = 1 << 20
# Some hosts refuse Python's default agent. This one says nothing about who is downloading.
_AGENT = {"User-Agent": "Mozilla/5.0 (compatible)"}


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _open(url: str, first: int | None = None, last: int | None = None):  # type: ignore[no-untyped-def]
    headers = dict(_AGENT)
    if first is not None:
        headers["Range"] = f"bytes={first}-{last}"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)


def _part(url: str, target: Path, first: int, last: int) -> None:
    want = last - first + 1
    for attempt in range(6):
        have = target.stat().st_size if target.exists() else 0
        if have == want:
            return
        try:
            with _open(url, first + have, last) as reply, target.open("ab") as out:
                shutil.copyfileobj(reply, out, _CHUNK)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            log.debug("part %s attempt %d: %s", target.name, attempt + 1, error)
    if target.stat().st_size != want:
        raise OSError(f"{url}: range {first}-{last} incomplete")


def _retrieve(url: str, target: Path, connections: int) -> None:
    size = 0
    if connections > 1:
        with _open(url, 0, 0) as reply:
            size = int(reply.headers.get("Content-Range", "/0").rpartition("/")[2] or 0)
    if size < 16 * _CHUNK:
        with _open(url) as reply, target.open("wb") as out:
            shutil.copyfileobj(reply, out, _CHUNK)
        return
    step = -(-size // connections)
    parts = [target.with_suffix(f".part{i}") for i in range(connections)]
    with ThreadPoolExecutor(connections) as pool:
        jobs = [
            pool.submit(_part, url, part, i * step, min(size, (i + 1) * step) - 1)
            for i, part in enumerate(parts)
        ]
        for job in jobs:
            job.result()
    with target.open("wb") as out:
        for part in parts:
            with part.open("rb") as handle:
                shutil.copyfileobj(handle, out, _CHUNK)
            part.unlink()


def fetch(source: SourceFile, root: Path, connections: int = 1) -> Path:
    """Return the file at ``root / source.path``, downloading it first if it is absent."""
    final = root / source.path
    if final.exists():
        if sha256_file(final) == source.sha256:
            return final
        raise WeightsError(f"{final} exists but its SHA-256 is wrong. Delete it and try again.")
    final.parent.mkdir(parents=True, exist_ok=True)
    temporary = final.with_name(final.name + ".download")
    log.info("downloading %s", source.url)
    try:
        _retrieve(source.url, temporary, connections)
        if source.member:
            with zipfile.ZipFile(temporary) as archive, archive.open(source.member) as inner:
                unpacked = final.with_name(final.name + ".member")
                with unpacked.open("wb") as out:
                    shutil.copyfileobj(inner, out, _CHUNK)
            unpacked.replace(temporary)
    except (OSError, KeyError, zipfile.BadZipFile) as error:
        temporary.unlink(missing_ok=True)
        raise WeightsError(f"Could not download {source.url}: {error}") from error
    found = sha256_file(temporary)
    if found != source.sha256:
        temporary.unlink()
        raise WeightsError(f"{source.url}: SHA-256 is {found}, expected {source.sha256}")
    temporary.replace(final)
    return final
