"""Worker processes that are safe to start after OpenCV has been used."""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor


def worker_pool(workers: int) -> ProcessPoolExecutor:
    # A forked child inherits OpenCV's thread pool in a locked state and hangs, so workers start fresh.
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))
