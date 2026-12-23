"""Work distributed over processes, for steps that hold the interpreter lock."""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import cv2

_worker_state = None


def _init_worker(create, args: tuple) -> None:
    global _worker_state
    # The processes already use all cores.
    cv2.setNumThreads(1)
    _worker_state = create(*args)


def _call_in_worker(function, job):
    return function(_worker_state, job)


def in_workers(function, jobs: list, create, args: tuple, min_jobs: int) -> list:
    """``function(state, job)`` for all jobs, in worker processes from ``min_jobs`` jobs on. The
    state ``create(*args)``, e.g. prepared images, is made once per process."""
    workers = min(len(jobs), max(1, (os.cpu_count() or 1) - 2))
    if workers <= 1 or len(jobs) < min_jobs:
        state = create(*args)
        return [function(state, job) for job in jobs]
    # Not forked: OpenCV's threads may be running already.
    with ProcessPoolExecutor(
        workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_worker,
        initargs=(create, args),
    ) as pool:
        chunksize = max(1, min(4, len(jobs) // (4 * workers)))
        return list(pool.map(_call_in_worker, repeat(function), jobs, chunksize=chunksize))
