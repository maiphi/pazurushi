"""Work distributed over processes, for steps that hold the interpreter lock."""

import multiprocessing
import os
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from itertools import repeat

import cv2

_worker_state = None

BLAS_THREADS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")


def _init_worker(create, args: tuple) -> None:
    global _worker_state
    # The processes already use all cores.
    cv2.setNumThreads(1)
    _worker_state = create(*args)


def _call_in_worker(function, job):
    return function(_worker_state, job)


@contextmanager
def _one_blas_thread() -> Iterator[None]:
    """For processes started inside: they already use all cores. NumPy reads this when it is
    imported, which is too early for ``_init_worker``. Values set by the user stay."""
    added = [name for name in BLAS_THREADS if name not in os.environ]
    os.environ.update(dict.fromkeys(added, "1"))
    try:
        yield
    finally:
        for name in added:
            del os.environ[name]


def in_workers(function, jobs: list, create, args: tuple, min_jobs: int) -> list:
    """``function(state, job)`` for all jobs, in worker processes from ``min_jobs`` jobs on. The
    state ``create(*args)``, e.g. prepared images, is made once per process."""
    workers = min(len(jobs), max(1, (os.cpu_count() or 1) - 2))
    if workers <= 1 or len(jobs) < min_jobs:
        state = create(*args)
        return [function(state, job) for job in jobs]
    # Not forked: OpenCV's threads may be running already.
    with (
        _one_blas_thread(),
        ProcessPoolExecutor(
            workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(create, args),
        ) as pool,
    ):
        chunksize = max(1, min(4, len(jobs) // (4 * workers)))
        return list(pool.map(_call_in_worker, repeat(function), jobs, chunksize=chunksize))
