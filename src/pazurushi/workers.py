"""Work distributed over processes, for steps that hold the interpreter lock."""

import multiprocessing
import os
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from itertools import repeat

import cv2

from pazurushi.puzzle import PuzzleError

_worker_state = None

BLAS_THREADS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")


def process_count() -> int:
    """How many processes to start at most; the environment variable PYTHON_CPU_COUNT lowers it."""
    return max(1, (os.process_cpu_count() or 1) - 2)


def _end_with_parent() -> None:
    multiprocessing.parent_process().join()
    os._exit(1)


def _start_process(initializer: Callable | None, args: tuple) -> None:
    # If the main process is killed, its workers would wait for the next job forever.
    threading.Thread(target=_end_with_parent, daemon=True).start()
    if initializer is not None:
        initializer(*args)


@contextmanager
def process_pool(
    count: int, initializer: Callable | None = None, args: tuple = ()
) -> Iterator[ProcessPoolExecutor]:
    """Processes that end with this one. ``PuzzleError`` if one of them is lost."""
    try:
        with ProcessPoolExecutor(
            count,
            # Not forked: OpenCV's threads may be running already.
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_start_process,
            initargs=(initializer, args),
        ) as pool:
            yield pool
    except BrokenProcessPool:
        raise PuzzleError(
            "a process ended unexpectedly, probably because there was not enough memory; with "
            "fewer processes less is needed, for example with PYTHON_CPU_COUNT=4 in the environment"
        ) from None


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
    workers = min(len(jobs), process_count())
    if workers <= 1 or len(jobs) < min_jobs:
        state = create(*args)
        return [function(state, job) for job in jobs]
    with _one_blas_thread(), process_pool(workers, _init_worker, (create, args)) as pool:
        chunksize = max(1, min(4, len(jobs) // (4 * workers)))
        return list(pool.map(_call_in_worker, repeat(function), jobs, chunksize=chunksize))
