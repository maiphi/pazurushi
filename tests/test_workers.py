import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from pazurushi import workers
from pazurushi.puzzle import PuzzleError


@pytest.fixture
def two_processes(monkeypatch) -> None:
    """Also on a machine with so few processors that the jobs would run in the main process."""
    monkeypatch.setattr(workers, "process_count", lambda: 2)


def _state():
    return os.environ.get("OPENBLAS_NUM_THREADS")


def _report(state, job):
    return state


def test_processes_use_one_thread_each(two_processes, monkeypatch) -> None:
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    assert set(workers.in_workers(_report, list(range(8)), _state, (), 2)) == {"1"}
    assert "OPENBLAS_NUM_THREADS" not in os.environ  # only for the processes
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "3")
    assert set(workers.in_workers(_report, list(range(8)), _state, (), 2)) == {"3"}


def _die(state, job):
    os._exit(1)


def test_a_lost_process_is_reported(two_processes) -> None:
    with pytest.raises(PuzzleError, match="memory.*PYTHON_CPU_COUNT"):
        workers.in_workers(_die, [1, 2, 3], _state, (), 2)


def test_only_usable_processors_count(monkeypatch) -> None:
    monkeypatch.setattr(os, "process_cpu_count", lambda: 6)
    assert workers.process_count() == 4
    monkeypatch.setattr(os, "process_cpu_count", lambda: 1)
    assert workers.process_count() == 1


def _wait(folder, job):
    (folder / str(os.getpid())).touch()
    time.sleep(1)


def wait_in_workers(folder: str) -> None:
    workers.in_workers(_wait, list(range(1000)), Path, (folder,), 2)


def _runs(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.skipif(sys.platform == "win32", reason="needs signals")
def test_no_process_outlives_the_main_one(tmp_path) -> None:
    code = f"import test_workers; test_workers.wait_in_workers({str(tmp_path)!r})"
    env = os.environ | {"PYTHONPATH": str(Path(__file__).parent), "PYTHON_CPU_COUNT": "4"}
    main = subprocess.Popen([sys.executable, "-c", code], env=env)
    end = time.monotonic() + 30
    while len(list(tmp_path.iterdir())) < 2 and time.monotonic() < end:
        time.sleep(0.05)
    pids = [int(p.name) for p in tmp_path.iterdir()]
    main.send_signal(signal.SIGKILL)
    main.wait()
    assert len(pids) == 2
    end = time.monotonic() + 10
    while any(map(_runs, pids)) and time.monotonic() < end:
        time.sleep(0.05)
    left = [pid for pid in pids if _runs(pid)]
    for pid in left:
        os.kill(pid, signal.SIGKILL)
    assert not left
