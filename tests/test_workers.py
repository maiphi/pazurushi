import os

from pazurushi import workers


def _state():
    return os.environ.get("OPENBLAS_NUM_THREADS")


def _report(state, job):
    return state


def test_processes_use_one_thread_each(monkeypatch) -> None:
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    assert set(workers.in_workers(_report, list(range(8)), _state, (), 2)) == {"1"}
    assert "OPENBLAS_NUM_THREADS" not in os.environ  # only for the processes
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "3")
    assert set(workers.in_workers(_report, list(range(8)), _state, (), 2)) == {"3"}
