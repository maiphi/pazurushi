"""The work of ``score`` and ``solve``, called directly instead of through the command line."""

from dataclasses import replace

import numpy as np
import pytest
import synth

from pazurushi import pipeline, puzzle, solver
from pazurushi.cli import main


def test_score_and_solve_return_their_results(tmp_path) -> None:
    synth.puzzle_dir(tmp_path)
    for command in ("segment", "sides", "groundtruth", "match"):
        assert main([command, str(tmp_path)]) == 0
    pz = puzzle.load(tmp_path)
    said: list[str] = []
    scored = pipeline.score(pz, pipeline.ScoreOptions(truth=True), said.append)
    assert scored.is_true is not None and scored.is_true.sum() == len(scored.truth)
    assert len(scored.llr) == len(scored.scores) == len(scored.x)
    solved = pipeline.solve(pz, say=said.append)
    assert len(solved.result.board.cells) == 6 and not solved.result.unfilled
    assert solver.load(pz).frame == solved.board.frame
    assert any(line.startswith("colour") for line in said)


def test_the_steps_are_silent_without_a_listener(tmp_path, capsys) -> None:
    synth.puzzle_dir(tmp_path)
    for command in ("segment", "sides", "groundtruth", "match"):
        assert main([command, str(tmp_path)]) == 0
    capsys.readouterr()
    pz = puzzle.load(tmp_path)
    pipeline.score(pz, pipeline.ScoreOptions(truth=True))
    pipeline.solve(pz)
    assert capsys.readouterr().out == ""


@pytest.fixture(scope="module")
def scored(tmp_path_factory) -> puzzle.Puzzle:
    root = tmp_path_factory.mktemp("scored")
    synth.puzzle_dir(root)
    for command in (["segment"], ["sides"], ["groundtruth"], ["match"], ["score", "--truth"]):
        assert main([*command, str(root)]) == 0
    return puzzle.load(root)


def said_by_solve(pz, **options) -> tuple[pipeline.Solved, set[str]]:
    said: list[str] = []
    solved = pipeline.solve(pz, pipeline.SolveOptions(**options), said.append)
    return solved, {line.split()[0] for line in said}


def test_islands_can_be_switched_off(scored) -> None:
    solved, said = said_by_solve(scored)
    assert solved.islands is not None and "islands" in said
    assert solved.result.method.startswith("islands")
    off = replace(scored, solve=replace(scored.solve, islands=False))
    for pz, options in ((off, {}), (scored, {"islands": False})):
        solved, said = said_by_solve(pz, **options)
        assert solved.islands is None and "islands" not in said
        assert not solved.result.method.startswith("islands")


def test_too_few_pieces_on_islands_start_over(scored, monkeypatch) -> None:
    nothing = pipeline.islands.Built({}, (0, 0))
    monkeypatch.setattr(pipeline.islands, "build", lambda *_, **__: nothing)
    solved, _ = said_by_solve(scored)
    assert not solved.result.method.startswith("islands")
    assert len(solved.result.board.cells) == 6


def test_moving_blocks_can_be_switched_off(scored) -> None:
    solved, said = said_by_solve(scored)
    assert solved.params.block_tries > 0 and "blocks" in said
    solved, said = said_by_solve(replace(scored, solve=replace(scored.solve, blocks=False)))
    assert solved.params.block_tries == 0 and "blocks" not in said


def test_twins_can_be_switched_off(scored, monkeypatch) -> None:
    called = []
    monkeypatch.setattr(pipeline, "settle_twins", lambda *a: called.append(1) or a[2])
    said_by_solve(scored)
    assert called
    called.clear()
    said_by_solve(replace(scored, solve=replace(scored.solve, twins=False)))
    assert not called


def test_score_compares_the_straight_borders_unless_switched_off(scored, monkeypatch) -> None:
    measured = []
    measure = pipeline.border.measure

    def spy(*args):
        measured.append(measure(*args))
        return measured[-1]

    monkeypatch.setattr(pipeline.border, "measure", spy)
    pipeline.score(scored, pipeline.ScoreOptions(truth=True))
    assert len(measured) == 1 and np.isfinite(measured[0]).any()
    off = replace(scored, matching=replace(scored.matching, border=False))
    pipeline.score(off, pipeline.ScoreOptions(truth=True))
    assert len(measured) == 1
