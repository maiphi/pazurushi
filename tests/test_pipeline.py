"""The work of ``score`` and ``solve``, called directly instead of through the command line."""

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
