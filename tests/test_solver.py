import numpy as np
from test_board import logical_puzzle

from puzzled import board as bd
from puzzled import solver
from puzzled.calibrate import PairScore


def truth_board(frame, kinds, scores, truth):
    b = bd.Board(frame, kinds, bd.PairTable(scores))
    for cell, p in truth.items():
        b.place(cell, p)
    return b


def test_greedy_solves_clean_puzzle() -> None:
    frame, kinds, scores, truth = logical_puzzle(4, 5, seed=3)
    board = bd.Board(frame, kinds, bd.PairTable(scores))
    result = solver.solve_greedy(board)
    ev = solver.evaluate(result, truth_board(frame, kinds, scores, truth))
    assert ev.placed == 20 and not result.unfilled
    assert ev.true_seams == ev.seams == ev.truth_seams == 31
    assert ev.cells == 20  # up to turning the whole board
    assert ev.first_error is None
    assert (ev.confidence > 0.99).all()


def test_noisy_scores_lower_confidence_and_are_evaluated() -> None:
    frame, kinds, scores, truth = logical_puzzle(4, 5, seed=4)
    rng = np.random.default_rng(0)
    noisy = [PairScore(s.tab, s.blank, 0, 0, 0, 0, s.llr + rng.normal(0, 4.0)) for s in scores]
    board = bd.Board(frame, kinds, bd.PairTable(noisy))
    result = solver.solve_greedy(board)
    ev = solver.evaluate(result, truth_board(frame, kinds, noisy, truth))
    assert ev.placed == len(result.steps) == len(ev.confidence) + 1
    assert ev.true_seams <= ev.seams
    assert ((ev.confidence >= 0) & (ev.confidence <= 1)).all()
    # Wrong placements are not more confident on average than right ones.
    if 0 < ev.correct.sum() < len(ev.correct):
        assert ev.confidence[ev.correct > 0].mean() >= ev.confidence[ev.correct == 0].mean()


def test_save_writes_every_placement(tmp_path) -> None:
    from puzzled.puzzle import Puzzle

    frame, kinds, scores, truth = logical_puzzle(3, 3, seed=5)
    result = solver.solve_greedy(bd.Board(frame, kinds, bd.PairTable(scores)))
    pz = Puzzle(root=tmp_path, name="t", piece_count=9, dpi=100.0, scans=())
    solver.save(pz, result, "truth")
    import json

    doc = json.loads((tmp_path / "work" / solver.SOLUTION_FILE).read_text())
    assert len(doc["placements"]) == 9
    assert {tuple(p["cell"]) for p in doc["placements"]} == set(frame.cells())
