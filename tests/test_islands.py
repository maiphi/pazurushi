import numpy as np
from test_board import truth_prior
from test_loops import random_puzzle

from pazurushi import board as bd
from pazurushi import islands, loops
from pazurushi.calibrate import PairScore


def scored_puzzle(rows, cols, seed, strength=2.0):
    """Frame, kinds, scores with the evidence of the loops, and the true placements."""
    index, llr, tabs, blanks, _ = random_puzzle(rows, cols, seed, strength=strength)
    beliefs = loops.reinforce(llr, tabs, blanks, index.kinds)
    scores = [
        PairScore(index.key(int(t)), index.key(int(b)), 0, 0, 0, 0, v, probability=p)
        for t, b, v, p in zip(tabs, blanks, llr, beliefs.probability, strict=True)
    ]
    kinds = {
        p: [str(k) for k in index.kinds[4 * n : 4 * n + 4]] for n, p in enumerate(index.pieces)
    }
    # The generator turns every piece by this much.
    rng = np.random.default_rng(seed)
    rng.random((rows, cols)), rng.random((rows, cols))
    turn = rng.integers(0, 4, (rows, cols))
    truth = {
        (r, c): bd.Placement(f"{r}-{c}", int(turn[r, c])) for r in range(rows) for c in range(cols)
    }
    return bd.Frame(rows, cols), kinds, scores, truth


def wrong_cells(built, truth):
    return [c for c, p in built.placements.items() if truth[c] != p]


def test_islands_find_their_cells_with_the_reference() -> None:
    frame, kinds, scores, truth = scored_puzzle(14, 18, seed=1)
    board = bd.Board(frame, kinds, bd.PairTable(scores), prior=truth_prior(frame, truth))
    built = islands.build(board, scores)
    assert built.shift == (0, 0)
    assert len(built.placements) > 0.9 * len(truth)
    assert not wrong_cells(built, truth)


def test_border_corrects_a_reference_that_is_off_by_a_row() -> None:
    frame, kinds, scores, truth = scored_puzzle(14, 18, seed=2)

    # Border pieces cannot be located in a cropped picture.
    prior = truth_prior(frame, truth, keep=lambda c: 0 < c[0] < 12 and 0 < c[1] < 17)
    board = bd.Board(frame, kinds, bd.PairTable(scores), prior=prior.shifted(1, 0, frame))
    built = islands.build(board, scores)
    assert built.shift == (-1, 0)
    assert len(built.placements) > 0.9 * len(truth)
    assert not wrong_cells(built, truth)


def test_without_reference_the_straight_sides_fix_the_position() -> None:
    frame, kinds, scores, truth = scored_puzzle(12, 16, seed=3)
    built = islands.build(bd.Board(frame, kinds, bd.PairTable(scores)), scores)
    assert len(built.placements) > 0.9 * len(truth)
    wrong = wrong_cells(built, truth)
    # Up to turning the whole puzzle upside down.
    assert not wrong or len(wrong) == len(built.placements)


def test_nothing_is_placed_on_weak_evidence() -> None:
    frame, kinds, scores, truth = scored_puzzle(8, 8, seed=4, strength=0.1)
    built = islands.build(bd.Board(frame, kinds, bd.PairTable(scores)), scores)
    assert len(built.placements) < 0.1 * len(truth)


def test_contradicting_straight_sides_keep_islands_apart() -> None:
    kinds = {
        "a": ["flat", "tab", "tab", "tab"],
        "b": ["tab", "flat", "blank", "blank"],
    }
    # Side by side the straight side of b would point down, although a lies on the upper border.
    score = PairScore("a/1", "b/3", 0, 0, 0, 0, 50.0, probability=1.0)
    group = islands.Islands(kinds, [score], bd.Frame(4, 4))
    by = group.movement(1, 4 + 3)
    assert by == (0, 1, 0)
    assert group.allowed(0, 1, by)
    turned = {"a": kinds["a"], "b": ["tab", "blank", "flat", "blank"]}
    group = islands.Islands(turned, [score], bd.Frame(4, 4))
    assert not group.allowed(0, 1, by)
