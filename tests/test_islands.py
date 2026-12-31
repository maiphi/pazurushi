import numpy as np
import pytest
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


@pytest.mark.parametrize("shift", [(2, 0), (0, -2), (5, 0), (-4, 3)])
def test_border_corrects_a_reference_that_is_off_by_many_rows(shift) -> None:
    frame, kinds, scores, truth = scored_puzzle(14, 18, seed=2)
    prior = truth_prior(frame, truth).shifted(*shift, frame)
    board = bd.Board(frame, kinds, bd.PairTable(scores), prior=prior)
    built = islands.build(board, scores)
    assert built.shift == (-shift[0], -shift[1])
    assert len(built.placements) > 0.9 * len(truth)
    assert not wrong_cells(built, truth)


def test_positions_near_the_reference_are_tried_without_a_border(monkeypatch) -> None:
    frame, kinds, scores, truth = scored_puzzle(14, 18, seed=2)
    # As in a section of a larger puzzle, whose straight sides fix nothing.
    monkeypatch.setattr(islands.Islands, "_position_by_border", lambda *_: None)
    prior = truth_prior(frame, truth).shifted(2, -2, frame)
    built = islands.build(bd.Board(frame, kinds, bd.PairTable(scores), prior=prior), scores)
    assert built.shift == (-2, 2)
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


def test_island_docks_along_a_coast_with_unlisted_seams() -> None:
    frame, kinds, scores, truth = scored_puzzle(10, 12, seed=5)
    index = loops.SideIndex(kinds)
    # The seams between columns 6 and 7: only every other one is among the candidates.
    coast = {
        frozenset((f"{r}-5/{truth[r, 5].side(1)}", f"{r}-6/{truth[r, 6].side(3)}")): r
        for r in range(10)
    }
    kept = [s for s in scores if coast.get(frozenset((s.tab, s.blank)), 1) % 2]
    group = islands.Islands(kinds, kept, frame)

    def gather(cells, by=(0, 0, 0)):
        numbers = [index.number[truth[c].piece] for c in cells]
        first = numbers[0]
        group.pose[first] = islands.moved((*cells[0], truth[cells[0]].rotation), by)
        group.cells[first] = {group.pose[first][:2]: first}
        for n, c in zip(numbers[1:], cells[1:], strict=True):
            group.pose[n] = (*c, truth[c].rotation)
            group.join(first, n, by)
        return first

    left = gather([(r, c) for r in range(10) for c in range(6)])
    right = gather([(r, c) for r in range(1, 9) for c in range(6, 11)], by=(3, 4, 1))
    group.anchor = left
    assert group.dock(8) == 1
    assert group.anchor == left and right not in group.members
    assert not [c for c, p in group.placements().items() if truth[c] != p]
