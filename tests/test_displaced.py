from test_board import logical_puzzle

from pazurushi import board as bd
from pazurushi import displaced


def displaced_block():
    """A solution in which a block of 3 x 3 pieces lies two rows too low, in place of others."""
    frame, kinds, scores, truth = logical_puzzle(9, 8, seed=5)
    # Any sides may lie next to each other here, only the LLR counts.
    b = bd.Board(frame, kinds, bd.PairTable(scores))
    block = {(r, c) for r in range(2, 5) for c in range(3, 6)}
    lower = {(r + 2, c): truth[r, c] for r, c in block}
    for cell, p in truth.items():
        if cell not in block and cell not in lower:
            b.place(cell, p)
    for cell, p in lower.items():
        b.place(cell, p)
    return b, truth, block, set(lower)


def test_displaced_block_is_moved_back() -> None:
    board, truth, block, lower = displaced_block()
    best = displaced.moves(board, lower)[0]
    assert best.placements == {c: truth[c] for c in block}
    assert best.left == lower - block
    assert best.gain > 0


def test_right_solution_needs_no_moves() -> None:
    frame, kinds, scores, truth = logical_puzzle(6, 7, seed=5)
    board = bd.Board(frame, kinds, bd.PairTable(scores))
    for cell, p in truth.items():
        board.place(cell, p)
    assert displaced.moves(board, set(truth)) == []


def test_locked_and_excluded_placements_are_respected() -> None:
    board, truth, block, lower = displaced_block()
    wanted = {c: truth[c] for c in block}
    locked = displaced.moves(board, lower, locked={(6, 4)})
    assert wanted not in [m.placements for m in locked]
    excluded = displaced.moves(board, lower, excluded={((2, 4), truth[2, 4])})
    assert wanted not in [m.placements for m in excluded]
