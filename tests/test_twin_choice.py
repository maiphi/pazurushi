from test_board import logical_puzzle

from pazurushi import board as bd
from pazurushi import twin_choice
from pazurushi.twins import Twins


def twin_board(swap):
    """Every piece fits everywhere and has its twin three columns further. The pieces are named
    after their true cells; the twins of the cells in ``swap`` are exchanged."""
    frame = bd.Frame(4, 6, frozenset())
    kinds = {
        f"{r}-{c}": ["tab", "blank", "tab", "blank"] if (r + c) % 2 else ["blank", "tab"] * 2
        for r in range(4)
        for c in range(6)
    }
    # The pattern repeats after an even number of columns.
    twins = {f"{r}-{c}": {f"{r}-{(c + 4) % 8}": 0} for r in range(4) for c in (0, 1, 4, 5)}
    board = bd.Board(frame, kinds, bd.PairTable([]))
    for r in range(4):
        for c in range(6):
            other = {0: 4, 1: 5, 4: 0, 5: 1}.get(c, c)
            source = other if (r, min(c, other)) in swap else c
            board.place((r, c), bd.Placement(f"{r}-{source}", 0))
    return board, Twins(twins)


def cost(seam):
    """The colours fit if the pieces are true neighbours."""
    (r, c), (y, x) = (map(int, key.split("/")[0].split("-")) for key in seam)
    return 1.0 if abs(r - y) + abs(c - x) == 1 else 5.0


def solved(board, new):
    return all(p.piece == f"{r}-{c}" for (r, c), p in (board.cells | new).items())


def test_exchanged_twins_are_found_by_the_colour_step() -> None:
    board, twins = twin_board({(1, 1), (3, 0)})
    new = twin_choice.choose(board, twin_choice.possible(board, twins), cost)
    assert len(new) == 4 and solved(board, new)


def test_neighbours_are_exchanged_together() -> None:
    board, twins = twin_board({(1, 0), (1, 1)})
    new = twin_choice.choose(board, twin_choice.possible(board, twins), cost)
    assert len(new) == 4 and solved(board, new)


def test_right_twins_stay_and_unknown_costs_decide_nothing() -> None:
    board, twins = twin_board(set())
    assert twin_choice.choose(board, twin_choice.possible(board, twins), cost) == {}
    board, twins = twin_board({(1, 1)})
    exchanges = twin_choice.possible(board, twins)
    assert twin_choice.choose(board, exchanges, lambda seam: None) == {}


def test_plain_twins_are_not_compared() -> None:
    board, twins = twin_board(set())
    exchanges = twin_choice.possible(board, twins, frozenset({"0-0", "0-4", "0-1"}))
    assert ((0, 0), (0, 4)) not in [(e.first, e.second) for e in exchanges]
    assert ((0, 1), (0, 5)) in [(e.first, e.second) for e in exchanges]


def test_every_seam_that_can_occur_is_measured() -> None:
    board, twins = twin_board({(1, 1)})
    exchanges = twin_choice.possible(board, twins)
    needed = set(twin_choice.seams_needed(board, exchanges))

    def measured(seam):
        assert seam in needed
        return cost(seam)

    twin_choice.choose(board, exchanges, measured)


def test_turned_twins_keep_their_outline() -> None:
    frame, kinds, _, truth = logical_puzzle(4, 5, seed=3)
    a, b = (1, 1), (2, 3)
    p = truth[a]
    # A copy of p whose sides are numbered from another corner: side i of p is side i + 1.
    kinds = kinds | {truth[b].piece: [kinds[p.piece][(i - 1) % 4] for i in range(4)]}
    board = bd.Board(frame, kinds, bd.PairTable([]))
    board.place(a, p)
    board.place(b, bd.Placement(truth[b].piece, 2))
    twins = Twins({p.piece: {truth[b].piece: 1}, truth[b].piece: {p.piece: 3}})
    (e,) = twin_choice.possible(board, twins)
    for cell, new in ((e.first, e.on_first), (e.second, e.on_second)):
        old = board.cells[cell]
        for d in range(4):
            assert kinds[old.piece][old.side(d)] == kinds[new.piece][new.side(d)]
