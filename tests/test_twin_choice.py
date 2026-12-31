import numpy as np
from test_board import logical_puzzle

from pazurushi import board as bd
from pazurushi import geometry, twin_choice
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


def test_a_whole_region_is_exchanged_with_an_unknown_twin_in_it() -> None:
    rows, cols, offset = 8, 8, 8
    frame = bd.Frame(rows, 2 * cols, frozenset())
    kinds = {
        f"{r}-{c}": ["tab", "blank"] * 2 if (r + c) % 2 else ["blank", "tab"] * 2
        for r in range(rows)
        for c in range(2 * cols)
    }
    twins = {f"{r}-{c}": {f"{r}-{(c + offset) % 16}": 0} for r in range(rows) for c in range(16)}
    for unknown in ("3-3", "3-11"):
        twins[unknown] = {}
    wrong = {(r, c) for r in range(2, 6) for c in range(1, 6)}
    board = bd.Board(frame, kinds, bd.PairTable([]))
    for r in range(rows):
        for c in range(16):
            source = (c + offset) % 16 if (r, c % offset) in wrong else c
            board.place((r, c), bd.Placement(f"{r}-{source}", 0))
    exchanges = twin_choice.possible(board, Twins(twins))
    more = twin_choice.alike(board, exchanges)
    assert [(e.first, e.second) for e in more] == [((3, 3), (3, 11))]
    new = twin_choice.choose(board, exchanges + more, cost)
    assert len(new) == 2 * len(wrong) and solved(board, new)


def test_run_along_the_border_is_exchanged_as_a_whole() -> None:
    frame = bd.Frame(1, 12, frozenset({0}))
    kinds = {f"0-{c}": ["flat", "tab", "tab", "blank"] for c in range(12)}
    twins = {f"0-{c}": {f"0-{(c + 6) % 12}": 0} for c in range(12)}
    board = bd.Board(frame, kinds, bd.PairTable([]))
    for c in range(12):
        board.place((0, c), bd.Placement(f"0-{(c + 6) % 12 if c % 6 in (2, 3, 4) else c}", 0))
    new = twin_choice.choose(board, twin_choice.possible(board, Twins(twins)), cost)
    assert len(new) == 6 and solved(board, new)


def test_supposed_twins_at_an_unusual_distance_are_found() -> None:
    def pair(offset, n):
        return twin_choice.Exchange(
            (0, n), (offset[0], n + offset[1]), bd.Placement("a", 0), bd.Placement("b", 0)
        )

    usual = [pair((0, 38), n) for n in range(9)]
    odd = pair((8, 0), 3)
    assert twin_choice.unusual([*usual, odd]) == [odd]
    assert twin_choice.unusual(usual) == []


def test_shape_costs_tell_a_slightly_smaller_tab_from_the_right_one(monkeypatch) -> None:
    def curve(piece, kind, height):
        x = np.arange(-50.0, 50.5, 1.0)
        points = np.column_stack([x, height * np.exp(-((x / 12) ** 2))])
        if kind == "blank":
            points = -points[::-1]
        return geometry.SideCurve(piece, 0, kind, 100.0, 0, points, np.zeros(1))

    curves = [curve("hole", "blank", 30.0), curve("right", "tab", 30.0), curve("small", "tab", 24)]
    # Cuts are never perfect.
    curves[1].points[:, 1] += 0.2 * np.sin(np.arange(101))
    monkeypatch.setattr(geometry, "side_curves", lambda *_: curves)
    right, small = ("right/0", "hole/0"), ("small/0", "hole/0")
    costs = twin_choice.shape_costs([], [], [right, small], [right])
    assert abs(costs[right] - 0.5) < 1e-6
    assert costs[small] > costs[right] + twin_choice.CLEAR


def test_badly_fitting_pieces_are_compared_with_each_other() -> None:
    frame, kinds, scores, truth = logical_puzzle(6, 7, seed=1)
    # Two cells whose pieces can change places by the kinds of their sides.
    facing = {c: [kinds[p.piece][p.side(d)] for d in range(4)] for c, p in truth.items()}
    a, b = next((c, k) for c in truth for k in truth if k[0] > c[0] + 1 and facing[c] == facing[k])
    board = bd.Board(frame, kinds, bd.PairTable(scores))
    for cell in truth:
        board.place(cell, truth[{a: b, b: a}.get(cell, cell)])
    exchanges = twin_choice.misplaced(board)
    assert {(e.first, e.second) for e in exchanges} == {(a, b)}
    true = {frozenset(s) for s in board_pairs(frame, kinds, scores, truth)}
    new = twin_choice.choose(board, exchanges, lambda s: 0.0 if frozenset(s) in true else 5.0)
    assert new == {a: truth[a], b: truth[b]}


def board_pairs(frame, kinds, scores, cells):
    board = bd.Board(frame, kinds, bd.PairTable(scores))
    for cell, p in cells.items():
        board.place(cell, p)
    return board.pairs()
