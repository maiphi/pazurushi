import math

import numpy as np
import pytest

from pazurushi import board as bd
from pazurushi import sides as sm
from pazurushi.calibrate import PairScore


def logical_puzzle(rows, cols, seed=0, true_llr=5.0, wrong_llr=-3.0, border=bd.ALL_EDGES):
    """Side kinds of a rows x cols puzzle with random tab/blank per joint and random piece
    rotations, plus pair scores (true pairs true_llr, all other compatible pairs wrong_llr).
    Returns (frame, kinds, scores, truth placements)."""
    rng = np.random.default_rng(seed)
    frame = bd.Frame(rows, cols, border)
    # Kind of the side facing direction d in each cell, before rotating the pieces.
    facing: dict[tuple, str] = {}
    for cell in frame.cells():
        for d in bd.STEP:
            n = bd.neighbour(cell, d)
            if not frame.contains(n):
                facing[cell, d] = sm.FLAT if d in border else sm.TAB
            elif (cell, d) not in facing:
                k = sm.TAB if rng.random() < 0.5 else sm.BLANK
                facing[cell, d] = k
                facing[n, (d + 2) % 4] = sm.BLANK if k == sm.TAB else sm.TAB
    kinds, truth, true_pairs = {}, {}, set()
    for cell in frame.cells():
        pid = f"p{cell[0]}{cell[1]}"
        rot = int(rng.integers(4))
        p = bd.Placement(pid, rot)
        truth[cell] = p
        kinds[pid] = [facing[cell, (rot + i) % 4] for i in range(4)]
    for cell, p in truth.items():
        for d in (bd.RIGHT, bd.BOTTOM):
            n = bd.neighbour(cell, d)
            if frame.contains(n):
                q = truth[n]
                a, b = f"{p.piece}/{p.side(d)}", f"{q.piece}/{q.side((d + 2) % 4)}"
                if kinds[p.piece][p.side(d)] == sm.BLANK:
                    a, b = b, a
                true_pairs.add((a, b))
    keys = [(f"{pid}/{i}", k) for pid, ks in kinds.items() for i, k in enumerate(ks)]
    tabs = [key for key, k in keys if k == sm.TAB]
    blanks = [key for key, k in keys if k == sm.BLANK]
    scores = [
        PairScore(t, b, 0.0, 0.0, 0.0, 0, true_llr if (t, b) in true_pairs else wrong_llr)
        for t in tabs
        for b in blanks
        if t.split("/")[0] != b.split("/")[0]
    ]
    return frame, kinds, scores, truth


def make_board(frame, kinds, scores):
    b = bd.Board(frame, kinds, bd.PairTable(scores))
    return b


def test_truth_layout_is_valid_and_scores_every_seam() -> None:
    frame, kinds, scores, truth = logical_puzzle(3, 4)
    board = make_board(frame, kinds, scores)
    for cell, p in truth.items():
        assert board.placement_llr(cell, p) > -math.inf
        board.place(cell, p)
    seams = 3 * 3 + 2 * 4
    assert board.total_llr() == pytest.approx(5.0 * seams)
    # Turning the whole board keeps every seam and border constraint.
    turned = board.rotated()
    assert (turned.frame.rows, turned.frame.cols) == (4, 3)
    assert turned.total_llr() == pytest.approx(board.total_llr())


def test_side_kind_violations() -> None:
    frame, kinds, scores, truth = logical_puzzle(3, 3, seed=1)
    board = make_board(frame, kinds, scores)
    corner = truth[0, 0]
    # A corner piece fits its corner in exactly one rotation and nowhere inside.
    fits = [r for r in range(4) if board.edge_llr((0, 0), bd.Placement(corner.piece, r)) == 0]
    assert fits == [corner.rotation]
    assert board.edge_llr((1, 1), corner) == -math.inf
    # The interior piece cannot go to the border.
    centre = truth[1, 1]
    assert all(board.edge_llr((0, 1), bd.Placement(centre.piece, r)) < 0 for r in range(4))
    # Tab against tab: the true neighbour turned by 180 degrees.
    board.place((1, 1), centre)
    right = truth[1, 2]
    wrong = bd.Placement(right.piece, (right.rotation + 2) % 4)
    assert board.seam_llr(centre, bd.RIGHT, wrong) == -math.inf


def test_open_edges_need_non_flat_sides() -> None:
    border = frozenset({bd.TOP, bd.LEFT})
    frame, kinds, scores, truth = logical_puzzle(3, 3, seed=2, border=border)
    board = make_board(frame, kinds, scores)
    for cell, p in truth.items():
        board.place(cell, p)
    assert board.total_llr() == pytest.approx(5.0 * 12)
    # The piece at the bottom right corner has no flat side.
    assert sm.FLAT not in kinds[truth[2, 2].piece]


def test_unknown_pairs_get_floor_below_stored_candidates() -> None:
    scores = [PairScore("a/0", "b/0", 0, 0, 0, 0, 2.0), PairScore("a/0", "c/0", 0, 0, 0, 0, -4.0)]
    table = bd.PairTable(scores, floor_margin=1.0)
    assert table.get("a/0", "b/0") == 2.0
    assert table.get("a/0", "d/0") == -5.0
    assert table.get("x/0", "b/0") == 1.0


def test_place_and_frontier() -> None:
    frame, kinds, scores, truth = logical_puzzle(3, 3)
    board = make_board(frame, kinds, scores)
    board.place((0, 0), truth[0, 0])
    assert board.frontier() == [(0, 1), (1, 0)]
    with pytest.raises(ValueError):
        board.place((0, 1), truth[0, 0])
    with pytest.raises(ValueError):
        board.place((0, 0), truth[0, 1])
    assert board.remove((0, 0)) == truth[0, 0]
    assert len(board.free_pieces()) == 9


def test_grid_shapes() -> None:
    assert bd.grid_shapes(150, 46) == [(10, 15), (6, 25), (5, 30), (3, 50), (2, 75)]
    assert bd.grid_shapes(24, 16)[0] == (4, 6)
    # Square and near-square candidates for a miscounted border.
    assert bd.grid_shapes(1000, 127)[0] == (25, 40)


def truth_prior(frame, truth, reliability=0.99, keep=None):
    located = {
        p.piece: bd.PiecePrior(cell, p.rotation, reliability)
        for cell, p in truth.items()
        if keep is None or keep(cell)
    }
    return bd.Prior(frame.rows * frame.cols, located)


def with_fits(prior, frame, pieces, seed=0):
    """The prior with random LLR for every cell and rotation of ``pieces``."""
    rng = np.random.default_rng(seed)
    llr = rng.normal(-1.0, 1.5, (len(pieces), frame.rows, frame.cols, 4)).astype(np.float16)
    fits = bd.CellFits({pid: i for i, pid in enumerate(pieces)}, llr)
    return bd.Prior(prior.cells, prior.located, fits)


def test_fits_replace_the_single_cell() -> None:
    frame, kinds, scores, truth = logical_puzzle(3, 4)
    a, b = truth[(0, 0)], truth[(1, 1)]
    plain = truth_prior(frame, truth, 0.9, keep=lambda c: c != (0, 0))
    prior = with_fits(plain, frame, [a.piece, b.piece])
    for cell in frame.cells():
        for r in range(4):
            # Located or not: the value of exactly this cell and rotation.
            assert prior.llr(cell, bd.Placement(a.piece, r)) == prior.fits.llr[(0, *cell, r)]
            assert prior.llr(cell, bd.Placement(b.piece, r)) == prior.fits.llr[(1, *cell, r)]
        other = truth[(2, 2)]
        assert prior.llr(cell, other) == plain.llr(cell, other)
    # Islands may still start at the best cell.
    assert prior.at[(1, 1)] == [b.piece]


def test_fits_move_with_the_board() -> None:
    frame, kinds, scores, truth = logical_puzzle(3, 4)
    pieces = [p.piece for p in truth.values()][:5]
    prior = with_fits(truth_prior(frame, truth), frame, pieces)
    turned = prior.rotated(frame.rows)
    larger = bd.Frame(7, 9, frozenset())
    moved = prior.shifted(2, 3, larger)
    change = math.log(63 / 12)
    for r, c in frame.cells():
        for pid in pieces:
            for k in range(4):
                here = prior.llr((r, c), bd.Placement(pid, k))
                assert turned.llr((c, 2 - r), bd.Placement(pid, (k + 1) % 4)) == here
                assert moved.llr((r + 2, c + 3), bd.Placement(pid, k)) == pytest.approx(
                    here + change, abs=0.01
                )
    # Cells the reference was not compared with are unlikely, but not impossible.
    assert -5 < moved.llr((0, 0), bd.Placement(pieces[0], 0)) - change < -3
    # Back again, and partly beyond the edge.
    back = moved.shifted(-2, -3, frame)
    assert back.fits.llr == pytest.approx(prior.fits.llr, abs=0.02)
    cut = prior.shifted(-1, 0, frame)
    assert cut.fits.llr[:, :2] == pytest.approx(prior.fits.llr[:, 1:])


def test_prior_llr_values() -> None:
    frame, kinds, scores, truth = logical_puzzle(3, 4)
    inner = truth_prior(frame, truth, 0.99, keep=lambda c: c != (0, 0) and c != (1, 1))
    n = 12
    (cell, p) = next((c, q) for c, q in truth.items() if c == (0, 1))
    assert inner.llr(cell, p) == pytest.approx(math.log(0.99 * 4 * n))
    assert inner.llr(cell, bd.Placement(p.piece, (p.rotation + 1) % 4)) == pytest.approx(
        math.log(0.01 * 4 * n / (4 * n - 1))
    )
    # Unlocated pieces: likely at the two unclaimed cells, unlikely at claimed ones.
    lost = truth[(0, 0)].piece
    assert inner.llr((1, 1), bd.Placement(lost, 0)) == pytest.approx(math.log(n / 2.1))
    assert inner.llr((0, 1), bd.Placement(lost, 0)) == pytest.approx(math.log(0.01 * n / 2.1))
    # Two claims leave less room than one, a weak claim more than a strong one.
    claims = {"x": (0, 0, 0.9), "y": (0, 0, 0.5), "z": (0, 1, 0.2)}
    mixed = bd.Prior(4, {q: bd.PiecePrior((r, c), 0, rel) for q, (r, c, rel) in claims.items()})
    weights = [math.exp(mixed.unlocated_llr(c)) for c in ((0, 0), (0, 1), (1, 0), (1, 1))]
    assert weights == pytest.approx([4 * v / 2.85 for v in (0.05, 0.8, 1.0, 1.0)])
    # Probabilities over all cells stay normalized for an unlocated piece.
    total = sum(math.exp(inner.unlocated_llr(c)) for c in frame.cells()) / n
    assert total == pytest.approx(1.0)


def test_prior_turns_with_the_board() -> None:
    frame, kinds, scores, truth = logical_puzzle(3, 4)
    board = make_board(frame, kinds, scores)
    board.prior = truth_prior(frame, truth, keep=lambda c: c[1] < 3)
    for cell, p in truth.items():
        board.place(cell, p)
    turned = board.rotated()
    assert turned.total_llr() == pytest.approx(board.total_llr())
    for cell, p in turned.cells.items():
        assert turned.prior_llr(cell, p) == pytest.approx(
            board.prior_llr(board.where[p.piece], board.cells[board.where[p.piece]])
        )
    assert board.total_llr() == pytest.approx(
        5.0 * 17 + 9 * math.log(0.99 * 48) + 3 * math.log(12 / 3.09)
    )


def test_missing_pieces_are_counted_per_kind() -> None:
    frame, kinds, scores, truth = logical_puzzle(4, 5)
    assert make_board(frame, kinds, scores).missing == {2: 0, 1: 0, 0: 0}
    for cell in ((0, 0), (1, 1), (2, 2)):
        del kinds[truth[cell].piece]
    board = make_board(frame, kinds, scores)
    assert board.missing == {2: 1, 1: 0, 0: 2}
    assert board.hole_llr((3, 4)) == 0.0
    assert board.hole_llr((0, 1)) == -math.inf
    assert board.hole_llr((1, 1)) == pytest.approx(math.log(2))
    # Turning the board keeps the counts.
    assert board.rotated().missing == board.missing
