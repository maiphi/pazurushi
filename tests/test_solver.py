import math

import numpy as np
import pytest
from test_board import logical_puzzle

from pazurushi import board as bd
from pazurushi import solver
from pazurushi.calibrate import PairScore


def truth_board(frame, kinds, scores, truth):
    b = bd.Board(frame, kinds, bd.PairTable(scores))
    for cell, p in truth.items():
        b.place(cell, p)
    return b


def test_greedy_solves_clean_puzzle() -> None:
    frame, kinds, scores, truth = logical_puzzle(4, 5, seed=3)
    board = bd.Board(frame, kinds, bd.PairTable(scores))
    result = solver.solve(board)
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
    result = solver.solve(board)
    ev = solver.evaluate(result, truth_board(frame, kinds, noisy, truth))
    assert ev.placed == len(result.steps) == len(ev.confidence) + 1
    assert ev.true_seams <= ev.seams
    assert ((ev.confidence >= 0) & (ev.confidence <= 1)).all()
    # Wrong placements are not more confident on average than right ones.
    if 0 < ev.correct.sum() < len(ev.correct):
        assert ev.confidence[ev.correct > 0].mean() >= ev.confidence[ev.correct == 0].mean()


def test_exchanged_interchangeable_pieces_are_no_errors() -> None:
    frame, kinds, scores, truth = logical_puzzle(4, 5, seed=3)
    true_board = truth_board(frame, kinds, scores, truth)
    a, b, c = (1, 1), (2, 3), (1, 3)
    pa, pb, pc = truth[a], truth[b], truth[c]
    # Side i of piece a is side i + turn of piece b.
    twins = {pa.piece: {pb.piece: (pa.rotation - pb.rotation) % 4}}
    twins[pb.piece] = {pa.piece: (pb.rotation - pa.rotation) % 4}

    def result(cells):
        # Only the comparison matters here, not whether the sides fit.
        board = truth_board(frame, kinds, scores, cells)
        steps = [solver.Step(k, p, 0.0, 1.0, []) for k, p in cells.items()]
        return solver.Result(board, steps, "test")

    exchanged = result(truth | {a: pb, b: pa})
    assert solver.evaluate(exchanged, true_board).cells == 18
    assert solver.evaluate(exchanged, true_board, twins).cells == 20
    # Half of an exchange is wrong whatever the piece looks like.
    cycle = result(truth | {a: pb, b: pc, c: pa})
    assert solver.evaluate(cycle, true_board, twins).cells == 17


def test_save_writes_every_placement(tmp_path) -> None:
    from pazurushi.puzzle import Puzzle

    frame, kinds, scores, truth = logical_puzzle(3, 3, seed=5)
    result = solver.solve(bd.Board(frame, kinds, bd.PairTable(scores)))
    pz = Puzzle(root=tmp_path, name="t", piece_count=9, dpi=100.0, scans=())
    solver.save(pz, result, "truth")
    import json

    doc = json.loads((tmp_path / "work" / solver.SOLUTION_FILE).read_text())
    assert len(doc["placements"]) == 9
    assert {tuple(p["cell"]) for p in doc["placements"]} == set(frame.cells())


def noisy_puzzle(rows, cols, seed, sigma):
    frame, kinds, scores, truth = logical_puzzle(
        rows, cols, seed=seed, true_llr=2.0, wrong_llr=-2.0
    )
    rng = np.random.default_rng(seed)
    noisy = [PairScore(s.tab, s.blank, 0, 0, 0, 0, s.llr + rng.normal(0, sigma)) for s in scores]
    return frame, kinds, noisy, truth


def test_assist_ends_with_the_true_layout() -> None:
    frame, kinds, scores, truth = noisy_puzzle(4, 5, seed=6, sigma=2.0)
    board = bd.Board(frame, kinds, bd.PairTable(scores))
    true_board = truth_board(frame, kinds, scores, truth)
    for params in (solver.SolverParams(), solver.SolverParams(lookahead=True)):
        a = solver.assist(board, true_board, params)
        assert a.board.cells == true_board.cells
        assert len(a.confidence) == len(a.rejected_before) == 19
        assert a.rejections == a.rejected_before.sum()


def test_assist_without_noise_needs_no_rejections() -> None:
    frame, kinds, scores, truth = logical_puzzle(4, 4, seed=7)
    board = bd.Board(frame, kinds, bd.PairTable(scores))
    a = solver.assist(
        board, truth_board(frame, kinds, scores, truth), solver.SolverParams(lookahead=True)
    )
    assert a.rejections == 0 and a.manual == 0


def loop_situation():
    """A 4 x 4 puzzle with (0, 0) and (1, 0) placed and a wrong piece that fits the side
    constraints of (0, 1) (the first seed that has one)."""
    for seed in range(50):
        frame, kinds, scores, truth = logical_puzzle(4, 4, seed=seed)
        board = bd.Board(frame, kinds, bd.PairTable(scores))
        board.place((0, 0), truth[0, 0])
        board.place((1, 0), truth[1, 0])
        for pid in board.free_pieces():
            for r in range(4):
                p = bd.Placement(pid, r)
                if pid != truth[0, 1].piece and board.placement_llr((0, 1), p) > -np.inf:
                    return board, truth, p
    raise AssertionError("no seed with a competitor")


def test_lookahead_prefers_the_piece_that_closes_a_loop() -> None:
    board, truth, wrong = loop_situation()
    true = truth[0, 1]
    # The wrong piece gets a better seam to (0, 0) than the true one (5).
    left = truth[0, 0]
    a = f"{left.piece}/{left.side(bd.RIGHT)}"
    b = f"{wrong.piece}/{wrong.side(bd.LEFT)}"
    key = (a, b) if (a, b) in board.table.llr else (b, a)
    board.table.llr[key] = 6.0
    greedy = solver.Search(board, solver.SolverParams()).hypotheses((0, 1))
    lookahead = solver.Search(board, solver.SolverParams(lookahead=True)).hypotheses((0, 1))
    assert greedy[0].placement == wrong
    # With the true piece placed, the true piece of (1, 1) fits both its neighbours.
    assert lookahead[0].placement == true
    assert lookahead[0].confidence > 0.5


def test_assist_recalibrates_without_changing_the_board() -> None:
    frame, kinds, scores, truth = noisy_puzzle(4, 5, seed=6, sigma=2.0)
    board = bd.Board(frame, kinds, bd.PairTable(scores))
    before = dict(board.table.llr)
    true_board = truth_board(frame, kinds, scores, truth)
    seen = []

    def recalibrate(confirmed):
        seen.append(len(confirmed))
        # Perfect knowledge: true pairs high, everything else low.
        true = set(true_board.pairs())
        return {k: (5.0 if k in true else -5.0) for k in board.table.llr}

    a = solver.assist(board, true_board, solver.SolverParams(), 0.99, recalibrate, 5)
    assert a.recalibrations == len(seen) >= 2
    assert seen == sorted(seen)
    assert board.table.llr == before
    assert a.board.cells == true_board.cells


def frame_situation():
    """A 4 x 4 puzzle with only the corner (0, 0) placed and a wrong piece that fits the side
    constraints of (0, 1)."""
    for seed in range(50):
        frame, kinds, scores, truth = logical_puzzle(4, 4, seed=seed)
        board = bd.Board(frame, kinds, bd.PairTable(scores))
        board.place((0, 0), truth[0, 0])
        for pid in board.free_pieces():
            for r in range(4):
                p = bd.Placement(pid, r)
                if pid != truth[0, 1].piece and board.placement_llr((0, 1), p) > -np.inf:
                    return board, truth, p
    raise AssertionError("no seed with a competitor")


def test_deep_lookahead_closes_loops_with_two_unknown_cells() -> None:
    board, truth, wrong = frame_situation()
    left = truth[0, 0]
    a = f"{left.piece}/{left.side(bd.RIGHT)}"
    b = f"{wrong.piece}/{wrong.side(bd.LEFT)}"
    key = (a, b) if (a, b) in board.table.llr else (b, a)
    board.table.llr[key] = 6.0
    # Only the corner is placed: no loop with a single unknown cell exists.
    shallow = solver.Search(board, solver.SolverParams(lookahead=True, lookahead_deep=False))
    deep = solver.Search(board, solver.SolverParams(lookahead=True))
    assert shallow.hypotheses((0, 1))[0].placement == wrong
    assert deep.hypotheses((0, 1))[0].placement == truth[0, 1]


def test_prior_grows_islands_and_fixes_orientation() -> None:
    from test_board import truth_prior

    # Uninformative pair scores: only the prior can place pieces.
    frame, kinds, scores, truth = logical_puzzle(4, 5, seed=3, true_llr=0.0, wrong_llr=0.0)
    board = bd.Board(frame, kinds, bd.PairTable(scores))
    board.prior = truth_prior(frame, truth)
    result = solver.solve(board)
    assert result.board.cells == truth  # absolute, not up to turning
    ev = solver.evaluate(result, truth_board(frame, kinds, scores, truth))
    assert ev.first_error is None and len(ev.confidence) == 20


def test_prior_without_outer_ring_still_solves_clean_puzzle() -> None:
    from test_board import truth_prior

    frame, kinds, scores, truth = logical_puzzle(5, 6, seed=2)
    board = bd.Board(frame, kinds, bd.PairTable(scores))
    board.prior = truth_prior(frame, truth, keep=lambda c: 0 < c[0] < 4 and 0 < c[1] < 5)
    result = solver.solve(board)
    assert result.board.cells == truth
    ev = solver.evaluate(result, truth_board(frame, kinds, scores, truth))
    assert ev.first_error is None


def test_wrong_located_piece_is_overruled_by_seams() -> None:
    from test_board import truth_prior

    frame, kinds, scores, truth = logical_puzzle(5, 6, seed=2)
    prior = truth_prior(frame, truth)
    # The reference swapped two neighbouring interior pieces (with their rotations).
    a, b = truth[(2, 2)], truth[(2, 3)]
    located = dict(prior.located)
    located[a.piece] = bd.PiecePrior((2, 3), b.rotation, 0.99)
    located[b.piece] = bd.PiecePrior((2, 2), a.rotation, 0.99)
    board = bd.Board(frame, kinds, bd.PairTable(scores))
    board.prior = bd.Prior(prior.cells, located)
    result = solver.solve(board)
    assert result.board.cells == truth


def test_other_pieces_count_with_their_fit() -> None:
    """The weight of the pieces without a stored candidate, against adding them up one by one."""
    from test_board import truth_prior, with_fits

    frame, kinds, scores, truth = logical_puzzle(4, 5, seed=3)
    board = bd.Board(frame, kinds, bd.PairTable([]))  # no pair is stored
    prior = truth_prior(frame, truth, 0.9, keep=lambda c: c[1] < 2)
    fitted = [p.piece for c, p in truth.items() if c[1] >= 1 and c != (1, 3)]
    board.prior = with_fits(prior, frame, fitted)
    board.place((1, 1), truth[(1, 1)])
    candidates = solver.Candidates(board)
    for cell in [(0, 3), (0, 4), (2, 3)]:
        scores_, lump = solver.placement_scores(board, cell, candidates, solver.FreePieces(board))
        assert not scores_
        weight = 0.0
        for pid in board.free[frame.flat_sides(cell)]:
            ratios = [math.exp(board.prior.llr(cell, bd.Placement(pid, r))) for r in range(4)]
            weight += max(ratios) if frame.flat_sides(cell) else sum(ratios) / 4
        assert lump == pytest.approx(math.log(weight))


def test_motif_decides_between_pieces_of_equal_shape() -> None:
    """Two pieces fit the same cells equally well by contour. The reference finds both best
    elsewhere in the same sea, but at the cells in question it tells them apart."""
    from test_board import truth_prior

    frame, kinds, scores, truth = logical_puzzle(5, 6, seed=2)
    a, b = truth[(2, 2)], truth[(2, 3)]
    prior = truth_prior(frame, truth, keep=lambda c: c not in ((2, 2), (2, 3)))
    llr = np.full((2, 5, 6, 4), -2.0, np.float16)
    llr[:, 3, 1, :] = 2.0  # the best cell of both, taken by another piece
    llr[0, 2, 2, a.rotation] = llr[1, 2, 3, b.rotation] = 1.5
    fits = bd.CellFits({a.piece: 0, b.piece: 1}, llr)
    board = bd.Board(frame, kinds, bd.PairTable(scores))
    board.prior = bd.Prior(prior.cells, prior.located, fits)
    for cell, p in truth.items():
        if p not in (a, b):
            board.place(cell, p)
    swapped = board.prior.llr((2, 3), bd.Placement(a.piece, b.rotation))
    assert board.prior.llr((2, 2), a) - swapped == pytest.approx(3.5)
    assert solver.solve(board).board.cells == truth


@pytest.mark.parametrize("fits", [False, True])
@pytest.mark.parametrize("lookahead", [False, True])
def test_search_bookkeeping_matches_a_full_scan(lookahead: bool, fits: bool) -> None:
    from test_board import truth_prior, with_fits

    frame, kinds, scores, truth = noisy_puzzle(5, 6, seed=8, sigma=2.0)
    board = bd.Board(frame, kinds, bd.PairTable(scores))
    board.prior = truth_prior(frame, truth, keep=lambda c: (c[0] + c[1]) % 3 == 0)
    if fits:
        fitted = [p.piece for c, p in truth.items() if c[0] % 2]
        board.prior = with_fits(board.prior, frame, fitted)
    search = solver.Search(board, solver.SolverParams(lookahead=lookahead))
    rng = np.random.default_rng(1)
    placed = 0
    for _ in range(60):
        found = search.best()
        # The same from all frontier cells instead of the heap.
        scan = None
        for cell in board.frontier():
            hyps = search.hypotheses(cell)
            if hyps:
                key = (hyps[0].confidence, board.occupied_neighbours(cell), hyps[0].score)
                if scan is None or key > scan[0]:
                    scan = (key, cell)
        assert (found and found[0]) == (scan and scan[1])
        if found is None:
            break
        cell, hyps = found
        for h in hyps:
            assert h.llr == pytest.approx(board.placement_llr(cell, h.placement))
        action = rng.random()
        if action < 0.15 and board.cells:
            search.remove(sorted(board.cells)[rng.integers(len(board.cells))])
        elif action < 0.3:
            search.exclude(cell, hyps[0].placement)
        elif action < 0.4:
            search.set_excluded([(cell, hyps[0].placement)])
        else:
            search.place(cell, hyps[0].placement)
            placed += 1
        fresh = solver.FreePieces(board)
        assert search.free.unlocated == fresh.unlocated
        assert search.free.located == fresh.located and search.free.doubts == fresh.doubts
        assert search.free.fitted == fresh.fitted
        for n, weights in fresh.weights.items():
            assert np.array_equal(search.free.weights[n], weights)
    assert placed > 15


def test_intended_gaps_are_not_doubtful() -> None:
    frame, kinds, scores, truth = logical_puzzle(4, 5, seed=3)
    board = truth_board(frame, kinds, scores, truth)
    board.remove((1, 1))
    assert (0, 1) in solver.doubtful_cells(board, -6.0)
    assert not solver.doubtful_cells(board, -6.0, gaps=False)


def without(cells, kinds, scores, truth):
    """The puzzle without the pieces of the given cells."""
    gone = {truth[c].piece for c in cells}
    return (
        {pid: k for pid, k in kinds.items() if pid not in gone},
        [s for s in scores if not {s.tab.split("/")[0], s.blank.split("/")[0]} & gone],
        {c: p for c, p in truth.items() if p.piece not in gone},
    )


@pytest.mark.parametrize("holes", [[(0, 0)], [(0, 2)], [(2, 2)], [(1, 1), (3, 5), (0, 3)]])
@pytest.mark.parametrize("lookahead", [False, True])
def test_missing_pieces_leave_their_cells_empty(holes, lookahead) -> None:
    frame, kinds, scores, truth = logical_puzzle(5, 6, seed=2)
    kinds, scores, truth = without(holes, kinds, scores, truth)
    board = bd.Board(frame, kinds, bd.PairTable(scores))
    true_board = truth_board(frame, kinds, scores, truth)
    result = solver.solve(board, solver.SolverParams(lookahead=lookahead))
    ev = solver.evaluate(result, true_board)
    assert ev.cells == ev.placed == 30 - len(holes)
    turned = [((4 - r), (5 - c)) for r, c in holes]
    assert result.unfilled in (sorted(holes), sorted(turned))

    a = solver.assist(board, true_board, solver.SolverParams(lookahead=lookahead))
    assert len(a.board.cells) == 30 - len(holes)
    assert solver.seams(a.board) == solver.seams(true_board)


def test_hole_lowers_confidence_of_badly_fitting_pieces() -> None:
    frame, kinds, scores, truth = logical_puzzle(4, 4, seed=1)
    hole = (1, 1)
    kinds, scores, truth = without([hole], kinds, scores, truth)
    board = bd.Board(frame, kinds, bd.PairTable(scores))
    for cell, p in truth.items():
        if cell != (2, 2):
            board.place(cell, p)
    search = solver.Search(board, solver.SolverParams())
    # The last piece fits its own cell, and not the hole (if its side kinds allow it at all).
    assert search.hypotheses((2, 2))[0].confidence > 0.99
    assert all(h.confidence < 0.01 for h in search.hypotheses(hole))


def test_parallel_corner_starts_give_the_same_result(monkeypatch) -> None:
    frame, kinds, scores, _ = noisy_puzzle(5, 6, seed=8, sigma=2.0)
    board = bd.Board(frame, kinds, bd.PairTable(scores))
    serial = solver.solve(board)
    monkeypatch.setattr(solver, "PARALLEL_MIN_PIECES", 1)
    monkeypatch.setattr(solver.workers, "process_count", lambda: 4)
    parallel = solver.solve(board)
    assert parallel.board.cells == serial.board.cells
    assert [s.confidence for s in parallel.steps[1:]] == [s.confidence for s in serial.steps[1:]]


def filled(frame, kinds, scores, cells):
    """Result of a finished run with the given placements."""
    board = truth_board(frame, kinds, scores, cells)
    steps = [solver.Step(c, p, 0.0, 1.0, []) for c, p in cells.items()]
    return solver.Result(board, steps, "greedy")


def test_improve_takes_back_wrong_pieces() -> None:
    frame, kinds, scores, truth = logical_puzzle(5, 6, seed=2)
    truth_llr = truth_board(frame, kinds, scores, truth).total_llr()
    # Two interior pieces exchanged, each in a rotation that fits the side kinds.
    options = [
        (a, b, pa, pb)
        for a in truth
        for b in truth
        if a < b and frame.flat_sides(a) == frame.flat_sides(b) == 0
        for pa in [bd.Placement(truth[b].piece, r) for r in range(4)]
        for pb in [bd.Placement(truth[a].piece, r) for r in range(4)]
        if np.isfinite(truth_board(frame, kinds, scores, truth | {a: pa, b: pb}).total_llr())
    ]
    assert options
    a, b, pa, pb = options[0]
    start = filled(frame, kinds, scores, truth | {a: pa, b: pb})
    for params in (
        solver.SolverParams(improve_below=(0.0,)),
        solver.SolverParams(improve_below=(0.0,), lookahead=True),
    ):
        result = solver.improve(start, params)
        assert result.board.cells == truth
        assert result.board.total_llr() == pytest.approx(truth_llr)
        assert {s.cell for s in result.steps} == set(truth)
    assert solver.improve(start, solver.SolverParams(improve_below=())) is start


def test_exchange_moves_pairs_of_neighbours() -> None:
    """Two pairs exchanged as a whole: any single exchange breaks the seam inside a pair."""
    frame = bd.Frame(1, 6, frozenset())
    kinds = {p: ["blank", "tab", "tab", "blank"] for p in "abcdef"}
    scores = [
        PairScore(f"{x}/1", f"{y}/3", 0, 0, 0, 0, 5.0 if ord(y) - ord(x) == 1 else -5.0)
        for x in "abcdef"
        for y in "abcdef"
        if x != y
    ]
    truth = {(0, c): bd.Placement(p, 0) for c, p in enumerate("abcdef")}
    cells = {(0, c): bd.Placement(p, 0) for c, p in enumerate("cdabef")}
    board = truth_board(frame, kinds, scores, cells)
    # Only one cell of each pair lies at a doubtful seam.
    new = solver.best_exchanges(board, {(0, 1), (0, 2)})
    assert board.cells == cells  # unchanged
    assert cells | new == truth


@pytest.mark.parametrize("fits", [False, True])
def test_exchange_gains_match_the_total_llr(fits: bool) -> None:
    """The gains from the table equal the difference of the total LLR, turns included."""
    from test_board import truth_prior, with_fits

    frame, kinds, scores, truth = logical_puzzle(6, 7, seed=4)
    prior = None
    if fits:
        prior = truth_prior(frame, truth, 0.9, keep=lambda c: c[0] < 4)
        prior = with_fits(prior, frame, [p.piece for c, p in truth.items() if c[1] % 2])
    rng = np.random.default_rng(1)
    changed = 0
    for _ in range(10):
        cells = dict(truth)
        inner = [c for c in truth if frame.flat_sides(c) == 0]
        for _ in range(6):
            a, b = (inner[i] for i in rng.choice(len(inner), 2, replace=False))
            for turns in np.ndindex(4, 4):
                trial = cells | {
                    a: bd.Placement(cells[b].piece, turns[0]),
                    b: bd.Placement(cells[a].piece, turns[1]),
                }
                if np.isfinite(truth_board(frame, kinds, scores, trial).total_llr()):
                    cells = trial
                    break
        board = truth_board(frame, kinds, scores, cells)
        board.prior = prior
        before = board.total_llr()
        found = solver.exchanges(board, set(cells))
        # Reference: every exchange of two pieces, tried out one by one.
        slow = [
            tried[0]
            for i, a in enumerate(sorted(cells))
            for b in sorted(cells)[i + 1 :]
            if frame.flat_sides(a) == frame.flat_sides(b)
            and (tried := solver._exchange_gain(board, (a,), (b,))) is not None
            and tried[0] > 1e-6
        ]
        fast = [gain for gain, new in found if len(new) == 2]
        assert sorted(fast) == pytest.approx(sorted(slow))
        for gain, new in found:
            changed_board = truth_board(frame, kinds, scores, cells | new)
            changed_board.prior = prior
            after = changed_board.total_llr()
            assert after - before == pytest.approx(gain)
        new = solver.best_exchanges(board, set(cells))
        if new:
            changed += 1
            changed_board = truth_board(frame, kinds, scores, cells | new)
            changed_board.prior = prior
            assert changed_board.total_llr() > before
    assert changed


def test_improve_moves_a_shifted_block() -> None:
    """A block that fits in itself lies one cell off, the piece from its other end fills the gap:
    only the seams at its ends are bad, so its middle has to be taken out as well."""
    names = "abcdefghij"
    frame = bd.Frame(1, len(names), frozenset())
    kinds = {p: ["blank", "tab", "tab", "blank"] for p in names}
    scores = [
        PairScore(f"{x}/1", f"{y}/3", 0, 0, 0, 0, 5.0 if ord(y) - ord(x) == 1 else -7.0)
        for x in names
        for y in names
        if x != y
    ]
    truth = {(0, c): bd.Placement(p, 0) for c, p in enumerate(names)}
    cells = {(0, c): bd.Placement(p, 0) for c, p in enumerate("abdefgchij")}
    start = filled(frame, kinds, scores, cells)
    near = solver.improve(start, solver.SolverParams(improve_reach=(), block_tries=0))
    assert near.board.cells != truth
    # Either way is enough: taking out the surroundings, or moving the block.
    for params in (
        solver.SolverParams(block_tries=0),
        solver.SolverParams(improve_reach=(), block_gain=5.0),
    ):
        result = solver.improve(start, params)
        assert result.board.cells == truth
        assert {s.cell for s in result.steps} == set(truth)
        # Only movements of whole blocks are reported.
        assert bool(result.moved) == (params.block_tries > 0)
    assert result.moved[0].gain >= 5.0 and result.moved[0].start != result.moved[0].end


def swapped_situation():
    """A solved puzzle with two interior pieces exchanged such that the side kinds still fit."""
    frame, kinds, scores, truth = logical_puzzle(5, 6, seed=2)
    inner = [c for c in truth if frame.flat_sides(c) == 0]
    for a in inner:
        for b in inner:
            for ra, rb in np.ndindex(4, 4):
                cells = truth | {
                    a: bd.Placement(truth[b].piece, ra),
                    b: bd.Placement(truth[a].piece, rb),
                }
                if a < b and np.isfinite(truth_board(frame, kinds, scores, cells).total_llr()):
                    return frame, kinds, scores, truth, cells, a, b
    raise AssertionError("no exchange fits")


def test_improve_keeps_locked_pieces() -> None:
    frame, kinds, scores, _, cells, a, b = swapped_situation()
    start = filled(frame, kinds, scores, cells)
    params = solver.SolverParams(improve_below=(0.0,))
    result = solver.improve(start, params, solver.Constraints(locked=frozenset({a, b})))
    assert result.board.cells[a] == cells[a] and result.board.cells[b] == cells[b]
    everything = solver.Constraints(locked=frozenset(cells))
    assert solver.improve(start, params, everything).board.cells == cells
    assert solver.exchanges(start.board, set(cells), everything) == []


def test_exchanges_do_not_use_excluded_placements() -> None:
    frame, kinds, scores, truth, cells, a, b = swapped_situation()
    board = truth_board(frame, kinds, scores, cells)
    banned = (a, truth[a])
    assert any(new.get(a) == truth[a] for _, new in solver.exchanges(board, {a, b}))
    constraints = solver.Constraints(excluded=frozenset({banned}))
    found = solver.exchanges(board, set(cells), constraints)
    assert all(np.isfinite(gain) for gain, _ in found)
    assert all(banned not in new.items() for _, new in found)


def test_resolve_follows_the_user() -> None:
    frame, kinds, scores, truth, cells, a, b = swapped_situation()
    board = bd.Board(frame, kinds, bd.PairTable(scores))
    steps = filled(frame, kinds, scores, cells).steps
    params = solver.SolverParams(lookahead=True)
    # Rejecting a wrong piece, or placing the right one by hand, repairs both cells.
    rejected = solver.resolve(board, steps, {}, frozenset({(a, cells[a])}), params)
    assert rejected.board.cells == truth
    placed = solver.resolve(board, steps, {a: truth[a]}, frozenset(), params)
    assert placed.board.cells == truth
    assert sorted(s.cell for s in placed.steps) == sorted(truth)
    # A true placement the user rejected stays away, a wrong one they confirmed stays.
    result = solver.resolve(board, steps, {b: cells[b]}, frozenset({(a, truth[a])}), params)
    assert result.board.cells[b] == cells[b]
    assert result.board.cells.get(a) != truth[a]
    assert not board.cells


def test_saved_solution_can_be_loaded(tmp_path) -> None:
    from pazurushi.puzzle import Puzzle

    frame, kinds, scores, _ = logical_puzzle(3, 4, seed=5)
    result = solver.solve(bd.Board(frame, kinds, bd.PairTable(scores)))
    pz = Puzzle(root=tmp_path, name="t", piece_count=12, dpi=100.0, scans=())
    solver.save(pz, result, "truth")
    stored = solver.load(pz)
    steps = stored.steps
    assert stored.frame == frame and stored.shift == (0, 0) and not stored.margin
    assert {s.cell: s.placement for s in steps} == result.board.cells
    assert np.isnan(steps[0].confidence)
    assert [len(s.alternatives) for s in steps] == [len(s.alternatives) for s in result.steps]


def margin_situation(seed=2, shift=(1, -1), rows=9, cols=10):
    """A segment with open edges at the right and the bottom, two rings of margin whose pieces the
    reference cannot place, and a reference that is off by ``shift``."""
    from test_board import truth_prior

    border = frozenset({bd.TOP, bd.LEFT})
    frame, kinds, scores, truth = logical_puzzle(rows, cols, seed=seed, border=border)
    core = {c for c in truth if 2 <= c[0] < rows - 2 and 2 <= c[1] < cols - 2}
    margin = frozenset(p.piece for c, p in truth.items() if c not in core)
    board = bd.Board(frame, kinds, bd.PairTable(scores))
    prior = truth_prior(frame, truth, keep=lambda c: c in core)
    board.prior = prior.shifted(-shift[0], -shift[1], frame)
    return board, truth, margin


@pytest.mark.parametrize("shift", [(0, 0), (1, -1), (-2, 2)])
def test_margin_decides_where_the_core_lies(shift) -> None:
    board, truth, margin = margin_situation(shift=shift)
    seen = []
    refits = []
    result = solver.solve_in_stages(
        board,
        margin,
        solver.SolverParams(lookahead=True),
        refit=lambda pairs: refits.append(pairs),
        report=lambda core, ranked: seen.append((len(core.steps), ranked[0][1])),
    )
    assert result.board.cells == truth
    assert result.shift == shift and result.margin == margin
    assert seen == [(5 * 6, shift)]
    # Only true seams inside the core; the first pieces are placed with less confidence.
    whole = board.empty_copy()
    for cell, p in truth.items():
        whole.place(cell, p)
    assert set(refits[0]) <= set(whole.pairs())
    assert 40 <= len(refits[0]) <= 4 * 6 + 5 * 5
    assert not any(key.split("/")[0] in margin for pair in refits[0] for key in pair)


def test_segment_without_reference_starts_at_its_corner() -> None:
    border = frozenset({bd.RIGHT, bd.BOTTOM})
    frame, kinds, scores, truth = logical_puzzle(5, 6, seed=3, border=border)
    assert solver.corner_cell(frame) == (4, 5)
    result = solver.solve(bd.Board(frame, kinds, bd.PairTable(scores)))
    assert result.board.cells == truth
    open_frame = bd.Frame(5, 6, frozenset({bd.TOP}))
    assert solver.corner_cell(open_frame) is None


def test_core_stays_inside_the_borders() -> None:
    frame = bd.Frame(9, 10, frozenset({bd.TOP, bd.LEFT}))
    steps = [solver.Step((r, c), bd.Placement("x", 0), 0, 1, []) for r, c in ((2, 1), (8, 8))]
    # Row 1 is the first without flat sides; the last column is open.
    assert solver.possible_shifts(frame, steps) == [(-1, 0), (-1, 1), (0, 0), (0, 1)]


def test_solve_from_fills_around_given_pieces_and_corrects_them() -> None:
    from test_board import truth_prior

    frame, kinds, scores, truth = logical_puzzle(5, 6, seed=2)
    board = bd.Board(frame, kinds, bd.PairTable(scores))
    board.prior = truth_prior(frame, truth).shifted(1, 0, bd.Frame(6, 6))
    given = {c: p for c, p in truth.items() if c[1] < 3}
    result = solver.solve_from(board, given, (-1, 0))
    assert result.board.cells == truth
    assert result.shift == (-1, 0)
    assert {s.cell for s in result.steps} == set(truth)
    assert not board.cells


def test_free_piece_takes_the_cell_of_one_that_moves_to_the_gap() -> None:
    frame, kinds, scores, truth = logical_puzzle(5, 6, seed=2)
    pairs = [
        (a, b)
        for a in truth
        for b in truth
        if a < b
        and abs(a[0] - b[0]) + abs(a[1] - b[1]) > 1
        and all(
            kinds[truth[a].piece][truth[a].side(d)] == kinds[truth[b].piece][truth[b].side(d)]
            for d in range(4)
        )
    ]
    a, b = pairs[0]
    # The piece of b lies at a, b is empty and the piece of a is left over.
    cells = {c: p for c, p in truth.items() if c not in (a, b)} | {a: truth[b]}
    board = truth_board(frame, kinds, scores, cells)
    assert solver.best_relocation(board) == {b: truth[b], a: truth[a]}
    # A piece the user has confirmed stays.
    locked = solver.Constraints(locked=frozenset({a}))
    assert a not in solver.best_relocation(board, locked)


def test_seam_colours_are_those_of_the_readme() -> None:
    green, yellow, red = (0, 200, 0), (0, 220, 220), (0, 0, 255)
    found = [solver.seam_color(mm) for mm in (0.0, 0.19, 0.21, 0.49, 0.51, 3.0)]
    assert found == [green, green, yellow, yellow, red, red]
