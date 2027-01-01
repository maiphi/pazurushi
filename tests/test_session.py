import json
import math

import numpy as np
import pytest
from test_board import logical_puzzle, truth_prior

from pazurushi import assemble, session, solver
from pazurushi import board as bd
from pazurushi import sides as sm


def square_sides(kinds):
    """Square pieces with the given side kinds, already lying straight."""
    corners = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    return [
        sm.PieceSides(pid, "", corners, 0.0, 0.0, [sm.Side(k, 0, 0, 10.0, 0.0) for k in ks])
        for pid, ks in kinds.items()
    ]


class Setup:
    def __init__(self, path, seed=2, prior=None, steps=None):
        self.frame, self.kinds, self.scores, self.truth = logical_puzzle(5, 6, seed=seed)
        self.path = path / session.SESSION_FILE
        self.prior = prior
        self.steps = steps or [solver.Step(c, p, 0.0, 0.9, []) for c, p in self.truth.items()]
        self.sides = square_sides(self.kinds)

    def open(self):
        board = bd.Board(self.frame, self.kinds, bd.PairTable(self.scores), prior=self.prior)
        log = session.EventLog(self.path, self.frame)
        return session.Session(board, self.steps, log, self.sides)

    def lines(self):
        return [json.loads(line) for line in self.path.read_text().splitlines()]


def resolve(s, setup):
    """What the resolver does, without contours to fit."""
    request = s.request()
    result = solver.resolve(
        s.base, request.steps, request.confirmed, request.rejected, session.PARAMS
    )
    return session.Update(result.steps, assemble.layout(result.board, [], setup.sides), None)


def test_decisions_survive_a_restart(tmp_path) -> None:
    setup = Setup(tmp_path)
    s = setup.open()
    assert not setup.path.exists()  # nothing decided yet
    assert s.confirm([(0, 0), (0, 1), (0, 1)]) == 2
    assert s.confirm([(0, 0)]) == 0
    s.reject((2, 2))
    assert s.remove([(0, 1), (4, 4)]) == 1
    s.close()
    t = setup.open()
    assert t.confirmed == {(0, 0): setup.truth[0, 0]}
    assert t.decisions.rejected == {((2, 2), setup.truth[2, 2])}
    assert t.placement((2, 2)) is None and t.placement((0, 1)) == setup.truth[0, 1]
    assert [line.get("action") for line in setup.lines()] == [None, "confirm", "reject", "remove"]


def test_undo_takes_back_whole_actions_and_is_logged(tmp_path) -> None:
    setup = Setup(tmp_path)
    s = setup.open()
    s.confirm([(0, 0), (0, 1)])
    s.reject((0, 0))
    assert s.confirmed.keys() == {(0, 1)}
    assert s.undo() and s.confirmed.keys() == {(0, 0), (0, 1)} and not s.decisions.rejected
    assert s.undo() and not s.confirmed
    assert not s.undo()
    s.confirm([(3, 3)])
    s.close()
    assert setup.open().confirmed.keys() == {(3, 3)}
    assert len(setup.lines()) == 6


def test_session_file_is_locked_while_it_is_open(tmp_path) -> None:
    setup = Setup(tmp_path)
    s = setup.open()
    s.confirm([(0, 0)])
    with pytest.raises(session.SessionError, match="in use by another session"):
        session.EventLog(setup.path, setup.frame)
    s.close()
    session.EventLog(setup.path, setup.frame).close()


def test_cut_off_line_is_dropped(tmp_path) -> None:
    setup = Setup(tmp_path)
    s = setup.open()
    s.confirm([(0, 0)])
    s.close()
    with setup.path.open("ab") as f:
        f.write(b'{"time": "2026-12-2')
    s = setup.open()
    assert s.confirmed.keys() == {(0, 0)}
    s.confirm([(0, 1)])
    s.close()
    assert setup.open().confirmed.keys() == {(0, 0), (0, 1)}


def test_a_decision_that_cannot_be_written_never_was(tmp_path, monkeypatch) -> None:
    setup = Setup(tmp_path)
    s = setup.open()

    def confirm_on_a_full_disk(cell) -> None:
        with monkeypatch.context() as m:

            def full(_):
                raise OSError("No space left on device")

            m.setattr(session.os, "fsync", full)
            with pytest.raises(OSError, match="No space"):
                s.confirm([cell])

    confirm_on_a_full_disk((0, 0))
    assert not setup.path.exists() and not s.confirmed
    s.confirm([(0, 0)])
    s.confirm([(0, 1)])
    confirm_on_a_full_disk((0, 2))
    assert s.confirmed.keys() == {(0, 0), (0, 1)}
    s.undo()
    s.close()
    assert [doc.get("action") for doc in setup.lines()] == [None, "confirm", "confirm", "undo"]
    assert setup.open().confirmed.keys() == {(0, 0)}


def test_unusable_files_are_refused(tmp_path) -> None:
    setup = Setup(tmp_path)
    s = setup.open()
    s.confirm([(0, 0)])
    with pytest.raises(session.SessionError, match="in use"):
        setup.open()
    s.close()
    good = setup.path.read_text()
    for bad, message in (
        (good.replace('"rows": 5', '"rows": 6'), "grid"),
        (good.replace("confirm", "conform"), ":2: unknown action"),
        (good.replace(setup.truth[0, 0].piece, "nobody"), "unknown pieces: nobody"),
        (good + '{"action": "pieces", "pieces": []}\n', ":3: "),
        (
            good + '{"action": "pieces", "pieces": {"T": {"scan": "", "pieces": {"A": [1]}}}}\n',
            ":3: ",
        ),
    ):
        setup.path.write_text(bad)
        with pytest.raises(session.SessionError, match=message):
            setup.open()
        assert setup.path.read_text() == bad


def test_moves_that_cannot_fit_are_refused(tmp_path) -> None:
    setup = Setup(tmp_path)
    s = setup.open()
    corner = setup.truth[0, 0]
    with pytest.raises(session.InvalidMove, match="border"):
        s.place((2, 2), corner)
    with pytest.raises(session.InvalidMove, match="outside"):
        s.place((-1, 0), corner)
    s.confirm([(2, 2)])
    with pytest.raises(session.InvalidMove, match="is confirmed"):
        s.place((2, 2), setup.truth[1, 1])
    # A side that does not interlock with the confirmed neighbour.
    refused = 0
    for piece in {p.piece for c, p in setup.truth.items() if setup.frame.flat_sides(c) == 0}:
        if piece == setup.truth[2, 2].piece:
            continue
        for r in set(range(4)) - set(s.rotations((2, 3), piece)):
            with pytest.raises(session.InvalidMove, match="interlock"):
                s.place((2, 3), bd.Placement(piece, r))
            refused += 1
    assert refused
    assert len(setup.lines()) == 2  # only what was accepted


def test_placing_by_hand_moves_the_piece(tmp_path) -> None:
    setup = Setup(tmp_path)
    s = setup.open()
    moved = setup.truth[1, 1]
    cell = next(c for c in setup.truth if c != (1, 1) and s.rotations(c, moved.piece))
    s.place(cell, bd.Placement(moved.piece, s.rotations(cell, moved.piece)[0]))
    assert s.cell_of(moved.piece) == cell and s.placement((1, 1)) is None
    assert s.outdated
    # Moving a confirmed piece on.
    s.place((1, 1), moved)
    assert s.confirmed == {(1, 1): moved}


def test_alternatives_are_judged_by_confirmed_neighbours(tmp_path) -> None:
    setup = Setup(tmp_path)
    s = setup.open()
    s.confirm([(2, 1), (1, 2)])
    before = s.alternatives((2, 2))
    assert before[0].placement == setup.truth[2, 2]
    s.reject((2, 2))
    after = s.alternatives((2, 2))
    assert setup.truth[2, 2] not in [h.placement for h in after]
    assert s.alternatives((2, 1)) == []
    # Far from everything confirmed the proposed neighbours are used, and given back.
    assert s.alternatives((4, 5))[0].placement == setup.truth[4, 5]
    assert set(s._search.board.cells) == {(2, 1), (1, 2)}
    s.undo()
    assert s.alternatives((2, 2))[0].placement == setup.truth[2, 2]


def test_resolver_repairs_the_proposal(tmp_path) -> None:
    setup = Setup(tmp_path)
    # Two pieces of the proposal are exchanged.
    frame, truth = setup.frame, setup.truth
    inner = [c for c in truth if frame.flat_sides(c) == 0]
    board = bd.Board(frame, setup.kinds, bd.PairTable(setup.scores))
    for cell, p in truth.items():
        board.place(cell, p)
    a, new = next(
        (a, new)
        for a in inner
        for b in inner
        if a < b and (new := solver._exchanged(board, (a,), (b,))) is not None
    )
    setup.steps = [solver.Step(c, p, 0.0, 0.9, []) for c, p in (truth | new).items()]
    s = setup.open()
    s.reject(a)
    assert s.outdated
    update = resolve(s, setup)
    assert not s.outdated
    assert s.accept(update) and s.placements() == truth
    assert set(s.layout.centres) == set(truth)


def test_undo_brings_the_whole_proposal_back(tmp_path) -> None:
    setup = Setup(tmp_path)
    s = setup.open()
    s.accept(resolve(s, setup))
    before = s.placements()
    for cell in ((2, 2), (0, 0), (3, 4)):
        s.reject(cell)
        s.accept(resolve(s, setup))
        assert s.placements() != before
        s.undo()
        s.accept(resolve(s, setup))
        assert s.placements() == before


def test_results_that_contradict_newer_decisions_are_dropped(tmp_path) -> None:
    setup = Setup(tmp_path)
    s = setup.open()
    update = resolve(s, setup)
    s.confirm([(0, 0)])
    assert not s.outdated and s.accept(update)  # confirmed as proposed: still valid
    update = resolve(s, setup)
    s.reject((2, 2))
    assert not s.accept(update)
    assert s.outdated and s.placement((2, 2)) is None


def test_refitted_llr_are_used_for_alternatives(tmp_path) -> None:
    setup = Setup(tmp_path)
    s = setup.open()
    s.confirm([(2, 1)])
    old = s.alternatives((2, 2))[0].llr
    update = resolve(s, setup)
    llr = 2 * s.base.table.values
    s.accept(session.Update(update.steps, update.layout, llr))
    assert s.alternatives((2, 2))[0].llr == pytest.approx(2 * old)
    s.accept(update)
    assert s.alternatives((2, 2))[0].llr == pytest.approx(old)


def test_many_confirmations_ask_for_a_refit(tmp_path) -> None:
    setup = Setup(tmp_path)
    s = setup.open()
    s.request()
    cells = sorted(setup.truth)
    s.confirm(cells[: session.RECALIBRATE_EVERY - 1])
    assert not s.outdated
    s.confirm(cells)
    assert s.outdated


def test_solution_is_turned_like_the_confirmed_pieces(tmp_path) -> None:
    setup = Setup(tmp_path)
    s = setup.open()
    s.confirm([(0, 0), (2, 3)])
    s.close()
    # The next solve returned the puzzle upside down, with alternatives.
    other = solver.Hypothesis(bd.Placement("p00", 3), 0.0)
    setup.steps = [
        solver.Step(x.cell, x.placement, 0.0, 0.9, [other])
        for x in session.turned_steps(setup.steps, setup.frame)
    ]
    setup.prior = truth_prior(setup.frame, setup.truth).rotated(5).rotated(6)
    s = setup.open()
    assert s.placements() == setup.truth
    assert s.steps[2, 2].alternatives[0].placement == bd.Placement("p00", 1)
    assert s.base.prior.located == truth_prior(setup.frame, setup.truth).located
    s.close()
    # Without decisions the reference decides.
    setup.path.unlink()
    setup.prior = truth_prior(setup.frame, setup.truth)
    assert setup.open().placements() == setup.truth


def test_unconfirmed_confidence_is_nan(tmp_path) -> None:
    s = Setup(tmp_path).open()
    assert s.confidence((0, 0)) == 0.9
    s.reject((0, 0))
    assert math.isnan(s.confidence((0, 0)))


def test_a_tried_alternative_can_be_rejected(tmp_path) -> None:
    setup = Setup(tmp_path)
    s = setup.open()
    s.confirm([(2, 1)])
    tried = next(h.placement for h in s.alternatives((2, 2)) if h.placement != setup.truth[2, 2])
    s.reject((2, 2), tried)
    s.reject((2, 2), tried)
    assert s.decisions.rejected == {((2, 2), tried)}
    assert s.placement((2, 2)) == setup.truth[2, 2]
    assert tried not in [h.placement for h in s.alternatives((2, 2))]


def test_rotations_use_proposed_neighbours_without_confirmed_ones(tmp_path) -> None:
    setup = Setup(tmp_path)
    s = setup.open()
    for cell, p in setup.truth.items():
        assert s.rotations(cell, p.piece)[0] == p.rotation
    assert not s._search.board.cells


def test_next_cell_extends_the_confirmed_region(tmp_path) -> None:
    setup = Setup(tmp_path)
    s = setup.open()
    assert s.next_cell((3, 3)) == (3, 3)
    s.confirm([(1, 1), (1, 2), (2, 1), (4, 5)])
    assert s.next_cell((4, 4)) == (2, 2)
    s.confirm(setup.truth)
    assert s.next_cell((0, 0)) is None


def test_next_cell_leaves_the_margin_for_last(tmp_path) -> None:
    setup = Setup(tmp_path)
    s = setup.open()
    inner = {c for c in setup.truth if 0 < c[0] < 4 and 0 < c[1] < 5}
    s.margin = frozenset(p.piece for c, p in setup.truth.items() if c not in inner)
    s.confirm([(0, 0), (0, 1), (1, 0)])
    assert s.next_cell((0, 0)) == (1, 1)
    s.confirm(inner - {(3, 4)})
    assert s.next_cell((0, 2)) == (3, 4)
    s.confirm(inner)
    assert s.next_cell((0, 2)) not in inner


def test_a_session_of_other_pieces_is_refused(tmp_path) -> None:
    setup = Setup(tmp_path)
    used, unused = setup.truth[0, 0].piece, setup.truth[2, 2].piece
    pieces = {p: [n * 50.0, 0, n * 50, 9] for n, p in enumerate(setup.kinds)}
    known = {"T": {"scan": "a", "pieces": pieces}}

    def change(pid, values):
        return {"T": {"scan": "a", "pieces": pieces | {pid: values}}}

    log = session.EventLog(setup.path, setup.frame, known)
    log.append(session.Event(session.CONFIRM, (((0, 0), setup.truth[0, 0]),)))
    log.close()
    x = pieces[used][0]
    for same in (known, change(used, [x + 1, 1, x, 9]), change(unused, [999, 0, 999, 9])):
        session.EventLog(setup.path, setup.frame, same).close()
    moved = change(used, [x + 40, 0, x + 40, 9])
    turned = change(used, [x, 0, x, -9])  # the sides are counted from another corner
    rescanned = {"T": {**known["T"], "scan": "b"}}
    for other in (moved, turned, rescanned):
        with pytest.raises(session.SessionError, match=f"1 pieces .* {used}"):
            session.EventLog(setup.path, setup.frame, other)


def test_contradicting_pieces_of_an_old_session_are_noticed(tmp_path) -> None:
    setup = Setup(tmp_path)
    log = session.EventLog(setup.path, setup.frame)
    # An inner piece on the corner, as after pieces were numbered differently.
    log.append(session.Event(session.CONFIRM, (((0, 0), setup.truth[2, 2]),)))
    log.close()
    with pytest.raises(session.SessionError, match="contradict"):
        setup.open()


def test_pieces_found_later_are_guarded_as_well(tmp_path) -> None:
    setup = Setup(tmp_path)
    (first, p), (second, q), (third, r) = list(setup.truth.items())[:3]

    def scans(**fingerprints):
        """A tray with one piece each; replacing a scan moves its piece."""
        place = {"a": 0.0, "b": 500.0}
        pieces = {"A": p.piece, "B": q.piece, "C": r.piece}
        return {
            tray: {"scan": f, "pieces": {pieces[tray]: [place[f], 0, place[f], 9]}}
            for tray, f in fingerprints.items()
        }

    def decide(known, *items):
        log = session.EventLog(setup.path, setup.frame, known)
        for item in items:
            log.append(session.Event(session.CONFIRM, (item,)))
        log.close()
        return log.events

    decide(scans(A="a"), (first, p))
    decide(scans(A="a", B="a", C="a"), (second, q))  # B and C were scanned later
    lines = len(setup.lines())
    with pytest.raises(session.SessionError, match=f"1 pieces .* {q.piece}"):
        decide(scans(A="a", B="b", C="a"))
    # Nothing of C is used yet: it may be replaced, and counts as it is from then on.
    now = scans(A="a", B="a", C="b")
    decide(now)
    assert len(setup.lines()) == lines  # looking changes nothing
    assert len(decide(now, (third, r))) == 3
    assert len(decide(now)) == 3
    with pytest.raises(session.SessionError, match=f"1 pieces .* {r.piece}"):
        decide(scans(A="a", B="a", C="a"))


def test_an_old_session_is_guarded_from_the_next_decision_on(tmp_path) -> None:
    setup = Setup(tmp_path)
    (first, p), (second, q) = list(setup.truth.items())[:2]
    log = session.EventLog(setup.path, setup.frame)  # without places
    log.append(session.Event(session.CONFIRM, ((first, p),)))
    log.close()
    known = {"T": {"scan": "a", "pieces": {p.piece: [0, 0, 0, 9], q.piece: [50, 0, 50, 9]}}}
    log = session.EventLog(setup.path, setup.frame, known)
    log.append(session.Event(session.CONFIRM, ((second, q),)))
    log.close()
    with pytest.raises(session.SessionError, match="2 pieces"):
        session.EventLog(setup.path, setup.frame, {"T": {**known["T"], "scan": "b"}})


def test_opening_an_old_session_guards_the_pieces_in_use(tmp_path) -> None:
    setup = Setup(tmp_path)
    used, unused = (setup.truth[cell].piece for cell in ((0, 0), (0, 1)))
    s = setup.open()  # without places
    s.confirm([(0, 0)])
    s.close()

    def look(scan: str) -> int:
        at = {used: [0, 0, 0, 9], unused: [50, 0, 50, 9]}
        known = {"T": {"scan": scan, "pieces": at}}
        log = session.EventLog(setup.path, setup.frame, known)
        board = bd.Board(setup.frame, setup.kinds, bd.PairTable(setup.scores))
        session.Session(board, setup.steps, log, setup.sides).close()
        return len(setup.lines())

    assert look("") == 3
    assert look("") == 3  # once is enough
    assert look("a") == 4  # now the scan is known as well
    assert look("a") == 4
    with pytest.raises(session.SessionError, match=f"1 pieces .* {used}"):
        look("b")


def test_a_file_that_cannot_be_opened_is_reported(tmp_path) -> None:
    setup = Setup(tmp_path)
    setup.path.mkdir()  # fails for every user, unlike missing permissions
    with pytest.raises(session.SessionError, match="cannot open"):
        setup.open()


def test_a_dropped_result_asks_for_a_new_one(tmp_path) -> None:
    setup = Setup(tmp_path)
    s = setup.open()
    update = resolve(s, setup)
    s.confirm([(0, 0)])  # alone nothing for the solver to do
    assert not s.outdated
    without = [step for step in update.steps if step.cell != (0, 0)]
    assert not s.accept(session.Update(without, update.layout, None))
    assert s.outdated


def test_places_are_stored_once(tmp_path) -> None:
    setup = Setup(tmp_path)
    items = list(setup.truth.items())[:3]
    session_log = session.EventLog(setup.path, setup.frame)
    session_log.append(session.Event(session.CONFIRM, (items[0],)))
    session_log.close()
    known = {"T": {"scan": "a", "pieces": {p.piece: [0, 0, 0, 9] for _, p in items}}}
    session_log = session.EventLog(setup.path, setup.frame, known)
    for item in items[1:]:
        session_log.append(session.Event(session.CONFIRM, (item,)))
    session_log.close()
    actions = [doc.get("action") for doc in setup.lines()]
    assert actions == [None, "confirm", "pieces", "confirm", "confirm"]


def test_a_solver_process_that_cannot_start_is_reported(monkeypatch) -> None:
    def killed(_):
        raise BrokenPipeError("Broken pipe")  # it ended before it had all its data

    monkeypatch.setattr(session.multiprocessing.context.SpawnProcess, "start", killed)
    resolver = session.BackgroundResolver()
    answer = resolver.submit(None)
    with pytest.raises(session.SessionError, match="ended unexpectedly"):
        answer.result()
    resolver.close()
