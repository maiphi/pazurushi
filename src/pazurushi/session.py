"""A building session, without any GUI.

The solver's full solution is shown as a proposal, and the user builds it region by region. Every
decision is a hard constraint for the solver:

- ``confirm``: proposed pieces fit physically; they stay.
- ``place``: a piece put on a cell by hand; it stays as well.
- ``reject``: this piece in this rotation does not belong on this cell.
- ``remove``: takes back that a piece is confirmed, without rejecting it.
- ``undo``: takes back the last decision that still counts.

The decisions are appended to ``session.jsonl`` in the puzzle directory (``EventLog``), and
the state is the result of replaying them. The file lies outside ``work/`` because everything there
can be recomputed at any time, and it keeps rejected placements as labels.

After a decision that contradicts the proposal, ``Session.request`` describes the work for
``Resolver``, which takes seconds and is meant for another process (``start_resolver``).
Alternatives for single cells come at once from a search on the confirmed pieces
(``Session.alternatives``).
"""

import contextlib
import json
import math
import multiprocessing
import os
import signal
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

from pazurushi import assemble, calibrate, filelock, reference, segment, sides, solver
from pazurushi.board import STEP, Board, Cell, Frame, Placement, Prior, neighbour
from pazurushi.puzzle import Puzzle, PuzzleError
from pazurushi.solver import Hypothesis, Step

SESSION_FILE = "session.jsonl"

# Proposals kept for undo; for further steps back the solver starts from its solution.
KEPT_PROPOSALS = 20

# Largest move of a piece in its scan, relative to the distance from its middle to a corner.
SAME_PLACE = 0.25
FORMAT_VERSION = 1

CONFIRM, PLACE, REJECT, REMOVE, UNDO = "confirm", "place", "reject", "remove", "undo"
ACTIONS = frozenset({CONFIRM, PLACE, REJECT, REMOVE, UNDO})
# No decision: a line with the ``places`` of pieces that the file did not know yet.
PIECES = "pieces"

# The pair LLR are refitted on the confirmed seams (from solver.REFIT_MIN_SEAMS on) with every
# request, and at least after this many confirmed pieces.
RECALIBRATE_EVERY = 20

PARAMS = solver.SolverParams(lookahead=True)

Item = tuple[Cell, Placement]


class SessionError(PuzzleError):
    """The session file cannot be used."""


class InvalidMove(Exception):
    """The decision contradicts the shape of the pieces or an earlier decision."""


# --- decisions and their log -----------------------------------------------------------------


@dataclass(frozen=True)
class Event:
    action: str
    items: tuple[Item, ...] = ()
    time: str = ""  # local time with UTC offset, ISO 8601

    def to_dict(self) -> dict:
        doc: dict = {"time": self.time, "action": self.action}
        if self.items:
            doc["items"] = [
                {"piece": p.piece, "cell": list(cell), "rotation": p.rotation}
                for cell, p in self.items
            ]
        return doc

    @staticmethod
    def from_dict(doc: dict) -> "Event":
        if doc["action"] not in ACTIONS:
            raise ValueError(f"unknown action {doc['action']!r}")
        items = tuple(
            ((int(i["cell"][0]), int(i["cell"][1])), Placement(i["piece"], int(i["rotation"])))
            for i in doc.get("items", [])
        )
        return Event(doc["action"], items, doc.get("time", ""))


@dataclass
class Decisions:
    """What the user has decided so far."""

    confirmed: dict[Cell, Placement] = field(default_factory=dict)
    rejected: set[Item] = field(default_factory=set)

    def apply(self, event: Event) -> None:
        for cell, placement in event.items:
            if event.action in (CONFIRM, PLACE):
                # A piece exists only once.
                for other in [c for c, p in self.confirmed.items() if p.piece == placement.piece]:
                    del self.confirmed[other]
                self.confirmed[cell] = placement
                self.rejected.discard((cell, placement))
            else:
                if self.confirmed.get(cell) == placement:
                    del self.confirmed[cell]
                if event.action == REJECT:
                    self.rejected.add((cell, placement))


def effective(events: Iterable[Event]) -> list[Event]:
    """The events that still count: every undo cancels the last one before it."""
    out: list[Event] = []
    for event in events:
        if event.action != UNDO:
            out.append(event)
        elif out:
            out.pop()
    return out


def replay(events: Iterable[Event]) -> Decisions:
    decisions = Decisions()
    for event in effective(events):
        decisions.apply(event)
    return decisions


def places(scans: dict[str, str], pieces, all_sides) -> dict:
    """Which piece a name means: per scan its fingerprint, and per piece its centroid and first
    corner, to which the rotations refer. Sides or pieces with another number are noticed."""
    corner = {ps.id: ps.corners[0] for ps in all_sides}
    out: dict = {}
    for p in pieces:
        if p.id not in corner:
            continue
        scan = out.setdefault(p.tray, {"scan": scans.get(p.tray, ""), "pieces": {}})
        first = corner[p.id] + p.bbox[:2]
        scan["pieces"][p.id] = [round(float(v), 1) for v in (*p.centroid, *first)]
    return out


def _moved(before: dict, now: dict, used: set[str]) -> list[str]:
    """The used pieces that are not the same any more (see ``places``)."""
    out = []
    for tray, scan in before.items():
        other = now.get(tray, {"scan": "", "pieces": {}})
        replaced = scan["scan"] and other["scan"] and scan["scan"] != other["scan"]
        for pid in used & scan["pieces"].keys():
            x, y, cx, cy = scan["pieces"][pid]
            u, v, cu, cv = other["pieces"].get(pid, [math.inf] * 4)
            tolerance = SAME_PLACE * math.dist((x, y), (cx, cy))
            if (
                replaced
                or max(math.dist((x, y), (u, v)), math.dist((cx, cy), (cu, cv))) > tolerance
            ):
                out.append(pid)
    return sorted(out)


def _unknown(before: dict, now: dict) -> dict:
    """The part of the places ``now`` that is missing ``before`` or different there."""
    changed = set(_moved(before, now, {pid for scan in now.values() for pid in scan["pieces"]}))
    out = {}
    for tray, scan in now.items():
        known = before.get(tray, {"pieces": {}})["pieces"]
        new = {p: at for p, at in scan["pieces"].items() if p not in known or p in changed}
        if new or (scan["scan"] and not before[tray]["scan"]):  # its fingerprint is new
            out[tray] = {"scan": scan["scan"], "pieces": new}
    return out


def _check_places(places: dict) -> None:
    """Raise if this is not what ``places`` returns."""
    for scan in places.values():
        if not isinstance(scan["scan"], str):
            raise ValueError("invalid fingerprint of a scan")
        for at in scan["pieces"].values():
            if len([float(v) for v in at]) != 4:
                raise ValueError("the place of a piece needs 4 numbers")


class EventLog:
    """Append-only session file. The first line holds the version, the grid the cells refer to
    and the ``places`` of the pieces. Pieces that were found or scanned again since then follow in
    a line of their own before the next event. The file is created with the first event, and locked
    while the log is open."""

    def __init__(self, path: Path, frame: Frame, pieces: dict | None = None):
        self.path = path
        self.frame = frame
        self.pieces = pieces or {}
        self.events: list[Event] = []
        self._places: dict = {}  # as stored
        self._unrecorded: dict = {}  # to be stored before the next event
        self._file = None
        if path.exists():
            self._open()

    def _open(self) -> None:
        # Without a buffer: what could not be written must not follow later.
        try:
            file = self.path.open("r+b", buffering=0)
        except OSError as e:
            raise SessionError(f"cannot open {self.path}: {e.strerror}") from None
        try:
            filelock.lock(file)
        except OSError:
            file.close()
            raise SessionError(f"{self.path} is in use by another session") from None
        self._file = file
        try:
            self._read()
        except (SessionError, OSError):
            self.close()
            raise

    def _read(self) -> None:
        data = self._file.read()
        # A line without a line break was cut off while it was written.
        complete = data[: data.rfind(b"\n") + 1]
        for number, line in enumerate(complete.splitlines(), 1):
            try:
                doc = json.loads(line)
                if number == 1:
                    self._check_header(doc)
                elif doc["action"] == PIECES:
                    self._learn(doc["pieces"])
                else:
                    self.events.append(Event.from_dict(doc))
            except (ValueError, KeyError, TypeError, IndexError, AttributeError) as e:
                raise SessionError(f"{self.path}:{number}: {e}") from None
        moved = _moved(self._places, self.pieces, self._used()) if self.pieces else []
        if moved:
            raise SessionError(
                f"{self.path}: {len(moved)} pieces are not those of this session any more, e.g. "
                f"{moved[0]} (scans replaced or pieces numbered differently?). Move the file away "
                "to start a new session"
            )
        if len(complete) < len(data):
            self._file.truncate(len(complete))
        self._file.seek(len(complete))
        if complete:
            # Not written yet: the session may still turn out to contradict these pieces.
            self._unrecorded = _unknown(self._places, self.pieces)
        else:
            self._write_header()

    def _check_header(self, doc: dict) -> None:
        if doc.get("version") != FORMAT_VERSION:
            raise ValueError(f"unsupported format version {doc.get('version')}")
        size = (self.frame.rows, self.frame.cols)
        if (doc["rows"], doc["cols"]) != size:
            raise ValueError(
                f"made for a grid of {doc['rows']} x {doc['cols']}, not {size[0]} x {size[1]}"
            )
        self._places = doc.get("pieces", {})  # not in files of older versions
        _check_places(self._places)

    def _used(self) -> set[str]:
        return {p.piece for event in self.events for _, p in event.items}

    def _learn(self, places: dict) -> None:
        _check_places(places)
        for tray, scan in places.items():
            stored = self._places.setdefault(tray, {"scan": "", "pieces": {}})
            stored["scan"] = scan["scan"] or stored["scan"]
            stored["pieces"] |= scan["pieces"]

    def _write_header(self) -> None:
        size = {"rows": self.frame.rows, "cols": self.frame.cols}
        self._write({"version": FORMAT_VERSION, **size, "pieces": self.pieces})

    def _write(self, doc: dict) -> None:
        """Writes the whole line or nothing."""
        start = self._file.tell()
        data = json.dumps(doc).encode() + b"\n"
        try:
            while data:
                data = data[self._file.write(data) :]
            os.fsync(self._file.fileno())
        except OSError:
            # If this fails as well, the next line replaces the rest of this one.
            self._file.seek(start)
            with contextlib.suppress(OSError):
                self._file.truncate(start)
            raise

    def _record(self) -> None:
        if self._unrecorded:
            self._write({"action": PIECES, "pieces": self._unrecorded})
            self._learn(self._unrecorded)
            self._unrecorded = {}

    def guard(self) -> None:
        """Store the places of pieces that are in use without one, as in files of older versions.
        Only when nothing in the session contradicts them."""
        used = self._used()
        for tray, scan in self._unrecorded.items():
            known = self._places.get(tray, {"scan": "", "pieces": {}})
            if used & scan["pieces"].keys() or (
                not known["scan"] and used & known["pieces"].keys()
            ):
                # Otherwise before the next event.
                with contextlib.suppress(OSError):
                    self._record()
                return

    def append(self, event: Event) -> None:
        if self._file is None:
            self.path.touch(exist_ok=False)
            try:
                self._open()
            except OSError:
                self.path.unlink()
                raise
        self._record()
        self._write(event.to_dict())
        self.events.append(event)

    def close(self) -> None:
        if self._file is not None:
            filelock.unlock(self._file)
            self._file.close()
            self._file = None


# --- solving in the background ---------------------------------------------------------------


@dataclass(frozen=True)
class Request:
    """Everything the resolver needs to know about the state of the session."""

    steps: list[Step]
    confirmed: dict[Cell, Placement]
    rejected: frozenset[Item]


@dataclass(frozen=True)
class Update:
    steps: list[Step]
    layout: assemble.Layout
    # Refitted pair LLR in the order of the pair table, None: as loaded. Only the numbers: millions
    # of side keys would block the interface while they are received.
    llr: np.ndarray | None


class Resolver:
    """Adapts the solution to the decisions and fits the poses of the pieces."""

    def __init__(
        self,
        board: Board,
        fitter: assemble.SeamFitter,
        all_sides,
        recalibrate: calibrate.Recalibrator,
        params: solver.SolverParams = PARAMS,
    ):
        self._board = board
        self._params = params
        self._sides = all_sides
        self._llr = board.table.values
        self._fitter = fitter
        self._recalibrate = recalibrate

    def resolve(self, request: Request) -> Update:
        confirmed = self._board.empty_copy()
        for cell, placement in request.confirmed.items():
            confirmed.place(cell, placement)
        llr = self._recalibrate.values(confirmed.pairs())
        self._board.table.set_values(self._llr if llr is None else llr)
        result = solver.resolve(
            self._board, request.steps, request.confirmed, request.rejected, self._params
        )
        layout = assemble.layout(result.board, self._fitter.seams(result.board), self._sides)
        return Update(result.steps, layout, llr)


def _serve(connection: Connection, args: tuple) -> None:
    """Main loop of the resolver process: requests in, updates or exceptions out."""
    # Ctrl-C in the terminal reaches the whole process group; the parent decides when to stop.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    resolver = Resolver(*args)
    while True:
        try:
            request = connection.recv()
        except EOFError:
            return
        try:
            answer = resolver.resolve(request)
        except Exception as e:  # reported to the user by the parent
            answer = e
        connection.send(answer)


class BackgroundResolver:
    """A ``Resolver`` in a process of its own, one request at a time. A thread talks to the
    process, so that neither its start nor large messages block the caller."""

    def __init__(self, *args):
        # Not forked: OpenCV's and the GUI's threads may be running already.
        context = multiprocessing.get_context("spawn")
        self._connection, self._remote = context.Pipe()
        self._process = context.Process(target=_serve, args=(self._remote, args), daemon=True)
        self._thread = ThreadPoolExecutor(1)
        self._started = self._thread.submit(self._start)

    def _start(self) -> None:
        self._process.start()
        # Only the child holds this end now: if it dies, ``recv`` fails instead of waiting.
        self._remote.close()

    def _ask(self, request: Request) -> Update:
        self._started.result()
        self._connection.send(request)
        answer = self._connection.recv()
        if isinstance(answer, Exception):
            raise answer
        return answer

    def submit(self, request: Request) -> "Future[Update]":
        return self._thread.submit(self._ask, request)

    def close(self) -> None:
        """Stops a running request: its result is not needed any more."""
        self._started.result()
        self._process.terminate()
        self._process.join()
        self._thread.shutdown(cancel_futures=True)
        self._connection.close()


# --- orientation -----------------------------------------------------------------------------


def _turned_cell(cell: Cell, frame: Frame) -> Cell:
    return frame.rows - 1 - cell[0], frame.cols - 1 - cell[1]


def _turned_placement(p: Placement) -> Placement:
    return Placement(p.piece, (p.rotation + 2) % 4)


def turned_steps(steps: list[Step], frame: Frame) -> list[Step]:
    """The solution turned by 180 degrees."""
    return [
        replace(
            s,
            cell=_turned_cell(s.cell, frame),
            placement=_turned_placement(s.placement),
            alternatives=[
                replace(a, placement=_turned_placement(a.placement)) for a in s.alternatives
            ],
        )
        for s in steps
    ]


def oriented(
    steps: list[Step], prior: Prior | None, confirmed: dict[Cell, Placement], frame: Frame
) -> tuple[list[Step], Prior | None]:
    """Without a reference image the solver may return the puzzle upside down. Turn the solution
    and the prior like the confirmed pieces, or without any the solution like the prior."""
    if frame.border != {(d + 2) % 4 for d in frame.border}:
        return steps, prior  # an open edge fixes the orientation

    def agreement(a: dict[Cell, Placement], b: dict[Cell, Placement]) -> int:
        return sum(b.get(cell) == p for cell, p in a.items())

    def like(goal: dict[Cell, Placement], cells: dict[Cell, Placement]) -> bool:
        """Whether ``cells`` agree better with ``goal`` after a turn."""
        turned = {_turned_cell(c, frame): _turned_placement(p) for c, p in cells.items()}
        return agreement(goal, turned) > agreement(goal, cells)

    def claims(prior: Prior) -> dict[Cell, Placement]:
        # The most reliable piece of a cell last, so that it stays.
        located = sorted(prior.located.items(), key=lambda i: i[1].reliability)
        return {p.cell: Placement(pid, p.rotation) for pid, p in located}

    if prior is not None and confirmed and like(confirmed, claims(prior)):
        prior = prior.rotated(frame.rows).rotated(frame.cols)
    goal = confirmed or (claims(prior) if prior is not None else {})
    if like(goal, {s.cell: s.placement for s in steps}):
        steps = turned_steps(steps, frame)
    return steps, prior


# --- the session -----------------------------------------------------------------------------


class Session:
    """State of a building session: the decisions, the proposal for all other cells and the poses
    of the pieces. Decisions that the shape of the pieces rules out raise ``InvalidMove``."""

    def __init__(
        self,
        board: Board,
        steps: list[Step],
        log: EventLog,
        all_sides,
        margin: frozenset[str] = frozenset(),
    ):
        """``board``: empty, with frame, scores and prior; ``steps``: the solver's solution;
        ``margin``: pieces of the plain margin, which are built last."""
        self.margin = margin
        self.log = log
        self.decisions = replay(log.events)
        steps, prior = oriented(steps, board.prior, self.decisions.confirmed, board.frame)
        self.base = Board(board.frame, board.kinds, board.table, board.params, prior=prior)
        self.frame = board.frame
        self.sides = {ps.id: ps for ps in all_sides}
        unknown = {
            p.piece for event in log.events for _, p in event.items if p.piece not in board.kinds
        }
        if unknown:
            raise SessionError(f"{log.path}: unknown pieces: {', '.join(sorted(unknown)[:5])}")
        try:
            self._check(tuple(self.decisions.confirmed.items()))
        except InvalidMove as e:
            raise SessionError(
                f"{log.path}: the confirmed pieces contradict each other, probably because the "
                f"pieces are numbered differently now: {e}"
            ) from None
        log.guard()
        self._solution = list(steps)
        # Results of the resolver with the decisions they are for, each with more than the one
        # before.
        self._proposals: list[tuple[list[Event], list[Step]]] = []
        self._requested: list[Event] = []
        self.steps: dict[Cell, Step] = {s.cell: s for s in steps}
        self.layout = assemble.layout(self.base, [], all_sides)
        self._llr = board.table.values
        self._refitted = False
        # Alternatives are judged by the confirmed pieces only.
        live = self.base.empty_copy()
        live.table = board.table.copy()
        self._search = solver.Search(live, PARAMS)
        # Whether the solver has to look at the decisions again; at the start for the poses.
        self._outdated = True
        self._confirmed_at_request = 0
        self._sync()

    # --- reading ---

    @property
    def confirmed(self) -> dict[Cell, Placement]:
        return self.decisions.confirmed

    @property
    def outdated(self) -> bool:
        return self._outdated

    @property
    def can_undo(self) -> bool:
        return bool(effective(self.log.events))

    def placement(self, cell: Cell) -> Placement | None:
        """The confirmed or proposed piece on a cell."""
        step = self.steps.get(cell)
        return self.confirmed.get(cell) or (step.placement if step else None)

    def placements(self) -> dict[Cell, Placement]:
        return {c: s.placement for c, s in self.steps.items()} | self.confirmed

    def cell_of(self, piece: str) -> Cell | None:
        return next((c for c, p in self.placements().items() if p.piece == piece), None)

    def confidence(self, cell: Cell) -> float:
        """Confidence of a proposal when it was made; nan if there is none."""
        step = self.steps.get(cell)
        return step.confidence if step else math.nan

    def pose(self, cell: Cell, placement: Placement) -> assemble.Pose:
        return self.layout.pose(cell, placement, self.sides[placement.piece])

    def alternatives(self, cell: Cell, limit: int = 8) -> list[Hypothesis]:
        """The best placements for a cell that is not confirmed, judged by its confirmed
        neighbours; by the proposed ones if it has none."""
        if cell in self.confirmed or not self.frame.contains(cell):
            return []
        with self._neighbours(cell):
            return self._search.hypotheses(cell)[:limit]

    def rotations(self, cell: Cell, piece: str) -> list[int]:
        """Rotations in which a piece can lie on a cell, best first, judged by the same
        neighbours as the alternatives."""
        fits = []
        with self._neighbours(cell, piece):
            board = self._search.board
            # The piece and the cell must be free for the score.
            own = board.where.get(piece)
            taken = {c: board.remove(c) for c in {own, cell} if c in board.cells}
            for r in range(4):
                llr = board.placement_llr(cell, Placement(piece, r))
                if llr > -math.inf:
                    fits.append((llr, r))
            for c, p in taken.items():
                board.place(c, p)
        return [r for _, r in sorted(fits, key=lambda f: -f[0])]

    @contextmanager
    def _neighbours(self, cell: Cell, without: str | None = None) -> Iterator[None]:
        """Proposed neighbours on the live board if the cell has no confirmed ones."""
        search = self._search
        borrowed = []
        if not search.board.occupied_neighbours(cell):
            for d in STEP:
                n = neighbour(cell, d)
                step = self.steps.get(n)
                if step is None or step.placement.piece in (without, *search.board.where):
                    continue
                search.place(n, step.placement)
                borrowed.append(n)
        try:
            yield
        finally:
            for n in borrowed:
                search.remove(n)

    def next_cell(self, near: Cell) -> Cell | None:
        """The proposal to build next: the motif before the plain margin, then most confirmed
        neighbours, then closest to ``near``."""
        confirmed = self._search.board
        return min(
            (c for c in self.steps if c not in self.confirmed),
            key=lambda c: (
                self.steps[c].placement.piece in self.margin,
                -confirmed.occupied_neighbours(c),
                math.dist(c, near),
                c,
            ),
            default=None,
        )

    # --- decisions ---

    def confirm(self, cells: Iterable[Cell]) -> int:
        """The proposed pieces on these cells fit. Returns how many were not confirmed yet."""
        items = tuple(
            (c, self.steps[c].placement)
            for c in sorted(set(cells))
            if c not in self.confirmed and c in self.steps
        )
        if items:
            self._check(items)
            self._decide(Event(CONFIRM, items))
        return len(items)

    def place(self, cell: Cell, placement: Placement) -> None:
        """Put a piece on a cell by hand, wherever it was before."""
        if self.confirmed.get(cell) == placement:
            return
        self._check(((cell, placement),))
        self._decide(Event(PLACE, ((cell, placement),)))

    def reject(self, cell: Cell, placement: Placement | None = None) -> None:
        """This piece, by default the one on the cell, does not belong there."""
        placement = placement or self.placement(cell)
        if placement is not None and (cell, placement) not in self.decisions.rejected:
            self._decide(Event(REJECT, ((cell, placement),)))

    def remove(self, cells: Iterable[Cell]) -> int:
        """The pieces on these cells are not confirmed any more. Returns how many were."""
        items = tuple((c, self.confirmed[c]) for c in sorted(set(cells)) if c in self.confirmed)
        if items:
            self._decide(Event(REMOVE, items))
        return len(items)

    def undo(self) -> bool:
        if not self.can_undo:
            return False
        self._decide(Event(UNDO))
        return True

    def _check(self, items: tuple[Item, ...]) -> None:
        """Side kinds against the border and the confirmed neighbours. A confirmed piece in the
        way would silently vanish, so its cell has to be cleared first."""
        moved = {p.piece for _, p in items}
        around = {c: p for c, p in self.confirmed.items() if p.piece not in moved}
        for cell, placement in items:
            if not self.frame.contains(cell):
                raise InvalidMove("outside the puzzle")
            if cell in around:
                raise InvalidMove(f"{around[cell].piece} is confirmed on this cell")
            if self.base.edge_llr(cell, placement) == -math.inf:
                raise InvalidMove(f"flat sides of {placement.piece} do not match the border here")
            around[cell] = placement
        for cell, placement in items:
            for d in STEP:
                other = around.get(neighbour(cell, d))
                if other and self.base.seam_llr(placement, d, other) == -math.inf:
                    raise InvalidMove(
                        f"{placement.piece} and its neighbour {other.piece} do not interlock"
                    )

    def _decide(self, event: Event) -> None:
        event = replace(event, time=datetime.now().astimezone().isoformat(timespec="seconds"))
        self.log.append(event)
        self.decisions = replay(self.log.events)
        self._sync()
        # Confirming the proposal as it is changes nothing for the solver.
        if event.action != CONFIRM:
            self._outdated = True
        if len(self.confirmed) - self._confirmed_at_request >= RECALIBRATE_EVERY:
            self._outdated = True

    def _sync(self) -> None:
        """Bring the proposal and the live search in line with the decisions."""
        where = {p.piece: c for c, p in self.confirmed.items()}
        for cell, step in list(self.steps.items()):
            p = step.placement
            if (
                self.confirmed.get(cell, p) != p
                or where.get(p.piece, cell) != cell
                or (cell, p) in self.decisions.rejected
            ):
                del self.steps[cell]
        search = self._search
        for cell, p in list(search.board.cells.items()):
            if self.confirmed.get(cell) != p:
                search.remove(cell)
        for cell, p in self.confirmed.items():
            if cell not in search.board.cells:
                search.place(cell, p)
        search.set_excluded(self.decisions.rejected)

    # --- background work ---

    def request(self) -> Request:
        """The work for the resolver. The session counts as up to date from here on, until the
        next decision."""
        self._outdated = False
        self._confirmed_at_request = len(self.confirmed)
        events = effective(self.log.events)
        # Not from the current proposal, which may still contain the consequences of a decision
        # that was undone, but from the last one whose decisions all count. The solver's solution
        # alone would do as well, but with every decision there is more to repair.
        while self._proposals and self._proposals[-1][0] != events[: len(self._proposals[-1][0])]:
            self._proposals.pop()
        steps = self._proposals[-1][1] if self._proposals else self._solution
        self._requested = events
        return Request(steps, dict(self.confirmed), frozenset(self.decisions.rejected))

    def accept(self, update: Update) -> bool:
        """Take over a result. Decisions made in the meantime win: a result that contradicts them
        is dropped, and the session stays outdated."""
        self._proposals = [*self._proposals, (self._requested, update.steps)][-KEPT_PROPOSALS:]
        self._use_llr(update.llr)
        cells = {s.cell: s.placement for s in update.steps}
        if any(cells.get(c) != p for c, p in self.confirmed.items()) or any(
            cells.get(c) == p for c, p in self.decisions.rejected
        ):
            self._outdated = True
            return False
        self.steps = {s.cell: s for s in update.steps}
        self.layout = update.layout
        return True

    def fit(self, fitter: assemble.SeamFitter) -> None:
        """Fit the poses at the start. Without any decision nothing is left for the resolver."""
        board = self.base.empty_copy()
        for cell, placement in self.placements().items():
            board.place(cell, placement)
        fitter.fit_ahead(board)
        self.layout = assemble.layout(board, fitter.seams(board), list(self.sides.values()))
        if not self.confirmed and not self.decisions.rejected:
            self._outdated = False

    def _use_llr(self, llr: np.ndarray | None) -> None:
        if llr is None and not self._refitted:
            return
        self._search.board.table.set_values(self._llr if llr is None else llr)
        self._search.reset()
        self._refitted = llr is not None

    def close(self) -> None:
        self.log.close()


@dataclass
class Workspace:
    """A session with the data a user interface needs next to it."""

    puzzle: Puzzle
    session: Session
    pieces: dict[str, segment.Piece]
    resolver_args: tuple

    def start_resolver(self) -> BackgroundResolver:
        return BackgroundResolver(*self.resolver_args)


def open_workspace(puzzle: Puzzle, use_reference: bool = True) -> Workspace:
    """Load the results of all phases and continue the session of the puzzle, if there is one."""
    pieces = segment.load(puzzle)
    all_sides = sides.load(puzzle)
    scores = calibrate.load_scores(puzzle)
    model = calibrate.load_model(puzzle.work_dir / calibrate.MODEL_FILE)
    stored = solver.load(puzzle)
    frame, steps = stored.frame, stored.steps
    prior = reference.load_prior(puzzle, frame) if use_reference else None
    if prior is not None:
        prior = prior.shifted(*stored.shift, frame)
    board = Board.create(frame, all_sides, scores, prior=prior)
    recalibrate = calibrate.Recalibrator(scores, model.features, model.reg, solver.REFIT_MIN_SEAMS)
    if stored.margin:
        # As in the second stage of the solver.
        motif = [s for s in steps if s.placement.piece not in stored.margin]
        llr = recalibrate(solver.sure_seams(board, motif))
        if llr is not None:
            board.table.set_llr(llr)
    known = places(segment.scan_fingerprints(puzzle), pieces, all_sides)
    log = EventLog(puzzle.root / SESSION_FILE, frame, known)
    session = Session(board, steps, log, all_sides, stored.margin)
    fitter = assemble.SeamFitter(pieces, all_sides)
    session.fit(fitter)
    params = PARAMS if puzzle.solve.blocks else replace(PARAMS, block_tries=0)
    return Workspace(
        puzzle,
        session,
        {p.id: p for p in pieces},
        (session.base, fitter, all_sides, recalibrate, params),
    )
