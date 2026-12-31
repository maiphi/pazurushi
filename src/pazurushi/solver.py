"""Solver.

Start with a corner piece in its cell (the top left one, unless the puzzle is a segment with
open edges), then repeatedly fill the frontier cell whose best hypothesis is most certain. A
hypothesis is a free piece with a rotation on an empty cell, scored by ``Board.placement_llr``
(side constraints plus the LLR of the seams to all occupied neighbours). The confidence of a
cell's best hypothesis is its posterior under "exactly one free piece belongs here": a softmax
over all hypotheses of the cell, comparable across cells with different numbers of occupied
neighbours.

Only pieces among the stored candidates of an occupied neighbour's facing side are scored
explicitly. Every other free piece would get the floor LLR on that seam; they enter the
softmax as one lump (count times the floor), which slightly overestimates their weight.

Without a reference image the solution is defined only up to turning the whole puzzle by
180 degrees (90 for square grids): of the four corners only two can end up top left. The
greedy run is therefore started from every corner piece and the run with the highest total
LLR is kept.

If pieces are missing, "this cell stays empty" competes with the pieces (``Board.hole_llr``). It
is never placed: it lowers the confidence of pieces that fit badly, so the holes are left over
at the end.

The greedy run never takes a piece back, so one wrong piece leaves a trail: it is missing at its
own cell, where another wrong piece ends up. ``improve`` therefore takes out all pieces at bad
seams and around unfilled cells and fills the gaps again, as long as the result gets better.

``resolve`` adapts a full solution to the decisions of a user (``Constraints``): confirmed pieces
stay where they are and rejected placements are not used again.

``assist`` runs the assisted mode against a simulated user (ground truth) and counts the
suggestions the user had to reject.
"""

import heapq
import math
import multiprocessing
import os
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from itertools import repeat
from pathlib import Path

import numpy as np

from pazurushi import displaced, store
from pazurushi import sides as sides_mod
from pazurushi.board import (
    DOUBT_UNIT,
    STEP,
    WEIGHT_UNIT,
    Board,
    Cell,
    Frame,
    PairTable,
    Placement,
    neighbour,
    piece_class,
)
from pazurushi.puzzle import Puzzle, PuzzleError

SOLUTION_FILE = "solution.json"
FORMAT_VERSION = 1
# Below this number of pieces, starting worker processes for the corner starts does not pay off.
PARALLEL_MIN_PIECES = 100
# Bad seams up to this many cells from a change can be its consequence (``improve``).
CHANGE_REACH = 3


@dataclass
class Hypothesis:
    placement: Placement
    llr: float  # placement LLR (seams to occupied neighbours)
    score: float = 0.0  # llr plus lookahead evidence
    confidence: float = 0.0


@dataclass
class Step:
    cell: Cell
    placement: Placement
    llr: float
    confidence: float
    alternatives: list[Hypothesis]


@dataclass
class Result:
    board: Board
    steps: list[Step]
    method: str
    # Cells left empty: no free piece fits, or the pieces ran out (missing pieces).
    unfilled: list[Cell] = field(default_factory=list)
    # Solved in stages: pieces of the plain margin, and by how many cells (rows, columns) the
    # placements in the reference had to be moved.
    margin: frozenset[str] = frozenset()
    shift: tuple[int, int] = (0, 0)
    # By how much the total LLR beats the solution with the second best shift.
    shift_lead: float | None = None
    # Blocks of pieces that were moved as a whole.
    moved: list["MovedBlock"] = field(default_factory=list)


@dataclass(frozen=True)
class MovedBlock:
    pieces: int
    # Cell of one of the pieces before and after.
    start: Cell
    end: Cell
    # Gain in total LLR.
    gain: float


@dataclass(frozen=True)
class SolverParams:
    alternatives: int = 3  # alternatives stored per step
    lookahead: bool = False
    # Hypotheses per cell (best by placement LLR) refined by the lookahead.
    lookahead_top: int = 10
    # An empty neighbour of the cell enters the lookahead if, with the hypothesis placed, it has
    # at least this many occupied neighbours (2: it closes a corner, i.e. a 2x2 loop).
    loop_neighbours: int = 2
    # Factor on the lookahead term.
    lookahead_weight: float = 0.5
    # Where no loop has a single unknown cell (e.g. along the frame), loops with two unknown
    # cells: the best ``deep_top`` pieces for the cell next to the hypothesis are tried.
    lookahead_deep: bool = True
    deep_top: int = 5
    # Extra factor on the term of loops with two unknown cells (noisier than single ones).
    deep_weight: float = 1.0
    # Improvement rounds (``improve``): pieces at seams with a lower LLR are taken out, trying
    # the thresholds in this order. Empty: no improvement.
    improve_below: tuple[float, ...] = (-6.0, -3.0)
    # If that no longer helps, pieces up to this many cells around are taken out as well, in this
    # order: a block of pieces that fit each other but lie some cells off is only held by a few
    # bad seams at its border.
    improve_reach: tuple[int, ...] = (1, 2)
    # At last, whole blocks of pieces are moved (``displaced``), starting this many cells around
    # seams below the lower threshold. So many of the most promising movements are tried (0: none).
    block_reach: int = 2
    block_tries: int = 20
    # Lowest gain in total LLR. The right movements on a map of 4560 pieces gained 44 or more,
    # others up to 9: these only exchanged pieces of the same shape.
    block_gain: float = 20.0
    # Only the best runs of all corner starts are improved. Runs from a bad start have hundreds of
    # doubtful cells: improving them takes minutes, and on the 1000 piece map none caught up.
    improve_starts: int = 2
    # Cells whose best hypothesis is less certain stay empty. Only useful where the pieces of some
    # cells are known to be missing (``solve_core``).
    min_confidence: float = 0.0


@dataclass(frozen=True)
class Constraints:
    """Decisions of the user that the solver must not change."""

    locked: frozenset[Cell] = frozenset()  # cells whose piece stays
    excluded: frozenset[tuple[Cell, Placement]] = frozenset()  # rejected placements


NO_CONSTRAINTS = Constraints()


# Kind of the side that joins a side.
PARTNER_KIND = {sides_mod.TAB: sides_mod.BLANK, sides_mod.BLANK: sides_mod.TAB}


class Candidates:
    """Partner sides per side key from the board's pair table, best first, and which pieces fit
    the side kinds of a cell in which rotations. Looked up when needed: a session gets new LLR
    after every few decisions, but only looks at some cells."""

    def __init__(self, board: Board):
        self._table = board.table
        self._partners: dict[str, tuple[dict[str, float], dict[str, None]]] = {}
        self.keys = {pid: [f"{pid}/{i}" for i in range(4)] for pid in board.kinds}
        self._kinds = board.kinds
        self._turns: dict[tuple[str | None, ...], dict[str, list[int]]] = {}

    def partners(self, side: str) -> tuple[dict[str, float], dict[str, None]]:
        """LLR per partner of a side, and the pieces of the partners without repetition."""
        found = self._partners.get(side)
        if found is None:
            stored = self._table.partners(side)
            found = self._partners[side] = (
                {key: llr for llr, key in stored},
                dict.fromkeys(key.split("/")[0] for _, key in stored),
            )
        return found

    @staticmethod
    def of(board: Board) -> "Candidates":
        """The candidates of a board, shared by all boards with the same pair table."""
        cached = board.table.cached
        if cached is None or cached._kinds is not board.kinds:
            cached = board.table.cached = Candidates(board)
        return cached

    def turns(self, need: tuple[str | None, ...]) -> dict[str, list[int]]:
        """Rotations of every piece whose sides have the needed kinds (per direction; None: any
        kind but flat)."""
        if need not in self._turns:
            # Thousands of pieces share a few dozen combinations of kinds.
            fits = {
                kinds: [
                    r
                    for r in range(4)
                    if all(
                        kinds[(d - r) % 4] == kind
                        if kind is not None
                        else kinds[(d - r) % 4] != sides_mod.FLAT
                        for d, kind in enumerate(need)
                    )
                ]
                for kinds in set(map(tuple, self._kinds.values()))
            }
            self._turns[need] = {pid: fits[tuple(kinds)] for pid, kinds in self._kinds.items()}
        return self._turns[need]


class FreePieces:
    """Totals over the free pieces per class (number of flat sides), kept up to date by a
    ``Search``: how many are not located by the prior, the summed doubt of the others, and by cell
    the summed weight of those the prior has a fit for at every cell."""

    def __init__(self, board: Board):
        self.classes = board.classes
        self.doubt = {} if board.prior is None else board.prior.doubt
        self.unlocated = dict.fromkeys(board.free, 0)
        self.doubts = dict.fromkeys(board.free, 0)
        self.located = dict.fromkeys(board.free, 0)
        self.fits = None if board.prior is None else board.prior.fits
        self.fitted = dict.fromkeys(board.free, 0)
        self.weights = {}
        if self.fits is not None:
            shape = self.fits.llr.shape[1:3]
            self.weights = {n: np.zeros(shape, np.int64) for n in board.free}
        for pieces in board.free.values():
            for pid in pieces:
                self.add(pid)

    def add(self, pid: str, sign: int = 1) -> None:
        n = self.classes[pid]
        if self.fits is not None and pid in self.fits.row:
            self.fitted[n] += sign
            self.weights[n] += sign * self.fits.weight(pid, n == 0)
            return
        doubt = self.doubt.get(pid)
        if doubt is None:
            self.unlocated[n] += sign
        else:
            self.located[n] += sign
            self.doubts[n] += sign * doubt

    def remove(self, pid: str) -> None:
        self.add(pid, -1)

    def without(
        self, n: int, pieces: Iterable[str], cell: Cell
    ) -> tuple[int, int, float, int, float]:
        """(unlocated pieces, located pieces, their summed doubt, fitted pieces, their summed
        weight on ``cell``) of a class without ``pieces``, which must be free."""
        fitted = self.fitted[n]
        weight = int(self.weights[n][cell]) if fitted else 0
        unlocated, located, doubts = self.unlocated[n], self.located[n], self.doubts[n]
        for pid in pieces:
            if self.classes[pid] != n:
                continue
            if self.fits is not None and pid in self.fits.row:
                fitted -= 1
                weight -= int(self.fits.weight(pid, n == 0)[cell])
                continue
            doubt = self.doubt.get(pid)
            if doubt is None:
                unlocated -= 1
            else:
                located -= 1
                doubts -= doubt
        return unlocated, located, doubts / DOUBT_UNIT, fitted, weight / WEIGHT_UNIT


def placement_scores(
    board: Board, cell: Cell, candidates: Candidates, free: FreePieces
) -> tuple[list[tuple[str, int, float]], float]:
    """Valid placements (piece, rotation, placement LLR) on an empty cell from the stored
    candidates of its occupied neighbours and the located pieces the prior puts there, and the
    log-weight of all other free pieces of the right class (one rotation each, at the floor
    LLR of every seam plus their prior LLR here)."""
    prior, table = board.prior, board.table
    # Pieces with a stored candidate here; a dict keeps their order, so runs are reproducible.
    explicit: dict[str, None] = {}
    if prior is not None:
        explicit.update((pid, None) for pid in prior.at.get(cell, []))
    floor = 0.0
    need: list[str | None] = [None] * 4
    # Direction, LLR of the stored partners of the neighbour's side, and its lowest LLR.
    seams = []
    for d in board.frame.outer_edges(cell):
        if d in board.frame.border:
            need[d] = sides_mod.FLAT
    for d in STEP:
        other = board.cells.get(neighbour(cell, d))
        if other is None:
            continue
        i = other.side((d + 2) % 4)
        key = candidates.keys[other.piece][i]
        need[d] = PARTNER_KIND.get(board.kinds[other.piece][i], "none")
        partners, pieces = candidates.partners(key)
        seams.append((d, partners, table.lowest.get(key, math.inf)))
        explicit.update(pieces)
        floor += table.lowest.get(key, table.global_lowest) - table.floor_margin
    where = board.where
    explicit = {pid: None for pid in explicit if pid not in where}
    out = []
    if board.params.violation_llr == -math.inf:
        # The same as placement_llr, only for the rotations that fit.
        turns = candidates.turns(tuple(need))
        lowest, margin = table.lowest, table.floor_margin
        unlocated_llr = 0.0 if prior is None else prior.unlocated_llr(cell)
        levels = {} if prior is None else prior.levels
        fits_at = None if prior is None else prior.fits
        for pid in explicit:
            fits = turns[pid]
            if not fits:
                continue
            keys = candidates.keys[pid]
            here = elsewhere = unlocated_llr
            turn = -1
            by_turn = None
            if fits_at is not None and pid in fits_at.row:
                by_turn = fits_at.llr[(fits_at.row[pid], *cell)].tolist()
            elif pid in levels:
                here, elsewhere = levels[pid]
                where_located = prior.located[pid]
                if where_located.cell == cell:
                    turn = where_located.rotation
            for r in fits:
                llr = by_turn[r] if by_turn else here if r == turn else elsewhere
                for d, partners, low in seams:
                    own = keys[(d - r) % 4]
                    value = partners.get(own)
                    if value is None:
                        # As PairTable.get for a pair that is not stored.
                        value = min(low, lowest.get(own, math.inf))
                        if value == math.inf:
                            value = table.global_lowest
                        value -= margin
                    llr += value
                out.append((pid, r, llr))
    else:
        for pid in explicit:
            for r in range(4):
                llr = board.placement_llr(cell, Placement(pid, r))
                if llr > -math.inf:
                    out.append((pid, r, llr))
    n = board.frame.flat_sides(cell)
    unlocated, located, doubt, fitted, fit_weight = free.without(n, explicit, cell)
    if unlocated + located + fitted == 0:
        return out, -math.inf
    if prior is None:
        return out, math.log(unlocated) + floor
    # None of these pieces is located here: the same for every rotation, and for all of them
    # that are not located anywhere. Those with a fit for every cell count with the one here.
    weight = unlocated * math.exp(prior.unlocated_llr(cell))
    places = 4 * prior.cells
    weight += doubt * places / (places - 1) + fit_weight
    return out, math.log(weight) + floor if weight > 0 else -math.inf


def enumerate_hypotheses(
    board: Board, cell: Cell, candidates: Candidates, free: FreePieces
) -> tuple[list[Hypothesis], float]:
    """``placement_scores`` as hypotheses (unsorted, without confidence)."""
    scores, lump = placement_scores(board, cell, candidates, free)
    return [Hypothesis(Placement(pid, r), llr, llr) for pid, r, llr in scores], lump


def log_evidence(board: Board, cell: Cell, candidates: Candidates, free: FreePieces) -> float:
    """log of the summed likelihood ratio of all free pieces on an empty cell: how well
    *some* piece fits there (or, with missing pieces, that it is a hole)."""
    scores, lump = placement_scores(board, cell, candidates, free)
    values = [llr for _, _, llr in scores]
    values += [lump, board.hole_llr(cell)]
    top = max(values)
    if top == -math.inf:
        return -math.inf
    return top + math.log(math.fsum(math.exp(v - top) for v in values))


def set_confidences(hyps: list[Hypothesis], lump: float, hole: float = -math.inf) -> None:
    """Softmax of the scores, with the lump of all other pieces and the weight of a missing
    piece in the denominator."""
    if not hyps:
        return
    scores = np.array([h.score for h in hyps])
    top = max(scores.max(), lump, hole)
    if top == -math.inf:
        for h in hyps:
            h.confidence = 0.0
        return
    weights = np.exp(scores - top)
    total = weights.sum() + math.exp(lump - top) + math.exp(hole - top)
    for h, w in zip(hyps, weights, strict=True):
        h.confidence = float(w / total)


class Search:
    """Hypotheses per frontier cell, cached until the neighbourhood changes, with excluded
    placements (rejected by the user) and optional lookahead.

    Lookahead: for the best ``lookahead_top`` hypotheses of a cell, every empty neighbour that
    would then have ``loop_neighbours`` occupied neighbours contributes the log-evidence that
    some free piece fits there with the hypothesis placed, relative to the evidence without
    it. A true placement usually lets a true neighbour close the loop; a wrong one leaves only
    pieces that fit worse. The remaining hypotheses and the lump get the median lookahead term
    of the refined ones (mostly wrong hypotheses); the minimum made the best overconfident.
    """

    def __init__(
        self,
        board: Board,
        params: SolverParams,
        excluded: Iterable[tuple[Cell, Placement]] = (),
    ):
        self.board = board
        self.params = params
        self.excluded = set(excluded)
        self.reset()

    def reset(self) -> None:
        """Start again from the board (after the pair LLR changed, or pieces were removed)."""
        self.candidates = Candidates.of(self.board)
        self.free = FreePieces(self.board)
        self._clear()

    def _clear(self) -> None:
        self.cache: dict[Cell, tuple[list[Hypothesis], float]] = {}
        # Cells whose best hypotheses use a piece.
        self._users: dict[str, set[Cell]] = defaultdict(set)
        # Only determined for ``best``.
        self._frontier: set[Cell] | None = None
        # Frontier cells without cached hypotheses, and the others by certainty. Entries of the
        # heap are out of date if the cell has other cached hypotheses by now.
        self._pending: set[Cell] = set()
        self._heap: list[tuple] = []

    def hypotheses(self, cell: Cell) -> list[Hypothesis]:
        """Hypotheses for an empty cell, best first, with confidences."""
        if cell not in self.cache:
            hyps, lump = enumerate_hypotheses(self.board, cell, self.candidates, self.free)
            hyps = [h for h in hyps if (cell, h.placement) not in self.excluded]
            if self.params.lookahead and hyps:
                lump += self._lookahead(cell, hyps)
            # A hole changes nothing for the neighbouring cells: no lookahead term.
            set_confidences(hyps, lump, self.board.hole_llr(cell))
            hyps.sort(key=lambda h: -h.score)
            self.cache[cell] = (hyps, lump)
            for h in hyps[: self.params.lookahead_top]:
                self._users[h.placement.piece].add(cell)
            if hyps:
                h = hyps[0]
                key = (-h.confidence, -self.board.occupied_neighbours(cell), -h.score, cell)
                heapq.heappush(self._heap, (*key, id(hyps), hyps))
        return self.cache[cell][0]

    def _evidence(self, cell: Cell) -> float:
        return log_evidence(self.board, cell, self.candidates, self.free)

    def _lookahead(self, cell: Cell, hyps: list[Hypothesis]) -> float:
        board = self.board
        hyps.sort(key=lambda h: -h.llr)
        refined = hyps[: self.params.lookahead_top]
        # Empty neighbours that close a loop with the cell, and their evidence without it.
        loops = []
        for d in STEP:
            n = neighbour(cell, d)
            if not board.frame.contains(n) or n in board.cells:
                continue
            if board.occupied_neighbours(n) + 1 >= self.params.loop_neighbours:
                loops.append((n, self._evidence(n)))
        blocks = [] if loops or not self.params.lookahead_deep else self._open_blocks(cell)
        if not loops and not blocks:
            return 0.0
        terms = []
        for h in refined:
            self._try(cell, h.placement)
            term = sum(self._evidence(n) - base for n, base in loops)
            term += self.params.deep_weight * sum(
                self._block_term(v, dg, base) for v, dg, base in blocks
            )
            self._take_back(cell)
            term *= self.params.lookahead_weight
            h.score = h.llr + term
            terms.append(term)
        # Hypotheses that make a loop cell unfillable are impossible (-inf); the others and the
        # lump get the typical term of a refined hypothesis.
        finite = [t for t in terms if t > -math.inf]
        rest = float(np.median(finite)) if finite else 0.0
        for h in hyps[len(refined) :]:
            h.score = h.llr + rest
        return rest

    def _open_blocks(self, cell: Cell) -> list[tuple[Cell, Cell, float]]:
        """2x2 blocks with the cell, one occupied neighbour a of it and two empty cells: v next
        to the cell and dg diagonal to it (next to v and a). Returns (v, dg, evidence of dg
        without v)."""
        board = self.board
        out = []
        for da in STEP:
            a = neighbour(cell, da)
            if a not in board.cells:
                continue
            for dv in ((da + 1) % 4, (da + 3) % 4):
                v, dg = neighbour(cell, dv), neighbour(a, dv)
                if not (board.frame.contains(v) and board.frame.contains(dg)):
                    continue
                if v in board.cells or dg in board.cells:
                    continue
                out.append((v, dg, self._evidence(dg)))
        return out

    def _block_term(self, v: Cell, dg: Cell, base: float) -> float:
        """Loop with two unknown cells, with the hypothesis placed: expected gain in evidence
        for dg from a piece x on v, over the posterior of x given the hypothesis. A true
        hypothesis makes the true x likely, which then lets dg close the loop with a; a wrong
        one only offers pieces x that belong elsewhere."""
        board = self.board
        xs, lump = enumerate_hypotheses(board, v, self.candidates, self.free)
        if not xs:
            return 0.0
        xs.sort(key=lambda h: -h.llr)
        llrs = np.array([x.llr for x in xs] + [lump, board.hole_llr(v)])
        gains = np.zeros(len(llrs))
        for k, x in enumerate(xs[: self.params.deep_top]):
            self._try(v, x.placement)
            gains[k] = self._evidence(dg) - base
            self._take_back(v)
        top = llrs.max()
        if top == -math.inf:
            return 0.0
        with np.errstate(invalid="ignore"):
            weighted = llrs + gains
        weighted = np.where(np.isnan(weighted), -math.inf, weighted)
        num = weighted.max()
        if num == -math.inf:
            return -math.inf
        return float(
            num + math.log(np.exp(weighted - num).sum()) - top - math.log(np.exp(llrs - top).sum())
        )

    def best(self) -> tuple[Cell, list[Hypothesis]] | None:
        """The frontier cell whose best hypothesis is most certain."""
        if self._frontier is None:
            self._frontier = set(self.board.frontier())
            self._pending = self._frontier - self.cache.keys()
        for cell in sorted(self._pending):
            self.hypotheses(cell)
        self._pending.clear()
        while self._heap:
            *_, cell, _, hyps = self._heap[0]
            cached = self.cache.get(cell)
            if cached is not None and cached[0] is hyps and cell in self._frontier:
                return cell, hyps
            heapq.heappop(self._heap)
        return None

    def _try(self, cell: Cell, placement: Placement) -> None:
        self.board.place(cell, placement)
        self.free.remove(placement.piece)

    def _take_back(self, cell: Cell) -> None:
        self.free.add(self.board.remove(cell).piece)

    def place(self, cell: Cell, placement: Placement) -> None:
        self._try(cell, placement)
        # Seams change within distance 1, lookahead evidence within distance 2 (and through the
        # set of free pieces everywhere, which is ignored except for the piece itself).
        reach = 2 if self.params.lookahead else 1
        around = range(-reach, reach + 1)
        changed = {(cell[0] + dr, cell[1] + dc) for dr in around for dc in around}
        changed |= self._users.pop(placement.piece, set())
        for c in changed:
            self._forget(c)
        if self._frontier is None:
            return
        # The frontier changes next to the cell and where the reference put the piece.
        check = {cell, *(neighbour(cell, d) for d in STEP)}
        if self.board.prior is not None and placement.piece in self.board.prior.located:
            check.add(self.board.prior.located[placement.piece].cell)
        for c in check:
            if self.board.on_frontier(c):
                self._frontier.add(c)
                if c not in self.cache:
                    self._pending.add(c)
            else:
                self._frontier.discard(c)
                self._pending.discard(c)

    def remove(self, cell: Cell) -> Placement:
        placement = self.board.cells[cell]
        self._take_back(cell)
        self._clear()
        return placement

    def exclude(self, cell: Cell, placement: Placement) -> None:
        self.excluded.add((cell, placement))
        self._forget(cell)

    def set_excluded(self, excluded: Iterable[tuple[Cell, Placement]]) -> None:
        """Replace all excluded placements."""
        excluded = set(excluded)
        for cell, _ in self.excluded ^ excluded:
            self._forget(cell)
        self.excluded = excluded

    def _forget(self, cell: Cell) -> None:
        cached = self.cache.pop(cell, None)
        if cached is not None:
            for h in cached[0][: self.params.lookahead_top]:
                self._users[h.placement.piece].discard(cell)
        if self._frontier is not None and cell in self._frontier:
            self._pending.add(cell)


def method_name(params: SolverParams) -> str:
    return "lookahead" if params.lookahead else "greedy"


def fill(search: Search, params: SolverParams) -> list[Step]:
    """Fill the board greedily, the most certain cell first."""
    steps = []
    while (found := search.best()) is not None:
        cell, hyps = found
        h = hyps[0]
        if h.confidence < params.min_confidence:
            break
        search.place(cell, h.placement)
        steps.append(
            Step(cell, h.placement, h.llr, h.confidence, hyps[1 : 1 + params.alternatives])
        )
    return steps


def doubtful_cells(board: Board, below: float, gaps: bool = True) -> set[Cell]:
    """Occupied cells at a seam with an LLR lower than ``below``, and with ``gaps`` those next to
    an empty cell if more cells are empty than pieces are missing."""
    out = set()
    for cell, placement in board.cells.items():
        for d in (1, 2):
            n = neighbour(cell, d)
            other = board.cells.get(n)
            if other is not None and board.seam_llr(placement, d, other) < below:
                out |= {cell, n}
    if not gaps:
        return out
    empty = [c for c in board.frame.cells() if c not in board.cells]
    if len(empty) > sum(board.missing.values()):
        around = {neighbour(c, d) for c in empty for d in STEP}
        out |= {c for c in around if c in board.cells}
    return out


def disputed_cells(board: Board) -> set[Cell]:
    """Where a piece lies that the reference locates in another occupied cell, and that cell."""
    out = set()
    for pid, p in board.prior.located.items() if board.prior is not None else ():
        cell = board.where.get(pid)
        if cell is not None and cell != p.cell and p.cell in board.cells:
            out |= {cell, p.cell}
    return out


def grown(board: Board, cells: set[Cell], reach: int) -> set[Cell]:
    """Occupied cells at most ``reach`` rows and columns away from ``cells``."""
    around = range(-reach, reach + 1)
    return {
        c
        for r, k in cells
        for dr in around
        for dk in around
        if (c := (r + dr, k + dk)) in board.cells
    }


def quality(board: Board) -> tuple[int, float]:
    """Order of solutions: more pieces first, then the higher total LLR."""
    return len(board.cells), board.total_llr()


def _exchanged(
    board: Board,
    a: tuple[Cell, ...],
    b: tuple[Cell, ...],
    excluded: frozenset[tuple[Cell, Placement]] = frozenset(),
) -> dict[Cell, Placement] | None:
    """Best placements after exchanging the pieces of two blocks of the same shape, or None if the
    side kinds or the excluded placements do not allow it. Single pieces may turn, larger blocks
    keep their rotation."""
    moves = [(board.cells[s], d) for s, d in zip(a + b, b + a, strict=True)]
    turns = range(4) if len(a) == 1 else (0,)
    out: dict[Cell, Placement] = {}
    removed = {c: board.remove(c) for c in a + b}
    try:
        for placement, target in moves:
            options = [Placement(placement.piece, (placement.rotation + r) % 4) for r in turns]
            options = [q for q in options if (target, q) not in excluded]
            if not options:
                return None
            best = max(options, key=lambda q: board.placement_llr(target, q))
            if board.placement_llr(target, best) == -math.inf:
                return None
            board.place(target, best)
            out[target] = best
        return out
    finally:
        for c in out:
            board.remove(c)
        for c, placement in removed.items():
            board.place(c, placement)


def _local_llr(board: Board, cells: tuple[Cell, ...]) -> float:
    """Part of the total LLR that depends on the pieces on ``cells``."""
    removed = {}
    total = 0.0
    for c in cells:
        placement = board.remove(c)
        total += board.placement_llr(c, placement)
        removed[c] = placement
    for c, placement in removed.items():
        board.place(c, placement)
    return total


def _exchange_gain(
    board: Board,
    a: tuple[Cell, ...],
    b: tuple[Cell, ...],
    excluded: frozenset[tuple[Cell, Placement]] = frozenset(),
) -> tuple[float, dict[Cell, Placement]] | None:
    """Gain in total LLR and new placements of one exchange, by trying it out."""
    new = _exchanged(board, a, b, excluded)
    if new is None:
        return None
    before = _local_llr(board, a + b)
    old = {c: board.remove(c) for c in a + b}
    for c, placement in new.items():
        board.place(c, placement)
    gain = _local_llr(board, a + b) - before
    for c in a + b:
        board.remove(c)
    for c, placement in old.items():
        board.place(c, placement)
    return gain, new


class _ExchangeTable:
    """LLR of every piece on ``cells`` at every one of these cells, next to the present
    neighbours: total[cell, piece, turn] and, for the present rotation of the piece,
    present[cell, piece], the sum of ``base`` (border and prior) and the seams per direction."""

    def __init__(
        self,
        board: Board,
        cells: list[Cell],
        excluded: frozenset[tuple[Cell, Placement]] = frozenset(),
    ):
        n = len(cells)
        placed = [board.cells[c] for c in cells]
        rotation = np.array([p.rotation for p in placed])
        table = board.table
        kinds = np.array([board.kinds[p.piece] for p in placed])
        keys = [[f"{p.piece}/{i}" for i in range(4)] for p in placed]
        at = {key: (m, i) for m, row in enumerate(keys) for i, key in enumerate(row)}
        low = np.array([[table.lowest.get(key, math.inf) for key in row] for row in keys])
        flat = kinds == sides_mod.FLAT
        rows = np.arange(n)
        partners: dict[str, list[tuple[int, int, float]]] = defaultdict(list)
        for (tab, blank), llr in table.llr.items():
            if tab in at:
                partners[blank].append((*at[tab], llr))
            if blank in at:
                partners[tab].append((*at[blank], llr))

        column_of = {p.piece: m for m, p in enumerate(placed)}
        levels = {} if board.prior is None else board.prior.levels
        located = np.array([p.piece in levels for p in placed])
        elsewhere = np.array([levels.get(p.piece, (0.0, 0.0))[1] for p in placed])
        fits = None if board.prior is None else board.prior.fits
        fitted = [m for m, p in enumerate(placed) if fits is not None and p.piece in fits.row]
        fit_rows = [fits.row[placed[m].piece] for m in fitted]

        self.total = np.zeros((n, n, 4))
        self.base = np.zeros((n, n))
        self.seams = np.zeros((4, n, n))
        for t, cell in enumerate(cells):
            outer = board.frame.outer_edges(cell)
            bad = np.zeros((n, 4), bool)
            for d in STEP:
                # Side of each piece facing d, per turn.
                facing = (d - np.arange(4)) % 4
                on_border = d in outer and d in board.frame.border
                bad |= flat[:, facing] != on_border
                other = board.cells.get(neighbour(cell, d))
                if other is None:
                    continue
                i = other.side((d + 2) % 4)
                kind, key = board.kinds[other.piece][i], f"{other.piece}/{i}"
                floor = np.minimum(low, table.lowest.get(key, math.inf))
                floor[np.isinf(floor)] = table.global_lowest
                llr = floor - table.floor_margin
                for m, side, value in partners.get(key, []):
                    llr[m, side] = value
                llr[kinds != PARTNER_KIND.get(kind)] = board.params.violation_llr
                self.total[t] += llr[:, facing]
                self.seams[d, t] = llr[rows, (d - rotation) % 4]
            self.total[t][bad] = board.params.violation_llr
            prior_llr = np.zeros((n, 4))
            if board.prior is not None:
                # The same for all cells and turns except the located one.
                prior_llr[:] = np.where(located, elsewhere, board.prior.unlocated_llr(cell))[
                    :, None
                ]
                for pid in board.prior.at.get(cell, []):
                    m = column_of.get(pid)
                    if m is not None:
                        prior_llr[m, board.prior.located[pid].rotation] = board.prior.levels[pid][0]
                if fitted:
                    prior_llr[fitted] = fits.llr[fit_rows, cell[0], cell[1]]
            self.total[t] += prior_llr
            self.base[t] = np.where(bad[rows, rotation], board.params.violation_llr, 0.0)
            self.base[t] += prior_llr[rows, rotation]
        # Rejected placements are as impossible as a violation of the side kinds.
        row_of = {cell: t for t, cell in enumerate(cells)}
        for cell, p in excluded:
            t, m = row_of.get(cell), column_of.get(p.piece)
            if t is None or m is None:
                continue
            self.total[t, m, p.rotation] = -math.inf
            if rotation[m] == p.rotation:
                self.base[t, m] = -math.inf
        self.present = self.total[:, rows, rotation]

    def without(self, direction: int) -> np.ndarray:
        """``present`` without the seam in one direction."""
        return self.base + sum(self.seams[d] for d in STEP if d != direction)


def exchanges(
    board: Board, doubtful: set[Cell], constraints: Constraints = NO_CONSTRAINTS
) -> list[tuple[float, dict[Cell, Placement]]]:
    """Exchanges of two pieces on doubtful cells, or of two pairs of neighbours with at least one
    doubtful cell each, that raise the total LLR, with their gains. Pairs matter where similar
    pieces were placed together: exchanging only one of them would look worse."""
    movable = board.cells.keys() - constraints.locked
    doubtful = doubtful & movable
    around = {neighbour(c, d) for c in doubtful for d in STEP}
    cells = sorted(doubtful | (around & movable))
    if len(cells) < 2:
        return []
    index = {c: n for n, c in enumerate(cells)}
    table = _ExchangeTable(board, cells, constraints.excluded)
    flats = np.array([board.frame.flat_sides(c) for c in cells])

    singles = [(c,) for c in sorted(doubtful)]
    groups: list[tuple[int | None, list[tuple[Cell, ...]]]] = [(None, singles)]
    for d in (1, 2):
        pairs = {(c, neighbour(c, d)) for c in doubtful}
        pairs |= {(neighbour(c, (d + 2) % 4), c) for c in doubtful}
        groups.append((d, sorted(p for p in pairs if p[0] in index and p[1] in index)))

    found: list[tuple[float, dict[Cell, Placement]]] = []
    for d, blocks in groups:
        if len(blocks) < 2:
            continue
        at = np.array([[index[c] for c in block] for block in blocks])
        # value[i, j]: the pieces of block j on the cells of block i.
        if d is None:
            grid = np.ix_(at[:, 0], at[:, 0])
            value = table.total[grid].max(axis=2)
            own = table.present[at[:, 0], at[:, 0]]
        else:
            value = np.zeros((len(blocks), len(blocks)))
            for k, side in ((0, d), (1, (d + 2) % 4)):
                # Without the seam inside the block, which moves along.
                value += table.without(side)[np.ix_(at[:, k], at[:, k])]
            own = value.diagonal().copy()
        gain = value + value.T - own[:, None] - own[None, :]
        same = (flats[at][:, None] == flats[at][None]).all(axis=2)
        gain[~same] = -math.inf
        # Blocks that touch change each other's seams: try them out one by one.
        near = {b: n for n, b in enumerate(blocks)}
        for i, block in enumerate(blocks):
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    j = near.get(tuple((r + dr, c + dc) for r, c in block))
                    if j is None or j < i or not _touch(block, blocks[j]):
                        continue
                    gain[i, j] = gain[j, i] = -math.inf
                    if set(block) & set(blocks[j]) or not same[i, j]:
                        continue
                    tried = _exchange_gain(board, block, blocks[j], constraints.excluded)
                    if tried is not None and tried[0] > 1e-6:
                        found.append(tried)
        for i, j in np.argwhere(np.triu(gain, 1) > 1e-6):
            new = {}
            for source, target in ((i, j), (j, i)):
                for s, c in zip(blocks[source], blocks[target], strict=True):
                    piece, r = board.cells[s].piece, board.cells[s].rotation
                    if d is None:
                        r = int(table.total[index[c], index[s]].argmax())
                    new[c] = Placement(piece, r)
            found.append((float(gain[i, j]), new))

    return found


def best_exchanges(
    board: Board, doubtful: set[Cell], constraints: Constraints = NO_CONSTRAINTS
) -> dict[Cell, Placement]:
    """The best exchange and all further ones that do not touch a better one, so that their gains
    add up, as new placements."""
    found = sorted(exchanges(board, doubtful, constraints), key=lambda f: -f[0])
    out: dict[Cell, Placement] = {}
    blocked: set[Cell] = set()
    for _, new in found:
        if blocked.isdisjoint(new):
            out |= new
            blocked |= set(new) | {neighbour(c, d) for c in new for d in STEP}
    return out


def _touch(a: tuple[Cell, ...], b: tuple[Cell, ...]) -> bool:
    return any(abs(x[0] - y[0]) + abs(x[1] - y[1]) <= 1 for x in a for y in b)


def _apply_exchange(
    result: Result, new: dict[Cell, Placement], params: SolverParams, constraints: Constraints
) -> Result:
    board = result.board.empty_copy()
    for cell, placement in (result.board.cells | new).items():
        board.place(cell, placement)
    search = Search(board, params, constraints.excluded)
    steps = [s for s in result.steps if s.cell not in new]
    for cell, placement in new.items():
        # Confidence as if the piece was placed last.
        search.remove(cell)
        hyps = search.hypotheses(cell)
        chosen = next((h for h in hyps if h.placement == placement), None)
        others = [h for h in hyps if h.placement != placement][: params.alternatives]
        llr = board.placement_llr(cell, placement)
        steps.append(Step(cell, placement, llr, chosen.confidence if chosen else 0.0, others))
        search.place(cell, placement)
    unfilled = [c for c in result.unfilled if c not in board.cells]
    return replace(result, board=board, steps=steps, unfilled=unfilled)


def improve(
    result: Result,
    params: SolverParams,
    constraints: Constraints = NO_CONSTRAINTS,
    previous: dict[Cell, Placement] | None = None,
) -> Result:
    """Take out the pieces at doubtful cells and fill the gaps again until nothing gets better.

    Each gap is filled with the parameters of the run and, if that does not help, without
    lookahead: the other order of placements can escape where the first one repeats its error.
    If neither helps, pieces are exchanged directly (``best_exchanges``), then larger and larger
    surroundings are taken out as well, and finally whole blocks are moved (``displaced.moves``).
    Pieces on locked cells stay.

    ``previous``: an already improved solution that ``result`` was derived from. Then only the
    pieces near empty cells and near cells that differ from it are touched. Elsewhere there is
    nothing to gain, and what was settled by evidence that is not part of the LLR
    (``twin_choice``) would be undone.
    """
    fillers = [params]
    if params.lookahead:
        fillers.append(replace(params, lookahead=False))
    tried: set[tuple[frozenset[Cell], bool]] = set()
    # Cells left empty on purpose say nothing about the pieces around them.
    gaps = params.min_confidence == 0

    def near_changes(cells: set[Cell]) -> set[Cell]:
        if previous is None:
            return cells
        now, every = result.board.cells, result.board.frame.cells()
        changed = {c for c in every if c not in now or now[c] != previous.get(c)}
        return cells & grown(result.board, changed, CHANGE_REACH)

    def refill(reach: int) -> Result | None:
        # Around every slightly bad seam it would be half the puzzle: only around the worst.
        for below in params.improve_below[: 1 if reach else None]:
            doubtful = near_changes(doubtful_cells(result.board, below, gaps))
            cells = grown(result.board, doubtful, reach)
            cells -= constraints.locked
            for filler in fillers:
                attempt = (frozenset(cells), filler.lookahead)
                if not cells or attempt in tried:
                    continue
                tried.add(attempt)
                new = _refilled(result, cells, filler, constraints)
                if _better(new.board, result.board):
                    return new
        return None

    def exchange() -> Result | None:
        doubtful = doubtful_cells(result.board, params.improve_below[0], gaps)
        doubtful = near_changes(doubtful | disputed_cells(result.board))
        new = best_exchanges(result.board, doubtful, constraints)
        return _apply_exchange(result, new, params, constraints) if new else None

    def relocate() -> Result | None:
        new = best_relocation(result.board, constraints) if gaps else {}
        return _apply_exchange(result, new, params, constraints) if new else None

    def move_block() -> Result | None:
        if params.block_tries <= 0:
            return None
        doubtful = near_changes(doubtful_cells(result.board, params.improve_below[-1], gaps))
        cells = grown(result.board, doubtful, params.block_reach)
        found = displaced.moves(result.board, cells, constraints.locked, constraints.excluded)
        for move in found[: params.block_tries]:
            new = _with_block(result, move, params, constraints)
            (count, llr), (old_count, old_llr) = quality(new.board), quality(result.board)
            if count >= old_count and llr >= old_llr + params.block_gain:
                end, placement = min(move.placements.items(), key=lambda item: item[0])
                start = result.board.where[placement.piece]
                block = MovedBlock(len(move.placements), start, end, llr - old_llr)
                return replace(new, moved=[*result.moved, block])
        return None

    if not params.improve_below:
        return result
    steps = [lambda: refill(0), exchange, relocate]
    steps += [lambda reach=reach: refill(reach) for reach in params.improve_reach]
    steps.append(move_block)
    while (new := next((n for step in steps if (n := step()) is not None), None)) is not None:
        result = new
        tried.clear()
    return result


# Pieces tried for an empty cell in ``best_relocation``, and the most empty cells it is used for.
RELOCATION_TRIES = 200
RELOCATION_MAX_GAPS = 50


def best_relocation(
    board: Board, constraints: Constraints = NO_CONSTRAINTS
) -> dict[Cell, Placement]:
    """Fill an empty cell although no free piece was found for it: with a free piece that is not
    among the stored candidates of the neighbours, or with a placed piece whose cell a free one
    takes. The placements with the best total LLR, or nothing."""
    empty = [c for c in board.frame.cells() if c not in board.cells]
    free = board.free_pieces()
    if not free or not 0 < len(empty) <= RELOCATION_MAX_GAPS:
        return {}

    def options(cell: Cell, pieces: Iterable[str]) -> list[tuple[float, Placement]]:
        out = []
        for pid in pieces:
            for r in range(4):
                p = Placement(pid, r)
                if (cell, p) in constraints.excluded:
                    continue
                llr = board.placement_llr(cell, p)
                if llr > -math.inf:
                    out.append((llr, p))
        return out

    best, chosen = -math.inf, {}
    for cell in empty:
        flats = board.frame.flat_sides(cell)
        same = [p for p in free if board.classes[p] == flats]
        if not same:
            continue
        for llr, p in options(cell, same):
            if llr > best:
                best, chosen = llr, {cell: p}
        placed = [
            pid
            for pid, c in board.where.items()
            if board.classes[pid] == flats and c not in constraints.locked
        ]
        tried = sorted(options(cell, placed), key=lambda o: -o[0])[:RELOCATION_TRIES]
        for llr, p in tried:
            source = board.where[p.piece]
            if abs(source[0] - cell[0]) + abs(source[1] - cell[1]) <= 1:
                continue
            old = board.remove(source)
            gain = llr - board.placement_llr(source, old)
            for new_llr, new in options(source, same):
                if gain + new_llr > best:
                    best, chosen = gain + new_llr, {cell: p, source: new}
            board.place(source, old)
    return chosen


def _better(a: Board, b: Board) -> bool:
    qa, qb = quality(a), quality(b)
    # The margin ignores rounding of the sum, which depends on the order.
    return qa[0] > qb[0] or (qa[0] == qb[0] and qa[1] > qb[1] + 1e-6)


def _refilled(
    result: Result,
    cells: set[Cell],
    params: SolverParams,
    constraints: Constraints = NO_CONSTRAINTS,
) -> Result:
    """The result with the pieces on ``cells`` taken out and all gaps filled again."""
    board = result.board.empty_copy()
    for cell, placement in result.board.cells.items():
        if cell not in cells:
            board.place(cell, placement)
    kept = [s for s in result.steps if s.cell not in cells]
    steps = kept + fill(Search(board, params, constraints.excluded), params)
    unfilled = [c for c in board.frame.cells() if c not in board.cells]
    return replace(result, board=board, steps=steps, unfilled=unfilled)


def _with_block(
    result: Result, move: displaced.Move, params: SolverParams, constraints: Constraints
) -> Result:
    """The result with a block moved, and all gaps filled again."""
    changed = move.left | move.placements.keys()
    board = result.board.empty_copy()
    for cell, placement in result.board.cells.items():
        if cell not in changed:
            board.place(cell, placement)
    steps = [s for s in result.steps if s.cell not in changed]
    rest = replace(result, board=board, steps=steps)
    return _refilled(
        _apply_exchange(rest, move.placements, params, constraints), set(), params, constraints
    )


def resolve(
    board: Board,
    steps: list[Step],
    confirmed: dict[Cell, Placement],
    excluded: frozenset[tuple[Cell, Placement]],
    params: SolverParams,
) -> Result:
    """Adapt a solution (``steps``) to the user's decisions: the confirmed pieces are placed
    first, then every step that is still possible next to them, and the gaps are filled and
    improved. ``board`` supplies the frame, the scores and the prior; its cells are not used.
    ``steps`` must come from ``solve`` or ``resolve``: far from the changes they are taken as
    already improved."""
    work = board.empty_copy()
    previous = {s.cell: s for s in steps}
    kept = []
    for cell, placement in confirmed.items():
        step = previous.get(cell)
        if step is None or step.placement != placement:
            step = Step(cell, placement, work.placement_llr(cell, placement), math.nan, [])
        work.place(cell, placement)
        kept.append(step)
    for step in steps:
        if step.cell in work.cells or step.placement.piece in work.where:
            continue
        if (step.cell, step.placement) in excluded:
            continue
        if work.placement_llr(step.cell, step.placement) == -math.inf:
            continue
        work.place(step.cell, step.placement)
        kept.append(step)
    constraints = Constraints(frozenset(confirmed), excluded)
    start = Result(work, kept, method_name(params))
    start = _refilled(start, set(), params, constraints)
    return improve(start, params, constraints, {s.cell: s.placement for s in steps})


def greedy_from(board: Board, start: tuple[Cell, Placement] | None, params: SolverParams) -> Result:
    """Greedy run from ``start``, or without a start from the cells the
    prior claims (``board.prior`` required). Not improved yet."""
    search = Search(board.empty_copy(), params)
    steps = []
    if start is not None:
        search.place(*start)
        steps.append(Step(*start, 0.0, float("nan"), []))
    steps += fill(search, params)
    b = search.board
    unfilled = [c for c in b.frame.cells() if c not in b.cells]
    return Result(b, steps, method_name(params), unfilled)


def corner_cell(frame: Frame) -> Cell | None:
    """The first corner of the grid where two edges with a border meet; segments of a larger
    puzzle may have it anywhere, or none at all."""
    corners = [(r, c) for r in (0, frame.rows - 1) for c in (0, frame.cols - 1)]
    return next((c for c in corners if frame.flat_sides(c) == 2), None)


def corner_starts(board: Board) -> list[tuple[Cell, Placement]]:
    """Every corner piece in the rotation that fits the corner cell."""
    cell = corner_cell(board.frame)
    if cell is None:
        return []
    out = []
    for pid, kinds in board.kinds.items():
        if piece_class(kinds) != 2:
            continue
        for r in range(4):
            p = Placement(pid, r)
            if board.edge_llr(cell, p) == 0.0:
                out.append((cell, p))
    return out


def solve(board: Board, params: SolverParams | None = None) -> Result:
    """Free run (no user) from every corner start; the best ones are improved and the one with the
    highest total LLR wins. With a prior one run grows from the reference instead (its claims fix
    the orientation)."""
    params = params or SolverParams()
    if board.prior is not None and board.prior.located:
        return improve(greedy_from(board, None, params), params)
    starts = corner_starts(board)
    if not starts:
        raise PuzzleError("no corner piece to start from (without a corner a reference is needed)")
    workers = min(len(starts), max(1, (os.cpu_count() or 1) - 2))
    parallel = workers > 1 and len(board.kinds) >= PARALLEL_MIN_PIECES
    with _process_pool(workers) if parallel else nullcontext() as pool:
        run = map if pool is None else pool.map
        runs = list(run(greedy_from, repeat(board), starts, repeat(params)))
        runs.sort(key=lambda r: quality(r.board), reverse=True)
        best = runs[: max(1, params.improve_starts)]
        best = list(run(improve, best, repeat(params)))
    return max(best, key=lambda r: quality(r.board))


def _process_pool(workers: int) -> ProcessPoolExecutor:
    # Not forked: OpenCV's threads may be running already.
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))


def solve_from(
    board: Board,
    placements: dict[Cell, Placement],
    shift: tuple[int, int] = (0, 0),
    params: SolverParams | None = None,
) -> Result:
    """Solve the rest around pieces that are already in place (``islands.build``), which may still
    be moved if that is better. ``shift``: how far the grid of the reference is off."""
    params = params or SolverParams()
    base = board.empty_copy()
    if base.prior is not None and shift != (0, 0):
        base.prior = base.prior.shifted(*shift, board.frame)
    start = Result(base, [], f"islands, {method_name(params)}", shift=shift)
    start = _apply_exchange(start, placements, replace(params, lookahead=False), NO_CONSTRAINTS)
    return improve(_refilled(start, set(), params), params)


def exchanged(result: Result, new: dict[Cell, Placement], params: SolverParams) -> Result:
    """The result with other pieces on some cells, e.g. from ``twin_choice.choose``."""
    return _apply_exchange(result, new, params, NO_CONSTRAINTS) if new else result


# --- motif first, margin second --------------------------------------------------------------

# Fewer seams leave the weights of refitted LLR uncertain.
REFIT_MIN_SEAMS = 30
# Confidence from which a placement in the core is kept.
CORE_CONFIDENCE = 0.5
# Confidence of the pieces whose seams are used to refit the LLR.
SURE_CONFIDENCE = 0.99
# The core may lie this many cells off the position the reference suggests, in each direction.
MAX_SHIFT = 2
# The second best shift is only solved properly if the best one leads by less than this much LLR
# per margin piece. On noisy segments (111 to 416 margin pieces) the quick comparison was always
# right, and solving both properly changed the lead by at most 1.2 per margin piece.
CLEAR_LEAD = 1.5


def _moved(steps: list[Step], rows: int, cols: int) -> list[Step]:
    return [replace(s, cell=(s.cell[0] + rows, s.cell[1] + cols)) for s in steps]


def solve_core(board: Board, margin: frozenset[str], params: SolverParams) -> Result:
    """Solve only the motif. If no border piece can be located, the reference does not tell in
    which rows and columns it lies. It is therefore built on a larger grid without borders,
    starting at the cells the reference suggests; the result is in the cells of ``board``, but may
    reach beyond its edges."""
    pad = MAX_SHIFT
    grid = Frame(board.frame.rows + 2 * pad, board.frame.cols + 2 * pad, frozenset())
    kinds = {pid: k for pid, k in board.kinds.items() if pid not in margin}
    prior = board.prior.shifted(pad, pad, grid)
    located = {pid: p for pid, p in prior.located.items() if pid in kinds}
    table = PairTable([], board.table.floor_margin)
    table.set_llr(
        {k: v for k, v in board.table.llr.items() if all(s.split("/")[0] in kinds for s in k)}
    )
    canvas = Board(grid, kinds, table, board.params, prior=replace(prior, located=located))
    params = replace(params, min_confidence=CORE_CONFIDENCE)
    result = improve(greedy_from(canvas, None, params), params)
    return replace(result, steps=_moved(result.steps, -pad, -pad), margin=margin)


def sure_seams(board: Board, steps: list[Step]) -> list[tuple[str, str]]:
    """The seams (tab key, blank key) between pieces that were placed with high confidence."""
    sure = board.empty_copy()
    for step in steps:
        if step.confidence >= SURE_CONFIDENCE:
            sure.place(step.cell, step.placement)
    return sure.pairs()


def _with_core(
    board: Board, core: list[Step], shift: tuple[int, int], params: SolverParams
) -> Result:
    """The core moved by ``shift`` on the whole grid, and the rest filled around it."""
    base = board.empty_copy()
    base.prior = board.prior.shifted(*shift, board.frame)
    kept = []
    for step in _moved(core, *shift):
        if base.edge_llr(step.cell, step.placement) > -math.inf:
            base.place(step.cell, step.placement)
            kept.append(step)
    start = Result(base, kept, method_name(params), shift=shift)
    return replace(_refilled(start, set(), params), shift=shift)


def _solve_around(
    board: Board, core: list[Step], shift: tuple[int, int], params: SolverParams
) -> Result:
    return replace(improve(_with_core(board, core, shift, params), params), shift=shift)


def possible_shifts(frame: Frame, core: list[Step]) -> list[tuple[int, int]]:
    """Shifts that keep the core on the grid. Its pieces have no flat side, so it cannot reach an
    edge with a border."""
    out = []
    for axis, count, first, last in ((0, frame.rows, 0, 2), (1, frame.cols, 3, 1)):
        cells = [s.cell[axis] for s in core]
        low = (first in frame.border) - min(cells)
        high = count - 1 - (last in frame.border) - max(cells)
        fits = range(max(low, -MAX_SHIFT), min(high, MAX_SHIFT) + 1)
        out.append(list(fits) or [0])
    return [(r, c) for r in out[0] for c in out[1]]


def solve_in_stages(
    board: Board, margin: frozenset[str], params: SolverParams, refit=None, report=None
) -> Result:
    """Solve the motif first and then the plain margin around it. ``board`` needs a prior from the
    reference.

    ``refit``: called with the seams (tab key, blank key) between confident pieces of the core,
    returns new LLR for all pairs or None (``calibrate.Recalibrator``); ``board`` then has these.
    ``report``: called before the second stage with the core result and a list of (total LLR of the
    quick solution, shift), best first.

    Where the core lies on the grid is decided by the margin: for every possible shift it is filled
    quickly, and only with the right one do the border pieces fit.
    """
    core = solve_core(board, margin, params)
    if not core.steps:
        raise PuzzleError("no piece of the motif could be placed with the reference")
    if refit is not None:
        llr = refit(sure_seams(core.board, _moved(core.steps, MAX_SHIFT, MAX_SHIFT)))
        if llr is not None:
            board.table.set_llr(llr)
    shifts = possible_shifts(board.frame, core.steps)
    quick = replace(params, lookahead=False)
    workers = min(len(shifts), max(1, (os.cpu_count() or 1) - 2))
    parallel = workers > 1 and len(board.kinds) >= PARALLEL_MIN_PIECES
    with _process_pool(workers) if parallel else nullcontext() as pool:
        run = map if pool is None else pool.map
        tries = run(_with_core, repeat(board), repeat(core.steps), shifts, repeat(quick))
        # By LLR alone: a wrong frame may have room for a few more pieces, but they fit badly.
        ranked = sorted(((t.board.total_llr(), t.shift) for t in tries), reverse=True)
    if report is not None:
        report(core, ranked)
    # The quick solutions may be close: the best ones are solved properly.
    enough = ranked[0][0] - CLEAR_LEAD * len(margin)
    best = [s for llr, s in ranked[: max(1, params.improve_starts)] if llr >= enough]
    parallel = parallel and len(best) > 1
    with _process_pool(len(best)) if parallel else nullcontext() as pool:
        run = map if pool is None else pool.map
        results = list(run(_solve_around, repeat(board), repeat(core.steps), best, repeat(params)))
    results.sort(key=lambda r: r.board.total_llr(), reverse=True)
    lead = ranked[0][0] - ranked[1][0] if len(ranked) > 1 else None
    if len(results) > 1:
        lead = results[0].board.total_llr() - results[1].board.total_llr()
    return replace(results[0], margin=margin, shift_lead=lead)


# --- assisted mode with a simulated user ------------------------------------------------------


@dataclass
class Assist:
    board: Board
    # Per accepted suggestion: confidence and number of rejections before it.
    confidence: np.ndarray
    rejected_before: np.ndarray
    rejections: int
    # Cells the user had to fill without help (no correct suggestion among the hypotheses).
    manual: int
    # Rejected suggestions with confidence >= threshold.
    confident_wrong: int
    confident: int
    recalibrations: int = 0
    # Number of placed pieces whenever a confident suggestion was rejected.
    confident_wrong_at: list[int] = field(default_factory=list)


def assist(
    board: Board,
    truth: Board,
    params: SolverParams,
    threshold: float = 0.99,
    recalibrate=None,
    recalibrate_every: int = 10,
) -> Assist:
    """Assisted mode against a simulated user who tries every suggestion physically: a wrong
    suggestion does not fit and is rejected (the hypothesis is excluded), a right one is kept.
    The board therefore stays correct. If no hypothesis of the cell is right, the user places
    the right piece by hand.

    ``recalibrate``: called with the confirmed seams (tab key, blank key) after every
    ``recalibrate_every`` confirmations; returns new LLR for all pairs (or None to keep them).
    Confirmed seams are true pairs and the other candidates of their sides wrong ones, so the
    calibration can follow the puzzle as it is being built.

    The start is the truth's piece in the corner cell (``corner_cell``), in whichever turn of the
    whole puzzle the solver's grid allows (the solver could also suggest corners; that costs at most
    a few rejections and is left out). ``board`` is not changed.

    Cells that are empty in ``truth`` (missing pieces) stay empty; every suggestion for them is
    rejected.
    """
    start = corner_cell(board.frame)
    turns = [truth]
    for _ in range(3):
        turns.append(turns[-1].rotated())
    truth = next((t for t in turns if t.frame == board.frame and start in t.cells), None)
    if truth is None:
        raise PuzzleError("no corner piece to start from")
    work = board.empty_copy()
    work.table = board.table.copy()
    search = Search(work, params)
    search.place(start, truth.cells[start])
    conf, before = [], []
    rejections = manual = confident_wrong = confident = recalibrations = 0
    pending = 0
    since = 0
    wrong_at: list[int] = []
    while len(search.board.cells) < len(truth.cells):
        if recalibrate is not None and since >= recalibrate_every:
            since = 0
            llr = recalibrate(search.board.pairs())
            if llr is not None:
                search.board.table.set_llr(llr)
                search.reset()
                recalibrations += 1
        found = search.best()
        if found is None:
            # Nothing fits anywhere: the user fills the frontier cell with most neighbours.
            cells = [c for c in search.board.frontier() if c in truth.cells]
            cell = max(cells, key=search.board.occupied_neighbours)
            search.place(cell, truth.cells[cell])
            manual += 1
            pending = 0
            since += 1
            continue
        cell, hyps = found
        h = hyps[0]
        if h.confidence >= threshold:
            confident += 1
        if h.placement == truth.cells.get(cell):
            search.place(cell, h.placement)
            conf.append(h.confidence)
            before.append(pending)
            pending = 0
            since += 1
        else:
            rejections += 1
            pending += 1
            if h.confidence >= threshold:
                confident_wrong += 1
                wrong_at.append(len(search.board.cells))
            search.exclude(cell, h.placement)
    return Assist(
        board=search.board,
        confidence=np.array(conf),
        rejected_before=np.array(before),
        rejections=rejections,
        manual=manual,
        confident_wrong=confident_wrong,
        confident=confident,
        recalibrations=recalibrations,
        confident_wrong_at=wrong_at,
    )


# --- evaluation ------------------------------------------------------------------------------


def seams(board: Board) -> set[frozenset[str]]:
    """Adjacent side pairs of a board as unordered side keys (independent of turning)."""
    out = set()
    for cell, p in board.cells.items():
        for d in STEP:
            q = board.cells.get(neighbour(cell, d))
            if q is not None:
                out.add(frozenset((f"{p.piece}/{p.side(d)}", f"{q.piece}/{q.side((d + 2) % 4)}")))
    return out


@dataclass
class Evaluation:
    placed: int
    pieces: int
    seams: int  # seams in the solution
    true_seams: int  # of those, true neighbours
    truth_seams: int  # seams of the ground truth
    cells: int  # pieces in the right cell and rotation (best turn of the whole board)
    first_error: int | None  # step of the first placement with a wrong seam
    # Per step (after the start): placement confidence and whether it is right (all its seams
    # true, or without placed neighbours the right cell and rotation).
    confidence: np.ndarray
    correct: np.ndarray
    wrong_cells: set[Cell]


def with_true_twins(
    result: Result, truth: Board, interchangeable: dict[str, dict[str, int]]
) -> Result:
    """The result with interchangeable pieces (``groundtruth.Solution``) exchanged where that
    makes them right, so that a choice nobody can make does not count as an error."""
    renamed: dict[Cell, Placement] = {}
    taken: set[str] = set()
    turned = truth
    for _ in range(4):
        trial, used = {}, set()
        for cell, p in result.board.cells.items():
            true = turned.cells.get(cell)
            if true is None or true == p:
                continue
            turn = interchangeable.get(p.piece, {}).get(true.piece)
            # Side i of the piece is side i + turn of its twin.
            if turn is not None and (p.rotation - turn) % 4 == true.rotation:
                trial[cell] = true
                used.add(p.piece)
        if len(trial) > len(renamed):
            renamed, taken = trial, used
        turned = turned.rotated()
    # Only complete exchanges: every piece that is put somewhere has to be free there.
    while True:
        bad = [
            c for c, p in renamed.items() if p.piece in result.board.where and p.piece not in taken
        ]
        if not bad:
            break
        for c in bad:
            taken.discard(result.board.cells[c].piece)
            del renamed[c]
    board = result.board.empty_copy()
    for cell, p in result.board.cells.items():
        board.place(cell, renamed.get(cell, p))
    steps = [replace(s, placement=renamed.get(s.cell, s.placement)) for s in result.steps]
    return replace(result, board=board, steps=steps)


def evaluate(
    result: Result, truth: Board, interchangeable: dict[str, dict[str, int]] | None = None
) -> Evaluation:
    if interchangeable:
        result = with_true_twins(result, truth, interchangeable)
    true = seams(truth)
    found = seams(result.board)
    best_cells = 0
    best_turn = truth
    turned = truth
    for _ in range(4):
        if (turned.frame.rows, turned.frame.cols) == (
            result.board.frame.rows,
            result.board.frame.cols,
        ):
            same = sum(turned.cells.get(c) == p for c, p in result.board.cells.items())
            if same > best_cells:
                best_cells, best_turn = same, turned
        turned = turned.rotated()
    # Local correctness of each placement: its seams to the pieces placed before it. A
    # placement without placed neighbours (an island grown from the prior) is compared with
    # the truth in the best turn instead.
    replay = result.board.empty_copy()
    first_error = None
    conf, correct = [], []
    wrong_cells = set()
    for n, step in enumerate(result.steps):
        ok = True
        alone = True
        for d in STEP:
            q = replay.cells.get(neighbour(step.cell, d))
            if q is not None:
                alone = False
                pair = frozenset(
                    (
                        f"{step.placement.piece}/{step.placement.side(d)}",
                        f"{q.piece}/{q.side((d + 2) % 4)}",
                    )
                )
                ok &= pair in true
        if alone and n > 0:
            ok = best_turn.cells.get(step.cell) == step.placement
        replay.place(step.cell, step.placement)
        if not ok:
            wrong_cells.add(step.cell)
        if math.isnan(step.confidence):  # the start
            continue
        conf.append(step.confidence)
        correct.append(ok)
        if not ok and first_error is None:
            first_error = n
    return Evaluation(
        placed=len(result.board.cells),
        pieces=len(truth.kinds),
        seams=len(found),
        true_seams=len(found & true),
        truth_seams=len(true),
        cells=best_cells,
        first_error=first_error,
        confidence=np.array(conf),
        correct=np.array(correct, dtype=float),
        wrong_cells=wrong_cells,
    )


# --- persistence -----------------------------------------------------------------------------


def save(puzzle: Puzzle, result: Result, model_labels: str, made_from: Iterable[Path] = ()) -> None:
    """``made_from``: the files the solution depends on, in the order of the steps."""
    f = result.board.frame
    doc = {
        "version": FORMAT_VERSION,
        store.INPUTS: store.inputs(puzzle, *made_from),
        "rows": f.rows,
        "cols": f.cols,
        "border": sorted(f.border),
        "method": result.method,
        "model": model_labels,
        "total_llr": result.board.total_llr(),
        "unfilled": [list(c) for c in result.unfilled],
        "margin": sorted(result.margin),
        "reference_shift": list(result.shift),
        "placements": [
            {
                "piece": s.placement.piece,
                "cell": list(s.cell),
                "rotation": s.placement.rotation,
                "step": n,
                "llr": s.llr,
                "confidence": None if math.isnan(s.confidence) else s.confidence,
                "alternatives": [
                    {
                        "piece": a.placement.piece,
                        "rotation": a.placement.rotation,
                        "llr": a.llr,
                        "confidence": a.confidence,
                    }
                    for a in s.alternatives
                ],
            }
            for n, s in enumerate(result.steps)
        ],
    }
    store.write_json(puzzle.work_dir / SOLUTION_FILE, doc, indent=1)


@dataclass
class Stored:
    """A saved solution: the grid, and the placements in the order they were made."""

    frame: Frame
    steps: list[Step]
    margin: frozenset[str]
    shift: tuple[int, int]


def load(puzzle: Puzzle, path: Path | None = None) -> Stored:
    """The solution of the puzzle, or the one in another file."""
    own = puzzle.work_dir / SOLUTION_FILE
    doc = store.read_json(path or own, "solve", (FORMAT_VERSION,))
    if path is None:
        store.check(puzzle, own, doc)
    steps = [
        Step(
            cell=tuple(p["cell"]),
            placement=Placement(p["piece"], p["rotation"]),
            llr=p["llr"],
            confidence=math.nan if p["confidence"] is None else p["confidence"],
            alternatives=[
                Hypothesis(
                    Placement(a["piece"], a["rotation"]), a["llr"], a["llr"], a["confidence"]
                )
                for a in p["alternatives"]
            ],
        )
        for p in doc["placements"]
    ]
    # Files from before the solution in stages have neither margin nor shift.
    return Stored(
        frame=Frame(doc["rows"], doc["cols"], frozenset(doc["border"])),
        steps=steps,
        margin=frozenset(doc.get("margin", [])),
        shift=tuple(doc.get("reference_shift", (0, 0))),
    )


# --- debug output ----------------------------------------------------------------------------


def _confidence_color(conf: float) -> tuple[int, int, int]:
    if math.isnan(conf):
        return (200, 200, 200)
    if conf >= 0.99:
        return (0, 200, 0)
    if conf >= 0.9:
        return (0, 220, 220)
    return (0, 0, 255)


def seam_color(residual_mm: float) -> tuple[int, int, int]:
    """BGR colour for how well two outlines fit."""
    if residual_mm < 0.2:
        return (0, 200, 0)
    return (0, 220, 220) if residual_mm < 0.5 else (0, 0, 255)


def render(
    puzzle: Puzzle,
    result: Result,
    assembly,
    pieces,
    all_sides,
    wrong: set[Cell] | None = None,
    piece_px: int = 100,
) -> np.ndarray:
    """The assembled solution (``assemble.Assembly``): every piece at its fitted pose, outline
    coloured by confidence (green >= 0.99, yellow >= 0.9, red below, grey = start), wrong
    placements crossed out, a dot per seam coloured by its residual (green < 0.2 mm, yellow
    < 0.5 mm, red above). ``piece_px`` is the median chord length in the image."""
    import cv2

    by_id = {p.id: p for p in pieces}
    sides_by_id = {ps.id: ps for ps in all_sides}
    lengths = [s.length for ps in all_sides for s in ps.sides]
    scale = piece_px / float(np.median(lengths))
    margin = piece_px // 2
    placed = [st for st in result.steps if st.placement.piece in assembly.poses]

    def to_plane(pid: str, pts: np.ndarray | None) -> np.ndarray:
        # Contours and corners are in crop coordinates, like the crop images.
        pose = assembly.poses[pid].matrix()
        local = by_id[pid].contour if pts is None else pts
        return scale * (local @ pose[:2, :2].T + pose[:2, 2])

    outlines = {st.placement.piece: to_plane(st.placement.piece, None) for st in placed}
    all_pts = np.vstack(list(outlines.values()))
    offset = margin - all_pts.min(axis=0)
    size = np.ceil(all_pts.max(axis=0) + offset + margin).astype(int)
    w, h = int(size[0]), int(size[1])
    canvas = np.zeros((h, w, 3), np.float32)
    for st in placed:
        pid = st.placement.piece
        crop = cv2.imread(str(puzzle.pieces_dir / f"{pid}.png"), cv2.IMREAD_UNCHANGED)
        pose = assembly.poses[pid].matrix()
        m = scale * pose[:2]
        m[:, 2] += offset
        # Warp only into the piece's bounding box on the canvas.
        lo = np.floor(outlines[pid].min(axis=0) + offset).astype(int) - 2
        hi = np.ceil(outlines[pid].max(axis=0) + offset).astype(int) + 2
        lo, hi = np.maximum(lo, 0), np.minimum(hi, [w, h])
        m[:, 2] -= lo
        bw, bh = int(hi[0] - lo[0]), int(hi[1] - lo[1])
        warped = cv2.warpAffine(crop, m, (bw, bh), flags=cv2.INTER_AREA).astype(np.float32)
        a = warped[:, :, 3:] / 255.0
        region = canvas[lo[1] : hi[1], lo[0] : hi[0]]
        region[:] = region * (1 - a) + warped[:, :, :3] * a
    img = canvas.astype(np.uint8)

    shift = 4
    for n, st in enumerate(result.steps):
        pid = st.placement.piece
        if pid not in outlines:
            continue
        pts = np.round((outlines[pid] + offset) * (1 << shift)).astype(np.int32)
        cv2.polylines(img, [pts], True, _confidence_color(st.confidence), 1, cv2.LINE_AA, shift)
        corners = to_plane(pid, sides_by_id[pid].corners) + offset
        if wrong and st.cell in wrong:
            for i, j in ((0, 2), (1, 3)):
                p0, p1 = corners[i].round().astype(int), corners[j].round().astype(int)
                cv2.line(img, tuple(p0), tuple(p1), (0, 0, 255), 3)
        cx, cy = corners.mean(axis=0).round().astype(int)
        for col, th in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(img, str(n), (cx - 8, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, th)
    for seam in assembly.seams:
        res_mm = puzzle.px_to_mm(assembly.residuals[(seam.tab, seam.blank)])
        color = seam_color(res_mm)
        pid = seam.blank.rsplit("/", 1)[0]
        mid = to_plane(pid, seam.ends).mean(axis=0) + offset
        cv2.circle(img, tuple(mid.round().astype(int)), 4, color, -1, cv2.LINE_AA)
    return img
