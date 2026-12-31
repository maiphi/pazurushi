"""The puzzle board, a fixed grid of cells holding placed pieces.

Directions are numbered clockwise: 0 = top, 1 = right, 2 = bottom, 3 = left. A placement is a
piece and its rotation, the direction its side 0 faces (as ``rotation`` in reference.json).
Sides are numbered clockwise too, so side i faces ``(rotation + i) % 4`` and the side facing
direction d is ``(d - rotation) % 4``.

The grid size is fixed (rows x cols). Each of its four outer edges is either the puzzle border
(sides facing out must be flat) or open: a segment of a larger puzzle that is assembled from
several segments, whose sides facing out have neighbours in another segment.

Seams between occupied neighbours are scored with the calibrated pair LLR (``calibrate``). Pairs
that are not among the stored candidates get a floor value below every stored candidate of the two
sides. Placements that violate the side kinds (a flat side inside the puzzle, tab against tab,
a non-flat side on the border) get ``BoardParams.violation_llr``, by default -inf. Puzzles with
wavy cuts (instead of tabs and blanks) or interior sides that look flat will need a finite value
and further side kinds; all such rules are in ``seam_llr`` and ``edge_llr``.

An optional ``Prior`` from the reference image (``reference``) adds an LLR per placement: high for a
located piece at its located cell and rotation, low for it anywhere else. Pieces the reference
could not locate (e.g. on a gold foil border) more likely belong to cells no located piece
claims.

If there are fewer pieces than cells, some cells stay empty (``Board.missing``). Border and
interior pieces are counted separately, so it is known which kind of cell the holes are in.
"""

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from pazurushi import sides as sides_mod
from pazurushi.calibrate import PairScore
from pazurushi.puzzle import Puzzle, PuzzleError
from pazurushi.sides import PieceSides

TOP, RIGHT, BOTTOM, LEFT = 0, 1, 2, 3
STEP = {TOP: (-1, 0), RIGHT: (0, 1), BOTTOM: (1, 0), LEFT: (0, -1)}  # (drow, dcol)
ALL_EDGES = frozenset(STEP)

Cell = tuple[int, int]


@dataclass(frozen=True)
class Placement:
    piece: str
    rotation: int  # direction side 0 faces

    def side(self, direction: int) -> int:
        """Index of the side facing ``direction``."""
        return (direction - self.rotation) % 4


@dataclass(frozen=True)
class Frame:
    rows: int
    cols: int
    # Outer edges of the grid that are the puzzle border (directions).
    border: frozenset[int] = ALL_EDGES

    def contains(self, cell: Cell) -> bool:
        return 0 <= cell[0] < self.rows and 0 <= cell[1] < self.cols

    def outer_edges(self, cell: Cell) -> list[int]:
        """Directions in which the cell lies on the outer edge of the grid."""
        r, c = cell
        out = []
        if r == 0:
            out.append(TOP)
        if c == self.cols - 1:
            out.append(RIGHT)
        if r == self.rows - 1:
            out.append(BOTTOM)
        if c == 0:
            out.append(LEFT)
        return out

    def flat_sides(self, cell: Cell) -> int:
        """Number of flat sides a piece on this cell needs."""
        return sum(d in self.border for d in self.outer_edges(cell))

    def cells(self) -> list[Cell]:
        return [(r, c) for r in range(self.rows) for c in range(self.cols)]


def neighbour(cell: Cell, direction: int) -> Cell:
    dr, dc = STEP[direction]
    return cell[0] + dr, cell[1] + dc


def piece_class(kinds: list[str]) -> int:
    """Number of flat sides."""
    return sum(k == sides_mod.FLAT for k in kinds)


def grid_shapes(pieces: int, border_pieces: int) -> list[tuple[int, int]]:
    """Grids (rows <= cols) with the given number of pieces, ordered by how far their number of
    border pieces (corners and edges) is from the counted one; exact fits first."""
    shapes = [(r, pieces // r) for r in range(2, math.isqrt(pieces) + 1) if pieces % r == 0]
    return sorted(shapes, key=lambda s: abs(2 * (s[0] + s[1]) - 4 - border_pieces))


def possible_frames(puzzle: Puzzle, all_sides: list[PieceSides]) -> list[Frame]:
    """The grid from puzzle.toml, or those that the number of pieces allows, the most likely one
    first and all of them lying (rows <= cols)."""
    if puzzle.rows and puzzle.cols:
        return [Frame(puzzle.rows, puzzle.cols, puzzle.border)]
    # The nominal number of pieces: some may be missing.
    count = max(puzzle.piece_count, len(all_sides))
    shapes = grid_shapes(count, sum(ps.flats > 0 for ps in all_sides))
    if not shapes:
        raise PuzzleError(f"no grid for {count} pieces, check 'piece_count' in puzzle.toml")
    return [Frame(rows, cols, puzzle.border) for rows, cols in shapes]


DOUBT_UNIT = 1 << 50
WEIGHT_UNIT = 1 << 32


@dataclass(frozen=True)
class PiecePrior:
    """Where the reference image put a piece, and how much to believe it."""

    cell: Cell
    rotation: int
    reliability: float  # probability that cell and rotation are right


# LLR of a piece at cells the reference was not compared with (beyond the grid it was fitted to).
UNKNOWN_CELL_LLR = math.log(0.03)


@dataclass
class CellFits:
    """How well pieces fit the reference at every cell and rotation, for pieces that could not be
    located by features: LLR relative to a uniform prior over all cells and rotations. A piece
    that fits many places about equally gets about the same LLR at all of them, one without
    texture an LLR near 0 wherever its flat sides allow it."""

    row: dict[str, int]  # piece -> index into llr
    llr: np.ndarray  # piece, row, column, rotation
    _weights: dict[str, np.ndarray] = field(init=False, default_factory=dict, repr=False)

    def weight(self, pid: str, inner: bool) -> np.ndarray:
        """Likelihood ratio by cell for one rotation of the piece, in 1 / WEIGHT_UNIT: the mean for
        inner pieces, which may turn, and the rotation that fits the border for others."""
        found = self._weights.get(pid)
        if found is None:
            ratio = np.exp(self.llr[self.row[pid]].astype(np.float64))
            ratio = ratio.mean(axis=2) if inner else ratio.max(axis=2)
            found = self._weights[pid] = np.round(ratio * WEIGHT_UNIT).astype(np.int64)
        return found

    def shifted(self, rows: int, cols: int, frame: Frame) -> "CellFits":
        n, old_rows, old_cols, _ = self.llr.shape
        # The LLR are relative to the number of cells.
        change = math.log(frame.rows * frame.cols / (old_rows * old_cols))
        out = np.full((n, frame.rows, frame.cols, 4), UNKNOWN_CELL_LLR + change, self.llr.dtype)
        r0, r1 = max(rows, 0), min(old_rows + rows, frame.rows)
        c0, c1 = max(cols, 0), min(old_cols + cols, frame.cols)
        if r0 < r1 and c0 < c1:
            out[:, r0:r1, c0:c1] = self.llr[:, r0 - rows : r1 - rows, c0 - cols : c1 - cols]
            out[:, r0:r1, c0:c1] += change
        return CellFits(self.row, out)

    def rotated(self) -> "CellFits":
        return CellFits(self.row, np.roll(np.rot90(self.llr, -1, axes=(1, 2)), 1, axis=3))


@dataclass
class Prior:
    """Placement prior from the reference image, as LLR relative to a uniform prior over all
    cells and rotations (so pieces without information get 0 and the pair LLR stay comparable).

    A located piece is at its cell and rotation with probability P (``reliability``), else
    anywhere: LLR log(P * 4N) there and log((1 - P) * 4N / (4N - 1)) elsewhere, N cells. An
    unlocated piece is at a cell in proportion to the probability that no located piece is there,
    the product of 1 - P over the pieces that claim it: 1 for unclaimed cells. Any rotation.

    Pieces with ``fits`` have an LLR of their own for every cell and rotation, which replaces both.
    If they are located as well, that is their best cell, where islands may start.
    """

    cells: int
    located: dict[str, PiecePrior]
    fits: CellFits | None = None
    at: dict[Cell, list[str]] = field(init=False)
    # 1 - reliability per located piece as integer multiples of 1 / DOUBT_UNIT: sums of them are
    # exact and do not depend on the order.
    doubt: dict[str, int] = field(init=False)
    # LLR of a located piece at its cell and rotation, and anywhere else.
    levels: dict[str, tuple[float, float]] = field(init=False)
    _claimed_llr: dict[Cell, float] = field(init=False)
    _unclaimed_llr: float = field(init=False)

    def __post_init__(self) -> None:
        at: dict[Cell, list[str]] = defaultdict(list)
        for pid, p in self.located.items():
            at[p.cell].append(pid)
        self.at = dict(at)
        self.doubt = {
            pid: round((1.0 - p.reliability) * DOUBT_UNIT) for pid, p in self.located.items()
        }
        places = 4 * self.cells
        self.levels = {
            pid: (
                math.log(p.reliability * places),
                math.log((1.0 - p.reliability) * places / (places - 1)),
            )
            for pid, p in self.located.items()
        }
        left = {
            cell: max(math.prod(1.0 - self.located[pid].reliability for pid in pids), 1e-6)
            for cell, pids in self.at.items()
        }
        # Claims outside the grid make this more than the number of cells.
        free = max(self.cells - len(left), 0) + sum(left.values())
        self._unclaimed_llr = math.log(self.cells / free)
        self._claimed_llr = {cell: self._unclaimed_llr + math.log(v) for cell, v in left.items()}

    def fitted(self, pid: str) -> bool:
        return self.fits is not None and pid in self.fits.row

    def llr(self, cell: Cell, placement: Placement) -> float:
        if self.fitted(placement.piece):
            return float(self.fits.llr[self.fits.row[placement.piece], *cell, placement.rotation])
        p = self.located.get(placement.piece)
        if p is None:
            return self.unlocated_llr(cell)
        here, elsewhere = self.levels[placement.piece]
        return here if p.cell == cell and p.rotation == placement.rotation else elsewhere

    def unlocated_llr(self, cell: Cell) -> float:
        return self._claimed_llr.get(cell, self._unclaimed_llr)

    def shifted(self, rows: int, cols: int, frame: Frame) -> "Prior":
        """The prior with all cells moved, for a board of another size; pieces that end up outside
        are left out."""
        moved = {
            pid: PiecePrior((p.cell[0] + rows, p.cell[1] + cols), p.rotation, p.reliability)
            for pid, p in self.located.items()
        }
        inside = {pid: p for pid, p in moved.items() if frame.contains(p.cell)}
        fits = None if self.fits is None else self.fits.shifted(rows, cols, frame)
        return Prior(frame.rows * frame.cols, inside, fits)

    def rotated(self, rows: int) -> "Prior":
        """The prior for the board turned by 90 degrees clockwise (``rows`` before turning)."""
        return Prior(
            self.cells,
            {
                pid: PiecePrior(
                    (p.cell[1], rows - 1 - p.cell[0]), (p.rotation + 1) % 4, p.reliability
                )
                for pid, p in self.located.items()
            },
            None if self.fits is None else self.fits.rotated(),
        )


@dataclass(frozen=True)
class BoardParams:
    # LLR of a placement that violates the side kinds.
    violation_llr: float = -math.inf
    # Pairs that are not among the stored candidates: this much below the lowest stored LLR
    # of either side.
    floor_margin: float = 1.0


class _PairIndex:
    """Which pairs a side is part of. Stays the same when only the LLR change, and with millions
    of pairs it takes much longer to build than new LLR take to fill in."""

    def __init__(self, pairs: list[tuple[str, str]]):
        self.pairs = pairs
        # Per side the partners, and where the LLR of the pairs are.
        self.of_side: dict[str, list[tuple[int, str]]] = defaultdict(list)
        for n, (tab, blank) in enumerate(pairs):
            self.of_side[tab].append((n, blank))
            self.of_side[blank].append((n, tab))
        self._members = np.array([n for v in self.of_side.values() for n, _ in v], int)
        sizes = [len(v) for v in self.of_side.values()]
        self._starts = np.cumsum([0, *sizes[:-1]]) if sizes else np.zeros(0, int)

    def lowest(self, values: np.ndarray) -> dict[str, float]:
        """The lowest LLR per side."""
        if not self.pairs:
            return {}
        low = np.minimum.reduceat(values[self._members], self._starts)
        return dict(zip(self.of_side, low.tolist(), strict=True))


class PairTable:
    """Calibrated LLR of every pair of sides (tab key, blank key)."""

    def __init__(self, scores: list[PairScore], floor_margin: float = 1.0):
        self.floor_margin = floor_margin
        self._index = _PairIndex([])
        self.set_llr({(s.tab, s.blank): s.llr for s in scores})

    def __getstate__(self) -> tuple:
        # The rest is faster to build again than to send to another process.
        return self.floor_margin, self.llr

    def __setstate__(self, state: tuple) -> None:
        self.floor_margin, llr = state
        self._index = _PairIndex([])
        self.set_llr(llr)

    def set_llr(self, llr: dict[tuple[str, str], float]) -> None:
        """Replace all pairs and their LLR; the floor follows."""
        pairs = list(llr)
        if pairs != self._index.pairs:
            self._index = _PairIndex(pairs)
        self._use(dict(llr), np.array(list(llr.values()), float))

    @property
    def values(self) -> np.ndarray:
        """The LLR of all pairs, in the order of ``llr``."""
        return np.array(list(self.llr.values()), float)

    def set_values(self, values: np.ndarray) -> None:
        """New LLR for the same pairs (e.g. after recalibration), in the order of ``values``."""
        self._use(dict(zip(self._index.pairs, values.tolist(), strict=True)), values)

    def _use(self, llr: dict[tuple[str, str], float], values: np.ndarray) -> None:
        # Place for data derived from the LLR (solver.Candidates).
        self.cached = None
        self.llr = llr
        self.lowest = self._index.lowest(values)
        self.global_lowest = float(values.min()) if len(values) else 0.0

    def partners(self, side: str) -> list[tuple[float, str]]:
        """The stored partners of a side with their LLR, best first."""
        found = self._index.of_side.get(side, [])
        pairs = self._index.pairs
        return sorted(((self.llr[pairs[n]], key) for n, key in found), reverse=True)

    def copy(self) -> "PairTable":
        out = PairTable([], self.floor_margin)
        out._index = self._index
        out.set_llr(self.llr)
        return out

    def get(self, tab: str, blank: str) -> float:
        v = self.llr.get((tab, blank))
        if v is not None:
            return v
        low = min(self.lowest.get(tab, math.inf), self.lowest.get(blank, math.inf))
        if low == math.inf:
            low = self.global_lowest
        return low - self.floor_margin


@dataclass
class Board:
    frame: Frame
    kinds: dict[str, list[str]]  # side kinds per piece
    table: PairTable
    params: BoardParams = field(default_factory=BoardParams)
    cells: dict[Cell, Placement] = field(default_factory=dict)
    where: dict[str, Cell] = field(default_factory=dict)
    prior: Prior | None = None
    # Missing pieces per number of flat sides: cells that need such a piece minus pieces.
    missing: dict[int, int] = field(init=False)
    # Number of flat sides per piece.
    classes: dict[str, int] = field(init=False)
    # Free pieces per class, kept up to date by ``place`` and ``remove``.
    free: dict[int, set[str]] = field(init=False)

    def __post_init__(self) -> None:
        self.classes = {pid: piece_class(k) for pid, k in self.kinds.items()}
        self.free = {n: set() for n in range(5)}
        for pid, n in self.classes.items():
            if pid not in self.where:
                self.free[n].add(pid)
        need = Counter(self.frame.flat_sides(c) for c in self.frame.cells())
        have = Counter(self.classes.values())
        self.missing = {flats: max(0, n - have[flats]) for flats, n in need.items()}

    @staticmethod
    def create(
        frame: Frame,
        all_sides: list[PieceSides],
        scores: list[PairScore],
        params: BoardParams | None = None,
        prior: Prior | None = None,
    ) -> "Board":
        params = params or BoardParams()
        return Board(
            frame=frame,
            kinds={ps.id: [s.kind for s in ps.sides] for ps in all_sides},
            table=PairTable(scores, params.floor_margin),
            params=params,
            prior=prior,
        )

    def empty_copy(self) -> "Board":
        return Board(self.frame, self.kinds, self.table, self.params, prior=self.prior)

    # --- state ---

    def place(self, cell: Cell, placement: Placement) -> None:
        if not self.frame.contains(cell):
            raise ValueError(f"cell {cell} outside the {self.frame.rows} x {self.frame.cols} grid")
        if cell in self.cells:
            raise ValueError(f"cell {cell} is occupied by {self.cells[cell].piece}")
        if placement.piece in self.where:
            raise ValueError(
                f"{placement.piece} is already placed at {self.where[placement.piece]}"
            )
        self.cells[cell] = placement
        self.where[placement.piece] = cell
        self.free[self.classes[placement.piece]].discard(placement.piece)

    def remove(self, cell: Cell) -> Placement:
        placement = self.cells.pop(cell)
        del self.where[placement.piece]
        self.free[self.classes[placement.piece]].add(placement.piece)
        return placement

    def free_pieces(self) -> list[str]:
        return [p for p in self.kinds if p not in self.where]

    def frontier(self) -> list[Cell]:
        """Empty cells next to at least one occupied cell, and with a prior also empty cells
        that a free located piece claims (islands can grow from the reference)."""
        out = set()
        for cell in self.cells:
            for d in STEP:
                n = neighbour(cell, d)
                if self.frame.contains(n) and n not in self.cells:
                    out.add(n)
        if self.prior is not None:
            for cell, pids in self.prior.at.items():
                if (
                    cell not in self.cells
                    and self.frame.contains(cell)
                    and any(pid not in self.where for pid in pids)
                ):
                    out.add(cell)
        return sorted(out)

    def on_frontier(self, cell: Cell) -> bool:
        """Whether ``frontier`` contains the cell."""
        if cell in self.cells or not self.frame.contains(cell):
            return False
        if any(neighbour(cell, d) in self.cells for d in STEP):
            return True
        claims = [] if self.prior is None else self.prior.at.get(cell, [])
        return any(pid not in self.where for pid in claims)

    def occupied_neighbours(self, cell: Cell) -> int:
        return sum(neighbour(cell, d) in self.cells for d in STEP)

    # --- scores ---

    def seam_llr(self, a: Placement, direction: int, b: Placement) -> float:
        """LLR of piece a and its neighbour b in ``direction`` (b's side faces the opposite)."""
        ia, ib = a.side(direction), b.side((direction + 2) % 4)
        ka, kb = self.kinds[a.piece][ia], self.kinds[b.piece][ib]
        key_a, key_b = f"{a.piece}/{ia}", f"{b.piece}/{ib}"
        if ka == sides_mod.TAB and kb == sides_mod.BLANK:
            return self.table.get(key_a, key_b)
        if ka == sides_mod.BLANK and kb == sides_mod.TAB:
            return self.table.get(key_b, key_a)
        return self.params.violation_llr

    def edge_llr(self, cell: Cell, placement: Placement) -> float:
        """Side-kind constraints of a placement independent of its neighbours: flat sides
        exactly on the puzzle border; on open outer edges and inside, no flat sides."""
        kinds = self.kinds[placement.piece]
        outer = self.frame.outer_edges(cell)
        for d in STEP:
            flat = kinds[placement.side(d)] == sides_mod.FLAT
            on_border = d in outer and d in self.frame.border
            if flat != on_border:
                return self.params.violation_llr
        return 0.0

    def hole_llr(self, cell: Cell) -> float:
        """Log-weight of "the piece of this cell is missing" next to the placement LLR of the
        free pieces. If H of the E empty cells of this kind are holes, each of the E - H free
        pieces is here with prior 1 / E and a hole with H / E. All seams to a hole are wrong
        pairs, which is LLR 0."""
        missing = self.missing[self.frame.flat_sides(cell)]
        return math.log(missing) if missing else -math.inf

    def prior_llr(self, cell: Cell, placement: Placement) -> float:
        return 0.0 if self.prior is None else self.prior.llr(cell, placement)

    def placement_llr(self, cell: Cell, placement: Placement) -> float:
        """LLR of putting ``placement`` on the (empty) cell: side constraints, prior and the
        seams to all occupied neighbours."""
        total = self.edge_llr(cell, placement)
        if total == -math.inf:
            return total
        total += self.prior_llr(cell, placement)
        for d in STEP:
            other = self.cells.get(neighbour(cell, d))
            if other is not None:
                total += self.seam_llr(placement, d, other)
        return total

    def pairs(self) -> list[tuple[str, str]]:
        """All tab/blank seams between occupied cells as (tab key, blank key)."""
        out = []
        for cell, p in self.cells.items():
            for d in (RIGHT, BOTTOM):
                q = self.cells.get(neighbour(cell, d))
                if q is None:
                    continue
                ka, kb = f"{p.piece}/{p.side(d)}", f"{q.piece}/{q.side((d + 2) % 4)}"
                if self.kinds[p.piece][p.side(d)] == sides_mod.BLANK:
                    ka, kb = kb, ka
                out.append((ka, kb))
        return out

    def total_llr(self) -> float:
        """Sum over all occupied cells' side constraints and prior, and all seams between
        them."""
        total = 0.0
        for cell, placement in self.cells.items():
            total += self.edge_llr(cell, placement) + self.prior_llr(cell, placement)
            for d in (RIGHT, BOTTOM):
                other = self.cells.get(neighbour(cell, d))
                if other is not None:
                    total += self.seam_llr(placement, d, other)
        return total

    def rotated(self) -> "Board":
        """The whole board turned by 90 degrees clockwise."""
        f = self.frame
        frame = Frame(f.cols, f.rows, frozenset((d + 1) % 4 for d in f.border))
        prior = None if self.prior is None else self.prior.rotated(f.rows)
        out = Board(frame, self.kinds, self.table, self.params, prior=prior)
        for (r, c), p in self.cells.items():
            out.place((c, f.rows - 1 - r), Placement(p.piece, (p.rotation + 1) % 4))
        return out


def truth_board(board: Board, solution) -> Board:
    """The ground-truth layout (groundtruth.Solution) on an empty copy of ``board``, turned by
    90 degrees if the assembled scan has rows and columns the other way round."""
    from pazurushi import groundtruth

    out = board.empty_copy()
    rows = 1 + max(r for r, _ in solution.cells.values())
    if rows != board.frame.rows:
        out.frame = Frame(board.frame.cols, board.frame.rows, board.frame.border)
    for pid, cell in solution.cells.items():
        out.place(cell, Placement(pid, groundtruth.side_direction(solution.poses[pid], 0)))
    if rows != board.frame.rows:
        out = out.rotated()
        out.frame = board.frame
    return out
