"""Which of two pieces with the same shape goes where.

Pieces cut by a repeated die pattern (``twins``) fit each other's places perfectly, so the outlines
say nothing about them. Where the motif is clear, the reference or the colours decide while solving.
Pieces of a plain margin with only a trace of motif, say on one tab, slip through: averaged over all
four seams the difference is lost. Here the twins of a solution are compared directly, by the
reference and by how much the colours jump along the seams (``color.step_cost``).

Neighbours often are twins of neighbours, and exchanged together they still fit each other. Such
groups are exchanged as a whole as well.
"""

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from scipy.spatial import cKDTree

from pazurushi import color, geometry, workers
from pazurushi import sides as sides_mod
from pazurushi.board import STEP, Board, Cell, Placement, neighbour
from pazurushi.geometry import MatchParams
from pazurushi.puzzle import Puzzle
from pazurushi.segment import Piece
from pazurushi.sides import PieceSides
from pazurushi.twins import Twins

Seam = tuple[str, str]  # side keys of tab and blank

# Seams per job, and the number of jobs from which worker processes pay off.
CHUNK = 50
PARALLEL_MIN_JOBS = 20


@dataclass(frozen=True)
class ChoiceParams:
    # Weight of the colour steps against the evidence of the reference.
    step_weight: float = 1.0
    # An exchange has to be better by this much.
    margin: float = 2.0


@dataclass(frozen=True)
class Exchange:
    """Two twins and the cells they are on, with the placements after the exchange."""

    first: Cell
    second: Cell
    on_first: Placement
    on_second: Placement

    @property
    def offset(self) -> Cell:
        return self.second[0] - self.first[0], self.second[1] - self.first[1]


def possible(board: Board, twins: Twins, skip: frozenset[str] = frozenset()) -> list[Exchange]:
    """All pairs of placed twins, except those of two pieces in ``skip``."""
    out = []
    for p, others in twins.of.items():
        for q, turn in others.items():
            if p >= q or p not in board.where or q not in board.where or {p, q} <= skip:
                continue
            a, b = board.where[p], board.where[q]
            # Side i of p is side i + turn of q.
            on_a = Placement(q, (board.cells[a].rotation - turn) % 4)
            on_b = Placement(p, (board.cells[b].rotation + turn) % 4)
            if a > b:
                a, b, on_a, on_b = b, a, on_b, on_a
            out.append(Exchange(a, b, on_a, on_b))
    return sorted(out, key=lambda e: (e.first, e.second))


def _seam(board: Board, a: Placement, d: int, b: Placement) -> Seam | None:
    i, j = a.side(d), b.side((d + 2) % 4)
    keys = f"{a.piece}/{i}", f"{b.piece}/{j}"
    kinds = board.kinds[a.piece][i], board.kinds[b.piece][j]
    if kinds == (sides_mod.TAB, sides_mod.BLANK):
        return keys
    return (keys[1], keys[0]) if kinds == (sides_mod.BLANK, sides_mod.TAB) else None


def seams_needed(board: Board, exchanges: Iterable[Exchange]) -> list[Seam]:
    """Every seam that can occur if any of the exchanges are made."""
    options: dict[Cell, list[Placement]] = defaultdict(list)
    for e in exchanges:
        options[e.first].append(e.on_first)
        options[e.second].append(e.on_second)
    out: dict[Seam, None] = {}
    for cell, new in options.items():
        for d in STEP:
            n = neighbour(cell, d)
            if n not in board.cells:
                continue
            for a in [board.cells[cell], *new]:
                for b in [board.cells[n], *options.get(n, [])]:
                    if (seam := _seam(board, a, d, b)) is not None:
                        out[seam] = None
    return list(out)


def choose(
    board: Board,
    exchanges: list[Exchange],
    cost: Callable[[Seam], float | None],
    params: ChoiceParams | None = None,
) -> dict[Cell, Placement]:
    """The exchanges that make the solution better, as new placements. ``cost``: ``color.step_cost``
    of a seam."""
    params = params or ChoiceParams()
    now = dict(board.cells)
    by_cell: dict[Cell, list[int]] = defaultdict(list)
    for n, e in enumerate(exchanges):
        by_cell[e.first].append(n)
        by_cell[e.second].append(n)
    # Exchanges that share a cell exclude each other: once one is made, the others are stale.
    made: set[int] = set()

    def moves(n: int) -> dict[Cell, Placement]:
        e = exchanges[n]
        if n in made:
            return {e.first: board.cells[e.first], e.second: board.cells[e.second]}
        return {e.first: e.on_first, e.second: e.on_second}

    def usable(n: int) -> bool:
        e = exchanges[n]
        return not any(k in made and k != n for c in (e.first, e.second) for k in by_cell[c])

    def gain(new: dict[Cell, Placement]) -> float:
        total = 0.0
        for cell, p in new.items():
            total += board.prior_llr(cell, p) - board.prior_llr(cell, now[cell])
            for d in STEP:
                n = neighbour(cell, d)
                if n not in now or (n in new and n < cell):
                    continue
                before = _seam(board, now[cell], d, now[n])
                after = _seam(board, p, d, new.get(n, now[n]))
                if before is None or after is None:
                    continue
                old, changed = cost(before), cost(after)
                if old is not None and changed is not None:
                    total += params.step_weight * (old - changed)
        return total

    def groups(n: int) -> list[list[int]]:
        """The exchange alone, and with each one next to it."""
        e = exchanges[n]
        out = [[n]]
        for d in STEP:
            a, b = neighbour(e.first, d), neighbour(e.second, d)
            for k in by_cell.get(a, []):
                other = exchanges[k]
                if (other.first, other.second) == (a, b) and not {a, b} & {e.first, e.second}:
                    out.append([n, k])
        return out

    queue = dict.fromkeys(range(len(exchanges)))
    # Every step makes the solution better by the margin, so this ends.
    while queue:
        n = next(iter(queue))
        del queue[n]
        best, chosen = params.margin, None
        for group in groups(n):
            if not all(usable(k) for k in group):
                continue
            new = {c: p for k in group for c, p in moves(k).items()}
            if (g := gain(new)) > best:
                best, chosen = g, (group, new)
        if chosen is None:
            continue
        group, new = chosen
        now.update(new)
        made ^= set(group)
        for cell in new:
            for c in [cell, *(neighbour(cell, d) for d in STEP)]:
                queue.update(dict.fromkeys(by_cell.get(c, [])))
    return {c: p for c, p in now.items() if p != board.cells[c]}


def step_costs(
    puzzle: Puzzle, pieces: list[Piece], all_sides: list[PieceSides], seams: list[Seam]
) -> dict[Seam, float | None]:
    """``color.step_cost`` for the seams."""
    used = {key.split("/")[0] for seam in seams for key in seam}
    params = color.ColorParams()
    some = [ps for ps in all_sides if ps.id in used]
    strips = color.side_strips(puzzle, [p for p in pieces if p.id in used], some, params)
    curves = {c.key: c for c in geometry.side_curves(pieces, some, MatchParams())}
    window = max(3, round(puzzle.mm_to_px(params.step_window_mm) / params.step_px))
    chunks = [seams[i : i + CHUNK] for i in range(0, len(seams), CHUNK)]
    parts = workers.in_workers(
        _costs, chunks, _state, (curves, strips, window, params), PARALLEL_MIN_JOBS
    )
    return dict(zip(seams, (c for part in parts for c in part), strict=True))


def _state(*args) -> tuple:
    return args


def _costs(state: tuple, seams: list[Seam]) -> list[float | None]:
    curves, strips, window, params = state
    out = []
    for tab, blank in seams:
        match = geometry.match_pair(
            curves[tab], curves[blank], cKDTree(curves[tab].points), MatchParams()
        )
        out.append(color.step_cost(strips[tab], strips[blank], match, window, params))
    return out
