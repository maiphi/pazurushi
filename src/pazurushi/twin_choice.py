"""Which of two pieces with the same shape goes where.

Pieces cut by a repeated die pattern (``twins``) fit each other's places perfectly, so the outlines
say nothing about them. Where the motif is clear, the reference or the colours decide while solving.
Pieces of a plain margin with only a trace of motif, say on one tab, slip through: averaged over all
four seams the difference is lost. Here the twins of a solution are compared directly, by the
reference and by how much the colours jump along the seams (``color.step_cost``).

Twins at the border are told apart by its straightness (``border``).

Pieces of nearly the same shape are taken for twins now and then. On the board they stand out, as
they do not lie as far apart as the others (``unusual``), and their own outlines, not the averaged
ones, tell which one fits (``shape_costs``).

Neighbours often are twins of neighbours, and exchanged together they still fit each other. Such
groups are exchanged as a whole as well: pairs of neighbours, runs of any length along the border,
and whole regions, which happen without a reference.

Finally, pieces without any twin can have changed places, each in a cell where the shape nearly
fits. Pieces that fit badly where they lie are therefore compared with each other as well
(``misplaced``), by outlines and colours together.
"""

import heapq
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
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
# From this lead on, one of two twins belongs to a place without doubt.
CLEAR = 6.0


@dataclass(frozen=True)
class ChoiceParams:
    # Weight of the colour steps against the evidence of the reference.
    step_weight: float = 1.0
    # An exchange has to be better by this much.
    margin: float = 2.0
    # An exchange of pieces not known as twins costs this much.
    assumed: float = 4.0


# Offsets shared by fewer of the exchanges than this are not those of the repeated pattern.
FREQUENT = 0.2
# Worst fit of a seam that counts, in multiples of the usual residual: beyond, it is just wrong.
WORST_FIT = 7.0
# Pieces whose seams have a lower total LLR than this are in question (``misplaced``). In a right
# solution of 4560 pieces with frayed cuts these are 128 pieces, with clean cuts none.
MISPLACED = -10.0
# Only so many of them, the worst ones: the effort grows with the square of their number.
MISPLACED_MOST = 200


@dataclass(frozen=True)
class Exchange:
    """Two twins and the cells they are on, with the placements after the exchange."""

    first: Cell
    second: Cell
    on_first: Placement
    on_second: Placement
    # Not known as twins, but in the same place of the repeated pattern (``alike``).
    assumed: bool = False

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


def unusual(exchanges: list[Exchange], share: float = FREQUENT) -> list[Exchange]:
    """Exchanges of supposed twins that do not lie as far apart as twins usually do."""
    offsets = Counter(e.offset for e in exchanges)
    return [e for e in exchanges if offsets[e.offset] < share * len(exchanges)]


def alike(board: Board, exchanges: list[Exchange], share: float = FREQUENT) -> list[Exchange]:
    """Further exchanges between cells that lie as far apart as many twins do, if the pieces have
    tabs and blanks on the same sides. Some twins are not recognized, as one of them is damaged;
    left where they are, they would keep the region around them from being exchanged."""
    offsets = Counter(e.offset for e in exchanges)
    taken = {(e.first, e.second) for e in exchanges}
    out = []
    for (rows, cols), count in offsets.items():
        if count < share * len(exchanges):
            continue
        for a, p in board.cells.items():
            b = a[0] + rows, a[1] + cols
            q = board.cells.get(b)
            if q is None or (a, b) in taken:
                continue
            if all(
                board.kinds[p.piece][p.side(d)] == board.kinds[q.piece][q.side(d)] for d in STEP
            ):
                out.append(Exchange(a, b, q, p, assumed=True))
    return sorted(out, key=lambda e: (e.first, e.second))


def misplaced(board: Board, below: float = MISPLACED) -> list[Exchange]:
    """All possible exchanges between two pieces that fit badly where they are."""

    def fits(pid: str, cell: Cell) -> list[Placement]:
        """The piece in every rotation that has the same kinds of sides as the present one."""
        old, kinds = board.cells[cell], board.kinds
        turned = (Placement(pid, r) for r in range(4))
        return [
            p
            for p in turned
            if all(kinds[pid][p.side(d)] == kinds[old.piece][old.side(d)] for d in STEP)
        ]

    bad = []
    for cell, p in board.cells.items():
        near = {d: board.cells.get(neighbour(cell, d)) for d in STEP}
        llr = sum(board.seam_llr(p, d, q) for d, q in near.items() if q is not None)
        if llr < below:
            bad.append((llr, cell))
    bad = sorted(cell for _, cell in sorted(bad)[:MISPLACED_MOST])
    out = []
    for i, a in enumerate(bad):
        for b in bad[i + 1 :]:
            if abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1:
                continue
            on_a = fits(board.cells[b].piece, a)
            on_b = fits(board.cells[a].piece, b) if on_a else []
            out += [Exchange(a, b, p, q, assumed=True) for p in on_a for q in on_b]
    return out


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


def gain(
    board: Board,
    now: dict[Cell, Placement],
    new: dict[Cell, Placement],
    cost: Callable[[Seam], float | None],
    weight: float = 1.0,
) -> float:
    """How much better the solution ``now`` gets with ``new`` placements."""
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
                total += weight * (old - changed)
    return total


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
    by_pair = {(e.first, e.second): n for n, e in enumerate(exchanges)}
    # Exchanges that share a cell exclude each other: once one is made, the others are stale.
    made: set[int] = set()

    def moves(n: int) -> dict[Cell, Placement]:
        e = exchanges[n]
        if n in made:
            return {e.first: board.cells[e.first], e.second: board.cells[e.second]}
        return {e.first: e.on_first, e.second: e.on_second}

    def cells_of(n: int) -> tuple[Cell, Cell]:
        return exchanges[n].first, exchanges[n].second

    def on_border(cell: Cell) -> bool:
        return board.classes[board.cells[cell].piece] > 0

    def usable(n: int) -> bool:
        e = exchanges[n]
        return not any(k in made and k != n for c in (e.first, e.second) for k in by_cell[c])

    def better_by(state: dict[Cell, Placement], group: list[int], new: dict) -> float:
        """``gain`` with the price of assumed twins."""
        price = sum(
            -params.assumed if k in made else params.assumed for k in group if exchanges[k].assumed
        )
        return gain(board, state, new, cost, params.step_weight) - price

    def groups(n: int) -> list[list[int]]:
        """The exchange alone, and with each one next to it."""
        out = [[n]]
        for d in STEP:
            group, e = [n], exchanges[n]
            while True:
                pair = neighbour(e.first, d), neighbour(e.second, d)
                k = by_pair.get(pair)
                if k is None or set(pair) & {c for m in group for c in cells_of(m)}:
                    break
                group = [*group, k]
                out.append(group)
                e = exchanges[k]
                if not (on_border(e.first) and on_border(e.second)):
                    break
        return out

    queue = dict.fromkeys(range(len(exchanges)))

    def settle() -> None:
        # Every step makes the solution better by the margin, so this ends.
        while queue:
            step()

    def step() -> None:
        n = next(iter(queue))
        del queue[n]
        best, chosen = params.margin, None
        for group in groups(n):
            if not all(usable(k) for k in group):
                continue
            new = {c: p for k in group for c, p in moves(k).items()}
            if (g := better_by(now, group, new)) > best:
                best, chosen = g, (group, new)
        if chosen is not None:
            apply(*chosen)

    def apply(group: list[int], new: dict[Cell, Placement]) -> None:
        nonlocal made
        now.update(new)
        made ^= set(group)
        for cell in new:
            for c in [cell, *(neighbour(cell, d) for d in STEP)]:
                queue.update(dict.fromkeys(by_cell.get(c, [])))

    def best_region() -> tuple[float, list[int]]:
        """The region whose exchange gains most. Neighbours are merged, the strongest bond first,
        with the bonds between the same two regions added up (greedy additive edge contraction).
        Where exchanging only one side would be better, the bond is negative and stays a border."""
        nodes = [n for n in by_pair.values() if usable(n)]
        single = {n: better_by(now, [n], moves(n)) for n in nodes}
        bonds: dict[int, dict[int, float]] = {n: {} for n in nodes}
        for n in nodes:
            e = exchanges[n]
            for d in (1, 2):
                k = by_pair.get((neighbour(e.first, d), neighbour(e.second, d)))
                if k is None or k not in single or set(cells_of(n)) & set(cells_of(k)):
                    continue
                both = better_by(now, [n, k], moves(n) | moves(k))
                bonds[n][k] = bonds[k][n] = both - single[n] - single[k]
        gains, members = dict(single), {n: [n] for n in nodes}
        best, chosen = 0.0, []
        heap = [(-v, n, k) for n in nodes for k, v in bonds[n].items() if n < k and v > 0]
        heapq.heapify(heap)
        while heap:
            v, n, k = heapq.heappop(heap)
            if n not in bonds or bonds[n].get(k) != -v:
                continue  # changed since then
            if len(bonds[n]) < len(bonds[k]):
                n, k = k, n
            gains[n] += gains.pop(k) - v
            members[n] += members.pop(k)
            for m, bond in bonds.pop(k).items():
                del bonds[m][k]
                if m == n:
                    continue
                bonds[n][m] = bonds[m][n] = bonds[n].get(m, 0.0) + bond
                if bonds[n][m] > 0:
                    heapq.heappush(heap, (-bonds[n][m], min(n, m), max(n, m)))
            if gains[n] > best:
                best, chosen = gains[n], list(members[n])
        return best, chosen

    settle()
    while True:
        _, group = best_region()
        new = {c: p for k in group for c, p in moves(k).items()}
        # Exchanges of a region must not share a cell.
        if len(new) < 2 * len(group) or better_by(now, group, new) <= params.margin:
            break
        apply(group, new)
        settle()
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


def shape_costs(
    pieces: list[Piece], all_sides: list[PieceSides], seams: list[Seam], usual: list[Seam]
) -> dict[Seam, float]:
    """How badly the outlines of the seams fit, in nats: half the squared residual, relative to the
    median of the ``usual`` seams."""
    if not seams or not usual:
        return {}
    used = {key.split("/")[0] for seam in [*seams, *usual] for key in seam}
    some = [ps for ps in all_sides if ps.id in used]
    curves = {c.key: c for c in geometry.side_curves(pieces, some, MatchParams())}
    every = list(dict.fromkeys([*usual, *seams]))
    chunks = [every[i : i + CHUNK] for i in range(0, len(every), CHUNK)]
    parts = workers.in_workers(_residuals, chunks, _state, (curves,), PARALLEL_MIN_JOBS)
    residuals = dict(zip(every, (r for part in parts for r in part), strict=True))
    typical = max(float(np.median([residuals[s] for s in usual])), 1e-6)
    return {s: min(residuals[s] / typical, WORST_FIT) ** 2 / 2 for s in seams}


def _state(*args) -> tuple:
    return args


def _residuals(state: tuple, seams: list[Seam]) -> list[float]:
    (curves,) = state
    return [
        geometry.match_pair(curves[t], curves[b], cKDTree(curves[t].points), MatchParams()).rms
        for t, b in seams
    ]


def _costs(state: tuple, seams: list[Seam]) -> list[float | None]:
    curves, strips, window, params = state
    out = []
    for tab, blank in seams:
        match = geometry.match_pair(
            curves[tab], curves[blank], cKDTree(curves[tab].points), MatchParams()
        )
        out.append(color.step_cost(strips[tab], strips[blank], match, window, params))
    return out
