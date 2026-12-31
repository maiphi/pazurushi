"""Blocks of pieces that lie some cells off.

The die shapes of a large puzzle can nearly repeat after a few cells. While a gap is filled, a whole
block of pieces may then end up displaced: its pieces fit each other, and only the seams around it
are bad. Taking out the pieces at these seams does not help, as the block itself remains.

Good seams that the solution does not contain show where the block belongs. Each of them stands for
a movement that would make it a seam of the solution. The movement is applied to the piece with all
pieces connected to it by good seams, and rated by the seams around the block before and after.
"""

import math
from collections.abc import Collection
from dataclasses import dataclass

from pazurushi.board import STEP, Board, Cell, Placement, neighbour


@dataclass(frozen=True)
class BlockParams:
    # LLR from which a seam that is not in the solution suggests a movement.
    suggest: float = 0.0
    # A block consists of pieces connected by seams with a higher LLR than this. All values are
    # tried: with a low one too much may be connected, with a high one the block falls apart.
    links: tuple[float, ...] = (0.0, 2.0, 4.0)
    # Larger blocks are the solution itself rather than an error in it.
    largest: int = 300
    # Lowest expected gain, before the gaps are filled, of a movement worth trying.
    expected: float = 10.0
    # A seam between sides that cannot be neighbours counts like this: the piece next to the block
    # may be wrong as well.
    impossible: float = -20.0


@dataclass(frozen=True)
class Move:
    """New placements of a block, and the cells it leaves."""

    placements: dict[Cell, Placement]
    left: frozenset[Cell]
    # Expected gain in total LLR.
    gain: float


# Row and column added after turning clockwise around cell (0, 0) by the third number.
Movement = tuple[int, int, int]


def _turned(cell: Cell, turn: int) -> Cell:
    r, c = cell
    for _ in range(turn % 4):
        r, c = c, -r
    return r, c


def _blocks(board: Board, above: float) -> tuple[dict[Cell, int], list[set[Cell]]]:
    """Groups of pieces connected by seams with a higher LLR: group of every cell, and cells."""
    group: dict[Cell, int] = {}
    members: list[set[Cell]] = []
    for start in board.cells:
        if start in group:
            continue
        n = len(members)
        group[start] = n
        found, todo = {start}, [start]
        while todo:
            cell = todo.pop()
            for d in STEP:
                other = neighbour(cell, d)
                if other not in board.cells or other in group:
                    continue
                if board.seam_llr(board.cells[cell], d, board.cells[other]) > above:
                    group[other] = n
                    found.add(other)
                    todo.append(other)
        members.append(found)
    return group, members


def _suggested(board: Board, cell: Cell, above: float) -> set[tuple[Movement, Cell]]:
    """Movements that bring the piece on ``cell`` next to a good partner, and the partner's cell."""
    out = set()
    p = board.cells[cell]
    for d in STEP:
        for llr, key in board.table.partners(f"{p.piece}/{p.side(d)}"):
            if llr <= above:
                break
            piece, side = key.split("/")
            there = board.where.get(piece)
            if there is None or piece == p.piece:
                continue
            free = (int(side) + board.cells[there].rotation) % 4
            target, turn = neighbour(there, free), (free + 2 - d) % 4
            if target == cell and turn == 0:
                continue
            r, c = _turned(cell, turn)
            out.add(((target[0] - r, target[1] - c, turn), there))
    return out


def _move(board: Board, block: set[Cell], by: Movement, impossible: float) -> Move | None:
    """The block after a movement; None if it does not fit into the frame."""
    new: dict[Cell, Placement] = {}
    gain = 0.0
    for cell in block:
        r, c = _turned(cell, by[2])
        target = r + by[0], c + by[1]
        if not board.frame.contains(target):
            return None
        old = board.cells[cell]
        placement = Placement(old.piece, (old.rotation + by[2]) % 4)
        if board.edge_llr(target, placement) == -math.inf:
            return None
        gain += board.prior_llr(target, placement) - board.prior_llr(cell, old)
        new[target] = placement
    # What becomes of the pieces in the way, and of the cells left, is open: they do not count.
    for cell in block:
        for d in STEP:
            other = neighbour(cell, d)
            if other in board.cells and other not in block and other not in new:
                gain -= max(board.seam_llr(board.cells[cell], d, board.cells[other]), impossible)
    for cell, placement in new.items():
        for d in STEP:
            other = neighbour(cell, d)
            if other in board.cells and other not in block and other not in new:
                gain += max(board.seam_llr(placement, d, board.cells[other]), impossible)
    return Move(new, frozenset(block - new.keys()), gain)


def moves(
    board: Board,
    cells: Collection[Cell],
    locked: Collection[Cell] = frozenset(),
    excluded: Collection[tuple[Cell, Placement]] = frozenset(),
    params: BlockParams | None = None,
) -> list[Move]:
    """Movements of blocks with a piece on one of ``cells`` that promise a better solution, the
    best first. Pieces on ``locked`` cells stay, and ``excluded`` placements are not made."""
    params = params or BlockParams()
    if not cells:
        return []
    suggested = {c: s for c in cells if (s := _suggested(board, c, params.suggest))}
    found: dict[tuple[Movement, frozenset[Cell]], Move] = {}
    for above in params.links:
        group, members = _blocks(board, above)
        done: set[tuple[Movement, int]] = set()
        for cell, movements in suggested.items():
            n = group[cell]
            if len(members[n]) > params.largest:
                continue
            for by, partner in movements:
                # A partner that moves along does not become a neighbour.
                if group[partner] == n or (by, n) in done:
                    continue
                done.add((by, n))
                move = _move(board, members[n], by, params.impossible)
                if move is None or move.gain < params.expected:
                    continue
                if any(c in locked for c in (*move.placements, *move.left)):
                    continue
                if any((c, p) in excluded for c, p in move.placements.items()):
                    continue
                found[by, frozenset(members[n])] = move
    return sorted(found.values(), key=lambda m: (-m.gain, min(m.placements)))
