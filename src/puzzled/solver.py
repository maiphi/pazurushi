"""Phase 7: solver.

Greedy baseline: start with a corner piece in the top left cell, then repeatedly fill the
frontier cell whose best hypothesis is most certain. A hypothesis is a free piece with a
rotation on an empty cell, scored by ``Board.placement_llr`` (side constraints plus the LLR of
the seams to all occupied neighbours). The confidence of a cell's best hypothesis is its
posterior under "exactly one free piece belongs here": a softmax over all hypotheses of the
cell, comparable across cells with different numbers of occupied neighbours.

Only pieces among the stored candidates of an occupied neighbour's facing side are scored
explicitly. Every other free piece would get the floor LLR on that seam; they enter the
softmax as one lump (count times the floor), which slightly overestimates their weight.

Without a reference image the solution is defined only up to turning the whole puzzle by
180 degrees (90 for square grids): of the four corners only two can end up top left. The
greedy run is therefore started from every corner piece and the run with the highest total
LLR is kept.
"""

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from puzzled import sides as sides_mod
from puzzled.board import STEP, Board, Cell, Placement, neighbour
from puzzled.puzzle import Puzzle

SOLUTION_FILE = "solution.json"
FORMAT_VERSION = 1


@dataclass
class Hypothesis:
    placement: Placement
    llr: float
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
    # Cells left empty because no free piece fits.
    unfilled: list[Cell] = field(default_factory=list)


@dataclass(frozen=True)
class SolverParams:
    alternatives: int = 3  # alternatives stored per step


class Candidates:
    """Partner sides per side key from the board's pair table, best first."""

    def __init__(self, board: Board):
        by_side: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for (tab, blank), llr in board.table.llr.items():
            by_side[tab].append((llr, blank))
            by_side[blank].append((llr, tab))
        self.partners = {k: [key for _, key in sorted(v, reverse=True)] for k, v in by_side.items()}


def piece_class(kinds: list[str]) -> int:
    """Number of flat sides."""
    return sum(k == sides_mod.FLAT for k in kinds)


def cell_class(board: Board, cell: Cell) -> int:
    """Number of flat sides a piece on this cell needs."""
    return sum(d in board.frame.border for d in board.frame.outer_edges(cell))


def hypotheses(board: Board, cell: Cell, candidates: Candidates) -> tuple[list[Hypothesis], float]:
    """Scored hypotheses for an empty cell, best first, with confidences. Also returns the
    softmax weight lumped onto pieces that are not stored candidates of any neighbour (as
    log-weight)."""
    explicit: set[str] = set()
    floor = 0.0
    for d in STEP:
        other = board.cells.get(neighbour(cell, d))
        if other is None:
            continue
        side = other.side((d + 2) % 4)
        key = f"{other.piece}/{side}"
        for partner in candidates.partners.get(key, []):
            pid = partner.split("/")[0]
            if pid not in board.where:
                explicit.add(pid)
        floor += board.table.lowest.get(key, board.table.global_lowest) - board.table.floor_margin
    need = cell_class(board, cell)
    out = []
    for pid in explicit:
        for r in range(4):
            p = Placement(pid, r)
            llr = board.placement_llr(cell, p)
            if llr > -math.inf:
                out.append(Hypothesis(p, llr))
    # Free pieces of the right class that are no candidate of any neighbour: one rotation each.
    rest = sum(
        1
        for pid in board.free_pieces()
        if pid not in explicit and piece_class(board.kinds[pid]) == need
    )
    lump = math.log(rest) + floor if rest else -math.inf
    if out:
        llrs = np.array([h.llr for h in out])
        top = max(llrs.max(), lump)
        weights = np.exp(llrs - top)
        total = weights.sum() + math.exp(lump - top)
        for h, w in zip(out, weights, strict=True):
            h.confidence = float(w / total)
    out.sort(key=lambda h: -h.llr)
    return out, lump


def greedy_from(board: Board, start: Placement, params: SolverParams) -> Result:
    board = board.empty_copy()
    candidates = Candidates(board)
    board.place((0, 0), start)
    steps = [Step((0, 0), start, 0.0, float("nan"), [])]
    dead: set[Cell] = set()
    while True:
        best = None
        for cell in board.frontier():
            if cell in dead:
                continue
            hyps, _ = hypotheses(board, cell, candidates)
            if not hyps:
                continue
            key = (hyps[0].confidence, board.occupied_neighbours(cell), hyps[0].llr)
            if best is None or key > best[0]:
                best = (key, cell, hyps)
        if best is None:
            break
        _, cell, hyps = best
        h = hyps[0]
        board.place(cell, h.placement)
        steps.append(
            Step(cell, h.placement, h.llr, h.confidence, hyps[1 : 1 + params.alternatives])
        )
    unfilled = [c for c in board.frame.cells() if c not in board.cells]
    return Result(board, steps, "greedy", unfilled)


def corner_starts(board: Board) -> list[Placement]:
    """Every corner piece in the rotation that fits the top left cell."""
    out = []
    for pid, kinds in board.kinds.items():
        if piece_class(kinds) != 2:
            continue
        for r in range(4):
            p = Placement(pid, r)
            if board.edge_llr((0, 0), p) == 0.0:
                out.append(p)
    return out


def solve_greedy(board: Board, params: SolverParams | None = None) -> Result:
    params = params or SolverParams()
    starts = corner_starts(board)
    if not starts:
        raise ValueError("no corner piece fits the top left cell")
    runs = [greedy_from(board, s, params) for s in starts]
    return max(runs, key=lambda r: (len(r.board.cells), r.board.total_llr()))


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
    # Per step (after the start): placement confidence and whether all its seams are true.
    confidence: np.ndarray
    correct: np.ndarray
    wrong_cells: set[Cell]


def evaluate(result: Result, truth: Board) -> Evaluation:
    true = seams(truth)
    found = seams(result.board)
    best_cells = 0
    turned = truth
    for _ in range(4):
        if (turned.frame.rows, turned.frame.cols) == (
            result.board.frame.rows,
            result.board.frame.cols,
        ):
            same = sum(turned.cells.get(c) == p for c, p in result.board.cells.items())
            best_cells = max(best_cells, same)
        turned = turned.rotated()
    # Local correctness of each placement: its seams to the pieces placed before it.
    replay = result.board.empty_copy()
    first_error = None
    conf, correct = [], []
    wrong_cells = set()
    for n, step in enumerate(result.steps):
        ok = True
        for d in STEP:
            q = replay.cells.get(neighbour(step.cell, d))
            if q is not None:
                pair = frozenset(
                    (
                        f"{step.placement.piece}/{step.placement.side(d)}",
                        f"{q.piece}/{q.side((d + 2) % 4)}",
                    )
                )
                ok &= pair in true
        replay.place(step.cell, step.placement)
        if not ok:
            wrong_cells.add(step.cell)
        if n == 0:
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


def save(puzzle: Puzzle, result: Result, model_labels: str) -> None:
    f = result.board.frame
    doc = {
        "version": FORMAT_VERSION,
        "rows": f.rows,
        "cols": f.cols,
        "border": sorted(f.border),
        "method": result.method,
        "model": model_labels,
        "total_llr": result.board.total_llr(),
        "unfilled": [list(c) for c in result.unfilled],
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
    puzzle.work_dir.mkdir(parents=True, exist_ok=True)
    (puzzle.work_dir / SOLUTION_FILE).write_text(json.dumps(doc, indent=1))


# --- debug output ----------------------------------------------------------------------------


def render(
    puzzle: Puzzle,
    result: Result,
    pieces,
    all_sides,
    wrong: set[Cell] | None = None,
    cell_px: int = 100,
) -> np.ndarray:
    """The solution as an image: every piece turned into its cell, cell outline coloured by
    confidence (green >= 0.99, yellow >= 0.9, red below), wrong placements crossed out."""
    import cv2

    by_id = {p.id: p for p in pieces}
    sides_by_id = {ps.id: ps for ps in all_sides}
    lengths = [s.length for ps in all_sides for s in ps.sides]
    scale = cell_px / float(np.median(lengths))
    f = result.board.frame
    margin = cell_px // 2
    h, w = f.rows * cell_px + 2 * margin, f.cols * cell_px + 2 * margin
    canvas = np.zeros((h, w, 3), np.float32)
    patch = 2 * cell_px
    for step in result.steps:
        p, ps = by_id[step.placement.piece], sides_by_id[step.placement.piece]
        crop = cv2.imread(str(puzzle.pieces_dir / f"{p.id}.png"), cv2.IMREAD_UNCHANGED)
        center = ps.corners.mean(axis=0)
        # Rotating by angle_deg puts side 0 on top; each step of rotation turns 90 deg clockwise.
        angle = ps.angle_deg - 90.0 * step.placement.rotation
        m = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), angle, scale)
        m[:, 2] += np.array([patch / 2, patch / 2]) - center
        warped = cv2.warpAffine(crop, m, (patch, patch), flags=cv2.INTER_AREA).astype(np.float32)
        alpha = warped[:, :, 3:] / 255.0
        r, c = step.cell
        y0 = margin + r * cell_px + cell_px // 2 - patch // 2
        x0 = margin + c * cell_px + cell_px // 2 - patch // 2
        ys, xs = slice(max(y0, 0), min(y0 + patch, h)), slice(max(x0, 0), min(x0 + patch, w))
        sub = (slice(ys.start - y0, ys.stop - y0), slice(xs.start - x0, xs.stop - x0))
        a = alpha[sub]
        canvas[ys, xs] = canvas[ys, xs] * (1 - a) + warped[sub][:, :, :3] * a
    img = canvas.astype(np.uint8)
    for n, step in enumerate(result.steps):
        r, c = step.cell
        x, y = margin + c * cell_px, margin + r * cell_px
        conf = step.confidence
        color = (
            (200, 200, 200)
            if math.isnan(conf)
            else (0, 200, 0)
            if conf >= 0.99
            else (0, 220, 220)
            if conf >= 0.9
            else (0, 0, 255)
        )
        cv2.rectangle(img, (x + 3, y + 3), (x + cell_px - 4, y + cell_px - 4), color, 1)
        if wrong and step.cell in wrong:
            cv2.line(img, (x + 8, y + 8), (x + cell_px - 9, y + cell_px - 9), (0, 0, 255), 3)
            cv2.line(img, (x + cell_px - 9, y + 8), (x + 8, y + cell_px - 9), (0, 0, 255), 3)
        label = str(n)
        for col, th in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(img, label, (x + 6, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, th)
    return img
