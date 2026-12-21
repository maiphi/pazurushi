"""Phase 7: solver.

Start with a corner piece in the top left cell, then repeatedly fill the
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

``assist`` runs the assisted mode against a simulated user (ground truth) and counts the
suggestions the user had to reject.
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
    # Cells left empty because no free piece fits.
    unfilled: list[Cell] = field(default_factory=list)


@dataclass(frozen=True)
class SolverParams:
    alternatives: int = 3  # alternatives stored per step
    lookahead: bool = False
    # Hypotheses per cell (best by placement LLR) refined by the lookahead.
    lookahead_top: int = 10
    # An empty neighbour of the cell enters the lookahead if, with the hypothesis placed, it has
    # at least this many occupied neighbours (2: it closes a corner, i.e. a 2x2 loop).
    loop_neighbours: int = 2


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


def enumerate_hypotheses(
    board: Board, cell: Cell, candidates: Candidates
) -> tuple[list[Hypothesis], float]:
    """Valid hypotheses for an empty cell from the stored candidates of its occupied
    neighbours (unsorted, without confidence), and the log-weight of all other free pieces of
    the right class (one rotation each, at the floor LLR of every seam)."""
    explicit: set[str] = set()
    floor = 0.0
    for d in STEP:
        other = board.cells.get(neighbour(cell, d))
        if other is None:
            continue
        key = f"{other.piece}/{other.side((d + 2) % 4)}"
        for partner in candidates.partners.get(key, []):
            pid = partner.split("/")[0]
            if pid not in board.where:
                explicit.add(pid)
        floor += board.table.lowest.get(key, board.table.global_lowest) - board.table.floor_margin
    out = []
    for pid in explicit:
        for r in range(4):
            p = Placement(pid, r)
            llr = board.placement_llr(cell, p)
            if llr > -math.inf:
                out.append(Hypothesis(p, llr, llr))
    need = cell_class(board, cell)
    rest = sum(
        1
        for pid in board.free_pieces()
        if pid not in explicit and piece_class(board.kinds[pid]) == need
    )
    lump = math.log(rest) + floor if rest else -math.inf
    return out, lump


def log_evidence(board: Board, cell: Cell, candidates: Candidates) -> float:
    """log of the summed likelihood ratio of all free pieces on an empty cell: how well
    *some* piece fits there."""
    hyps, lump = enumerate_hypotheses(board, cell, candidates)
    values = np.array([h.llr for h in hyps] + [lump])
    top = values.max()
    if top == -math.inf:
        return -math.inf
    return float(top + math.log(np.exp(values - top).sum()))


def set_confidences(hyps: list[Hypothesis], lump: float) -> None:
    """Softmax of the scores, with the lump of all other pieces in the denominator."""
    if not hyps:
        return
    scores = np.array([h.score for h in hyps])
    top = max(scores.max(), lump)
    if top == -math.inf:
        for h in hyps:
            h.confidence = 0.0
        return
    weights = np.exp(scores - top)
    total = weights.sum() + math.exp(lump - top)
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
        excluded: set[tuple[Cell, Placement]] | None = None,
    ):
        self.board = board
        self.params = params
        self.candidates = Candidates(board)
        self.excluded = excluded if excluded is not None else set()
        self.cache: dict[Cell, tuple[list[Hypothesis], float]] = {}

    def hypotheses(self, cell: Cell) -> list[Hypothesis]:
        """Hypotheses for an empty cell, best first, with confidences."""
        if cell not in self.cache:
            hyps, lump = enumerate_hypotheses(self.board, cell, self.candidates)
            hyps = [h for h in hyps if (cell, h.placement) not in self.excluded]
            if self.params.lookahead and hyps:
                lump += self._lookahead(cell, hyps)
            set_confidences(hyps, lump)
            hyps.sort(key=lambda h: -h.score)
            self.cache[cell] = (hyps, lump)
        return self.cache[cell][0]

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
                loops.append((n, log_evidence(board, n, self.candidates)))
        if not loops:
            return 0.0
        terms = []
        for h in refined:
            board.place(cell, h.placement)
            term = sum(log_evidence(board, n, self.candidates) - base for n, base in loops)
            board.remove(cell)
            h.score = h.llr + term
            terms.append(term)
        # Hypotheses that make a loop cell unfillable are impossible (-inf); the others and the
        # lump get the typical term of a refined hypothesis.
        finite = [t for t in terms if t > -math.inf]
        rest = float(np.median(finite)) if finite else 0.0
        for h in hyps[len(refined) :]:
            h.score = h.llr + rest
        return rest

    def best(self) -> tuple[Cell, list[Hypothesis]] | None:
        """The frontier cell whose best hypothesis is most certain."""
        best = None
        for cell in self.board.frontier():
            hyps = self.hypotheses(cell)
            if not hyps:
                continue
            key = (hyps[0].confidence, self.board.occupied_neighbours(cell), hyps[0].score)
            if best is None or key > best[0]:
                best = (key, cell, hyps)
        return None if best is None else (best[1], best[2])

    def place(self, cell: Cell, placement: Placement) -> None:
        self.board.place(cell, placement)
        self._invalidate(cell, placement.piece)

    def remove(self, cell: Cell) -> Placement:
        placement = self.board.remove(cell)
        self._invalidate(cell, None)
        return placement

    def exclude(self, cell: Cell, placement: Placement) -> None:
        self.excluded.add((cell, placement))
        self.cache.pop(cell, None)

    def _invalidate(self, cell: Cell, piece: str | None) -> None:
        # Seams change within distance 1, lookahead evidence within distance 2 (and through the
        # set of free pieces everywhere, which is ignored except for the piece itself).
        reach = 2 if self.params.lookahead else 1
        for c in list(self.cache):
            near = abs(c[0] - cell[0]) <= reach and abs(c[1] - cell[1]) <= reach
            uses = piece is not None and any(
                h.placement.piece == piece for h in self.cache[c][0][: self.params.lookahead_top]
            )
            if near or uses or piece is None:
                del self.cache[c]


def method_name(params: SolverParams) -> str:
    return "lookahead" if params.lookahead else "greedy"


def greedy_from(board: Board, start: Placement, params: SolverParams) -> Result:
    search = Search(board.empty_copy(), params)
    search.place((0, 0), start)
    steps = [Step((0, 0), start, 0.0, float("nan"), [])]
    while (found := search.best()) is not None:
        cell, hyps = found
        h = hyps[0]
        search.place(cell, h.placement)
        steps.append(
            Step(cell, h.placement, h.llr, h.confidence, hyps[1 : 1 + params.alternatives])
        )
    b = search.board
    unfilled = [c for c in b.frame.cells() if c not in b.cells]
    return Result(b, steps, method_name(params), unfilled)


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


def solve(board: Board, params: SolverParams | None = None) -> Result:
    """Free run (no user) from every corner start; the run with the highest total LLR wins."""
    params = params or SolverParams()
    starts = corner_starts(board)
    if not starts:
        raise ValueError("no corner piece fits the top left cell")
    runs = [greedy_from(board, s, params) for s in starts]
    return max(runs, key=lambda r: (len(r.board.cells), r.board.total_llr()))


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


def assist(board: Board, truth: Board, params: SolverParams, threshold: float = 0.99) -> Assist:
    """Assisted mode against a simulated user who tries every suggestion physically: a wrong
    suggestion does not fit and is rejected (the hypothesis is excluded), a right one is kept.
    The board therefore stays correct. If no hypothesis of the cell is right, the user places
    the right piece by hand.

    The start is the truth's corner piece in the top left cell, in whichever turn of the whole
    puzzle the solver's grid allows (the solver could also suggest corners; that costs at most
    a few rejections and is left out).
    """
    turned = truth
    for _ in range(4):
        if (turned.frame.rows, turned.frame.cols) == (board.frame.rows, board.frame.cols):
            break
        turned = turned.rotated()
    truth = turned
    search = Search(board.empty_copy(), params)
    search.place((0, 0), truth.cells[(0, 0)])
    conf, before = [], []
    rejections = manual = confident_wrong = confident = 0
    pending = 0
    while len(search.board.cells) < len(truth.cells):
        found = search.best()
        if found is None:
            # Nothing fits anywhere: the user fills the frontier cell with most neighbours.
            cell = max(search.board.frontier(), key=search.board.occupied_neighbours)
            search.place(cell, truth.cells[cell])
            manual += 1
            pending = 0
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
        else:
            rejections += 1
            pending += 1
            if h.confidence >= threshold:
                confident_wrong += 1
            search.exclude(cell, h.placement)
    return Assist(
        board=search.board,
        confidence=np.array(conf),
        rejected_before=np.array(before),
        rejections=rejections,
        manual=manual,
        confident_wrong=confident_wrong,
        confident=confident,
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
    confidence (green >= 0.99, yellow >= 0.9, red below), wrong placements crossed out.

    Pieces are not square, and rows and columns differ slightly in size: column widths and row
    heights are the median chord lengths of the pieces placed in them (sides facing up/down
    resp. left/right); ``cell_px`` is the median column width in the image."""
    import cv2

    by_id = {p.id: p for p in pieces}
    sides_by_id = {ps.id: ps for ps in all_sides}
    f = result.board.frame
    widths: dict[int, list[float]] = defaultdict(list)
    heights: dict[int, list[float]] = defaultdict(list)
    for (r, c), pl in result.board.cells.items():
        chords = sides_by_id[pl.piece].sides
        for d in STEP:
            length = chords[pl.side(d)].length
            (widths[c] if d in (0, 2) else heights[r]).append(length)
    all_widths = [v for vs in widths.values() for v in vs]
    all_heights = [v for vs in heights.values() for v in vs]
    scale = cell_px / float(np.median(all_widths))
    col_w = scale * np.array([np.median(widths[c] or all_widths) for c in range(f.cols)])
    row_h = scale * np.array([np.median(heights[r] or all_heights) for r in range(f.rows)])
    margin = cell_px // 2
    xs0 = margin + np.concatenate([[0.0], np.cumsum(col_w)])
    ys0 = margin + np.concatenate([[0.0], np.cumsum(row_h)])
    h, w = int(np.ceil(ys0[-1])) + margin, int(np.ceil(xs0[-1])) + margin
    canvas = np.zeros((h, w, 3), np.float32)
    patch = int(2 * max(col_w.max(), row_h.max()))
    for step in result.steps:
        p, ps = by_id[step.placement.piece], sides_by_id[step.placement.piece]
        crop = cv2.imread(str(puzzle.pieces_dir / f"{p.id}.png"), cv2.IMREAD_UNCHANGED)
        center = ps.corners.mean(axis=0)
        # Rotating by angle_deg puts side 0 on top; each step of rotation turns 90 deg clockwise.
        angle = ps.angle_deg - 90.0 * step.placement.rotation
        m = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), angle, scale)
        r, c = step.cell
        cx, cy = (xs0[c] + xs0[c + 1]) / 2, (ys0[r] + ys0[r + 1]) / 2
        x0, y0 = int(round(cx)) - patch // 2, int(round(cy)) - patch // 2
        # Sub-pixel remainder of the cell centre goes into the warp.
        m[:, 2] += np.array([cx - x0, cy - y0]) - center
        warped = cv2.warpAffine(crop, m, (patch, patch), flags=cv2.INTER_AREA).astype(np.float32)
        alpha = warped[:, :, 3:] / 255.0
        ys, xs = slice(max(y0, 0), min(y0 + patch, h)), slice(max(x0, 0), min(x0 + patch, w))
        sub = (slice(ys.start - y0, ys.stop - y0), slice(xs.start - x0, xs.stop - x0))
        a = alpha[sub]
        canvas[ys, xs] = canvas[ys, xs] * (1 - a) + warped[sub][:, :, :3] * a
    img = canvas.astype(np.uint8)
    for n, step in enumerate(result.steps):
        r, c = step.cell
        x, y = int(round(xs0[c])), int(round(ys0[r]))
        cw, ch = int(round(col_w[c])), int(round(row_h[r]))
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
        cv2.rectangle(img, (x + 3, y + 3), (x + cw - 4, y + ch - 4), color, 1)
        if wrong and step.cell in wrong:
            cv2.line(img, (x + 8, y + 8), (x + cw - 9, y + ch - 9), (0, 0, 255), 3)
            cv2.line(img, (x + cw - 9, y + 8), (x + 8, y + ch - 9), (0, 0, 255), 3)
        label = str(n)
        for col, th in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(img, label, (x + 6, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, th)
    return img
