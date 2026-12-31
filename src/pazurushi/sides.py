"""Split piece contours into four sides and classify them.

1. Resample the contour at uniform arc length and smooth it lightly.
2. Corner candidates: points where two straight arms meet at a convex angle of about 90 degrees.
   Arm length scales with the piece size. Tab bulbs are convex but their arms are not straight;
   tab necks turn the wrong way.
3. Choose the 4 candidates that best form a rectangle (right angles, equal opposite sides, low
   candidate cost).
4. Refine each corner as the intersection of lines fitted to its two arms. Corners of real pieces
   are slightly rounded, so the intersection is more stable than any contour point.
5. Classify each side by its maximum deviation from the chord between its corners: flat, tab
   (outwards) or blank (inwards).

Contours from ``segment`` have positive shoelace area in image coordinates (x right, y down), i.e.
they run clockwise on screen. Sides are therefore numbered clockwise; side 0 is chosen as the one
whose chord is closest to horizontal left-to-right, so that after rotating by ``angle_deg`` the
sides are top, right, bottom, left.

Pieces are generally not exact rectangles (grid lines of many cuts are slightly wavy or slanted),
so ``angle_deg`` is the orientation of the best-fitting rectangle: the mean of the four chord
directions, each reduced by its nominal multiple of 90 degrees.
"""

import contextlib
import itertools
import math
from collections.abc import Collection
from dataclasses import dataclass, replace

import cv2
import numpy as np

from pazurushi import images, store, workers
from pazurushi.puzzle import Puzzle
from pazurushi.segment import DEBUG_DIR, PIECES_FILE, Piece

SIDES_FILE = "sides.json"
FORMAT_VERSION = 1
# From this many pieces on, starting processes is worth it.
PARALLEL_MIN_PIECES = 200

FLAT, TAB, BLANK = "flat", "tab", "blank"
JOINED = "tab+blank"  # only as a sum, see expected_counts
CORNER, EDGE, INTERIOR, INVALID = "corner", "edge", "interior", "invalid"


@dataclass(frozen=True)
class SidesParams:
    # Resampling step along the contour (px).
    step_px: float = 1.0
    # Smoothing of the resampled contour (sigma in samples).
    smooth_sigma: float = 1.0
    # Arm length for corner detection as a fraction of the piece size (sqrt of area).
    arm_ratio: float = 0.1
    # Tolerated deviation of the turning angle from 90 degrees (soft, degrees).
    angle_tolerance_deg: float = 20.0
    # Tolerated arm deviation from a straight line as a fraction of the arm length (soft).
    straightness_tolerance: float = 0.06
    # Number of best candidates considered for the rectangle search.
    max_candidates: int = 12
    # The body rectangle covers at least this fraction of the piece area (four large tabs leave
    # about two thirds). Rejects a rectangle around half of the piece.
    min_body_ratio: float = 0.55
    # The body rectangle covers at least this fraction of the puzzle's median body rectangle
    # (correct ones: 0.77 and more; rectangles between tab necks: about 0.6).
    min_typical_ratio: float = 0.7
    # A side is flat if its maximum deviation from the chord is below this fraction of its length.
    flat_ratio: float = 0.1


@dataclass
class Side:
    kind: str
    # Split indices into the piece's original contour; the side runs from start to end
    # (inclusive), wrapping around the end of the contour.
    start: int
    end: int
    length: float  # chord length between the refined corners (px)
    depth: float  # signed maximum deviation from the chord, outwards positive (px)


@dataclass
class PieceSides:
    id: str
    kind: str
    corners: np.ndarray  # (4, 2) refined corners, crop coordinates; side i runs corners[i]->[i+1]
    angle_deg: float  # rectangle orientation; rotating by this angle makes side 0 the top
    cost: float  # rectangle fit cost (lower is better), for spotting doubtful pieces
    sides: list[Side]

    @property
    def flats(self) -> int:
        return sum(s.kind == FLAT for s in self.sides)


class SidesError(Exception):
    pass


# --- geometry helpers ------------------------------------------------------------------------


def resample(contour: np.ndarray, step: float) -> np.ndarray:
    """Closed contour resampled at (approximately) uniform arc length."""
    closed = np.vstack([contour, contour[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(int(round(s[-1] / step)), 8)
    t = np.linspace(0.0, s[-1], n, endpoint=False)
    return np.column_stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])])


def smooth_closed(points: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return points
    r = int(math.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    padded = np.vstack([points[-r:], points, points[:r]])
    return np.column_stack(
        [np.convolve(padded[:, j], k, mode="valid") for j in range(points.shape[1])]
    )


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def polygon_area(points: np.ndarray) -> float:
    """Signed area, positive for polygons running clockwise on screen."""
    return 0.5 * float(_cross(points, np.roll(points, -1, axis=0)).sum())


def _line_deviation(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    d = b - a
    n = np.linalg.norm(d)
    if n == 0:
        return float("inf")
    return float(np.abs(_cross(points - a, d)).max() / n)


def fit_line(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Total least squares line: (point on line, unit direction)."""
    c = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - c)
    return c, vt[0]


def intersect(p: np.ndarray, d: np.ndarray, q: np.ndarray, e: np.ndarray) -> np.ndarray | None:
    denom = _cross(d, e)
    if abs(denom) < 1e-9:
        return None
    t = _cross(q - p, e) / denom
    return p + t * d


# --- corner detection ------------------------------------------------------------------------


def corner_costs(points: np.ndarray, arm: int, params: SidesParams) -> np.ndarray:
    """Cost per contour point of being a piece corner (lower is better, inf = impossible)."""
    n = len(points)
    idx = np.arange(n)
    back = points[(idx - arm) % n]
    fwd = points[(idx + arm) % n]
    d_b = points - back
    d_f = fwd - points
    turn = np.degrees(np.arctan2(_cross(d_b, d_f), np.einsum("ij,ij->i", d_b, d_f)))

    costs = np.full(n, np.inf)
    for i in np.flatnonzero(np.abs(turn - 90.0) < 3 * params.angle_tolerance_deg):
        arm_b = points[(i - np.arange(arm + 1)) % n]
        arm_f = points[(i + np.arange(arm + 1)) % n]
        dev = max(
            _line_deviation(arm_b, back[i], points[i]), _line_deviation(arm_f, points[i], fwd[i])
        )
        costs[i] = abs(turn[i] - 90.0) / params.angle_tolerance_deg + dev / (
            params.straightness_tolerance * arm
        )
    return costs


def candidate_indices(costs: np.ndarray, window: int, limit: int) -> list[int]:
    """Local minima of the cost (non-maximum suppression on a closed contour)."""
    n = len(costs)
    finite = np.flatnonzero(np.isfinite(costs))
    order = finite[np.argsort(costs[finite])]
    chosen: list[int] = []
    for i in order:
        if all(min(abs(i - j), n - abs(i - j)) > window for j in chosen):
            chosen.append(int(i))
            if len(chosen) == limit:
                break
    return sorted(chosen)


def rectangle_cost(quad: np.ndarray) -> float:
    """How far the quadrilateral (clockwise on screen) is from a rectangle; 0 is perfect."""
    edges = np.roll(quad, -1, axis=0) - quad
    lengths = np.linalg.norm(edges, axis=1)
    if lengths.min() <= 0:
        return float("inf")
    # Interior turn at each vertex should be +90 degrees for a convex clockwise rectangle.
    prev = np.roll(edges, 1, axis=0)
    turn = np.degrees(np.arctan2(_cross(prev, edges), np.einsum("ij,ij->i", prev, edges)))
    angle_cost = np.abs(turn - 90.0).sum() / 10.0
    mean = lengths.mean()
    side_cost = (abs(lengths[0] - lengths[2]) + abs(lengths[1] - lengths[3])) / mean * 5.0
    return float(angle_cost + side_cost)


def find_corners(
    points: np.ndarray, arm: int, params: SidesParams, min_body: float = 0.0
) -> tuple[list[int], float]:
    costs = corner_costs(points, arm, params)
    candidates = candidate_indices(costs, window=arm, limit=params.max_candidates)
    if len(candidates) < 4:
        raise SidesError(f"only {len(candidates)} corner candidates")
    min_area = max(params.min_body_ratio * polygon_area(points), min_body)
    best: tuple[float, tuple[int, ...]] | None = None
    for combo in itertools.combinations(candidates, 4):
        if polygon_area(points[list(combo)]) < min_area:
            continue
        total = rectangle_cost(points[list(combo)]) + float(costs[list(combo)].sum())
        if best is None or total < best[0]:
            best = (total, combo)
    if best is None:
        raise SidesError("no corner candidates enclose the piece body")
    return list(best[1]), best[0]


def refine_corner(points: np.ndarray, i: int, arm: int) -> np.ndarray:
    """Intersection of lines fitted to the two arms, skipping the rounded tip."""
    n = len(points)
    skip = max(2, arm // 4)
    arm_b = points[(i - np.arange(skip, arm + 1)) % n]
    arm_f = points[(i + np.arange(skip, arm + 1)) % n]
    p, d = fit_line(arm_b)
    q, e = fit_line(arm_f)
    x = intersect(p, d, q, e)
    if x is None or np.linalg.norm(x - points[i]) > arm:
        return points[i]
    return x


# --- sides -----------------------------------------------------------------------------------


def side_points(contour: np.ndarray, start: int, end: int) -> np.ndarray:
    """Contour points from start to end inclusive, wrapping around."""
    if end >= start:
        return contour[start : end + 1]
    return np.vstack([contour[start:], contour[: end + 1]])


def to_side_frame(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Points in the side frame: x along the chord a->b (0..length), y outwards."""
    d = b - a
    length = np.linalg.norm(d)
    u = d / length
    # Interior lies to the right of the direction of travel on screen (clockwise contour),
    # algebraically to the left; the outward normal is (u_y, -u_x).
    normal = np.array([u[1], -u[0]])
    rel = points - a
    return np.column_stack([rel @ u, rel @ normal])


def classify_side(frame_points: np.ndarray, length: float, flat_ratio: float) -> tuple[str, float]:
    y = frame_points[:, 1]
    k = int(np.argmax(np.abs(y)))
    depth = float(y[k])
    if abs(depth) < flat_ratio * length:
        return FLAT, depth
    return (TAB if depth > 0 else BLANK), depth


def piece_kind(kinds: list[str]) -> str:
    flats = [k == FLAT for k in kinds]
    count = sum(flats)
    if count == 0:
        return INTERIOR
    if count == 1:
        return EDGE
    if count == 2 and any(flats[i] and flats[(i + 1) % 4] for i in range(4)):
        return CORNER
    return INVALID


def analyze_piece(piece: Piece, params: SidesParams, min_body: float = 0.0) -> PieceSides:
    """Corners and sides of a piece whose body rectangle covers at least ``min_body`` px^2."""
    contour = piece.contour
    points = smooth_closed(resample(contour, params.step_px), params.smooth_sigma)
    arm = max(3, int(round(params.arm_ratio * math.sqrt(piece.area_px) / params.step_px)))
    idx, cost = find_corners(points, arm, params, min_body)
    corners = np.array([refine_corner(points, i, arm) for i in idx])

    # Split indices in the original contour: nearest original point to each refined corner.
    splits = [int(np.argmin(np.linalg.norm(contour - c, axis=1))) for c in corners]

    # Side 0: chord direction closest to left-to-right on screen.
    chords = np.roll(corners, -1, axis=0) - corners
    angles = np.degrees(np.arctan2(chords[:, 1], chords[:, 0]))
    first = int(np.argmin(np.abs(angles)))
    corners = np.roll(corners, -first, axis=0)
    splits = splits[first:] + splits[:first]
    angles = np.roll(angles, -first)
    # Deviation of each chord from its nominal direction (0, 90, 180, 270 degrees from side 0).
    nominal = angles[0] + 90.0 * np.arange(4)
    deviation = (angles - nominal + 180.0) % 360.0 - 180.0
    angle = float(angles[0] + deviation.mean())

    sides = []
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        start, end = splits[i], splits[(i + 1) % 4]
        frame = to_side_frame(side_points(contour, start, end), a, b)
        length = float(np.linalg.norm(b - a))
        kind, depth = classify_side(frame, length, params.flat_ratio)
        sides.append(Side(kind=kind, start=start, end=end, length=length, depth=depth))

    return PieceSides(
        id=piece.id,
        kind=piece_kind([s.kind for s in sides]),
        corners=corners,
        angle_deg=angle,
        cost=cost,
        sides=sides,
    )


def _same(params: SidesParams) -> SidesParams:
    return params


def _analyze_job(params: SidesParams, piece: Piece) -> PieceSides | str:
    """The sides of a piece, or why they were not found."""
    try:
        return analyze_piece(piece, params)
    except SidesError as e:
        return str(e)


def analyze_pieces(
    pieces: list[Piece], params: SidesParams
) -> tuple[list[PieceSides], dict[str, str]]:
    """All pieces of a puzzle: (results, reason per failed piece).

    Pieces of one puzzle have similar body rectangles. Those far below the median are searched
    again with a lower bound and more corner candidates (a rounded corner may rank behind the tab
    necks); if that finds nothing, the first result is kept.
    """
    wider = replace(params, max_candidates=2 * params.max_candidates)
    results: list[PieceSides] = []
    failed: dict[str, str] = {}
    found = workers.in_workers(_analyze_job, pieces, _same, (params,), PARALLEL_MIN_PIECES)
    for piece, result in zip(pieces, found, strict=True):
        if isinstance(result, str):
            failed[piece.id] = result
        else:
            results.append(result)
    if not results:
        return results, failed
    bodies = [polygon_area(r.corners) for r in results]
    min_body = params.min_typical_ratio * float(np.median(bodies))
    by_id = {p.id: p for p in pieces}
    for k, body in enumerate(bodies):
        if body < min_body:
            with contextlib.suppress(SidesError):
                results[k] = analyze_piece(by_id[results[k].id], wider, min_body)
    return results, failed


# --- checks against the grid -----------------------------------------------------------------


def expected_counts(
    rows: int, cols: int, border: Collection[int] = frozenset(range(4))
) -> dict[str, int]:
    """Piece kinds and side counts of a regular rows x cols grid with straight sides on the edges
    ``border``. Along the other edges any side may be a tab or a blank, so that only their sum
    (``JOINED``) is certain."""
    corners = sum(d in border and (d + 1) % 4 in border for d in range(4))
    flat = sum(rows if d % 2 else cols for d in border)
    edges = flat - 2 * corners
    joined = 4 * rows * cols - flat
    out = {
        CORNER: corners,
        EDGE: edges,
        INTERIOR: rows * cols - corners - edges,
        FLAT: flat,
        JOINED: joined,
    }
    if len(border) == 4:
        out |= {TAB: joined // 2, BLANK: joined // 2}
    return out


def counts(results: list[PieceSides]) -> dict[str, int]:
    out = dict.fromkeys([CORNER, EDGE, INTERIOR, INVALID, TAB, BLANK, FLAT], 0)
    for r in results:
        out[r.kind] += 1
        for s in r.sides:
            out[s.kind] += 1
    out[JOINED] = out[TAB] + out[BLANK]
    return out


# --- persistence -----------------------------------------------------------------------------


def save(puzzle: Puzzle, results: list[PieceSides], failed: dict[str, str]) -> None:
    doc = {
        "version": FORMAT_VERSION,
        store.INPUTS: store.inputs(puzzle, puzzle.pieces_dir / PIECES_FILE),
        "pieces": [
            {
                "id": r.id,
                "kind": r.kind,
                "corners": r.corners.tolist(),
                "angle_deg": r.angle_deg,
                "cost": r.cost,
                "sides": [vars(s) for s in r.sides],
            }
            for r in results
        ],
        "failed": failed,
    }
    store.write_json(puzzle.pieces_dir / SIDES_FILE, doc, indent=1)


def load(puzzle: Puzzle) -> list[PieceSides]:
    path = puzzle.pieces_dir / SIDES_FILE
    doc = store.read_json(path, "sides", (FORMAT_VERSION,))
    store.check(puzzle, path, doc)
    return [
        PieceSides(
            id=e["id"],
            kind=e["kind"],
            corners=np.array(e["corners"]),
            angle_deg=e["angle_deg"],
            cost=e["cost"],
            sides=[Side(**s) for s in e["sides"]],
        )
        for e in doc["pieces"]
    ]


# --- debug output ----------------------------------------------------------------------------

SIDE_COLORS = {FLAT: (160, 160, 160), TAB: (60, 60, 230), BLANK: (230, 140, 40)}  # BGR


def render_canonical(crop_bgra: np.ndarray, piece: Piece, ps: PieceSides, size: int, scale: float):
    """Piece rotated so that side 0 is on top, sides coloured by kind, on a dark tile."""
    center = ps.corners.mean(axis=0)
    m = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), ps.angle_deg, scale)
    m[:, 2] += np.array([size / 2, size / 2]) - center
    rgb = crop_bgra[:, :, :3].astype(np.float32) * (crop_bgra[:, :, 3:] / 255.0)
    tile = cv2.warpAffine(rgb.astype(np.uint8), m, (size, size), flags=cv2.INTER_CUBIC)
    tile = (tile * 0.55).astype(np.uint8)  # dim the motif so the overlay stands out

    def tf(p: np.ndarray) -> np.ndarray:
        return p @ m[:, :2].T + m[:, 2]

    shift = 4
    for side in ps.sides:
        pts = tf(side_points(piece.contour, side.start, side.end))
        pts = np.round(pts * (1 << shift)).astype(np.int32)
        cv2.polylines(tile, [pts], False, SIDE_COLORS[side.kind], 2, cv2.LINE_AA, shift)
    for c in tf(ps.corners):
        cv2.circle(tile, (int(round(c[0])), int(round(c[1]))), 4, (0, 255, 255), -1, cv2.LINE_AA)
    label = f"{ps.id} {ps.kind}"
    for color, thickness in (((0, 0, 0), 4), ((255, 255, 255), 1)):
        cv2.putText(tile, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, thickness)
    cv2.putText(
        tile,
        f"cost {ps.cost:.2f}",
        (6, size - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (200, 200, 200),
        1,
    )
    return tile


def write_contact_sheet(
    puzzle: Puzzle, pieces: list[Piece], results: list[PieceSides], columns: int = 6
) -> str:
    by_id = {p.id: p for p in pieces}
    extent = max(max(by_id[r.id].bbox[2], by_id[r.id].bbox[3]) for r in results)
    scale = max(1.0, 220 / extent)
    size = int(extent * scale * 1.15)
    tiles = []
    for r in results:
        piece = by_id[r.id]
        crop = cv2.imread(str(puzzle.pieces_dir / f"{piece.id}.png"), cv2.IMREAD_UNCHANGED)
        tiles.append(render_canonical(crop, piece, r, size, scale))
    while len(tiles) % columns:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)]
    out = puzzle.pieces_dir / DEBUG_DIR
    path = out / "sides.png"
    images.write(path, np.vstack(rows))
    return str(path)
