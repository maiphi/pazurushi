"""Phase 6: locate pieces in the reference image (box lid or poster).

The reference shows the motif at an unknown scale and usually with a different crop than the
puzzle, so pieces are located by SIFT features first: every piece's features are matched against
the reference and a similarity transform (rotation, uniform scale, translation) is fitted with
RANSAC. Pieces with enough inliers are located reliably on textured motifs; their median scale is
the scale of the reference relative to the piece scans.

Pieces with too few inliers (homogeneous areas, small pieces) are located by masked normalized
cross-correlation instead, on the reference resampled to the piece scale (as in phase 3).

Transparent pixels (alpha 0) of the reference mark areas that do not show the motif, such as
printing on a box lid or a missing corner. No features are taken from them, and correlation fits
lying mostly on them are dropped: those pieces stay unlocated.

The puzzle grid is then laid into the reference without ground truth: its orientation and cell size
come from the confidently located pieces, its origin from their flat (border) sides: a piece with a
flat side facing left lies in column 0, and so on.

Placements use the conventions of ground-truth poses (groundtruth.Pose), in reference pixels:
``s * R(angle_deg) @ (p - center) + position`` with s the reference scale.
"""

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from puzzled import board as board_mod
from puzzled import groundtruth
from puzzled import sides as sides_mod
from puzzled.puzzle import Puzzle
from puzzled.segment import DEBUG_DIR
from puzzled.sides import PieceSides

REFERENCE_FILE = "reference.json"
FORMAT_VERSION = 1


@dataclass(frozen=True)
class ReferenceParams:
    # Lowe's ratio test for feature matches.
    ratio: float = 0.8
    # RANSAC reprojection threshold in reference pixels.
    ransac_px: float = 4.0
    # Pieces with at least this many inliers are located by their features alone. On 3x24_1 and
    # 150 every piece with >= 5 inliers was correct; wrong ones had 2-3.
    min_inliers: int = 8
    # Fits with fewer inliers (down to weak_inliers) are accepted only if their scale and angle
    # agree with the confident fits: a random fit rarely does. Pieces cut off by the reference
    # border (box lids crop the motif) often have only a few features but are located correctly.
    weak_inliers: int = 4
    weak_scale_tolerance: float = 0.03
    weak_angle_tolerance_deg: float = 3.0
    # Pieces with at least this many inliers determine the reference scale.
    scale_inliers: int = 12
    # The piece mask is eroded by this many px for feature detection (cut-edge fringe).
    mask_erode_px: int = 4
    # Correlation fits with a larger share of their area on masked reference pixels are dropped:
    # the correlation then mostly rates whatever fills the masked area.
    max_masked: float = 0.5


@dataclass
class Placement:
    id: str
    position: tuple[float, float]
    angle_deg: float
    # "sift" (inliers) or "ncc" (normalized correlation); see ReferenceParams.min_inliers.
    method: str
    inliers: int
    score: float
    # Reference coordinates of the piece's 4 corners (same order as PieceSides.corners).
    corners: np.ndarray
    # Grid cell (row, col) and the grid direction its side 0 faces (0 = up, 1 = right, ...).
    cell: tuple[int, int] | None = None
    rotation: int | None = None

    @property
    def confident(self) -> bool:
        return self.method == "sift"


@dataclass
class Grid:
    """Puzzle grid in reference coordinates: cell (r, c) has its centre at
    ``origin + (c + 0.5) * u * width + (r + 0.5) * v * height``."""

    angle_deg: float  # direction of the grid's x axis, counter-clockwise on screen
    width: float
    height: float
    origin: tuple[float, float]
    # Cell index offsets were taken from border pieces (else from the extent of the placements).
    from_border: tuple[bool, bool]

    @property
    def axes(self) -> tuple[np.ndarray, np.ndarray]:
        t = math.radians(self.angle_deg)
        u = np.array([math.cos(t), -math.sin(t)])
        v = np.array([math.sin(t), math.cos(t)])
        return u, v

    def to_grid(self, points: np.ndarray) -> np.ndarray:
        """Continuous (col, row) of reference points (cell centres at half-integers)."""
        u, v = self.axes
        d = np.atleast_2d(points) - np.asarray(self.origin)
        return np.column_stack([d @ u / self.width, d @ v / self.height])

    def cell_center(self, row: int, col: int) -> np.ndarray:
        u, v = self.axes
        return (
            np.asarray(self.origin) + (col + 0.5) * self.width * u + (row + 0.5) * self.height * v
        )


@dataclass
class Localization:
    scale: float
    grid: Grid | None
    placements: dict[str, Placement]
    warnings: list[str]
    # Pieces without a placement: their best fit lies on a masked area of the reference.
    unlocated: list[str] = field(default_factory=list)


# --- reference image -------------------------------------------------------------------------


def read_image(path: Path) -> tuple[np.ndarray, np.ndarray | None] | None:
    """Reference as BGR and its visibility mask (255 = shows the motif), None without an alpha
    channel. None if the file cannot be read."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw.ndim != 3 or raw.shape[2] != 4:
        return image, None
    return image, (raw[:, :, 3] > 0).astype(np.uint8) * 255


def masked_share(corners: np.ndarray, visible: np.ndarray) -> float:
    """Share of a piece's corner rectangle on masked pixels. Area beyond the reference border
    does not count as masked: cropped references are handled by the grid."""
    lo = np.floor(corners.min(axis=0)).astype(int)
    hi = np.ceil(corners.max(axis=0)).astype(int) + 1
    quad = np.zeros((hi[1] - lo[1], hi[0] - lo[0]), np.uint8)
    cv2.fillPoly(quad, [np.round(corners - lo).astype(np.int32)], 1)
    h, w = visible.shape
    x0, y0 = np.clip(lo, 0, (w, h))
    x1, y1 = np.clip(hi, 0, (w, h))
    inside = quad[y0 - lo[1] : y1 - lo[1], x0 - lo[0] : x1 - lo[0]] > 0
    return float((inside & (visible[y0:y1, x0:x1] == 0)).sum() / quad.sum())


# --- features --------------------------------------------------------------------------------


def _sift() -> cv2.SIFT:
    return cv2.SIFT_create()


def _piece_mask(crop_bgra: np.ndarray, erode_px: int) -> np.ndarray:
    mask = (crop_bgra[:, :, 3] > 250).astype(np.uint8) * 255
    if erode_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        mask = cv2.erode(mask, k)
    return mask


def _similarity_parts(m: np.ndarray) -> tuple[float, float]:
    """Scale and counter-clockwise screen angle (degrees) of a 2x3 similarity transform."""
    scale = math.hypot(m[0, 0], m[1, 0])
    # A positive angle of atan2 is clockwise on screen (y down).
    return scale, -math.degrees(math.atan2(m[1, 0], m[0, 0]))


def match_piece(
    crop_bgra: np.ndarray,
    ref_points: np.ndarray,
    matcher: cv2.FlannBasedMatcher,
    params: ReferenceParams,
) -> tuple[np.ndarray | None, int]:
    """Similarity transform crop -> reference and its inlier count (0 without a fit)."""
    gray = cv2.cvtColor(crop_bgra[:, :, :3], cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = _sift().detectAndCompute(
        gray, _piece_mask(crop_bgra, params.mask_erode_px)
    )
    if descriptors is None or len(keypoints) < 2:
        return None, 0
    knn = matcher.knnMatch(descriptors, k=2)
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < params.ratio * m[1].distance]
    if len(good) < 2:
        return None, 0
    src = np.array([keypoints[m.queryIdx].pt for m in good], np.float64)
    dst = ref_points[[m.trainIdx for m in good]]
    m, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=params.ransac_px, maxIters=5000
    )
    if m is None:
        return None, 0
    return m, int(inliers.sum())


def _placement_from_transform(
    pid: str, ps: PieceSides, m: np.ndarray, method: str, inliers: int, score: float
) -> Placement:
    center = ps.corners.mean(axis=0)
    _, angle = _similarity_parts(m)
    corners = ps.corners @ m[:, :2].T + m[:, 2]
    position = m[:, :2] @ center + m[:, 2]
    return Placement(
        id=pid,
        position=(float(position[0]), float(position[1])),
        angle_deg=angle,
        method=method,
        inliers=inliers,
        score=score,
        corners=corners,
    )


# --- grid ------------------------------------------------------------------------------------


def _circular_mean(angles_deg: np.ndarray, period: float) -> float:
    t = np.asarray(angles_deg) * (2 * math.pi / period)
    return math.atan2(np.sin(t).mean(), np.cos(t).mean()) * period / (2 * math.pi)


def side_direction(corners: np.ndarray, side: int, grid_angle_deg: float) -> int:
    """Grid direction a side faces: 0 = up, 1 = right, 2 = down, 3 = left (clockwise contour,
    so a chord running along the grid's x axis is a top side)."""
    chord = corners[(side + 1) % 4] - corners[side]
    angle = -math.degrees(math.atan2(chord[1], chord[0]))  # counter-clockwise on screen
    return int(round((grid_angle_deg - angle) / 90.0)) % 4


def _first_index(raw: np.ndarray, count: int, votes: Counter[int]) -> tuple[int, bool]:
    """Raw index of column (row) 0 and whether it is certain.

    Without votes of border pieces, no located piece has a flat side in this direction, so all of
    them lie in the inner columns 1 .. count - 2.
    """
    if votes:
        return votes.most_common(1)[0][0], True
    highest = int(raw.min()) - 1
    lowest = int(raw.max()) - (count - 2)
    return (lowest + highest) // 2, lowest == highest


def fit_grid(
    placements: list[Placement], all_sides: dict[str, PieceSides], rows: int, cols: int
) -> tuple[Grid, list[str]]:
    """Grid from confidently located pieces: orientation and cell size from their corners,
    origin from their positions modulo the cell size and, for the integer offset, from flat
    sides (a flat side facing left lies in column 0, and so on)."""
    warnings = []
    # Grid orientation modulo 90 degrees: the chord directions of all sides.
    chord_angles = []
    for p in placements:
        for i in range(4):
            d = p.corners[(i + 1) % 4] - p.corners[i]
            chord_angles.append(-math.degrees(math.atan2(d[1], d[0])))
    angle = _circular_mean(np.array(chord_angles), 90.0)
    # Choose the representative closest to the reference's own axes.
    t = math.radians(angle)
    u = np.array([math.cos(t), -math.sin(t)])
    v = np.array([math.sin(t), math.cos(t)])

    widths, heights = [], []
    for p in placements:
        for i in range(4):
            d = p.corners[(i + 1) % 4] - p.corners[i]
            if abs(d @ u) > abs(d @ v):
                widths.append(abs(d @ u))
            else:
                heights.append(abs(d @ v))
    width, height = float(np.median(widths)), float(np.median(heights))

    centers = np.array([p.corners.mean(axis=0) for p in placements])
    gu = centers @ u / width
    gv = centers @ v / height
    # Cell centres lie at half-integers: phase of the lattice.
    phase_u = _circular_mean((gu - 0.5) * 360.0, 360.0) / 360.0
    phase_v = _circular_mean((gv - 0.5) * 360.0, 360.0) / 360.0
    col_raw = np.round(gu - 0.5 - phase_u).astype(int)
    row_raw = np.round(gv - 0.5 - phase_v).astype(int)

    # Integer offsets from border pieces: votes for the index of column/row 0.
    col_votes: Counter[int] = Counter()
    row_votes: Counter[int] = Counter()
    for p, c, r in zip(placements, col_raw, row_raw, strict=True):
        for i, side in enumerate(all_sides[p.id].sides):
            if side.kind != sides_mod.FLAT:
                continue
            direction = side_direction(p.corners, i, angle)
            if direction == 0:
                row_votes[r] += 1
            elif direction == 2:
                row_votes[r - (rows - 1)] += 1
            elif direction == 3:
                col_votes[c] += 1
            else:
                col_votes[c - (cols - 1)] += 1
    from_border = (bool(col_votes), bool(row_votes))
    col0, cols_known = _first_index(col_raw, cols, col_votes)
    row0, rows_known = _first_index(row_raw, rows, row_votes)
    for name, votes, known in (("column", col_votes, cols_known), ("row", row_votes, rows_known)):
        if not votes and not known:
            warnings.append(
                f"no border piece located in {name} direction: grid {name}s are ambiguous"
            )
        elif len(votes) > 1:
            warnings.append(f"border pieces disagree on the grid {name} offset: {dict(votes)}")
    origin = (col0 + phase_u) * width * u + (row0 + phase_v) * height * v
    grid = Grid(
        angle_deg=angle,
        width=width,
        height=height,
        origin=(float(origin[0]), float(origin[1])),
        from_border=from_border,
    )
    return grid, warnings


def assign_cells(placements: dict[str, Placement], grid: Grid) -> None:
    for p in placements.values():
        col, row = grid.to_grid(p.corners.mean(axis=0))[0]
        p.cell = (int(math.floor(row)), int(math.floor(col)))
        p.rotation = side_direction(p.corners, 0, grid.angle_deg)


# --- localization ----------------------------------------------------------------------------


def locate(
    puzzle: Puzzle,
    all_sides: list[PieceSides],
    reference: np.ndarray,
    params: ReferenceParams | None = None,
    visible: np.ndarray | None = None,
) -> Localization:
    """``visible`` is the mask of read_image; without it the whole reference is used."""
    params = params or ReferenceParams()
    sides_by_id = {ps.id: ps for ps in all_sides}
    warnings = []

    gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = _sift().detectAndCompute(gray, visible)
    if descriptors is None:
        raise ValueError("no features in the reference image")
    ref_points = np.array([k.pt for k in keypoints], np.float64)
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))
    matcher.add([descriptors])
    matcher.train()

    fits = {}
    for ps in all_sides:
        crop = cv2.imread(str(puzzle.pieces_dir / f"{ps.id}.png"), cv2.IMREAD_UNCHANGED)
        fits[ps.id] = match_piece(crop, ref_points, matcher, params)

    scales = [_similarity_parts(m)[0] for m, n in fits.values() if n >= params.scale_inliers]
    if not scales:
        raise ValueError("no piece located reliably in the reference image")
    scale = float(np.median(scales))

    placements: dict[str, Placement] = {}
    for pid, (m, n) in fits.items():
        if n >= params.min_inliers:
            placements[pid] = _placement_from_transform(pid, sides_by_id[pid], m, "sift", n, n)
    # Grid orientation modulo 90 degrees from the canonical orientation of confident pieces.
    grid_phase = _circular_mean(
        np.array([p.angle_deg - sides_by_id[pid].angle_deg for pid, p in placements.items()]),
        90.0,
    )
    weak = []
    for pid, (m, n) in fits.items():
        if pid in placements:
            continue
        if n >= params.weak_inliers:
            s_fit, angle = _similarity_parts(m)
            off = (angle - sides_by_id[pid].angle_deg - grid_phase + 45.0) % 90.0 - 45.0
            if (
                abs(s_fit / scale - 1.0) <= params.weak_scale_tolerance
                and abs(off) <= params.weak_angle_tolerance_deg
            ):
                placements[pid] = _placement_from_transform(pid, sides_by_id[pid], m, "sift", n, n)
                continue
        weak.append(pid)

    unlocated = []
    if weak:
        # Normalized correlation on the reference resampled to the piece scale.
        resized = cv2.resize(
            reference, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA
        )
        # The reference shows no seams, so pieces without texture have no outline to search for.
        gt_params = groundtruth.GroundTruthParams(min_texture=0.0)
        poses = groundtruth.locate_pieces(
            puzzle.pieces_dir, [sides_by_id[pid] for pid in weak], resized, gt_params
        )
        for pid in weak:
            ps = sides_by_id[pid]
            pose = poses[pid]
            center = ps.corners.mean(axis=0)
            rot = groundtruth.rotation(pose.angle_deg)
            # Pose (piece scale) -> reference: crop point p maps to scale * (R (p - c) + pos).
            m = np.hstack(
                [scale * rot, (scale * (np.asarray(pose.position) - rot @ center))[:, None]]
            )
            p = _placement_from_transform(pid, ps, m, "ncc", fits[pid][1], pose.score)
            if visible is not None and masked_share(p.corners, visible) > params.max_masked:
                unlocated.append(pid)
            else:
                placements[pid] = p

    grid = None
    if puzzle.rows and puzzle.cols:
        confident = [p for p in placements.values() if p.confident]
        grid, grid_warnings = fit_grid(confident, sides_by_id, puzzle.rows, puzzle.cols)
        warnings += grid_warnings
        assign_cells(placements, grid)
        outside = [
            p.id
            for p in placements.values()
            if p.cell and not (0 <= p.cell[0] < puzzle.rows and 0 <= p.cell[1] < puzzle.cols)
        ]
        if outside:
            warnings.append(f"{len(outside)} pieces outside the grid: {', '.join(sorted(outside))}")
    else:
        warnings.append("rows/cols not set in puzzle.toml: no grid cells")
    return Localization(
        scale=scale,
        grid=grid,
        placements=placements,
        warnings=warnings,
        unlocated=sorted(unlocated),
    )


# --- evaluation ------------------------------------------------------------------------------


def rotate_cells(
    cells: dict[str, tuple[int, int]], rows: int, cols: int, quarter_turns: int
) -> tuple[dict[str, tuple[int, int]], int, int]:
    """Cells of a grid rotated counter-clockwise on screen by quarter_turns * 90 degrees."""
    for _ in range(quarter_turns % 4):
        cells = {pid: (cols - 1 - c, r) for pid, (r, c) in cells.items()}
        rows, cols = cols, rows
    return cells, rows, cols


@dataclass
class Evaluation:
    pieces: int
    cell: int  # cell correct
    near: int  # within one cell (Chebyshev distance)
    rotation: int  # side 0 faces the correct direction
    confident: int
    confident_cell: int
    wrong: list[tuple[str, tuple[int, int] | None, tuple[int, int], str]]


def evaluate(loc: Localization, solution: groundtruth.Solution) -> Evaluation:
    """Cells against ground truth. The assembled scan may lie rotated against the reference: the
    quarter turn between them is the median angle difference of the placements."""
    diffs = [
        loc.placements[pid].angle_deg - pose.angle_deg
        for pid, pose in solution.poses.items()
        if pid in loc.placements and loc.placements[pid].confident
    ]
    turns = int(round(_circular_mean(np.array(diffs), 360.0) / 90.0)) % 4 if diffs else 0
    rows = 1 + max(r for r, _ in solution.cells.values())
    cols = 1 + max(c for _, c in solution.cells.values())
    truth, _, _ = rotate_cells(solution.cells, rows, cols, turns)

    cell = near = rotation = confident = confident_cell = 0
    wrong = []
    for pid, expected in truth.items():
        p = loc.placements.get(pid)
        if p is None:
            continue
        got = p.cell
        ok = got == expected
        cell += ok
        near += got is not None and max(abs(got[0] - expected[0]), abs(got[1] - expected[1])) <= 1
        gt_dir = groundtruth.side_direction(solution.poses[pid], 0)
        # A counter-clockwise quarter turn makes an upward side face left.
        rotation += p.rotation == (gt_dir - turns) % 4
        if p.confident:
            confident += 1
            confident_cell += ok
        if not ok:
            wrong.append((pid, got, expected, p.method))
    return Evaluation(len(truth), cell, near, rotation, confident, confident_cell, wrong)


# --- persistence and debug -------------------------------------------------------------------


def save(puzzle: Puzzle, loc: Localization) -> Path:
    doc = {
        "version": FORMAT_VERSION,
        "reference": puzzle.reference.name if puzzle.reference else None,
        "scale": loc.scale,
        "grid": None
        if loc.grid is None
        else {
            "angle_deg": loc.grid.angle_deg,
            "width": loc.grid.width,
            "height": loc.grid.height,
            "origin": loc.grid.origin,
            "from_border": loc.grid.from_border,
        },
        "pieces": {
            pid: {
                "position": p.position,
                "angle_deg": p.angle_deg,
                "method": p.method,
                "inliers": p.inliers,
                "score": p.score,
                "corners": p.corners.tolist(),
                "cell": p.cell,
                "rotation": p.rotation,
            }
            for pid, p in sorted(loc.placements.items())
        },
    }
    puzzle.work_dir.mkdir(parents=True, exist_ok=True)
    path = puzzle.work_dir / REFERENCE_FILE
    path.write_text(json.dumps(doc, indent=1))
    return path


@dataclass(frozen=True)
class PriorParams:
    """Reliability (probability that cell and rotation are right) per kind of fit. Phase 6 had
    no wrong SIFT fit on 3x24_1 and 150 (174 pieces), so the values are cautious guesses;
    correlation fits of cut-off pieces were wrong in 2 of 4 before the weak SIFT fits."""

    sift: float = 0.99
    sift_weak: float = 0.95  # fewer than ReferenceParams.min_inliers
    ncc: float = 0.7


def load_prior(
    puzzle: Puzzle,
    frame: board_mod.Frame,
    params: PriorParams | None = None,
    min_inliers: int = ReferenceParams.min_inliers,
) -> board_mod.Prior | None:
    """The placement prior from work/reference.json for a board of ``frame``'s size, or None
    without reference.json. A board with rows and columns swapped gets the prior turned by 90
    degrees clockwise; pieces outside the grid are left out (unlocated)."""
    params = params or PriorParams()
    path = puzzle.work_dir / REFERENCE_FILE
    if not path.exists():
        return None
    doc = json.loads(path.read_text())
    located = {}
    for pid, p in doc["pieces"].items():
        if p.get("cell") is None or p.get("rotation") is None:
            continue
        if p["method"] == "sift":
            reliability = params.sift if p["inliers"] >= min_inliers else params.sift_weak
        else:
            reliability = params.ncc
        located[pid] = board_mod.PiecePrior(tuple(p["cell"]), int(p["rotation"]), reliability)
    rows = 1 + max((p.cell[0] for p in located.values()), default=0)
    cols = 1 + max((p.cell[1] for p in located.values()), default=0)
    prior = board_mod.Prior(frame.rows * frame.cols, located)
    if (rows > frame.rows or cols > frame.cols) and rows <= frame.cols and cols <= frame.rows:
        prior = prior.rotated(frame.cols)
    prior = board_mod.Prior(
        prior.cells, {pid: p for pid, p in prior.located.items() if frame.contains(p.cell)}
    )
    return prior


def write_debug(
    puzzle: Puzzle, loc: Localization, reference: np.ndarray, wrong: set[str] | None = None
) -> Path:
    """Reference with the grid and every placement: green = features, orange = correlation,
    red = wrong cell (with ground truth)."""
    img = (reference.astype(np.float32) * 0.6).astype(np.uint8)
    if loc.grid is not None and puzzle.rows and puzzle.cols:
        for r in range(puzzle.rows + 1):
            a = loc.grid.cell_center(r, 0) - 0.5 * loc.grid.width * loc.grid.axes[0]
            a -= 0.5 * loc.grid.height * loc.grid.axes[1]
            b = a + puzzle.cols * loc.grid.width * loc.grid.axes[0]
            cv2.line(
                img,
                tuple(np.round(a).astype(int)),
                tuple(np.round(b).astype(int)),
                (255, 255, 0),
                1,
            )
        for c in range(puzzle.cols + 1):
            a = loc.grid.cell_center(0, c) - 0.5 * loc.grid.width * loc.grid.axes[0]
            a -= 0.5 * loc.grid.height * loc.grid.axes[1]
            b = a + puzzle.rows * loc.grid.height * loc.grid.axes[1]
            cv2.line(
                img,
                tuple(np.round(a).astype(int)),
                tuple(np.round(b).astype(int)),
                (255, 255, 0),
                1,
            )
    wrong = wrong or set()
    for p in loc.placements.values():
        color = (0, 0, 255) if p.id in wrong else (0, 220, 0) if p.confident else (0, 160, 255)
        cv2.polylines(img, [np.round(p.corners).astype(np.int32)], True, color, 2, cv2.LINE_AA)
        # Side 0 marked thicker: shows the rotation.
        a, b = np.round(p.corners[:2]).astype(int)
        cv2.line(img, tuple(a), tuple(b), color, 4, cv2.LINE_AA)
        x, y = np.round(p.corners.mean(axis=0)).astype(int)
        cv2.putText(img, p.id, (x - 30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        if p.cell is not None:
            cv2.putText(
                img,
                f"{p.cell[0]},{p.cell[1]}",
                (x - 20, y + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
            )
    out = puzzle.work_dir / DEBUG_DIR / "reference.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    return out
