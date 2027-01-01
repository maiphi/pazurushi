"""Ground truth from a scan of the assembled puzzle.

Puzzles larger than the scanner are scanned in overlapping tiles, which are stitched into one
mosaic first (see mosaic.py); everything below works on that mosaic. Images scanned at another
resolution than the pieces are resampled to the puzzle's dpi first (see load_image).

Every piece is located in the assembled scan by template matching (same scale, so only position
and rotation are unknown):

1. Coarse search on a downscaled image for the 4 orientations of the canonically oriented piece.
   Pieces without texture (white border, empty sea) are searched by their outline instead: the
   template then includes a narrow dark ring around the piece, which fits the seams.
2. Refinement at full resolution: position and a small residual angle (pieces are not exact
   rectangles and the assembled puzzle may lie slightly rotated).

Neighbours are then derived geometrically: two sides are adjacent when their corners coincide in
the assembled scan (corner i of one side on corner i+1 of the other, since all contours run
clockwise). This needs no grid assumption and yields the (piece, side) pairs used to evaluate
matching. Grid cells are derived from the neighbour graph afterwards.

Pieces that contradict the grid (two on one cell, tab on tab, no connection) are taken out and
assigned to the cells left empty, see ``repair``. This concerns pieces without texture.

A solution that has been checked can become the ground truth as well (``from_layout``).

A pose maps crop coordinates p of a piece to assembled coordinates:
``R(angle_deg) @ (p - center) + position``, with R rotating counter-clockwise on screen (OpenCV
convention) and center the mean of the piece's 4 refined corners.
"""

import math
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from pazurushi import identity, segment, store, workers
from pazurushi import images as images_mod
from pazurushi import sides as sides_mod
from pazurushi.assemble import Layout
from pazurushi.board import Board, Frame, Placement
from pazurushi.puzzle import IMAGE_SUFFIXES, Puzzle
from pazurushi.segment import DEBUG_DIR, Piece
from pazurushi.sides import PieceSides

SOLUTION_FILE = "solution.json"
# Version 2: list of images (tiles) with their transforms into the mosaic.
FORMAT_VERSION = 2
READABLE_VERSIONS = (1, 2)
# Below this number of pieces, starting worker processes does not pay off.
PARALLEL_MIN_PIECES = 50
# The same for ``repair``, which tries every piece at many cells.
REPAIR_MIN_PIECES = 8


@dataclass(frozen=True)
class GroundTruthParams:
    # Downscale factor for the coarse search.
    coarse_factor: int = 4
    # Residual angle search range and step at full resolution (degrees).
    angle_range_deg: float = 2.0
    angle_step_deg: float = 0.25
    # The piece mask is eroded by this many px so that seams in the assembled scan are ignored.
    mask_erode_px: int = 3
    # Pieces whose brightness varies less than this (standard deviation) are located by their
    # outline: the mask is widened by outline_px and the coarse search uses a smaller factor,
    # because the seams are only one or two px wide.
    min_texture: float = 10.0
    outline_px: int = 2
    outline_coarse_factor: int = 2
    # repair: search range around the expected centre of an empty cell.
    repair_margin_px: float = 15.0
    # Corners of adjacent sides must coincide within this fraction of the median side length.
    corner_tolerance: float = 0.12
    # Matches with a lower normalized correlation are reported.
    min_score: float = 0.7


@dataclass
class Pose:
    id: str
    position: tuple[float, float]
    angle_deg: float
    score: float
    # Assembled-scan coordinates of the piece's 4 corners (same order as PieceSides.corners).
    corners: np.ndarray


@dataclass
class Solution:
    poses: dict[str, Pose]
    # Adjacent sides: (piece a, side a, piece b, side b) with a < b.
    pairs: list[tuple[str, int, str, int]]
    # Grid cell (row, col) per piece, if the neighbour graph forms a consistent grid.
    cells: dict[str, tuple[int, int]]
    warnings: list[str]
    # Pieces that nobody can tell apart, as in ``twins.Twins.of``: same shape and no motif.
    interchangeable: dict[str, dict[str, int]] = field(default_factory=dict)
    # ``identity.places`` of the pieces; empty in files of older versions.
    places: dict = field(default_factory=dict)

    def partners(self) -> dict[str, str]:
        """The adjacent side of every side, as "piece/side"."""
        out = {}
        for a, i, b, j in self.pairs:
            out[f"{a}/{i}"] = f"{b}/{j}"
            out[f"{b}/{j}"] = f"{a}/{i}"
        return out


def rotation(angle_deg: float) -> np.ndarray:
    """2x2 rotation, counter-clockwise on screen (y down), like cv2.getRotationMatrix2D."""
    t = math.radians(angle_deg)
    return np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])


def transform(points: np.ndarray, center: np.ndarray, angle_deg: float, position) -> np.ndarray:
    return (points - center) @ rotation(angle_deg).T + np.asarray(position)


def rotated_template(
    crop_bgra: np.ndarray, center: np.ndarray, angle_deg: float, erode_px: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotated piece image and mask on a square canvas; returns (bgr, mask, canvas centre).

    A negative ``erode_px`` widens the mask into the dark background around the piece.
    """
    h, w = crop_bgra.shape[:2]
    size = int(math.ceil(math.hypot(w, h))) + 2
    half = np.array([size / 2, size / 2])
    m = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), angle_deg, 1.0)
    m[:, 2] += half - center
    warped = cv2.warpAffine(crop_bgra, m, (size, size), flags=cv2.INTER_LINEAR)
    mask = (warped[:, :, 3] > 250).astype(np.uint8)
    if erode_px != 0:
        size = 2 * abs(erode_px) + 1
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        mask = cv2.erode(mask, k) if erode_px > 0 else cv2.dilate(mask, k)
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    bgr = np.ascontiguousarray(warped[y0:y1, x0:x1, :3])
    mask = np.ascontiguousarray(mask[y0:y1, x0:x1])
    return bgr, mask, half - (x0, y0)


def _match(image: np.ndarray, templ: np.ndarray, mask: np.ndarray) -> tuple[float, np.ndarray]:
    """Best normalized correlation and the top-left location (sub-pixel)."""
    mask3 = cv2.merge([mask.astype(np.float32)] * 3)
    res = cv2.matchTemplate(image, templ, cv2.TM_CCOEFF_NORMED, mask=mask3)
    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
    _, score, _, (x, y) = cv2.minMaxLoc(res)
    return float(score), np.array([x, y], float) + _subpixel_peak(res, x, y)


def _subpixel_peak(res: np.ndarray, x: int, y: int) -> np.ndarray:
    def parabola(a: float, b: float, c: float) -> float:
        d = a - 2 * b + c
        return 0.0 if d >= 0 else 0.5 * (a - c) / d

    dx = parabola(res[y, x - 1], res[y, x], res[y, x + 1]) if 0 < x < res.shape[1] - 1 else 0.0
    dy = parabola(res[y - 1, x], res[y, x], res[y + 1, x]) if 0 < y < res.shape[0] - 1 else 0.0
    return np.array([dx, dy])


def locate_piece(
    assembled: np.ndarray,
    assembled_small: np.ndarray,
    crop_bgra: np.ndarray,
    ps: PieceSides,
    params: GroundTruthParams,
) -> Pose:
    center = ps.corners.mean(axis=0)
    f = params.coarse_factor

    # Coarse: 4 orientations on the downscaled image.
    best = None
    for k in range(4):
        angle = ps.angle_deg + 90.0 * k
        templ, mask, _ = rotated_template(crop_bgra, center, angle, params.mask_erode_px)
        small_t = cv2.resize(templ, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA)
        small_m = cv2.resize(mask, small_t.shape[1::-1], interpolation=cv2.INTER_AREA) > 0.99
        if (
            small_t.shape[0] >= assembled_small.shape[0]
            or small_t.shape[1] >= assembled_small.shape[1]
        ):
            continue
        score, loc = _match(assembled_small, small_t, small_m.astype(np.uint8))
        if best is None or score > best[0]:
            best = (score, angle, loc * f)
    if best is None:
        raise ValueError(f"{ps.id}: piece larger than the assembled scan")
    _, coarse_angle, coarse_loc = best
    pose = refine_pose(assembled, crop_bgra, ps, coarse_angle, coarse_loc, 2 * f + 2, params)
    if pose is None:
        raise ValueError(f"{ps.id}: refinement window outside the assembled scan")
    return pose


def refine_pose(
    assembled: np.ndarray,
    crop_bgra: np.ndarray,
    ps: PieceSides,
    coarse_angle: float,
    coarse_loc: np.ndarray,
    margin: float,
    params: GroundTruthParams,
) -> Pose | None:
    """Residual angle and position at full resolution, within ``margin`` px of the template
    position ``coarse_loc``; None if the window lies outside the scan."""
    center = ps.corners.mean(axis=0)
    best_fine = None
    steps = int(round(params.angle_range_deg / params.angle_step_deg))
    for i in range(-steps, steps + 1):
        angle = coarse_angle + i * params.angle_step_deg
        templ, mask, tcenter = rotated_template(crop_bgra, center, angle, params.mask_erode_px)
        th, tw = mask.shape
        x0 = int(max(coarse_loc[0] - margin, 0))
        y0 = int(max(coarse_loc[1] - margin, 0))
        x1 = int(min(coarse_loc[0] + margin + tw, assembled.shape[1]))
        y1 = int(min(coarse_loc[1] + margin + th, assembled.shape[0]))
        window = assembled[y0:y1, x0:x1]
        if window.shape[0] < th or window.shape[1] < tw:
            continue
        score, loc = _match(window, templ, mask)
        if best_fine is None or score > best_fine[0]:
            best_fine = (score, angle, loc + (x0, y0) + tcenter)
    if best_fine is None:
        return None
    score, angle, position = best_fine
    return Pose(
        id=ps.id,
        position=(float(position[0]), float(position[1])),
        angle_deg=float(angle),
        score=score,
        corners=transform(ps.corners, center, angle, position),
    )


def find_pairs(
    poses: dict[str, Pose], all_sides: dict[str, PieceSides], tolerance_ratio: float
) -> list[tuple[str, int, str, int]]:
    """Adjacent sides: corner i of one side on corner i+1 of the other, both within tolerance."""
    entries = []  # (piece id, side index, start corner, end corner)
    for pid, pose in poses.items():
        for i, side in enumerate(all_sides[pid].sides):
            if side.kind != sides_mod.FLAT:
                entries.append((pid, i, pose.corners[i], pose.corners[(i + 1) % 4]))
    if not entries:
        return []
    lengths = [s.length for ps in all_sides.values() for s in ps.sides]
    tol = tolerance_ratio * float(np.median(lengths))
    mids = np.array([(a + b) / 2 for _, _, a, b in entries])
    tree = cKDTree(mids)
    pairs = set()
    for k, (pid, i, a0, a1) in enumerate(entries):
        for m in tree.query_ball_point(mids[k], tol):
            qid, j, b0, b1 = entries[m]
            if qid == pid:
                continue
            if np.linalg.norm(a0 - b1) < tol and np.linalg.norm(a1 - b0) < tol:
                pairs.add(tuple(sorted([(pid, i), (qid, j)])))
    return sorted((a[0], a[1], b[0], b[1]) for a, b in pairs)


# Screen directions of a chord (clockwise contour): left-to-right = top side, etc.
_DIRECTION_STEP = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}  # (drow, dcol) across the side


def side_direction(pose: Pose, side: int) -> int:
    """0 = top, 1 = right, 2 = bottom, 3 = left in the assembled scan."""
    chord = pose.corners[(side + 1) % 4] - pose.corners[side]
    angle = math.degrees(math.atan2(chord[1], chord[0]))  # 0 = left-to-right
    return int(round(angle / 90.0)) % 4


def grid_cells(
    poses: dict[str, Pose], pairs: list[tuple[str, int, str, int]]
) -> tuple[dict[str, tuple[int, int]], list[str]]:
    """Grid cells by walking the neighbour graph; reports inconsistencies."""
    adjacency: dict[str, list[tuple[str, int]]] = {pid: [] for pid in poses}
    for a, i, b, j in pairs:
        adjacency[a].append((b, side_direction(poses[a], i)))
        adjacency[b].append((a, side_direction(poses[b], j)))
    warnings = []
    cells: dict[str, tuple[int, int]] = {}
    for start in poses:
        if start in cells:
            continue
        if cells:
            warnings.append(f"neighbour graph is not connected (component at {start})")
        cells[start] = (0, 0)
        queue = deque([start])
        while queue:
            pid = queue.popleft()
            r, c = cells[pid]
            for other, direction in adjacency[pid]:
                dr, dc = _DIRECTION_STEP[direction]
                cell = (r + dr, c + dc)
                if other not in cells:
                    cells[other] = cell
                    queue.append(other)
                elif cells[other] != cell:
                    warnings.append(f"inconsistent cells for {pid} and {other}")
    r0 = min(r for r, _ in cells.values())
    c0 = min(c for _, c in cells.values())
    cells = {pid: (r - r0, c - c0) for pid, (r, c) in cells.items()}
    occupied: dict[tuple[int, int], str] = {}
    for pid, cell in cells.items():
        if cell in occupied:
            warnings.append(f"{pid} and {occupied[cell]} share cell {cell}")
        occupied[cell] = pid
    return cells, warnings


def contradicting_pieces(
    poses: dict[str, Pose],
    all_sides: dict[str, PieceSides],
    pairs: list[tuple[str, int, str, int]],
) -> tuple[set[str], dict[str, tuple[int, int]]]:
    """Pieces that contradict the grid, and the cells of all others."""
    neighbours: dict[str, set[str]] = {pid: set() for pid in poses}
    suspects = set()
    for a, i, b, j in pairs:
        neighbours[a].add(b)
        neighbours[b].add(a)
        if {all_sides[a].sides[i].kind, all_sides[b].sides[j].kind} != {
            sides_mod.TAB,
            sides_mod.BLANK,
        }:
            suspects |= {a, b}
    components: list[set[str]] = []
    left = set(poses)
    while left:
        component, stack = set(), [min(left)]
        while stack:
            pid = stack.pop()
            if pid not in component:
                component.add(pid)
                stack += neighbours[pid] - component
        components.append(component)
        left -= component
    main = max(components, key=len)
    suspects |= set(poses) - main
    cells, _ = grid_cells(
        {pid: pose for pid, pose in poses.items() if pid in main},
        [pair for pair in pairs if pair[0] in main],
    )
    by_cell: dict[tuple[int, int], list[str]] = {}
    for pid, cell in cells.items():
        by_cell.setdefault(cell, []).append(pid)
    for pids in by_cell.values():
        if len(pids) > 1:
            suspects.update(pids)
    return suspects, {pid: cell for pid, cell in cells.items() if pid not in suspects}


def repair(
    pieces_dir: Path,
    assembled: np.ndarray,
    poses: dict[str, Pose],
    all_sides: dict[str, PieceSides],
    pairs: list[tuple[str, int, str, int]],
    params: GroundTruthParams,
) -> dict[str, Pose]:
    """New poses for the pieces that contradict the grid.

    Each of them is compared with the scan at every cell that is empty without them, in the
    rotations that fit the puzzle border and the kinds of the neighbouring sides. The assignment
    with the highest sum of scores wins.
    """
    suspects, cells = contradicting_pieces(poses, all_sides, pairs)
    if not suspects or len(cells) < 6:
        return {}
    at = {cell: pid for pid, cell in cells.items()}
    r0, c0 = min(r for r, _ in at), min(c for _, c in at)
    rows, cols = 1 + max(r for r, _ in at), 1 + max(c for _, c in at)
    empty = [(r, c) for r in range(r0, rows) for c in range(c0, cols) if (r, c) not in at]
    known = np.array(list(at), float)
    centers = np.array([poses[pid].corners.mean(axis=0) for pid in at.values()])
    tree = cKDTree(known)
    # Per empty cell: expected centre and required side kind per direction (None = unknown).
    expected, required = [], []
    for r, c in empty:
        # Local affine map from cells to positions: assembled puzzles are slightly distorted.
        _, idx = tree.query((r, c), k=min(16, len(known)))
        a = np.column_stack([known[idx], np.ones(len(idx))])
        expected.append(np.array([r, c, 1.0]) @ np.linalg.lstsq(a, centers[idx], rcond=None)[0])
        kinds: dict[int, str | None] = {}
        for d, (dr, dc) in _DIRECTION_STEP.items():
            n = (r + dr, c + dc)
            other = at.get(n)
            if not (r0 <= n[0] < rows and c0 <= n[1] < cols):
                kinds[d] = sides_mod.FLAT
            elif other is None:
                kinds[d] = None
            else:
                facing = next(i for i in range(4) if side_direction(poses[other], i) == (d + 2) % 4)
                kind = all_sides[other].sides[facing].kind
                kinds[d] = {sides_mod.TAB: sides_mod.BLANK, sides_mod.BLANK: sides_mod.TAB}.get(
                    kind, sides_mod.FLAT
                )
        required.append(kinds)

    ordered = sorted(suspects)
    jobs = [(all_sides[pid], expected, required) for pid in ordered]
    score = np.full((len(ordered), len(empty)), -10.0)
    found: dict[tuple[int, int], Pose] = {}
    args = (pieces_dir, assembled, params)
    tried = workers.in_workers(_poses_at_cells, jobs, _Locator, args, REPAIR_MIN_PIECES)
    for n, poses_at in enumerate(tried):
        for m, pose in poses_at.items():
            score[n, m] = pose.score
            found[n, m] = pose
    assigned = zip(*linear_sum_assignment(score, maximize=True), strict=True)
    return {ordered[n]: found[n, m] for n, m in assigned if (n, m) in found}


def check(
    puzzle: Puzzle,
    poses: dict[str, Pose],
    all_sides: dict[str, PieceSides],
    pairs: list[tuple[str, int, str, int]],
    cells: dict[str, tuple[int, int]],
    params: GroundTruthParams,
) -> list[str]:
    warnings = []
    for pose in poses.values():
        if pose.score < params.min_score:
            warnings.append(f"{pose.id}: low match score {pose.score:.2f}")
    for a, i, b, j in pairs:
        ka, kb = all_sides[a].sides[i].kind, all_sides[b].sides[j].kind
        if {ka, kb} != {sides_mod.TAB, sides_mod.BLANK}:
            warnings.append(f"{a}/{i} ({ka}) adjacent to {b}/{j} ({kb})")
    paired = {(a, i) for a, i, _, _ in pairs} | {(b, j) for _, _, b, j in pairs}
    for pid, ps in all_sides.items():
        if pid not in poses:
            continue
        for i, side in enumerate(ps.sides):
            if side.kind != sides_mod.FLAT and (pid, i) not in paired:
                warnings.append(f"{pid}/{i} ({side.kind}) has no neighbour")
    if puzzle.rows and cells:
        rows = 1 + max(r for r, _ in cells.values())
        cols = 1 + max(c for _, c in cells.values())
        if {rows, cols} != {puzzle.rows, puzzle.cols} or len(cells) != puzzle.piece_count:
            warnings.append(
                f"grid {rows} x {cols} with {len(cells)} pieces, expected "
                f"{puzzle.rows} x {puzzle.cols} with {puzzle.piece_count}"
            )
    return warnings


def texture(crop_bgra: np.ndarray, erode_px: int) -> float:
    """Standard deviation of the piece's brightness, without its cut edge and scan noise."""
    size = 2 * erode_px + 3
    mask = cv2.erode((crop_bgra[:, :, 3] > 250).astype(np.uint8), np.ones((size, size), np.uint8))
    gray = cv2.cvtColor(crop_bgra[:, :, :3], cv2.COLOR_BGR2GRAY)
    values = cv2.GaussianBlur(gray, (0, 0), 1.5)[mask > 0]
    return float(values.std()) if values.size else 0.0


class _Locator:
    """Locates pieces in one assembled scan; the downscaled scans are prepared once."""

    def __init__(self, pieces_dir: Path, assembled: np.ndarray, params: GroundTruthParams):
        self.pieces_dir = pieces_dir
        self.assembled = assembled
        self.textured = params
        self.outline = replace(
            params, coarse_factor=params.outline_coarse_factor, mask_erode_px=-params.outline_px
        )
        self.small = {
            f: cv2.resize(assembled, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA)
            for f in {params.coarse_factor, params.outline_coarse_factor}
        }

    def __call__(self, ps: PieceSides) -> Pose:
        crop = cv2.imread(str(self.pieces_dir / f"{ps.id}.png"), cv2.IMREAD_UNCHANGED)
        plain = texture(crop, self.textured.mask_erode_px) < self.textured.min_texture
        params = self.outline if plain else self.textured
        return locate_piece(self.assembled, self.small[params.coarse_factor], crop, ps, params)


def _locate(locator: _Locator, ps: PieceSides) -> Pose:
    return locator(ps)


def _poses_at_cells(locator: _Locator, job: tuple) -> dict[int, Pose]:
    """Best pose of a piece at every empty cell whose side kinds it fits (see ``repair``), by
    index of the cell."""
    ps, expected, required = job
    crop = cv2.imread(str(locator.pieces_dir / f"{ps.id}.png"), cv2.IMREAD_UNCHANGED)
    params = locator.outline
    out: dict[int, Pose] = {}
    for k in range(4):
        # Turned by angle_deg, side 0 is on top; 90 degrees more move it to the left.
        angle = ps.angle_deg + 90.0 * k
        facing = {d: ps.sides[(d + k) % 4].kind for d in range(4)}
        _, _, tcenter = rotated_template(crop, ps.corners.mean(axis=0), angle, params.mask_erode_px)
        for m, (center, kinds) in enumerate(zip(expected, required, strict=True)):
            fits = all(
                facing[d] == kind if kind else facing[d] != sides_mod.FLAT
                for d, kind in kinds.items()
            )
            if not fits:
                continue
            pose = refine_pose(
                locator.assembled,
                crop,
                ps,
                angle,
                center - tcenter,
                params.repair_margin_px,
                params,
            )
            if pose is not None and (m not in out or pose.score > out[m].score):
                out[m] = pose
    return out


def locate_pieces(
    pieces_dir: Path, all_sides: list[PieceSides], assembled: np.ndarray, params: GroundTruthParams
) -> dict[str, Pose]:
    args = (pieces_dir, assembled, params)
    poses = workers.in_workers(_locate, all_sides, _Locator, args, PARALLEL_MIN_PIECES)
    return {pose.id: pose for pose in poses}


def solve(
    puzzle: Puzzle,
    pieces: list[Piece],
    all_sides: list[PieceSides],
    assembled: np.ndarray,
    params: GroundTruthParams,
) -> Solution:
    by_id = {ps.id: ps for ps in all_sides}
    present = [by_id[piece.id] for piece in pieces if piece.id in by_id]
    poses = locate_pieces(puzzle.pieces_dir, present, assembled, params)
    pairs = find_pairs(poses, by_id, params.corner_tolerance)
    repaired = repair(puzzle.pieces_dir, assembled, poses, by_id, pairs, params)
    if repaired:
        poses |= repaired
        pairs = find_pairs(poses, by_id, params.corner_tolerance)
    cells, warnings = grid_cells(poses, pairs)
    warnings += check(puzzle, poses, by_id, pairs, cells, params)
    places = identity.places(puzzle, pieces, all_sides)
    return Solution(poses=poses, pairs=pairs, cells=cells, warnings=warnings, places=places)


def from_layout(
    board: Board,
    layout: Layout,
    all_sides: list[PieceSides],
    interchangeable: dict[str, dict[str, int]] | None = None,
) -> Solution:
    """Ground truth from a checked solution, for puzzles too large to be scanned when finished:
    the poses come from fitting the seams (``assemble.layout``)."""
    poses = {}
    for ps in all_sides:
        if ps.id not in layout.poses:
            continue
        m = layout.poses[ps.id].matrix()
        corners = ps.corners @ m[:2, :2].T + m[:2, 2]
        poses[ps.id] = Pose(
            id=ps.id,
            position=tuple(corners.mean(axis=0).tolist()),
            # The layout has matrix angles, a pose turns counter-clockwise on screen.
            angle_deg=-math.degrees(layout.poses[ps.id].angle),
            score=1.0,
            corners=corners,
        )
    pairs = set()
    for a, b in board.pairs():
        (pa, i), (pb, j) = (key.rsplit("/", 1) for key in (a, b))
        pairs.add(tuple(sorted([(pa, int(i)), (pb, int(j))])))
    return Solution(
        poses=poses,
        pairs=sorted((a[0], a[1], b[0], b[1]) for a, b in pairs),
        cells={pid: cell for pid, cell in board.where.items() if pid in poses},
        warnings=[],
        interchangeable=interchangeable or {},
    )


def seam_residuals(
    pieces: list[Piece], all_sides: list[PieceSides], solution: Solution
) -> dict[tuple[str, int, str, int], float]:
    """RMS distance (px) between the contours of each adjacent side pair in the assembled scan.

    Includes the physical seam between the pieces and pose errors; a lower bound for how well
    true neighbours can match geometrically.
    """
    piece_by_id = {p.id: p for p in pieces}
    by_id = {ps.id: ps for ps in all_sides}

    def side_points(pid: str, i: int) -> np.ndarray:
        ps, pose = by_id[pid], solution.poses[pid]
        side = ps.sides[i]
        pts = sides_mod.side_points(piece_by_id[pid].contour, side.start, side.end)
        return transform(pts, ps.corners.mean(axis=0), pose.angle_deg, pose.position)

    out = {}
    for pair in solution.pairs:
        a, i, b, j = pair
        d, _ = cKDTree(side_points(b, j)).query(side_points(a, i))
        out[pair] = float(np.sqrt(np.mean(d**2)))
    return out


# --- persistence -----------------------------------------------------------------------------


def default_images(puzzle: Puzzle) -> list[Path]:
    """Images of the assembled puzzle: all images directly in ground_truth/, sorted by name.
    Several images are tiles that are stitched into a mosaic."""
    d = puzzle.ground_truth_dir
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


# Relative dpi difference below which an image is used unscaled (PNG stores pixels per metre).
DPI_RTOL = 0.005


def load_image(path: Path, dpi: float, image_dpi: float | None = None) -> tuple[np.ndarray, float]:
    """Read an image of the assembled puzzle and resample it to the puzzle's dpi, so that template
    matching works at the scale of the piece scans. The image's resolution is ``image_dpi`` if
    given, else its embedded resolution; without either it is assumed to match. Returns the image
    and the scale factor applied."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read image {path}")
    if image_dpi is None:
        embedded = images_mod.image_info(path).dpi
        # PNG stores pixels per metre, so 100 dpi reads back as 99.9998.
        image_dpi = round(embedded[0], 1) if embedded else dpi
    scale = dpi / image_dpi
    if abs(scale - 1.0) <= DPI_RTOL:
        return img, 1.0
    interpolation = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=interpolation), scale


def save(
    puzzle: Puzzle, solution: Solution, images: list[Path], transforms: list[np.ndarray]
) -> Path:
    """Poses are in mosaic coordinates; transforms map each image's pixels into the mosaic."""
    doc = {
        "version": FORMAT_VERSION,
        "images": [
            {"path": _relative(puzzle, p), "transform": m.tolist()}
            for p, m in zip(images, transforms, strict=True)
        ],
        "pieces": {
            pid: {
                "position": pose.position,
                "angle_deg": pose.angle_deg,
                "score": pose.score,
                "corners": pose.corners.tolist(),
                "cell": solution.cells.get(pid),
            }
            for pid, pose in solution.poses.items()
        },
        "pairs": solution.pairs,
        "interchangeable": solution.interchangeable,
        "places": solution.places,
    }
    path = puzzle.ground_truth_dir / SOLUTION_FILE
    store.write_json(path, doc, indent=1)
    return path


def _relative(puzzle: Puzzle, path: Path) -> str:
    path = path.resolve()
    return (
        path.relative_to(puzzle.root).as_posix() if path.is_relative_to(puzzle.root) else str(path)
    )


def load(puzzle: Puzzle) -> Solution:
    path = puzzle.ground_truth_dir / SOLUTION_FILE
    doc = store.read_json(path, "groundtruth", READABLE_VERSIONS)
    poses = {
        pid: Pose(
            id=pid,
            position=tuple(e["position"]),
            angle_deg=e["angle_deg"],
            score=e["score"],
            corners=np.array(e["corners"]),
        )
        for pid, e in doc["pieces"].items()
    }
    cells = {pid: tuple(e["cell"]) for pid, e in doc["pieces"].items() if e["cell"] is not None}
    pairs = [tuple(p) for p in doc["pairs"]]
    return Solution(poses, pairs, cells, [], doc.get("interchangeable", {}), doc.get("places", {}))


def for_evaluation(puzzle: Puzzle, all_sides: list[PieceSides], say) -> Solution | None:
    """The ground truth, if there is one and it is about these pieces."""
    if not (puzzle.ground_truth_dir / SOLUTION_FILE).exists():
        return None
    solution = load(puzzle)
    unknown = solution.poses.keys() - {ps.id for ps in all_sides}
    if unknown:
        say(
            f"warning   no evaluation: {len(unknown)} pieces of the ground truth do not exist "
            f"(any more), e.g. {min(unknown)}; run 'pazurushi groundtruth' again"
        )
        return None
    if solution.places:
        now = identity.places(puzzle, segment.load(puzzle), all_sides)
        other = identity.changed(solution.places, now, solution.poses.keys())
        if other:
            say(
                f"warning   no evaluation: {len(other)} pieces of the ground truth are other ones "
                f"now, e.g. {other[0]}; run 'pazurushi groundtruth' again"
            )
            return None
    return solution


def truth_board(board: Board, solution: Solution) -> Board:
    """The layout of the ground truth on an empty copy of ``board``, turned by 90 degrees if the
    assembled scan has rows and columns the other way round."""
    out = board.empty_copy()
    rows = 1 + max(r for r, _ in solution.cells.values())
    if rows != board.frame.rows:
        out.frame = Frame(board.frame.cols, board.frame.rows, board.frame.border)
    for pid, cell in solution.cells.items():
        out.place(cell, Placement(pid, side_direction(solution.poses[pid], 0)))
    if rows != board.frame.rows:
        out = out.rotated()
        out.frame = board.frame
    return out


# --- debug output ----------------------------------------------------------------------------


def write_debug(
    puzzle: Puzzle,
    pieces: list[Piece],
    all_sides: list[PieceSides],
    solution: Solution,
    assembled: np.ndarray,
) -> Path:
    """Two panels: pieces pasted at their poses (left) and the assembled scan with outlines,
    ids and neighbour links (right)."""
    by_id = {ps.id: ps for ps in all_sides}
    piece_by_id = {p.id: p for p in pieces}
    h, w = assembled.shape[:2]
    reconstruction = np.zeros_like(assembled)
    overlay = (assembled * 0.6).astype(np.uint8)
    shift = 4
    for pid, pose in solution.poses.items():
        piece, ps = piece_by_id[pid], by_id[pid]
        center = ps.corners.mean(axis=0)
        crop = cv2.imread(str(puzzle.pieces_dir / f"{pid}.png"), cv2.IMREAD_UNCHANGED)
        m = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), pose.angle_deg, 1.0)
        m[:, 2] += np.asarray(pose.position) - center
        warped = cv2.warpAffine(crop, m, (w, h), flags=cv2.INTER_LINEAR)
        alpha = warped[:, :, 3:] / 255.0
        reconstruction = (reconstruction * (1 - alpha) + warped[:, :, :3] * alpha).astype(np.uint8)

        outline = transform(piece.contour, center, pose.angle_deg, pose.position)
        pts = np.round(outline * (1 << shift)).astype(np.int32)
        cv2.polylines(overlay, [pts], True, (0, 255, 0), 1, cv2.LINE_AA, shift)
        x, y = np.round(pose.position).astype(int)
        label = pid if pid not in solution.cells else f"{pid} {solution.cells[pid]}"
        for color, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(
                overlay, label, (x - 40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, thickness
            )
    for a, _, b, _ in solution.pairs:
        pa = np.round(solution.poses[a].position).astype(int)
        pb = np.round(solution.poses[b].position).astype(int)
        cv2.line(overlay, tuple(pa), tuple(pb), (0, 200, 255), 1, cv2.LINE_AA)
    out = puzzle.ground_truth_dir / DEBUG_DIR
    path = out / "solution.png"
    images_mod.write(path, np.hstack([reconstruction, overlay]))
    return path
