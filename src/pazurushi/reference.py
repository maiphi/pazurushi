"""Locate pieces in the reference image (box lid or poster).

The reference shows the motif at an unknown scale and usually with a different crop than the
puzzle, so pieces are located by SIFT features first: every piece's features are matched against
the reference and a similarity transform (rotation, uniform scale, translation) is fitted with
RANSAC. Pieces with enough inliers are located reliably on textured motifs; their median scale is
the scale of the reference relative to the piece scans.

The puzzle grid is then laid into the reference without ground truth: its orientation and cell size
come from the confidently located pieces, its origin from their flat (border) sides: a piece with a
flat side facing left lies in column 0, and so on.

Pieces with too few inliers (homogeneous areas, small pieces) are compared with the reference at
every cell and rotation their flat sides allow, by masked normalized cross-correlation. That gives
a probability for all of them (``CellModel``): a piece from an empty sea fits many cells about
equally. The solver uses the whole distribution, so that a piece whose contour fits next to placed
ones is rated by how well its motif fits that very cell, and not by where else it might lie.
Without rows/cols in puzzle.toml the grid that the border pieces suggest is used.

Transparent pixels (alpha 0) of the reference mark areas that do not show the motif, such as
printing on a box lid or a missing corner. No features are taken from them. A cell there gets a
neutral score, and pieces that fit nowhere clearly better stay unlocated.

Placements use the conventions of ground-truth poses (groundtruth.Pose), in reference pixels:
``s * R(angle_deg) @ (p - center) + position`` with s the reference scale.
"""

import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageOps

from pazurushi import board as board_mod
from pazurushi import groundtruth, images, store, workers
from pazurushi import sides as sides_mod
from pazurushi.puzzle import Puzzle, PuzzleError
from pazurushi.segment import DEBUG_DIR, PIECES_FILE
from pazurushi.sides import SIDES_FILE, PieceSides

# Fit of the grid to the located pieces: size (cells) of the first part around the middle, and how
# far (cells) a piece may lie off the lattice to be used.
LATTICE_START = 6
LATTICE_TOLERANCE = 0.35
# Share of the located pieces that must lie in the grid only if it is turned, to be sure that rows
# and columns are swapped. With one row more than columns only one row lies outside, which is less
# in a large puzzle: there half a row is enough.
SWAPPED_SHARE = 0.02

REFERENCE_FILE = "reference.json"
# LLR of every cell and rotation for the pieces not located by features.
CELLS_FILE = "reference_cells.npz"
FORMAT_VERSION = 1


class LocateError(PuzzleError):
    """The pieces cannot be found in the reference image."""


@dataclass(frozen=True)
class ReferenceParams:
    # Lowe's ratio test for feature matches.
    ratio: float = 0.8
    # RANSAC reprojection threshold in reference pixels.
    ransac_px: float = 4.0
    # Pieces with at least this many inliers are located by their features alone, if their scale
    # is about that of the others. On puzzles of 24 and 150 pieces all with >= 5 inliers were
    # correct; wrong ones had 2-3. In a small picture ransac_px admits more wrong ones.
    min_inliers: int = 8
    scale_tolerance: float = 0.1
    # Fits that make a piece smaller than this (px of the reference) put all features in one point.
    min_piece_px: float = 20.0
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
    # Correlation per cell: downscale factor from the piece scans and search range around the
    # expected position (px of the downscaled image).
    cell_factor: int = 4
    cell_margin: int = 4
    # Distance of the positions tried within this range (px of the downscaled image). Every second
    # one is a little less accurate, but enough for puzzles so large that a full search would take
    # many minutes: more than ``fine_pairs`` pairs of a piece and a cell.
    cell_step: int = 1
    coarse_step: int = 2
    fine_pairs: int = 2_000_000
    # Pieces whose best cell is less likely than this stay unlocated.
    min_reliability: float = 0.1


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
    # Probability that cell and rotation are right (correlation in the grid only).
    reliability: float | None = None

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
    frame: board_mod.Frame
    grid: Grid
    placements: dict[str, Placement]
    warnings: list[str]
    # Pieces without a placement: no cell clearly fits best, or it is masked in the reference.
    unlocated: list[str] = field(default_factory=list)
    # Correlation with every cell, for the pieces not located by features.
    fits: board_mod.CellFits | None = None


# --- reference image -------------------------------------------------------------------------


ORIENTATION = ExifTags.Base.Orientation


def read_image(path: Path) -> tuple[np.ndarray, np.ndarray | None] | None:
    """Reference as BGR and its visibility mask (255 = shows the motif), None without an alpha
    channel. None if the file cannot be read."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or raw is None:
        return None
    if raw.ndim != 3 or raw.shape[2] != 4:
        return image, None
    visible = (raw[:, :, 3] > 0).astype(np.uint8) * 255
    with Image.open(path) as file:
        orientation = file.getexif().get(ORIENTATION, 1) if file.format == "PNG" else 1
    if orientation != 1:  # OpenCV turned the colours only; in a TIFF it turns both
        mask = Image.fromarray(visible)
        mask.getexif()[ORIENTATION] = orientation
        visible = np.array(ImageOps.exif_transpose(mask))
    return image, visible


# --- features --------------------------------------------------------------------------------


def _sift() -> cv2.SIFT:
    return cv2.SIFT_create()


# SIFT needs about 250 bytes per pixel. The reference is searched in tiles of this size (px) that
# overlap by this much on every side, more than the features of a piece extend. Multiples of a
# power of two, so that the reduced images inside SIFT have the same pixels as for the whole image.
TILE = 1536
TILE_OVERLAP = 256


def image_features(
    gray: np.ndarray, visible: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Positions (N, 2) and descriptors of the features of a large image."""
    points, descriptors = [], []
    height, width = gray.shape
    for y in range(0, height, TILE):
        for x in range(0, width, TILE):
            y0, x0 = max(y - TILE_OVERLAP, 0), max(x - TILE_OVERLAP, 0)
            window = np.s_[y0 : y + TILE + TILE_OVERLAP, x0 : x + TILE + TILE_OVERLAP]
            mask = None if visible is None else visible[window]
            keypoints, found = _sift().detectAndCompute(gray[window], mask)
            if not keypoints:  # plain or masked
                continue
            at = np.array([k.pt for k in keypoints], np.float64) + (x0, y0)
            # Each feature belongs to one tile. At the edges of the image nothing is left out.
            own = np.all((at >= (x, y)) & (at < (x + TILE, y + TILE)), axis=1)
            points.append(at[own])
            descriptors.append(found[own])
    if not points:
        return np.zeros((0, 2)), None
    return np.concatenate(points), np.concatenate(descriptors)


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


class _PieceMatcher:
    """Feature matching against the reference, one per worker process."""

    def __init__(
        self,
        pieces_dir: Path,
        ref_points: np.ndarray,
        descriptors: np.ndarray,
        params: ReferenceParams,
    ):
        self.pieces_dir, self.ref_points, self.params = pieces_dir, ref_points, params
        self.matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))
        self.matcher.add([descriptors])
        self.matcher.train()


def _match_piece(state: _PieceMatcher, pid: str) -> tuple[np.ndarray | None, int]:
    crop = cv2.imread(str(state.pieces_dir / f"{pid}.png"), cv2.IMREAD_UNCHANGED)
    return match_piece(crop, state.ref_points, state.matcher, state.params)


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


def _side_length(ps: PieceSides) -> float:
    """Median distance (px) of neighbouring corners."""
    return float(np.median(np.linalg.norm(np.roll(ps.corners, -1, axis=0) - ps.corners, axis=1)))


def _circular_mean(angles_deg: np.ndarray, period: float) -> float:
    t = np.asarray(angles_deg) * (2 * math.pi / period)
    return math.atan2(np.sin(t).mean(), np.cos(t).mean()) * period / (2 * math.pi)


def side_direction(corners: np.ndarray, side: int, grid_angle_deg: float) -> int:
    """Grid direction a side faces: 0 = up, 1 = right, 2 = down, 3 = left (clockwise contour,
    so a chord running along the grid's x axis is a top side)."""
    chord = corners[(side + 1) % 4] - corners[side]
    angle = -math.degrees(math.atan2(chord[1], chord[0]))  # counter-clockwise on screen
    return int(round((grid_angle_deg - angle) / 90.0)) % 4


def _fit_lattice(
    centers: np.ndarray, u: np.ndarray, v: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Column and row vector of the lattice through the piece centres, and (col, row) of every
    centre up to a common offset. ``u`` and ``v`` are first estimates.

    The size of the pieces is only close to that of the cells, and over a large puzzle the
    difference adds up to more than a cell. The lattice therefore starts in the middle, where the
    estimate suffices, and is fitted again with every ring of pieces it is extended by.
    """
    origin = centers[np.linalg.norm(centers - np.median(centers, axis=0), axis=1).argmin()]
    radius = LATTICE_START
    while True:
        exact = np.linalg.solve(np.column_stack([u, v]), (centers - origin).T).T
        index = np.round(exact).astype(int)
        distance = np.abs(index).max(axis=1)
        # Pieces far off the lattice are located wrongly.
        used = (distance <= radius) & (np.abs(exact - index).max(axis=1) < LATTICE_TOLERANCE)
        a = np.column_stack([index[used], np.ones(used.sum())])
        if used.sum() >= 6 and np.linalg.matrix_rank(a) == 3:
            u, v, origin = np.linalg.lstsq(a, centers[used], rcond=None)[0]
        if radius >= distance.max():
            exact = np.linalg.solve(np.column_stack([u, v]), (centers - origin).T).T
            return u, v, np.round(exact).astype(int)
        radius = math.ceil(1.3 * radius)


def _first_index(
    raw: np.ndarray, count: int, votes: Counter[int], border: tuple[bool, bool] = (True, True)
) -> tuple[int, bool]:
    """Raw index of column (row) 0 and whether it is certain. ``border``: whether the first and
    the last column are at the puzzle border.

    Without votes of border pieces, no located piece has a flat side in this direction, so none of
    them lies in a column at the border.
    """
    if votes:
        return votes.most_common(1)[0][0], True
    highest = int(raw.min()) - border[0]
    lowest = int(raw.max()) - (count - 1 - border[1])
    return (lowest + highest) // 2, lowest == highest


def fit_grid(
    placements: list[Placement], all_sides: dict[str, PieceSides], frame: board_mod.Frame
) -> tuple[Grid, list[str]]:
    """Grid from confidently located pieces: orientation and cell size from their corners,
    the lattice from their positions and, for the integer offset, from flat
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
    u, v, index = _fit_lattice(centers, width * u, height * v)
    # The grid has right angles: the mean direction of both axes.
    angle = _circular_mean(
        np.array([-math.degrees(math.atan2(u[1], u[0])), math.degrees(math.atan2(v[0], v[1]))]),
        360.0,
    )
    width, height = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    col_raw, row_raw = index.T

    # Integer offsets from border pieces: votes for the index of column/row 0.
    col_votes: Counter[int] = Counter()
    row_votes: Counter[int] = Counter()
    for p, c, r in zip(placements, col_raw, row_raw, strict=True):
        for i, side in enumerate(all_sides[p.id].sides):
            if side.kind != sides_mod.FLAT:
                continue
            direction = side_direction(p.corners, i, angle)
            if direction not in frame.border:
                continue  # a wrong fit: no flat side can lie there
            if direction == 0:
                row_votes[r] += 1
            elif direction == 2:
                row_votes[r - (frame.rows - 1)] += 1
            elif direction == 3:
                col_votes[c] += 1
            else:
                col_votes[c - (frame.cols - 1)] += 1
    from_border = (bool(col_votes), bool(row_votes))
    col0, cols_known = _first_index(
        col_raw,
        frame.cols,
        col_votes,
        (board_mod.LEFT in frame.border, board_mod.RIGHT in frame.border),
    )
    row0, rows_known = _first_index(
        row_raw,
        frame.rows,
        row_votes,
        (board_mod.TOP in frame.border, board_mod.BOTTOM in frame.border),
    )
    for name, votes, known in (("column", col_votes, cols_known), ("row", row_votes, rows_known)):
        if not votes and not known:
            warnings.append(
                f"no border piece located in {name} direction: grid {name}s are ambiguous"
            )
        elif len(votes) > 1:
            counts = {int(i): count for i, count in votes.items()}
            warnings.append(f"border pieces disagree on the grid {name} offset: {counts}")
    grid = Grid(angle, width, height, (0.0, 0.0), from_border)
    offset = np.median(
        [
            c - grid.cell_center(row - row0, col - col0)
            for c, (col, row) in zip(centers, index, strict=True)
        ],
        axis=0,
    )
    grid.origin = (float(offset[0]), float(offset[1]))
    return grid, warnings


def assign_cells(placements: dict[str, Placement], grid: Grid) -> None:
    for p in placements.values():
        col, row = grid.to_grid(p.corners.mean(axis=0))[0]
        p.cell = (int(math.floor(row)), int(math.floor(col)))
        p.rotation = side_direction(p.corners, 0, grid.angle_deg)


# --- correlation per cell --------------------------------------------------------------------


@dataclass(frozen=True)
class CellModel:
    """Probability of every cell and rotation for a piece from its correlation there: softmax of
    ``weight * g * (visible * ncc + (1 - visible) * masked)``, where ``masked`` is the correlation
    a masked cell counts as and g = c^2 / (c^2 + contrast^2) for a piece of contrast c, since the
    correlation of plain pieces is mostly noise. Cells taken by pieces located by features are
    unlikely (``free``), and with probability ``doubt`` the correlation says nothing at all.

    The values suit puzzles of 300 and 1000 pieces alike. Fitting them on the pieces located by
    features made the model overconfident: those have more texture than the pieces it is used for.
    """

    weight: float = 30.0
    masked: float = 0.6
    contrast: float = 7.0  # grey levels
    doubt: float = 0.03

    def probabilities(
        self,
        ncc: np.ndarray,
        visible: np.ndarray,
        allowed: np.ndarray,
        contrast: float,
        free: np.ndarray,
    ) -> np.ndarray:
        """By (row, column, rotation), with sum 1 over the ``allowed`` ones; the others get the
        share of ``doubt``. ``free`` by (row, column)."""
        gate = contrast**2 / (contrast**2 + self.contrast**2)
        s = self.weight * gate * (visible * ncc + (1.0 - visible) * self.masked)
        s = np.where(allowed, s, -np.inf)
        p = np.exp(s - s.max()) * free[:, :, None]
        share = free[:, :, None] / (allowed * free[:, :, None]).sum()
        return (1.0 - self.doubt) * p / p.sum() + self.doubt * share


# A cell claimed by a piece located by features is never taken for certain.
MIN_FREE = 1e-6


def free_cells(placements: list[Placement], frame: board_mod.Frame, min_inliers: int) -> np.ndarray:
    """Probability by cell that none of the pieces located by features is there."""
    free = np.ones((frame.rows, frame.cols))
    for p in placements:
        if p.cell is not None and frame.contains(p.cell):
            free[p.cell] *= 1.0 - PriorParams().by_features(p.inliers, min_inliers)
    return np.maximum(free, MIN_FREE)


def allowed_placements(ps: PieceSides, frame: board_mod.Frame) -> np.ndarray:
    """Mask (row, col, rotation) of the placements with the flat sides exactly on the border."""
    flat = np.array([s.kind == sides_mod.FLAT for s in ps.sides])
    border = np.zeros((frame.rows, frame.cols, 4), bool)
    for d, line in enumerate((np.s_[0, :], np.s_[:, -1], np.s_[-1, :], np.s_[:, 0])):
        border[(*line, d)] = d in frame.border
    return np.stack(
        [(border == flat[(np.arange(4) - k) % 4]).all(axis=2) for k in range(4)], axis=2
    )


# Smoothing before measuring the contrast of a piece, against scanner noise.
CONTRAST_BLUR_PX = 1.0


class _CellPatches:
    """The reference around the centre of every cell, downscaled, with the grid upright."""

    def __init__(
        self,
        reference: np.ndarray,
        visible: np.ndarray | None,
        scale: float,
        grid: Grid,
        frame: board_mod.Frame,
        params: ReferenceParams,
    ):
        # Reference px per patch px, and the size of the patches: tabs stick out of the cell.
        self.step = scale * params.cell_factor
        self.size = tuple(
            int(math.ceil(_PATCH_CELLS * side / self.step)) for side in (grid.width, grid.height)
        )
        f = 1.0 / self.step
        small = cv2.resize(reference, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        if visible is None:
            shown = np.ones(small.shape[:2], np.float32)
        else:
            shown = cv2.resize(visible, small.shape[1::-1], interpolation=cv2.INTER_AREA)
            shown = (shown > 250).astype(np.float32)
        self.small, self.shown = small.astype(np.float32), shown
        self.grid, self.cells = grid, frame.cells()

    def _cut(self, image: np.ndarray, dx: float, dy: float, border: int) -> np.ndarray:
        """One patch per cell, moved by (dx, dy) px."""
        w, h = self.size
        u, v = self.grid.axes
        out = []
        for r, c in self.cells:
            center = np.asarray(self.grid.cell_center(r, c)) / self.step
            origin = center + (dx - (w - 1) / 2) * u + (dy - (h - 1) / 2) * v
            m = np.column_stack([u, v, origin]).astype(np.float64)
            out.append(
                cv2.warpAffine(
                    image,
                    m,
                    (w, h),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    borderMode=border,
                )
            )
        return np.array(out, np.float32)

    def picture(self, dx: float, dy: float) -> np.ndarray:
        return self._cut(self.small, dx, dy, cv2.BORDER_REPLICATE)

    def visible(self) -> np.ndarray:
        # Box lids crop the motif: beyond their border nothing is visible.
        return self._cut(self.shown, 0.0, 0.0, cv2.BORDER_CONSTANT)


# Size of the patches in cells.
_PATCH_CELLS = 1.6
# Pieces per matrix product: limits the memory.
_BATCH = 1000


def _piece_patches(
    path: Path, ps: PieceSides, size: tuple[int, int], params: ReferenceParams
) -> tuple[np.ndarray, np.ndarray, float]:
    """(picture, mask, contrast) of a piece in the frame of ``_CellPatches``, by rotation."""
    crop = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    erode = groundtruth.GroundTruthParams.mask_erode_px
    w, h = size
    pictures = np.zeros((4, h, w, 3), np.float32)
    masks = np.zeros((4, h, w), np.float32)
    contrast = 0.0
    f = 1.0 / params.cell_factor
    for k in range(4):
        # A counter-clockwise quarter turn makes side 0 face left.
        rot = -k % 4
        angle = ps.angle_deg + 90.0 * k
        middle = ps.corners.mean(axis=0)
        templ, mask, center = groundtruth.rotated_template(crop, middle, angle, erode)
        if contrast == 0.0:
            smooth = cv2.GaussianBlur(templ, (0, 0), CONTRAST_BLUR_PX)[mask > 0]
            contrast = float(np.sqrt(smooth.var(axis=0).mean()))
        # Means over cell_factor px, then sampled with the centre of the piece in the middle.
        templ = cv2.blur(templ, (params.cell_factor,) * 2).astype(np.float32)
        mask = cv2.blur(mask.astype(np.float32), (params.cell_factor,) * 2)
        shift = [center[0] - (w - 1) / 2 / f, center[1] - (h - 1) / 2 / f]
        m = np.array([[1 / f, 0, shift[0]], [0, 1 / f, shift[1]]])
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        pictures[rot] = cv2.warpAffine(templ, m, (w, h), flags=flags)
        masks[rot] = cv2.warpAffine(mask, m, (w, h), flags=flags) > 0.99
    return pictures, masks, contrast


def correlate_with_cells(
    pieces_dir: Path,
    chosen: list[PieceSides],
    reference: np.ndarray,
    visible: np.ndarray | None,
    scale: float,
    grid: Grid,
    frame: board_mod.Frame,
    params: ReferenceParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalized correlation of every piece with the reference at every cell and rotation, the
    best one near the centre of the cell, and the visible share, both by piece, row, column and
    rotation; and the contrast of the pieces. As matrix products of all pieces with all cells: a
    search in the whole picture for one piece after the other takes hours for thousands of them."""
    cells = _CellPatches(reference, visible, scale, grid, frame, params)
    count, pixels = len(cells.cells), cells.size[0] * cells.size[1]
    shape = (len(chosen), 4, count)
    ncc = np.full(shape, -1.0, np.float32)
    share = np.ones(shape, np.float32)
    contrast = np.zeros(len(chosen))
    step = params.cell_step if len(chosen) * count <= params.fine_pairs else params.coarse_step
    shifts = np.arange(-params.cell_margin, params.cell_margin + 1, step)
    seen = None if visible is None else cells.visible().reshape(count, -1).T
    for lo in range(0, len(chosen), _BATCH):
        part = chosen[lo : lo + _BATCH]
        with ThreadPoolExecutor() as pool:
            found = list(
                pool.map(
                    lambda ps: _piece_patches(pieces_dir / f"{ps.id}.png", ps, cells.size, params),
                    part,
                )
            )
        contrast[lo : lo + len(part)] = [c for _, _, c in found]
        mask = np.concatenate([m for _, m, _ in found]).reshape(-1, pixels)
        area = np.maximum(mask.sum(axis=1), 1.0)[:, None]
        # Without mean per channel, so that the means of the cells cancel out.
        own = np.concatenate([p for p, _, _ in found]).reshape(-1, pixels, 3)
        own -= np.einsum("npc,np->nc", own, mask)[:, None] / area[:, None]
        own *= mask[:, :, None]
        energy = np.einsum("npc,npc->n", own, own)[:, None]
        own = own.reshape(len(own), -1)
        best = np.full((len(own), count), -1.0, np.float32)
        for dy in shifts:
            for dx in shifts:
                picture = cells.picture(float(dx), float(dy)).reshape(count, pixels, 3)
                product = own @ picture.reshape(count, -1).T
                other = mask @ (picture**2).sum(axis=2).T
                for channel in range(3):
                    other -= (mask @ picture[:, :, channel].T) ** 2 / area
                # Neither a plain piece nor a plain cell correlates with anything.
                norm = np.sqrt(np.maximum(other, area) * np.maximum(energy, area))
                np.maximum(best, product / norm, out=best)
        ncc[lo : lo + len(part)] = best.reshape(len(part), 4, count)
        if seen is not None:
            share[lo : lo + len(part)] = (mask @ seen / area).clip(0, 1).reshape(-1, 4, count)

    def by_cell(a: np.ndarray) -> np.ndarray:
        return a.transpose(0, 2, 1).reshape(len(chosen), frame.rows, frame.cols, 4)

    return by_cell(ncc), by_cell(share), contrast


def locate_in_cells(
    puzzle: Puzzle,
    weak: list[PieceSides],
    known: list[Placement],
    reference: np.ndarray,
    visible: np.ndarray | None,
    scale: float,
    grid: Grid,
    params: ReferenceParams,
) -> tuple[dict[str, Placement], board_mod.CellFits]:
    """Best cell of each ``weak`` piece with its probability, without those that have no clear one,
    and the LLR of all cells. ``known``: the pieces located by features, whose cells are taken."""
    frame = board_mod.Frame(puzzle.rows, puzzle.cols, puzzle.border)
    free = free_cells(known, frame, params.min_inliers)
    fits = correlate_with_cells(
        puzzle.pieces_dir, weak, reference, visible, scale, grid, frame, params
    )
    model = CellModel()
    out = {}
    row_of: dict[str, int] = {}
    llr = []
    for ps, ncc, share, contrast in zip(weak, *fits, strict=True):
        allowed = allowed_placements(ps, frame)
        if not allowed.any():
            continue
        p = model.probabilities(ncc, share, allowed, contrast, free)
        row_of[ps.id] = len(llr)
        llr.append(np.log(p * p.size).astype(np.float16))
        row, col, rot = (
            int(v) for v in np.unravel_index(np.where(allowed, p, 0.0).argmax(), p.shape)
        )
        reliability = float(p[row, col, rot])
        if reliability < params.min_reliability or share[row, col, rot] < 1 - params.max_masked:
            continue
        angle = ps.angle_deg + 90.0 * (-rot % 4) + grid.angle_deg
        position = grid.cell_center(row, col)
        center = ps.corners.mean(axis=0)
        out[ps.id] = Placement(
            id=ps.id,
            position=(float(position[0]), float(position[1])),
            angle_deg=angle,
            method="ncc",
            inliers=0,
            score=float(ncc[row, col, rot]),
            corners=(ps.corners - center) @ (scale * groundtruth.rotation(angle)).T + position,
            cell=(row, col),
            rotation=rot,
            reliability=reliability,
        )
    table = np.array(llr, np.float16).reshape(-1, frame.rows, frame.cols, 4)
    return out, board_mod.CellFits(row_of, table)


# --- localization ----------------------------------------------------------------------------


def locate(
    puzzle: Puzzle,
    all_sides: list[PieceSides],
    reference: np.ndarray,
    params: ReferenceParams | None = None,
    visible: np.ndarray | None = None,
    plain: frozenset[str] = frozenset(),
) -> Localization:
    """``visible`` is the mask of read_image; without it the whole reference is used. ``plain``:
    pieces of a plain margin (margin.find), which look the same in many cells: they are not
    searched and stay unlocated."""
    params = params or ReferenceParams()
    sides_by_id = {ps.id: ps for ps in all_sides}
    warnings = []

    gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    ref_points, descriptors = image_features(gray, visible)
    if descriptors is None or len(ref_points) < 2:  # the two nearest ones are compared
        raise LocateError("no features in the reference image")
    ids = [ps.id for ps in all_sides if ps.id not in plain]
    args = (puzzle.pieces_dir, ref_points, descriptors, params)
    found = workers.in_workers(
        _match_piece, ids, _PieceMatcher, args, groundtruth.PARALLEL_MIN_PIECES
    )
    fits = {
        pid: (m, n)
        if n and _similarity_parts(m)[0] * _side_length(sides_by_id[pid]) >= params.min_piece_px
        else (None, 0)
        for pid, (m, n) in zip(ids, found, strict=True)
    }

    unusable = LocateError(
        "no piece located reliably in the reference image (another picture, or too small?)"
    )
    scales = [_similarity_parts(m)[0] for m, n in fits.values() if n >= params.scale_inliers]
    if not scales:
        raise unusable
    scale = float(np.median(scales))

    placements: dict[str, Placement] = {}
    for pid, (m, n) in fits.items():
        if n < params.min_inliers:
            continue
        if abs(_similarity_parts(m)[0] / scale - 1.0) <= params.scale_tolerance:
            placements[pid] = _placement_from_transform(pid, sides_by_id[pid], m, "sift", n, n)
    if not placements:  # the scales disagree
        raise unusable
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

    # The picture shows whether the puzzle stands or lies.
    frames = board_mod.possible_frames(puzzle, all_sides)[:1]
    frames.append(board_mod.Frame(frames[0].cols, frames[0].rows, puzzle.border))
    fitted = []
    for frame in frames:
        grid, grid_warnings = fit_grid(list(placements.values()), sides_by_id, frame)
        assign_cells(placements, grid)
        inside = sum(frame.contains(p.cell) for p in placements.values())
        fitted.append((inside, frame, grid, grid_warnings))
    inside, frame, grid, grid_warnings = max(fitted, key=lambda f: f[0])
    share = min(SWAPPED_SHARE, 0.5 / max(frame.rows, frame.cols))
    if puzzle.rows and inside - fitted[0][0] > max(1, share * len(placements)):
        raise LocateError(
            f"the reference image shows {frame.rows} x {frame.cols} cells, not {puzzle.rows} x "
            f"{puzzle.cols}: swap rows and cols in puzzle.toml"
        )
    if puzzle.rows:
        _, frame, grid, grid_warnings = fitted[0]
    warnings += grid_warnings
    assign_cells(placements, grid)
    puzzle = replace(puzzle, rows=frame.rows, cols=frame.cols)

    unlocated = sorted(plain)
    cell_fits = None
    if weak:
        found, cell_fits = locate_in_cells(
            puzzle,
            [sides_by_id[pid] for pid in weak],
            list(placements.values()),
            reference,
            visible,
            scale,
            grid,
            params,
        )
        for pid, p in found.items():
            p.inliers = fits[pid][1]
        placements |= found
        unlocated += [pid for pid in weak if pid not in found]

    outside = [p.id for p in placements.values() if not frame.contains(p.cell)]
    if outside:
        warnings.append(f"{len(outside)} pieces outside the grid: {', '.join(sorted(outside))}")
    return Localization(
        scale=scale,
        frame=frame,
        grid=grid,
        placements=placements,
        warnings=warnings,
        unlocated=sorted(unlocated),
        fits=cell_fits,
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
    quarter turn between them is the mean angle difference of the placements."""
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


def discard(puzzle: Puzzle) -> None:
    """Remove the result of an earlier run."""
    (puzzle.work_dir / REFERENCE_FILE).unlink(missing_ok=True)
    (puzzle.work_dir / CELLS_FILE).unlink(missing_ok=True)


def save(puzzle: Puzzle, loc: Localization) -> Path:
    discard(puzzle)
    cells = puzzle.work_dir / CELLS_FILE
    if loc.fits is not None:
        store.write_arrays(cells, ids=np.array(list(loc.fits.row), str), llr=loc.fits.llr)
    images = [puzzle.reference] if puzzle.reference else []
    made_from = (puzzle.pieces_dir / PIECES_FILE, puzzle.pieces_dir / SIDES_FILE, *images, cells)
    doc = {
        "version": FORMAT_VERSION,
        store.INPUTS: store.inputs(puzzle, *made_from),
        "reference": puzzle.reference.name if puzzle.reference else None,
        "scale": loc.scale,
        "frame": [loc.frame.rows, loc.frame.cols],
        "grid": {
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
                "reliability": p.reliability,
            }
            for pid, p in sorted(loc.placements.items())
        },
    }
    path = puzzle.work_dir / REFERENCE_FILE
    store.write_json(path, doc, indent=1)
    return path


def _load(puzzle: Puzzle) -> dict | None:
    """The stored document, None without one or if the puzzle has no reference image any more."""
    path = puzzle.work_dir / REFERENCE_FILE
    if puzzle.reference is None or not path.exists():
        return None
    doc = store.read_json(path, "locate", (FORMAT_VERSION,))
    store.check(puzzle, path, doc)
    if not store.is_input(puzzle, doc, puzzle.reference):
        raise PuzzleError(f"{path} was made from another image: run 'pazurushi locate' again")
    return doc


def stored_shape(puzzle: Puzzle) -> tuple[int, int] | None:
    """Rows and columns of the grid that the pieces were located in, if known."""
    shape = (_load(puzzle) or {}).get("frame")
    return tuple(shape) if shape else None


def _load_fits(puzzle: Puzzle, pieces: dict) -> board_mod.CellFits | None:
    """LLR per cell written with reference.json; None for files from before there were any."""
    path = puzzle.work_dir / CELLS_FILE
    if not path.exists():
        return None
    arrays = store.read_arrays(path, "locate")
    ids, llr = arrays["ids"].tolist(), arrays["llr"]
    if any(pieces.get(pid, {}).get("method") == "sift" for pid in ids):
        raise PuzzleError(f"{path} does not belong to {REFERENCE_FILE}: run locate again")
    return board_mod.CellFits({pid: i for i, pid in enumerate(ids)}, llr)


@dataclass(frozen=True)
class PriorParams:
    """Reliability (probability that cell and rotation are right) per kind of fit. There was
    no wrong SIFT fit on puzzles of 24, 150 and 1000 pieces (883 fits), so the values are
    cautious guesses. Correlation fits bring their own probability
    (``Placement.reliability``)."""

    sift: float = 0.99
    sift_weak: float = 0.95  # fewer than ReferenceParams.min_inliers
    # Correlation fits in files written before they had a probability.
    ncc: float = 0.6

    def by_features(self, inliers: int, min_inliers: int) -> float:
        return self.sift if inliers >= min_inliers else self.sift_weak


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
    doc = _load(puzzle)
    if doc is None:
        return None
    located = {}
    for pid, p in doc["pieces"].items():
        if p.get("cell") is None or p.get("rotation") is None:
            continue
        if p["method"] == "sift":
            reliability = params.by_features(p["inliers"], min_inliers)
        else:
            stored = p.get("reliability")
            reliability = params.ncc if stored is None else min(stored, params.sift)
        located[pid] = board_mod.PiecePrior(tuple(p["cell"]), int(p["rotation"]), reliability)
    rows = 1 + max((p.cell[0] for p in located.values()), default=0)
    cols = 1 + max((p.cell[1] for p in located.values()), default=0)
    fits = _load_fits(puzzle, doc["pieces"])
    if fits is not None:
        rows, cols = (max(a, b) for a, b in zip((rows, cols), fits.llr.shape[1:3], strict=True))
    prior = board_mod.Prior(frame.rows * frame.cols, located, fits)
    if (rows > frame.rows or cols > frame.cols) and rows <= frame.cols and cols <= frame.rows:
        prior = prior.rotated(frame.cols)
    return prior.shifted(0, 0, frame)


def write_debug(
    puzzle: Puzzle, loc: Localization, reference: np.ndarray, wrong: set[str] | None = None
) -> Path:
    """Reference with the grid and every placement: green = features, orange = correlation,
    red = wrong cell (with ground truth)."""
    img = (reference.astype(np.float32) * 0.6).astype(np.uint8)
    for r in range(loc.frame.rows + 1):
        a = loc.grid.cell_center(r, 0) - 0.5 * loc.grid.width * loc.grid.axes[0]
        a -= 0.5 * loc.grid.height * loc.grid.axes[1]
        b = a + loc.frame.cols * loc.grid.width * loc.grid.axes[0]
        cv2.line(
            img,
            tuple(np.round(a).astype(int)),
            tuple(np.round(b).astype(int)),
            (255, 255, 0),
            1,
        )
    for c in range(loc.frame.cols + 1):
        a = loc.grid.cell_center(0, c) - 0.5 * loc.grid.width * loc.grid.axes[0]
        a -= 0.5 * loc.grid.height * loc.grid.axes[1]
        b = a + loc.frame.rows * loc.grid.height * loc.grid.axes[1]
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
    images.write(out, img)
    return out
