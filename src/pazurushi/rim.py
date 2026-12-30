"""Visible cut edges around the motif: measure them and remove them from the contours.

A flatbed scan shows more of a piece than its motif, for two reasons:

* The cut is slanted: the bottom of the cardboard (away from the glass) sticks out from under the
  motif by the same width all around (``taper``).
* Parallax: the bottom is farther away from the glass than the motif, so it can appear shifted.
  How depends on the scanner. If one lens looks at the whole width of the bed (CCD), the shift
  points to the optical axis and grows with the distance from it, but only along the sensor, not
  along the travel of the carriage. Contact sensors (CIS) look straight down everywhere.

Nothing is assumed about the scanner or the orientation of its images: the shift is an affine
function of the position on the scan, measured separately in x and y.

The outline found by the segmentation encloses both the motif and the visible part of the bottom.
Hence the rim is wide on one side of a piece and may vanish on the other one, and the shape of a
piece depends on where it lay on the scanner.

Both contours are recovered from the outline by geometry alone, which also works where the rim
cannot be told from a dark motif. With f(x, y) the signed distance from the outline (positive
inside):

* cut contour: min(f(image of the bottom point), f + taper). It is what neighbouring pieces have
  in common and is used for matching.
* motif: the cut contour, moved inwards by the taper and the blur of the edge.

The parameters are measured on the bright, plain pieces of all scans together: the depth of the
rim is found along the normals of edges facing in the four directions of the scan. Each of them can
be set by hand (``puzzle.RimSettings``); the others are then measured given these.

Limit: the rim must be clearly darker than bright motif (``RimParams.level``).
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from skimage import measure

from pazurushi.puzzle import MM_PER_INCH, RimSettings

# Edge directions: axis of the inward normal and its sign.
LEFT, RIGHT, TOP, BOTTOM = range(4)
DIRECTIONS = ((0, 1), (0, -1), (1, 1), (1, -1))


@dataclass(frozen=True)
class RimParams:
    # Depth below the outline down to which the brightness profile is sampled: the larger one.
    max_depth_px: float = 22.0
    max_depth_mm: float = 1.9
    step_px: float = 0.25
    # Brightness of the motif, taken from the deepest part of the profile (px) ...
    plain_px: float = 6.0
    # ... which must be bright and plain, so that the grey rim stands out.
    min_brightness: float = 130.0
    max_variation: float = 0.08
    # The rim ends where the brightness reaches this fraction of the motif's.
    level: float = 0.72
    # Cosine of the largest angle between an edge's normal and the axis, and its minimum length.
    min_alignment: float = 0.985
    min_points: int = 30
    # Samples needed per direction, and the largest standard error (px) of the shift anywhere on
    # the scan. Otherwise the measurement is rejected.
    min_samples: int = 5
    max_error_px: float = 0.5
    # Typical blur of an edge (px); only matters if the rim is visible on all edges, because then
    # it cannot be told from the taper (and need not be).
    typical_blur_px: float = 0.8
    # The motif starts this much (px) deeper than the measured end of the rim, which lies in the
    # middle of a blurred edge.
    blur_margin_px: float = 1.0


class RimError(Exception):
    """The cut edges cannot be measured."""


@dataclass(frozen=True)
class Rim:
    """Rim model in scan pixels; pairs are (x, y)."""

    taper: float  # width by which the bottom sticks out from under the motif
    blur: float  # measured depth of the edge where no rim is visible
    shift: tuple[float, float]  # apparent shift of the bottom at ``middle``, towards the origin
    parallax: tuple[float, float]  # increase of the shift per px of distance from ``middle``
    middle: tuple[float, float]  # middle of the largest scan
    margin: float  # the crops start this much deeper than the measured end of the rim
    residual: float = 0.0  # median deviation of the measured depths from the model
    samples: int = 0

    def shift_at(self, points: np.ndarray) -> np.ndarray:
        return np.array(self.shift) + np.array(self.parallax) * (points - np.array(self.middle))

    def depth(self, direction: np.ndarray, points: np.ndarray) -> np.ndarray:
        """Expected depth of the rim for edges facing in ``direction`` at ``points``."""
        axis, sign = np.array(DIRECTIONS)[direction].T
        shift = self.shift_at(points)[np.arange(len(points)), axis]
        return self.blur + np.maximum(self.taper + sign * shift, 0.0)

    def widest(self) -> float:
        """Largest width of the rim anywhere on the scan."""
        ends = np.abs(self.shift) + np.abs(self.parallax) * np.array(self.middle)
        return self.taper + float(ends.max())


def measure_edges(v: np.ndarray, contour: np.ndarray, dpi: float, params: RimParams) -> list[tuple]:
    """Rim depth of a piece's edges as (direction, x, y, depth); contour in scan coordinates."""
    smooth = gaussian_filter1d(contour, 3, axis=0, mode="wrap")
    normals = _inward_normals(np.roll(smooth, -3, axis=0) - np.roll(smooth, 3, axis=0))
    max_depth = max(params.max_depth_px, params.max_depth_mm * dpi / MM_PER_INCH)
    t = np.arange(-2.0, max_depth, params.step_px)
    plain = int(params.plain_px / params.step_px)
    out = []
    for direction, (axis, sign) in enumerate(DIRECTIONS):
        on_edge = normals[:, axis] * sign > params.min_alignment
        if on_edge.sum() < params.min_points:
            continue
        pts = contour[on_edge][:, None] + t[None, :, None] * normals[on_edge][:, None]
        values = map_coordinates(v, [pts[..., 1], pts[..., 0]], order=1, mode="nearest")
        profile = np.median(values, axis=0)
        motif = profile[-plain:].mean()
        if motif < params.min_brightness or np.std(profile[-plain:]) > params.max_variation * motif:
            continue
        level = params.level * motif
        below = np.nonzero(profile < level)[0]
        # A dark spot near the end of the profile is motif, not rim.
        if len(below) == 0 or below[-1] >= len(t) - plain:
            continue
        k = below[-1]
        step = (level - profile[k]) / (profile[k + 1] - profile[k])
        x, y = np.median(contour[on_edge], axis=0)
        out.append((direction, float(x), float(y), float(t[k] + step * params.step_px)))
    return out


def fit(
    samples: list[tuple],
    size: tuple[int, int],
    dpi: float,
    settings: RimSettings,
    params: RimParams,
) -> Rim:
    """Fit the model to the edges of all pieces; raises RimError if they do not determine it.

    ``size`` is the width and height of the largest scan. Values given in ``settings`` are kept.
    """
    px = dpi / MM_PER_INCH
    middle = np.array(size) / 2
    margin = params.blur_margin_px if settings.margin_mm is None else settings.margin_mm * px
    # taper, blur, shift x/y, increase of the shift from the middle to the end x/y; all in px
    fixed = np.full(6, np.nan)
    if settings.taper_mm is not None:
        fixed[0] = settings.taper_mm * px
    if settings.shift_mm is not None:
        fixed[2:4] = np.array(settings.shift_mm) * px
    if settings.parallax is not None:
        fixed[4:6] = np.array(settings.parallax) * middle
    free = np.isnan(fixed)

    def model(values: np.ndarray, residual: float = 0.0) -> Rim:
        p = fixed.copy()
        p[free] = values
        shift, parallax = p[2:4], p[4:6] / middle
        return Rim(
            taper=float(p[0]),
            blur=float(p[1]),
            shift=(float(shift[0]), float(shift[1])),
            parallax=(float(parallax[0]), float(parallax[1])),
            middle=(float(middle[0]), float(middle[1])),
            margin=float(margin),
            residual=residual,
            samples=len(samples),
        )

    # The blur alone need not be measured.
    if free.sum() == 1:
        return model(np.array([params.typical_blur_px]))

    data = np.array(samples, dtype=np.float64).reshape(-1, 4)
    direction, points, depth = data[:, 0].astype(int), data[:, 1:3], data[:, 3]
    if np.bincount(direction, minlength=4).min() < params.min_samples:
        raise RimError(f"only {len(samples)} bright, plain edges found")

    def errors(values: np.ndarray) -> np.ndarray:
        rim = model(values)
        # The weak last term decides only what the edges leave open.
        prior = 0.1 * (rim.blur - params.typical_blur_px)
        return np.append(rim.depth(direction, points) - depth, prior)

    lower = np.array([0.0, 0.0, -np.inf, -np.inf, -np.inf, -np.inf])
    typical = float(np.median(depth))
    fits = []
    for ends in ((0.0, 0.0), (typical, 0.0), (0.0, typical), (-typical, 0.0), (0.0, -typical)):
        start = np.array([typical, params.typical_blur_px, 0.0, 0.0, *ends])
        fits.append(
            least_squares(
                errors,
                x0=start[free],
                bounds=(lower[free], np.inf),
                x_scale=np.ones(free.sum()),
                loss="soft_l1",
                f_scale=0.3,
            )
        )
    best = min(fits, key=lambda f: f.cost)
    deviation = np.abs(errors(best.x)[:-1])
    residual = float(np.median(deviation))

    # Standard error of the shift at the ends of the scan, from the edges that fit the model.
    jacobian = best.jac
    covariance = np.linalg.pinv(jacobian.T @ jacobian) * max(1.4826 * residual, 0.1) ** 2
    variance = np.zeros(6)
    variance[free] = np.diag(covariance)
    # A parameter without any influence on the edges is not determined at all.
    influence = np.ones(6)
    influence[free] = np.abs(jacobian).max(axis=0)
    error = float(np.sqrt((variance[2:4] + variance[4:6]).max()))
    if error > params.max_error_px or influence[2:].min() < 1e-6:
        raise RimError(f"the {len(samples)} bright edges found leave the shift uncertain")
    return model(best.x, residual)


def correct(contour: np.ndarray, rim: Rim) -> tuple[np.ndarray, np.ndarray]:
    """Cut contour and motif outline for a segmented outline, all in scan coordinates."""
    dense = _densify(contour, 0.2)
    normals = _inward_normals(np.roll(dense, -1, axis=0) - np.roll(dense, 1, axis=0))
    tree = cKDTree(dense)
    shift = np.linalg.norm(rim.shift_at(contour), axis=1).max()
    inset = rim.taper + rim.blur + rim.margin
    reach = shift + inset + 3.0

    x0, y0 = np.floor(contour.min(axis=0) - rim.taper - 3).astype(int)
    x1, y1 = np.ceil(contour.max(axis=0) + rim.taper + 3).astype(int)
    # Away from the outline only the side matters.
    inside = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
    cv2.fillPoly(inside, [np.round(contour - (x0, y0)).astype(np.int32)], 1)
    level = np.where(inside > 0, reach, -reach)
    padded = np.pad(inside, 1)
    rough = cv2.distanceTransform(padded, cv2.DIST_L2, 5) + cv2.distanceTransform(
        1 - padded, cv2.DIST_L2, 5
    )
    near = rough[1:-1, 1:-1] < reach + 2

    def signed_distance(p: np.ndarray) -> np.ndarray:
        d, k = tree.query(p)
        side = np.einsum("ij,ij->i", p - dense[k], normals[k])
        return np.where(side >= 0, d, -d)

    rows, cols = np.nonzero(near)
    points = np.column_stack([cols + x0, rows + y0]).astype(np.float64)
    bottom = points - rim.shift_at(points)
    level[near] = np.minimum(signed_distance(bottom), signed_distance(points) + rim.taper)
    cut = _longest_contour(level, 0.0) + (x0, y0)
    motif = _longest_contour(level, inset) + (x0, y0)
    return cut, motif


def _longest_contour(level: np.ndarray, value: float) -> np.ndarray:
    rc = max(measure.find_contours(level, value), key=len)
    xy = rc[:-1, ::-1] if np.allclose(rc[0], rc[-1]) else rc[:, ::-1]
    x, y = xy[:, 0], xy[:, 1]
    # Same orientation as the contours of the segmentation: positive shoelace area.
    if np.dot(x, np.roll(y, -1)) < np.dot(y, np.roll(x, -1)):
        xy = xy[::-1]
    return np.ascontiguousarray(xy)


def _densify(contour: np.ndarray, step: float) -> np.ndarray:
    closed = np.vstack([contour, contour[:1]])
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    t = np.arange(0.0, s[-1], step)
    return np.column_stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])])


def _inward_normals(tangent: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(tangent, axis=1, keepdims=True)
    return np.column_stack([-tangent[:, 1], tangent[:, 0]]) / np.maximum(length, 1e-9)
