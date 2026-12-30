"""Visible cut edges around the motif: measure them and remove them from the contours.

A flatbed scan shows more of a piece than its motif, for two reasons:

* The cut is slanted: the bottom of the cardboard (away from the glass) sticks out from under the
  motif by the same width all around (``taper``).
* Parallax: the sensor looks at the whole width of the bed through one lens. The bottom is farther
  away than the motif, so it appears smaller by a constant factor about the optical axis, i.e.
  shifted towards it by ``parallax * |x - center|``. Along the bed (y) the carriage moves with the
  sensor, so there is no parallax.

The outline found by the segmentation encloses both the motif and the visible part of the bottom.
Hence the rim is wide on the side that faces the optical axis and vanishes on the other one, and
the shape of a piece depends on where it lay on the scanner.

Both contours are recovered from the outline by geometry alone, which also works where the rim
cannot be told from a dark motif. With f(x, y) the signed distance from the outline (positive
inside):

* cut contour: min(f(image of the bottom point), f + taper). It is what neighbouring pieces have
  in common and is used for matching.
* motif: the cut contour, moved inwards by the taper and the blur of the edge.

The parameters are measured on the bright, plain pieces of all scans together: the depth of the
rim is found along the normals of edges facing in the four directions of the scan.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from skimage import measure

# Edge directions: axis of the inward normal and its sign.
LEFT, RIGHT, TOP, BOTTOM = range(4)
DIRECTIONS = ((0, 1), (0, -1), (1, 1), (1, -1))


@dataclass(frozen=True)
class RimParams:
    # Depths (px) below the outline at which the brightness profile is sampled.
    max_depth_px: float = 22.0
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
    # Samples needed per direction; with fewer the contours are left alone.
    min_samples: int = 40
    # The motif starts this much (px) deeper than the measured end of the rim, which lies in the
    # middle of a blurred edge.
    blur_margin_px: float = 1.0


@dataclass(frozen=True)
class Rim:
    """Rim model in scan pixels."""

    parallax: float  # apparent shift of the bottom per px of distance from the optical axis
    center: float  # x of the optical axis
    taper: float  # width by which the bottom sticks out from under the motif
    blur: float  # measured depth of the edge where no rim is visible
    residual: float  # median deviation of the measured depths from the model
    samples: int

    def depth(self, direction: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Expected depth of the rim for edges facing in ``direction`` at ``x``."""
        sign = np.select([direction == LEFT, direction == RIGHT], [1.0, -1.0], 0.0)
        return self.blur + np.maximum(self.taper + sign * self.parallax * (x - self.center), 0.0)


def measure_edges(v: np.ndarray, contour: np.ndarray, params: RimParams) -> list[tuple]:
    """Rim depth of a piece's edges as (direction, x, depth); contour in scan coordinates."""
    smooth = gaussian_filter1d(contour, 3, axis=0, mode="wrap")
    normals = _inward_normals(np.roll(smooth, -3, axis=0) - np.roll(smooth, 3, axis=0))
    t = np.arange(-2.0, params.max_depth_px, params.step_px)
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
        x = float(np.median(contour[on_edge, 0]))
        out.append((direction, x, float(t[k] + step * params.step_px)))
    return out


def fit(samples: list[tuple], width: int, params: RimParams) -> Rim | None:
    """Fit the model to the edges of all pieces; None if there are too few of them."""
    if not samples:
        return None
    direction, x, depth = np.array(samples).T
    if min(np.sum(direction == d) for d in range(4)) < params.min_samples:
        return None

    def model(p: np.ndarray) -> Rim:
        return Rim(p[0] / width, p[1] * width, p[2], p[3], 0.0, len(depth))

    result = least_squares(
        lambda p: model(p).depth(direction, x) - depth,
        x0=(0.005 * width, 0.5, 1.5, 0.8),
        bounds=((0.0, 0.2, 0.0, 0.0), (0.03 * width, 0.8, 10.0, 5.0)),
        loss="soft_l1",
        f_scale=0.3,
    )
    rim = model(result.x)
    residual = float(np.median(np.abs(rim.depth(direction, x) - depth)))
    return Rim(rim.parallax, rim.center, rim.taper, rim.blur, residual, len(depth))


def correct(contour: np.ndarray, rim: Rim, params: RimParams) -> tuple[np.ndarray, np.ndarray]:
    """Cut contour and motif outline for a segmented outline, all in scan coordinates."""
    dense = _densify(contour, 0.2)
    normals = _inward_normals(np.roll(dense, -1, axis=0) - np.roll(dense, 1, axis=0))
    tree = cKDTree(dense)
    shift = rim.parallax * np.abs(contour[:, 0] - rim.center).max()
    inset = rim.taper + rim.blur + params.blur_margin_px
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
    bottom = points.copy()
    bottom[:, 0] += rim.parallax * (rim.center - points[:, 0])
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
