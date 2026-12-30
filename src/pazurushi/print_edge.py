"""Edge of the printed surface, found by colour.

The outline of a piece in the scan includes the bottom of the cardboard. ``rim`` removes it as a
strip of regular width, but the cut is frayed: the strip is wider in some places, and fibres and
flakes stick out. The printed surface on the other hand is cut cleanly, and it usually differs in
colour from the bare cardboard. So the edge of the print is looked for near the place where the rim
model expects it.

The colours are learned from the scans with the help of the model: background outside of the
outlines, cardboard between outline and expected edge, print inside of it. Along every outline the
smooth line is chosen that best separates print from everything else. Where the print itself is
grey or dark like the cardboard, its colour tells nothing: the line then follows the expected
edge, shifted by the usual distance between both.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

from pazurushi.puzzle import MM_PER_INCH

# Colour histogram over Lab: lower ends, bin widths and numbers of bins.
LOW = np.array([0.0, -48.0, -48.0])
WIDTH = np.array([8.0, 4.0, 4.0])
BINS = (13, 24, 24)


@dataclass(frozen=True)
class PrintEdgeParams:
    # Search range on both sides of the expected edge.
    reach_mm: float = 0.6
    # Steps across and along the edge (px).
    step_px: float = 0.25
    along_px: float = 1.0
    # Colours are averaged along the edge (sigma, px) against the print's halftone dots.
    smooth_px: float = 1.5
    # Pixels this close (px) to the expected edge or the outline are blurred: not learned from.
    guard_px: float = 1.5
    # Log-likelihood ratios per px are limited to this, so that single spots do not decide.
    max_llr: float = 3.0
    # Penalties: slope between edge and expected edge (squared), distance from the expected edge
    # (squared, relative to the search range).
    slope_weight: float = 40.0
    distance_weight: float = 6.0
    # The colours of a place count fully if its print has this mean log-likelihood ratio, less
    # below, and not at all if it looks more like cardboard. Averaged along the edge (sigma, px).
    clear_llr: float = 1.5
    clear_smooth_px: float = 4.0


def _to_lab(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    scale = np.iinfo(img.dtype).max
    return cv2.cvtColor(img[:, :, :3].astype(np.float32) / scale, cv2.COLOR_BGR2Lab)


def _bins(lab: np.ndarray) -> np.ndarray:
    at = np.clip(((lab - LOW) / WIDTH).astype(int), 0, np.array(BINS) - 1)
    return np.ravel_multi_index(np.moveaxis(at, -1, 0), BINS)


class _Band:
    """Colours across an edge: one row per point of the edge, from outside to inside."""

    def __init__(self, img: np.ndarray, edge: np.ndarray, dpi: float, params: PrintEdgeParams):
        closed = np.vstack([edge, edge[:1]])
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
        n = max(int(s[-1] / params.along_px), 16)
        t = np.linspace(0.0, s[-1], n, endpoint=False)
        points = np.column_stack([np.interp(t, s, closed[:, k]) for k in (0, 1)])
        self.points = gaussian_filter1d(points, 1.5, axis=0, mode="wrap")
        tangent = np.roll(self.points, -2, axis=0) - np.roll(self.points, 2, axis=0)
        # The contours run clockwise on screen: this points into the piece.
        normals = np.column_stack([-tangent[:, 1], tangent[:, 0]])
        self.normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
        reach = params.reach_mm * dpi / MM_PER_INCH
        k = int(np.ceil(reach / params.step_px))
        self.depth = np.arange(-k, k + 1) * params.step_px
        at = self.points[:, None] + self.depth[None, :, None] * self.normals[:, None]
        low = np.maximum(np.floor(at.min(axis=(0, 1))).astype(int) - 2, 0)
        high = np.ceil(at.max(axis=(0, 1))).astype(int) + 3
        lab = _to_lab(img[low[1] : high[1], low[0] : high[0]])
        where = [at[..., 1] - low[1], at[..., 0] - low[0]]
        colours = np.stack(
            [map_coordinates(lab[..., c], where, order=1, mode="nearest") for c in range(3)], -1
        )
        self.colours = gaussian_filter1d(colours, params.smooth_px, axis=0, mode="wrap")


def _outline_depth(band: _Band, outline: np.ndarray) -> np.ndarray:
    """Depth at which each row of the band enters the outline."""
    at = band.points[:, None] + band.depth[None, :, None] * band.normals[:, None]
    low = np.floor(at.min(axis=(0, 1))).astype(int) - 1
    size = np.ceil(at.max(axis=(0, 1))).astype(int) + 2 - low
    mask = np.zeros((size[1], size[0]), np.uint8)
    cv2.fillPoly(mask, [np.round((outline - low) * 16).astype(np.int32)], 1, shift=4)
    cell = np.round(at - low).astype(int)
    outside = mask[cell[..., 1], cell[..., 0]] == 0
    last = outside.shape[1] - 1 - outside[:, ::-1].argmax(axis=1)
    return np.where(outside.any(axis=1), band.depth[last], band.depth[0])


def count_colours(
    img: np.ndarray, outline: np.ndarray, edge: np.ndarray, dpi: float, params: PrintEdgeParams
) -> np.ndarray:
    """Histograms of background, cardboard and print around a piece. ``outline`` as segmented,
    ``edge`` as expected by the rim model, both in scan coordinates."""
    band = _Band(img, edge, dpi, params)
    entry = _outline_depth(band, outline)[:, None]
    bins = _bins(band.colours)
    depth, guard = band.depth[None], params.guard_px
    classes = (
        depth < entry - guard,
        (depth > entry + guard) & (depth < -guard),
        np.broadcast_to(depth > guard, bins.shape),
    )
    return np.array([np.bincount(bins[c], minlength=np.prod(BINS)) for c in classes], float)


def _density(counts: np.ndarray) -> np.ndarray:
    smooth = gaussian_filter(counts.reshape(BINS), 0.8, mode="constant").ravel()
    # A small uniform part: unknown colours tell nothing.
    return 0.98 * smooth / max(smooth.sum(), 1e-9) + 0.02 / smooth.size


class ColourModel:
    """Log-likelihood ratio of print against cardboard and background, by colour."""

    def __init__(self, counts: np.ndarray):
        background, cardboard, self.print = (_density(c) for c in counts)
        self.other = (background + cardboard) / 2

    def llr(self, bins: np.ndarray, own: np.ndarray | None, limit: float) -> np.ndarray:
        """``own``: colours inside of this piece, which count as much as those of all pieces."""
        inside = self.print if own is None else (self.print + _density(own)) / 2
        ratio = np.log(inside / self.other)
        return np.clip(ratio, -limit, limit)[bins]


def find(
    img: np.ndarray,
    edge: np.ndarray,
    model: ColourModel,
    dpi: float,
    params: PrintEdgeParams,
    usual_depth: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Edge of the print near the expected ``edge``, in scan coordinates, and its depth below the
    expected edge at the places where the colours are clear. ``usual_depth``: median of these."""
    band = _Band(img, edge, dpi, params)
    bins = _bins(band.colours)
    inner = band.depth > params.guard_px
    own = np.bincount(bins[:, inner].ravel(), minlength=np.prod(BINS)).astype(float)
    llr = model.llr(bins, own, params.max_llr)
    # Judged by all pieces only: a grey piece would find its own grey typical of print.
    deep = band.depth > band.depth[-1] / 2
    clear = model.llr(bins[:, deep], None, params.max_llr).mean(axis=1) / params.clear_llr
    clear = gaussian_filter1d(
        np.clip(clear, 0, 1), params.clear_smooth_px / params.along_px, mode="wrap"
    )
    llr = llr * clear[:, None] * params.step_px
    # Cost of an edge at depth k: everything outside of it looks like print, inside it does not.
    total = np.cumsum(llr, axis=1) - llr / 2
    distance = (band.depth - usual_depth) / band.depth[-1]
    depth = _smooth_path(2 * total + params.distance_weight * distance**2, params)
    return band.points + depth[:, None] * band.normals, depth[clear > 0.9]


def inset(contour: np.ndarray, distance: float) -> np.ndarray:
    """The contour moved into the piece."""
    tangent = np.roll(contour, -2, axis=0) - np.roll(contour, 2, axis=0)
    normals = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    return contour + distance * normals / np.maximum(np.hypot(*normals.T)[:, None], 1e-9)


def _smooth_path(cost: np.ndarray, params: PrintEdgeParams) -> np.ndarray:
    """Depth per row of the closed line with the lowest cost including the slopes."""
    rows, cols = cost.shape
    # Steeper than 45 degrees never occurs along a cut.
    most = max(1, int(round(params.along_px / params.step_px)))
    steps = np.arange(-most, most + 1)
    slope = params.slope_weight * (steps * params.step_px) ** 2 / params.along_px / 4
    # The line is closed: start somewhere, run around with an overlap and cut it off.
    overlap = min(rows, 40)
    order = np.arange(-overlap, rows + overlap) % rows
    best = cost[order[0]].copy()
    back = np.zeros((len(order), cols), np.int16)
    padded = np.full(cols + 2 * most, np.inf)
    index = np.arange(cols)[:, None] + steps[None] + most
    for n, row in enumerate(order[1:], 1):
        padded[most : most + cols] = best
        options = padded[index] + slope
        choice = options.argmin(axis=1)
        back[n] = steps[choice]
        best = options[np.arange(cols), choice] + cost[row]
    path = np.empty(len(order), int)
    path[-1] = best.argmin()
    for n in range(len(order) - 1, 0, -1):
        path[n - 1] = path[n] + back[n, path[n]]
    depth = (path[overlap : overlap + rows] - cols // 2) * params.step_px
    return gaussian_filter1d(depth.astype(float), 1.0, mode="wrap")
