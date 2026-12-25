"""Reference image from overlapping scans of the box lid.

1. Stitch the scans (mosaic.py), with a smooth correction per scan: a lid does not lie flat.
2. Find the four outer edges of the lid against the dark scanner background. Only places where
   the background next to the edge was scanned count, so that a missing scan is not mistaken for
   the end of the lid.
3. If the lid has a plain margin around the motif, level the image by the frame between margin
   and motif: it is printed, whereas the edges of the lid are bent. Otherwise level by the edges.
4. Crop to the edges. Slivers of background remain along the bent edges: a plain margin is
   continued over them, without one they get alpha 0, like areas that no scan covers.

Print on top of the motif (titles, logos) is not recognized; it has to be masked by hand.
"""

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage

from pazurushi import mosaic

STITCH_PARAMS = mosaic.MosaicParams(
    ransac_px=12.0, warp_degree=4, refine_rounds=4, use_foreground=False, feather_px=300.0
)

# Offset between overlapping scans that is reported if more than 5 % of the blocks exceed it (px).
MAX_OFFSET = 2.0
# Lab lightness (0..100) above which a pixel belongs to the lid.
LID_LIGHTNESS = 25.0
# Edges are searched on this many lines per side, on runs of at least EDGE_RUN pixels.
EDGE_LINES = 80
EDGE_RUN = 60
# Distance from a line that still counts as on the line (px).
LINE_PX = 5.0
MIN_LINE_POINTS = 12
# Plain margin: colour distance (a, b) and lightness distance from its median colour. Lightness
# varies more, because the lid is bent at its edges.
MARGIN_AB = 8.0
MARGIN_L = 15.0
# Background slivers along the edges are searched up to this depth (px).
SLIVER_PX = 70
# Lightness and colour distance from the plain margin next to it that are taken for the edge of
# the lid (bare cardboard, shadow), and the shortest such run along the side (px).
EDGE_L = 9.0
EDGE_AB = 7.0
EDGE_SPECK = 9
# Window for smoothing the edge along the side, and how far inside of it the lid is used (px).
EDGE_SMOOTH = 501
EDGE_INSET = 8

SIDES = ("top", "right", "bottom", "left")


class BoxError(Exception):
    """The scans do not show a complete lid."""


@dataclass
class Box:
    image: np.ndarray  # BGRA
    stitched: mosaic.Mosaic
    angle_deg: float
    # Median colour (BGR) and mean width per side (px, order SIDES) of a plain margin, if any.
    margin_color: np.ndarray | None = None
    margin_px: tuple[float, ...] | None = None
    # Share of the image without a scan.
    uncovered: float = 0.0
    warnings: list[str] = field(default_factory=list)


def _from_side(image: np.ndarray, side: int) -> np.ndarray:
    """View of the image in which row 0 is the given side; columns keep their coordinate."""
    if side == 0:
        return image
    if side == 2:
        return image[::-1]
    turned = image.swapaxes(0, 1)
    return turned if side == 3 else turned[::-1]


def _first_run(flags: np.ndarray, length: int) -> int | None:
    """Start of the first run of at least ``length`` set values."""
    padded = np.r_[0, flags.astype(np.int8), 0]
    change = np.diff(padded)
    starts, ends = np.flatnonzero(change == 1), np.flatnonzero(change == -1)
    long = np.flatnonzero(ends - starts >= length)
    return int(starts[long[0]]) if len(long) else None


def fit_line(points: np.ndarray, tolerance: float = LINE_PX) -> tuple[float, float] | None:
    """Slope and offset of depth over position, supported by most points; None if too few."""
    if len(points) < MIN_LINE_POINTS:
        return None
    x, y = points.T
    i, j = np.triu_indices(len(points), 1)
    apart = np.abs(x[i] - x[j]) > (x.max() - x.min()) / 5
    i, j = i[apart], j[apart]
    if len(i) == 0:
        return None
    slope = (y[j] - y[i]) / (x[j] - x[i])
    offset = y[i] - slope * x[i]
    near = np.abs(slope[:, None] * x + offset[:, None] - y) < tolerance
    best = near[near.sum(1).argmax()]
    if best.sum() < MIN_LINE_POINTS:
        return None
    a, b = np.polyfit(x[best], y[best], 1)
    return float(a), float(b)


def _corners(lines: list[tuple[float, float]], w: int, h: int) -> np.ndarray:
    """Corners top left, top right, bottom right, bottom left of four side lines."""
    # As a * x + b * y = c in image coordinates; pixel centres, depth from the far sides reversed.
    eq = []
    for side, (m, q) in enumerate(lines):
        if side == 0:
            eq.append((-m, 1.0, q))
        elif side == 2:
            eq.append((m, 1.0, h - 1 - q))
        elif side == 3:
            eq.append((1.0, -m, q))
        else:
            eq.append((1.0, m, w - 1 - q))
    pairs = ((0, 3), (0, 1), (2, 1), (2, 3))
    return np.array(
        [np.linalg.solve([eq[a][:2], eq[b][:2]], [eq[a][2], eq[b][2]]) for a, b in pairs]
    )


def _angle(corners: np.ndarray) -> float:
    """Mean rotation of the four sides (degrees)."""
    tl, tr, br, bl = corners
    along = [tr - tl, br - bl]
    down = [bl - tl, br - tr]
    angles = [math.atan2(v[1], v[0]) for v in along] + [math.atan2(-v[0], v[1]) for v in down]
    return math.degrees(float(np.mean(angles)))


def _lab(image: np.ndarray, sigma: float) -> np.ndarray:
    smooth = cv2.GaussianBlur(image, (0, 0), sigma).astype(np.float32) / 255
    return cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB)


def _like(lab: np.ndarray, color: np.ndarray) -> np.ndarray:
    return (np.linalg.norm(lab[..., 1:] - color[1:], axis=-1) < MARGIN_AB) & (
        np.abs(lab[..., 0] - color[0]) < MARGIN_L
    )


def _outer_points(lab: np.ndarray, covered: np.ndarray) -> list[np.ndarray]:
    """Per side: (position, depth) where the lid begins next to scanned background."""
    out = []
    for side in range(4):
        view, seen = _from_side(lab, side), _from_side(covered, side)
        points = []
        for x in np.linspace(0.03, 0.97, EDGE_LINES) * view.shape[1]:
            column = view[: view.shape[0] // 2, int(x), 0]
            y = _first_run(column > LID_LIGHTNESS, EDGE_RUN)
            if y is not None and y >= 8 and seen[y - 8, int(x)]:
                points.append((int(x), y))
        out.append(np.array(points, float).reshape(-1, 2))
    return out


def _margin_color(lab: np.ndarray, outer: list[np.ndarray]) -> np.ndarray | None:
    """Median Lab colour of the strip inside the edges if that strip is plain."""
    samples = []
    for side, points in enumerate(outer):
        view = _from_side(lab, side)
        for x, y in points.astype(int):
            samples.append(view[y + 30 : y + 60, x])
    strip = np.concatenate(samples)
    color = np.median(strip, axis=0)
    return color if _like(strip, color).mean() > 0.8 else None


def _inner_points(lab: np.ndarray, outer: list[np.ndarray], color: np.ndarray) -> list:
    """Per side: (position, depth) where the plain margin ends."""
    out = []
    for side, points in enumerate(outer):
        view = _from_side(lab, side)
        found = []
        for x, y in points.astype(int):
            plain = _like(view[y : view.shape[0] // 2, x], color)
            start = _first_run(plain, 25)
            if start is None:
                continue
            end = _first_run(~plain[start:], 25)
            if end is not None:
                found.append((x, y + start + end))
        out.append(np.array(found, float).reshape(-1, 2))
    return out


def _edge_depths(lab: np.ndarray, color: np.ndarray | None, side: int, depth: int) -> np.ndarray:
    """Per position along a side: the depth up to which there is background, shadow or bare
    cardboard, as a smooth line of at most ``depth``."""
    view = _from_side(lab, side)
    strip = view[:depth]
    off = strip[..., 0] < LID_LIGHTNESS + 2
    if color is not None:
        # Compare with the margin next to it: its lightness changes along the bent edge.
        near = np.median(view[depth // 2 : depth], axis=0)
        near = ndimage.median_filter(near, (101, 1), mode="nearest")
        off |= np.abs(strip[..., 0] - near[:, 0]) > EDGE_L
        off |= np.linalg.norm(strip[..., 1:] - near[:, 1:], axis=-1) > EDGE_AB
    # Single specks are short.
    off = cv2.morphologyEx(off.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, EDGE_SPECK), np.uint8))
    last = np.where(off.any(axis=0), depth - off[::-1].argmax(axis=0), 0).astype(float)
    # In the corners the neighbouring side is seen; it is cleaned on its own.
    last[:depth], last[-depth:] = last[depth], last[-depth - 1]
    last = ndimage.maximum_filter1d(last, EDGE_SMOOTH, mode="nearest")
    smooth = ndimage.gaussian_filter1d(last, EDGE_SMOOTH / 4, mode="nearest")
    return np.minimum(smooth + EDGE_INSET, depth)


def _clean_edges(image: np.ndarray, color: np.ndarray | None, depth: int) -> np.ndarray:
    """Replace what is not the lid along the image border (in place). A plain margin goes on
    there: it is mirrored. Otherwise the motif is unknown: returns the mask of these pixels."""
    hidden = np.zeros(image.shape[:2], bool)
    lab = _lab(image, 1.5)
    for side in range(4):
        edges = np.round(_edge_depths(lab, color, side, depth)).astype(int)
        rows, cols = np.nonzero(np.arange(depth)[:, None] < edges)
        if color is None:
            _from_side(hidden, side)[rows, cols] = True
        else:
            view = _from_side(image, side)
            view[rows, cols] = view[2 * edges[cols] - rows, cols]
    return hidden


def compose(tiles: list[np.ndarray], params: mosaic.MosaicParams = STITCH_PARAMS) -> Box:
    """Reference image from the scans of a lid. Raises BoxError or ValueError (no overlap)."""
    stitched = mosaic.stitch(tiles, params)
    image = stitched.image
    h, w = image.shape[:2]
    covered = stitched.covered
    if covered is None:
        covered = np.full((h, w), 255, np.uint8)
    lab = _lab(image, 4.0)
    outer = _outer_points(lab, covered)
    outer_lines = [fit_line(p) for p in outer]
    missing = [SIDES[s] for s, line in enumerate(outer_lines) if line is None]
    if missing:
        raise BoxError(f"no lid edge found at: {', '.join(missing)}")

    warnings = list(stitched.warnings)
    offsets = stitched.offsets
    if offsets is not None and len(offsets) and np.percentile(offsets, 95) > MAX_OFFSET:
        warnings.append(
            f"overlapping scans still differ by {np.percentile(offsets, 95):.1f} px or more in 5% "
            "of the overlap"
        )
    outer_corners = _corners(outer_lines, w, h)
    frame = outer_corners
    color = _margin_color(lab, outer)
    inner_corners = None
    if color is not None:
        inner_lines = [fit_line(p) for p in _inner_points(lab, outer, color)]
        if all(line is not None for line in inner_lines):
            inner_corners = frame = _corners(inner_lines, w, h)
        else:
            warnings.append("plain margin, but no straight motif frame: levelled by the lid edges")

    angle = _angle(frame)
    turn = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    tl, tr, br, bl = mosaic.apply(turn, outer_corners)
    x0, x1 = round((tl[0] + bl[0]) / 2), round((tr[0] + br[0]) / 2)
    y0, y1 = round((tl[1] + tr[1]) / 2), round((bl[1] + br[1]) / 2)
    turn[:, 2] -= (x0, y0)
    size = (x1 - x0, y1 - y0)
    level = cv2.warpAffine(image, turn, size, flags=cv2.INTER_CUBIC)
    seen = cv2.warpAffine(covered, turn, size, flags=cv2.INTER_NEAREST) > 0

    margin_px = None
    depth = SLIVER_PX
    if inner_corners is not None:
        tl, tr, br, bl = mosaic.apply(turn, inner_corners)
        margin_px = (
            float(tl[1] + tr[1]) / 2,
            size[0] - float(tr[0] + br[0]) / 2,
            size[1] - float(bl[1] + br[1]) / 2,
            float(tl[0] + bl[0]) / 2,
        )
        depth = max(1, min(depth, int(min(margin_px) / 2.2)))
    hidden = _clean_edges(level, color, depth) | ~seen
    fill = np.median(level[~hidden], axis=0)
    if color is not None:
        fill = cv2.cvtColor(color[None, None].astype(np.float32), cv2.COLOR_LAB2BGR)[0, 0] * 255
    level[hidden] = np.round(fill).astype(np.uint8)
    alpha = np.where(hidden, 0, 255).astype(np.uint8)
    uncovered = float((~seen).mean())
    if uncovered > 0.002:
        warnings.append(f"{uncovered:.1%} of the lid is in no scan (alpha 0)")
    return Box(
        image=np.dstack([level, alpha]),
        stitched=stitched,
        angle_deg=angle,
        margin_color=None if color is None else np.asarray(fill),
        margin_px=margin_px,
        uncovered=uncovered,
        warnings=warnings,
    )
