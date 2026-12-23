"""Reference image from overlapping scans of the box lid.

1. Stitch the scans (mosaic.py), with a smooth correction per scan: a lid does not lie flat.
2. Find the four outer edges of the lid against the dark scanner background. Only places where
   the background next to the edge was scanned count, so that a missing scan is not mistaken for
   the end of the lid.
3. If the lid has a plain margin around the motif, level the image by the frame between margin
   and motif: it is printed, whereas the edges of the lid are bent. Otherwise level by the edges.
4. Crop to the edges. Alpha 0 marks what is not the lid: slivers of background along the edges
   and areas that no scan covers.

Print on top of the motif (titles, logos) is not recognized; it has to be masked by hand.
"""

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from puzzled import mosaic

STITCH_PARAMS = mosaic.MosaicParams(ransac_px=12.0, warp_degree=4, use_foreground=False)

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


def _slivers(lab: np.ndarray, color: np.ndarray | None, depth: int) -> np.ndarray:
    """Pixels along the image border that are not the lid (background, bare cardboard edge)."""
    h, w = lab.shape[:2]
    off = lab[..., 0] < LID_LIGHTNESS + 2
    if color is not None:
        off |= lab[..., 0] > color[0] + MARGIN_L
    result = np.zeros((h, w), bool)
    for side in range(4):
        band = _from_side(off, side)[:depth]
        count, labels, stats, _ = cv2.connectedComponentsWithStats(band.astype(np.uint8))
        # Long components, and those that touch the image border; single specks are print.
        keep = np.zeros(count, bool)
        keep[1:] = stats[1:, cv2.CC_STAT_WIDTH] > 150
        keep[np.unique(labels[0])] = True
        keep[0] = False
        found = cv2.dilate(keep[labels].astype(np.uint8), np.ones((9, 9), np.uint8))
        # What lies outside of a sliver is not the lid either.
        found = np.maximum.accumulate(found[::-1], axis=0)[::-1]
        _from_side(result, side)[:depth] |= found > 0
    return result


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
        depth = max(1, min(depth, int(min(margin_px) / 2)))
    hidden = _slivers(_lab(level, 2.0), color, depth) | ~seen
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
