"""Stitching of overlapping scans (tiles) of the assembled puzzle into one mosaic.

Large assembled puzzles do not fit on the scanner and are scanned in overlapping tiles at the
same resolution, so tiles differ only by a rigid transform (rotation + translation):

1. SIFT features on the puzzle area of each tile. The scan background is masked out: dust or
   lid edges at the same scanner position in every tile would otherwise support the identity
   transform.
2. Every tile pair: ratio-test matches, RANSAC similarity, then a rigid least-squares fit to the
   inliers (scale is fixed by the scan resolution; a scale far from 1 rejects the link).
3. Global adjustment: rigid transforms of all tiles (tile 0 fixed) minimizing the distances of
   all inlier pairs of all links at once, so that errors do not accumulate around loops of
   tiles.
4. Compositing without blending: every mosaic pixel comes from the tile in which it lies
   farthest from the tile's border. Blending slightly misregistered tiles would blur seams
   and motif. Tiles aligned by block matching (see below) may be blended (``feather_px``).

Cardboard that does not lie flat on the glass is distorted differently in every scan. With
``warp_degree`` > 0, step 3 is followed by a smooth correction: one polynomial displacement per
tile, fitted to all links at once and damped, so that a tile stays as it is where no other tile
says otherwise. That is too stiff where cardboard curls up at its edges, and the matches there are
rejected as outliers. ``refine_rounds`` times, the offset between overlapping tiles is therefore
measured block by block, and a smooth displacement grid per tile is fitted to all blocks.

The mosaic has the orientation of tile 0; positions in it are what ``groundtruth`` reports.
"""

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.optimize import least_squares

from pazurushi.segment import background_level, max_channel

# Scans use a black background; its level is searched below this value.
DARK_LIMIT = 64


@dataclass(frozen=True)
class MosaicParams:
    max_features: int = 20000
    # Lowe's ratio test.
    ratio: float = 0.75
    ransac_px: float = 3.0
    # A tile pair is linked if at least this many matches agree.
    min_inliers: int = 30
    # Links with a similarity scale further from 1 are rejected (different dpi or wrong match).
    max_scale_error: float = 0.02
    # Puzzle area: brightest channel above the scan background + margin, eroded.
    foreground_margin: float = 20.0
    mask_erode_px: int = 8
    # Inlier pairs per link used in the global adjustment.
    adjust_points: int = 500
    # Degree of the polynomial displacement per tile, 0 = rigid tiles. ransac_px must then admit
    # the distortion.
    warp_degree: int = 0
    # Rounds of block matching after the polynomial fit (needs warp_degree > 0).
    refine_rounds: int = 0
    # Distance and half size of the blocks (px of the mosaic), and the least phase correlation
    # response and contrast (standard deviation) of a block that counts.
    block_step: int = 100
    block_half: int = 96
    block_response: float = 0.2
    block_contrast: float = 12.0
    # Spacing of the displacement grid (px) and weight of its curvature against the blocks.
    grid_step: int = 200
    grid_stiffness: float = 0.3
    # Weight of the squared displacement over the whole tile against the squared link residuals.
    warp_damping: float = 0.05
    # Choose the tile by the puzzle area (see _composite) or only by the distance to its border.
    use_foreground: bool = True
    # Width of the transition between tiles (px), 0 = hard seams. Only for tiles that fit to a
    # fraction of a pixel (refine_rounds); it hides differences in brightness.
    feather_px: float = 0.0
    # A link with a larger RMS after the adjustment gives a warning (px).
    warn_rms: float = 1.5


@dataclass
class Link:
    i: int
    j: int
    inliers: int
    # RMS distance of the inlier pairs after the global adjustment (px).
    rms: float
    # Inlier positions in tile i and tile j.
    points_i: np.ndarray
    points_j: np.ndarray


@dataclass
class Mosaic:
    image: np.ndarray
    # Per tile: 2x3 affine (rigid) mapping tile pixel coordinates to mosaic coordinates.
    transforms: list[np.ndarray]
    links: list[Link]
    warnings: list[str]
    # Mosaic pixels that lie in at least one tile (255), else 0.
    covered: np.ndarray | None = None
    # Offsets (px) between overlapping tiles that remain after ``refine_rounds``, per block.
    offsets: np.ndarray | None = None


@dataclass(frozen=True)
class Warp:
    """Smooth displacement of a tile, in mosaic pixels as a function of the tile position."""

    size: tuple[int, int]  # tile width, height
    degree: int
    coefficients: np.ndarray  # terms x 2

    def __call__(self, points: np.ndarray) -> np.ndarray:
        inside = np.clip(points, 0, self.size)
        return _terms(inside, self.size, self.degree) @ self.coefficients


@dataclass(frozen=True)
class GridWarp:
    """Displacement of a tile, interpolated linearly between the nodes of a grid."""

    size: tuple[int, int]  # tile width, height
    values: np.ndarray  # rows x columns x 2

    def weights(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The four nodes around each point (indices into the flattened grid) and their weights."""
        rows, cols = self.values.shape[:2]
        x = np.clip(points[:, 0] / self.size[0], 0, 1) * (cols - 1)
        y = np.clip(points[:, 1] / self.size[1], 0, 1) * (rows - 1)
        c = np.minimum(x.astype(int), cols - 2)
        r = np.minimum(y.astype(int), rows - 2)
        fx, fy = x - c, y - r
        first = r * cols + c
        nodes = np.stack([first, first + 1, first + cols, first + cols + 1], 1)
        return nodes, np.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy], 1)

    def __call__(self, points: np.ndarray) -> np.ndarray:
        nodes, weights = self.weights(points)
        return (self.values.reshape(-1, 2)[nodes] * weights[..., None]).sum(axis=1)

    @staticmethod
    def of(warp: Warp, step: int) -> "GridWarp":
        cols, rows = (max(2, round(extent / step) + 1) for extent in warp.size)
        x, y = np.meshgrid(np.linspace(0, warp.size[0], cols), np.linspace(0, warp.size[1], rows))
        values = warp(np.stack([x.ravel(), y.ravel()], 1))
        return GridWarp(warp.size, values.reshape(rows, cols, 2))


def _terms(points: np.ndarray, size: tuple[int, int], degree: int) -> np.ndarray:
    half = np.array(size, float) / 2
    u = (points - half) / half
    return np.stack(
        [u[:, 0] ** a * u[:, 1] ** b for a in range(degree + 1) for b in range(degree + 1 - a)], 1
    )


def rigid(angle: float, tx: float, ty: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, tx], [s, c, ty]])


def apply(m: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ m[:, :2].T + m[:, 2]


def fit_rigid(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares rigid transform (Kabsch, 2D) mapping src onto dst."""
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    h = (src - cs).T @ (dst - cd)
    angle = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
    m = rigid(angle, 0.0, 0.0)
    m[:, 2] = cd - m[:, :2] @ cs
    return m


def foreground_mask(img: np.ndarray, params: MosaicParams) -> np.ndarray:
    """Puzzle area of a tile: largest bright component with holes filled.

    The background level is the most frequent value among dark pixels: a tile may be almost
    entirely covered by the puzzle, whose most frequent value can be anything. Dark motif parts
    (text, outlines) inside the puzzle become holes and are filled.
    """
    v = max_channel(img)
    dark = v[v < DARK_LIMIT]
    background = background_level(dark) if dark.size else 0.0
    bright = (v > background + params.foreground_margin).astype(np.uint8)
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(bright)
    if contours:
        cv2.drawContours(mask, [max(contours, key=cv2.contourArea)], -1, 255, cv2.FILLED)
    if params.mask_erode_px > 0:
        k = 2 * params.mask_erode_px + 1
        mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return mask


def _features(img: np.ndarray, params: MosaicParams):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    sift = cv2.SIFT_create(nfeatures=params.max_features)
    keypoints, descriptors = sift.detectAndCompute(gray, foreground_mask(img, params))
    points = np.array([k.pt for k in keypoints], np.float64).reshape(-1, 2)
    return points, descriptors


def match_tiles(
    a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray], params: MosaicParams
) -> tuple[np.ndarray, np.ndarray] | None:
    """Inlier point pairs (in a, in b) of a consistent rigid transform, or None."""
    pa, da = a
    pb, db = b
    if da is None or db is None or len(pa) < 2 or len(pb) < 2:
        return None
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(db, da, k=2)
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < params.ratio * m[1].distance]
    if len(good) < params.min_inliers:
        return None
    src = pb[[m.queryIdx for m in good]]
    dst = pa[[m.trainIdx for m in good]]
    sim, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=params.ransac_px, maxIters=5000
    )
    if sim is None:
        return None
    scale = math.hypot(sim[0, 0], sim[1, 0])
    inl = inliers.ravel().astype(bool)
    if abs(scale - 1.0) > params.max_scale_error or inl.sum() < params.min_inliers:
        return None
    # Rigid refit; drop matches that only fitted thanks to the scale freedom.
    src, dst = src[inl], dst[inl]
    m = fit_rigid(src, dst)
    ok = np.linalg.norm(apply(m, src) - dst, axis=1) < params.ransac_px
    if ok.sum() < params.min_inliers:
        return None
    return dst[ok], src[ok]


def _spanning_transforms(n: int, links: list[Link]) -> list[np.ndarray | None]:
    """Initial tile -> tile 0 transforms along a maximum spanning tree (by inlier count)."""
    transforms: list[np.ndarray | None] = [None] * n
    transforms[0] = rigid(0.0, 0.0, 0.0)
    while True:
        best = None
        for link in links:
            for known, new, pk, pn in (
                (link.i, link.j, link.points_i, link.points_j),
                (link.j, link.i, link.points_j, link.points_i),
            ):
                if (
                    transforms[known] is not None
                    and transforms[new] is None
                    and (best is None or link.inliers > best[0])
                ):
                    best = (link.inliers, known, new, pk, pn)
        if best is None:
            return transforms
        _, known, new, pk, pn = best
        transforms[new] = fit_rigid(pn, apply(transforms[known], pk))


def _adjust(
    transforms: list[np.ndarray], links: list[Link], params: MosaicParams
) -> list[np.ndarray]:
    """Joint refinement of all tile transforms except tile 0."""
    n = len(transforms)
    rng = np.random.default_rng(0)
    subsets = []
    for link in links:
        k = len(link.points_i)
        idx = rng.choice(k, min(k, params.adjust_points), replace=False)
        subsets.append((link.i, link.j, link.points_i[idx], link.points_j[idx]))

    def unpack(x: np.ndarray) -> list[np.ndarray]:
        out = [transforms[0]]
        for t in range(1, n):
            out.append(rigid(*x[3 * (t - 1) : 3 * t]))
        return out

    def residuals(x: np.ndarray) -> np.ndarray:
        ms = unpack(x)
        return np.concatenate(
            [(apply(ms[i], pi) - apply(ms[j], pj)).ravel() for i, j, pi, pj in subsets]
        )

    x0 = np.concatenate([[math.atan2(m[1, 0], m[0, 0]), m[0, 2], m[1, 2]] for m in transforms[1:]])
    if len(x0) == 0:
        return transforms
    result = least_squares(residuals, x0, loss="soft_l1", f_scale=1.0)
    return unpack(result.x)


def _fit_warps(
    transforms: list[np.ndarray],
    links: list[Link],
    sizes: list[tuple[int, int]],
    params: MosaicParams,
) -> list[Warp]:
    """One displacement per tile such that linked points coincide (robust linear least squares)."""
    degree = params.warp_degree
    grids = []
    for size in sizes:
        x, y = np.meshgrid(*(np.linspace(0, extent, 12) for extent in size))
        grids.append(_terms(np.stack([x.ravel(), y.ravel()], 1), size, degree))
    n, k = len(transforms), grids[0].shape[1]
    systems = []
    for link in links:
        i, j = link.i, link.j
        a = np.zeros((len(link.points_i), n * k))
        a[:, i * k : (i + 1) * k] = _terms(link.points_i, sizes[i], degree)
        a[:, j * k : (j + 1) * k] = -_terms(link.points_j, sizes[j], degree)
        gap = apply(transforms[j], link.points_j) - apply(transforms[i], link.points_i)
        systems.append((a, gap))
    damping = np.zeros((n * k, n * k))
    for t, grid in enumerate(grids):
        block = slice(t * k, (t + 1) * k)
        damping[block, block] = params.warp_damping * grid.T @ grid / len(grid)
    weights = [np.ones(len(gap)) for _, gap in systems]
    x = np.zeros((n * k, 2))
    for _ in range(8):
        lhs, rhs = damping.copy(), np.zeros((n * k, 2))
        for (a, gap), w in zip(systems, weights, strict=True):
            lhs += (a * w[:, None]).T @ a / len(a)
            rhs += (a * w[:, None]).T @ gap / len(a)
        x = np.linalg.solve(lhs, rhs)
        # Cauchy weights: wrong matches pass the wide RANSAC threshold.
        weights = [1 / (1 + (np.linalg.norm(a @ x - g, axis=1) / 1.5) ** 2) for a, g in systems]
    return [Warp(sizes[t], degree, x[t * k : (t + 1) * k]) for t in range(n)]


def _tile_positions(m: np.ndarray, warp: "Warp | GridWarp", target: np.ndarray) -> np.ndarray:
    """Tile positions that show the mosaic positions ``target``."""
    inverse = cv2.invertAffineTransform(m)
    p = apply(inverse, target)
    for _ in range(4):
        p = apply(inverse, target - warp(p))
    return p


def _inverse_maps(m: np.ndarray, warp: "Warp | GridWarp", size: tuple[int, int]) -> tuple:
    """Maps for cv2.remap: the tile position of every mosaic pixel. Calculated on a coarse grid
    and interpolated, the displacement is smooth."""
    step = 16
    gx, gy = np.meshgrid(np.arange(0, size[0] + step, step), np.arange(0, size[1] + step, step))
    p = _tile_positions(m, warp, np.stack([gx.ravel(), gy.ravel()], 1).astype(float))
    up = np.array([[step, 0, 0], [0, step, 0]], float)
    return tuple(
        cv2.warpAffine(p[:, c].reshape(gx.shape).astype(np.float32), up, size) for c in (0, 1)
    )


def _mosaic_frame(
    tiles: list[np.ndarray], transforms: list[np.ndarray]
) -> tuple[tuple[int, int], list[np.ndarray]]:
    """Size (width, height) of the mosaic and the transforms into it."""
    corners = []
    for tile, m in zip(tiles, transforms, strict=True):
        h, w = tile.shape[:2]
        corners.append(apply(m, np.array([[0, 0], [w, 0], [w, h], [0, h]], float)))
    allc = np.vstack(corners)
    lo = np.floor(allc.min(axis=0))
    hi = np.ceil(allc.max(axis=0))
    shifted = [np.column_stack([m[:, :2], m[:, 2] - lo]) for m in transforms]
    return (int(hi[0] - lo[0]), int(hi[1] - lo[1])), shifted


@dataclass
class _Blocks:
    """Offsets of tile j against tile i, measured at mosaic positions."""

    i: int
    j: int
    points: np.ndarray
    offsets: np.ndarray
    response: np.ndarray


def _match_blocks(
    tiles: list[np.ndarray],
    transforms: list[np.ndarray],
    warps: list["GridWarp"],
    size: tuple[int, int],
    params: MosaicParams,
) -> list[_Blocks]:
    """Phase correlation of all overlapping tiles on a grid of blocks."""
    half = params.block_half
    window = cv2.createHanningWindow((2 * half, 2 * half), cv2.CV_32F)
    images, inside = [], []
    for tile, m, warp in zip(tiles, transforms, warps, strict=True):
        maps = _inverse_maps(m, warp, size)
        images.append(cv2.remap(tile, *maps, cv2.INTER_LINEAR).astype(np.float32))
        full = np.full(tile.shape[:2], 255, np.uint8)
        inside.append(cv2.remap(full, *maps, cv2.INTER_NEAREST) > 0)
    ys = range(half, size[1] - half, params.block_step)
    xs = range(half, size[0] - half, params.block_step)
    out = []
    for i in range(len(tiles)):
        for j in range(i + 1, len(tiles)):
            both = inside[i] & inside[j]
            found = []
            for y in ys:
                for x in xs:
                    at = np.s_[y - half : y + half, x - half : x + half]
                    if not both[at].all():
                        continue
                    a, b = images[i][at], images[j][at]
                    if min(a.std(), b.std()) < params.block_contrast:
                        continue
                    (dx, dy), response = cv2.phaseCorrelate(a, b, window)
                    if response >= params.block_response and max(abs(dx), abs(dy)) < half / 2:
                        found.append((x, y, dx, dy, response))
            if found:
                f = np.array(found)
                out.append(_Blocks(i, j, f[:, :2], f[:, 2:4], f[:, 4]))
    return out


def _curvature(rows: int, cols: int) -> np.ndarray:
    """Second differences of a grid along both axes, one equation per row."""
    index = np.arange(rows * cols).reshape(rows, cols)
    triples = np.concatenate(
        [
            np.stack([index[:-2], index[1:-1], index[2:]], -1).reshape(-1, 3),
            np.stack([index[:, :-2], index[:, 1:-1], index[:, 2:]], -1).reshape(-1, 3),
        ]
    )
    out = np.zeros((len(triples), rows * cols))
    out[np.arange(len(triples))[:, None], triples] = (1.0, -2.0, 1.0)
    return out


def _refine_warps(
    tiles: list[np.ndarray],
    transforms: list[np.ndarray],
    warps: list[Warp],
    params: MosaicParams,
) -> tuple[list["GridWarp"], np.ndarray]:
    """Displacement grids that bring the blocks of overlapping tiles together, and the offsets
    that remain."""
    size, transforms = _mosaic_frame(tiles, transforms)
    grids = [GridWarp.of(w, params.grid_step) for w in warps]
    gray = [cv2.cvtColor(t, cv2.COLOR_BGR2GRAY) if t.ndim == 3 else t for t in tiles]
    starts = np.cumsum([0] + [g.values.shape[0] * g.values.shape[1] for g in grids])
    # A little damping fixes what no block determines.
    regular = 1e-4 * np.eye(starts[-1])
    for g, start in zip(grids, starts, strict=False):
        bend = _curvature(*g.values.shape[:2])
        part = slice(start, start + bend.shape[1])
        regular[part, part] += params.grid_stiffness * bend.T @ bend
    for _ in range(params.refine_rounds):
        rows, gaps, weights = [], [], []
        for blocks in _match_blocks(gray, transforms, grids, size, params):
            a = np.zeros((len(blocks.points), starts[-1]))
            line = np.arange(len(a))[:, None]
            # What tile i shows at x, tile j shows at x + offset.
            for t, at, sign in (
                (blocks.i, blocks.points, 1.0),
                (blocks.j, blocks.points + blocks.offsets, -1.0),
            ):
                nodes, w = grids[t].weights(_tile_positions(transforms[t], grids[t], at))
                a[line, starts[t] + nodes] = sign * w
            rows.append(a)
            gaps.append(blocks.offsets)
            weights.append(blocks.response)
        if not rows:
            break
        a, gap, trust = np.vstack(rows), np.vstack(gaps), np.concatenate(weights)
        w = trust
        for _ in range(6):
            x = np.linalg.solve((a * w[:, None]).T @ a + regular, (a * w[:, None]).T @ gap)
            # Cauchy weights: repetitive print can match at the wrong place.
            w = trust / (1 + (np.linalg.norm(a @ x - gap, axis=1) / 2.0) ** 2)
        grids = [
            replace(
                g,
                values=g.values + x[start : start + g.values[..., 0].size].reshape(g.values.shape),
            )
            for g, start in zip(grids, starts, strict=False)
        ]
    remaining = [
        np.linalg.norm(b.offsets, axis=1)
        for b in _match_blocks(gray, transforms, grids, size, params)
    ]
    return grids, np.concatenate(remaining) if remaining else np.zeros(0)


def _composite(
    tiles: list[np.ndarray],
    transforms: list[np.ndarray],
    params: MosaicParams,
    warps: list[Warp] | list[GridWarp] | None = None,
) -> tuple:
    """Every mosaic pixel is taken from the tile where it lies deepest inside that tile's puzzle
    area, so that parts shown dark in one tile (pieces lifted off the glass at the scan border)
    are taken from another tile that shows them. Outside all puzzle areas the deepest tile wins."""
    size, shifted = _mosaic_frame(tiles, transforms)
    unshrunk = replace(params, mask_erode_px=0)
    image = np.zeros((size[1], size[0], 3), np.uint8)
    best = np.zeros((size[1], size[0]), np.float32)
    layers = []
    for t, (tile, m) in enumerate(zip(tiles, shifted, strict=True)):
        h, w = tile.shape[:2]
        inside = np.zeros((h + 2, w + 2), np.uint8)
        inside[1:-1, 1:-1] = 1
        dist = cv2.distanceTransform(inside, cv2.DIST_L2, 5)[1:-1, 1:-1]
        if params.use_foreground:
            mask = (foreground_mask(tile, unshrunk) > 0).astype(np.uint8)
            depth = cv2.distanceTransform(mask * inside[1:-1, 1:-1], cv2.DIST_L2, 5)
            # Tile distance only breaks ties outside the puzzle area (it is < 1 after scaling).
            weight = depth + dist / (dist.max() + 1.0)
        else:
            weight = dist
        if warps is None:
            wd = cv2.warpAffine(weight, m, size, flags=cv2.INTER_LINEAR)
            wi = cv2.warpAffine(tile, m, size, flags=cv2.INTER_LINEAR)
        else:
            maps = _inverse_maps(m, warps[t], size)
            wd = cv2.remap(weight, *maps, cv2.INTER_LINEAR)
            wi = cv2.remap(tile, *maps, cv2.INTER_CUBIC)
        if params.feather_px > 0:
            layers.append((wd, wi))
            best = np.maximum(best, wd)
            continue
        take = wd > best
        image[take] = wi[take]
        best[take] = wd[take]
    if layers:
        # Highest weight for the deepest tile, falling to 0 for tiles feather_px less deep and
        # towards the border of each tile.
        total = np.zeros(best.shape, np.float32)
        mixed = np.zeros(image.shape, np.float32)
        for wd, wi in layers:
            share = np.clip(1.0 - (best - wd) / params.feather_px, 0.0, 1.0) * wd
            total += share
            mixed += share[..., None] * wi
        image = np.round(mixed / np.maximum(total, 1e-6)[..., None]).clip(0, 255).astype(np.uint8)
    return image, shifted, (best > 0).astype(np.uint8) * 255


def stitch(tiles: list[np.ndarray], params: MosaicParams | None = None) -> Mosaic:
    params = params or MosaicParams()
    if len(tiles) == 1:
        return Mosaic(image=tiles[0], transforms=[rigid(0.0, 0.0, 0.0)], links=[], warnings=[])
    features = [_features(t, params) for t in tiles]
    links = []
    for i in range(len(tiles)):
        for j in range(i + 1, len(tiles)):
            pairs = match_tiles(features[i], features[j], params)
            if pairs is not None:
                links.append(Link(i, j, len(pairs[0]), math.nan, pairs[0], pairs[1]))
    initial = _spanning_transforms(len(tiles), links)
    missing = [k for k, m in enumerate(initial) if m is None]
    if missing:
        raise ValueError(f"tiles {missing} share no consistent overlap with tile 0")
    transforms = _adjust(initial, links, params)
    warps = None
    if params.warp_degree > 0:
        warps = _fit_warps(transforms, links, [t.shape[1::-1] for t in tiles], params)
    offsets = None
    if warps is not None and params.refine_rounds > 0:
        warps, offsets = _refine_warps(tiles, transforms, warps, params)
    warnings = []
    for link in links:
        d = apply(transforms[link.i], link.points_i) - apply(transforms[link.j], link.points_j)
        if warps is not None:
            d += warps[link.i](link.points_i) - warps[link.j](link.points_j)
        link.rms = float(np.sqrt(np.mean(np.sum(d**2, axis=1))))
        if link.rms > params.warn_rms:
            warnings.append(f"tiles {link.i}-{link.j}: residual {link.rms:.2f} px after adjustment")
    image, transforms, covered = _composite(tiles, transforms, params, warps)
    return Mosaic(image, transforms, links, warnings, covered, offsets)


def draw_tiles(mosaic: Mosaic, shapes: list[tuple[int, int]]) -> np.ndarray:
    """Mosaic with the outline and number of every tile."""
    img = mosaic.image.copy()
    colors = [(0, 255, 255), (255, 0, 255), (255, 255, 0), (0, 128, 255), (128, 255, 0)]
    for k, (m, (h, w)) in enumerate(zip(mosaic.transforms, shapes, strict=True)):
        c = apply(m, np.array([[0, 0], [w, 0], [w, h], [0, h]], float))
        color = colors[k % len(colors)]
        cv2.polylines(img, [np.round(c).astype(np.int32)], True, color, 2, cv2.LINE_AA)
        x, y = np.round(c[0] + 10).astype(int)
        cv2.putText(img, str(k), (x, y + 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)
    return img
