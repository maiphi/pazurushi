"""Geometric side matching.

Every non-flat side becomes a curve in its side frame (x along the chord, centred on the chord's
midpoint; y outwards). Two sides can only be neighbours if one is a tab and the other a blank.
When they join, the blank's corners coincide with the tab's in reverse order, so the blank is
mapped into the tab's frame by ``(x, y) -> (-x, -y)`` (and its point order reversed).

The outlines of all pieces are slightly too large or too small (threshold, blur, frayed cardboard),
by about the same width all around. Between true neighbours this leaves a gap (negative: an
overlap) of constant width, much larger than the irregularities that tell right from wrong. The
pair is therefore aligned with robust point-to-line ICP for rotation, translation and gap. The
score combines:

* RMS distance between the curves apart from the gap, without the worst points (``trim``): fibres
  and dents spoil a few points of a true seam, a wrong shape is off along much of it;
* deviation of the gap from the typical one of the puzzle, which is measured on the pairs that
  are each other's best;
* corner RMS: distance between the tab's corners and the blank's corners after alignment. ICP
  can slide a wrong blank along the chord until the curves fit fairly well; the corners then no
  longer coincide. The corners themselves are only known to a few px, hence the small weight.

If the die pattern repeats (twins.py), every seam was cut and scanned several times. The outlines
are then averaged over the twins, and corresponding sides get the same matches.

Additional filters:

* Topology: a side next to a flat side lies on the puzzle border; its neighbour must also lie on
  the border, with the flat side on the opposite end (because of the reversed traversal).
* Coarse alignment: with few points and for all blanks of a tab at once, in two passes (very few
  points and iterations for all pairs, more for the best of them); only the best pairs of every
  side are aligned exactly.
* Features: a compact shape descriptor (chord length, depth, widths and centres at several
  heights of the tab-like profile) for a cheap pre-selection in large puzzles.
"""

import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import MISSING, dataclass, fields, replace

import numpy as np
from scipy.spatial import cKDTree

from pazurushi import images, store
from pazurushi import sides as sides_mod
from pazurushi.puzzle import Puzzle
from pazurushi.segment import PIECES_FILE, Piece
from pazurushi.sides import SIDES_FILE, PieceSides

MATCHES_FILE = "matches.json"
FORMAT_VERSION = 3  # 3: one list per field

# Border position of a side: flat neighbour before it, after it, or none.
BORDER_NONE, BORDER_PREV, BORDER_NEXT = 0, -1, 1
# Below this number of pairs, starting worker processes does not pay off.
PARALLEL_MIN_PAIRS = 5000
FEATURE_LEVELS = (0.2, 0.4, 0.6, 0.8)
# Coarse score of pairs that cannot be aligned: worse than any other, but finite.
FAILED = 1e6


@dataclass(frozen=True)
class MatchParams:
    # Resampling step of side curves (px).
    step_px: float = 0.5
    icp_iterations: int = 30
    # Stop ICP when the update is smaller than this (rotation in rad, translation in px).
    icp_tolerance: float = 2e-4
    icp_tolerance_px: float = 1e-2
    # Candidates kept per side. Long, because ragged cuts hide the true neighbour among many similar
    # ones: of the seams of an 18000 piece puzzle, 20 list two thirds, 60 about 85 %.
    keep: int = 60
    # Pre-selection by feature distance (0 = disabled; evaluate all compatible pairs).
    prefilter: int = 0
    # Correspondences within this distance of the target curve's ends are ignored by ICP (px).
    end_trim_px: float = 3.0
    # Coarse pass: every compatible pair is aligned with ``coarse_points`` points of the blank;
    # only pairs among the ``refine`` best of their tab or blank are aligned with all points
    # (0: all pairs). Should exceed ``keep``, as the coarse order differs from the final one.
    refine: int = 100
    coarse_points: int = 40
    coarse_iterations: int = 8
    # First pass over all pairs: only pairs among the ``preselect`` best of their tab or blank get
    # to the coarse pass. In a 4560 piece benchmark the best 60 of the coarse pass were among the
    # best 130 of this one.
    preselect: int = 240
    first_points: int = 20
    first_iterations: int = 3
    # score = hypot(curve RMS, gap_weight * (gap - typical gap)) + corner_weight * corner RMS
    corner_weight: float = 0.1
    gap_weight: float = 0.3
    # Share of the points that counts for the curve RMS, the closest first.
    trim: float = 0.9
    # Tabs from which the typical gap is estimated before the coarse passes.
    gap_samples: int = 200


@dataclass
class SideCurve:
    piece: str
    index: int
    kind: str
    length: float
    border: int
    # Curve in the side frame (centred chord, y outwards), uniformly resampled.
    points: np.ndarray
    # Shape descriptor of the tab-like profile (blanks are mirrored), see features().
    features: np.ndarray

    @property
    def key(self) -> str:
        return f"{self.piece}/{self.index}"


@dataclass
class Match:
    tab: str  # side key of the tab
    blank: str  # side key of the blank
    score: float  # lower is better, see MatchParams.corner_weight
    rms: float  # trimmed RMS distance between the curves after alignment, apart from the gap (px)
    corner_rms: float  # RMS distance between corresponding corners after alignment (px)
    max_dist: float  # maximum distance after alignment, apart from the gap (px)
    length_diff: float  # chord length difference (px)
    angle_deg: float  # rotation applied by ICP
    shift: tuple[float, float]  # translation applied by ICP (px)
    gap: float = 0.0  # width of the gap between the curves, negative if they overlap (px)


# --- side curves -----------------------------------------------------------------------------


def resample_open(points: np.ndarray, step: float) -> np.ndarray:
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(int(round(s[-1] / step)) + 1, 2)
    t = np.linspace(0.0, s[-1], n)
    return np.column_stack([np.interp(t, s, points[:, 0]), np.interp(t, s, points[:, 1])])


def border_position(ps: PieceSides, i: int) -> int:
    if ps.sides[(i - 1) % 4].kind == sides_mod.FLAT:
        return BORDER_PREV
    if ps.sides[(i + 1) % 4].kind == sides_mod.FLAT:
        return BORDER_NEXT
    return BORDER_NONE


def features(points: np.ndarray, length: float, kind: str) -> np.ndarray:
    """Descriptor of the side shape as a tab seen from the tab's piece.

    Blanks are mirrored into their partner's frame first, so that a tab and its true blank get
    similar descriptors. Contains: chord length, depth, and the width and centre of the profile
    at several fractions of the depth.
    """
    p = points if kind == sides_mod.TAB else -points[::-1]
    y = p[:, 1]
    depth = float(y.max())
    out = [length, depth]
    for level in FEATURE_LEVELS:
        h = level * depth
        xs = _crossings(p, h)
        if len(xs) >= 2:
            out += [xs.max() - xs.min(), (xs.max() + xs.min()) / 2]
        else:
            out += [0.0, 0.0]
    return np.array(out)


def _crossings(p: np.ndarray, h: float) -> np.ndarray:
    y = p[:, 1] - h
    idx = np.flatnonzero(np.sign(y[:-1]) != np.sign(y[1:]))
    t = y[idx] / (y[idx] - y[idx + 1])
    return p[idx, 0] + t * (p[idx + 1, 0] - p[idx, 0])


def side_curves(
    pieces: list[Piece], all_sides: list[PieceSides], params: MatchParams
) -> list[SideCurve]:
    piece_by_id = {p.id: p for p in pieces}
    curves = []
    for ps in all_sides:
        contour = piece_by_id[ps.id].contour
        for i, side in enumerate(ps.sides):
            if side.kind == sides_mod.FLAT:
                continue
            a, b = ps.corners[i], ps.corners[(i + 1) % 4]
            frame = sides_mod.to_side_frame(
                sides_mod.side_points(contour, side.start, side.end), a, b
            )
            frame[:, 0] -= side.length / 2
            pts = resample_open(frame, params.step_px)
            curves.append(
                SideCurve(
                    piece=ps.id,
                    index=i,
                    kind=side.kind,
                    length=side.length,
                    border=border_position(ps, i),
                    points=pts,
                    features=features(pts, side.length, side.kind),
                )
            )
    return curves


def compatible(tab: SideCurve, blank: SideCurve) -> bool:
    return (
        tab.kind == sides_mod.TAB
        and blank.kind == sides_mod.BLANK
        and tab.piece != blank.piece
        and tab.border == -blank.border
    )


# --- alignment -------------------------------------------------------------------------------


def _normals(points: np.ndarray) -> np.ndarray:
    tangent = np.gradient(points, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    return np.column_stack([-tangent[:, 1], tangent[:, 0]])


def _point_to_line_step(
    src: np.ndarray, dst: np.ndarray, normals: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """One Gauss-Newton step of point-to-line ICP: rigid (R, t) and gap minimizing the distances
    of R @ src + t to the tangent lines of the target at dst, shifted by the gap.

    Point-to-point ICP stalls on curves with long straight parts (the shoulders): points can
    slide along them without changing their nearest-neighbour distance.
    """
    # Linearized rotation about the centroid for numerical conditioning.
    c = src.mean(axis=0)
    p = src - c
    a = np.column_stack(
        [p[:, 0] * normals[:, 1] - p[:, 1] * normals[:, 0], normals, -np.ones(len(p))]
    )
    b = np.einsum("ij,ij->i", dst - src, normals)
    aw = a * weights[:, None]
    # The small diagonal keeps degenerate cases solvable.
    x = np.linalg.solve(aw.T @ a + 1e-6 * np.eye(4), aw.T @ b)
    theta = float(x[0])
    r = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    t = c + x[1:3] - r @ c
    return r, t


def _robust_weights(residuals: np.ndarray) -> np.ndarray:
    """Huber weights: fibres and dents must not pull the alignment."""
    off = np.abs(residuals - np.median(residuals))
    limit = 1.5 * (1.4826 * np.median(off) + 0.05)
    return limit / np.maximum(off, limit)


def rate(rms, gap, corner_rms, typical_gap: float, params: MatchParams):
    """Score from the residuals (numbers or arrays), lower is better."""
    return (
        np.hypot(rms, params.gap_weight * (gap - typical_gap)) + params.corner_weight * corner_rms
    )


def match_pair(
    tab: SideCurve,
    blank: SideCurve,
    tab_tree: cKDTree,
    params: MatchParams,
    typical_gap: float = 0.0,
) -> Match:
    target = tab.points
    # Blank in the tab's frame. Every other point suffices; the tab keeps all of them.
    moved = -blank.points[::-1][::2]
    rot = np.eye(2)
    trans = np.zeros(2)
    normals = _normals(target)
    # Correspondences on the ends of the target are ignored: where one curve extends beyond the
    # other, they would pull the alignment back along the chord.
    end = max(1, int(round(params.end_trim_px / params.step_px)))

    def distances() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        _, idx = tab_tree.query(moved)
        inner = (idx >= end) & (idx < len(target) - end)
        if inner.sum() < 4:
            inner[:] = True
        idx = idx[inner]
        return inner, idx, np.einsum("ij,ij->i", moved[inner] - target[idx], normals[idx])

    for n in range(params.icp_iterations):
        inner, idx, off = distances()
        # Outliers can only be told once the curves lie roughly on each other.
        weights = np.ones(len(off)) if n < 3 else _robust_weights(off)
        r, t = _point_to_line_step(moved[inner], target[idx], normals[idx], weights)
        moved = moved @ r.T + t
        rot = r @ rot
        trans = r @ trans + t
        if (
            n > 3
            and np.linalg.norm(t) < params.icp_tolerance_px
            and (abs(math.atan2(r[1, 0], r[0, 0])) < params.icp_tolerance)
        ):
            break
    _, _, off = distances()
    gap = float(np.median(off))
    rest = np.sort(np.abs(off - gap))
    rms = math.sqrt(np.mean(rest[: max(1, int(params.trim * len(rest)))] ** 2))
    # Corners in the same order as the tab's: the blank's frame is negated, which swaps its ends.
    tab_corners = np.array([[-tab.length / 2, 0.0], [tab.length / 2, 0.0]])
    blank_corners = np.array([[-blank.length / 2, 0.0], [blank.length / 2, 0.0]]) @ rot.T + trans
    corner_rms = math.sqrt(np.mean(np.sum((blank_corners - tab_corners) ** 2, axis=1)))
    return Match(
        tab=tab.key,
        blank=blank.key,
        score=float(rate(rms, gap, corner_rms, typical_gap, params)),
        rms=rms,
        corner_rms=corner_rms,
        max_dist=float(rest[-1]),
        length_diff=abs(tab.length - blank.length),
        angle_deg=math.degrees(math.atan2(rot[1, 0], rot[0, 0])),
        shift=(float(trans[0]), float(trans[1])),
        gap=gap,
    )


class NearestPoints:
    """Index of the nearest curve point, looked up in a raster around the curve. Many times faster
    than a k-d tree and off by at most half a cell along the curve, which hardly matters for the
    distance from the tangent."""

    CELL = 1.0
    PAD = 24.0

    def __init__(self, points: np.ndarray):
        low = points.min(axis=0) - self.PAD
        self.size = np.ceil((points.max(axis=0) + self.PAD - low) / self.CELL).astype(int) + 1
        x, y = (low[k] + self.CELL * np.arange(self.size[k]) for k in (0, 1))
        grid = np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)
        self.index = cKDTree(points).query(grid)[1].reshape(self.size[::-1])
        self.low = low.astype(np.float32)

    def __call__(self, points: np.ndarray) -> np.ndarray:
        at = ((points - self.low) / self.CELL + 0.5).astype(np.int32)
        x = np.clip(at[..., 0], 0, self.size[0] - 1)
        y = np.clip(at[..., 1], 0, self.size[1] - 1)
        return self.index[y, x]


class CoarseBlanks:
    """Curves of all blanks in the tab's frame, thinned to the same number of points."""

    def __init__(self, blanks: list[SideCurve], count: int):
        self.points = np.stack(
            [
                -b.points[::-1][np.linspace(0, len(b.points) - 1, count).round().astype(int)]
                for b in blanks
            ]
        ).astype(np.float32)
        self.half = np.array([b.length / 2 for b in blanks], np.float32)


class CoarseTab:
    """Approximate ``Match.score`` of a tab with many blanks: the ICP of ``match_pair`` for all
    blanks at once, with a fixed number of iterations, few points per blank and only the
    distances from the blank to the tab."""

    def __init__(self, tab: SideCurve, params: MatchParams):
        self.params = params
        self.half = tab.length / 2
        self.target = tab.points.astype(np.float32)
        self.normals = _normals(tab.points).astype(np.float32)
        self.nearest = NearestPoints(tab.points)

    def scores(
        self, blanks: CoarseBlanks, chosen: np.ndarray, iterations: int, typical_gap: float
    ) -> np.ndarray:
        target, normals = self.target, self.normals
        end = max(1, int(round(self.params.end_trim_px / self.params.step_px)))
        moved = blanks.points[chosen]
        corners = np.zeros((len(moved), 2, 2), np.float32)
        corners[:, 1, 0] = blanks.half[chosen]
        corners[:, 0, 0] = -corners[:, 1, 0]

        def distances() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            idx = self.nearest(moved)
            inner = ((idx >= end) & (idx < len(target) - end)).astype(np.float32)
            nx, ny = normals[idx, 0], normals[idx, 1]
            step = target[idx] - moved
            return inner, nx, ny, step[..., 0] * nx + step[..., 1] * ny

        for _ in range(iterations):
            inner, nx, ny, b = distances()
            c = moved.mean(axis=1, keepdims=True)
            p = moved - c
            a = np.stack([p[..., 0] * ny - p[..., 1] * nx, nx, ny, -np.ones_like(nx)], -1)
            aw = a * inner[..., None]
            # The small diagonal keeps degenerate cases solvable.
            lhs = (aw.transpose(0, 2, 1) @ a).astype(float) + 1e-6 * np.eye(4)
            rhs = (aw * b[..., None]).sum(axis=1).astype(float)
            x = np.linalg.solve(lhs, rhs[..., None])[..., 0].astype(np.float32)
            cos, sin = np.cos(x[:, 0]), np.sin(x[:, 0])
            # Transposed rotation, for points as rows.
            rot_t = np.stack([np.stack([cos, sin], -1), np.stack([-sin, cos], -1)], 1)
            shift = c + x[:, None, 1:3]
            moved = p @ rot_t + shift
            corners = (corners - c) @ rot_t + shift
        inner, _, _, b = distances()
        count = np.maximum(inner.sum(axis=1), 1e-6)
        gap = -(b * inner).sum(axis=1) / count
        rms = np.sqrt(((b + gap[:, None]) ** 2 * inner).sum(axis=1) / count)
        tab_corners = np.array([[-self.half, 0.0], [self.half, 0.0]], np.float32)
        corner_rms = np.sqrt(np.mean(np.sum((corners - tab_corners) ** 2, axis=2), axis=1))
        score = rate(rms, gap, corner_rms, typical_gap, self.params)
        # Hardly any point next to the tab: no fit.
        return np.where(count < inner.shape[1] / 2, FAILED, score)


def _best_pairs(scores: np.ndarray, keep: int, rows_only: bool = False) -> np.ndarray:
    """Mask of the finite entries among the ``keep`` lowest of their row or, unless ``rows_only``,
    their column."""
    mask = np.zeros(scores.shape, bool)
    # In slices: argpartition needs twice the memory of the scores.
    for values, marks in ((scores, mask), (scores.T, mask.T))[: 1 if rows_only else 2]:
        k = min(keep, values.shape[1])
        for start in range(0, len(values), 256):
            part = values[start : start + 256]
            best = np.argpartition(part, k - 1, axis=1)[:, :k]
            rows = np.arange(len(part))[:, None]
            marks[start + rows, best] = True
    return mask & np.isfinite(scores)


class _Shared:
    """All curves, once per worker process instead of with every job."""

    def __init__(self, tabs: list[SideCurve], blanks: list[SideCurve], params: MatchParams):
        self.tabs, self.blanks, self.params = tabs, blanks, params
        self.first = CoarseBlanks(blanks, params.first_points)
        self.coarse = CoarseBlanks(blanks, params.coarse_points)


_shared: _Shared | None = None


def _share(tabs: list[SideCurve], blanks: list[SideCurve], params: MatchParams) -> None:
    global _shared
    _shared = _Shared(tabs, blanks, params)


def _coarse_row(job: tuple[int, np.ndarray, bool, float]) -> np.ndarray:
    """Scores of a tab with the chosen blanks, from the first or the second coarse pass."""
    t, chosen, first, gap = job
    p = _shared.params
    tab = CoarseTab(_shared.tabs[t], p)
    if first:
        return tab.scores(_shared.first, chosen, p.first_iterations, gap)
    return tab.scores(_shared.coarse, chosen, p.coarse_iterations, gap)


def _match_tab(job: tuple[int, np.ndarray, float]) -> list[Match]:
    t, chosen, gap = job
    tab = _shared.tabs[t]
    tree = cKDTree(tab.points)
    return [match_pair(tab, _shared.blanks[b], tree, _shared.params, gap) for b in chosen]


def _estimate_gap(job: tuple[int, np.ndarray]) -> float | None:
    """Gap of the blank that fits a tab best whatever its gap."""
    t, chosen = job
    if len(chosen) == 0:
        return None
    params = replace(_shared.params, gap_weight=0.0)
    tab = _shared.tabs[t]
    scores = CoarseTab(tab, params).scores(_shared.coarse, chosen, params.coarse_iterations, 0.0)
    best = chosen[np.argsort(scores)[:5]]
    tree = cKDTree(tab.points)
    matches = [match_pair(tab, _shared.blanks[b], tree, params) for b in best]
    return min(matches, key=lambda m: m.score).gap


def typical_gap(matches: list[Match]) -> float:
    """Median gap of the pairs that are each other's best; sorted input, best first."""
    best: dict[str, Match] = {}
    for m in matches:
        best.setdefault(m.tab, m)
        best.setdefault(m.blank, m)
    return float(np.median([m.gap for m in matches if best[m.tab] is m and best[m.blank] is m]))


def _compatible_blanks(tabs: list[SideCurve], blanks: list[SideCurve]) -> list[np.ndarray]:
    """Indices of the compatible blanks per tab (``compatible`` for all pairs)."""
    border = np.array([b.border for b in blanks])
    pieces: dict[str, list[int]] = {}
    for i, b in enumerate(blanks):
        pieces.setdefault(b.piece, []).append(i)
    by_border = {v: np.flatnonzero(border == v) for v in (BORDER_NONE, BORDER_PREV, BORDER_NEXT)}
    return [np.setdiff1d(by_border[-t.border], pieces.get(t.piece, [])) for t in tabs]


def _for_all_twins(
    matches: list[Match], curves: list[SideCurve], classes: dict[str, str]
) -> list[Match]:
    """The matches between the first pieces of every class, for all pairs of their twins."""
    members: dict[str, list[SideCurve]] = {}
    for c in curves:
        members.setdefault(classes.get(c.key, c.key), []).append(c)
    return [
        replace(m, tab=t.key, blank=b.key)
        for m in matches
        for t in members[m.tab]
        for b in members[m.blank]
        if t.piece != b.piece
    ]


def match_all(
    curves: list[SideCurve],
    params: MatchParams,
    classes: dict[str, str] | None = None,
    for_tabs: bool = False,
) -> list[Match]:
    """Compatible tab/blank pairs, best first: those preselected by the coarse passes, or by the
    features (``params.prefilter``), or all of them (``params.refine`` = 0). ``classes``: a common
    name for the corresponding sides of twins, by side key (Twins.classes). Their curves should be
    averaged (twins.average); only one of them is matched, and all of them get the result.
    ``for_tabs``: partners are wanted for the tabs only, which may be a few of many."""
    classes = classes or {}
    first = [c for c in curves if classes.get(c.key, c.key) == c.key]
    tabs = [c for c in first if c.kind == sides_mod.TAB]
    blanks = [c for c in first if c.kind == sides_mod.BLANK]
    if not tabs or not blanks:
        return []
    if 0 < params.refine < params.keep:
        raise ValueError(f"refine ({params.refine}) must not be less than keep ({params.keep})")
    if params.refine > 0 and params.preselect < params.refine:
        raise ValueError(
            f"preselect ({params.preselect}) must not be less than refine ({params.refine})"
        )
    candidates = _compatible_blanks(tabs, blanks)
    if params.prefilter > 0:
        tree = cKDTree(np.array([b.features for b in blanks]))
        k = min(params.prefilter, len(blanks))
        candidates = [
            np.intersect1d(c, tree.query(t.features, k=k)[1])
            for t, c in zip(tabs, candidates, strict=True)
        ]

    workers = max(1, (os.cpu_count() or 1) - 2)
    parallel = workers > 1 and sum(map(len, candidates)) >= PARALLEL_MIN_PAIRS
    size = max(len(tabs), len(blanks))
    shared = (tabs, blanks, params)
    if not parallel:
        _share(*shared)
    with (
        # Not forked: OpenCV's threads may be running already.
        ProcessPoolExecutor(workers, multiprocessing.get_context("spawn"), _share, shared)
        if parallel
        else nullcontext()
    ) as pool:

        def run(function, jobs: list):
            return map(function, jobs) if pool is None else pool.map(function, jobs, chunksize=8)

        def best(chosen: list[np.ndarray], first: bool, keep: int) -> list[np.ndarray]:
            jobs = [(t, c, first, gap) for t, c in enumerate(chosen) if len(c)]
            scores = np.full((len(tabs), len(blanks)), np.inf, np.float32)
            for (t, c, _, _), row in zip(jobs, run(_coarse_row, jobs), strict=True):
                scores[t, c] = row
            return [np.flatnonzero(row) for row in _best_pairs(scores, keep, for_tabs)]

        # Spread over all tabs: pieces of a tray may have the same defects.
        sample = np.unique(np.linspace(0, len(tabs) - 1, min(len(tabs), params.gap_samples)))
        gaps = run(_estimate_gap, [(int(t), candidates[int(t)]) for t in sample])
        gaps = [g for g in gaps if g is not None]
        gap = float(np.median(gaps)) if gaps else 0.0
        if params.prefilter <= 0 and 0 < params.refine < size:
            if params.preselect < size:
                candidates = best(candidates, True, params.preselect)
            candidates = best(candidates, False, params.refine)
        matches = [
            m
            for part in run(_match_tab, [(t, c, gap) for t, c in enumerate(candidates)])
            for m in part
        ]
    if matches:
        matches.sort(key=lambda m: m.score)
        gap = typical_gap(matches)
        for m in matches:
            m.score = float(rate(m.rms, m.gap, m.corner_rms, gap, params))
        matches.sort(key=lambda m: m.score)
    return _for_all_twins(matches, curves, classes) if classes else matches


class Closeness:
    """How closely any two sides fit, stored as candidates or not: the residual of their outlines
    in multiples of what is usual for true neighbours. Every pair is aligned once."""

    def __init__(
        self, pieces: list[Piece], all_sides: list[PieceSides], usual: list[tuple[str, str]]
    ):
        """``usual``: seams (tab key, blank key) of which nearly all are true."""
        self._params = MatchParams()
        self._curves = {c.key: c for c in side_curves(pieces, all_sides, self._params)}
        self._residuals: dict[tuple[str, str], float] = {}
        self.usual = max(float(np.median([self._residual(*s) for s in usual])), 1e-6)

    def _residual(self, tab: str, blank: str) -> float:
        if (tab, blank) not in self._residuals:
            a, b = self._curves[tab], self._curves[blank]
            m = match_pair(a, b, cKDTree(a.points), self._params)
            self._residuals[tab, blank] = m.rms
        return self._residuals[tab, blank]

    def __call__(self, tab: str, blank: str) -> float:
        return self._residual(tab, blank) / self.usual


def ranked(matches: list[Match]) -> dict[str, list[Match]]:
    """Candidates per side key (tabs and blanks), best first."""
    out: dict[str, list[Match]] = {}
    for m in matches:  # already sorted
        out.setdefault(m.tab, []).append(m)
        out.setdefault(m.blank, []).append(m)
    return out


def other(m: Match, key: str) -> str:
    return m.blank if key == m.tab else m.tab


# --- evaluation ------------------------------------------------------------------------------


@dataclass
class Evaluation:
    sides: int  # sides with a known partner
    ranks: dict[str, int | None]  # 1-based rank of the true partner per side (None: not found)
    mutual_best: int  # true pairs that are each other's best candidate
    false_mutual_best: int  # wrong pairs that are each other's best candidate
    pairs: int
    true_scores: list[float]
    best_false_scores: list[float]  # per side: best wrong candidate

    def top(self, k: int) -> float:
        hits = sum(1 for r in self.ranks.values() if r is not None and r <= k)
        return hits / self.sides if self.sides else 0.0


def evaluate(matches: list[Match], pairs: list[tuple[str, int, str, int]]) -> Evaluation:
    truth: dict[str, str] = {}
    for a, i, b, j in pairs:
        truth[f"{a}/{i}"] = f"{b}/{j}"
        truth[f"{b}/{j}"] = f"{a}/{i}"
    per_side = ranked(matches)
    ranks: dict[str, int | None] = {}
    true_scores = []
    best_false = []
    for key, partner in truth.items():
        cands = per_side.get(key, [])
        rank = next((n for n, m in enumerate(cands, 1) if other(m, key) == partner), None)
        ranks[key] = rank
        if rank is not None and key < partner:
            true_scores.append(cands[rank - 1].score)
        wrong = [m for m in cands if other(m, key) != partner]
        if wrong:
            best_false.append(wrong[0].score)

    best = {key: other(c[0], key) for key, c in per_side.items() if c}
    mutual = {(k, v) for k, v in best.items() if best.get(v) == k and k < v}
    true_set = {(k, v) for k, v in truth.items() if k < v}
    return Evaluation(
        sides=len(truth),
        ranks=ranks,
        mutual_best=len(mutual & true_set),
        false_mutual_best=len(mutual - true_set),
        pairs=len(true_set),
        true_scores=true_scores,
        best_false_scores=best_false,
    )


def feature_recall(curves: list[SideCurve], pairs, k: int) -> float:
    """Fraction of true pairs whose blank is among the k nearest blanks (feature space) of the
    tab; measures whether the feature pre-selection is safe."""
    blanks = [c for c in curves if c.kind == sides_mod.BLANK]
    by_key = {c.key: c for c in curves}
    tree = cKDTree(np.array([b.features for b in blanks]))
    k = min(k, len(blanks))
    hits = total = 0
    for a, i, b, j in pairs:
        ka, kb = f"{a}/{i}", f"{b}/{j}"
        tab, blank = (ka, kb) if by_key[ka].kind == sides_mod.TAB else (kb, ka)
        _, idx = tree.query(by_key[tab].features, k=k)
        total += 1
        hits += blank in {blanks[n].key for n in np.atleast_1d(idx)}
    return hits / total if total else 0.0


# --- persistence -----------------------------------------------------------------------------


def to_columns(items: list, cls: type) -> dict[str, list]:
    """One list per field, numbers rounded: large puzzles have millions of pairs."""

    def short(v):
        if isinstance(v, tuple):
            return [short(x) for x in v]
        return float(f"{v:.6g}") if isinstance(v, float) else v

    return {f.name: [short(getattr(x, f.name)) for x in items] for f in fields(cls)}


def from_columns(columns: dict[str, list], cls: type) -> list:
    # Fields added since then have defaults and come last.
    names = [f.name for f in fields(cls) if f.name in columns or f.default is MISSING]
    return [cls(*row) for row in zip(*(columns[n] for n in names), strict=True)]


def save(
    puzzle: Puzzle, matches: list[Match], keep: int, classes: dict[str, str] | None = None
) -> None:
    """Keeps the best ``keep`` candidates of every side; twins (``classes``) count as one."""
    classes = classes or {}
    kept = set()
    for key, cands in ranked(matches).items():
        shapes: set[str] = set()
        for m in cands:
            partner = other(m, key)
            shapes.add(classes.get(partner, partner))
            if len(shapes) > keep:
                break
            kept.add(id(m))
    chosen = [m for m in matches if id(m) in kept]
    made_from = store.inputs(
        puzzle, puzzle.pieces_dir / PIECES_FILE, puzzle.pieces_dir / SIDES_FILE
    )
    doc = {
        "version": FORMAT_VERSION,
        store.INPUTS: made_from,
        "matches": to_columns(chosen, Match),
    }
    store.write_json(puzzle.work_dir / MATCHES_FILE, doc)


def load(puzzle: Puzzle) -> list[Match]:
    path = puzzle.work_dir / MATCHES_FILE
    doc = store.read_json(path, "match", (FORMAT_VERSION,))
    store.check(puzzle, path, doc)
    columns = doc["matches"]
    columns["shift"] = [tuple(v) for v in columns["shift"]]
    return from_columns(columns, Match)


# --- debug output ----------------------------------------------------------------------------


def render_match(tab: SideCurve, blank: SideCurve, m: Match, scale: float = 4.0, title: str = ""):
    """Tab (red) and aligned blank (cyan) curves with their corners, magnified."""
    import cv2

    rot = np.array(
        [
            [math.cos(math.radians(m.angle_deg)), -math.sin(math.radians(m.angle_deg))],
            [math.sin(math.radians(m.angle_deg)), math.cos(math.radians(m.angle_deg))],
        ]
    )
    blank_pts = (-blank.points[::-1]) @ rot.T + np.array(m.shift)
    blank_corners = np.array([[-blank.length / 2, 0.0], [blank.length / 2, 0.0]]) @ rot.T + m.shift
    tab_corners = np.array([[-tab.length / 2, 0.0], [tab.length / 2, 0.0]])
    allp = np.vstack([tab.points, blank_pts])
    lo, hi = allp.min(axis=0) - 6, allp.max(axis=0) + 6
    w, h = ((hi - lo) * scale).astype(int)
    img = np.zeros((h + 40, w, 3), np.uint8)

    def px(p: np.ndarray) -> np.ndarray:
        # y outwards is drawn upwards
        q = np.column_stack([(p[:, 0] - lo[0]) * scale, (hi[1] - p[:, 1]) * scale + 40])
        return np.round(q * 16).astype(np.int32)

    cv2.polylines(img, [px(tab.points)], False, (60, 60, 255), 1, cv2.LINE_AA, 4)
    cv2.polylines(img, [px(blank_pts)], False, (255, 220, 0), 1, cv2.LINE_AA, 4)
    for corners, color in ((tab_corners, (60, 60, 255)), (blank_corners, (255, 220, 0))):
        for c in px(corners):
            cv2.circle(img, (int(c[0] / 16), int(c[1] / 16)), 4, color, 1, cv2.LINE_AA)
    text = (
        f"{title} {m.tab} + {m.blank}  score {m.score:.2f} "
        f"rms {m.rms:.2f} corner {m.corner_rms:.2f}"
    )
    cv2.putText(img, text, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return img


def write_side_report(
    puzzle: Puzzle,
    curves: list[SideCurve],
    matches: list[Match],
    key: str,
    truth: dict[str, str] | None = None,
    top: int = 3,
):
    """Image with the best candidates of one side (and its true partner, if known)."""
    import cv2

    by_key = {c.key: c for c in curves}
    cands = ranked(matches).get(key, [])
    rows = []
    for n, m in enumerate(cands[:top], 1):
        label = f"#{n}" + (" TRUE" if truth and truth.get(key) == other(m, key) else "")
        rows.append(render_match(by_key[m.tab], by_key[m.blank], m, title=label))
    if truth and key in truth:
        for n, m in enumerate(cands, 1):
            if other(m, key) == truth[key] and n > top:
                rows.append(render_match(by_key[m.tab], by_key[m.blank], m, title=f"#{n} TRUE"))
    width = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 4, 0, width - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
    out = puzzle.work_dir / "debug"
    path = out / f"side_{key.replace('/', '_')}.png"
    images.write(path, np.vstack(rows))
    return path
