"""Phase 4: geometric side matching.

Every non-flat side becomes a curve in its side frame (x along the chord, centred on the chord's
midpoint; y outwards). Two sides can only be neighbours if one is a tab and the other a blank.
When they join, the blank's corners coincide with the tab's in reverse order, so the blank is
mapped into the tab's frame by ``(x, y) -> (-x, -y)`` (and its point order reversed).

The pair is then aligned with point-to-line ICP (rotation + translation). Two residuals are
combined:

* curve RMS: symmetric RMS distance between the two curves; true neighbours reach about the seam
  width (~0.5-1 px);
* corner RMS: distance between the tab's corners and the blank's corners after alignment. ICP
  can slide a wrong blank along the chord until the curves fit fairly well; the corners then no
  longer coincide. On 3x24_1 this is the stronger criterion of the two.

Additional filters:

* Topology: a side next to a flat side lies on the puzzle border; its neighbour must also lie on
  the border, with the flat side on the opposite end (because of the reversed traversal).
* Coarse alignment: with few points and for all blanks of a tab at once, in two passes (very few
  points and iterations for all pairs, more for the best of them); only the best pairs of every
  side are aligned exactly.
* Features: a compact shape descriptor (chord length, depth, widths and centres at several
  heights of the tab-like profile) for a cheap pre-selection in large puzzles.
"""

import json
import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from pazurushi import sides as sides_mod
from pazurushi.puzzle import Puzzle
from pazurushi.segment import Piece
from pazurushi.sides import PieceSides

MATCHES_FILE = "matches.json"
FORMAT_VERSION = 1

# Border position of a side: flat neighbour before it, after it, or none.
BORDER_NONE, BORDER_PREV, BORDER_NEXT = 0, -1, 1
# Below this number of pairs, starting worker processes does not pay off.
PARALLEL_MIN_PAIRS = 5000
FEATURE_LEVELS = (0.2, 0.4, 0.6, 0.8)


@dataclass(frozen=True)
class MatchParams:
    # Resampling step of side curves (px).
    step_px: float = 0.5
    icp_iterations: int = 30
    # Stop ICP when the update is smaller than this (px / rad).
    icp_tolerance: float = 1e-3
    # Candidates kept per side.
    keep: int = 20
    # Pre-selection by feature distance (0 = disabled; evaluate all compatible pairs).
    prefilter: int = 0
    # Correspondences within this distance of the target curve's ends are ignored by ICP (px).
    end_trim_px: float = 3.0
    # Coarse pass: every compatible pair is aligned with ``coarse_points`` points of the blank;
    # only pairs among the ``refine`` best of their tab or blank are aligned with all points
    # (0: all pairs). On the 1000 piece map 60 loses none of the 20 best per side, 40 a few.
    refine: int = 60
    coarse_points: int = 40
    coarse_iterations: int = 8
    # First pass over all pairs: only pairs among the ``preselect`` best of their tab or blank get
    # to the coarse pass. In a 4560 piece benchmark the best 60 of the coarse pass were among the
    # best 130 of this one.
    preselect: int = 240
    first_points: int = 20
    first_iterations: int = 3
    # score = curve RMS + corner_weight * corner RMS
    corner_weight: float = 0.5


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
    rms: float  # symmetric RMS distance between the curves after alignment (px)
    corner_rms: float  # RMS distance between corresponding corners after alignment (px)
    max_dist: float  # maximum distance after alignment (px)
    length_diff: float  # chord length difference (px)
    angle_deg: float  # rotation applied by ICP
    shift: tuple[float, float]  # translation applied by ICP (px)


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
    src: np.ndarray, dst: np.ndarray, normals: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """One Gauss-Newton step of point-to-line ICP: rigid (R, t) minimizing the distances of
    R @ src + t to the tangent lines of the target at dst.

    Point-to-point ICP stalls on curves with long straight parts (the shoulders): points can
    slide along them without changing their nearest-neighbour distance.
    """
    # Linearized rotation about the centroid for numerical conditioning.
    c = src.mean(axis=0)
    p = src - c
    a = np.column_stack([p[:, 0] * normals[:, 1] - p[:, 1] * normals[:, 0], normals])
    b = np.einsum("ij,ij->i", dst - src, normals)
    x, *_ = np.linalg.lstsq(a, b, rcond=None)
    theta = float(x[0])
    r = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    t = c + x[1:] - r @ c
    return r, t


def match_pair(tab: SideCurve, blank: SideCurve, tab_tree: cKDTree, params: MatchParams) -> Match:
    target = tab.points
    src = -blank.points[::-1]  # blank in the tab's frame
    rot = np.eye(2)
    trans = np.zeros(2)
    moved = src
    normals = _normals(target)
    # Correspondences on the ends of the target are ignored during the fit: where one curve
    # extends beyond the other, they would pull the alignment back along the chord.
    end = max(1, int(round(params.end_trim_px / params.step_px)))
    for _ in range(params.icp_iterations):
        _, idx = tab_tree.query(moved)
        inner = (idx >= end) & (idx < len(target) - end)
        if inner.sum() < 3:
            inner[:] = True
        r, t = _point_to_line_step(moved[inner], target[idx[inner]], normals[idx[inner]])
        moved = moved @ r.T + t
        rot = r @ rot
        trans = r @ trans + t
        if np.linalg.norm(t) < params.icp_tolerance and abs(math.atan2(r[1, 0], r[0, 0])) < (
            params.icp_tolerance
        ):
            break
    d_bt, _ = tab_tree.query(moved)
    d_tb, _ = cKDTree(moved).query(target)
    rms = math.sqrt((np.mean(d_bt**2) + np.mean(d_tb**2)) / 2)
    # Corners in the same order as the tab's: the blank's frame is negated, which swaps its ends.
    tab_corners = np.array([[-tab.length / 2, 0.0], [tab.length / 2, 0.0]])
    blank_corners = np.array([[-blank.length / 2, 0.0], [blank.length / 2, 0.0]]) @ rot.T + trans
    corner_rms = math.sqrt(np.mean(np.sum((blank_corners - tab_corners) ** 2, axis=1)))
    return Match(
        tab=tab.key,
        blank=blank.key,
        score=rms + params.corner_weight * corner_rms,
        rms=rms,
        corner_rms=corner_rms,
        max_dist=float(max(d_bt.max(), d_tb.max())),
        length_diff=abs(tab.length - blank.length),
        angle_deg=math.degrees(math.atan2(rot[1, 0], rot[0, 0])),
        shift=(float(trans[0]), float(trans[1])),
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

    def scores(self, blanks: CoarseBlanks, chosen: np.ndarray, iterations: int) -> np.ndarray:
        target, normals = self.target, self.normals
        end = max(1, int(round(self.params.end_trim_px / self.params.step_px)))
        moved = blanks.points[chosen]
        corners = np.zeros((len(moved), 2, 2), np.float32)
        corners[:, 1, 0] = blanks.half[chosen]
        corners[:, 0, 0] = -corners[:, 1, 0]
        for _ in range(iterations):
            idx = self.nearest(moved)
            inner = ((idx >= end) & (idx < len(target) - end)).astype(np.float32)
            nx, ny = normals[idx, 0], normals[idx, 1]
            c = moved.mean(axis=1, keepdims=True)
            p = moved - c
            gap = target[idx] - moved
            a = np.stack([p[..., 0] * ny - p[..., 1] * nx, nx, ny], -1)
            b = gap[..., 0] * nx + gap[..., 1] * ny
            aw = a * inner[..., None]
            # The small diagonal keeps degenerate cases solvable.
            lhs = (aw.transpose(0, 2, 1) @ a).astype(float) + 1e-6 * np.eye(3)
            rhs = (aw * b[..., None]).sum(axis=1).astype(float)
            x = np.linalg.solve(lhs, rhs[..., None])[..., 0].astype(np.float32)
            cos, sin = np.cos(x[:, 0]), np.sin(x[:, 0])
            # Transposed rotation, for points as rows.
            rot_t = np.stack([np.stack([cos, sin], -1), np.stack([-sin, cos], -1)], 1)
            shift = c + x[:, None, 1:]
            moved = p @ rot_t + shift
            corners = (corners - c) @ rot_t + shift
        idx = self.nearest(moved)
        gap = target[idx] - moved
        nx, ny = normals[idx, 0], normals[idx, 1]
        across = gap[..., 0] * nx + gap[..., 1] * ny
        # Along the curve the looked-up point is only exact to about a raster cell.
        along = np.maximum(np.abs(gap[..., 0] * ny - gap[..., 1] * nx) - 0.75, 0)
        tab_corners = np.array([[-self.half, 0.0], [self.half, 0.0]], np.float32)
        corner_rms = np.sqrt(np.mean(np.sum((corners - tab_corners) ** 2, axis=2), axis=1))
        rms = np.sqrt(np.mean(across**2 + along**2, axis=1))
        return rms + self.params.corner_weight * corner_rms


def _best_pairs(scores: np.ndarray, keep: int) -> np.ndarray:
    """Mask of the finite entries among the ``keep`` lowest of their row or their column."""
    mask = np.zeros(scores.shape, bool)
    # In slices: argpartition needs twice the memory of the scores.
    for values, marks in ((scores, mask), (scores.T, mask.T)):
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


def _coarse_row(job: tuple[int, np.ndarray, bool]) -> np.ndarray:
    """Scores of a tab with the chosen blanks, from the first or the second coarse pass."""
    t, chosen, first = job
    p = _shared.params
    tab = CoarseTab(_shared.tabs[t], p)
    if first:
        return tab.scores(_shared.first, chosen, p.first_iterations)
    return tab.scores(_shared.coarse, chosen, p.coarse_iterations)


def _match_tab(job: tuple[int, np.ndarray]) -> list[Match]:
    t, chosen = job
    tab = _shared.tabs[t]
    tree = cKDTree(tab.points)
    return [match_pair(tab, _shared.blanks[b], tree, _shared.params) for b in chosen]


def _compatible_blanks(tabs: list[SideCurve], blanks: list[SideCurve]) -> list[np.ndarray]:
    """Indices of the compatible blanks per tab (``compatible`` for all pairs)."""
    border = np.array([b.border for b in blanks])
    pieces: dict[str, list[int]] = {}
    for i, b in enumerate(blanks):
        pieces.setdefault(b.piece, []).append(i)
    by_border = {v: np.flatnonzero(border == v) for v in (BORDER_NONE, BORDER_PREV, BORDER_NEXT)}
    return [np.setdiff1d(by_border[-t.border], pieces.get(t.piece, [])) for t in tabs]


def match_all(curves: list[SideCurve], params: MatchParams) -> list[Match]:
    """Compatible tab/blank pairs, best first: those preselected by the coarse passes, or by the
    features (``params.prefilter``), or all of them (``params.refine`` = 0)."""
    tabs = [c for c in curves if c.kind == sides_mod.TAB]
    blanks = [c for c in curves if c.kind == sides_mod.BLANK]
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
            jobs = [(t, c, first) for t, c in enumerate(chosen) if len(c)]
            scores = np.full((len(tabs), len(blanks)), np.inf, np.float32)
            for (t, c, _), row in zip(jobs, run(_coarse_row, jobs), strict=True):
                scores[t, c] = row
            return [np.flatnonzero(row) for row in _best_pairs(scores, keep)]

        if params.prefilter <= 0 and 0 < params.refine < size:
            if params.preselect < size:
                candidates = best(candidates, True, params.preselect)
            candidates = best(candidates, False, params.refine)
        matches = [m for part in run(_match_tab, list(enumerate(candidates))) for m in part]
    matches.sort(key=lambda m: m.score)
    return matches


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


def save(puzzle: Puzzle, matches: list[Match], keep: int) -> None:
    """Keeps the best ``keep`` candidates of every side."""
    kept = set()
    for cands in ranked(matches).values():
        kept.update(id(m) for m in cands[:keep])
    doc = {
        "version": FORMAT_VERSION,
        "matches": [vars(m) for m in matches if id(m) in kept],
    }
    puzzle.work_dir.mkdir(parents=True, exist_ok=True)
    (puzzle.work_dir / MATCHES_FILE).write_text(json.dumps(doc, indent=0))


def load(puzzle: Puzzle) -> list[Match]:
    path = puzzle.work_dir / MATCHES_FILE
    doc = json.loads(path.read_text())
    if doc.get("version") != FORMAT_VERSION:
        raise ValueError(f"{path}: unsupported format version {doc.get('version')}")
    return [Match(**{**m, "shift": tuple(m["shift"])}) for m in doc["matches"]]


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
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"side_{key.replace('/', '_')}.png"
    cv2.imwrite(str(path), np.vstack(rows))
    return path
