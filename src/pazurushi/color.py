"""Colour compatibility of side pairs.

For every non-flat side, colour strips are sampled along the contour at several depths inside
the piece (CIE Lab, bilinear). The cut edge leaves a light/grey fringe that does not belong to
the motif (about 0.6 mm, wider on thicker cardboard and on edges facing across the scan
direction), so the shallowest strip lies just beyond it. Depths are physical (mm) and converted
with the puzzle's dpi.

Two sides are compared in the pose found by geometric matching (``geometry``): the blank's samples
are mapped into the tab's side frame with the ICP transform, and every tab sample is paired with
the nearest blank sample. Correspondences therefore follow the real seam, not sample indices.

Features per pair (lower = more compatible):

* ``diff``: median colour difference (Delta E 76) between the shallowest strips on both sides.
* ``mgc``: Mahalanobis gradient compatibility (Gallagher, CVPR 2012), adapted to strips that
  are not adjacent: the colour step across the seam, scaled to the strip spacing, is compared
  with the distribution of gradients just inside each piece. Symmetric (tab -> blank and
  blank -> tab), mean squared Mahalanobis distance per correspondence.

A third candidate, the distance between seam colours extrapolated linearly from both sides, was
dropped: the extrapolation amplifies noise (top-1 90-96 % on 24 pieces vs. 97-100 % for the
others).
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree

from pazurushi import images, workers
from pazurushi import sides as sides_mod
from pazurushi.geometry import Match, resample_open
from pazurushi.puzzle import Puzzle
from pazurushi.segment import Piece
from pazurushi.sides import PieceSides

FEATURES = ("diff", "mgc")


@dataclass(frozen=True)
class ColorParams:
    # Strip depths inside the contour (mm): the first lies just beyond the fringe of the cut edge,
    # the second gives the gradient. (0.5, 1.1) finds the right partner more often by colour alone
    # (54 -> 65 % of the sides on 1000 pieces) but gave a worse solution of 4560 pieces without a
    # reference (4520 instead of 4556 right), so it is not used.
    depths_mm: tuple[float, float] = (0.7, 1.3)
    # Sample spacing along the contour (px).
    step_px: float = 1.0
    # Samples closer than this to a corner (along the side) are dropped: their strips run into
    # the fringe of the neighbouring side (px).
    end_trim_px: float = 10.0
    # A sample is valid at a depth only if its distance to the contour is at least this
    # fraction of the depth (strips cross the fringe in narrow parts such as tab necks).
    min_clearance: float = 0.8
    # Correspondences are ignored if their distance after alignment exceeds the gap between the
    # outlines by more than this (px).
    max_gap_px: float = 2.0
    # Regularization added to the gradient covariance (Lab units squared).
    cov_reg: float = 4.0
    # ``step_cost``: length over which the colours are averaged (mm), the step that counts as 1 (Lab
    # units; scans of adjoining pieces differ by about this much), and the most a place counts.
    step_window_mm: float = 1.0
    step_scale: float = 7.75
    step_limit: float = 4.0


@dataclass
class SideStrip:
    piece: str
    index: int
    kind: str
    # Sample positions on the contour in the side frame (centred chord, y outwards), (N, 2).
    points: np.ndarray
    # Lab colour per depth and sample, (D, N, 3); NaN where invalid.
    lab: np.ndarray

    @property
    def key(self) -> str:
        return f"{self.piece}/{self.index}"


# --- sampling --------------------------------------------------------------------------------


def read_lab(puzzle: Puzzle, piece_id: str) -> np.ndarray:
    """Piece crop as float32 Lab (L 0..100)."""
    path = puzzle.pieces_dir / f"{piece_id}.png"
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)


def _inward_normals(points: np.ndarray) -> np.ndarray:
    tangent = np.gradient(points, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    # Contours run clockwise on screen: the interior is to the right of the direction of
    # travel, i.e. (-t_y, t_x) in image coordinates (opposite of sides.to_side_frame's normal).
    return np.column_stack([-tangent[:, 1], tangent[:, 0]])


def sample_side(
    lab: np.ndarray,
    contour: np.ndarray,
    contour_tree: cKDTree,
    ps: PieceSides,
    index: int,
    params: ColorParams,
    depths_px: tuple[float, ...],
) -> SideStrip:
    side = ps.sides[index]
    a, b = ps.corners[index], ps.corners[(index + 1) % 4]
    pts = resample_open(sides_mod.side_points(contour, side.start, side.end), params.step_px)
    inward = _inward_normals(pts)
    frame = sides_mod.to_side_frame(pts, a, b)
    # Trim by arc length from both ends.
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    keep = (arc >= params.end_trim_px) & (arc <= arc[-1] - params.end_trim_px)
    pts, inward, frame = pts[keep], inward[keep], frame[keep]
    frame[:, 0] -= side.length / 2

    strips = np.full((len(depths_px), len(pts), 3), np.nan, np.float32)
    for k, depth in enumerate(depths_px):
        q = (pts + depth * inward).astype(np.float32)
        values = cv2.remap(
            lab, q[:, 0].copy(), q[:, 1].copy(), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        ).reshape(-1, 3)
        clearance, _ = contour_tree.query(q)
        valid = clearance >= params.min_clearance * depth
        strips[k, valid] = values[valid]
    return SideStrip(piece=ps.id, index=index, kind=side.kind, points=frame, lab=strips)


def side_strips(
    puzzle: Puzzle, pieces: list[Piece], all_sides: list[PieceSides], params: ColorParams
) -> dict[str, SideStrip]:
    piece_by_id = {p.id: p for p in pieces}
    jobs = [(ps, piece_by_id[ps.id].contour) for ps in all_sides]
    parts = workers.in_workers(
        _piece_strips, jobs, _strip_state, (puzzle, params), PARALLEL_MIN_PIECES
    )
    return {strip.key: strip for part in parts for strip in part}


def _strip_state(puzzle: Puzzle, params: ColorParams) -> tuple:
    return puzzle, params


def _piece_strips(state: tuple, job: tuple[PieceSides, np.ndarray]) -> list[SideStrip]:
    puzzle, params = state
    ps, contour = job
    depths_px = tuple(puzzle.mm_to_px(d) for d in params.depths_mm)
    lab = read_lab(puzzle, ps.id)
    tree = cKDTree(resample_open(np.vstack([contour, contour[:1]]), 0.25))
    return [
        sample_side(lab, contour, tree, ps, i, params, depths_px)
        for i, side in enumerate(ps.sides)
        if side.kind != sides_mod.FLAT
    ]


# --- comparison ------------------------------------------------------------------------------


def blank_to_tab_frame(points: np.ndarray, m: Match) -> np.ndarray:
    """Blank side-frame points mapped into the tab's frame with the pose of match m."""
    t = math.radians(m.angle_deg)
    rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    return (-points) @ rot.T + np.asarray(m.shift)


def correspondences(
    tab: SideStrip, blank: SideStrip, m: Match, params: ColorParams
) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs (tab sample, blank sample) along the seam."""
    moved = blank_to_tab_frame(blank.points, m)
    dist, j = cKDTree(moved).query(tab.points)
    i = np.flatnonzero(dist <= params.max_gap_px + abs(m.gap))
    return i, j[i]


def _mahalanobis_sq(x: np.ndarray, grads: np.ndarray, reg: float) -> np.ndarray:
    """Squared Mahalanobis distances of the rows of x under the distribution of grads."""
    mu = grads.mean(axis=0)
    cov = np.cov(grads, rowvar=False) + reg * np.eye(3)
    d = x - mu
    return np.einsum("ij,jk,ik->i", d, np.linalg.inv(cov), d)


def compare(
    tab: SideStrip, blank: SideStrip, m: Match, params: ColorParams
) -> dict[str, float] | None:
    """Colour features of a pair in the pose of m; None if there is too little overlap."""
    i, j = correspondences(tab, blank, m, params)
    t0, t1 = tab.lab[0, i], tab.lab[1, i]
    b0, b1 = blank.lab[0, j], blank.lab[1, j]
    ok = ~(np.isnan(t0).any(1) | np.isnan(t1).any(1) | np.isnan(b0).any(1) | np.isnan(b1).any(1))
    if ok.sum() < 10:
        return None
    t0, t1, b0, b1 = t0[ok], t1[ok], b0[ok], b1[ok]
    # Only the ratio of the depths matters, so the units do not.
    d0, d1 = params.depths_mm

    diff = float(np.median(np.linalg.norm(t0 - b0, axis=1)))

    # Gradients pointing outwards (towards the seam), per strip spacing d1 - d0.
    g_tab = t0 - t1
    g_blank = b0 - b1
    # Step across the seam, from tab to blank, over a distance of 2 * d0, rescaled.
    cross = (b0 - t0) * (d1 - d0) / (2 * d0)
    mgc = float(
        np.mean(_mahalanobis_sq(cross, g_tab, params.cov_reg))
        + np.mean(_mahalanobis_sq(-cross, g_blank, params.cov_reg))
    )
    return {"diff": diff, "mgc": mgc, "overlap": int(ok.sum())}


def step_cost(
    tab: SideStrip, blank: SideStrip, m: Match, window: int, params: ColorParams
) -> float | None:
    """How much the colours jump along the seam: squared steps, averaged over ``window`` samples
    each so that noise cancels out and lines that end at the seam remain. About 1 per window of the
    seam is normal. Unlike the features of ``compare`` this stresses small places with a large step,
    such as a bit of motif on one tab of a plain piece."""
    i, j = correspondences(tab, blank, m, params)
    d = tab.lab[0, i] - blank.lab[0, j]
    d = d[~np.isnan(d).any(axis=1)]
    if len(d) < 2 * window:
        return None
    # Lightness varies more between scans than the colour itself.
    d = uniform_filter1d(d, window, axis=0) * np.array([0.6, 1.0, 1.0])
    steps = np.minimum((d**2).sum(axis=1) / params.step_scale**2, params.step_limit)
    return float(steps.mean() * len(d) / window)


# Matches per job of ``compare_all``, and the number from which worker processes pay off.
COMPARE_CHUNK = 500
PARALLEL_MIN_MATCHES = 5000
# Fewer pieces are sampled in this process.
PARALLEL_MIN_PIECES = 50


def _compare_chunk(state: tuple, chunk: list[Match]) -> list[dict[str, float] | None]:
    strips, params = state
    return [compare(strips[m.tab], strips[m.blank], m, params) for m in chunk]


def _compare_state(strips: dict[str, SideStrip], params: ColorParams) -> tuple:
    return strips, params


def compare_all(
    strips: dict[str, SideStrip], matches: list[Match], params: ColorParams
) -> list[dict[str, float] | None]:
    """``compare`` for every match."""
    chunks = [matches[i : i + COMPARE_CHUNK] for i in range(0, len(matches), COMPARE_CHUNK)]
    parts = workers.in_workers(
        _compare_chunk,
        chunks,
        _compare_state,
        (strips, params),
        PARALLEL_MIN_MATCHES // COMPARE_CHUNK,
    )
    return [f for part in parts for f in part]


# --- debug output ----------------------------------------------------------------------------


def render_seam(
    tab: SideStrip, blank: SideStrip, m: Match, params: ColorParams, label: str = ""
) -> np.ndarray:
    """Colour strips along the seam: blank (deep, shallow) above, tab (shallow, deep) below,
    in the order of the tab's samples; black where invalid or without correspondence."""
    band, scale = 10, 2
    i, j = correspondences(tab, blank, m, params)
    n = len(tab.points)
    rows = np.zeros((4, n, 3), np.float32)
    rows[:] = np.nan
    rows[0, i] = blank.lab[1, j]
    rows[1, i] = blank.lab[0, j]
    rows[2] = tab.lab[0]
    rows[3] = tab.lab[1]
    bgr = cv2.cvtColor(np.nan_to_num(rows, nan=0.0), cv2.COLOR_Lab2BGR)
    bgr = (np.clip(bgr, 0, 1) * 255).astype(np.uint8)
    bgr = np.repeat(np.repeat(bgr, band, axis=0), scale, axis=1)
    # Seam marker between blank and tab.
    bgr = np.insert(bgr, 2 * band, 255, axis=0)
    header = np.zeros((22, bgr.shape[1], 3), np.uint8)
    cv2.putText(header, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return np.vstack([header, bgr])


def write_seam_report(
    puzzle: Puzzle,
    strips: dict[str, SideStrip],
    matches: dict[tuple[str, str], Match],
    ranked: list,
    key: str,
    params: ColorParams,
    partner: str | None = None,
    top: int = 3,
):
    """Seam strips of the best candidates of one side (and its true partner, if known).

    ranked: candidates of the side, best first, with tab, blank and a ``label()`` text.
    """
    rows = []
    for n, s in enumerate(ranked, 1):
        other = s.blank if s.tab == key else s.tab
        is_true = partner == other
        if n > top and not is_true:
            continue
        label = f"#{n}{' TRUE' if is_true else ''} {s.tab} + {s.blank}  {s.label()}"
        m = matches[(s.tab, s.blank)]
        rows.append(render_seam(strips[s.tab], strips[s.blank], m, params, label))
    width = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 6, 0, width - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
    out = puzzle.work_dir / "debug"
    path = out / f"seam_{key.replace('/', '_')}.png"
    images.write(path, np.vstack(rows))
    return path
