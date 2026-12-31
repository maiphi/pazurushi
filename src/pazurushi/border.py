"""The straight border as evidence for seams between border pieces.

Two border pieces that are neighbours have their straight sides on one line. If the shapes are laid
on each other along the seam, a step or a kink shows a wrong pair. This even tells pieces apart
whose tabs and blanks were cut by the same part of a repeated die pattern (``twins``): the outer
edge is trimmed separately, so such pieces differ in height by some tenths of a millimetre.

How straight a true border is depends on scanner and cut; it is learned from the certain seams.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from pazurushi import geometry, workers
from pazurushi import sides as sides_mod
from pazurushi.geometry import MatchParams
from pazurushi.segment import Piece
from pazurushi.sides import PieceSides

# Seams per job, and the number of jobs from which worker processes pay off.
CHUNK = 50
PARALLEL_MIN_JOBS = 20


@dataclass(frozen=True)
class BorderParams:
    # Part of a straight side left out at both ends, where it bends into the corner (px).
    end_trim: int = 8
    # Fewer certain seams do not show how straight the border is.
    min_seams: int = 12
    # Share of true seams with any step, because a side is damaged: limits the evidence against.
    damaged: float = 0.002
    # Lower limits for the spread of true seams (px, degrees).
    min_step: float = 0.2
    min_kink: float = 0.05


def _flat_next_to(ps: PieceSides, index: int, by: int) -> int | None:
    other = (index + by) % 4
    return other if ps.sides[other].kind == sides_mod.FLAT else None


def measure(
    pieces: list[Piece],
    all_sides: list[PieceSides],
    seams: list[tuple[str, str]],
    params: BorderParams | None = None,
) -> np.ndarray:
    """Step (px) and kink (degrees) of the border at every seam (tab key, blank key); NaN where the
    pieces do not both have a straight side there."""
    params = params or BorderParams()
    by_id = {ps.id: ps for ps in all_sides if ps.flats}
    contours = {p.id: p.contour for p in pieces if p.id in by_id}
    curves = {
        c.key: c
        for c in geometry.side_curves(
            [p for p in pieces if p.id in by_id], list(by_id.values()), MatchParams()
        )
    }
    jobs, where = [], []
    for n, (tab, blank) in enumerate(seams):
        (p, i), (q, j) = ((k.rsplit("/", 1)[0], int(k.rsplit("/", 1)[1])) for k in (tab, blank))
        if p not in by_id or q not in by_id:
            continue
        for by in (1, -1):
            # Seen along the seam, the border is behind one side and before the other.
            f, g = _flat_next_to(by_id[p], i, by), _flat_next_to(by_id[q], j, -by)
            if f is not None and g is not None:
                line_p = _in_side_frame(by_id[p], contours[p], f, i, params.end_trim)
                line_q = _in_side_frame(by_id[q], contours[q], g, j, params.end_trim)
                jobs.append((tab, blank, line_p, line_q))
                where.append(n)
    out = np.full((len(seams), 2), np.nan)
    chunks = [jobs[i : i + CHUNK] for i in range(0, len(jobs), CHUNK)]
    parts = workers.in_workers(_measure_chunk, chunks, _state, (curves,), PARALLEL_MIN_JOBS)
    for n, found in zip(where, (f for part in parts for f in part), strict=True):
        out[n] = found
    return out


def _in_side_frame(
    ps: PieceSides, contour: np.ndarray, flat: int, index: int, trim: int
) -> np.ndarray:
    """Points of a straight side in the frame of another side: centred chord, y outwards."""
    side = ps.sides[flat]
    points = sides_mod.side_points(contour, side.start, side.end)
    if len(points) > 4 * trim:
        points = points[trim:-trim]
    a, b = ps.corners[index], ps.corners[(index + 1) % 4]
    out = sides_mod.to_side_frame(points, a, b)
    out[:, 0] -= np.linalg.norm(b - a) / 2
    return out


def _state(*args) -> tuple:
    return args


def _measure_chunk(state: tuple, jobs: list[tuple]) -> list[tuple[float, float]]:
    (curves,) = state
    out = []
    for tab, blank, line_p, line_q in jobs:
        m = geometry.match_pair(
            curves[tab], curves[blank], cKDTree(curves[tab].points), MatchParams()
        )
        t = np.radians(m.angle_deg)
        turn = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        out.append(step_and_kink(line_p, -line_q @ turn.T + np.asarray(m.shift)))
    return out


def _line(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centre and direction, without the fifth of the points that lies farthest off."""
    centre, direction = _fit(points)
    off = np.abs((points - centre) @ np.array([-direction[1], direction[0]]))
    return _fit(points[off <= np.quantile(off, 0.8)])


def _fit(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centre = points.mean(axis=0)
    return centre, np.linalg.svd(points - centre, full_matrices=False)[2][0]


def step_and_kink(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    """Distance between two lines where they meet, and the angle between them in degrees."""
    (ca, da), (cb, db) = _line(first), _line(second)
    da = da if da @ (ca - cb) > 0 else -da
    db = db if db @ (ca - cb) > 0 else -db
    near = (
        first[np.argmin(np.linalg.norm(first - cb, axis=1))]
        + second[np.argmin(np.linalg.norm(second - ca, axis=1))]
    ) / 2
    at_a = ca + da * ((near - ca) @ da)
    at_b = cb + db * ((near - cb) @ db)
    step = (at_a - at_b) @ np.array([-da[1], da[0]])
    return float(step), float(np.degrees(np.arctan2(da[0] * db[1] - da[1] * db[0], da @ db)))


def rate(measured: np.ndarray, sure: np.ndarray, params: BorderParams | None = None) -> np.ndarray:
    """Log-likelihood ratio of every seam by its step and kink, 0 without a measurement. ``sure``:
    certain seams, a few wrong ones do no harm. Zeros if there are too few of them."""
    params = params or BorderParams()
    known = ~np.isnan(measured).any(axis=1)
    true, other = measured[known & sure], measured[known & ~sure]
    out = np.zeros(len(measured))
    if len(true) < params.min_seams or len(other) < params.min_seams:
        return out
    least = np.array([params.min_step, params.min_kink])
    # From the median, so that wrong seams among the certain ones do not count.
    narrow = np.maximum(1.4826 * np.median(np.abs(true), axis=0), least)
    wide = np.maximum(1.4826 * np.median(np.abs(other), axis=0), 1.5 * narrow)
    x = measured[known]
    ratio = (np.log(wide / narrow) - x**2 / 2 * (1 / narrow**2 - 1 / wide**2)).sum(axis=1)
    out[known] = np.logaddexp(np.log1p(-params.damaged) + ratio, np.log(params.damaged))
    return out


def evidence(
    pieces: list[Piece], all_sides: list[PieceSides], seams: list, true: list
) -> dict[tuple[str, str], float]:
    """``rate`` for seams of a finished puzzle, learned from its ``true`` seams."""
    every = list(dict.fromkeys([*true, *seams]))
    known = set(true)
    rated = rate(measure(pieces, all_sides, every), np.array([s in known for s in every]))
    return dict(zip(every, rated.tolist(), strict=True))
