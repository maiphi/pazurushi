"""Where along a seam two outlines differ, and what that says about the pair.

``geometry`` rates a pair by one number, the RMS distance between the outlines. But a true seam is
not off everywhere by the same amount: the necks of the tabs fray, the shoulders are precise, and
neighbouring parts are off together. How much is normal where depends on the die, the cardboard and
the scanner, so it is learned from seams of the puzzle that are certain anyway (``loops``).

The profile of a pair is the signed distance between the outlines in sections along the seam, the
offset of the corners and the gap. It is rated by its likelihood under two normal distributions, one
for the certain seams and one for the other candidates.

If the die pattern repeats (``twins``), the profiles of all pairs of corresponding sides are
averaged. That is the same as averaging the outlines of the twins: ragged edges and fluff differ
from piece to piece and cancel out, the shape stays.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from pazurushi import workers
from pazurushi.geometry import Match, SideCurve

# Sections of the seam, along the outline of the tab.
SECTIONS = 32
# Then the offsets of both corners (x, y each) and the gap.
WIDTH = SECTIONS + 5
# Larger distances and corner offsets (px) are cut off, in units of the median side length:
# a hair on the outline must not outweigh the rest of the seam.
MAX_OFF = 0.02
MAX_CORNER = 0.075
# Matches per job, and the number from which worker processes pay off.
CHUNK = 500
PARALLEL_MIN_MATCHES = 5000


class _Curves:
    """Curves of all sides, once per worker process."""

    def __init__(self, curves: list[SideCurve], end_points: int):
        self.curves = {c.key: c for c in curves}
        self.length = float(np.median([c.length for c in curves]))
        self.end = end_points
        self._targets: dict[str, tuple[cKDTree, np.ndarray]] = {}

    def target(self, key: str) -> tuple[cKDTree, np.ndarray]:
        """Search tree and normals of a tab."""
        if key not in self._targets:
            points = self.curves[key].points
            tangent = np.gradient(points, axis=0)
            tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
            self._targets[key] = cKDTree(points), np.column_stack([-tangent[:, 1], tangent[:, 0]])
        return self._targets[key]


def _profile(state: _Curves, m: Match) -> np.ndarray:
    tab, blank = state.curves[m.tab], state.curves[m.blank]
    tree, normals = state.target(m.tab)
    a = math.radians(m.angle_deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    shift = np.asarray(m.shift)
    # The blank in the tab's frame, as in ``geometry.match_pair``.
    moved = -blank.points[::-2] @ rot.T + shift
    _, at = tree.query(moved)
    n = len(tab.points)
    inner = (at >= state.end) & (at < n - state.end)
    moved, at = moved[inner], at[inner]
    off = np.einsum("ij,ij->i", moved - tab.points[at], normals[at]) - m.gap
    limit = MAX_OFF * state.length
    section = at * SECTIONS // n
    count = np.bincount(section, minlength=SECTIONS)
    mean = np.bincount(section, off.clip(-limit, limit), SECTIONS) / np.maximum(count, 1)
    ends = np.array([[-0.5, 0.0], [0.5, 0.0]])
    corners = ends * blank.length @ rot.T + shift - ends * tab.length
    limit = MAX_CORNER * state.length
    return np.concatenate([mean, corners.ravel().clip(-limit, limit), [m.gap]]).astype(np.float32)


def _profiles(state: _Curves, chunk: list[Match]) -> np.ndarray:
    return np.array([_profile(state, m) for m in chunk])


def measure(
    curves: list[SideCurve],
    matches: list[Match],
    classes: dict[str, str] | None = None,
    end_points: int = 6,
) -> np.ndarray:
    """Profiles of all matches (N, WIDTH) in px. ``classes``: common name of the corresponding
    sides of twins (``Twins.classes``). ``end_points``: points at the ends of a curve that are
    ignored."""
    if not matches:
        return np.zeros((0, WIDTH), np.float32)
    # By tab: its search tree is made once.
    order = sorted(range(len(matches)), key=lambda i: matches[i].tab)
    chunks = [[matches[i] for i in order[k : k + CHUNK]] for k in range(0, len(order), CHUNK)]
    parts = workers.in_workers(
        _profiles, chunks, _Curves, (curves, end_points), PARALLEL_MIN_MATCHES // CHUNK
    )
    out = np.empty((len(matches), WIDTH), np.float32)
    out[order] = np.concatenate(parts)
    return average_twins(out, matches, classes) if classes else out


def average_twins(
    profiles: np.ndarray, matches: list[Match], classes: dict[str, str]
) -> np.ndarray:
    """Mean over all matches between the same two classes of sides."""
    number: dict[tuple[str, str], int] = {}
    label = np.array(
        [
            number.setdefault(
                (classes.get(m.tab, m.tab), classes.get(m.blank, m.blank)), len(number)
            )
            for m in matches
        ]
    )
    count = np.bincount(label)
    out = np.empty_like(profiles)
    for k in range(profiles.shape[1]):
        out[:, k] = (np.bincount(label, profiles[:, k]) / count)[label]
    return out


# --- learning --------------------------------------------------------------------------------


@dataclass
class ProfileModel:
    centre: np.ndarray
    scale: np.ndarray
    # Difference of the inverse covariances, true minus wrong pairs.
    metric: np.ndarray

    def rate(self, profiles: np.ndarray) -> np.ndarray:
        """One positive number per profile, lower is better. Its logarithm grows evenly with the
        log-likelihood ratio near 0 and slowly far away, like the scores of ``geometry``."""
        out = np.empty(len(profiles))
        for lo in range(0, len(profiles), 100_000):
            z = _standardized(profiles[lo : lo + 100_000], self.centre, self.scale)
            out[lo : lo + 100_000] = np.einsum("ij,ij->i", z @ self.metric, z)
        return np.exp(np.sign(out) * np.log1p(np.abs(out) / 10.0))


# Standardized values beyond this count as this: the tails are not normal.
_CUT = 4.0


def _without_gap(profiles: np.ndarray) -> np.ndarray:
    """The gap between the outlines moves the corners as well: only the rest is an offset."""
    x = profiles.astype(np.float64)
    x[:, SECTIONS + 1 : SECTIONS + 5 : 2] -= x[:, -1:]
    return x


def _standardized(profiles: np.ndarray, centre: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return np.clip((_without_gap(profiles) - centre) / scale, -_CUT, _CUT)


def learn(profiles: np.ndarray, true: np.ndarray) -> ProfileModel:
    """``true``: marks the certain seams; all others count as wrong, which is right for nearly
    all of them."""
    x = _without_gap(profiles[true])
    centre = np.median(x, axis=0)
    scale = 1.4826 * np.median(np.abs(x - centre), axis=0) + 1e-3
    good = _standardized(profiles[true], centre, scale)
    others = np.flatnonzero(~true)
    if len(others) > 60_000:
        others = np.random.default_rng(0).choice(others, 60_000, replace=False)
    bad = _standardized(profiles[others], centre, scale)
    a = good.T @ good / len(good)
    b = bad.T @ bad / len(bad)
    # Shrunk towards independent sections, as there may be few certain seams.
    metric = np.linalg.inv(0.9 * a + 0.1 * np.diag(np.diag(a)) + 1e-3 * np.eye(WIDTH))
    metric -= np.linalg.inv(b + 0.05 * np.eye(WIDTH))
    return ProfileModel(centre, scale, metric)
