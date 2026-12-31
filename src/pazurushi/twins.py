"""Pieces cut by the same shape of a repeated die pattern (twins).

The die of a large puzzle may consist of several identical sections. Every piece then has a twin
in each of the other sections whose outline differs only by the noise of cut and scan. That is a
curse, because neighbours cannot be told from the twins of neighbours by shape, and a blessing:
every seam has been cut and scanned several times, and averaging takes out frayed edges
(``average``).

The outlines of all pieces are compared in all four orientations. The nearest pieces are twins up
to the first jump of the distance: twins differ by noise only, all others by their shape. Only
relative distances count, so neither the scanner nor the size of the pieces matters. Both pieces
have to agree, and all members of a group have to be twins of each other.

A die often repeats parts of itself with small changes, and then pieces that differ in a single tab
look like twins. Most of them have true twins as well, so that their groups are larger than there
are sections. Such groups are taken apart by the worst side (``_genuine``). The few that remain are
recognized once the pieces lie on the board (``twin_choice.unusual``).
"""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from itertools import combinations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from pazurushi import geometry, store, workers
from pazurushi import sides as sides_mod
from pazurushi.puzzle import Puzzle
from pazurushi.segment import PIECES_FILE, Piece
from pazurushi.sides import SIDES_FILE, PieceSides

TWINS_FILE = "twins.json"
FORMAT_VERSION = 1
# Below this number of pieces, starting worker processes does not pay off.
PARALLEL_MIN_PIECES = 300
# Share of the points of a side that counts for its distance, the closest first.
_SIDE_TRIM = 0.8


@dataclass(frozen=True)
class TwinParams:
    # Points per side for the comparison of all pairs.
    side_points: int = 32
    # Nearest pieces that are aligned exactly; limits the number of sections to this number.
    nearest: int = 8
    # Points along the outline (px) and iterations of the exact alignment.
    step_px: float = 1.5
    iterations: int = 10
    # Share of the points that counts for the distance, the closest first (fibres).
    trim: float = 0.9
    # The distance has to grow by this factor behind the last twin.
    jump: float = 1.4
    # Share of the pieces that must have a twin. If only some shapes were reused, the copies still
    # differ a little, and treating them as equal does harm (150: 27 %, top-1 92 -> 74 %).
    min_share: float = 0.5
    # In groups that are too large, twins may differ on their worst side by this multiple of what is
    # usual. Not in the others: there it is mostly a damaged side, and averaging repairs it.
    worst_side: float = 1.75


@dataclass
class Twins:
    """``of``: twins of a piece as {twin: turn}; side i of the piece corresponds to side
    (i + turn) % 4 of the twin."""

    of: dict[str, dict[str, int]] = field(default_factory=dict)

    def classes(self) -> dict[str, str]:
        """A common name for corresponding sides of twins, by side key ("<piece>/<index>")."""
        return {
            f"{piece}/{i}": min(
                [f"{piece}/{i}", *(f"{twin}/{(i + turn) % 4}" for twin, turn in twins.items())]
            )
            for piece, twins in self.of.items()
            for i in range(4)
        }


def _corner_outlines(pieces: dict[str, Piece], all_sides: list[PieceSides], n: int) -> np.ndarray:
    """Outlines as complex numbers about their centre, ``n`` points per side from side 0 on."""
    out = []
    for ps in all_sides:
        parts = []
        for side in ps.sides:
            curve = geometry.resample_open(
                sides_mod.side_points(pieces[ps.id].contour, side.start, side.end), 0.5
            )
            at = np.linspace(0, len(curve) - 1, n, endpoint=False).round().astype(int)
            parts.append(curve[at])
        points = np.concatenate(parts)
        out.append(points[:, 0] + 1j * points[:, 1])
    z = np.array(out)
    return z - z.mean(axis=1, keepdims=True)


def _nearest(outlines: np.ndarray, n: int, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every piece the ``count`` most similar ones, with the turn and the angle (rad) that
    bring them onto the piece."""
    energy = (np.abs(outlines) ** 2).sum(axis=1)
    size = len(outlines)
    best = np.full((size, size), np.inf, np.float32)
    turn = np.zeros((size, size), np.int8)
    angle = np.zeros((size, size), np.float32)
    for k in range(4):
        # Side i of the row's piece on side i + k of the column's piece.
        turned = np.roll(outlines, -k * n, axis=1)
        product = outlines @ turned.conj().T
        distance = energy[:, None] + energy[None] - 2 * np.abs(product)
        better = distance < best
        best[better] = distance[better]
        turn[better] = k
        angle[better] = np.angle(product)[better]
    np.fill_diagonal(best, np.inf)
    index = np.argsort(best, axis=1, kind="stable")[:, :count]
    return index, np.take_along_axis(turn, index, 1), np.take_along_axis(angle, index, 1)


class _Outlines:
    """Dense outlines, once per worker process."""

    def __init__(self, contours: list[np.ndarray], params: TwinParams):
        self.params = params
        self.points = []
        for contour in contours:
            p = sides_mod.resample(contour, params.step_px)
            z = p[:, 0] + 1j * p[:, 1]
            self.points.append(z - z.mean())


def _plane(z: np.ndarray) -> np.ndarray:
    return np.column_stack([z.real, z.imag])


def _distances(state: _Outlines, job: tuple[int, np.ndarray, np.ndarray]) -> list[float]:
    """Trimmed RMS distance of a piece from others after rigid alignment."""
    i, others, angles = job
    p = state.params
    target = state.points[i]
    tree = cKDTree(_plane(target))
    out = []
    for j, start in zip(others, angles, strict=True):
        moved = state.points[j] * np.exp(1j * start)
        for _ in range(p.iterations):
            distance, at = tree.query(_plane(moved))
            used = distance <= np.quantile(distance, p.trim)
            a, b = moved[used], target[at[used]]
            r = np.vdot(a - a.mean(), b - b.mean())
            moved = (moved - a.mean()) * r / abs(r) + b.mean()
        distance = np.sort(tree.query(_plane(moved))[0])
        out.append(float(np.sqrt(np.mean(distance[: int(p.trim * len(distance))] ** 2))))
    return out


def find(
    pieces: list[Piece], all_sides: list[PieceSides], params: TwinParams | None = None
) -> Twins:
    """Twins among all pieces; empty if the pattern does not repeat."""
    params = params or TwinParams()
    count = min(params.nearest, len(all_sides) - 1)
    if count < 2:
        return Twins()
    by_id = {p.id: p for p in pieces}
    outlines = _corner_outlines(by_id, all_sides, params.side_points)
    index, turn, angle = _nearest(outlines, params.side_points, count)
    distance = np.array(
        workers.in_workers(
            _distances,
            [(i, index[i], angle[i]) for i in range(len(index))],
            _Outlines,
            ([by_id[ps.id].contour for ps in all_sides], params),
            PARALLEL_MIN_PIECES,
        )
    )
    order = np.argsort(distance, axis=1, kind="stable")
    distance, index, turn = (np.take_along_axis(a, order, 1) for a in (distance, index, turn))
    ratio = distance[:, 1:] / np.maximum(distance[:, :-1], 1e-6)
    # The first jump, not the largest: similar shapes may form a second group behind the twins.
    last = (ratio >= params.jump).argmax(axis=1)
    near = [
        {int(j): int(t) for j, t in zip(index[i, : k + 1], turn[i, : k + 1], strict=True)}
        if ratio[i, k] >= params.jump
        else {}
        for i, k in enumerate(last)
    ]
    groups = {
        frozenset((i, *twins))
        for i, twins in enumerate(near)
        if twins and all({j, *near[j]} == {i, *twins} for j in twins)
    }
    if sum(map(len, groups)) < params.min_share * len(all_sides):
        return Twins()
    pairs = [(i, j, near[i][j]) for g in sorted(map(sorted, groups)) for i, j in combinations(g, 2)]
    sides = [_side_points(by_id[ps.id], ps, params.step_px) for ps in all_sides]
    chunks = [pairs[k : k + 50] for k in range(0, len(pairs), 50)]
    parts = workers.in_workers(_worst_sides, chunks, _state, (sides, all_sides, params), 10)
    worst = {(i, j): w for (i, j, _), w in zip(pairs, (w for p in parts for w in p), strict=True)}
    out: dict[str, dict[str, int]] = {}
    for group in _genuine(groups, worst, params.worst_side):
        for i in group:
            others = sorted(group - {i})
            out[all_sides[i].id] = {all_sides[j].id: near[i][j] for j in others}
    return Twins(dict(sorted(out.items())))


def _genuine(
    groups: Iterable[frozenset[int]], worst: dict[tuple[int, int], float], limit: float
) -> list[frozenset[int]]:
    """The groups without false twins. ``worst``: difference on the worst side per pair (i < j).
    Groups larger than usual are put together again from their closest pairs, up to the usual size
    and without pairs that differ by more than ``limit`` times the usual difference."""
    groups = list(groups)
    usual = Counter(map(len, groups)).most_common(1)[0][0]
    most = limit * float(np.median(list(worst.values())))
    out = []
    for group in groups:
        if len(group) <= usual:
            out.append(group)
            continue
        parts = {i: frozenset([i]) for i in group}
        for _, i, j in sorted((worst[i, j], i, j) for i, j in combinations(sorted(group), 2)):
            a, b = parts[i], parts[j]
            if a is b or len(a) + len(b) > usual:
                continue
            if all(worst[min(p, q), max(p, q)] <= most for p in a for q in b):
                parts |= dict.fromkeys(a | b, a | b)
        out += [part for part in set(parts.values()) if len(part) > 1]
    return out


def _state(*args) -> tuple:
    return args


def _side_points(piece: Piece, ps: PieceSides, step: float) -> list[np.ndarray]:
    return [
        geometry.resample_open(sides_mod.side_points(piece.contour, s.start, s.end), step)
        for s in ps.sides
    ]


def _worst_sides(state: tuple, pairs: list[tuple[int, int, int]]) -> list[float]:
    """Trimmed RMS distance on the worst side of supposed twins (first, second, turn)."""
    points, all_sides, params = state

    def trimmed(distance: np.ndarray) -> float:
        # More than for the whole outline: a fibre is a larger part of a single side.
        kept = np.sort(distance)[: int(_SIDE_TRIM * len(distance))]
        return float(np.sqrt(np.mean(kept**2)))

    out = []
    for i, j, turn in pairs:
        target = np.concatenate(points[i])
        tree = cKDTree(target)
        parts = [points[j][(k + turn) % 4] for k in range(4)]
        corners = np.array([all_sides[j].corners[(k + turn) % 4] for k in range(4)])
        rot, shift = _rigid(corners, np.asarray(all_sides[i].corners))
        moved = np.concatenate(parts) @ rot.T + shift
        for _ in range(params.iterations):
            distance, at = tree.query(moved)
            used = distance <= np.quantile(distance, params.trim)
            rot, shift = _rigid(moved[used], target[at[used]])
            moved = moved @ rot.T + shift
        distance = tree.query(moved)[0]
        ends = np.cumsum([len(p) for p in parts])[:-1]
        out.append(max(trimmed(d) for d in np.split(distance, ends)))
    return out


# --- averaged outlines -----------------------------------------------------------------------

# Points further apart than this share of the side length after alignment do not correspond: one of
# the twins is damaged there.
_MAX_APART = 0.04
# Points on each side of a contour point for its normal, and smoothing (points) of the correction:
# the nearest points jump a little along the outline.
_NORMAL_REACH = 2
_SMOOTH = 1.0


def _rigid(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation and translation that bring the source points onto the target points."""
    cs, ct = source.mean(axis=0), target.mean(axis=0)
    h = (source - cs).T @ (target - ct)
    angle = np.arctan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return rot, ct - rot @ cs


class _Shapes:
    """Contours and corners of all pieces, once per worker process."""

    def __init__(self, contours: dict, corners: dict, params: TwinParams):
        self.contours, self.corners, self.params = contours, corners, params


def _averaged(state: _Shapes, job: tuple[str, dict[str, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Contour (same points, moved along their normals) and corners of a piece, averaged with
    those of its twins."""
    pid, others = job
    contour, corners = state.contours[pid], state.corners[pid]
    tangent = np.roll(contour, -_NORMAL_REACH, 0) - np.roll(contour, _NORMAL_REACH, 0)
    normals = np.column_stack([tangent[:, 1], -tangent[:, 0]])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    apart = _MAX_APART * float(np.linalg.norm(corners - np.roll(corners, -1, 0), axis=1).mean())
    tree = cKDTree(contour)
    offsets, all_corners = [np.zeros(len(contour))], [corners]
    for twin, turn in others.items():
        # Side i of the piece is side i + turn of the twin, and so are the corners.
        own = np.roll(state.corners[twin], -turn, axis=0)
        points = state.contours[twin]
        rot, shift = _rigid(own, corners)
        for _ in range(state.params.iterations):
            distance, at = tree.query(points @ rot.T + shift)
            used = distance <= np.quantile(distance, state.params.trim)
            rot, shift = _rigid(points[used], contour[at[used]])
        moved = points @ rot.T + shift
        distance, at = cKDTree(moved).query(contour)
        off = np.einsum("ij,ij->i", moved[at] - contour, normals)
        offsets.append(np.where(distance < apart, off, 0.0))
        all_corners.append(own @ rot.T + shift)
    mean = gaussian_filter1d(np.mean(offsets, axis=0), _SMOOTH, mode="wrap")
    return contour + mean[:, None] * normals, np.mean(all_corners, axis=0)


def average(
    pieces: list[Piece],
    all_sides: list[PieceSides],
    twins: Twins,
    params: TwinParams | None = None,
) -> tuple[list[Piece], list[PieceSides]]:
    """The pieces with the outlines and corners averaged over their twins, for matching. Ragged
    edges and fluff differ from cut to cut, the shape does not. Everything stays in the
    coordinates of the piece, and the points of a contour keep their order."""
    if not twins.of:
        return pieces, all_sides
    contours = {p.id: p.contour for p in pieces}
    corners = {ps.id: ps.corners for ps in all_sides}
    jobs = list(twins.of.items())
    args = (contours, corners, params or TwinParams())
    found = workers.in_workers(_averaged, jobs, _Shapes, args, PARALLEL_MIN_PIECES)
    new = {pid: shape for (pid, _), shape in zip(jobs, found, strict=True)}
    out_sides = []
    for ps in all_sides:
        if ps.id in new:
            c = new[ps.id][1]
            lengths = np.linalg.norm(np.roll(c, -1, axis=0) - c, axis=1)
            moved = [replace(s, length=float(n)) for s, n in zip(ps.sides, lengths, strict=True)]
            ps = replace(ps, corners=c, sides=moved)
        out_sides.append(ps)
    out = [replace(p, contour=new[p.id][0]) if p.id in new else p for p in pieces]
    return out, out_sides


# --- persistence -----------------------------------------------------------------------------


def save(puzzle: Puzzle, twins: Twins) -> None:
    made_from = store.inputs(
        puzzle, puzzle.pieces_dir / PIECES_FILE, puzzle.pieces_dir / SIDES_FILE
    )
    doc = {"version": FORMAT_VERSION, store.INPUTS: made_from, "twins": twins.of}
    store.write_json(puzzle.work_dir / TWINS_FILE, doc, indent=0)


def load(puzzle: Puzzle) -> Twins:
    path = puzzle.work_dir / TWINS_FILE
    doc = store.read_json(path, "match", (FORMAT_VERSION,))
    store.check(puzzle, path, doc)
    return Twins(doc["twins"])
