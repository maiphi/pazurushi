"""Assemble a solution without a grid.

The solver only decides which pieces are neighbours. Here every piece gets a rigid pose (in the
coordinates of its crop: rotation and translation into a common plane) such that all seams of
the solution fit as well as possible, however wavy or slanted the cut lines are.

Each seam contributes the relative pose of its two pieces from the point-to-line ICP of
``geometry``: the blank's side frame is mapped into the tab's by ``(x, y) -> (-x, -y)`` and then by
the ICP rotation and translation (``geometry.match_pair``). Chained with the two side frames
(``sides.to_side_frame``, centred on the chord) this is a rigid transform from the blank piece's
crop into the tab piece's crop.

The poses are found by least squares over all seams, in two linear steps:

1. Angles: ``theta_b - theta_a = phi_ab`` per seam (wrapped residuals, a few Gauss-Newton
   iterations from a spanning tree).
2. Translations, with the angles fixed: both ends of the seam's chord must land on the same
   point from either piece.

Residuals per seam (distance of the chord ends seen from both pieces after the global fit)
show where the solution is geometrically inconsistent; a wrong piece usually stands out even
when each of its seams fits passably on its own.
"""

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr
from scipy.spatial import cKDTree

from pazurushi import geometry, workers
from pazurushi import sides as sides_mod
from pazurushi.board import STEP, Board, Cell, Placement, neighbour
from pazurushi.segment import Piece
from pazurushi.sides import PieceSides


@dataclass
class Seam:
    tab: str  # side key
    blank: str
    # Rigid transform (3 x 3, homogeneous) from the blank piece's crop into the tab piece's crop.
    transform: np.ndarray
    # Ends of the blank's chord in the blank piece's crop.
    ends: np.ndarray
    match: geometry.Match


@dataclass
class Pose:
    angle: float  # radians, angle of the rotation matrix in ``matrix``
    translation: np.ndarray

    def matrix(self) -> np.ndarray:
        c, s = math.cos(self.angle), math.sin(self.angle)
        return np.array([[c, -s, self.translation[0]], [s, c, self.translation[1]], [0, 0, 1]])


@dataclass
class Assembly:
    poses: dict[str, Pose]  # crop -> plane
    seams: list[Seam]
    residuals: dict[tuple[str, str], float]  # RMS residual per seam (tab, blank), px


def side_frame(ps: PieceSides, index: int) -> np.ndarray:
    """Homogeneous transform from crop coordinates into the side frame used by ``geometry``."""
    side = ps.sides[index]
    a, b = ps.corners[index], ps.corners[(index + 1) % 4]
    u = (b - a) / np.linalg.norm(b - a)
    rows = np.array([u, [u[1], -u[0]]])  # x along the chord, y outwards
    out = np.eye(3)
    out[:2, :2] = rows
    out[:2, 2] = -rows @ a - np.array([side.length / 2, 0.0])
    return out


def seam_transform(tab: PieceSides, i: int, blank: PieceSides, j: int, m: geometry.Match):
    """Rigid transform from the blank piece's crop into the tab piece's crop."""
    a = math.radians(m.angle_deg)
    icp = np.array(
        [[math.cos(a), -math.sin(a), m.shift[0]], [math.sin(a), math.cos(a), m.shift[1]], [0, 0, 1]]
    )
    flip = np.diag([-1.0, -1.0, 1.0])
    return np.linalg.inv(side_frame(tab, i)) @ icp @ flip @ side_frame(blank, j)


def _match_params(params: geometry.MatchParams) -> geometry.MatchParams:
    return params


def _match_seams(params: geometry.MatchParams, pairs: list) -> list[geometry.Match]:
    return [geometry.match_pair(a, b, cKDTree(a.points), params) for a, b in pairs]


class SeamFitter:
    """ICP alignment of tab/blank seams (recomputed, so that seams outside the stored candidates
    work as well), kept per pair of sides: an interactive session asks again after every change."""

    def __init__(self, pieces: list[Piece], all_sides: list[PieceSides], params=None):
        self._params = params or geometry.MatchParams()
        self._curves = {c.key: c for c in geometry.side_curves(pieces, all_sides, self._params)}
        self._sides = {ps.id: ps for ps in all_sides}
        self._fitted: dict[tuple[str, str], Seam] = {}

    def seams(self, board: Board) -> list[Seam]:
        """All tab/blank seams of the board."""
        for ka, kb in (pairs := self._pairs(board)):
            if (ka, kb) not in self._fitted:
                self._fitted[ka, kb] = self._fit(self._curves[ka], self._curves[kb])
        return [self._fitted[pair] for pair in pairs]

    def _pairs(self, board: Board) -> list[tuple[str, str]]:
        """Side keys of tab and blank of the seams."""
        out = []
        for cell, p in board.cells.items():
            for d in STEP:
                q = board.cells.get(neighbour(cell, d))
                if q is None:
                    continue
                ka = f"{p.piece}/{p.side(d)}"
                kb = f"{q.piece}/{q.side((d + 2) % 4)}"
                tab, blank = self._curves.get(ka), self._curves.get(kb)
                if tab is None or tab.kind != sides_mod.TAB:
                    continue
                if blank is None or blank.kind != sides_mod.BLANK:
                    continue
                out.append((ka, kb))
        return out

    def fit_ahead(self, board: Board) -> None:
        """Fit all seams of the board that are not known yet, on all cores."""
        keys = [pair for pair in self._pairs(board) if pair not in self._fitted]
        chunks = [keys[i : i + 100] for i in range(0, len(keys), 100)]
        jobs = [[(self._curves[a], self._curves[b]) for a, b in chunk] for chunk in chunks]
        found = workers.in_workers(_match_seams, jobs, _match_params, (self._params,), 10)
        for (a, b), m in zip(keys, (m for part in found for m in part), strict=True):
            self._fitted[a, b] = self._seam(self._curves[a], self._curves[b], m)

    def _fit(self, tab: geometry.SideCurve, blank: geometry.SideCurve) -> Seam:
        m = geometry.match_pair(tab, blank, cKDTree(tab.points), self._params)
        return self._seam(tab, blank, m)

    def _seam(self, tab: geometry.SideCurve, blank: geometry.SideCurve, m) -> Seam:
        ps_t, ps_b = self._sides[tab.piece], self._sides[blank.piece]
        j = blank.index
        ends = np.array([ps_b.corners[j], ps_b.corners[(j + 1) % 4]])
        return Seam(tab.key, blank.key, seam_transform(ps_t, tab.index, ps_b, j, m), ends, m)


def solution_seams(
    board: Board, pieces: list[Piece], all_sides: list[PieceSides], params=None
) -> list[Seam]:
    """ICP alignment of every tab/blank seam of the board."""
    return SeamFitter(pieces, all_sides, params).seams(board)


def _wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi


def assemble(seams: list[Seam], pieces: list[str] | None = None) -> Assembly:
    """Poses of all pieces connected by the seams (the first piece is the anchor)."""
    ids = pieces or sorted(
        {s.tab.rsplit("/", 1)[0] for s in seams} | {s.blank.rsplit("/", 1)[0] for s in seams}
    )
    col = {pid: n for n, pid in enumerate(ids)}
    edges = []  # (tab piece, blank piece, phi, seam)
    for s in seams:
        a, b = s.tab.rsplit("/", 1)[0], s.blank.rsplit("/", 1)[0]
        # transform maps blank crop -> tab crop: pose_blank = pose_tab @ transform.
        phi = math.atan2(s.transform[1, 0], s.transform[0, 0])
        edges.append((col[a], col[b], phi, s))
    n = len(ids)

    # 1. Angles: spanning tree start, then Gauss-Newton on wrapped residuals.
    theta = np.full(n, np.nan)
    adjacency: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for a, b, phi, _ in edges:
        adjacency[a].append((b, phi))
        adjacency[b].append((a, -phi))
    for root in range(n):
        if not np.isnan(theta[root]):
            continue
        theta[root] = 0.0
        queue = deque([root])
        while queue:
            u = queue.popleft()
            for v, phi in adjacency[u]:
                if np.isnan(theta[v]):
                    theta[v] = theta[u] + phi
                    queue.append(v)
    if edges:
        rows = np.repeat(np.arange(len(edges)), 2)
        cols = np.array([[a, b] for a, b, _, _ in edges]).ravel()
        vals = np.tile([-1.0, 1.0], len(edges))
        jac = coo_matrix((vals, (rows, cols)), shape=(len(edges), n)).tocsr()
        phis = np.array([e[2] for e in edges])
        for _ in range(5):
            res = _wrap(theta[cols[1::2]] - theta[cols[0::2]] - phis)
            step = lsqr(jac, -res, atol=1e-12, btol=1e-12)[0]
            step -= step[0]  # gauge: the anchor's angle stays
            theta += step
            if np.abs(step).max() < 1e-9:
                break

    # 2. Translations: R_a (T c) + t_a = R_b c + t_b for both chord ends c of each seam.
    rot = [np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]) for t in theta]
    r_idx, c_idx, vals, rhs = [], [], [], []
    row = 0
    for a, b, _, s in edges:
        for c in s.ends:
            seen_a = rot[a] @ (s.transform[:2, :2] @ c + s.transform[:2, 2])
            seen_b = rot[b] @ c
            for k in range(2):
                r_idx += [row, row]
                c_idx += [2 * a + k, 2 * b + k]
                vals += [1.0, -1.0]
                rhs.append(seen_b[k] - seen_a[k])
                row += 1
    # Gauge: anchor at the origin.
    r_idx += [row, row + 1]
    c_idx += [0, 1]
    vals += [1.0, 1.0]
    rhs += [0.0, 0.0]
    row += 2
    mat = coo_matrix((vals, (r_idx, c_idx)), shape=(row, 2 * n)).tocsr()
    t = lsqr(mat, np.array(rhs), atol=1e-12, btol=1e-12)[0].reshape(n, 2)
    poses = {pid: Pose(float(theta[col[pid]]), t[col[pid]]) for pid in ids}

    residuals = {}
    for a, b, _, s in edges:
        pa, pb = poses[ids[a]].matrix(), poses[ids[b]].matrix()
        ends = np.column_stack([s.ends, np.ones(2)])
        d = (pa @ s.transform @ ends.T - pb @ ends.T)[:2]
        residuals[(s.tab, s.blank)] = float(np.sqrt(np.mean(np.sum(d**2, axis=0))))
    return Assembly(poses, seams, residuals)


def upright_angle(ps: PieceSides, rotation: int) -> float:
    """Matrix angle that turns the crop so that side 0 faces direction ``rotation``.

    Rotating the crop by angle_deg (counter-clockwise on screen, as in OpenCV) puts side 0 on
    top; every rotation step turns it 90 degrees clockwise. On screen (y down) a
    counter-clockwise turn by a is the matrix angle -a."""
    return -math.radians(ps.angle_deg - 90.0 * rotation)


def _mean_angle(angles: list[float]) -> float:
    return math.atan2(np.mean(np.sin(angles)), np.mean(np.cos(angles)))


def _turned(pose: Pose, delta: float) -> Pose:
    c, s = math.cos(delta), math.sin(delta)
    return Pose(pose.angle + delta, np.array([[c, -s], [s, c]]) @ pose.translation)


def align_to_board(assembly: Assembly, board: Board, all_sides: list[PieceSides]) -> Assembly:
    """Turn the whole assembly so that it lies like the board (up = row 0): every piece should
    have its side 0 facing its placement's direction; the mean deviation is removed."""
    sides_by_id = {ps.id: ps for ps in all_sides}
    deviations = [
        upright_angle(sides_by_id[p.piece], p.rotation) - assembly.poses[p.piece].angle
        for p in board.cells.values()
        if p.piece in assembly.poses
    ]
    if not deviations:
        return assembly
    delta = _mean_angle(deviations)
    poses = {pid: _turned(p, delta) for pid, p in assembly.poses.items()}
    return Assembly(poses, assembly.seams, assembly.residuals)


@dataclass
class Layout:
    """Poses of all pieces of a board in one plane, islands included: cell (r, c) has its centre
    near ((c + 0.5) * pitch[0], (r + 0.5) * pitch[1])."""

    poses: dict[str, Pose]  # crop -> plane
    centres: dict[Cell, np.ndarray]  # piece centres (mean of the corners) in the plane
    pitch: tuple[float, float]  # mean cell width and height, px
    placements: dict[Cell, Placement] = field(default_factory=dict)  # what was fitted
    residuals: dict[tuple[str, str], float] = field(default_factory=dict)  # as in ``Assembly``

    def cell_centre(self, cell: Cell) -> np.ndarray:
        """Where a piece on the cell lies or would lie, judged by the placed neighbours."""
        if cell in self.centres:
            return self.centres[cell]
        seen = [
            self.centres[n] - np.array([dc, dr]) * self.pitch
            for dr, dc in STEP.values()
            if (n := (cell[0] + dr, cell[1] + dc)) in self.centres
        ]
        return np.mean(seen, axis=0) if seen else self._grid_centre(cell)

    def _grid_centre(self, cell: Cell) -> np.ndarray:
        return np.array([cell[1] + 0.5, cell[0] + 0.5]) * self.pitch

    def pose(self, cell: Cell, placement: Placement, ps: PieceSides) -> Pose:
        """The fitted pose, or an estimate for a piece that was not part of the fit."""
        if self.placements.get(cell) == placement:
            return self.poses[placement.piece]
        angle = upright_angle(ps, placement.rotation)
        turned = _turned(Pose(0.0, ps.corners.mean(axis=0)), angle).translation
        return Pose(angle, self.cell_centre(cell) - turned)


def layout(board: Board, seams: list[Seam], all_sides: list[PieceSides]) -> Layout:
    """Fit all pieces of the board. Groups that are not connected by seams have no fitted
    position to each other; each is turned like the board and shifted onto the mean grid."""
    sides_by_id = {ps.id: ps for ps in all_sides}
    side_length = float(np.median([s.length for ps in all_sides for s in ps.sides]))
    if not board.cells:
        return Layout({}, {}, (side_length, side_length))
    assembly = assemble(seams, sorted(board.where))
    poses: dict[str, Pose] = {}
    groups = _connected(sorted(board.where), seams)
    for group in groups:
        delta = _mean_angle(
            [
                upright_angle(sides_by_id[pid], board.cells[board.where[pid]].rotation)
                - assembly.poses[pid].angle
                for pid in group
            ]
        )
        poses |= {pid: _turned(assembly.poses[pid], delta) for pid in group}

    def centre(pid: str) -> np.ndarray:
        m = poses[pid].matrix()
        return m[:2, :2] @ sides_by_id[pid].corners.mean(axis=0) + m[:2, 2]

    centres = {pid: centre(pid) for pid in poses}
    # Distances within a group; seams never join two groups.
    steps: tuple[list[float], list[float]] = ([], [])
    for s in seams:
        a, b = s.tab.rsplit("/", 1)[0], s.blank.rsplit("/", 1)[0]
        axis = 0 if board.where[a][0] == board.where[b][0] else 1
        steps[axis].append(abs(centres[a][axis] - centres[b][axis]))
    pitch = tuple(float(np.median(v)) if v else side_length for v in steps)
    out = Layout(poses, {}, pitch, dict(board.cells), assembly.residuals)
    for group in groups:
        shift = np.mean([out._grid_centre(board.where[p]) - centres[p] for p in group], axis=0)
        for pid in group:
            poses[pid] = Pose(poses[pid].angle, poses[pid].translation + shift)
            out.centres[board.where[pid]] = centres[pid] + shift
    return out


def _connected(pieces: list[str], seams: list[Seam]) -> list[list[str]]:
    """Groups of pieces joined by seams."""
    joined: dict[str, set[str]] = {pid: set() for pid in pieces}
    for s in seams:
        a, b = s.tab.rsplit("/", 1)[0], s.blank.rsplit("/", 1)[0]
        joined[a].add(b)
        joined[b].add(a)
    groups, seen = [], set()
    for root in pieces:
        if root in seen:
            continue
        seen.add(root)
        group = [root]
        for pid in group:  # grows while it is walked
            new = joined[pid] - seen
            seen |= new
            group += sorted(new)
        groups.append(group)
    return groups
