"""Phase 7: assemble a solution without a grid.

The solver only decides which pieces are neighbours. Here every piece gets a rigid pose (in the
coordinates of its crop: rotation and translation into a common plane) such that all seams of
the solution fit as well as possible, however wavy or slanted the cut lines are.

Each seam contributes the relative pose of its two pieces from the point-to-line ICP of
phase 4: the blank's side frame is mapped into the tab's by ``(x, y) -> (-x, -y)`` and then by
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
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr
from scipy.spatial import cKDTree

from puzzled import geometry
from puzzled import sides as sides_mod
from puzzled.board import STEP, Board, neighbour
from puzzled.segment import Piece
from puzzled.sides import PieceSides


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
    """Homogeneous transform from crop coordinates into the side frame used by phase 4."""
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


def solution_seams(
    board: Board, pieces: list[Piece], all_sides: list[PieceSides], params=None
) -> list[Seam]:
    """ICP alignment of every tab/blank seam of the board (recomputed, so that seams outside
    the stored candidates work as well)."""
    params = params or geometry.MatchParams()
    curves = {c.key: c for c in geometry.side_curves(pieces, all_sides, params)}
    sides_by_id = {ps.id: ps for ps in all_sides}
    out = []
    for cell, p in board.cells.items():
        for d in STEP:
            q = board.cells.get(neighbour(cell, d))
            if q is None:
                continue
            ka = f"{p.piece}/{p.side(d)}"
            kb = f"{q.piece}/{q.side((d + 2) % 4)}"
            if curves.get(ka) is None or curves[ka].kind != sides_mod.TAB:
                continue
            if curves.get(kb) is None or curves[kb].kind != sides_mod.BLANK:
                continue
            tab, blank = curves[ka], curves[kb]
            m = geometry.match_pair(tab, blank, cKDTree(tab.points), params)
            ps_t, ps_b = sides_by_id[tab.piece], sides_by_id[blank.piece]
            j = blank.index
            ends = np.array([ps_b.corners[j], ps_b.corners[(j + 1) % 4]])
            out.append(Seam(ka, kb, seam_transform(ps_t, tab.index, ps_b, j, m), ends, m))
    return out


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


def align_to_board(assembly: Assembly, board: Board, all_sides: list[PieceSides]) -> Assembly:
    """Turn the whole assembly so that it lies like the board (up = row 0): every piece should
    have its side 0 facing its placement's direction; the mean deviation is removed."""
    sides_by_id = {ps.id: ps for ps in all_sides}
    deviations = []
    for p in board.cells.values():
        if p.piece not in assembly.poses:
            continue
        # Rotating the crop by angle_deg (counter-clockwise on screen, as in OpenCV) puts side 0
        # on top; every rotation step turns it 90 degrees clockwise. On screen (y down) a
        # counter-clockwise turn by a is the matrix angle -a.
        wanted = -math.radians(sides_by_id[p.piece].angle_deg - 90.0 * p.rotation)
        deviations.append(wanted - assembly.poses[p.piece].angle)
    if not deviations:
        return assembly
    delta = math.atan2(np.mean(np.sin(deviations)), np.mean(np.cos(deviations)))
    c, s = math.cos(delta), math.sin(delta)
    rot = np.array([[c, -s], [s, c]])
    poses = {pid: Pose(p.angle + delta, rot @ p.translation) for pid, p in assembly.poses.items()}
    return Assembly(poses, assembly.seams, assembly.residuals)
