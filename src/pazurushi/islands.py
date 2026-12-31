"""Islands: groups of pieces that certainly belong together, joined and laid on the grid.

The greedy run of ``solver`` starts at one piece and never takes one back, so in a large puzzle an
early mistake spoils everything behind it. People start with what is easy to see instead, in many
places at once. The same is done here:

1. **Cores:** pieces whose seams are certain (``loops``) and form closed loops of four. Every closed
   curve has to keep the grid, so a wrong seam contradicts the others and shows.
2. **Joining:** two islands are joined when all their touching seams together speak for it, and
   clearly more than for any other position. Large islands need several good seams: a single wrong
   one would glue whole quarters of the puzzle together.
3. **Anchoring:** the islands are laid on the grid. The reference says where, and straight sides
   have to end up exactly on the border. If the reference is cut off, its rows and columns may be
   counted wrong, so nearby positions of the whole grid are compared as well. Without a reference
   an island has to reach two borders that meet in a corner.
4. **Docking:** islands that touch the anchored part only along seams that are hard to compare, for
   example where two stamps of the die meet, are tried in every position. That tabs meet blanks
   along a whole coast says a lot by itself. The reference has a say, and the outlines along the
   coast are measured for the best positions, as the pattern of tabs may repeat after a few rows.
5. **Growing:** the rest is joined to the anchored part, down to single pieces, as long as the best
   choice is clear.

What stays open is left to the solver. Evidence is measured in log-likelihood ratios against a
random pair of sides.
"""

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import numpy as np

from pazurushi import sides as sides_mod
from pazurushi.board import STEP, Board, Cell, Frame, Placement, Prior
from pazurushi.calibrate import PairScore
from pazurushi.loops import SideIndex

# Row, column and rotation of a piece; also a movement: turn by quarters, then shift.
Pose = tuple[int, int, int]


@dataclass(frozen=True)
class IslandParams:
    # Probability of the seams that form the cores.
    core: float = 0.95
    # Evidence for joining two islands and its lead over any other choice, step by step.
    steps: tuple[tuple[float, float], ...] = ((30, 10), (20, 8), (14, 6), (9, 5))
    # The same for joining to the anchored part, where the grid and the reference help.
    anchored_steps: tuple[tuple[float, float], ...] = ((20, 8), (12, 6), (8, 5), (6, 4))
    # Further steps for joining if there is no reference, so that the islands reach the borders.
    free_steps: tuple[tuple[float, float], ...] = ((8, 5), (6, 4), (5, 3), (4, 2.5))
    # Islands from this size on are only joined with this evidence in total and per seam, and with
    # so many touching seams.
    large: int = 9
    large_evidence: float = 30.0
    large_per_seam: float = 3.0
    large_seams: int = 5
    # Docking: smallest islands, step by step, as small ones could take the place of a large one
    # that has no contact yet. Least evidence and its lead over any other position.
    dock_sizes: tuple[int, ...] = (100, 30, 8)
    dock_evidence: float = 12.0
    dock_lead: float = 6.0
    # Share of the true seams that are not stored along a coast that is hard to compare.
    dock_unlisted: float = 0.5
    # Pieces of the island that do not fit there or of the anchored part that are in the way are
    # taken out: at most this share of the island, and the evidence each one costs.
    dock_clash: float = 0.03
    # Positions whose outlines are measured.
    dock_measured: int = 8
    # Evidence of a seam by its outlines: this much minus half the squared residual, relative to
    # the usual one, and at least ``worst``.
    dock_fit: float = 3.0
    clash_cost: float = 5.0
    # Only seams with this probability suggest a position.
    suggest: float = 0.02
    # Evidence of a seam that is not among the stored candidates: the share of true ones that are
    # not stored, as a logarithm.
    unlisted: float = -3.0
    # Lower limit for the evidence of a stored one.
    worst: float = -6.0
    # Positions of the grid tried around the one the reference suggests, in addition to those that
    # follow from the border, and the lead a moved one needs.
    max_shift: int = 2
    shift_lead: float = 10.0
    # An island is anchored if the reference prefers its position by this much.
    anchor_lead: float = 6.0


def moved(pose: Pose, by: Pose) -> Pose:
    """``by`` = (rows, columns, clockwise quarter turns); the turn about cell (0, 0) comes first."""
    r, c, rotation = pose
    for _ in range(by[2]):
        r, c = c, -r
    return r + by[0], c + by[1], (rotation + by[2]) % 4


class Islands:
    """All pieces in islands, at first every piece in its own. Pieces are numbers as in
    ``SideIndex``, and side s of piece p is 4 * p + s."""

    def __init__(
        self,
        kinds: dict[str, list[str]],
        scores: list[PairScore],
        frame: Frame,
        params: IslandParams | None = None,
        closeness: Callable[[str, str], float] | None = None,
    ):
        """``closeness``: residual of tab and blank relative to the usual one
        (``geometry.Closeness``)."""
        self.params = params or IslandParams()
        self.frame = frame
        self.closeness = closeness
        self.index = SideIndex(kinds)
        self.tabs = self.index.of([s.tab for s in scores])
        self.blanks = self.index.of([s.blank for s in scores])
        self.probability = np.array([s.probability for s in scores])
        code = {sides_mod.FLAT: 0, sides_mod.TAB: 1, sides_mod.BLANK: 2}
        self.kinds = [code[k] for k in self.index.kinds]
        self.count = len(self.index.pieces)
        # The LLR compare with the other stored candidates, which fit better than random sides.
        partners = max(self.kinds.count(2), 1)
        stored = max(len(scores) / max(self.kinds.count(1), 1), 1.0)
        bonus = math.log(max(partners / stored, 1.0))
        width = len(self.kinds)
        self._seams = {
            int(t) * width + int(b): max(s.llr + bonus, self.params.worst)
            for t, b, s in zip(self.tabs, self.blanks, scores, strict=True)
        }
        self.island = list(range(self.count))
        self.pose: list[Pose] = [(0, 0, 0)] * self.count
        self.members = {n: [n] for n in range(self.count)}
        self.cells: dict[int, dict[Cell, int]] = {n: {(0, 0): n} for n in range(self.count)}
        # The island that lies on the grid of the frame, and the reference in its position.
        self.anchor: int | None = None
        self.prior: Prior | None = None
        self.shift = (0, 0)

    # --- evidence ---

    def seam(self, a: int, b: int) -> float:
        """Evidence that two sides are neighbours."""
        ka, kb = self.kinds[a], self.kinds[b]
        if ka == 0 or kb == 0 or ka == kb:
            return -math.inf
        width = len(self.kinds)
        key = a * width + b if ka == 1 else b * width + a
        return self._seams.get(key, self.params.unlisted)

    def touching(self, a: int, b: int, by: Pose) -> tuple[float, int] | None:
        """Summed evidence and number of the seams between two islands if b is moved ``by``; None
        if they overlap."""
        occupied = self.cells[a]
        new = [(p, moved(self.pose[p], by)) for p in self.members[b]]
        if any(pose[:2] in occupied for _, pose in new):
            return None
        total, count = 0.0, 0
        for p, (r, c, rotation) in new:
            for d, (dr, dc) in STEP.items():
                q = occupied.get((r + dr, c + dc))
                if q is not None:
                    other = self.pose[q][2]
                    total += self.seam(4 * p + (d - rotation) % 4, 4 * q + (d + 2 - other) % 4)
                    count += 1
            if self.anchor == a and self.prior is not None:
                placement = Placement(self.index.pieces[p], rotation)
                if self.frame.contains((r, c)):
                    total += self.prior.llr((r, c), placement)
        return total, count

    def movement(self, a: int, b: int) -> Pose:
        """What brings the island of side b to its place if side b joins side a."""
        ra, ca, turn_a = self.pose[a // 4]
        d = (a % 4 + turn_a) % 4
        turn = (d + 2 - b % 4 - self.pose[b // 4][2]) % 4
        r, c, _ = moved(self.pose[b // 4], (0, 0, turn))
        return ra + STEP[d][0] - r, ca + STEP[d][1] - c, turn

    # --- constraints of the frame ---

    def _on_grid(self, poses: list[tuple[int, Pose]]) -> bool:
        """Pieces on their final cells: straight sides exactly on the border."""
        for p, (r, c, rotation) in poses:
            if not self.frame.contains((r, c)):
                return False
            outer = [d for d in self.frame.outer_edges((r, c)) if d in self.frame.border]
            for d in range(4):
                if (self.kinds[4 * p + (d - rotation) % 4] == 0) != (d in outer):
                    return False
        return True

    def _fits_somewhere(self, poses: list[tuple[int, Pose]]) -> bool:
        """Whether there is a position on the grid where the straight sides can be on the border."""
        lines: dict[int, set[int]] = defaultdict(set)
        for p, (r, c, rotation) in poses:
            for i in range(4):
                if self.kinds[4 * p + i] == 0:
                    d = (i + rotation) % 4
                    lines[d].add(r if d in (0, 2) else c)
        rows = [pose[0] for _, pose in poses]
        cols = [pose[1] for _, pose in poses]
        ends = {0: min(rows), 1: max(cols), 2: max(rows), 3: min(cols)}
        if any(line != {ends[d]} for d, line in lines.items()):
            return False
        height, width = ends[2] - ends[0] + 1, ends[1] - ends[3] + 1
        for turn in range(4):
            size = (height, width) if turn % 2 == 0 else (width, height)
            if size[0] > self.frame.rows or size[1] > self.frame.cols:
                continue
            if all((d + turn) % 4 in self.frame.border for d in lines):
                # Between two opposite borders lies the whole puzzle.
                full = (size[0] == self.frame.rows, size[1] == self.frame.cols)
                if (0 in lines and 2 in lines and not full[turn % 2]) or (
                    1 in lines and 3 in lines and not full[1 - turn % 2]
                ):
                    continue
                return True
        return False

    def allowed(self, a: int, b: int, by: Pose) -> bool:
        new = [(p, moved(self.pose[p], by)) for p in self.members[b]]
        if a == self.anchor:
            return self._on_grid(new)
        return self._fits_somewhere([(p, self.pose[p]) for p in self.members[a]] + new)

    # --- changes ---

    def join(self, a: int, b: int, by: Pose) -> None:
        for p in self.members.pop(b):
            pose = moved(self.pose[p], by)
            self.pose[p] = pose
            self.island[p] = a
            self.cells[a][pose[:2]] = p
            self.members[a].append(p)
        del self.cells[b]

    def _ordered(self, a: int, b: int) -> tuple[int, int]:
        """Sides a and b so that the island of b is the one to move: the anchored one stays, and
        otherwise the larger one."""

        def rank(side: int) -> tuple[bool, int, int]:
            n = self.island[side // 4]
            return n == self.anchor, len(self.members[n]), -n

        return (a, b) if rank(a) >= rank(b) else (b, a)

    def _strong(self, a: int, b: int, evidence: float, seams: int) -> bool:
        """Whether the evidence suffices for the size of the islands."""
        p = self.params
        if min(len(self.members[a]), len(self.members[b])) < p.large:
            return True
        return (
            seams >= p.large_seams
            and evidence >= p.large_evidence
            and evidence >= p.large_per_seam * seams
        )

    def build_cores(self) -> None:
        """Join pieces along certain seams that are part of a completely certain loop."""
        partner: dict[int, int] = {}
        for k in np.flatnonzero(self.probability > self.params.core):
            t, b = int(self.tabs[k]), int(self.blanks[k])
            partner[t], partner[b] = b, t
        loops: Counter[tuple[int, int]] = Counter()
        for start in partner:
            side, walk = start, []
            for _ in range(4):
                if side not in partner:
                    break
                walk.append(side)
                other = partner[side]
                side = other // 4 * 4 + (other + 1) % 4
            if len(walk) == 4 and side == start and start == min(walk):
                loops.update((min(s, partner[s]), max(s, partner[s])) for s in walk)
        # Seams with loops on both sides first.
        for (s, t), _ in sorted(loops.items(), key=lambda item: (-item[1], item[0])):
            s, t = self._ordered(s, t)
            a, b = self.island[s // 4], self.island[t // 4]
            if a == b:
                continue
            # Large groups may fit displaced by a few cells as well. They are left to ``merge``,
            # which compares the possible positions.
            if min(len(self.members[a]), len(self.members[b])) >= self.params.large:
                continue
            by = self.movement(s, t)
            found = self.touching(a, b, by)
            if found is None or found[0] < 0:
                continue
            if self.allowed(a, b, by):
                self.join(a, b, by)

    def merge(self, steps: tuple[tuple[float, float], ...], anchored_only: bool = False) -> None:
        """Join islands on the evidence of all their touching seams, the clearest cases first."""
        suggested = [
            (int(self.tabs[k]), int(self.blanks[k]))
            for k in np.flatnonzero(self.probability > self.params.suggest)
        ]
        for least, lead in steps:
            while self._merge_round(suggested, least, lead, anchored_only):
                pass

    def _merge_round(
        self, suggested: list[tuple[int, int]], least: float, lead: float, anchored_only: bool
    ) -> int:
        proposals = set()
        for t, b in suggested:
            if self.island[t // 4] == self.island[b // 4]:
                continue
            s, o = self._ordered(t, b)
            a = self.island[s // 4]
            if anchored_only and a != self.anchor:
                continue
            proposals.add((a, self.island[o // 4], self.movement(s, o)))
        rated = []
        for a, b, by in proposals:
            found = self.touching(a, b, by)
            if found is not None and found[0] > least - lead:
                rated.append((*found, a, b, by))
        rated.sort(key=lambda x: (-x[0], x[2:]))
        # Other positions of the same island, and other islands for the same cells.
        positions: dict[int, list] = defaultdict(list)
        claims: dict[tuple[int, Cell], list] = defaultdict(list)
        for evidence, _, a, b, by in rated:
            positions[b].append((evidence, a, by))
            for p in self.members[b]:
                claims[a, moved(self.pose[p], by)[:2]].append((evidence, b, by))
        joined = 0
        touched: set[int] = set()
        for evidence, seams, a, b, by in rated:
            if evidence < least:
                break
            if a in touched or b in touched or not self._strong(a, b, evidence, seams):
                continue
            if any(e > evidence - lead and (x, y) != (a, by) for e, x, y in positions[b]):
                continue
            if any(
                e > evidence - lead and (x, y) != (b, by)
                for p in self.members[b]
                for e, x, y in claims[a, moved(self.pose[p], by)[:2]]
            ):
                continue
            if not self.allowed(a, b, by):
                continue
            self.join(a, b, by)
            joined += 1
            touched.add(b)
            # The proposals for a stay right, but for small islands the evidence has changed much.
            if len(self.members[a]) < 50:
                touched.add(a)
        return joined

    # --- docking ---

    def dock(self, size: int) -> int:
        """Join whole islands of at least this size to the anchored part, the largest first. Returns
        how many."""
        joined = 0
        for n in sorted(self.members, key=lambda n: (-len(self.members[n]), n)):
            if len(self.members[n]) < size:
                break
            if n == self.anchor:
                continue
            rated = sorted(self._docking_places(n), reverse=True)
            if not rated or rated[0][0] < self.params.dock_evidence:
                continue
            if len(rated) > 1 and rated[0][0] - rated[1][0] < self.params.dock_lead:
                continue
            by = rated[0][1]
            for group in self._misfits(n, by, self._spare(n)):
                for p in group:
                    self._take_out(p)
            self.join(self.anchor, n, by)
            joined += 1
        return joined

    def _docking_places(self, n: int) -> list[tuple[float, Pose]]:
        """Movements that bring an island next to the anchored part, with their evidence."""
        spare = self._spare(n)
        out = []
        for turn in range(4):
            poses = [moved(self.pose[p], (0, 0, turn)) for p in self.members[n]]
            # A few wrong pieces may stick out.
            rows, cols = (sorted(q[k] for q in poses)[spare : -spare or None] for k in (0, 1))
            for r in range(-rows[0], self.frame.rows - rows[-1]):
                for c in range(-cols[0], self.frame.cols - cols[-1]):
                    bad = self._misfits(n, (r, c, turn), spare)
                    if bad is None:
                        continue
                    evidence = self._coast(n, (r, c, turn), bad[0])
                    evidence -= (len(bad[0]) + len(bad[1])) * self.params.clash_cost
                    if evidence > 0:
                        out.append(
                            (evidence + self._by_reference(n, (r, c, turn), bad[0]), (r, c, turn))
                        )
        if self.closeness is None:
            return out
        best = sorted(out, reverse=True)[: self.params.dock_measured]
        return [(evidence + self._by_outlines(n, by, spare), by) for evidence, by in best]

    def _by_reference(self, n: int, by: Pose, without: list[int]) -> float:
        if self.prior is None:
            return 0.0
        poses = [(p, moved(self.pose[p], by)) for p in self.members[n] if p not in without]
        return sum(
            max(self.prior.llr(q[:2], Placement(self.index.pieces[p], q[2])), self.params.worst)
            for p, q in poses
        )

    def _by_outlines(self, n: int, by: Pose, spare: int) -> float:
        without = self._misfits(n, by, spare)[0]
        p = self.params
        return sum(
            max(p.dock_fit - self.closeness(self.index.key(a), self.index.key(b)) ** 2 / 2, p.worst)
            for a, b in self._coast_seams(n, by, without)
        )

    def _spare(self, n: int) -> int:
        """How many pieces may be wrong when an island is docked."""
        return max(1, int(self.params.dock_clash * len(self.members[n])))

    def _misfits(self, n: int, by: Pose, limit: int) -> tuple[list[int], list[int]] | None:
        """Pieces of an island that cannot be where the movement puts them, and pieces of the
        anchored part in its way; None if these are more than ``limit``."""
        occupied = self.cells[self.anchor]
        own, others = [], []
        for p in self.members[n]:
            r, c, rotation = self.pose[p]
            for _ in range(by[2]):
                r, c = c, -r
            r, c = r + by[0], c + by[1]
            if (r, c) in occupied:
                others.append(occupied[r, c])
            elif not self._on_grid([(p, (r, c, (rotation + by[2]) % 4))]):
                own.append(p)
            else:
                continue
            if len(own) + len(others) > limit:
                return None
        return own, others

    def _coast(self, n: int, by: Pose, without: list[int]) -> float:
        """Evidence of all seams between the anchored part and an island moved next to it, for a
        coast that is easy or hard to compare, whichever explains it better."""
        p = self.params
        seams = self._coast_seams(n, by, without)
        if seams is None:
            return -math.inf
        width = len(self.kinds)
        found = [self._seams.get(a * width + b) for a, b in seams]
        stored = [v for v in found if v is not None]
        listed, missing = len(stored), len(found) - len(stored)
        # Every other random seam would join two tabs or two blanks.
        total = sum(stored) + len(found) * math.log(2)
        easy = total + missing * p.unlisted
        hard = total + listed * math.log(1 - p.dock_unlisted) + missing * math.log(p.dock_unlisted)
        return max(easy, hard)

    def _coast_seams(self, n: int, by: Pose, without: list[int]) -> list[tuple[int, int]] | None:
        """Tab and blank of all seams between the anchored part and an island moved next to it;
        None if one of them joins other kinds of sides."""
        occupied = self.cells[self.anchor]
        new = {moved(self.pose[q], by)[:2]: q for q in self.members[n] if q not in without}
        out = []
        for (r, c), piece in new.items():
            rotation = self.pose[piece][2] + by[2]
            for d, (dr, dc) in STEP.items():
                cell = (r + dr, c + dc)
                other = occupied.get(cell)
                if other is None or cell in new:
                    continue
                a = 4 * piece + (d - rotation) % 4
                b = 4 * other + (d + 2 - self.pose[other][2]) % 4
                ka, kb = self.kinds[a], self.kinds[b]
                if ka == 0 or kb == 0 or ka == kb:
                    return None
                out.append((a, b) if ka == 1 else (b, a))
        return out

    def _take_out(self, p: int) -> None:
        """Make a piece an island of its own again."""
        n = self.island[p]
        self.members[n].remove(p)
        del self.cells[n][self.pose[p][:2]]
        # Islands are named after one of their pieces; the name may still be in use.
        name = p if p not in self.members else max(self.members) + self.count
        self.island[p] = name
        self.pose[p] = (0, 0, 0)
        self.members[name] = [p]
        self.cells[name] = {(0, 0): p}

    # --- anchoring ---

    def _positions(self, n: int, prior: Prior) -> list[Pose]:
        """Movements the located pieces of an island vote for, most votes first."""
        votes: Counter[Pose] = Counter()
        for p in self.members[n]:
            located = prior.located.get(self.index.pieces[p])
            if located is None:
                continue
            turn = (located.rotation - self.pose[p][2]) % 4
            r, c, _ = moved(self.pose[p], (0, 0, turn))
            votes[located.cell[0] - r, located.cell[1] - c, turn] += 1
        return [by for by, _ in votes.most_common(5)]

    def _anchored_llr(self, n: int, by: Pose, prior: Prior) -> float:
        poses = [(p, moved(self.pose[p], by)) for p in self.members[n]]
        if not self._on_grid(poses):
            return -math.inf
        return sum(
            prior.llr(pose[:2], Placement(self.index.pieces[p], pose[2])) for p, pose in poses
        )

    def _best_position(self, n: int, prior: Prior) -> tuple[float, Pose] | None:
        """Best movement onto the grid with its lead over the second best (or over nothing)."""
        rated = sorted(
            ((self._anchored_llr(n, by, prior), by) for by in self._positions(n, prior)),
            reverse=True,
        )
        rated = [r for r in rated if r[0] > -math.inf]
        if not rated:
            return None
        second = max(rated[1][0], 0.0) if len(rated) > 1 else 0.0
        return rated[0][0] - second, rated[0][1]

    def lay_on_grid(self, prior: Prior | None) -> bool:
        """Anchor the islands. Without a reference only the largest one whose straight sides fix its
        position. Returns whether there is an anchored part."""
        order = sorted(
            (n for n, m in self.members.items() if len(m) > 1),
            key=lambda n: (-len(self.members[n]), n),
        )
        if not order:
            return False
        if prior is None or not prior.located:
            for n in order:
                by = self._position_by_border(n)
                if by is not None:
                    self._move(n, by)
                    self.anchor = n
                    return True
            return False
        reach = range(-self.params.max_shift, self.params.max_shift + 1)
        rated = []
        near = {(r, c) for r in reach for c in reach}
        for shift in sorted(near | self._shifts_by_border(order, prior)):
            there = prior.shifted(*shift, self.frame) if shift != (0, 0) else prior
            best = [self._best_position(n, there) for n in order]
            total = sum(max(b[0], 0.0) for b in best if b is not None)
            rated.append((total - (self.params.shift_lead if shift != (0, 0) else 0.0), shift))
        _, self.shift = max(rated, key=lambda x: (x[0], -abs(x[1][0]) - abs(x[1][1])))
        if self.shift != (0, 0):
            prior = prior.shifted(*self.shift, self.frame)
        self.prior = prior
        for n in order:
            best = self._best_position(n, prior)
            if best is None or best[0] < self.params.anchor_lead:
                continue
            if self.anchor is None:
                self._move(n, best[1])
                self.anchor = n
                continue
            found = self.touching(self.anchor, n, best[1])
            # The seams to the anchored part have a say as well.
            if found is not None and found[0] > 0:
                self.join(self.anchor, n, best[1])
        return self.anchor is not None

    def _shifts_by_border(self, order: list[int], prior: Prior) -> set[Cell]:
        """How far the reference is off according to the islands whose straight sides fix their
        position. If the picture is cropped, its rows and columns are counted wrong."""
        out = set()
        for n in order[:10]:
            located = [
                (p, prior.located[self.index.pieces[p]])
                for p in self.members[n]
                if self.index.pieces[p] in prior.located
            ]
            if not located:
                continue
            turns = Counter((there.rotation - self.pose[p][2]) % 4 for p, there in located)
            turn = turns.most_common(1)[0][0]
            by = self._position_by_border(n, (turn,))
            if by is None:
                continue
            votes: Counter[Cell] = Counter()
            for p, there in located:
                r, c, rotation = moved(self.pose[p], by)
                if rotation == there.rotation:
                    votes[r - there.cell[0], c - there.cell[1]] += 1
            out.add(votes.most_common(1)[0][0])
        return out

    def _move(self, n: int, by: Pose) -> None:
        self.cells[n] = {}
        for p in self.members[n]:
            self.pose[p] = moved(self.pose[p], by)
            self.cells[n][self.pose[p][:2]] = p

    def _position_by_border(self, n: int, turns: Iterable[int] = range(4)) -> Pose | None:
        """The first movement onto the grid, if straight sides leave no other in its rotation."""
        for turn in turns:
            poses = [(p, moved(self.pose[p], (0, 0, turn))) for p in self.members[n]]
            lines: dict[int, int] = {}
            for p, (r, c, rotation) in poses:
                for i in range(4):
                    if self.kinds[4 * p + i] == 0:
                        d = (i + rotation) % 4
                        lines[d] = r if d in (0, 2) else c
            if not ({0, 2} & lines.keys() and {1, 3} & lines.keys()):
                continue
            row = -lines[0] if 0 in lines else self.frame.rows - 1 - lines[2]
            col = -lines[3] if 3 in lines else self.frame.cols - 1 - lines[1]
            by = (row, col, turn)
            if self._on_grid([(p, moved(self.pose[p], by)) for p in self.members[n]]):
                return by
        return None

    # --- result ---

    def placements(self) -> dict[Cell, Placement]:
        """The anchored part."""
        if self.anchor is None:
            return {}
        return {
            (r, c): Placement(self.index.pieces[p], rotation)
            for p in self.members[self.anchor]
            for r, c, rotation in [self.pose[p]]
        }

    def sizes(self) -> list[int]:
        """Sizes of the islands with more than one piece, largest first."""
        return sorted((len(m) for m in self.members.values() if len(m) > 1), reverse=True)


@dataclass
class Built:
    """What ``build`` found, for the solver and the report."""

    placements: dict[Cell, Placement]
    shift: tuple[int, int]
    # Island sizes after the cores and after joining.
    cores: list[int] = field(default_factory=list)
    joined: list[int] = field(default_factory=list)
    anchored: int = 0


def build(
    board: Board,
    scores: list[PairScore],
    params: IslandParams | None = None,
    closeness: Callable[[str, str], float] | None = None,
) -> Built:
    """Islands of the puzzle on the grid of ``board``, whose cells are not used."""
    params = params or IslandParams()
    islands = Islands(board.kinds, scores, board.frame, params, closeness)
    islands.build_cores()
    cores = islands.sizes()
    islands.merge(params.steps)
    if board.prior is None or not board.prior.located:
        islands.merge(params.free_steps)
    joined = islands.sizes()
    if not islands.lay_on_grid(board.prior):
        return Built({}, (0, 0), cores, joined)
    anchored = len(islands.members[islands.anchor])
    islands.merge(params.anchored_steps, anchored_only=True)
    for size in params.dock_sizes:
        while islands.dock(size):
            islands.merge(params.anchored_steps, anchored_only=True)
    return Built(islands.placements(), islands.shift, cores, joined, anchored)
