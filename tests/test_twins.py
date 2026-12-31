import math
from pathlib import Path

import numpy as np
import synth

from pazurushi import geometry, puzzle, segment, sides, twins


def cut_pieces(sections: int, seed: int = 5, noise: float = 0.15):
    """Interior pieces of a small die, cut ``sections`` times and laid down at any angle.
    Returns the pieces, their sides and the place of every piece in the die."""
    rng = np.random.default_rng(seed)
    grid = synth.grid_puzzle(4, 6, 110.0, seed=seed, vary=True)
    pieces, place = [], {}
    for section in range(sections):
        for cell, (outline, _) in sorted(grid.items()):
            t = rng.uniform(0, 2 * math.pi)
            rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
            contour = (outline - outline.mean(axis=0)) @ rot.T + 100.0
            contour = sides.resample(contour, 1.0)
            contour = contour + rng.normal(0, noise, contour.shape)
            pid = f"{section}-{cell[0]}{cell[1]}"
            pieces.append(segment.Piece(pid, "T", 1, (0, 0, 200, 200), (100, 100), 1, 1, contour))
            place[pid] = cell
    return pieces, [sides.analyze_piece(p, sides.SidesParams()) for p in pieces], place


def test_pieces_of_repeated_sections_are_twins() -> None:
    for sections in (2, 4):
        pieces, all_sides, place = cut_pieces(sections)
        found = twins.find(pieces, all_sides)
        # Similar corners may be taken for different ones, which leaves a few pieces out.
        complete = [others for others in found.of.values() if len(others) == sections - 1]
        assert len(complete) > 0.7 * len(pieces)
        kinds = {ps.id: [s.kind for s in ps.sides] for ps in all_sides}
        for piece, others in found.of.items():
            for twin, turn in others.items():
                assert place[twin] == place[piece]
                assert [kinds[twin][(i + turn) % 4] for i in range(4)] == kinds[piece]


def test_no_twins_without_repetition() -> None:
    pieces, all_sides, _ = cut_pieces(1)
    assert twins.find(pieces, all_sides).of == {}


def test_corresponding_sides_share_a_class_and_a_score() -> None:
    pieces, all_sides, _ = cut_pieces(2)
    classes = twins.find(pieces, all_sides).classes()
    params = geometry.MatchParams()
    matches = geometry.match_all(geometry.side_curves(pieces, all_sides, params), params, classes)
    scores: dict[tuple[str, str], set[float]] = {}
    for m in matches:
        key = (classes.get(m.tab, m.tab), classes.get(m.blank, m.blank))
        scores.setdefault(key, set()).add(m.score)
    assert len(scores) < 0.5 * len(matches)
    assert all(len(values) == 1 for values in scores.values())


def test_save_and_load(tmp_path: Path) -> None:
    pz = puzzle.Puzzle(root=tmp_path, name="t", piece_count=2, dpi=100, scans=())
    found = twins.Twins({"a": {"b": 3}, "b": {"a": 1}})
    twins.save(pz, found)
    assert twins.load(pz) == found
    assert found.classes()["b/3"] == found.classes()["a/0"] == "a/0"


def test_groups_with_false_twins_are_taken_apart() -> None:
    usual = [frozenset((2 * n, 2 * n + 1)) for n in range(9)]
    worst = {(2 * n, 2 * n + 1): 1.0 for n in range(9)}
    # Two pairs of true twins that differ in one tab, and three pieces that are no twins at all.
    worst |= {(a, b): 1.6 for a in (50, 51) for b in (52, 53)} | {(50, 51): 1.1, (52, 53): 0.9}
    worst |= {(60, 61): 2.4, (60, 62): 2.3, (61, 62): 2.8}
    # A damaged side in a group of the usual size.
    worst[70, 71] = 5.0
    groups = [*usual, frozenset((50, 51, 52, 53)), frozenset((60, 61, 62)), frozenset((70, 71))]
    genuine = {frozenset((50, 51)), frozenset((52, 53)), frozenset((70, 71))}
    assert set(twins._genuine(groups, worst, 1.75)) == {*usual, *genuine}
