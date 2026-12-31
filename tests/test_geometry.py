import math
from dataclasses import replace

import numpy as np
import pytest
import synth
from scipy.spatial import cKDTree

from pazurushi import geometry, segment, sides

PARAMS = geometry.MatchParams()


def curve(kind: str, shape: synth.TabShape, length=150.0, border=0, piece="A", index=0):
    prof = synth.side_profile(kind, length, shape, n=400)
    prof = np.vstack([prof, [[length, 0.0]]])
    prof[:, 0] -= length / 2
    pts = geometry.resample_open(prof, PARAMS.step_px)
    return geometry.SideCurve(
        piece=piece,
        index=index,
        kind=kind,
        length=length,
        border=border,
        points=pts,
        features=geometry.features(pts, length, kind),
    )


def test_exact_counterpart_matches_perfectly() -> None:
    shape = synth.TabShape(offset=0.05, radius=0.13)
    tab = curve("tab", shape, piece="A")
    blank = curve("blank", shape, piece="B")
    m = geometry.match_pair(tab, blank, cKDTree(tab.points), PARAMS)
    assert m.rms < 0.05
    assert m.corner_rms < 0.05
    assert abs(m.angle_deg) < 0.05
    np.testing.assert_allclose(tab.features, blank.features, atol=0.5)


def test_mirrored_offset_does_not_match() -> None:
    # Same shape but the bulb on the other side of the midpoint: ICP can slide it into place,
    # which the corner residual exposes.
    tab = curve("tab", synth.TabShape(offset=0.05), piece="A")
    blank = curve("blank", synth.TabShape(offset=-0.05), piece="B")
    m = geometry.match_pair(tab, blank, cKDTree(tab.points), PARAMS)
    assert m.corner_rms > 10.0
    assert m.score > 1.0


def grown(c: geometry.SideCurve, by: float) -> geometry.SideCurve:
    """The curve of a piece whose outline is too large by ``by`` px all around."""
    return replace(c, points=c.points + by * geometry._normals(c.points))


def test_constant_gap_is_told_from_a_wrong_shape() -> None:
    shape = synth.TabShape(offset=0.02)
    tab = grown(curve("tab", shape, piece="A"), 0.7)
    blank = grown(curve("blank", shape, piece="B"), 0.7)
    m = geometry.match_pair(tab, blank, cKDTree(tab.points), PARAMS, typical_gap=-1.4)
    assert m.gap == pytest.approx(-1.4, abs=0.1)
    assert m.rms < 0.1
    assert m.score < 0.2
    # The same gap counts as a deviation where the outlines are exact.
    assert geometry.rate(m.rms, m.gap, m.corner_rms, 0.0, PARAMS) > m.score + 0.2


def test_fibre_does_not_spoil_a_seam() -> None:
    shape = synth.TabShape(offset=0.02)
    tab = curve("tab", shape, piece="A")
    blank = curve("blank", shape, piece="B")
    points = blank.points.copy()
    start = len(points) // 3
    points[start : start + 15] += 5.0 * geometry._normals(points)[start : start + 15]
    m = geometry.match_pair(tab, replace(blank, points=points), cKDTree(tab.points), PARAMS)
    assert m.rms < 0.1
    assert abs(m.angle_deg) < 0.1
    assert m.max_dist > 3.0


def test_icp_recovers_small_misalignment() -> None:
    shape = synth.TabShape(offset=0.02)
    tab = curve("tab", shape, piece="A")
    blank = curve("blank", shape, piece="B")
    t = math.radians(1.5)
    rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    blank.points = blank.points @ rot.T + (1.0, -0.7)
    m = geometry.match_pair(tab, blank, cKDTree(tab.points), PARAMS)
    assert m.rms < 0.1


@pytest.mark.parametrize(
    ("tab_border", "blank_border", "ok"),
    [(0, 0, True), (-1, 1, True), (1, -1, True), (-1, -1, False), (0, 1, False)],
)
def test_border_compatibility(tab_border, blank_border, ok) -> None:
    tab = curve("tab", synth.TabShape(), border=tab_border, piece="A")
    blank = curve("blank", synth.TabShape(), border=blank_border, piece="B")
    assert geometry.compatible(tab, blank) == ok
    assert not geometry.compatible(blank, tab)


def test_synthetic_puzzle_is_matched() -> None:
    rows, cols, cell = 3, 4, 110.0
    grid = synth.grid_puzzle(rows, cols, cell, seed=11, vary=True)
    slot = 230
    rng = np.random.default_rng(12)
    outlines = []
    for (r, c), (outline, _) in sorted(grid.items()):
        center = np.array([(c + 0.5) * cell, (r + 0.5) * cell])
        t = math.radians(rng.uniform(-30, 30) + 90 * rng.integers(0, 4))
        rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
        target = np.array([(c + 0.5) * slot, (r + 0.5) * slot])
        outlines.append((outline - center) @ rot.T + target)
    img = synth.render(outlines, shape=(rows * slot, cols * slot))

    result = segment.segment_scan(img, "T", segment.SegmentParams())
    assert len(result.pieces) == rows * cols
    all_sides = [sides.analyze_piece(p, sides.SidesParams()) for p in result.pieces]
    cell_of = {p.id: divmod(k, cols) for k, p in enumerate(result.pieces)}

    curves = geometry.side_curves(result.pieces, all_sides, PARAMS)
    matches = geometry.match_all(curves, PARAMS)
    best = geometry.ranked(matches)
    joints = rows * (cols - 1) + cols * (rows - 1)
    tabs = [c for c in curves if c.kind == sides.TAB]
    assert len(tabs) == joints

    # Every tab's best candidate must be a blank on an adjacent cell, and the assignment must
    # be one-to-one (exact counterparts exist for all joints).
    chosen = {t.key: geometry.other(best[t.key][0], t.key) for t in tabs}
    assert len(set(chosen.values())) == joints
    for tab_key, blank_key in chosen.items():
        (ra, ca), (rb, cb) = cell_of[tab_key.split("/")[0]], cell_of[blank_key.split("/")[0]]
        assert abs(ra - rb) + abs(ca - cb) == 1, (tab_key, blank_key)
        assert best[tab_key][0].score < 1.0


def test_save_load_and_evaluate(tmp_path) -> None:
    from pazurushi import puzzle

    (tmp_path / "T.png").write_bytes(b"")
    pz = puzzle.Puzzle(root=tmp_path, name="t", piece_count=2, dpi=100, scans=())
    shape_a, shape_b = synth.TabShape(offset=0.04), synth.TabShape(offset=-0.03, radius=0.13)
    curves = [
        curve("tab", shape_a, piece="A", index=0),
        curve("tab", shape_b, piece="A", index=1),
        curve("blank", shape_a, piece="B", index=2),
        curve("blank", shape_b, piece="C", index=3),
    ]
    matches = geometry.match_all(curves, PARAMS)
    assert len(matches) == 4
    geometry.save(pz, matches, keep=1)
    loaded = geometry.load(pz)
    # Keeping the best candidate per side keeps exactly the two true pairs.
    assert {(m.tab, m.blank) for m in loaded} == {("A/0", "B/2"), ("A/1", "C/3")}

    ev = geometry.evaluate(matches, [("A", 0, "B", 2), ("A", 1, "C", 3)])
    assert ev.top(1) == 1.0
    assert ev.mutual_best == 2
    assert ev.false_mutual_best == 0


def test_coarse_pass_keeps_the_best_candidates() -> None:
    rng = np.random.default_rng(3)
    curves = []
    for n in range(40):
        shape = synth.TabShape.random(rng)
        length = rng.uniform(140, 160)
        curves.append(curve("tab", shape, length, piece=f"T{n}"))
        curves.append(curve("blank", shape, length + rng.normal(0, 1), piece=f"B{n}"))
    every = geometry.ranked(geometry.match_all(curves, replace(PARAMS, refine=0)))
    few = replace(PARAMS, preselect=20, refine=12, keep=4)
    matches = geometry.match_all(curves, few)
    assert len(matches) < 40 * 40
    chosen = geometry.ranked(matches)
    for key, matches in every.items():
        assert chosen[key][:4] == matches[:4]
    with pytest.raises(ValueError):
        geometry.match_all(curves, replace(PARAMS, refine=5, keep=20))
    with pytest.raises(ValueError):
        geometry.match_all(curves, replace(PARAMS, preselect=30, refine=40))


def test_best_pairs_of_rows_only():
    scores = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], np.float32)
    # Otherwise the best row of every column is kept, too.
    assert geometry._best_pairs(scores, 1).tolist() == [[True] * 3, [True, False, False]]
    only = geometry._best_pairs(scores, 1, rows_only=True)
    assert only.tolist() == [[True, False, False]] * 2
