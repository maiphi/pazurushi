from pathlib import Path

import cv2
import numpy as np
import synth

from pazurushi import color, geometry, groundtruth, puzzle, segment, sides


def test_colour_separates_identical_shapes(tmp_path: Path) -> None:
    # All joints of the synthetic puzzle have the same shape, so geometry alone cannot tell
    # the true partner from other compatible sides; the motif continues across true seams only.
    # The default motif changes too fast for strips 6 px apart (grain 8 px), real ones do not.
    synth.puzzle_dir(tmp_path, grain=16)
    pz = puzzle.load(tmp_path)
    scan = segment.read_scan(pz.scans[0])
    result = segment.segment_scan(scan, "T1", segment.SegmentParams())
    segment.save(pz, [result], {"T1": scan})
    pieces = segment.load(pz)
    all_sides = [sides.analyze_piece(p, sides.SidesParams()) for p in pieces]
    assembled = cv2.imread(str(pz.ground_truth_dir / "assembled.png"))
    truth = groundtruth.solve(
        pz, pieces, all_sides, assembled, groundtruth.GroundTruthParams()
    ).pairs
    partner = {}
    for a, i, b, j in truth:
        partner[f"{a}/{i}"] = f"{b}/{j}"
        partner[f"{b}/{j}"] = f"{a}/{i}"

    mparams = geometry.MatchParams()
    matches = geometry.match_all(geometry.side_curves(pieces, all_sides, mparams), mparams)
    params = color.ColorParams()
    strips = color.side_strips(pz, pieces, all_sides, params)
    assert len(strips) == 2 * len(truth)

    features = {}
    for m in matches:
        f = color.compare(strips[m.tab], strips[m.blank], m, params)
        assert f is not None
        features[(m.tab, m.blank)] = f
    true_mgc = [f["mgc"] for (t, b), f in features.items() if partner[t] == b]
    false_mgc = [f["mgc"] for (t, b), f in features.items() if partner[t] != b]
    true_diff = [f["diff"] for (t, b), f in features.items() if partner[t] == b]
    false_diff = [f["diff"] for (t, b), f in features.items() if partner[t] != b]
    assert len(true_mgc) == len(truth)
    assert max(true_mgc) < 0.5 * min(false_mgc)
    assert max(true_diff) < min(false_diff)


def strip(lab: np.ndarray, piece: str, points: np.ndarray) -> color.SideStrip:
    return color.SideStrip(piece=piece, index=0, kind="tab", points=points, lab=lab)


def test_gradient_continuing_across_the_seam_is_compatible() -> None:
    # Lab colour depends linearly on the signed distance s across the seam (s > 0 in the blank's
    # piece). Strips at depths d0, d1 (px at 100 dpi): tab at s = -d0, -d1, blank at +d0, +d1.
    rng = np.random.default_rng(0)
    n = 100
    x = np.linspace(-40, 40, n)
    points = np.column_stack([x, np.zeros(n)])
    slope = np.array([1.5, -0.8, 0.5])
    base = np.column_stack([50 + 10 * np.sin(x / 7), 5 * np.cos(x / 5), np.zeros(n)])

    def lab(s):
        return base + s * slope + rng.normal(0, 0.3, (n, 3))

    params = color.ColorParams()
    d0, d1 = (d * 100 / 25.4 for d in params.depths_mm)
    tab = strip(np.stack([lab(-d0), lab(-d1)]).astype(np.float32), "A", points)
    # The blank's frame is the tab's negated (and traversed backwards).
    blank_points = -points[::-1]
    blank = strip(np.stack([lab(d0), lab(d1)])[:, ::-1].astype(np.float32), "B", blank_points)
    m = geometry.Match("A/0", "B/0", 0, 0, 0, 0, 0, angle_deg=0.0, shift=(0.0, 0.0))

    good = color.compare(tab, blank, m, params)
    shifted = strip(blank.lab + np.float32([8, 0, 0]), "B", blank_points)
    bad = color.compare(tab, shifted, m, params)
    assert good["overlap"] == n
    # Colour differs across the seam because of the gradient, but MGC explains it.
    assert good["diff"] > 5
    assert good["mgc"] < 3
    assert bad["mgc"] > 5 * good["mgc"]


def test_step_cost_stresses_a_small_place_with_a_large_step() -> None:
    from pazurushi.geometry import Match

    x = np.linspace(-50, 50, 101)
    points = np.column_stack([x, np.zeros_like(x)])
    plain = np.full((2, 101, 3), 50.0)
    trace = plain.copy()
    trace[:, 60:80] += 30.0
    rng = np.random.default_rng(0)
    noisy = plain + rng.normal(0, 3.0, plain.shape)
    m = Match("a/0", "b/0", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, (0.0, 0.0))

    def cost(other):
        return color.step_cost(
            strip(plain, "a", points),
            strip(other, "b", points[::-1] * -1),
            m,
            10,
            color.ColorParams(),
        )

    # The blank runs the other way: turned by half around, its samples lie on those of the tab.
    assert cost(plain) == 0.0
    assert cost(noisy) < 1.0
    assert cost(trace) > 4.0
