import dataclasses

import numpy as np
import pytest
import synth

from pazurushi import segment, sides

PARAMS = sides.SidesParams()

CASES = [
    # kinds (top, right, bottom, left), angle, expected piece kind
    (["tab", "blank", "tab", "blank"], 0.0, sides.INTERIOR),
    (["tab", "tab", "blank", "blank"], 17.0, sides.INTERIOR),
    (["flat", "tab", "blank", "tab"], -8.0, sides.EDGE),
    (["flat", "flat", "tab", "blank"], 33.0, sides.CORNER),
    (["blank", "blank", "blank", "blank"], 44.0, sides.INTERIOR),
]


def analyze(kinds, angle, width=170.0, height=150.0):
    outline, corners = synth.piece_outline(kinds, width, height, angle, (250.0, 250.0))
    img = synth.render([outline])
    result = segment.segment_scan(img, "T", segment.SegmentParams())
    assert len(result.pieces) == 1
    piece = result.pieces[0]
    return piece, sides.analyze_piece(piece, PARAMS), corners


def cyclic_shift(found: list, expected: list) -> int | None:
    for k in range(4):
        if found == expected[k:] + expected[:k]:
            return k
    return None


@pytest.mark.parametrize(("kinds", "angle", "kind"), CASES)
def test_synthetic_piece(kinds, angle, kind) -> None:
    piece, ps, true_corners = analyze(kinds, angle)
    assert ps.kind == kind
    k = cyclic_shift([s.kind for s in ps.sides], kinds)
    assert k is not None, [s.kind for s in ps.sides]

    found = ps.corners + piece.bbox[:2]
    expected = np.roll(true_corners, -k, axis=0)
    np.testing.assert_allclose(found, expected, atol=0.5)

    # Rotating by angle_deg makes side 0 horizontal (left to right).
    chord = ps.corners[1] - ps.corners[0]
    t = np.radians(-ps.angle_deg)
    rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    x, y = rot @ chord
    assert x > 0
    assert abs(np.degrees(np.arctan2(y, x))) < 1.0


def test_side_lengths_and_depths() -> None:
    _, ps, _ = analyze(["tab", "blank", "flat", "blank"], 12.0, width=180.0, height=160.0)
    for s in ps.sides:
        assert s.length == pytest.approx(180.0 if abs(s.length - 180) < 10 else 160.0, abs=0.5)
        if s.kind == sides.FLAT:
            assert abs(s.depth) < 1.0
        elif s.kind == sides.TAB:
            assert s.depth > 0.2 * s.length
        else:
            assert s.depth < -0.2 * s.length


def test_side_frame_points_span_chord() -> None:
    piece, ps, _ = analyze(["tab", "blank", "tab", "blank"], 25.0)
    for i, s in enumerate(ps.sides):
        frame = sides.to_side_frame(
            sides.side_points(piece.contour, s.start, s.end), ps.corners[i], ps.corners[(i + 1) % 4]
        )
        assert frame[0, 0] == pytest.approx(0.0, abs=1.5)
        assert frame[-1, 0] == pytest.approx(s.length, abs=1.5)


def test_piece_kind() -> None:
    f, t, b = sides.FLAT, sides.TAB, sides.BLANK
    assert sides.piece_kind([t, b, t, b]) == sides.INTERIOR
    assert sides.piece_kind([f, b, t, b]) == sides.EDGE
    assert sides.piece_kind([b, f, f, t]) == sides.CORNER
    assert sides.piece_kind([f, t, f, b]) == sides.INVALID  # opposite flats
    assert sides.piece_kind([f, f, f, t]) == sides.INVALID


def test_expected_counts() -> None:
    c = sides.expected_counts(4, 6)
    assert (c[sides.CORNER], c[sides.EDGE], c[sides.INTERIOR]) == (4, 12, 8)
    assert c[sides.TAB] == c[sides.BLANK] == 38
    assert c[sides.FLAT] == 20


def test_expected_counts_of_a_section() -> None:
    # The upper right corner of a larger puzzle, like the grid of the largest one so far.
    c = sides.expected_counts(60, 76, frozenset({0, 1}))
    assert (c[sides.CORNER], c[sides.EDGE], c[sides.INTERIOR]) == (1, 134, 4425)
    assert c[sides.FLAT] == 136 and c[sides.JOINED] == 4 * 60 * 76 - 136
    assert sides.TAB not in c  # depends on the pieces next to the section
    c = sides.expected_counts(5, 7, frozenset())
    assert (c[sides.CORNER], c[sides.EDGE], c[sides.INTERIOR], c[sides.FLAT]) == (0, 0, 35, 0)
    c = sides.expected_counts(5, 7, frozenset({0, 2}))
    assert (c[sides.CORNER], c[sides.EDGE], c[sides.INTERIOR]) == (0, 14, 21)


def test_body_far_below_the_median_is_searched_again(monkeypatch: pytest.MonkeyPatch) -> None:
    piece, correct, _ = analyze(["tab", "blank", "tab", "blank"], 0.0)
    ids = ["a", "b", "c"]
    pieces = [dataclasses.replace(piece, id=i) for i in ids]
    center = correct.corners.mean(axis=0)
    small = dataclasses.replace(correct, corners=center + 0.7 * (correct.corners - center))
    calls = []

    def fake(p, params, min_body=0.0):
        calls.append((p.id, min_body))
        return dataclasses.replace(small if p.id == "b" and min_body == 0.0 else correct, id=p.id)

    monkeypatch.setattr(sides, "analyze_piece", fake)
    results, failed = sides.analyze_pieces(pieces, PARAMS)
    assert not failed
    assert [r.id for r in results] == ids
    assert all(np.allclose(r.corners, correct.corners) for r in results)
    assert [i for i, bound in calls if bound > 0] == ["b"]


def test_lower_bound_on_the_body_is_respected() -> None:
    piece, ps, _ = analyze(["tab", "blank", "tab", "blank"], 0.0)
    body = sides.polygon_area(ps.corners)
    again = sides.analyze_piece(piece, PARAMS, 0.9 * body)
    np.testing.assert_allclose(again.corners, ps.corners)
    with pytest.raises(sides.SidesError):
        sides.analyze_piece(piece, PARAMS, 1.5 * body)
