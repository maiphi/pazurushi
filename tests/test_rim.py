from pathlib import Path

import cv2
import numpy as np
import pytest
import synth

from pazurushi import puzzle, rim, segment
from pazurushi.cli import main

SIZE = (2480, 3508)
MIDDLE = (1240.0, 1754.0)
SETTINGS = puzzle.RimSettings()
PARAMS = rim.RimParams()


def scanner(shift=(0.0, 0.0), parallax=(0.0, 0.0), middle=MIDDLE) -> rim.Rim:
    return rim.Rim(2.2, 0.8, shift, parallax, middle, margin=1.0)


# Lens over the width of the bed; the same with images stored sideways, cropped to one side of the
# optical axis, or mirrored; a contact sensor; a sensor that looks at the bed at an angle.
SCANNERS = {
    "lens": scanner(parallax=(0.0066, 0.0)),
    "sideways": scanner(parallax=(0.0, 0.0045)),
    "cropped": scanner(shift=(9.0, 0.0), parallax=(0.0066, 0.0)),
    "contact": scanner(),
    "tilted": scanner(shift=(0.0, 4.0)),
}
TRUE = scanner(parallax=(0.0066, 0.0), middle=(1240.0, 300.0))


def draw(outlines: list[np.ndarray], brightness: float) -> np.ndarray:
    """Scan of pieces with a grey slanted cut edge; ``outlines`` are their cut contours."""
    s, (h, w) = 4, (600, 2480)
    img = np.full((h * s, w * s), 5, np.uint8)

    def fill(points: np.ndarray, value: float) -> None:
        cv2.fillPoly(img, [np.round((points + 0.5) * s - 0.5).astype(np.int32)], value)

    for outline in outlines:
        seen = outline - TRUE.shift_at(outline)
        # Everything between the bottom and the motif is cut edge.
        motif = inset(outline, TRUE.taper)
        for t in np.linspace(0, 1, 9):
            fill(inset(seen * t + outline * (1 - t), TRUE.taper * (1 - t)), 70)
        fill(motif, brightness)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def inset(outline: np.ndarray, distance: float) -> np.ndarray:
    tangent = np.roll(outline, -1, axis=0) - np.roll(outline, 1, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    return outline + distance * np.column_stack([-tangent[:, 1], tangent[:, 0]])


def outlines() -> list[np.ndarray]:
    kinds = ["tab", "blank", "tab", "blank"]
    return [
        synth.piece_outline(kinds, 190, 160, 0, (x, y))[0]
        for y in (150, 440)
        for x in range(150, 2400, 270)
    ]


def deviation(contour: np.ndarray, truth: np.ndarray) -> float:
    """99th percentile of the distance from the true outline."""
    closed = np.vstack([truth, truth[:1]]).astype(np.float32).reshape(-1, 1, 2)
    d = [abs(cv2.pointPolygonTest(closed, (float(x), float(y)), True)) for x, y in contour[::3]]
    return float(np.percentile(d, 99))


def edges(true: rim.Rim, n: int) -> list[tuple]:
    rng = np.random.default_rng(0)
    direction = np.arange(n) % 4
    points = rng.uniform((50, 50), (2430, 3450), (n, 2))
    depth = true.depth(direction, points) + rng.normal(0, 0.2, n)
    depth[: n // 20] += rng.uniform(3, 8, n // 20)  # dark motif next to the edge
    return [(d, *p, z) for d, p, z in zip(direction, points, depth, strict=True)]


def largest_error(fitted: rim.Rim, true: rim.Rim) -> float:
    corners = np.array([(x, y) for x in (0, SIZE[0]) for y in (0, SIZE[1])], float)
    return float(np.abs(fitted.shift_at(corners) - true.shift_at(corners)).max())


@pytest.mark.parametrize("name", SCANNERS)
def test_shift_is_recovered_for_any_scanner(name: str) -> None:
    fitted = rim.fit(edges(SCANNERS[name], 800), SIZE, 300, SETTINGS, PARAMS)
    assert largest_error(fitted, SCANNERS[name]) < 0.4
    # The motif starts at taper + blur, even if the two cannot be told apart.
    assert fitted.taper + fitted.blur == pytest.approx(3.0, abs=0.2)


def test_too_few_edges_are_an_error() -> None:
    with pytest.raises(rim.RimError):
        rim.fit([], SIZE, 300, SETTINGS, PARAMS)
    # All edges in one place say nothing about the rest of the scan.
    crowded = [(d, 100.0 + k, 100.0 + k, 3.0) for k in range(20) for d in range(4)]
    with pytest.raises(rim.RimError):
        rim.fit(crowded, SIZE, 300, SETTINGS, PARAMS)


def test_values_set_by_hand_are_kept() -> None:
    taper_mm = 2.6 * 25.4 / 300
    settings = puzzle.RimSettings(taper_mm=taper_mm, margin_mm=0.254)
    fitted = rim.fit(edges(SCANNERS["lens"], 800), SIZE, 300, settings, PARAMS)
    assert fitted.taper == pytest.approx(2.6)
    assert fitted.margin == pytest.approx(3.0)
    assert largest_error(fitted, SCANNERS["lens"]) < 1.0
    # With all of them no edges are needed.
    settings = puzzle.RimSettings(taper_mm=taper_mm, shift_mm=(0.0, 0.0), parallax=(0.0066, 0.0))
    fitted = rim.fit([], SIZE, 300, settings, PARAMS)
    assert largest_error(fitted, SCANNERS["lens"]) < 1e-6


@pytest.mark.parametrize("brightness", [200, 40])
def test_shape_no_longer_depends_on_the_position(brightness: int) -> None:
    truth = outlines()
    result = segment.segment_scan(draw(truth, brightness), "T1", segment.SegmentParams())
    assert len(result.pieces) == len(truth)
    corrected = segment.remove_rims(result, TRUE)
    before, after = [], []
    for old, new in zip(result.pieces, corrected.pieces, strict=True):
        origin = np.array(old.bbox[:2])
        nearest = min(truth, key=lambda t: np.linalg.norm(t.mean(0) - np.array(new.centroid)))
        before.append(deviation(old.contour + origin, nearest))
        after.append(deviation(new.contour + origin, nearest))
        # The crop shows nothing of the cut edge.
        core = np.vstack([nearest, nearest[:1]]).astype(np.float32).reshape(-1, 1, 2)
        depth = [
            cv2.pointPolygonTest(core, (float(x), float(y)), True)
            for x, y in (new.motif + origin)[::3]
        ]
        assert np.median(depth) > TRUE.taper + TRUE.blur
        assert np.percentile(depth, 1) > TRUE.taper - 0.5
    assert max(before) > 6
    # What remains is the offset of the segmented outline, about 0.5 px either way.
    assert max(after) < 2.0


def test_commands_measure_remove_and_remind(tmp_path: Path, capsys) -> None:
    cv2.imwrite(str(tmp_path / "A.png"), draw(outlines(), 200))
    toml = tmp_path / puzzle.PUZZLE_FILE
    base = 'name = "t"\npiece_count = 18\ndpi = 300\nscans = ["A.png"]\n'
    toml.write_text(base)
    pieces_json = tmp_path / "pieces" / segment.PIECES_FILE

    # The preview changes nothing.
    assert main(["rim", str(tmp_path)]) == 0
    assert "[rim]" in capsys.readouterr().out
    assert (tmp_path / "work" / "debug" / "rim.png").is_file()
    assert not pieces_json.exists()

    # Removed without being asked for.
    assert main(["segment", str(tmp_path)]) == 0
    assert "cut edge  removed" in capsys.readouterr().out
    assert main(["sides", str(tmp_path)]) == 0
    assert "warning:" not in capsys.readouterr().err

    toml.write_text(base + "[rim]\nmargin_mm = 0.2\n")
    assert main(["sides", str(tmp_path)]) == 0
    assert "[rim] in puzzle.toml has changed" in capsys.readouterr().err


def test_segment_stops_if_the_rim_cannot_be_measured(tmp_path: Path, capsys) -> None:
    cv2.imwrite(str(tmp_path / "A.png"), draw(outlines(), 40))
    toml = tmp_path / puzzle.PUZZLE_FILE
    base = 'name = "t"\npiece_count = 18\ndpi = 300\nscans = ["A.png"]\n'
    toml.write_text(base)
    assert main(["segment", str(tmp_path)]) == 1
    assert "cannot measure" in capsys.readouterr().err
    assert not (tmp_path / "pieces").exists()

    toml.write_text(base + "[rim]\nremove = false\n")
    assert main(["segment", str(tmp_path)]) == 0
    assert "cut edge  kept" in capsys.readouterr().out
