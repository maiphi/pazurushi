import cv2
import numpy as np
import pytest
import synth

from pazurushi import rim, segment

TRUE = rim.Rim(parallax=0.0066, center=1240.0, taper=2.2, blur=0.8, residual=0.0, samples=0)
PARAMS = rim.RimParams()


def draw(outlines: list[np.ndarray], brightness: float) -> np.ndarray:
    """Scan of pieces with a grey slanted cut edge; ``outlines`` are their cut contours."""
    s, (h, w) = 4, (600, 2480)
    img = np.full((h * s, w * s), 5, np.uint8)

    def fill(points: np.ndarray, value: float) -> None:
        cv2.fillPoly(img, [np.round((points + 0.5) * s - 0.5).astype(np.int32)], value)

    for outline in outlines:
        seen = outline.copy()
        seen[:, 0] += TRUE.parallax * (TRUE.center - outline[:, 0])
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


def test_model_is_recovered_from_measured_edges() -> None:
    rng = np.random.default_rng(0)
    direction = rng.integers(0, 4, 800)
    x = rng.uniform(50, 2430, 800)
    depth = TRUE.depth(direction, x) + rng.normal(0, 0.2, 800)
    depth[:40] += rng.uniform(3, 8, 40)  # dark motif next to the edge
    fitted = rim.fit(list(zip(direction, x, depth, strict=True)), 2480, PARAMS)
    assert fitted is not None
    assert fitted.parallax == pytest.approx(TRUE.parallax, rel=0.05)
    assert fitted.center == pytest.approx(TRUE.center, abs=25)
    assert fitted.taper == pytest.approx(TRUE.taper, abs=0.2)


def test_too_few_edges_give_no_model() -> None:
    assert rim.fit([], 2480, PARAMS) is None
    assert rim.fit([(0, 100.0, 1.0)] * 500, 2480, PARAMS) is None


@pytest.mark.parametrize("brightness", [200, 40])
def test_shape_no_longer_depends_on_the_position(brightness: int) -> None:
    truth = outlines()
    result = segment.segment_scan(draw(truth, brightness), "T1", segment.SegmentParams())
    assert len(result.pieces) == len(truth)
    corrected = segment.remove_rims(result, TRUE, PARAMS)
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
