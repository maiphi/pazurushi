import cv2
import numpy as np
import pytest
import synth

from pazurushi import print_edge

DPI = 300.0
PARAMS = print_edge.PrintEdgeParams()
RIM = 5.0
GOLD, CARDBOARD = (110, 150, 170), (150, 130, 115)  # BGR


def scan(print_colour=GOLD, grey_part: bool = False):
    """A piece with a frayed cardboard rim: image, outline as segmented, edge of its print."""
    edge = synth.piece_outline(["tab", "blank", "tab", "blank"], 190, 160, 0, (150, 150))[0]
    rng = np.random.default_rng(1)
    edge = edge + 0.0
    fray = np.convolve(rng.normal(0, 4, len(edge)), np.ones(9) / 9, mode="same")
    outline = edge.copy()
    outward = edge - print_edge.inset(edge, 1.0)
    outline += (RIM + np.clip(fray, -3, 6))[:, None] * outward
    s = 4
    img = np.full((300 * s, 300 * s, 3), 6, np.uint8)
    for points, colour in ((outline, CARDBOARD), (edge, print_colour)):
        cv2.fillPoly(img, [np.round((points + 0.5) * s - 0.5).astype(np.int32)], colour)
    if grey_part:
        inside = np.zeros(img.shape[:2], np.uint8)
        cv2.fillPoly(inside, [np.round((edge + 0.5) * s - 0.5).astype(np.int32)], 1)
        inside[:, : 160 * s] = 0
        img[inside > 0] = CARDBOARD
    img = cv2.resize(img, (300, 300), interpolation=cv2.INTER_AREA).astype(np.int16)
    img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    return img, outline, edge


def distance(contour: np.ndarray, truth: np.ndarray) -> np.ndarray:
    closed = truth.astype(np.float32).reshape(-1, 1, 2)
    return np.array([cv2.pointPolygonTest(closed, (float(x), float(y)), True) for x, y in contour])


def learned() -> print_edge.ColourModel:
    img, outline, edge = scan()
    return print_edge.ColourModel(print_edge.count_colours(img, outline, edge, DPI, PARAMS))


@pytest.mark.parametrize("error", [-2.0, 0.0, 2.0])
def test_print_edge_is_found_under_a_frayed_rim(error: float) -> None:
    img, outline, edge = scan()
    # The rim model is off by a constant and follows the frayed outline.
    fibre = np.zeros(len(edge))
    fibre[20:26] = -3.0
    expected = print_edge.inset(edge, 1.0) - edge
    expected = edge + (error + fibre)[:, None] * expected
    found, depth = print_edge.find(img, expected, learned(), DPI, PARAMS)
    assert np.percentile(np.abs(distance(found, edge)), 95) < 1.0
    assert len(depth) > 0.8 * len(found)
    assert np.median(depth) == pytest.approx(-error, abs=0.6)


def test_print_like_cardboard_follows_the_expected_edge() -> None:
    img, _, edge = scan(grey_part=True)
    found, depth = print_edge.find(img, edge, learned(), DPI, PARAMS)
    grey = found[:, 0] > 175
    assert np.percentile(np.abs(distance(found[grey], edge)), 95) < 1.0
    assert len(depth) < 0.8 * len(found)
