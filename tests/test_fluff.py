import numpy as np
from synth import grid_puzzle

from pazurushi import fluff
from pazurushi.sides import polygon_area


def piece() -> np.ndarray:
    outline, _ = grid_puzzle(3, 3, 100.0, seed=1)[1, 1]
    return outline


def with_fibre(contour: np.ndarray, length: float, width: float) -> np.ndarray:
    """The contour with a straight fibre at its rightmost point."""
    n = int(np.argmax(contour[:, 0]))
    contour = np.roll(contour, -n, axis=0)
    base = contour[0]
    out = [[0, -width / 2], [length, -width / 2], [length, width / 2], [0, width / 2]]
    return np.vstack([base + out, contour[1:]])


def test_fibre_is_cut_off_and_the_piece_stays() -> None:
    contour = piece()
    size = abs(polygon_area(contour)) ** 0.5
    dirty = with_fibre(contour, 0.15 * size, 0.03 * size)
    clean, parts = fluff.remove(dirty, size)
    assert parts == 1
    assert clean[:, 0].max() < contour[:, 0].max() + 0.02 * size
    assert abs(abs(polygon_area(clean)) - size**2) < 0.002 * size**2


def test_clean_piece_with_its_corners_is_not_touched() -> None:
    contour = piece()
    same, parts = fluff.remove(contour, abs(polygon_area(contour)) ** 0.5)
    assert parts == 0
    assert same is contour


def test_short_stub_stays() -> None:
    contour = piece()
    size = abs(polygon_area(contour)) ** 0.5
    dirty = with_fibre(contour, 0.02 * size, 0.03 * size)
    assert fluff.remove(dirty, size)[1] == 0
