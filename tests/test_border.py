import numpy as np
import pytest
from synth import grid_puzzle

from pazurushi import border, sides
from pazurushi.segment import Piece


def line(start, end, n=50):
    return np.linspace(start, end, n)


def test_step_and_kink_of_two_lines() -> None:
    step, kink = border.step_and_kink(line((0, 0), (-50, 0)), line((2, 1.5), (52, 1.5)))
    assert abs(step) == pytest.approx(1.5, abs=1e-6)
    assert kink == pytest.approx(0, abs=1e-6)
    tilted = line((0, 0), (50 * np.cos(0.02), 50 * np.sin(0.02)))
    step, kink = border.step_and_kink(line((0, 0), (-50, 0)), tilted)
    assert abs(step) < 0.05
    assert abs(kink) == pytest.approx(np.degrees(0.02), abs=1e-3)


def test_true_neighbours_continue_the_border_and_others_do_not() -> None:
    outlines = grid_puzzle(3, 4, 100.0, seed=3)
    pieces = []
    for (r, c), (outline, _) in outlines.items():
        points = outline.copy()
        if (r, c) == (0, 2):
            # Trimmed differently: this piece is higher than its neighbours.
            points[points[:, 1] < 1.0, 1] -= 4.0
        contour = sides.resample(points, 1.0)
        pieces.append(Piece(f"{r}-{c}", "t", 0, (0, 0, 0, 0), (0, 0), 0.0, 0.0, contour))
    found, _ = sides.analyze_pieces(pieces, sides.SidesParams())
    kinds = {f"{ps.id}/{i}": s.kind for ps in found for i, s in enumerate(ps.sides)}

    def seam(a, b):
        # The side that follows the straight upper one of a, and the one before that of b.
        of = {ps.id: ps for ps in found}
        top = next(
            i
            for i in range(4)
            if of[a].sides[i].kind == "flat" and np.ptp(of[a].corners[[i, (i + 1) % 4], 1]) < 5
        )
        other = next(
            i
            for i in range(4)
            if of[b].sides[i].kind == "flat" and np.ptp(of[b].corners[[i, (i + 1) % 4], 1]) < 5
        )
        keys = f"{a}/{(top + 1) % 4}", f"{b}/{(other - 1) % 4}"
        return keys if kinds[keys[0]] == "tab" else keys[::-1]

    even, step, inner = border.measure(
        pieces, found, [seam("0-0", "0-1"), seam("0-1", "0-2"), ("1-1/0", "1-2/0")]
    )
    assert abs(even[0]) < 0.3 and abs(even[1]) < 0.5
    assert abs(step[0]) == pytest.approx(4.0, abs=0.4)
    assert np.isnan(inner).all()


def test_rating_is_learned_from_certain_seams() -> None:
    rng = np.random.default_rng(0)
    true = rng.normal(0, (0.5, 0.2), (60, 2))
    wrong = rng.normal(0, (15, 2), (400, 2))
    # Some wrong seams among the certain ones.
    measured = np.vstack([true, wrong, [[np.nan, np.nan]]])
    sure = np.arange(len(measured)) < 65
    rated = border.rate(measured, sure)
    assert np.median(rated[:60]) > 4
    assert np.median(rated[60:460]) < -4
    assert rated.min() >= np.log(border.BorderParams.damaged) - 1e-9
    assert rated[-1] == 0


def test_too_few_certain_seams_say_nothing() -> None:
    measured = np.random.default_rng(1).normal(0, 1, (100, 2))
    assert (border.rate(measured, np.arange(100) < 5) == 0).all()
