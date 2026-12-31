"""Pieces of a plain margin around the motif, such as the gold frame of the large maps.

Neither the reference image nor the colours along the seams tell these pieces apart, so the motif
inside is solved first (``solver.solve_in_stages``). The pieces with a flat side show what the
margin looks like: if nearly all of them have the same plain colour, every piece in that colour
belongs to it. Pieces that show some motif as well do not.
"""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from pazurushi.puzzle import Puzzle
from pazurushi.sides import PieceSides

# Colour distance (Delta E 76) from the margin's colour that still counts as plain. The gold of the
# box scans stays within 6 for 95 % of the pixels, and its lightness varies by 6 between scans.
MAX_DISTANCE = 12.0
# Share of a piece's pixels that must have the colour of the margin.
MIN_SHARE = 0.95
# Share of the pieces with a flat side that must be plain for the puzzle to have a margin.
MIN_FLAT_PIECES = 0.7
# Width of the outermost part of a piece that is ignored: rests of the cut edge, worn corners.
FRINGE_MM = 0.8


# Share from which on nobody sees any motif on a piece. Below, a trace on one tab may decide between
# two pieces of the same shape.
BLANK_SHARE = 0.995


def find(
    puzzle: Puzzle, all_sides: list[PieceSides], min_share: float = MIN_SHARE
) -> frozenset[str]:
    """Ids of the margin pieces; empty if the puzzle has no plain margin. ``min_share``: share of
    their pixels that must be plain."""
    size = 2 * round(puzzle.mm_to_px(FRINGE_MM)) + 1

    def colours(ps: PieceSides) -> np.ndarray:
        image = cv2.imread(str(puzzle.pieces_dir / f"{ps.id}.png"), cv2.IMREAD_UNCHANGED)
        inside = cv2.erode((image[:, :, 3] > 250).astype(np.uint8), np.ones((size, size), np.uint8))
        smooth = cv2.GaussianBlur(image[:, :, :3], (0, 0), 1.5).astype(np.float32) / 255.0
        return cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB)[inside > 0]

    def share(ps: PieceSides) -> float:
        pixels = colours(ps)
        if not len(pixels):
            return 0.0
        return float((np.linalg.norm(pixels - colour, axis=1) < MAX_DISTANCE).mean())

    flat = [ps for ps in all_sides if ps.flats]
    with ThreadPoolExecutor() as pool:
        medians = [np.median(c, axis=0) for c in pool.map(colours, flat) if len(c)]
        if not medians:
            return frozenset()
        colour = np.median(medians, axis=0)
        plain = [s >= MIN_SHARE for s in pool.map(share, flat)]
        if np.mean(plain) < MIN_FLAT_PIECES:
            return frozenset()
        shares = pool.map(share, all_sides)
        return frozenset(ps.id for ps, s in zip(all_sides, shares, strict=True) if s >= min_share)
