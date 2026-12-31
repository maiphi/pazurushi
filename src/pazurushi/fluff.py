"""Fluff at the outlines: fibres and flakes of cardboard that hang on a piece in the scan.

A disc about as wide as half the neck of a tab reaches every place of a real piece except the very
corners. What it cannot reach and what still sticks out far is no part of the piece. On three
puzzles (150 to 4560 pieces) every outlier found this way was fluff. Lumps wider than the disc stay.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class FluffParams:
    # Radius of the disc relative to the size (root of the area) of a typical piece.
    radius: float = 0.05
    # How far fluff sticks out at least, relative to the radius. Corners of pieces stay below 0.65,
    # except for one in a hundred.
    least: float = 1.0
    # Where the outline leaves the reach of the disc, relative to the radius.
    start: float = 0.15
    # Pixels of the raster per pixel of the scan.
    scale: int = 2


def remove(
    contour: np.ndarray, size: float, params: FluffParams | None = None
) -> tuple[np.ndarray, int]:
    """The closed contour without fluff, and the number of parts cut off. ``size``: root of the area
    of a typical piece."""
    params = params or FluffParams()
    radius = params.radius * size
    border = int(np.ceil(radius)) + 3
    low = np.floor(contour.min(axis=0)) - border
    width, height = (np.ceil(contour.max(axis=0)) + border - low).astype(int) * params.scale
    mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(mask, [np.round((contour - low) * params.scale * 16).astype(np.int32)], 1, shift=4)
    centres = cv2.distanceTransform(mask, cv2.DIST_L2, 5) >= radius * params.scale
    if not centres.any():
        return contour, 0
    away = cv2.distanceTransform((~centres).astype(np.uint8), cv2.DIST_L2, 5) / params.scale
    at = np.round((contour - low) * params.scale).astype(int)
    out = away[at[:, 1], at[:, 0]] - radius
    beyond = out > params.start * radius
    if beyond.all() or out.max() <= params.least * radius:
        return contour, 0
    # Start the closed line where the disc reaches it, so that no part is split.
    first = int(np.argmin(beyond))
    beyond, out = np.roll(beyond, -first), np.roll(out, -first)
    keep = np.ones(len(contour), bool)
    changes = np.flatnonzero(np.diff(np.concatenate([[0], beyond.astype(int), [0]])))
    parts = 0
    for a, b in zip(changes[::2], changes[1::2], strict=True):
        if out[a:b].max() > params.least * radius:
            keep[a:b] = False
            parts += 1
    return contour[np.roll(keep, first)], parts
