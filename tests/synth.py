"""Synthetic jigsaw pieces for tests."""

import math

import cv2
import numpy as np


def side_profile(kind: str, length: float, n: int = 200) -> np.ndarray:
    """Side outline in the side frame (x along the chord 0..length, y outwards), end excluded.

    Tabs/blanks: straight shoulders, a neck and a round bulb (overhanging, like real pieces).
    """
    if kind == "flat":
        x = np.linspace(0.0, length, n, endpoint=False)
        return np.column_stack([x, np.zeros_like(x)])
    sign = 1.0 if kind == "tab" else -1.0
    neck = 0.07 * length
    radius = 0.11 * length
    neck_height = 0.06 * length
    cy = neck_height + math.sqrt(radius**2 - neck**2)
    mid = length / 2
    # Arc from the left neck top, around the far side, to the right neck top.
    a0 = math.atan2(neck_height - cy, -neck)
    a1 = math.atan2(neck_height - cy, neck) - 2 * math.pi
    arc_t = np.linspace(a0, a1, n)
    arc = np.column_stack([mid + radius * np.cos(arc_t), cy + radius * np.sin(arc_t)])
    pts = np.vstack(
        [
            np.column_stack([np.linspace(0, mid - neck, n // 2, endpoint=False), np.zeros(n // 2)]),
            np.column_stack([np.full(n // 4, mid - neck), np.linspace(0, neck_height, n // 4)]),
            arc,
            np.column_stack([np.full(n // 4, mid + neck), np.linspace(neck_height, 0, n // 4)]),
            np.column_stack(
                [np.linspace(mid + neck, length, n // 2, endpoint=False), np.zeros(n // 2)]
            ),
        ]
    )
    pts[:, 1] *= sign
    return pts


def piece_outline(
    kinds: list[str], width: float, height: float, angle_deg: float, center: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Closed outline (clockwise on screen) and the 4 body corners, in image coordinates.

    kinds are top, right, bottom, left before rotation; angle_deg rotates clockwise on screen.
    """
    corners = np.array(
        [
            [-width / 2, -height / 2],
            [width / 2, -height / 2],
            [width / 2, height / 2],
            [-width / 2, height / 2],
        ]
    )
    parts = []
    for i, kind in enumerate(kinds):
        a, b = corners[i], corners[(i + 1) % 4]
        d = b - a
        length = float(np.linalg.norm(d))
        u = d / length
        normal = np.array([u[1], -u[0]])
        prof = side_profile(kind, length)
        parts.append(a + prof[:, :1] * u + prof[:, 1:] * normal)
    outline = np.vstack(parts)
    t = math.radians(angle_deg)
    rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    return outline @ rot.T + center, corners @ rot.T + center


def render(outlines: list[np.ndarray], shape=(500, 500), seed: int = 0, ss: int = 8) -> np.ndarray:
    """Pieces on a noisy dark background, anti-aliased by exact supersampling.

    Pixel (i, j) has its centre at coordinates (j, i). cv2.fillPoly with LINE_AA is not used
    because it grows the shape by about half a pixel.
    """
    rng = np.random.default_rng(seed)
    h, w = shape
    img = rng.integers(1, 8, size=(h, w, 3)).astype(np.float64)
    shift = 4
    for k, outline in enumerate(outlines):
        big = np.zeros((h * ss, w * ss), np.uint8)
        # Original coordinate x maps to supersampled pixel centre ss * x + (ss - 1) / 2.
        pts = np.round((outline * ss + (ss - 1) / 2) * (1 << shift)).astype(np.int32)
        cv2.fillPoly(big, [pts], 1, lineType=cv2.LINE_8, shift=shift)
        coverage = big.reshape(h, ss, w, ss).mean(axis=(1, 3))[..., None]
        color = np.array([120 + (20 * k) % 100, 150, 180], np.float64)
        img = img * (1 - coverage) + color * coverage
    return np.round(img).astype(np.uint8)


def coverage(outline: np.ndarray, shape: tuple[int, int], ss: int = 8) -> np.ndarray:
    """Exact-ish area coverage (0..1) of a polygon per pixel, by supersampling."""
    h, w = shape
    shift = 4
    big = np.zeros((h * ss, w * ss), np.uint8)
    pts = np.round((outline * ss + (ss - 1) / 2) * (1 << shift)).astype(np.int32)
    cv2.fillPoly(big, [pts], 1, lineType=cv2.LINE_8, shift=shift)
    return big.reshape(h, ss, w, ss).mean(axis=(1, 3))


def motif(shape: tuple[int, int], seed: int = 0) -> np.ndarray:
    """Smooth random colour texture, bright enough to stand out from a black background."""
    rng = np.random.default_rng(seed)
    h, w = shape
    noise = rng.random((h // 8 + 2, w // 8 + 2, 3)).astype(np.float32)
    smooth = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    detail = cv2.GaussianBlur(rng.random((h, w, 3)).astype(np.float32), (0, 0), 1.5)
    return np.clip(60 + 150 * smooth + 60 * (detail - 0.5), 40, 255).astype(np.float32)


def grid_puzzle(rows: int, cols: int, cell: float, seed: int = 0):
    """Outlines (assembled coordinates, origin at the puzzle's top-left) of a rows x cols puzzle
    with consistent tabs and blanks. Returns {(r, c): (outline, kinds)}."""
    rng = np.random.default_rng(seed)
    # vertical[r][c]: joint below (r, c); horizontal[r][c]: joint right of (r, c). True: tab on
    # the first piece.
    vertical = rng.random((rows - 1, cols)) < 0.5
    horizontal = rng.random((rows, cols - 1)) < 0.5
    pieces = {}
    for r in range(rows):
        for c in range(cols):
            top = "flat" if r == 0 else ("blank" if vertical[r - 1, c] else "tab")
            bottom = "flat" if r == rows - 1 else ("tab" if vertical[r, c] else "blank")
            left = "flat" if c == 0 else ("blank" if horizontal[r, c - 1] else "tab")
            right = "flat" if c == cols - 1 else ("tab" if horizontal[r, c] else "blank")
            kinds = [top, right, bottom, left]
            center = ((c + 0.5) * cell, (r + 0.5) * cell)
            outline, _ = piece_outline(kinds, cell, cell, 0.0, center)
            pieces[(r, c)] = (outline, kinds)
    return pieces
