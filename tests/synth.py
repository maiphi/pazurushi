"""Synthetic jigsaw pieces for tests."""

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class TabShape:
    """Joint shape as seen from the tab's piece, in fractions of the side length."""

    neck: float = 0.07  # half width of the neck
    radius: float = 0.11  # bulb radius
    neck_height: float = 0.06  # height of the straight neck
    offset: float = 0.0  # bulb centre relative to the chord midpoint

    @staticmethod
    def random(rng: np.random.Generator) -> "TabShape":
        return TabShape(
            neck=rng.uniform(0.06, 0.09),
            radius=rng.uniform(0.10, 0.14),
            neck_height=rng.uniform(0.03, 0.08),
            offset=rng.uniform(-0.06, 0.06),
        )


def side_profile(
    kind: str, length: float, shape: TabShape = TabShape(), n: int = 200
) -> np.ndarray:
    """Side outline in the side frame (x along the chord 0..length, y outwards), end excluded.

    Tabs/blanks: straight shoulders, a neck and a round bulb (overhanging, like real pieces).
    A blank with the same shape is the exact counterpart of the tab: its piece traverses the
    joint in the opposite direction, so the bulb offset is mirrored.
    """
    if kind == "flat":
        x = np.linspace(0.0, length, n, endpoint=False)
        return np.column_stack([x, np.zeros_like(x)])
    sign = 1.0 if kind == "tab" else -1.0
    neck = shape.neck * length
    radius = shape.radius * length
    neck_height = shape.neck_height * length
    cy = neck_height + math.sqrt(radius**2 - neck**2)
    mid = length / 2 + sign * shape.offset * length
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
    kinds: list[str],
    width: float,
    height: float,
    angle_deg: float,
    center: tuple[float, float],
    shapes: list[TabShape] | None = None,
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
        prof = side_profile(kind, length, shapes[i] if shapes else TabShape())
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


def motif(shape: tuple[int, int], seed: int = 0, grain: int = 8) -> np.ndarray:
    """Smooth random colour texture, bright enough to stand out from a black background.

    grain: spacing (px) of the random control points; small values give a busy texture.
    """
    rng = np.random.default_rng(seed)
    h, w = shape
    noise = rng.random((h // grain + 2, w // grain + 2, 3)).astype(np.float32)
    smooth = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    detail = cv2.GaussianBlur(rng.random((h, w, 3)).astype(np.float32), (0, 0), 1.5)
    return np.clip(60 + 150 * smooth + 60 * (detail - 0.5), 40, 255).astype(np.float32)


def grid_puzzle(rows: int, cols: int, cell: float, seed: int = 0, vary: bool = False):
    """Outlines (assembled coordinates, origin at the puzzle's top-left) of a rows x cols puzzle
    with consistent tabs and blanks. With vary, every joint gets its own random tab shape.
    Returns {(r, c): (outline, kinds)}."""
    rng = np.random.default_rng(seed)
    v_shapes = [
        [TabShape.random(rng) if vary else TabShape() for _ in range(cols)] for _ in range(rows)
    ]
    h_shapes = [
        [TabShape.random(rng) if vary else TabShape() for _ in range(cols)] for _ in range(rows)
    ]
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
            shapes = [
                v_shapes[r - 1][c] if r > 0 else TabShape(),
                h_shapes[r][c],
                v_shapes[r][c],
                h_shapes[r][c - 1] if c > 0 else TabShape(),
            ]
            center = ((c + 0.5) * cell, (r + 0.5) * cell)
            outline, _ = piece_outline(kinds, cell, cell, 0.0, center, shapes)
            pieces[(r, c)] = (outline, kinds)
    return pieces


# Synthetic puzzle directory (scan + assembled ground truth), see puzzle_dir().
ROWS, COLS, CELL = 2, 3, 120.0
MARGIN = 60  # around the assembled puzzle


def _background(shape, seed):
    return np.random.default_rng(seed).integers(1, 8, size=(*shape, 3)).astype(np.float32)


def puzzle_dir(root: Path, grain: int = 8) -> dict[tuple[int, int], float]:
    """Writes a ROWS x COLS puzzle directory with one scan (pieces in reading order of their
    cells, rotated) and the assembled image. All joints have the same shape; grain is passed
    to motif(). Returns the rotation applied to each piece in the scan."""
    grid = grid_puzzle(ROWS, COLS, CELL, seed=3)
    shape = (int(ROWS * CELL) + 2 * MARGIN, int(COLS * CELL) + 2 * MARGIN)
    texture = motif(shape, seed=4, grain=grain)

    assembled = _background(shape, 1)
    for outline, _ in grid.values():
        cov = coverage(outline + MARGIN, shape)[..., None]
        assembled = assembled * (1 - cov) + texture * cov

    # Scan: pieces in reading order of (r, c), each rotated about its centre.
    slot = 260
    scan_shape = (ROWS * slot, COLS * slot)
    scan = _background(scan_shape, 2)
    rng = np.random.default_rng(5)
    angles = {}
    for (r, c), (outline, _) in grid.items():
        angle = float(rng.uniform(-20, 20) + 90 * rng.integers(0, 4))
        angles[(r, c)] = angle
        center = np.array([(c + 0.5) * CELL, (r + 0.5) * CELL]) + MARGIN
        target = np.array([(c + 0.5) * slot, (r + 0.5) * slot])
        cov = coverage(outline + MARGIN, shape)[..., None]
        m = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), angle, 1.0)
        m[:, 2] += target - center
        size = scan_shape[::-1]
        piece_rgb = cv2.warpAffine(texture * cov, m, size, flags=cv2.INTER_LINEAR)
        piece_cov = cv2.warpAffine(cov[..., 0], m, size, flags=cv2.INTER_LINEAR)[..., None]
        scan = scan * (1 - piece_cov) + piece_rgb

    cv2.imwrite(str(root / "T1.png"), np.round(scan).astype(np.uint8))
    (root / "ground_truth").mkdir()
    cv2.imwrite(str(root / "ground_truth" / "assembled.png"), np.round(assembled).astype(np.uint8))
    # The rendered pieces have no visible cut edges.
    (root / "puzzle.toml").write_text(
        f'name = "synthetic"\npiece_count = {ROWS * COLS}\ndpi = 100\nscans = ["T1.png"]\n'
        f"rows = {ROWS}\ncols = {COLS}\n[rim]\nremove = false\n"
    )
    return angles
