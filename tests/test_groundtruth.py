import math
from pathlib import Path

import cv2
import numpy as np
import synth

from puzzled import groundtruth, puzzle, segment, sides

ROWS, COLS, CELL = 2, 3, 120.0
MARGIN = 60  # around the assembled puzzle


def background(shape, seed):
    return np.random.default_rng(seed).integers(1, 8, size=(*shape, 3)).astype(np.float32)


def build(tmp_path: Path) -> dict[tuple[int, int], float]:
    """Writes a puzzle directory; returns the rotation applied to each piece in the scan."""
    grid = synth.grid_puzzle(ROWS, COLS, CELL, seed=3)
    shape = (int(ROWS * CELL) + 2 * MARGIN, int(COLS * CELL) + 2 * MARGIN)
    texture = synth.motif(shape, seed=4)

    assembled = background(shape, 1)
    for outline, _ in grid.values():
        cov = synth.coverage(outline + MARGIN, shape)[..., None]
        assembled = assembled * (1 - cov) + texture * cov

    # Scan: pieces in reading order of (r, c), each rotated about its centre.
    slot = 260
    scan_shape = (ROWS * slot, COLS * slot)
    scan = background(scan_shape, 2)
    rng = np.random.default_rng(5)
    angles = {}
    for (r, c), (outline, _) in grid.items():
        angle = float(rng.uniform(-20, 20) + 90 * rng.integers(0, 4))
        angles[(r, c)] = angle
        center = np.array([(c + 0.5) * CELL, (r + 0.5) * CELL]) + MARGIN
        target = np.array([(c + 0.5) * slot, (r + 0.5) * slot])
        cov = synth.coverage(outline + MARGIN, shape)[..., None]
        m = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), angle, 1.0)
        m[:, 2] += target - center
        size = scan_shape[::-1]
        piece_rgb = cv2.warpAffine(texture * cov, m, size, flags=cv2.INTER_LINEAR)
        piece_cov = cv2.warpAffine(cov[..., 0], m, size, flags=cv2.INTER_LINEAR)[..., None]
        scan = scan * (1 - piece_cov) + piece_rgb

    cv2.imwrite(str(tmp_path / "T1.png"), np.round(scan).astype(np.uint8))
    (tmp_path / "ground_truth").mkdir()
    cv2.imwrite(
        str(tmp_path / "ground_truth" / "assembled.png"), np.round(assembled).astype(np.uint8)
    )
    (tmp_path / puzzle.PUZZLE_FILE).write_text(
        f'name = "synthetic"\npiece_count = {ROWS * COLS}\ndpi = 100\nscans = ["T1.png"]\n'
        f"rows = {ROWS}\ncols = {COLS}\n"
    )
    return angles


def test_ground_truth_end_to_end(tmp_path: Path) -> None:
    angles = build(tmp_path)
    pz = puzzle.load(tmp_path)

    scan = segment.read_scan(pz.scans[0])
    result = segment.segment_scan(scan, "T1", segment.SegmentParams())
    assert len(result.pieces) == ROWS * COLS
    segment.save(pz, [result], {"T1": scan})
    pieces = segment.load(pz)
    all_sides = [sides.analyze_piece(p, sides.SidesParams()) for p in pieces]

    assembled = cv2.imread(str(pz.ground_truth_dir / "assembled.png"))
    solution = groundtruth.solve(pz, pieces, all_sides, assembled, groundtruth.GroundTruthParams())
    assert solution.warnings == []
    assert len(solution.pairs) == ROWS * (COLS - 1) + COLS * (ROWS - 1)

    # Piece k in reading order was cut from cell (k // COLS, k % COLS).
    for k, piece in enumerate(pieces):
        r, c = divmod(k, COLS)
        assert solution.cells[piece.id] == (r, c)
        pose = solution.poses[piece.id]
        expected = np.array([(c + 0.5) * CELL, (r + 0.5) * CELL]) + MARGIN
        assert np.linalg.norm(np.asarray(pose.position) - expected) < 0.5
        # The pose undoes the rotation applied in the scan.
        diff = (pose.angle_deg + angles[(r, c)] + 180) % 360 - 180
        assert abs(diff) < 0.3, (piece.id, pose.angle_deg, angles[(r, c)])
        assert pose.score > 0.95

    seams = groundtruth.seam_residuals(pieces, all_sides, solution)
    assert max(seams.values()) < 0.5

    groundtruth.save(pz, solution, pz.ground_truth_dir / "assembled.png")
    loaded = groundtruth.load(pz)
    assert loaded.pairs == solution.pairs
    assert loaded.cells == solution.cells
    assert math.isclose(
        loaded.poses[pieces[0].id].angle_deg, solution.poses[pieces[0].id].angle_deg
    )
