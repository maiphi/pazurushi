import math
from pathlib import Path

import cv2
import numpy as np
import synth

from puzzled import groundtruth, puzzle, segment, sides

ROWS, COLS, CELL, MARGIN = synth.ROWS, synth.COLS, synth.CELL, synth.MARGIN


def test_ground_truth_end_to_end(tmp_path: Path) -> None:
    angles = synth.puzzle_dir(tmp_path)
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
    # The contour lies slightly outside on synthetic edges; variants without this bias match
    # real pieces worse (see docs/plan.md, phase 1).
    assert max(seams.values()) < 0.55

    groundtruth.save(pz, solution, [pz.ground_truth_dir / "assembled.png"], [np.eye(2, 3)])
    loaded = groundtruth.load(pz)
    assert loaded.pairs == solution.pairs
    assert loaded.cells == solution.cells
    assert math.isclose(
        loaded.poses[pieces[0].id].angle_deg, solution.poses[pieces[0].id].angle_deg
    )
