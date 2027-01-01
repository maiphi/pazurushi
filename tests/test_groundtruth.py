import math
from pathlib import Path

import cv2
import numpy as np
import synth

from pazurushi import board, groundtruth, puzzle, segment, sides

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
    # real pieces worse.
    assert max(seams.values()) < 0.55

    groundtruth.save(pz, solution, [pz.ground_truth_dir / "assembled.png"], [np.eye(2, 3)])
    loaded = groundtruth.load(pz)
    assert loaded.pairs == solution.pairs
    assert loaded.cells == solution.cells
    assert math.isclose(
        loaded.poses[pieces[0].id].angle_deg, solution.poses[pieces[0].id].angle_deg
    )


def test_repair_puts_misplaced_pieces_on_the_empty_cells(tmp_path: Path) -> None:
    rows, cols = 3, 4
    kinds = {}
    for r in range(rows):
        for c in range(cols):
            top = "flat" if r == 0 else "blank"
            right = "flat" if c == cols - 1 else "tab"
            bottom = "flat" if r == rows - 1 else "tab"
            left = "flat" if c == 0 else "blank"
            kinds[f"{r}{c}"] = [top, right, bottom, left]
    outlines = {
        pid: synth.piece_outline(k, 100, 100, 0, (100 + 100 * int(pid[1]), 100 + 100 * int(pid[0])))
        for pid, k in kinds.items()
    }
    # A white puzzle: thin dark seams are the only structure.
    image = np.full((400, 500, 3), 5, np.uint8)
    for outline, _ in outlines.values():
        cv2.fillPoly(image, [np.round(outline).astype(np.int32)], (240, 240, 240))
    for outline, _ in outlines.values():
        cv2.polylines(image, [np.round(outline).astype(np.int32)], True, (40, 40, 40), 1)

    all_sides, poses = {}, {}
    for pid, (outline, corners) in outlines.items():
        x, y = np.floor(outline.min(axis=0) - 5).astype(int)
        w, h = np.ceil(outline.max(axis=0) + 5).astype(int) - (x, y)
        alpha = np.zeros((h, w), np.uint8)
        cv2.fillPoly(alpha, [np.round(outline - (x, y)).astype(np.int32)], 255)
        crop = np.dstack([np.where(alpha > 0, 240, 5).astype(np.uint8)] * 3 + [alpha])
        cv2.imwrite(str(tmp_path / f"{pid}.png"), crop)
        all_sides[pid] = sides.PieceSides(
            pid,
            "",
            corners - (x, y),
            0.0,
            0.0,
            [sides.Side(k, 0, 0, 100.0, 0.0) for k in kinds[pid]],
        )
        poses[pid] = groundtruth.Pose(pid, tuple(corners.mean(axis=0)), 0.0, 1.0, corners)
    truth = {pid: np.array(pose.position) for pid, pose in poses.items()}
    # One piece lies on top of another one.
    poses["11"] = groundtruth.Pose("11", poses["12"].position, 0.0, 0.9, poses["12"].corners)

    params = groundtruth.GroundTruthParams()
    pairs = groundtruth.find_pairs(poses, all_sides, params.corner_tolerance)
    suspects, _ = groundtruth.contradicting_pieces(poses, all_sides, pairs)
    assert suspects == {"11", "12"}
    repaired = groundtruth.repair(tmp_path, image, poses, all_sides, pairs, params)
    assert set(repaired) == suspects
    # Both pieces have the same shape here, so only the set of positions is determined.
    found = sorted(tuple(np.round(p.position)) for p in repaired.values())
    np.testing.assert_allclose(found, sorted(tuple(truth[p]) for p in suspects), atol=2)


def test_partners_are_known_from_both_sides() -> None:
    solution = groundtruth.Solution({}, [("A", 1, "B", 3)], {}, [])
    assert solution.partners() == {"A/1": "B/3", "B/3": "A/1"}


def test_an_assembled_scan_may_lie_on_its_side(tmp_path: Path) -> None:
    synth.puzzle_dir(tmp_path)
    pz = puzzle.load(tmp_path)
    scan = segment.read_scan(pz.scans[0])
    result = segment.segment_scan(scan, "T1", segment.SegmentParams())
    segment.save(pz, [result], {"T1": scan})
    pieces = segment.load(pz)
    all_sides = [sides.analyze_piece(p, sides.SidesParams()) for p in pieces]
    empty = board.Board.create(board.Frame(pz.rows, pz.cols), all_sides, [])
    upright = cv2.imread(str(pz.ground_truth_dir / "assembled.png"))

    def layout(picture: np.ndarray) -> board.Board:
        params = groundtruth.GroundTruthParams()
        solution = groundtruth.solve(pz, pieces, all_sides, picture, params)
        return groundtruth.truth_board(empty, solution)

    turned = layout(cv2.rotate(upright, cv2.ROTATE_90_COUNTERCLOCKWISE))
    assert turned.frame == empty.frame
    assert len(turned.cells) == ROWS * COLS
    assert turned.cells == layout(upright).cells
