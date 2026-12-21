from pathlib import Path

import cv2
import numpy as np
import synth

from puzzled import groundtruth, puzzle, reference, segment, sides


def test_rotate_cells_quarter_turn() -> None:
    cells = {"tl": (0, 0), "tr": (0, 2), "bl": (1, 0)}
    rotated, rows, cols = reference.rotate_cells(cells, 2, 3, 1)
    # Counter-clockwise: the top-right corner becomes the top-left one.
    assert (rows, cols) == (3, 2)
    assert rotated == {"tl": (2, 0), "tr": (0, 0), "bl": (2, 1)}
    back, _, _ = reference.rotate_cells(rotated, rows, cols, 3)
    assert back == cells


def test_locates_pieces_in_scaled_rotated_cropped_reference(tmp_path: Path) -> None:
    synth.puzzle_dir(tmp_path)
    pz = puzzle.load(tmp_path)
    scan = segment.read_scan(pz.scans[0])
    result = segment.segment_scan(scan, "T1", segment.SegmentParams())
    segment.save(pz, [result], {"T1": scan})
    pieces = segment.load(pz)
    all_sides = [sides.analyze_piece(p, sides.SidesParams()) for p in pieces]
    assembled = cv2.imread(str(pz.ground_truth_dir / "assembled.png"))
    truth = groundtruth.solve(pz, pieces, all_sides, assembled, groundtruth.GroundTruthParams())

    # Box lid: other scale, slightly rotated, the top of the motif cut off.
    h, w = assembled.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), 1.5, 0.8)
    ref = cv2.warpAffine(assembled, m, (w, h), flags=cv2.INTER_AREA, borderValue=(20, 20, 20))
    top = int(synth.MARGIN * 0.8) + 40
    ref = np.ascontiguousarray(ref[top:])

    loc = reference.locate(pz, all_sides, ref)
    assert abs(loc.scale - 0.8) < 0.01
    assert abs(loc.grid.angle_deg - 1.5) < 0.5
    ev = reference.evaluate(loc, truth)
    assert ev.pieces == len(pieces)
    assert ev.cell == ev.pieces, ev.wrong
    assert ev.rotation == ev.pieces
