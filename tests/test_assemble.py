import cv2
import numpy as np
import synth

from pazurushi import assemble, groundtruth, puzzle, segment, sides
from pazurushi import board as bd


def kabsch_rms(src: np.ndarray, dst: np.ndarray) -> float:
    """RMS distance after the best rigid alignment of src onto dst."""
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    u, _, vt = np.linalg.svd((src - cs).T @ (dst - cd))
    r = (u @ vt).T
    if np.linalg.det(r) < 0:
        vt[-1] *= -1
        r = (u @ vt).T
    moved = (src - cs) @ r.T + cd
    return float(np.sqrt(np.mean(np.sum((moved - dst) ** 2, axis=1))))


def test_assembly_reproduces_ground_truth_poses(tmp_path) -> None:
    synth.puzzle_dir(tmp_path)
    pz = puzzle.load(tmp_path)
    scan = segment.read_scan(pz.scans[0])
    result = segment.segment_scan(scan, "T1", segment.SegmentParams())
    segment.save(pz, [result], {"T1": scan})
    pieces = segment.load(pz)
    all_sides = [sides.analyze_piece(p, sides.SidesParams()) for p in pieces]
    assembled = cv2.imread(str(pz.ground_truth_dir / "assembled.png"))
    solution = groundtruth.solve(pz, pieces, all_sides, assembled, groundtruth.GroundTruthParams())

    frame = bd.Frame(pz.rows, pz.cols)
    empty = bd.Board.create(frame, all_sides, [])
    truth = groundtruth.truth_board(empty, solution)
    seams = assemble.solution_seams(truth, pieces, all_sides)
    assert len(seams) == pz.rows * (pz.cols - 1) + pz.cols * (pz.rows - 1)
    result = assemble.assemble(seams)
    assert max(result.residuals.values()) < 1.5

    # Piece corners in the plane against the ground-truth poses, up to one rigid transform.
    src, dst = [], []
    for ps in all_sides:
        pose = result.poses[ps.id].matrix()
        src.append(ps.corners @ pose[:2, :2].T + pose[:2, 2])
        gt = solution.poses[ps.id]
        dst.append(gt.corners)
    assert kabsch_rms(np.vstack(src), np.vstack(dst)) < 1.5

    # Turned like the board: every piece's top side runs left to right.
    aligned = assemble.align_to_board(result, truth, all_sides)
    by_id = {ps.id: ps for ps in all_sides}
    for p in truth.cells.values():
        i = p.side(bd.TOP)
        pose = aligned.poses[p.piece].matrix()
        a, b = by_id[p.piece].corners[i], by_id[p.piece].corners[(i + 1) % 4]
        chord = pose[:2, :2] @ (b - a)
        assert abs(np.degrees(np.arctan2(chord[1], chord[0]))) < 3.0

    # The layout puts the pieces on the grid, also when they form separate islands.
    whole = assemble.layout(truth, seams, all_sides)
    assert set(whole.centres) == set(truth.cells)
    islands = truth.empty_copy()
    for cell, p in truth.cells.items():
        if cell[1] != 1:
            islands.place(cell, p)
    apart = assemble.layout(islands, assemble.solution_seams(islands, pieces, all_sides), all_sides)
    for cell, p in truth.cells.items():
        expected = whole.centres[cell]
        np.testing.assert_allclose(apart.cell_centre(cell), expected, atol=0.1 * whole.pitch[0])
        a, b = whole.poses[p.piece], apart.pose(cell, p, by_id[p.piece])
        assert abs(np.sin(a.angle - b.angle)) < 0.05
        moved = b.matrix()[:2, :2] @ by_id[p.piece].corners.mean(axis=0) + b.translation
        np.testing.assert_allclose(moved, expected, atol=0.1 * whole.pitch[0])


def test_checked_solution_becomes_ground_truth(tmp_path) -> None:
    synth.puzzle_dir(tmp_path)
    pz = puzzle.load(tmp_path)
    scan = segment.read_scan(pz.scans[0])
    segment.save(pz, [segment.segment_scan(scan, "T1", segment.SegmentParams())], {"T1": scan})
    pieces = segment.load(pz)
    all_sides = [sides.analyze_piece(p, sides.SidesParams()) for p in pieces]
    assembled = cv2.imread(str(pz.ground_truth_dir / "assembled.png"))
    scanned = groundtruth.solve(pz, pieces, all_sides, assembled, groundtruth.GroundTruthParams())
    empty = bd.Board.create(bd.Frame(pz.rows, pz.cols), all_sides, [])
    board = groundtruth.truth_board(empty, scanned)
    layout = assemble.layout(board, assemble.solution_seams(board, pieces, all_sides), all_sides)

    twins = {pieces[0].id: {pieces[1].id: 2}}
    groundtruth.save(pz, groundtruth.from_layout(board, layout, all_sides, twins), [], [])
    adopted = groundtruth.load(pz)
    assert adopted.pairs == scanned.pairs
    assert adopted.cells == scanned.cells
    assert adopted.interchangeable == twins
    assert groundtruth.truth_board(empty, adopted).cells == board.cells
    for pid, pose in adopted.poses.items():
        difference = pose.angle_deg - scanned.poses[pid].angle_deg
        assert abs((difference + 180) % 360 - 180) < 1.5


def test_seam_transform_maps_matching_chord_ends() -> None:
    # Two unit squares side by side: piece a's right side (index 1) meets piece b's left side
    # (index 3). With an identity ICP, b's chord ends land on a's in reverse order.
    corners = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    kinds = [sides.Side("flat", 0, 0, 10.0, 0.0)] * 4
    a = sides.PieceSides("a", "interior", corners, 0.0, 0.0, kinds)
    # b's crop is shifted and rotated by 90 degrees: its side 3 is where a's side 1 is.
    rot = np.array([[0.0, -1.0], [1.0, 0.0]])
    b = sides.PieceSides("b", "interior", (corners - 5) @ rot.T + [40.0, 7.0], 0.0, 0.0, kinds)
    m = assemble.geometry.Match("a/1", "b/3", 0, 0, 0, 0, 0, 0.0, (0.0, 0.0))
    t = assemble.seam_transform(a, 1, b, 3, m)
    ends_b = np.column_stack([b.corners[[3, 0]], np.ones(2)])
    mapped = (t @ ends_b.T).T[:, :2]
    np.testing.assert_allclose(mapped, a.corners[[2, 1]], atol=1e-9)
    assert abs(np.linalg.det(t[:2, :2]) - 1.0) < 1e-9
