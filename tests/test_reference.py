from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest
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


def _assembled_puzzle(tmp_path: Path):
    synth.puzzle_dir(tmp_path)
    pz = puzzle.load(tmp_path)
    scan = segment.read_scan(pz.scans[0])
    result = segment.segment_scan(scan, "T1", segment.SegmentParams())
    segment.save(pz, [result], {"T1": scan})
    pieces = segment.load(pz)
    all_sides = [sides.analyze_piece(p, sides.SidesParams()) for p in pieces]
    assembled = cv2.imread(str(pz.ground_truth_dir / "assembled.png"))
    truth = groundtruth.solve(pz, pieces, all_sides, assembled, groundtruth.GroundTruthParams())
    return pz, all_sides, assembled, truth


def test_locates_pieces_in_scaled_rotated_cropped_reference(tmp_path: Path) -> None:
    pz, all_sides, assembled, truth = _assembled_puzzle(tmp_path)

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
    assert ev.pieces == len(all_sides)
    assert ev.cell == ev.pieces, ev.wrong
    assert ev.rotation == ev.pieces


def test_read_image_splits_alpha(tmp_path: Path) -> None:
    bgra = np.full((4, 6, 4), 200, np.uint8)
    bgra[:, :2, 3] = 0
    cv2.imwrite(str(tmp_path / "alpha.png"), bgra)
    cv2.imwrite(str(tmp_path / "plain.png"), bgra[:, :, :3])
    image, visible = reference.read_image(tmp_path / "alpha.png")
    assert image.shape == (4, 6, 3)
    assert (visible[:, :2] == 0).all() and (visible[:, 2:] == 255).all()
    assert reference.read_image(tmp_path / "plain.png")[1] is None
    assert reference.read_image(tmp_path / "missing.png") is None


def test_masked_share() -> None:
    visible = np.full((100, 100), 255, np.uint8)
    visible[:, :50] = 0
    square = np.array([[0, 0], [40, 0], [40, 40], [0, 40]], np.float64)
    assert reference.masked_share(square + (5, 5), visible) == 1.0
    assert reference.masked_share(square + (55, 5), visible) == 0.0
    assert abs(reference.masked_share(square + (30, 5), visible) - 0.5) < 0.03
    # Beyond the border counts as visible, on every side and fully outside.
    assert abs(reference.masked_share(square + (-20, 5), visible) - 0.5) < 0.03
    assert reference.masked_share(square + (200, 200), visible) == 0.0
    assert reference.masked_share(square + (-200, 5), visible) == 0.0


def test_pieces_on_masked_areas_stay_unlocated(tmp_path: Path) -> None:
    pz, all_sides, assembled, truth = _assembled_puzzle(tmp_path)
    # Hide one piece completely, but keep its motif below the mask: without the mask it is found.
    hidden = sorted(truth.cells)[0]
    x, y = np.round(truth.poses[hidden].position).astype(int)
    reach = int(0.75 * max(np.ptp(ps.corners, axis=0).max() for ps in all_sides))
    visible = np.full(assembled.shape[:2], 255, np.uint8)
    visible[max(y - reach, 0) : y + reach, max(x - reach, 0) : x + reach] = 0

    assert hidden in reference.locate(pz, all_sides, assembled).placements
    loc = reference.locate(pz, all_sides, assembled, visible=visible)
    assert hidden in loc.unlocated
    assert hidden not in loc.placements
    assert len(loc.placements) + len(loc.unlocated) == len(all_sides)
    ev = reference.evaluate(loc, truth)
    assert not ev.wrong


def test_first_index_without_border_pieces() -> None:
    """Pieces without a flat side cannot lie in the first or last column."""
    assert reference._first_index(np.arange(5, 9), 6, Counter()) == (4, True)
    first, certain = reference._first_index(np.arange(5, 8), 6, Counter())
    assert first in (3, 4)
    assert not certain
    assert reference._first_index(np.arange(5, 9), 6, Counter({5: 3, 4: 1})) == (5, True)


def test_cell_model_probabilities_match_the_hit_rate() -> None:
    """Pieces whose correlations are drawn from a known model: the fit finds its weight, and the
    best cells are right as often as their probability says."""
    rng = np.random.default_rng(5)
    true = reference.CellModel(weight=15.0, masked=0.3)
    shape = (600, 8, 9, 4)
    ncc = rng.normal(0.3, 0.15, shape)
    visible = np.ones(shape)
    visible[:, :2, :3] = 0.0
    allowed = np.ones(shape, bool)
    allowed[:, 0] = False
    p = true.probabilities(ncc, visible, allowed)
    assert p.sum(axis=(1, 2, 3)) == pytest.approx(1.0)
    assert not p[:, 0].any()
    flat = p.reshape(len(p), -1)
    cells = np.array([rng.choice(flat.shape[1], p=q) for q in flat])
    truth = np.column_stack(np.unravel_index(cells, shape[1:]))
    model = reference.fit_cell_model(ncc[:400], visible[:400], allowed[:400], truth[:400])
    assert model.weight == pytest.approx(15.0, rel=0.15)
    assert model.masked == pytest.approx(0.3, abs=0.05)
    q = model.probabilities(ncc[400:], visible[400:], allowed[400:]).reshape(200, -1)
    assert q.max(axis=1).mean() == pytest.approx((q.argmax(axis=1) == cells[400:]).mean(), abs=0.1)
    few = reference.fit_cell_model(ncc[:5], visible[:5], allowed[:5], truth[:5])
    assert few == reference.CellModel()


def test_correlation_in_cells_finds_every_piece(tmp_path: Path) -> None:
    """All pieces but one treated as if they had no features."""
    pz, all_sides, assembled, truth = _assembled_puzzle(tmp_path)
    loc = reference.locate(pz, all_sides, assembled)
    first = all_sides[0]
    found, model = reference.locate_in_cells(
        pz,
        all_sides[1:],
        [(first, loc.placements[first.id])],
        assembled,
        None,
        loc.scale,
        loc.grid,
        reference.ReferenceParams(),
    )
    assert model == reference.CellModel()
    assert len(found) == len(all_sides) - 1
    for pid, p in found.items():
        by_features = loc.placements[pid]
        assert (p.cell, p.rotation) == (by_features.cell, by_features.rotation)
        assert 0.1 <= p.reliability <= 1.0
        assert np.abs(p.corners - by_features.corners).max() < 0.15 * loc.grid.width
