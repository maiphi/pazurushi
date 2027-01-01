import math
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import synth
from PIL import Image

from pazurushi import groundtruth, puzzle, reference, segment, sides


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


def test_fits_that_contradict_the_others_are_dropped(tmp_path: Path, monkeypatch) -> None:
    """Many matching features do not make a fit right: in a small picture they match by chance."""
    pz, all_sides, assembled, truth = _assembled_puzzle(tmp_path)
    right = reference.workers.in_workers

    def with_wrong_fits(*args):
        found = right(*args)
        # Everything in one point, and a piece half as large as the others.
        found[0] = (np.array([[1e-6, 0.0, 300.0], [0.0, 1e-6, 300.0]]), 40)
        found[1] = (np.array([[0.5, 0.0, 200.0], [0.0, 0.5, 200.0]]), 40)
        return found

    monkeypatch.setattr(reference.workers, "in_workers", with_wrong_fits)
    loc = reference.locate(pz, all_sides, assembled)
    assert abs(loc.scale - 1.0) < 0.01
    assert not loc.placements[all_sides[0].id].confident
    assert not loc.placements[all_sides[1].id].confident
    assert reference.evaluate(loc, truth).cell == len(all_sides)


def test_an_unusable_picture_is_reported(tmp_path: Path, monkeypatch) -> None:
    pz, all_sides, assembled, _ = _assembled_puzzle(tmp_path)
    point = (np.array([[1e-6, 0.0, 300.0], [0.0, 1e-6, 300.0]]), 40)
    monkeypatch.setattr(reference.workers, "in_workers", lambda _, ids, *args: [point] * len(ids))
    with pytest.raises(reference.LocateError, match="no piece located reliably"):
        reference.locate(pz, all_sides, assembled)


def test_swapped_rows_and_columns_are_noticed(tmp_path: Path) -> None:
    pz, all_sides, assembled, _ = _assembled_puzzle(tmp_path)
    swapped = replace(pz, rows=pz.cols, cols=pz.rows)
    with pytest.raises(reference.LocateError, match=f"shows {pz.rows} x {pz.cols} .* swap"):
        reference.locate(swapped, all_sides, assembled)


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


def test_cell_model_says_nothing_about_plain_pieces() -> None:
    rng = np.random.default_rng(5)
    model = reference.CellModel()
    shape = (8, 9, 4)
    ncc = rng.normal(0.3, 0.15, shape)
    ncc[4, 4, 1] = 0.95
    ncc[6, 6, 2] = 0.9
    allowed = np.ones(shape, bool)
    allowed[0] = False
    free = np.ones(shape[:2])
    seen = np.ones(shape)
    p = model.probabilities(ncc, seen, allowed, 40.0, free)
    assert p[allowed].sum() == pytest.approx(1.0)
    assert p[4, 4, 1] == p.max() and p[4, 4, 1] > 0.6
    # The second place stays a candidate, and nothing is ruled out.
    assert p[6, 6, 2] > 0.1
    assert p.min() == pytest.approx(model.doubt / allowed.sum())
    # The same correlations from a piece without texture: all places about equal.
    p = model.probabilities(ncc, seen, allowed, 0.5, free)
    assert p[allowed].max() < 1.3 / allowed.sum()
    # A taken cell is unlikely, whatever the correlation.
    free[4, 4] = 0.01
    p = model.probabilities(ncc, seen, allowed, 40.0, free)
    assert p[allowed].sum() == pytest.approx(1.0)
    assert np.unravel_index(p.argmax(), shape) == (6, 6, 2) and p[4, 4, 1] < 0.1


def test_correlation_in_cells_finds_every_piece(tmp_path: Path) -> None:
    """All pieces but one treated as if they had no features."""
    pz, all_sides, assembled, truth = _assembled_puzzle(tmp_path)
    loc = reference.locate(pz, all_sides, assembled)
    first = all_sides[0]
    found, fits = reference.locate_in_cells(
        pz,
        all_sides[1:],
        [loc.placements[first.id]],
        assembled,
        None,
        loc.scale,
        loc.grid,
        reference.ReferenceParams(),
    )
    assert len(found) == len(all_sides) - 1
    assert list(fits.row) == [ps.id for ps in all_sides[1:]]
    for pid, p in found.items():
        by_features = loc.placements[pid]
        assert (p.cell, p.rotation) == (by_features.cell, by_features.rotation)
        assert 0.1 <= p.reliability <= 1.0
        llr = fits.llr[fits.row[pid]]
        assert llr[(*p.cell, p.rotation)] == llr.max()
        assert llr.max() == pytest.approx(math.log(p.reliability * llr.size), abs=0.01)
        assert np.abs(p.corners - by_features.corners).max() < 0.15 * loc.grid.width


def test_fits_are_stored_with_the_locations(tmp_path: Path) -> None:
    from pazurushi import board as bd

    pz, all_sides, assembled, truth = _assembled_puzzle(tmp_path)
    pz = replace(pz, reference=pz.ground_truth_dir / "assembled.png")
    loc = reference.locate(pz, all_sides, assembled)
    frame = bd.Frame(pz.rows, pz.cols)
    reference.save(pz, loc)
    assert reference.load_prior(pz, frame).fits is None
    # As if the first piece had no features.
    first = all_sides[0]
    known = [p for p in loc.placements.values() if p.id != first.id]
    params = reference.ReferenceParams()
    found, loc.fits = reference.locate_in_cells(
        pz, [first], known, assembled, None, loc.scale, loc.grid, params
    )
    loc.placements |= found
    reference.save(pz, loc)
    prior = reference.load_prior(pz, frame)
    p = found[first.id]
    here = bd.Placement(first.id, p.rotation)
    assert prior.llr(p.cell, here) == loc.fits.llr[(0, *p.cell, p.rotation)]
    if pz.rows != pz.cols:
        turned = reference.load_prior(pz, bd.Frame(pz.cols, pz.rows))
        cell = (p.cell[1], pz.rows - 1 - p.cell[0])
        assert turned.llr(cell, bd.Placement(first.id, (p.rotation + 1) % 4)) == prior.llr(
            p.cell, here
        )
    # Fits of another run are refused, and removed with the next one.
    loc.placements[first.id].method = "sift"
    path = pz.work_dir / reference.REFERENCE_FILE
    path.write_text(path.read_text().replace('"ncc"', '"sift"'))
    with pytest.raises(puzzle.PuzzleError, match="run locate again"):
        reference.load_prior(pz, frame)
    loc.fits = None
    reference.save(pz, loc)
    assert reference.load_prior(pz, frame).fits is None


def test_plain_pieces_are_not_searched(tmp_path: Path) -> None:
    pz, all_sides, assembled, truth = _assembled_puzzle(tmp_path)
    plain = frozenset({all_sides[0].id, all_sides[3].id})
    loc = reference.locate(pz, all_sides, assembled, plain=plain)
    assert set(loc.unlocated) == plain
    assert len(loc.placements) == len(all_sides) - 2


def test_open_edges_take_no_flat_sides() -> None:
    from pazurushi import board as bd

    def piece(*kinds):
        return sides.PieceSides(
            "p", "", np.zeros((4, 2)), 0.0, 0.0, [sides.Side(k, 0, 0, 1.0, 0.0) for k in kinds]
        )

    frame = bd.Frame(3, 4, frozenset({bd.TOP, bd.LEFT}))
    inner = reference.allowed_placements(piece("tab", "tab", "tab", "tab"), frame)
    # Everywhere but in the first row and column, and there also at the open edges.
    assert inner.all(axis=2).tolist() == [[r > 0 and c > 0 for c in range(4)] for r in range(3)]
    edge = reference.allowed_placements(piece("flat", "tab", "tab", "tab"), frame)
    assert {tuple(int(v) for v in p) for p in np.argwhere(edge)} == {
        *((0, c, 0) for c in range(1, 4)),
        *((r, 0, 3) for r in range(1, 3)),
    }
    # The last column is open: a located piece may lie there without a flat side.
    assert reference._first_index(np.arange(5, 8), 4, Counter(), (True, False)) == (4, True)


def test_grid_does_not_drift_over_many_columns() -> None:
    """The corners make the pieces look 1.5 % wider than the cells, which adds up to a whole cell
    over a large puzzle."""
    from pazurushi import board as bd

    rows, cols, angle = 60, 75, 0.4
    rng = np.random.default_rng(3)
    grid = reference.Grid(angle, 100.0, 90.0, (37.0, -12.0), (True, True))
    u, v = grid.axes
    kinds = [sides.Side("tab", 0, 0, 1.0, 0.0)] * 4
    placements, all_sides, truth = [], {}, {}
    for n, (r, c) in enumerate(rng.permutation(list(np.ndindex(rows, cols)))[:900]):
        r, c = int(r), int(c)
        if r == 0 or c == 0:
            continue
        pid = str(n)
        center = grid.cell_center(r, c) + rng.normal(0, 4, 2)
        half_w, half_h = 0.5 * 101.5 * u, 0.5 * 91.0 * v
        corners = center + np.array(
            [-half_w - half_h, half_w - half_h, half_w + half_h, half_h - half_w]
        )
        placements.append(reference.Placement(pid, tuple(center), angle, "sift", 20, 20, corners))
        all_sides[pid] = sides.PieceSides(pid, "", corners, 0.0, 0.0, kinds)
        truth[pid] = (r, c)
    frame = bd.Frame(rows, cols, frozenset({bd.TOP, bd.LEFT}))
    fitted, _ = reference.fit_grid(placements, all_sides, frame)
    by_id = {p.id: p for p in placements}
    reference.assign_cells(by_id, fitted)
    assert {pid: p.cell for pid, p in by_id.items()} == truth
    assert abs(fitted.width - 100.0) < 0.05 and abs(fitted.height - 90.0) < 0.05


@pytest.mark.parametrize("masked", [False, True])
def test_parts_of_the_reference_may_be_empty(masked: bool) -> None:
    rng = np.random.default_rng(0)
    gray = np.full((400, 4 * reference.TILE), 255, np.uint8)
    picture = cv2.GaussianBlur(rng.integers(0, 255, (400, 1000), np.uint8), (0, 0), 1.5)
    gray[:, :1000] = picture
    visible = None
    if masked:
        # Hidden, not plain.
        gray[:, -1000:] = picture
        visible = np.zeros_like(gray)
        visible[:, :1000] = 255
    points, descriptors = reference.image_features(gray, visible)
    assert len(points) == len(descriptors) > 100
    assert points[:, 0].max() < 1010


def test_a_reference_without_features_has_none() -> None:
    points, descriptors = reference.image_features(np.full((300, 400), 128, np.uint8), None)
    assert points.shape == (0, 2) and descriptors is None


def test_features_in_the_overlap_of_tiles_count_once() -> None:
    rng = np.random.default_rng(1)
    noise = rng.integers(0, 255, (300, reference.TILE + 400), np.uint8)
    points, descriptors = reference.image_features(cv2.GaussianBlur(noise, (0, 0), 1.5), None)
    found = np.column_stack([points, descriptors])
    near = np.abs(points[:, 0] - reference.TILE) < reference.TILE_OVERLAP
    assert near.sum() > 50
    assert len(np.unique(found, axis=0)) == len(found)


def test_hidden_parts_of_a_cell_say_nothing() -> None:
    model = reference.CellModel()
    shape = (3, 3, 4)
    ncc, seen = np.full(shape, 0.3), np.ones(shape)
    ncc[0, 0, 0], ncc[2, 2, 0] = 0.95, 0.9
    allowed, free = np.ones(shape, bool), np.ones(shape[:2])
    assert model.probabilities(ncc, seen, allowed, 40.0, free).argmax() == 0
    # The best correlation is with what covers the motif.
    seen[0, 0] = 0.0
    p = model.probabilities(ncc, seen, allowed, 40.0, free)
    assert np.unravel_index(p.argmax(), shape) == (2, 2, 0)


def test_cells_of_located_pieces_are_taken() -> None:
    from pazurushi import board as bd

    def at(cell, inliers):
        return reference.Placement("p", (0, 0), 0.0, "sift", inliers, 0.0, np.zeros((4, 2)), cell)

    placements = [at((0, 1), 30), at((1, 0), 5), at((7, 7), 30)]  # the last one is outside
    free = reference.free_cells(placements, bd.Frame(2, 3), 8)
    assert free[0, 1] < free[1, 0] < 0.1
    assert (np.delete(free.ravel(), [1, 3]) == 1.0).all()


def test_weak_fits_have_to_agree_with_the_others(tmp_path: Path, monkeypatch) -> None:
    pz, all_sides, assembled, _ = _assembled_puzzle(tmp_path)
    right = reference.workers.in_workers
    weak = reference.ReferenceParams.weak_inliers

    def with_weak_fits(*args):
        found = right(*args)
        found[0] = (found[0][0], weak)
        found[1] = (found[1][0] * 0.9, weak)
        return found

    monkeypatch.setattr(reference.workers, "in_workers", with_weak_fits)
    loc = reference.locate(pz, all_sides, assembled)
    assert loc.placements[all_sides[0].id].confident
    assert not loc.placements[all_sides[1].id].confident


@pytest.mark.parametrize(
    ("name", "orientation", "shape"),
    [
        ("a.png", 1, (40, 60)),
        ("a.png", 3, (40, 60)),
        ("a.png", 6, (60, 40)),
        ("a.tif", 3, (40, 60)),
    ],
)
def test_turned_image_and_its_mask_agree(tmp_path: Path, name, orientation, shape) -> None:
    image = np.zeros((40, 60, 4), np.uint8)
    image[:, :20] = 255  # visible on the left only
    path = tmp_path / name
    exif = Image.Exif()
    exif[0x0112] = orientation
    Image.fromarray(image).save(path, exif=exif)
    bgr, visible = reference.read_image(path)
    assert bgr.shape[:2] == visible.shape == shape
    assert np.array_equal(bgr[:, :, 0], visible)


@pytest.mark.parametrize(("rows", "cols"), [(5, 6), (49, 50), (60, 61), (101, 99)])
def test_swapped_rows_and_columns_are_noticed_in_any_grid(
    tmp_path: Path, monkeypatch, rows: int, cols: int
) -> None:
    """Only one row or column lies outside, a small share of a large puzzle."""
    size = 50.0
    square = np.array([[0, 0], [size, 0], [size, size], [0, size]])
    all_sides, fits = [], []
    for r in range(rows):
        for c in range(cols):
            flat = (r == 0, c == cols - 1, r == rows - 1, c == 0)
            kinds = [SimpleNamespace(kind=sides.FLAT if f else sides.TAB) for f in flat]
            all_sides.append(
                SimpleNamespace(id=f"{r}-{c}", corners=square, angle_deg=0.0, sides=kinds)
            )
            fits.append((np.array([[1.0, 0.0, c * size], [0.0, 1.0, r * size]]), 30))
    monkeypatch.setattr(reference.workers, "in_workers", lambda *args: fits)
    synth.puzzle_dir(tmp_path)
    pz = replace(puzzle.load(tmp_path), rows=rows, cols=cols)
    picture = np.random.default_rng(1).integers(0, 255, (300, 300, 3), np.uint8)

    loc = reference.locate(pz, all_sides, picture)
    assert all(p.cell == tuple(map(int, pid.split("-"))) for pid, p in loc.placements.items())
    with pytest.raises(reference.LocateError, match=f"shows {rows} x {cols} .* swap"):
        reference.locate(replace(pz, rows=cols, cols=rows), all_sides, picture)
