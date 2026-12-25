import math
from pathlib import Path

import cv2
import numpy as np
import pytest
import synth

from pazurushi import groundtruth, mosaic, puzzle, segment, sides


def make_tile(img: np.ndarray, x0: int, x1: int, angle_deg: float, offset, seed: int):
    """Columns x0..x1 of img, rotated about the crop centre and shifted on a dark canvas with
    fresh noise. Returns the tile and the 2x3 transform tile -> img."""
    crop = img[:, x0:x1].astype(np.float32)
    h, w = crop.shape[:2]
    size = (w + 80, h + 80)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    m[:, 2] += offset
    warped = cv2.warpAffine(crop, m, size, flags=cv2.INTER_LINEAR)
    cover = cv2.warpAffine(np.ones((h, w), np.float32), m, size)[..., None]
    rng = np.random.default_rng(seed)
    noise = rng.integers(1, 8, (size[1], size[0], 3)).astype(np.float32)
    tile = np.round(warped + noise * (1 - cover)).astype(np.uint8)
    # Inverse of crop -> tile, then shift by x0.
    inv = cv2.invertAffineTransform(m)
    inv[0, 2] += x0
    return tile, inv


def test_fit_rigid_recovers_transform() -> None:
    rng = np.random.default_rng(0)
    src = rng.uniform(0, 100, (20, 2))
    m = mosaic.rigid(math.radians(7.0), 12.0, -3.0)
    np.testing.assert_allclose(mosaic.fit_rigid(src, mosaic.apply(m, src)), m, atol=1e-9)


def test_tiles_without_overlap_are_rejected() -> None:
    img = np.round(synth.motif((200, 400), seed=1)).astype(np.uint8)
    a, _ = make_tile(img, 0, 190, 0.0, (40, 40), 1)
    b, _ = make_tile(img, 210, 400, 1.0, (40, 40), 2)
    with pytest.raises(ValueError, match="no consistent overlap"):
        mosaic.stitch([a, b])


def test_tiled_ground_truth_matches_single_image(tmp_path: Path) -> None:
    synth.puzzle_dir(tmp_path)
    pz = puzzle.load(tmp_path)
    scan = segment.read_scan(pz.scans[0])
    result = segment.segment_scan(scan, "T1", segment.SegmentParams())
    segment.save(pz, [result], {"T1": scan})
    pieces = segment.load(pz)
    all_sides = [sides.analyze_piece(p, sides.SidesParams()) for p in pieces]
    params = groundtruth.GroundTruthParams()
    assembled = cv2.imread(str(pz.ground_truth_dir / "assembled.png"))
    single = groundtruth.solve(pz, pieces, all_sides, assembled, params)

    # Two tiles overlapping by about one piece, the second rotated by 2 degrees.
    w = assembled.shape[1]
    t0, m0 = make_tile(assembled, 0, int(0.62 * w), 0.0, (40, 40), 1)
    t1, m1 = make_tile(assembled, int(0.38 * w), w, 2.0, (30, 50), 2)
    stitched = mosaic.stitch([t0, t1])
    assert len(stitched.links) == 1
    assert stitched.links[0].rms < 0.5
    assert stitched.warnings == []

    # Tile 1 relative to tile 0 as constructed.
    def to_tile0(m_tile):
        full = np.vstack([cv2.invertAffineTransform(m0), [0, 0, 1]]) @ np.vstack(
            [m_tile, [0, 0, 1]]
        )
        return full[:2]

    expected = to_tile0(m1)
    got = np.vstack([cv2.invertAffineTransform(stitched.transforms[0]), [0, 0, 1]]) @ np.vstack(
        [stitched.transforms[1], [0, 0, 1]]
    )
    probe = np.array([[0.0, 0.0], [200.0, 0.0], [0.0, 200.0]])
    d = mosaic.apply(got[:2], probe) - mosaic.apply(expected, probe)
    assert np.abs(d).max() < 0.3

    tiled = groundtruth.solve(pz, pieces, all_sides, stitched.image, params)
    assert tiled.warnings == []
    assert tiled.pairs == single.pairs
    assert tiled.cells == single.cells


def test_mosaic_prefers_tile_showing_the_puzzle(tmp_path: Path) -> None:
    # Pieces lifted off the glass at a scan border appear black, connected to the background.
    # The mosaic must take that area from the other tile even where it lies deeper in this one.
    synth.puzzle_dir(tmp_path)
    assembled = cv2.imread(str(tmp_path / "ground_truth" / "assembled.png"))
    h, w = assembled.shape[:2]
    t0, _ = make_tile(assembled, 0, int(0.62 * w), 0.0, (40, 40), 1)
    t1, _ = make_tile(assembled, int(0.38 * w), w, 0.0, (40, 40), 2)
    x0, x1, depth = int(0.42 * w), int(0.5 * w), 80
    t0[: 40 + depth, 40 + x0 : 40 + x1] = 3
    stitched = mosaic.stitch([t0, t1])
    back = cv2.warpAffine(
        stitched.image, cv2.invertAffineTransform(stitched.transforms[0]), t0.shape[1::-1]
    )
    region = (slice(40, 40 + depth), slice(40 + x0 + 4, 40 + x1 - 4))
    diff = np.abs(back[region].astype(float) - assembled[0:depth, x0 + 4 : x1 - 4])
    assert diff.mean() < 5


def test_load_image_resamples_to_puzzle_dpi(tmp_path: Path) -> None:
    from PIL import Image

    img = np.round(synth.motif((100, 160), seed=3)).astype(np.uint8)
    path = tmp_path / "tile.png"
    Image.fromarray(img).save(path, dpi=(100, 100))
    loaded, scale = groundtruth.load_image(path, 150.0)
    assert scale == pytest.approx(1.5)
    assert loaded.shape[:2] == (150, 240)
    same, scale = groundtruth.load_image(path, 100.0)
    assert scale == 1.0 and same.shape[:2] == (100, 160)
    _, scale = groundtruth.load_image(path, 150.0, image_dpi=75.0)
    assert scale == pytest.approx(2.0)
