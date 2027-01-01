from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import synth
from PIL import Image

from pazurushi import extraction, images, puzzle, segment

PARAMS = segment.SegmentParams()


def blank_scan(h: int = 400, w: int = 500, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(1, 8, size=(h, w, 3), dtype=np.uint8)


def draw_disc(img: np.ndarray, center: tuple[float, float], radius: float, color) -> None:
    """Anti-aliased disc via 4x supersampling, so the true edge is known to sub-pixel accuracy."""
    s = 4
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0 : h * s, 0 : w * s]
    inside = ((xx + 0.5) / s - 0.5 - center[0]) ** 2 + (
        (yy + 0.5) / s - 0.5 - center[1]
    ) ** 2 <= radius**2
    coverage = inside.reshape(h, s, w, s).mean(axis=(1, 3))[..., None]
    img[:] = (img * (1 - coverage) + np.array(color) * coverage).astype(np.uint8)


def test_disc_contour_is_subpixel_accurate() -> None:
    img = blank_scan()
    center, radius = (200.3, 180.7), 60.0
    draw_disc(img, center, radius, (180, 160, 140))
    result = segment.segment_scan(img, "T1", PARAMS)
    assert len(result.pieces) == 1
    piece = result.pieces[0]
    x, y, _, _ = piece.bbox
    r = np.linalg.norm(piece.contour + (x, y) - center, axis=1)
    assert r.mean() == pytest.approx(radius, abs=0.05)
    assert r.std() < 0.1
    assert piece.area_px > 0
    assert piece.centroid == pytest.approx(center, abs=0.05)


def test_dark_motif_holes_are_filled() -> None:
    img = blank_scan()
    cv2.rectangle(img, (100, 100), (300, 250), (200, 200, 200), cv2.FILLED)
    cv2.rectangle(img, (150, 150), (200, 200), (3, 3, 3), cv2.FILLED)  # black motif area
    result = segment.segment_scan(img, "T1", PARAMS)
    assert len(result.pieces) == 1
    assert result.pieces[0].area_px == pytest.approx(201 * 151, rel=0.02)


def test_reading_order_dust_and_border() -> None:
    img = blank_scan(h=600, w=700)
    # Two rows, slightly misaligned in y, inserted out of order.
    for x, y in [(450, 110), (100, 90), (230, 100), (110, 330), (440, 320)]:
        cv2.rectangle(img, (x, y), (x + 120, y + 120), (150, 150, 150), cv2.FILLED)
    cv2.circle(img, (650, 550), 3, (200, 200, 200), cv2.FILLED)  # dust
    cv2.rectangle(img, (0, 500), (100, 590), (150, 150, 150), cv2.FILLED)  # touches border

    result = segment.segment_scan(img, "T7", PARAMS)
    corners = [np.round(p.contour.min(axis=0) + p.bbox[:2]) for p in result.pieces]
    expected = [(100, 90), (230, 100), (450, 110), (110, 330), (440, 320)]
    np.testing.assert_allclose(corners, expected, atol=1)
    assert [p.id for p in result.pieces] == ["T7-01", "T7-02", "T7-03", "T7-04", "T7-05"]
    assert len(result.warnings) == 1
    assert "touches the scan border" in result.warnings[0]


def test_merged_pieces_are_reported() -> None:
    img = blank_scan(h=500, w=700)
    for x in (50, 250):
        cv2.rectangle(img, (x, 50), (x + 100, 150), (150, 150, 150), cv2.FILLED)
    cv2.rectangle(img, (450, 50), (650, 150), (150, 150, 150), cv2.FILLED)  # two touching pieces
    result = segment.segment_scan(img, "T1", PARAMS)
    assert len(result.pieces) == 3
    assert any("merged" in w for w in result.warnings)


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    img = blank_scan()
    draw_disc(img, (120, 120), 50, (90, 160, 200))
    cv2.rectangle(img, (250, 80), (400, 300), (40, 120, 220), cv2.FILLED)
    cv2.imwrite(str(tmp_path / "A.png"), img)
    (tmp_path / puzzle.PUZZLE_FILE).write_text(
        'name = "t"\npiece_count = 2\ndpi = 100\nscans = ["A.png"]\n'
    )
    pz = puzzle.load(tmp_path)
    images = {"A": segment.read_scan(pz.scans[0])}
    results = [segment.segment_scan(images["A"], "A", PARAMS)]
    segment.save(pz, results, images)
    segment.write_debug(pz, results[0], images["A"])

    loaded = segment.load(pz)
    assert [p.id for p in loaded] == ["A-01", "A-02"]
    for original, restored in zip(results[0].pieces, loaded, strict=True):
        assert restored.bbox == original.bbox
        np.testing.assert_array_equal(restored.contour, original.contour)

    crop = Image.open(pz.pieces_dir / "A-01.png")
    assert crop.mode == "RGBA"
    alpha = np.asarray(crop)[:, :, 3]
    assert alpha[alpha.shape[0] // 2, alpha.shape[1] // 2] == 255
    assert alpha[0, 0] == 0
    assert (pz.pieces_dir / "debug" / "A.png").is_file()

    # A second run must not leave stale piece files behind.
    results = [segment.segment_scan(images["A"][:, :220].copy(), "A", PARAMS)]
    segment.save(pz, results, {"A": images["A"][:, :220].copy()})
    assert sorted(p.name for p in pz.pieces_dir.glob("*.png")) == ["A-01.png"]


def test_save_keeps_scans_in_the_pieces_directory(tmp_path: Path) -> None:
    pieces_dir = tmp_path / "pieces"
    pieces_dir.mkdir()
    img = blank_scan()
    draw_disc(img, (120, 120), 50, (90, 160, 200))
    for name in ("01.png", "unrelated.png"):
        cv2.imwrite(str(pieces_dir / name), img)
    before = {p: p.read_bytes() for p in pieces_dir.iterdir()}
    toml = tmp_path / puzzle.PUZZLE_FILE
    toml.write_text('name = "t"\npiece_count = 1\ndpi = 100\nscans = ["pieces/01.png"]\n')
    pz = puzzle.load(tmp_path)
    results = [segment.segment_scan(img, "01", PARAMS)]
    for _ in range(2):
        segment.save(pz, results, {"01": img})
        segment.write_debug(pz, results[0], img)
    assert {p: p.read_bytes() for p in before} == before
    assert (pieces_dir / "01-01.png").is_file()


def test_save_refuses_to_overwrite_a_scan(tmp_path: Path) -> None:
    pieces_dir = tmp_path / "pieces"
    pieces_dir.mkdir()
    img = blank_scan()
    draw_disc(img, (120, 120), 50, (90, 160, 200))
    scan = pieces_dir / "01-01.png"
    cv2.imwrite(str(scan), img)
    before = scan.read_bytes()
    toml = tmp_path / puzzle.PUZZLE_FILE
    toml.write_text('name = "t"\npiece_count = 1\ndpi = 100\nscans = ["pieces/01-01.png"]\n')
    results = [segment.segment_scan(img, "01", PARAMS)]
    with pytest.raises(puzzle.PuzzleError, match="in the way"):
        segment.save(puzzle.load(tmp_path), results, {"01": img})
    assert scan.read_bytes() == before


@pytest.fixture
def one_piece(tmp_path: Path):
    """A puzzle with one scan in the pieces directory, and a function that saves its piece."""
    img = blank_scan()
    draw_disc(img, (120, 120), 50, (90, 160, 200))
    (tmp_path / "pieces").mkdir()
    cv2.imwrite(str(tmp_path / "pieces" / "scan.png"), img)
    toml = 'name = "t"\npiece_count = 1\ndpi = 100\nscans = ["pieces/scan.png"]\n'
    (tmp_path / puzzle.PUZZLE_FILE).write_text(toml)
    results = [segment.segment_scan(img, "scan", PARAMS)]
    return tmp_path, lambda: segment.save(puzzle.load(tmp_path), results, {"scan": img})


@pytest.mark.parametrize("listed_before", [False, True])
def test_save_keeps_unlisted_scans_named_like_a_crop(one_piece, listed_before: bool) -> None:
    root, save = one_piece
    if listed_before:
        save()
    original = root / "pieces" / "scan-01.png"
    cv2.imwrite(str(original), blank_scan())
    before = original.read_bytes()
    with pytest.raises(puzzle.PuzzleError, match="not made by 'segment'"):
        save()
    assert original.read_bytes() == before


def test_save_does_not_write_through_links(one_piece) -> None:
    root, save = one_piece
    original = root / "original.png"
    cv2.imwrite(str(original), blank_scan())
    before = original.read_bytes()
    (root / "pieces" / "scan-01.png").symlink_to(original)
    with pytest.raises(puzzle.PuzzleError, match="not made by"):
        save()
    assert original.read_bytes() == before


def test_save_keeps_other_files_in_the_debug_directory(one_piece) -> None:
    root, save = one_piece
    save()
    debug = root / "pieces" / "debug"
    debug.mkdir()
    for name in ("mine.png", "scan.png", "sides.png"):
        (debug / name).write_bytes(b"x")
    save()
    assert [p.name for p in debug.iterdir()] == ["mine.png"]


def test_interrupted_save_can_be_repeated(one_piece, monkeypatch) -> None:
    root, save = one_piece
    save()
    with monkeypatch.context() as m:
        m.setattr(np, "savez_compressed", lambda *_, **__: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            save()
    with pytest.raises(puzzle.PuzzleError, match="interrupted"):
        segment.load(puzzle.load(root))
    save()
    assert len(segment.load(puzzle.load(root))) == 1


def test_failed_crop_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "taken.png").mkdir()
    with pytest.raises(puzzle.PuzzleError, match="cannot write image"):
        images.write(tmp_path / "taken.png", blank_scan())
    assert [p.name for p in tmp_path.iterdir()] == ["taken.png"]


def test_touching_pieces_are_separated() -> None:
    outlines = [
        synth.piece_outline(["flat", "flat", "tab", "flat"], 150, 150, 0, (150, 120))[0],
        synth.piece_outline(["tab", "flat", "flat", "flat"], 150, 150, 0, (150, 0))[0],
    ]
    # Let the bulbs overlap by one pixel.
    outlines[1][:, 1] += outlines[0][:, 1].max() - outlines[1][:, 1].min() - 1
    # Single pieces define the typical area.
    outlines += [synth.piece_outline(["flat"] * 4, 150, 150, 0, (400, y))[0] for y in (120, 400)]
    result = segment.segment_scan(synth.render(outlines, (900, 550)), "T1", PARAMS)
    assert len(result.pieces) == 4
    assert "separated 2 touching pieces" in result.warnings[0]
    touching = sorted(
        (p for p in result.pieces if p.centroid[0] < 275), key=lambda p: p.centroid[1]
    )
    for piece, outline in zip(touching, outlines[:2], strict=True):
        assert piece.area_px == pytest.approx(segment._signed_area(outline), rel=0.01)


def test_dark_motif_on_uneven_background() -> None:
    """Background varies by more than the contrast of the dark half of the piece."""
    x = np.linspace(0, 1, 500)
    img = np.repeat((14 + 14 * (1 - x) ** 2)[None, :], 400, axis=0)
    img[100:300, 180:380] += 120
    img[150:300, 180:380] -= 104
    result = segment.segment_scan(
        np.repeat(np.round(img).astype(np.uint8)[..., None], 3, axis=2), "T1", PARAMS
    )
    assert len(result.pieces) == 1
    assert result.pieces[0].area_px == pytest.approx(200 * 200, rel=0.02)


def test_halo_of_white_piece_is_not_foreground() -> None:
    img = blank_scan()
    img[100:300, 280:300] += 13  # halo to the right of the piece
    cv2.rectangle(img, (100, 100), (279, 299), (250, 250, 250), cv2.FILLED)
    result = segment.segment_scan(img, "T1", PARAMS)
    assert len(result.pieces) == 1
    assert result.pieces[0].area_px == pytest.approx(180 * 200, rel=0.01)


@pytest.mark.parametrize(("center_y", "kept"), [(61.5, True), (57.0, False)])
def test_piece_next_to_scan_border(center_y: float, kept: bool) -> None:
    """A piece one pixel away from the border is complete although its blur reaches it."""
    img = blank_scan()
    draw_disc(img, (200, center_y), 60.0, (200, 200, 200))
    result = segment.segment_scan(img, "T1", PARAMS)
    assert len(result.pieces) == kept
    assert len(result.warnings) == (not kept)


def rectangles(root: Path, places, name: str = "A") -> puzzle.Puzzle:
    """A puzzle with one scan that shows a rectangle at each place."""
    img = blank_scan()
    for x, y in places:
        cv2.rectangle(img, (x, y), (x + 100, y + 100), (40, 120, 220), cv2.FILLED)
    cv2.imwrite(str(root / f"{name}.png"), img)
    (root / puzzle.PUZZLE_FILE).write_text(
        f'name = "t"\npiece_count = 3\ndpi = 100\nscans = ["{name}.png"]\n[rim]\nremove = false\n'
    )
    return puzzle.load(root)


def cut_out(pz: puzzle.Puzzle, drop: int | None = None) -> extraction.Numbers | None:
    """Run ``segment``, as if the piece at index ``drop`` was not found."""
    images = {scan.tray: segment.read_scan(scan) for scan in pz.scans}
    results = [segment.segment_scan(images[s.tray], s.tray, PARAMS) for s in pz.scans]
    if drop is not None:
        kept = [p for i, p in enumerate(results[0].pieces) if i != drop]
        # Numbered in reading order, as if the piece had not been there.
        results[0].pieces = [
            replace(p, id=f"A-{i:02d}", index=i) for i, p in enumerate(kept, start=1)
        ]
    results, numbers = extraction.keep_numbers(pz, results)
    segment.save(pz, results, images)
    return numbers


def places_by_id(pz: puzzle.Puzzle) -> dict[str, tuple[int, int]]:
    return {p.id: (round(p.centroid[0]), round(p.centroid[1])) for p in segment.load(pz)}


def test_pieces_keep_their_numbers(tmp_path: Path) -> None:
    pz = rectangles(tmp_path, [(30, 50), (180, 50), (330, 50)])
    assert cut_out(pz) is None
    first = places_by_id(pz)
    numbers = cut_out(pz, drop=0)
    assert numbers.gone == ["A-01"] and numbers.new == []
    assert places_by_id(pz) == {pid: at for pid, at in first.items() if pid != "A-01"}
    assert not (pz.pieces_dir / "A-01.png").exists()
    # The number is still known when the piece is found again.
    numbers = cut_out(pz)
    assert numbers.gone == [] and places_by_id(pz) == first


def test_a_new_piece_gets_a_free_number(tmp_path: Path) -> None:
    pz = rectangles(tmp_path, [(30, 50), (180, 50), (330, 50)])
    cut_out(pz, drop=0)
    first = places_by_id(pz)
    assert first == {"A-01": (230, 100), "A-02": (380, 100)}
    assert cut_out(pz).new == ["A-03"]
    assert places_by_id(pz) == first | {"A-03": (80, 100)}


def test_a_replaced_scan_starts_again(tmp_path: Path) -> None:
    cut_out(rectangles(tmp_path, [(30, 50), (180, 50), (330, 50)]))
    pz = rectangles(tmp_path, [(180, 50), (330, 50)])
    cut_out(pz)
    assert places_by_id(pz) == {"A-01": (230, 100), "A-02": (380, 100)}
    cut_out(pz)
    assert len(places_by_id(pz)) == 2


def test_a_bright_background_is_reported_as_such(tmp_path: Path) -> None:
    cv2.imwrite(str(tmp_path / "A.png"), np.full((400, 500, 3), 240, np.uint8))
    (tmp_path / puzzle.PUZZLE_FILE).write_text(
        'name = "t"\npiece_count = 3\ndpi = 100\nscans = ["A.png"]\n'
    )
    with pytest.raises(puzzle.PuzzleError, match="background has to be darker"):
        extraction.segment_scans(puzzle.load(tmp_path), segment.SegmentParams())


def test_save_keeps_a_file_that_is_no_image(one_piece) -> None:
    root, save = one_piece
    save()
    crop = root / "pieces" / "scan-01.png"
    crop.write_text("not a crop")
    with pytest.raises(puzzle.PuzzleError, match="was not made by 'segment'"):
        save()
    assert crop.read_text() == "not a crop"
