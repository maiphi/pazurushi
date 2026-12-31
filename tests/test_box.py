from pathlib import Path

import cv2
import numpy as np
import pytest
import synth

from pazurushi import box, cli

GOLD = (70, 110, 125)
MARGINS = (140, 110, 75, 90)  # top, right, bottom, left
LID = (900, 1300)  # height, width


def lid(gold: bool = True) -> np.ndarray:
    top, right, bottom, left = MARGINS
    h, w = LID
    image = np.zeros((h, w, 3), np.uint8)
    image[:] = GOLD
    motif = synth.motif((h - top - bottom, w - left - right), seed=5)
    motif = np.clip(motif * 1.0 + 30, 40, 255).astype(np.uint8)
    if gold:
        image[top : h - bottom, left : w - right] = motif
        return image
    return cv2.resize(motif, (w, h))


def scan(image: np.ndarray, x: int, y: int, angle: float, bend: float = 0.0, seed: int = 0):
    """A 860 x 620 scan of the lid lying on a dark background, from lid position (x, y)."""
    size = (860, 620)
    m = cv2.getRotationMatrix2D((x + size[0] / 2, y + size[1] / 2), angle, 1.0)
    m[:, 2] -= (x, y)
    inv = cv2.invertAffineTransform(m)
    gx, gy = np.meshgrid(np.arange(size[0], dtype=float), np.arange(size[1], dtype=float))
    # A bent lid: displacement quadratic in the position on the glass.
    gx = gx + bend * ((gx / size[0] - 0.5) ** 2 * 4)
    mx = inv[0, 0] * gx + inv[0, 1] * gy + inv[0, 2]
    my = inv[1, 0] * gx + inv[1, 1] * gy + inv[1, 2]
    out = cv2.remap(image, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR)
    noise = np.random.default_rng(seed).integers(0, 6, out.shape).astype(np.uint8)
    return cv2.add(out, noise)


def scans(image: np.ndarray, bend: float = 0.0) -> list[np.ndarray]:
    places = [(-40, -40, 0.3), (480, -40, 0.8), (-40, 320, 0.0), (480, 320, 0.5)]
    return [scan(image, x, y, a, bend, seed) for seed, (x, y, a) in enumerate(places)]


@pytest.mark.parametrize("bend", [0.0, 4.0])
def test_lid_is_levelled_and_cropped(bend: float) -> None:
    result = box.compose(scans(lid(), bend))
    h, w = result.image.shape[:2]
    assert abs(h - LID[0]) <= 6 and abs(w - LID[1]) <= 6 + bend
    assert result.margin_px == pytest.approx(MARGINS, abs=6)
    assert result.uncovered < 0.002
    assert (result.image[..., 3] == 0).mean() < 0.02
    assert all(link.rms < 1.0 for link in result.stitched.links)
    assert result.warnings == []


def test_plain_margin_goes_on_over_bent_edges() -> None:
    image = lid()
    # The edge bulges inwards: bare cardboard, a thin gap and background instead of the margin.
    x = np.arange(LID[1])
    depth = 14 + 8 * np.sin(x / LID[1] * np.pi)
    y = np.arange(40)[:, None]
    image[:40][y < depth] = (225, 230, 230)
    image[:40][y < depth - 8] = (60, 80, 110)
    image[:40][y < depth - 14] = 0
    result = box.compose(scans(image))
    w = result.image.shape[1]
    margin = result.image[:60, 60 : w - 60, :3].astype(int)
    assert result.image[..., 3].all()
    assert np.abs(margin - GOLD).max() < 25
    assert result.image[-1, 60 : w - 60, :3].std(axis=0).max() < 6


def test_local_distortion_is_matched_in_blocks() -> None:
    tiles = scans(lid())
    # One scan is shifted by up to 8 px close to its lower end, which a polynomial cannot follow.
    h, w = tiles[1].shape[:2]
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    shift = 8 * np.exp(-(((y - h) / 120) ** 2)).astype(np.float32)
    tiles[1] = cv2.remap(tiles[1], x + shift, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    offsets = box.compose(tiles).stitched.offsets
    assert len(offsets) > 20
    assert np.median(offsets) < 0.5
    assert np.percentile(offsets, 95) < 2.0


def test_missing_scan_is_masked_not_cropped() -> None:
    result = box.compose(scans(lid())[1:])
    h, w = result.image.shape[:2]
    assert abs(h - LID[0]) <= 6 and abs(w - LID[1]) <= 6
    assert result.margin_px == pytest.approx(MARGINS, abs=6)
    assert not result.image[60:250, 60:400, 3].any()
    assert result.image[500:800, 60:1200, 3].all()
    assert any("in no scan" in warning for warning in result.warnings)


def test_lid_without_margin_is_levelled_by_its_edges() -> None:
    result = box.compose(scans(lid(gold=False)))
    assert result.margin_px is None
    h, w = result.image.shape[:2]
    assert abs(h - LID[0]) <= 6 and abs(w - LID[1]) <= 6


def test_lid_edge_outside_the_scans_is_an_error() -> None:
    with pytest.raises(box.BoxError, match="no lid edge found at: top"):
        box.compose([t[60:] for t in scans(lid())[:2]] + scans(lid())[2:])


def test_command_keeps_an_existing_reference(tmp_path: Path, capsys) -> None:
    for i, tile in enumerate(scans(lid())):
        cv2.imwrite(str(tmp_path / f"reference-{i:04}.png"), tile)
    command = ["reference", str(tmp_path), "--scale", "1"]
    assert cli.main(command) == 0
    out = tmp_path / "reference.png"
    assert cv2.imread(str(out), cv2.IMREAD_UNCHANGED).shape[2] == 4
    assert cli.main([*command, "--force"]) == 0  # its own result
    out.write_bytes(b"mine")
    assert cli.main(command) == 1
    assert "--force" in capsys.readouterr().err
    assert cli.main([*command, "--force"]) == 1
    assert "may be an original" in capsys.readouterr().err
    assert out.read_bytes() == b"mine"
