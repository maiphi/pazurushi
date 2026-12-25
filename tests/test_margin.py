import cv2
import numpy as np
import pytest

from pazurushi import margin, sides
from pazurushi.puzzle import Puzzle

GOLD = (58, 118, 136)


@pytest.fixture
def pieces(tmp_path):
    """Writes pieces with a given share of gold: flat pieces and inner pieces."""
    (tmp_path / "pieces").mkdir()
    rng = np.random.default_rng(1)
    corners = np.array([[0.0, 0.0], [80.0, 0.0], [80.0, 80.0], [0.0, 80.0]])

    def write(flat: list[float], inner: list[float]):
        out = []
        for name, shares in (("f", flat), ("i", inner)):
            for n, share in enumerate(shares):
                image = np.zeros((80, 80, 4), np.uint8)
                # A blotchy motif and slightly noisy gold.
                blotches = cv2.resize(
                    rng.integers(0, 255, (8, 8, 3), np.uint8), (80, 80), interpolation=0
                )
                image[:, :, :3] = blotches
                gold = GOLD + rng.normal(0, 4, (80, round(80 * share), 3))
                image[:, : gold.shape[1], :3] = gold.clip(0, 255)
                image[:, :, 3] = 255
                cv2.imwrite(str(tmp_path / "pieces" / f"{name}{n}.png"), image)
                kinds = ["flat" if name == "f" else "tab", "tab", "blank", "tab"]
                side_list = [sides.Side(k, 0, 0, 80.0, 0.0) for k in kinds]
                out.append(sides.PieceSides(f"{name}{n}", "", corners, 0.0, 0.0, side_list))
        return Puzzle(root=tmp_path, name="t", piece_count=9, dpi=100.0, scans=()), out

    return write


def test_plain_pieces_belong_to_the_margin(pieces) -> None:
    found = margin.find(*pieces([1, 1, 1, 1, 0.5], [1, 0.9, 0.5, 0, 0]))
    assert found == {"f0", "f1", "f2", "f3", "i0"}


def test_motif_up_to_the_border_has_no_margin(pieces) -> None:
    assert margin.find(*pieces([0, 0, 0, 0.5, 1], [1, 0, 0])) == frozenset()
