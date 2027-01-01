"""Writing image files."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from pazurushi import images
from pazurushi.puzzle import PuzzleError


@pytest.mark.parametrize("made_by", [None, "reference"])
def test_a_small_image_that_does_not_fit_on_the_disk_is_reported(
    tmp_path: Path, made_by: str | None
) -> None:
    resource = pytest.importorskip("resource", reason="needs a limit for the size of files")
    path = tmp_path / "piece.png"
    images.write(path, np.zeros((20, 20, 3), np.uint8), made_by)
    before = path.read_bytes()
    limits = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (10, limits[1]))
    try:
        with pytest.raises(PuzzleError, match="cannot write image"):
            images.write(path, np.full((20, 20, 3), 255, np.uint8), made_by)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, limits)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    ("name", "made_by"), [("a.png", None), ("a.PNG", None), ("a.jpg", None), ("a.png", "reference")]
)
def test_written_images_can_be_read(tmp_path: Path, name: str, made_by: str | None) -> None:
    image = np.zeros((30, 40, 3), np.uint8)
    image[:, 20:] = (200, 100, 50)
    images.write(tmp_path / name, image, made_by)
    read = cv2.imread(str(tmp_path / name))
    assert np.abs(read.astype(int) - image).mean() <= (2 if name == "a.jpg" else 0)
    assert images.made_by(tmp_path / name) == made_by
