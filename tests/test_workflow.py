"""The commands one after the other, as in the quick start of the README."""

import cv2
import pytest
import synth

from pazurushi import puzzle, solver
from pazurushi.cli import main


@pytest.mark.parametrize("standing", [False, True])
def test_reference_helps_without_rows_and_cols(tmp_path, capsys, standing: bool) -> None:
    synth.puzzle_dir(tmp_path)
    picture = cv2.imread(str(tmp_path / "ground_truth" / "assembled.png"))
    if standing:
        picture = cv2.rotate(picture, cv2.ROTATE_90_CLOCKWISE)
    cv2.imwrite(str(tmp_path / "reference.png"), picture)
    toml = tmp_path / puzzle.PUZZLE_FILE
    lines = [x for x in toml.read_text().splitlines() if not x.startswith(("rows", "cols"))]
    toml.write_text("\n".join(['reference = "reference.png"', *lines]))
    for command in (["segment"], ["sides"], ["groundtruth"], ["match"], ["score", "--truth"]):
        assert main([*command, str(tmp_path)]) == 0
    assert main(["locate", str(tmp_path)]) == 0
    capsys.readouterr()
    assert main(["solve", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "reference 6/6 pieces located" in out
    assert "cells 6/6 right" in out
    # The solution lies like the picture.
    frame = solver.load(puzzle.load(tmp_path)).frame
    assert (frame.rows, frame.cols) == ((3, 2) if standing else (2, 3))
