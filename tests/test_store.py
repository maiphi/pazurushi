"""Results of the steps: missing, unreadable and outdated files."""

import json
import shutil

import cv2
import numpy as np
import pytest
import synth

from pazurushi import puzzle, segment, session, sides, store
from pazurushi.cli import main
from pazurushi.puzzle import PuzzleError


def run(root, *commands: str) -> None:
    for command in commands:
        assert main([*command.split(), str(root)]) == 0, command


def error(root, command: str, capsys) -> str:
    capsys.readouterr()
    assert main([*command.split(), str(root)]) == 1
    return capsys.readouterr().err


def with_reference(root) -> None:
    synth.puzzle_dir(root)
    picture = cv2.imread(str(root / "ground_truth" / "assembled.png"))
    cv2.imwrite(str(root / "reference.png"), picture)
    toml = root / puzzle.PUZZLE_FILE
    toml.write_text('reference = "reference.png"\n' + toml.read_text())


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    """A puzzle after all steps, to be copied."""
    root = tmp_path_factory.mktemp("solved")
    with_reference(root)
    run(root, "segment", "sides", "groundtruth", "match", "score --truth", "locate", "solve")
    return root


@pytest.fixture
def copy(solved, tmp_path):
    return shutil.copytree(solved, tmp_path / "puzzle")


def recut(root) -> None:
    """Pieces from other settings."""
    run(root, "segment --threshold 45")


def test_a_missing_step_is_named(tmp_path, capsys) -> None:
    with_reference(tmp_path)
    for command in ("sides", "match", "score"):
        assert "run 'pazurushi segment' first" in error(tmp_path, command, capsys)
    run(tmp_path, "segment")
    for command in ("match", "score", "locate", "solve"):
        assert "run 'pazurushi sides' first" in error(tmp_path, command, capsys)
    run(tmp_path, "sides")
    assert "run 'pazurushi match' first" in error(tmp_path, "score", capsys)
    assert "run 'pazurushi score' first" in error(tmp_path, "solve", capsys)


def test_outdated_results_are_refused(copy, capsys) -> None:
    recut(copy)
    assert "run 'pazurushi sides'" in error(copy, "solve", capsys)
    run(copy, "sides")
    assert "run 'pazurushi match'" in error(copy, "solve", capsys)
    assert "run 'pazurushi match'" in error(copy, "score", capsys)
    with pytest.raises(PuzzleError, match="run 'pazurushi match'"):
        session.open_workspace(puzzle.load(copy))
    run(copy, "match")
    assert "run 'pazurushi score'" in error(copy, "solve", capsys)
    run(copy, "score --truth")
    assert "run 'pazurushi locate'" in error(copy, "solve", capsys)
    run(copy, "solve --no-reference", "locate")
    run(copy, "solve")


def test_the_same_result_keeps_the_later_ones(copy) -> None:
    run(copy, "segment", "sides", "solve")


def test_another_picture_needs_locate(copy, capsys) -> None:
    path = copy / "reference.png"
    cv2.imwrite(str(path), np.full((300, 400, 3), 128, np.uint8))
    assert "run 'pazurushi locate'" in error(copy, "solve", capsys)
    # The new picture shows nothing: the old places are not used any more.
    assert "no features in the reference image; 'solve' will do without" in error(
        copy, "locate", capsys
    )
    run(copy, "solve")
    assert "pieces located" not in capsys.readouterr().out


def test_new_places_need_only_solve(copy, capsys) -> None:
    path = copy / "reference.png"
    cv2.imwrite(str(path), cv2.imread(str(path))[2:, 2:])
    run(copy, "locate")
    with pytest.raises(PuzzleError, match="different work/reference.json: run 'pazurushi solve'"):
        session.open_workspace(puzzle.load(copy))
    run(copy, "solve")
    session.open_workspace(puzzle.load(copy)).session.close()


def test_places_are_not_used_without_the_reference(copy, capsys) -> None:
    toml = copy / puzzle.PUZZLE_FILE
    lines = toml.read_text().splitlines()
    toml.write_text("\n".join(x for x in lines if not x.startswith("reference")))
    capsys.readouterr()
    run(copy, "solve")
    assert "pieces located" not in capsys.readouterr().out


def test_a_damaged_scan_is_reported(tmp_path, capsys) -> None:
    synth.puzzle_dir(tmp_path)
    scan = puzzle.load(tmp_path).scans[0].path
    scan.write_bytes(scan.read_bytes()[:3000])
    assert f"cannot read {scan}" in error(tmp_path, "segment", capsys)


@pytest.mark.parametrize("content", [b"", b"{", b"[]", b'{"version": 99}', b"\xff\xfe"])
def test_damaged_results_are_reported(copy, capsys, content: bytes) -> None:
    (copy / "pieces" / sides.SIDES_FILE).write_bytes(content)
    assert "run 'pazurushi sides' again" in error(copy, "match", capsys)
    (copy / "pieces" / segment.CONTOURS_FILE).write_bytes(content)
    assert "run 'pazurushi segment'" in error(copy, "sides", capsys)


def test_ground_truth_with_unknown_pieces_is_not_used(copy, capsys) -> None:
    path = copy / "ground_truth" / "solution.json"
    path.write_text(path.read_text().replace("T1-01", "T1-77"))
    capsys.readouterr()
    run(copy, "match")
    assert "no evaluation: 1 pieces of the ground truth do not exist" in capsys.readouterr().out
    assert "needs ground truth" in error(copy, "score --truth", capsys)


def test_files_without_fingerprints_stay_readable(copy) -> None:
    for name in ("pieces/pieces.json", "pieces/sides.json", "work/twins.json", "work/matches.json"):
        path = copy / name
        doc = json.loads(path.read_text())
        del doc[store.INPUTS]
        path.write_text(json.dumps(doc))
    (copy / "work" / "scores.json").unlink()
    run(copy, "score --truth", "locate", "solve")


def test_the_puzzle_directory_may_be_moved(solved, copy) -> None:
    assert copy != solved
    run(copy, "solve")


def test_changed_dpi_is_reported(copy, capsys) -> None:
    toml = copy / puzzle.PUZZLE_FILE
    lines = ["dpi = 77" if x.startswith("dpi") else x for x in toml.read_text().splitlines()]
    toml.write_text("\n".join(lines))
    capsys.readouterr()
    run(copy, "match")
    assert "dpi in puzzle.toml has changed" in capsys.readouterr().err


def test_a_result_is_never_half_written(tmp_path) -> None:
    path = tmp_path / "work" / "x.json"
    store.write_json(path, {"a": 1})
    other = tmp_path / "other.json"
    other.write_text("not ours")
    path.unlink()
    path.symlink_to(other)
    store.write_json(path, {"a": 2})
    assert other.read_text() == "not ours" and json.loads(path.read_text()) == {"a": 2}
    assert [p.name for p in path.parent.iterdir()] == ["x.json"]


@pytest.mark.parametrize("command", ["match", "score --truth"])
def test_show_needs_a_side_with_a_partner(copy, capsys, command: str) -> None:
    assert "there is no side 'nobody/0'" in error(copy, f"{command} --show nobody/0", capsys)
    flat = next(
        f"{ps.id}/{n}"
        for ps in sides.load(puzzle.load(copy))
        for n, s in enumerate(ps.sides)
        if s.kind == sides.FLAT
    )
    assert "is a straight side" in error(copy, f"{command} --show {flat}", capsys)


def test_score_tells_what_is_off_without_loops(copy, capsys) -> None:
    toml = copy / puzzle.PUZZLE_FILE
    toml.write_text(toml.read_text() + "[matching]\nloops = 0\n")
    capsys.readouterr()
    run(copy, "score --truth")
    assert "off, and with them learn and border" in capsys.readouterr().out


def test_another_file_as_reference_needs_locate(copy, capsys) -> None:
    shutil.copy(copy / "reference.png", copy / "other.png")
    toml = copy / puzzle.PUZZLE_FILE
    toml.write_text(toml.read_text().replace('"reference.png"', '"other.png"'))
    assert "made from another image: run 'pazurushi locate'" in error(copy, "solve", capsys)


def test_simulating_the_user_needs_the_ground_truth(copy, capsys) -> None:
    shutil.rmtree(copy / "ground_truth")
    solution = copy / "work" / "solution.json"
    solution.unlink()
    assert "needs ground truth" in error(copy, "solve --simulate-user", capsys)
    assert not solution.exists()  # noticed before solving


@pytest.mark.parametrize("adopted", [False, True])
def test_no_evaluation_with_the_ground_truth_of_other_pieces(copy, capsys, adopted: bool) -> None:
    if adopted:
        run(copy, "groundtruth --solution " + str(copy / "work" / "solution.json"))
    capsys.readouterr()
    run(copy, "match")
    assert "no evaluation" not in capsys.readouterr().out
    # The same pieces with other numbers.
    cv2.imwrite(str(copy / "T1.png"), cv2.rotate(cv2.imread(str(copy / "T1.png")), cv2.ROTATE_180))
    run(copy, "segment", "sides")
    capsys.readouterr()
    for command in ("match", "score", "locate", "solve"):
        run(copy, command)
        out = capsys.readouterr().out
        assert "no evaluation: 6 pieces of the ground truth are other ones now" in out, command
        assert "truth  " not in out, command
    assert "needs ground truth" in error(copy, "score --truth", capsys)
    if not adopted:
        run(copy, "groundtruth", "match")
        assert "no evaluation" not in capsys.readouterr().out


def test_ground_truth_of_older_versions_is_used(copy, capsys) -> None:
    path = copy / "ground_truth" / "solution.json"
    doc = json.loads(path.read_text())
    assert doc.pop("places")
    path.write_text(json.dumps(doc))
    capsys.readouterr()
    run(copy, "solve")
    assert "cells 6/6 right" in capsys.readouterr().out
