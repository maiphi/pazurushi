from pathlib import Path

import pytest
from PIL import Image

from pazurushi import puzzle
from pazurushi.cli import main


def make_image(path: Path, size=(40, 30), dpi=100) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size).save(path, dpi=(dpi, dpi))
    return path


def write_toml(root: Path, body: str) -> None:
    (root / puzzle.PUZZLE_FILE).write_text(body)


BASE = """\
name = "test"
piece_count = 24
dpi = 100
scans = ["scans/*.png"]
"""


@pytest.fixture
def puzzle_dir(tmp_path: Path) -> Path:
    make_image(tmp_path / "scans" / "T001.png")
    make_image(tmp_path / "scans" / "T002.png")
    make_image(tmp_path / "reference.png")
    return tmp_path


def test_load_minimal(puzzle_dir: Path) -> None:
    write_toml(puzzle_dir, BASE)
    pz = puzzle.load(puzzle_dir)
    assert pz.name == "test"
    assert pz.piece_count == 24
    assert [s.tray for s in pz.scans] == ["T001", "T002"]
    assert pz.reference is None
    assert pz.px_to_mm(100) == pytest.approx(25.4)


def test_load_full(puzzle_dir: Path) -> None:
    write_toml(
        puzzle_dir,
        BASE + 'reference = "reference.png"\nrows = 4\ncols = 6\nwidth_mm = 240\nheight_mm = 160\n',
    )
    pz = puzzle.load(puzzle_dir)
    assert pz.reference == puzzle_dir.resolve() / "reference.png"
    assert (pz.rows, pz.cols, pz.width_mm) == (4, 6, 240.0)


def test_reference_excluded_from_scans(puzzle_dir: Path) -> None:
    write_toml(
        puzzle_dir,
        BASE.replace('"scans/*.png"', '"*.png", "scans/*.png"') + 'reference = "reference.png"\n',
    )
    assert [s.tray for s in puzzle.load(puzzle_dir).scans] == ["T001", "T002"]


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ("rows = 4\ncols = 5\n", "does not match piece_count"),
        ("rows = 4\n", "must be given together"),
        ('reference = "missing.png"\n', "not found"),
        ("rows = -4\ncols = -6\n", "at least 2"),
        ("rows = 1\ncols = 24\n", "at least 2"),
        ('boarder = ["top"]\n', "unknown key 'boarder'"),
        ("[solv]\nislands = true\n", "unknown key 'solv'"),
        ("width_mm = nan\n", "'width_mm' must be positive"),
        ("[rim]\nmargin_mm = nan\n", "invalid value"),
        ("[solve]\nmin_share = 7\n", "invalid value"),
        ("[solve]\nmin_share = nan\n", "invalid value"),
        ("[rim]\ntapper_mm = 0.2\n", "unknown key 'tapper_mm'"),
        ("[rim]\nparallax = 0.006\n", "invalid value"),
        ("[matching]\nloop = 3\n", "unknown key 'loop'"),
        ("[matching]\nloops = -1\n", "invalid value"),
        ("[matching]\nlearn = 1\n", "invalid value"),
        ("[matching]\nborder = 1\n", "invalid value"),
        ("[solve]\nisland = true\n", "unknown key 'island'"),
        ("[solve]\nmin_share = -0.5\n", "invalid value"),
        ("[solve]\nblocks = 0\n", "invalid value"),
    ],
)
def test_load_invalid(puzzle_dir: Path, extra: str, message: str) -> None:
    write_toml(puzzle_dir, BASE + extra)
    with pytest.raises(puzzle.PuzzleError, match=message):
        puzzle.load(puzzle_dir)


@pytest.mark.parametrize("dpi", ["nan", "inf", "0", "-100"])
def test_dpi_must_be_a_size(puzzle_dir: Path, dpi: str) -> None:
    write_toml(puzzle_dir, BASE.replace("dpi = 100", f"dpi = {dpi}"))
    with pytest.raises(puzzle.PuzzleError, match="'dpi' must be positive"):
        puzzle.load(puzzle_dir)


@pytest.mark.parametrize("pattern", ["", "/scans/*.png"])
def test_patterns_must_be_relative(puzzle_dir: Path, pattern: str) -> None:
    write_toml(puzzle_dir, BASE.replace("scans/*.png", pattern))
    with pytest.raises(puzzle.PuzzleError, match="must be a path relative to"):
        puzzle.load(puzzle_dir)


def test_init_copes_with_unusual_names(tmp_path: Path) -> None:
    root = tmp_path / 'my "best" puz\\zle ü'
    make_image(root / "scan [1].png")
    make_image(root / 'a "b".png')
    assert main(["init", str(root)]) == 0
    toml = root / puzzle.PUZZLE_FILE
    toml.write_text(toml.read_text().replace("piece_count = 0", "piece_count = 24"))
    pz = puzzle.load(root)
    assert pz.name == root.name
    assert [s.tray for s in pz.scans] == ['a "b"', "scan [1]"]


def test_init_names_the_formats(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    make_image(tmp_path / "scan.jpg")
    assert main(["init", str(tmp_path)]) == 1
    assert "PNG, TIF, TIFF" in capsys.readouterr().err


def test_a_file_that_is_no_picture_is_named(
    puzzle_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    scan = puzzle_dir / "scans" / "T001.png"
    scan.write_text("no picture")
    for command in ("init", "info"):
        assert main([command, str(puzzle_dir)]) == 1
        assert f"cannot read image {scan}" in capsys.readouterr().err
        write_toml(puzzle_dir, BASE)


def test_toml_must_be_utf8(puzzle_dir: Path) -> None:
    text = BASE.replace("test", "Straße")
    (puzzle_dir / puzzle.PUZZLE_FILE).write_bytes(text.encode("latin-1"))
    with pytest.raises(puzzle.PuzzleError, match="UTF-8"):
        puzzle.load(puzzle_dir)


def test_load_wrong_type(puzzle_dir: Path) -> None:
    write_toml(puzzle_dir, BASE.replace("piece_count = 24", 'piece_count = "24"'))
    with pytest.raises(puzzle.PuzzleError, match="wrong type"):
        puzzle.load(puzzle_dir)


def test_pattern_without_match(puzzle_dir: Path) -> None:
    write_toml(puzzle_dir, BASE.replace("scans/*.png", "nothing/*.png"))
    with pytest.raises(puzzle.PuzzleError, match="matches no image"):
        puzzle.load(puzzle_dir)


def test_duplicate_tray(puzzle_dir: Path) -> None:
    make_image(puzzle_dir / "more" / "T001.png")
    write_toml(puzzle_dir, BASE.replace('"scans/*.png"', '"scans/*.png", "more/*.png"'))
    with pytest.raises(puzzle.PuzzleError, match="duplicate tray id 'T001'"):
        puzzle.load(puzzle_dir)


def test_missing_toml(tmp_path: Path) -> None:
    with pytest.raises(puzzle.PuzzleError, match="pazurushi init"):
        puzzle.load(tmp_path)


def test_init_then_load(puzzle_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["init", str(puzzle_dir)]) == 0
    text = (puzzle_dir / puzzle.PUZZLE_FILE).read_text()
    assert 'reference = "reference.png"' in text
    assert "dpi = 100" in text

    # The template leaves piece_count at 0 on purpose: it must be set by hand.
    with pytest.raises(puzzle.PuzzleError, match="piece_count"):
        puzzle.load(puzzle_dir)
    (puzzle_dir / puzzle.PUZZLE_FILE).write_text(
        text.replace("piece_count = 0", "piece_count = 24")
    )
    pz = puzzle.load(puzzle_dir)
    assert [s.tray for s in pz.scans] == ["T001", "T002"]

    assert main(["info", str(puzzle_dir)]) == 0
    assert "warning" not in capsys.readouterr().out


def test_init_refuses_overwrite(puzzle_dir: Path) -> None:
    write_toml(puzzle_dir, BASE)
    assert main(["init", str(puzzle_dir)]) == 1
    assert main(["init", "--force", str(puzzle_dir)]) == 0


def test_info_warns_on_dpi_mismatch(puzzle_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_toml(puzzle_dir, BASE.replace("dpi = 100", "dpi = 400"))
    assert main(["info", str(puzzle_dir)]) == 0
    assert "embedded dpi 100.0 != 400" in capsys.readouterr().out


def test_border_of_a_segment(puzzle_dir: Path) -> None:
    grid = "rows = 4\ncols = 6\n"
    write_toml(puzzle_dir, BASE + grid)
    assert puzzle.load(puzzle_dir).border == {0, 1, 2, 3}
    write_toml(puzzle_dir, BASE + grid + 'border = ["left", "top"]\n')
    assert puzzle.load(puzzle_dir).border == {0, 3}
    write_toml(puzzle_dir, BASE + grid + "border = []\n")
    assert puzzle.load(puzzle_dir).border == set()
    write_toml(puzzle_dir, BASE + grid + 'border = ["links"]\n')
    with pytest.raises(puzzle.PuzzleError, match="unknown edge 'links'"):
        puzzle.load(puzzle_dir)
    write_toml(puzzle_dir, BASE + 'border = ["top"]\n')
    with pytest.raises(puzzle.PuzzleError, match="needs 'rows' and 'cols'"):
        puzzle.load(puzzle_dir)


def test_print_edge_needs_the_removal_of_edges(puzzle_dir: Path) -> None:
    write_toml(puzzle_dir, BASE + '[rim]\nedge = "print"\nremove = false\n')
    with pytest.raises(puzzle.PuzzleError, match="no effect"):
        puzzle.load(puzzle_dir)


def test_toml_with_a_byte_order_mark(puzzle_dir: Path) -> None:
    (puzzle_dir / puzzle.PUZZLE_FILE).write_bytes(b"\xef\xbb\xbf" + BASE.encode())
    assert puzzle.load(puzzle_dir).name == "test"


def test_unreadable_toml_is_reported(puzzle_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (puzzle_dir / puzzle.PUZZLE_FILE).mkdir()
    for path in (puzzle_dir, puzzle_dir / "reference.png"):
        assert main(["info", str(path)]) == 1
        assert "error: cannot read" in capsys.readouterr().err


def test_the_reference_alone_is_no_scan(puzzle_dir: Path) -> None:
    write_toml(puzzle_dir, BASE.replace("scans/*.png", "*.png") + 'reference = "reference.png"\n')
    with pytest.raises(puzzle.PuzzleError, match="no image but the reference"):
        puzzle.load(puzzle_dir)


@pytest.mark.parametrize(
    "option",
    [
        *(f"init --dpi={value}" for value in ("0", "-5", "nan", "inf")),
        *(f"segment --threshold={value}" for value in ("0", "-5", "nan", "255", "300")),
        *(f"groundtruth --image-dpi={value}" for value in ("0", "-5", "nan", "inf")),
        *(f"score --reg={value}" for value in ("-1", "nan", "inf")),
    ],
)
def test_numbers_out_of_range_are_rejected(
    puzzle_dir: Path, capsys: pytest.CaptureFixture[str], option: str
) -> None:
    with pytest.raises(SystemExit):
        main([*option.split(), str(puzzle_dir)])
    assert "must be" in capsys.readouterr().err
    assert not (puzzle_dir / puzzle.PUZZLE_FILE).exists()


def test_an_option_that_is_no_number(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["init", "--dpi", "high", "."])
    assert "invalid number value: 'high'" in capsys.readouterr().err


@pytest.mark.parametrize("pattern", ["", "/scans/*.png"])
def test_reference_needs_a_relative_pattern(
    puzzle_dir: Path, capsys: pytest.CaptureFixture[str], pattern: str
) -> None:
    assert main(["reference", "--scans", pattern, str(puzzle_dir)]) == 1
    assert "must be a path relative to" in capsys.readouterr().err
