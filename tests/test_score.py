from pathlib import Path

import numpy as np
import pytest
import synth

from pazurushi import calibrate, puzzle
from pazurushi.cli import main


@pytest.fixture(scope="module")
def matched_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("score")
    synth.puzzle_dir(root)
    for command in ("segment", "sides", "groundtruth", "match"):
        assert main([command, str(root)]) == 0
    return root


def test_parse_features() -> None:
    assert calibrate.parse_features("geo") == ("geo",)
    assert calibrate.parse_features("geo, mgc") == ("geo", "mgc")
    for text in ("", "geo,", "colour", "geo,geo"):
        with pytest.raises(ValueError):
            calibrate.parse_features(text)


def test_unknown_feature_is_rejected_by_the_command_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        main(["score", "--features", "llr", str(tmp_path)])
    assert "unknown feature 'llr'" in capsys.readouterr().err


def test_score_with_geometry_only(matched_dir: Path) -> None:
    pz = puzzle.load(matched_dir)
    model_path = pz.work_dir / calibrate.MODEL_FILE
    assert main(["score", "--truth", str(matched_dir)]) == 0
    assert calibrate.load_model(model_path).features == calibrate.DEFAULT_FEATURES

    assert main(["score", "--truth", "--features", "geo", str(matched_dir)]) == 0
    model = calibrate.load_model(model_path)
    assert model.features == ("geo",)
    # The LLR follows from the geometry score alone.
    scores = calibrate.load_scores(pz)
    expected = model.llr(np.array([[s.geo] for s in scores]))
    # The file has rounded numbers.
    np.testing.assert_allclose([s.llr for s in scores], expected, atol=1e-3)


def test_features_of_a_given_model(matched_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pz = puzzle.load(matched_dir)
    model_path = pz.work_dir / calibrate.MODEL_FILE
    assert main(["score", "--truth", "--features", "geo", str(matched_dir)]) == 0
    geo_model = matched_dir / "geo.json"
    geo_model.write_text(model_path.read_text())
    assert main(["score", "--truth", str(matched_dir)]) == 0

    before = model_path.read_text()
    args = ["score", "--model", str(geo_model), str(matched_dir)]
    assert main([*args, "--features", "geo,mgc"]) == 1
    assert "contradicts" in capsys.readouterr().err
    assert model_path.read_text() == before

    # The model's features apply, and model.json matches the scores written with it.
    assert main(args) == 0
    assert calibrate.load_model(model_path).features == ("geo",)


def test_scores_of_before_the_border_was_measured_can_be_read() -> None:
    from pazurushi.calibrate import PairScore
    from pazurushi.geometry import from_columns, to_columns

    score = PairScore("a/0", "b/1", 1.0, 2.0, 3.0, 40, 5.0, border=1.5)
    columns = to_columns([score], PairScore)
    assert from_columns(columns, PairScore) == [score]
    del columns["border"]
    assert from_columns(columns, PairScore)[0].border == 0.0
