"""The choice between the cut and the edge of the print."""

import json
from dataclasses import replace

import numpy as np
import pytest
from test_twins import cut_pieces

from pazurushi import edge_choice, puzzle, segment

PARAMS = edge_choice.ChoiceParams()


@pytest.mark.parametrize(
    ("mean", "cut_fit", "print_fit", "edge"),
    [
        (0.3, 1.0, 1.0, "print"),  # partners stand out more with the print
        (-0.3, 1.0, 0.5, "cut"),  # less, although they fit more closely
        (0.0, 1.0, 0.6, "print"),  # nothing stands out: the closer fit counts
        (0.0, 1.0, 0.95, "cut"),  # no difference worth the risk
    ],
)
def test_decision(mean: float, cut_fit: float, print_fit: float, edge: str) -> None:
    noise = np.random.default_rng(1).normal(0, 0.5, 200)
    gain = noise - noise.mean() + mean
    assert edge_choice.decide(gain, cut_fit, print_fit, PARAMS).edge == edge


def test_the_cleaner_outlines_win() -> None:
    clean, _, _ = cut_pieces(1, noise=0.1)
    rng = np.random.default_rng(2)
    frayed = []
    for piece in clean:
        spikes = np.convolve(rng.normal(0, 4, len(piece.contour)), np.ones(9) / 9, mode="same")
        outward = piece.contour - piece.contour.mean(axis=0)
        outward /= np.linalg.norm(outward, axis=1, keepdims=True)
        frayed.append(replace(piece, contour=piece.contour + spikes[:, None] * outward))
    assert edge_choice.choose(frayed, clean).edge == "print"
    assert edge_choice.choose(clean, frayed).edge == "cut"


def test_too_few_pieces_keep_the_cut() -> None:
    assert edge_choice.choose([], []).edge == "cut"


def test_pieces_are_outdated_only_if_another_outline_is_wanted(tmp_path) -> None:
    pz = puzzle.Puzzle(root=tmp_path, name="t", piece_count=1, dpi=100, scans=())
    pz.pieces_dir.mkdir()

    def stored(settings: str, used: str | None) -> None:
        doc = {"rim_settings": {"edge": settings}} | ({"edge": used} if used else {})
        (pz.pieces_dir / segment.PIECES_FILE).write_text(json.dumps(doc))

    def outdated(edge: str) -> bool:
        return segment.outdated(replace(pz, rim=puzzle.RimSettings(edge=edge))) is not None

    stored("auto", "print")
    assert [outdated(e) for e in ("auto", "print", "cut")] == [False, False, True]
    stored("cut", None)  # written before there was a choice
    assert [outdated(e) for e in ("auto", "print", "cut")] == [False, True, False]
