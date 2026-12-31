import numpy as np

from pazurushi import loops


def random_puzzle(rows: int, cols: int, seed: int, listed: int = 15, strength: float = 1.5):
    """Candidate pairs of a grid of pieces, whose true seams are only a little better than the
    ``listed`` wrong candidates of every tab. Returns (index, llr, tabs, blanks, true)."""
    rng = np.random.default_rng(seed)
    kinds, seams = {}, []
    down = rng.random((rows, cols)) < 0.5
    right = rng.random((rows, cols)) < 0.5
    turn = rng.integers(0, 4, (rows, cols))

    def key(r, c, d):
        return f"{r}-{c}/{(d - turn[r, c]) % 4}"

    for r in range(rows):
        for c in range(cols):
            facing = [
                "flat" if r == 0 else ("blank" if down[r - 1, c] else "tab"),
                "flat" if c == cols - 1 else ("tab" if right[r, c] else "blank"),
                "flat" if r == rows - 1 else ("tab" if down[r, c] else "blank"),
                "flat" if c == 0 else ("blank" if right[r, c - 1] else "tab"),
            ]
            kinds[f"{r}-{c}"] = [facing[(i + turn[r, c]) % 4] for i in range(4)]
            if r < rows - 1:
                pair = key(r, c, 2), key(r + 1, c, 0)
                seams.append(pair if down[r, c] else pair[::-1])
            if c < cols - 1:
                pair = key(r, c, 1), key(r, c + 1, 3)
                seams.append(pair if right[r, c] else pair[::-1])
    index = loops.SideIndex(kinds)
    true = dict(zip(index.of([t for t, _ in seams]), index.of([b for _, b in seams]), strict=True))
    all_blanks = np.flatnonzero(index.kinds == "blank")
    tabs, blanks, llr = [], [], []
    for t, partner in true.items():
        wrong = [b for b in rng.choice(all_blanks, listed, replace=False) if b != partner]
        for b in [partner, *wrong]:
            tabs.append(t)
            blanks.append(b)
            # Two normal distributions with distance s have LLR s * (x - s / 2).
            x = rng.normal(strength if b == partner else 0.0, 1.0)
            llr.append(strength * (x - strength / 2))
    tabs, blanks = np.array(tabs), np.array(blanks)
    is_true = np.array([true[t] == b for t, b in zip(tabs, blanks, strict=True)])
    return index, np.array(llr), tabs, blanks, is_true


def best_is_true(score, tabs, is_true) -> float:
    return float(np.mean([is_true[tabs == t][score[tabs == t].argmax()] for t in np.unique(tabs)]))


def test_loops_find_the_true_seams_among_similar_ones() -> None:
    index, llr, tabs, blanks, true = random_puzzle(15, 20, seed=1)
    before = best_is_true(llr, tabs, true)
    beliefs = loops.reinforce(llr, tabs, blanks, index.kinds)
    after = best_is_true(llr + beliefs.evidence, tabs, true)
    assert before < 0.5
    assert after > 0.95
    sure = beliefs.probability > 0.95
    assert sure.sum() > 0.8 * true.sum()
    assert true[sure].mean() > 0.99


def test_without_rounds_only_the_partners_are_exclusive() -> None:
    index, llr, tabs, blanks, _ = random_puzzle(6, 6, seed=2)
    beliefs = loops.reinforce(llr, tabs, blanks, index.kinds, loops.LoopParams(rounds=0))
    assert (beliefs.evidence == 0).all()
    for sides in (tabs, blanks):
        assert np.bincount(sides, beliefs.probability).max() < 1.05


def test_side_that_fits_two_goes_to_the_better_one() -> None:
    # Tab 0 fits both blanks equally well, tab 1 only blank 4: blank 5 remains for tab 0.
    index = loops.SideIndex({"a": ["tab", "tab", "flat", "flat"], "b": ["blank", "blank"] * 2})
    tabs, blanks = index.of(["a/0", "a/0", "a/1"]), index.of(["b/0", "b/1", "b/0"])
    llr = np.array([5.0, 5.0, 5.0])
    p = loops.match_probabilities(llr, tabs, blanks, len(index), loops.LoopParams())
    assert p[1] > 0.8 and p[2] > 0.8 and p[0] < 0.2
    assert index.key(int(blanks[1])) == "b/1"
