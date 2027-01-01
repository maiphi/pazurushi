from pathlib import Path

import numpy as np

from pazurushi import calibrate


def gaussian_data(rng, n_pos=400, n_neg=4000):
    # In log space: positives N(-1, 1), negatives N(1, 1) per feature, independent.
    z_pos = rng.normal(-1.0, 1.0, (n_pos, 2))
    z_neg = rng.normal(1.0, 1.0, (n_neg, 2))
    x = np.exp(np.vstack([z_pos, z_neg]))
    y = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])
    return x, y


def true_llr(x: np.ndarray) -> np.ndarray:
    # log N(z; -1, 1) - log N(z; 1, 1) = -2 z per feature.
    return (-2.0 * np.log(x)).sum(axis=1)


def test_fit_recovers_likelihood_ratio_independent_of_class_balance() -> None:
    rng = np.random.default_rng(1)
    x, y = gaussian_data(rng, 4000, 40000)
    model = calibrate.fit(x, y, ("a", "b"), reg=0.01)
    # llr is linear in log(x): compare slope and intercept with the true ones.
    slope = model.weights / model.std
    intercept = model.bias - (model.weights * model.mean / model.std).sum()
    np.testing.assert_allclose(slope, [-2.0, -2.0], atol=0.1)
    assert abs(intercept) < 0.1
    grid = np.exp(rng.uniform(-2, 2, (200, 2)))
    np.testing.assert_allclose(model.llr(grid), true_llr(grid), atol=0.5)


def test_regularization_shrinks_weights() -> None:
    rng = np.random.default_rng(2)
    x, y = gaussian_data(rng, 40, 400)
    weak = calibrate.fit(x, y, ("a", "b"), reg=0.01)
    strong = calibrate.fit(x, y, ("a", "b"), reg=100.0)
    assert np.abs(strong.weights).sum() < 0.5 * np.abs(weak.weights).sum()


def test_soft_labels_equal_duplicated_samples() -> None:
    rng = np.random.default_rng(5)
    z = rng.normal(0.0, 1.0, (300, 2))
    # Soft targets q are the same as a positive copy of every sample with weight q and a
    # negative one with weight 1 - q; emulate the weights by repetition (q in steps of 0.1).
    reps = rng.integers(0, 11, 300)
    z2 = np.vstack([np.repeat(z, reps, axis=0), np.repeat(z, 10 - reps, axis=0)])
    y2 = np.concatenate([np.ones(reps.sum()), np.zeros((10 - reps).sum())])
    w_soft, b_soft = calibrate.fit_logistic(z, reps / 10, reg=0.5)
    # Ten times the samples: the log-loss is ten times larger, so is the equivalent penalty.
    w_dup, b_dup = calibrate.fit_logistic(z2, y2, reg=0.5 * 10)
    np.testing.assert_allclose(w_soft, w_dup, atol=1e-6)
    assert abs(b_soft - b_dup) < 1e-6


def test_cross_validation_and_model_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    x, y = gaussian_data(rng, 50, 500)
    groups = np.arange(len(y)) % 5
    llr = calibrate.cross_validated_llr(x, y, groups, ("a", "b"))
    assert llr.shape == y.shape
    assert llr[y == 1].mean() > llr[y == 0].mean() + 2

    model = calibrate.fit(x, y, ("a", "b"))
    path = tmp_path / "model.json"
    calibrate.save_model(path, model)
    loaded = calibrate.load_model(path)
    np.testing.assert_allclose(loaded.llr(x), model.llr(x))
    assert loaded.features == ("a", "b")


def matching_candidates(rng, n_pairs=200, k=10):
    """Tab i's partner is blank i; each tab also gets k - 1 random wrong blanks. Scores as in
    gaussian_data (log space: true N(-1, 1), wrong N(1, 1))."""
    tabs, blanks, y = [], [], []
    for i in range(n_pairs):
        others = rng.choice(np.delete(np.arange(n_pairs), i), k - 1, replace=False)
        for j in [i, *others]:
            tabs.append(f"t{i}")
            blanks.append(f"b{j}")
            y.append(float(i == j))
    y = np.array(y)
    z = np.where(
        y[:, None] > 0.5, rng.normal(-1.0, 1.0, (len(y), 2)), rng.normal(1.0, 1.0, (len(y), 2))
    )
    return np.exp(z), tabs, blanks, y


def test_pseudo_labels_take_clear_mutual_best_and_their_rivals() -> None:
    tabs = ["A", "A", "C", "C"]
    blanks = ["B", "D", "B", "D"]
    llr = np.array([5.0, 1.0, 2.0, 1.5])
    # A-B is best for A and B with margin >= 3; C-D is best for D (1.5 > 1.0) and for C? No:
    # C prefers B (2.0), which is not mutual.
    labels = calibrate.pseudo_labels(llr, tabs, blanks, margin=1.0)
    np.testing.assert_array_equal(labels, [1, 0, 0, -1])
    # A margin larger than B's lead over its second best (5 - 2 = 3) leaves nothing labelled.
    np.testing.assert_array_equal(calibrate.pseudo_labels(llr, tabs, blanks, 3.5), [-1] * 4)


def test_self_calibration_matches_ground_truth_fit() -> None:
    rng = np.random.default_rng(4)
    x, tabs, blanks, y = matching_candidates(rng, k=10)
    # Clearer separation than in the other tests: about 99 % of the sides have their partner
    # ranked first (pseudo-labels are too steep for very ambiguous data, see self_calibrate).
    z = np.log(x)
    x = np.exp(np.where(y[:, None] > 0.5, z - 0.5, z + 0.5))
    result = calibrate.self_calibrate(x, tabs, blanks, ("a", "b"), truth=y)
    model = result.model
    reference = calibrate.fit(x, y, ("a", "b"))
    assert model.labels == "pseudo"
    assert result.converged
    assert result.rounds[-1].precision > 0.98
    assert result.rounds[-1].positives > 0.5 * len(set(tabs))
    slope = model.weights / model.std
    np.testing.assert_allclose(slope, reference.weights / reference.std, rtol=0.3)

    keys, post, best = calibrate.rank1_posteriors(model.llr(x), tabs, blanks)
    assert len(keys) == len(set(tabs)) + len(set(blanks))
    assert y[best].mean() > 0.97
    table = calibrate.calibration_table(post, y[best])
    assert sum(row[2] for row in table) == len(keys)
    assert all(0.0 <= row[3] <= 1.0 and 0.0 <= row[4] <= 1.0 for row in table)


def test_loop_labels_use_only_the_other_seams_of_a_loop() -> None:
    from test_board import logical_puzzle

    _, _, scores, _ = logical_puzzle(3, 4, seed=0)
    tabs = [s.tab for s in scores]
    blanks = [s.blank for s in scores]
    llr = np.array([s.llr for s in scores])
    true = llr > 0
    labels = calibrate.loop_labels(llr, tabs, blanks, margin=1.0)
    # Every seam of a 3 x 4 grid lies in a 2 x 2 loop: all 17 true pairs become positives.
    assert (labels == 1).sum() == 17 and true[labels == 1].all()
    assert not true[labels == 0].any()

    # A seam whose own score is useless is still labelled through its loop...
    k = int(np.flatnonzero(true)[0])
    llr[k] = -3.0
    labels = calibrate.loop_labels(llr, tabs, blanks, margin=1.0)
    assert labels[k] == 1
    # ...but not as a clear pair.
    assert calibrate.pseudo_labels(llr, tabs, blanks, margin=1.0)[k] != 1


def test_recalibrator_fits_confirmed_seams() -> None:
    rng = np.random.default_rng(9)
    x, tabs, blanks, y = matching_candidates(rng)
    scores = [
        calibrate.PairScore(t, b, float(g), 0.0, float(m), 0, 0.0)
        for t, b, (g, m) in zip(tabs, blanks, x, strict=True)
    ]
    recalibrate = calibrate.Recalibrator(scores, ("geo", "mgc"), min_positives=10)
    true_pairs = [(t, b) for t, b, v in zip(tabs, blanks, y, strict=True) if v]
    assert recalibrate(true_pairs[:5]) is None
    llr = recalibrate(true_pairs[:150])
    reference = calibrate.fit(x, y, ("a", "b"))
    values = np.array([llr[t, b] for t, b in zip(tabs, blanks, strict=True)])
    # Same LLR as the ground-truth fit on all pairs, up to sampling noise.
    assert np.corrcoef(values, reference.llr(x))[0, 1] > 0.99
    assert abs(np.median(values - reference.llr(x))) < 0.7


def test_confirmed_labels() -> None:
    tabs = ["a/0", "a/0", "c/0"]
    blanks = ["b/0", "d/0", "d/0"]
    labels = calibrate.confirmed_labels(tabs, blanks, [("a/0", "b/0"), ("x/0", "y/0")])
    np.testing.assert_array_equal(labels, [1, 0, -1])


def test_loops_need_four_different_pieces() -> None:
    # A - B - C and back to B: no loop of four, so B/0 - A/2 is not confirmed by the others.
    tabs, blanks = ["A/1", "B/2", "C/3", "B/0"], ["B/3", "C/0", "B/1", "A/2"]
    labels = calibrate.loop_labels(np.array([5.0, 5.0, 5.0, -5.0]), tabs, blanks, margin=1.0)
    assert not (labels == 1).any()


def test_recalibration_keeps_the_evidence_of_the_border() -> None:
    x, tabs, blanks, truth = matching_candidates(np.random.default_rng(4), n_pairs=30)

    def refitted(border: float) -> np.ndarray:
        scores = [
            calibrate.PairScore(t, b, geo, 0.0, mgc, 40, 0.0, border=border)
            for t, b, (geo, mgc) in zip(tabs, blanks, x, strict=True)
        ]
        confirmed = [(tabs[k], blanks[k]) for k in np.flatnonzero(truth)[:20]]
        return calibrate.Recalibrator(scores, ("geo", "mgc")).values(confirmed)

    np.testing.assert_allclose(refitted(1.5), refitted(0.0) + 1.5)
