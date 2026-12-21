from pathlib import Path

import numpy as np

from puzzled import calibrate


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
