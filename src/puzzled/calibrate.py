"""Phase 5: calibrated pair scores.

Raw scores of different origin (geometry residuals in px, colour distances in Lab units) are
turned into log-likelihood ratios

    llr = log P(features | true pair) / P(features | wrong pair)

by L2-regularized logistic regression on ground-truth pairs (positives) and all other
compatible candidates (negatives). Positives and negatives are weighted to equal total weight,
so the fitted logit has a prior of 1:1 and is directly the likelihood ratio, independent of how
many candidates a side had. LLRs of independent evidence can be added (the solver sums them
over all sides of a placement) and combined with any prior.

With few positive pairs the data are usually linearly separable; the regularization keeps the
weights finite, which keeps the LLRs moderate instead of growing without bound. Inputs are
log-transformed raw scores (all positive, heavy-tailed), standardized with the training
statistics, which are stored with the model.
"""

import json
from dataclasses import dataclass

import numpy as np

from puzzled.puzzle import Puzzle

SCORES_FILE = "scores.json"
MODEL_FILE = "model.json"
FORMAT_VERSION = 1

# Features used by the model. Geometry score and MGC were the best pair on 3x24_1 (leave-one-
# tab-out: all true pairs ranked first, true and wrong pairs separated by a global threshold);
# adding the colour difference or splitting the geometry score changed nothing.
DEFAULT_FEATURES = ("geo", "mgc")


@dataclass
class PairScore:
    tab: str
    blank: str
    geo: float  # geometry score of phase 4 (lower is better)
    diff: float  # colour difference across the seam (Delta E)
    mgc: float  # Mahalanobis gradient compatibility (lower is better)
    overlap: int  # number of colour correspondences
    llr: float  # calibrated log-likelihood ratio (higher is better)

    @property
    def score(self) -> float:
        """Cost for ranking helpers shared with phase 4 (lower is better)."""
        return -self.llr

    def values(self, features: tuple[str, ...]) -> list[float]:
        return [getattr(self, f) for f in features]

    def label(self) -> str:
        return f"llr {self.llr:.1f}  geo {self.geo:.2f}  mgc {self.mgc:.2f}  diff {self.diff:.1f}"


@dataclass
class Model:
    features: tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray
    weights: np.ndarray  # per standardized input
    bias: float
    reg: float
    # Training set size, for reference.
    positives: int
    negatives: int

    def llr(self, x: np.ndarray) -> np.ndarray:
        z = (transform(x) - self.mean) / self.std
        return z @ self.weights + self.bias

    def to_dict(self) -> dict:
        return {
            "features": list(self.features),
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "weights": self.weights.tolist(),
            "bias": self.bias,
            "reg": self.reg,
            "positives": self.positives,
            "negatives": self.negatives,
        }

    @staticmethod
    def from_dict(d: dict) -> "Model":
        return Model(
            features=tuple(d["features"]),
            mean=np.array(d["mean"]),
            std=np.array(d["std"]),
            weights=np.array(d["weights"]),
            bias=float(d["bias"]),
            reg=float(d["reg"]),
            positives=int(d["positives"]),
            negatives=int(d["negatives"]),
        )


def transform(x: np.ndarray) -> np.ndarray:
    """Raw scores -> model inputs."""
    return np.log(np.maximum(x, 1e-3))


def fit_logistic(
    z: np.ndarray, y: np.ndarray, reg: float, iterations: int = 50
) -> tuple[np.ndarray, float]:
    """L2-regularized logistic regression by Newton's method; the bias is not penalized.

    Positives and negatives are weighted to equal total weight (n / 2 each); the penalty is
    ``reg / 2 * |w|^2`` on top of the weighted log-loss.
    """
    n, k = z.shape
    a = np.column_stack([z, np.ones(n)])
    pos = y > 0.5
    if pos.all() or not pos.any():
        raise ValueError("need both positive and negative samples")
    sw = np.where(pos, 0.5 / pos.sum(), 0.5 / (~pos).sum()) * n
    beta = np.zeros(k + 1)
    penalty = np.full(k + 1, reg)
    penalty[-1] = 0.0
    for _ in range(iterations):
        p = 1.0 / (1.0 + np.exp(-(a @ beta)))
        grad = a.T @ (sw * (p - y)) + penalty * beta
        hess = (a * (sw * p * (1 - p))[:, None]).T @ a + np.diag(penalty) + 1e-9 * np.eye(k + 1)
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break
    return beta[:-1], float(beta[-1])


def fit(x: np.ndarray, y: np.ndarray, features: tuple[str, ...], reg: float = 1.0) -> Model:
    """x: raw scores (n, k), y: 1 for true pairs."""
    t = transform(x)
    mean, std = t.mean(axis=0), np.maximum(t.std(axis=0), 1e-9)
    w, b = fit_logistic((t - mean) / std, y, reg)
    pos = int((y > 0.5).sum())
    return Model(
        features=features,
        mean=mean,
        std=std,
        weights=w,
        bias=b,
        reg=reg,
        positives=pos,
        negatives=len(y) - pos,
    )


def cross_validated_llr(
    x: np.ndarray, y: np.ndarray, groups: np.ndarray, features: tuple[str, ...], reg: float = 1.0
) -> np.ndarray:
    """Out-of-fold LLR for every sample; one fold per group (e.g. per tab side)."""
    out = np.empty(len(y))
    for g in np.unique(groups):
        test = groups == g
        model = fit(x[~test], y[~test], features, reg)
        out[test] = model.llr(x[test])
    return out


# --- persistence -----------------------------------------------------------------------------


def save_model(path, model: Model) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": FORMAT_VERSION, **model.to_dict()}, indent=1))


def load_model(path) -> Model:
    doc = json.loads(path.read_text())
    if doc.get("version") != FORMAT_VERSION:
        raise ValueError(f"{path}: unsupported format version {doc.get('version')}")
    return Model.from_dict(doc)


def save_scores(puzzle: Puzzle, scores: list[PairScore], model: Model) -> None:
    doc = {
        "version": FORMAT_VERSION,
        "model": model.to_dict(),
        "scores": [vars(s) for s in sorted(scores, key=lambda s: -s.llr)],
    }
    puzzle.work_dir.mkdir(parents=True, exist_ok=True)
    (puzzle.work_dir / SCORES_FILE).write_text(json.dumps(doc, indent=0))


def load_scores(puzzle: Puzzle) -> list[PairScore]:
    path = puzzle.work_dir / SCORES_FILE
    doc = json.loads(path.read_text())
    if doc.get("version") != FORMAT_VERSION:
        raise ValueError(f"{path}: unsupported format version {doc.get('version')}")
    return [PairScore(**s) for s in doc["scores"]]
