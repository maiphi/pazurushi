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

Without ground truth the model is fitted on pseudo-labels (self-calibration, see
``self_calibrate``): every side has exactly one partner, so a pair that is the clear best for
both of its sides is taken as true and all other candidates of those two sides as wrong. On
3x24_1 and 150 this reproduces the ground-truth model (labels 100 % precise, weights within 0.1).
"""

import json
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from puzzled.puzzle import Puzzle

SCORES_FILE = "scores.json"
MODEL_FILE = "model.json"
FORMAT_VERSION = 2  # 2: geometry score in mm

# Features used by the model. Geometry score and MGC were the best pair on 3x24_1 (leave-one-
# tab-out: all true pairs ranked first, true and wrong pairs separated by a global threshold);
# adding the colour difference or splitting the geometry score changed nothing.
DEFAULT_FEATURES = ("geo", "mgc")


@dataclass
class PairScore:
    tab: str
    blank: str
    geo: float  # geometry score of phase 4 in mm (lower is better)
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
    # Origin of the training labels: "truth" (ground truth) or "pseudo" (self-calibration).
    labels: str = "truth"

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
            "labels": self.labels,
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
            labels=str(d["labels"]),
        )


def transform(x: np.ndarray) -> np.ndarray:
    """Raw scores -> model inputs."""
    return np.log(np.maximum(x, 1e-3))


def fit_logistic(
    z: np.ndarray, y: np.ndarray, reg: float, iterations: int = 50
) -> tuple[np.ndarray, float]:
    """L2-regularized logistic regression by Newton's method; the bias is not penalized.

    ``y`` may be soft (probability of being a true pair). Positives and negatives are weighted
    to equal total weight (n / 2 each, a sample counting as positive with weight y and as
    negative with weight 1 - y); the penalty is ``reg / 2 * |w|^2`` on top of the weighted
    log-loss.
    """
    n, k = z.shape
    a = np.column_stack([z, np.ones(n)])
    n_pos = y.sum()
    if n_pos < 1e-9 or n - n_pos < 1e-9:
        raise ValueError("need both positive and negative samples")
    w_pos = 0.5 * n / n_pos * y
    w_all = w_pos + 0.5 * n / (n - n_pos) * (1 - y)
    beta = np.zeros(k + 1)
    penalty = np.full(k + 1, reg)
    penalty[-1] = 0.0
    for _ in range(iterations):
        p = 1.0 / (1.0 + np.exp(-(a @ beta)))
        grad = a.T @ (w_all * p - w_pos) + penalty * beta
        hess = (a * (w_all * p * (1 - p))[:, None]).T @ a + np.diag(penalty) + 1e-9 * np.eye(k + 1)
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break
    return beta[:-1], float(beta[-1])


def fit(x: np.ndarray, y: np.ndarray, features: tuple[str, ...], reg: float = 1.0) -> Model:
    """x: raw scores (n, k), y: 1 for true pairs (or the probability of being one)."""
    t = transform(x)
    mean, std = t.mean(axis=0), np.maximum(t.std(axis=0), 1e-9)
    w, b = fit_logistic((t - mean) / std, y, reg)
    pos = int(round(y.sum()))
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


# --- self-calibration ------------------------------------------------------------------------


@dataclass
class Round:
    positives: int
    negatives: int
    # Fraction of pseudo-positives that are true pairs (NaN without ground truth).
    precision: float = float("nan")


def side_index(tabs: list[str], blanks: list[str]) -> dict[str, np.ndarray]:
    """Side key -> indices of all candidate pairs the side takes part in."""
    by_side: dict[str, list[int]] = defaultdict(list)
    for k, (t, b) in enumerate(zip(tabs, blanks, strict=True)):
        by_side[t].append(k)
        by_side[b].append(k)
    return {key: np.array(v) for key, v in by_side.items()}


def initial_llr(x: np.ndarray) -> np.ndarray:
    """Model-free start: equally weighted standardized log scores (raw scores: lower is better)."""
    t = transform(x)
    return -((t - t.mean(axis=0)) / np.maximum(t.std(axis=0), 1e-9)).sum(axis=1)


def pseudo_labels(llr: np.ndarray, tabs: list[str], blanks: list[str], margin: float) -> np.ndarray:
    """1 for pairs that are the best candidate of both sides, ahead of each side's second best
    by at least ``margin``; 0 for all other candidates of those sides; -1 (unlabelled) else."""
    index = side_index(tabs, blanks)
    best: dict[str, int] = {}
    gap: dict[str, float] = {}
    for key, ks in index.items():
        order = np.argsort(-llr[ks])
        best[key] = int(ks[order[0]])
        gap[key] = llr[ks[order[0]]] - llr[ks[order[1]]] if len(ks) > 1 else np.inf
    labels = np.full(len(llr), -1)
    positives = [
        k
        for k, (t, b) in enumerate(zip(tabs, blanks, strict=True))
        if best[t] == k and best[b] == k and min(gap[t], gap[b]) >= margin
    ]
    for k in positives:
        for key in (tabs[k], blanks[k]):
            labels[index[key]] = 0
    labels[positives] = 1
    return labels


def candidate_posteriors(llr: np.ndarray, tabs: list[str], blanks: list[str]) -> np.ndarray:
    """Probability of each pair being true, given that every side has exactly one partner among
    its candidates: mean of the softmax over the tab's candidates and over the blank's."""
    q = np.zeros(len(llr))
    for keys in (tabs, blanks):
        by_side: dict[str, list[int]] = defaultdict(list)
        for k, key in enumerate(keys):
            by_side[key].append(k)
        for ks in by_side.values():
            e = np.exp(llr[ks] - llr[ks].max())
            q[ks] += 0.5 * e / e.sum()
    return q


@dataclass
class SelfCalibration:
    model: Model
    # Pseudo-label rounds used as the starting point.
    rounds: list[Round]
    em_iterations: int
    converged: bool


def self_calibrate(
    x: np.ndarray,
    tabs: list[str],
    blanks: list[str],
    features: tuple[str, ...],
    reg: float = 1.0,
    margin: float = 1.0,
    max_rounds: int = 5,
    max_em_iterations: int = 200,
    tolerance: float = 1e-4,
    truth: np.ndarray | None = None,
) -> SelfCalibration:
    """Fit a model without ground truth.

    1. Pseudo-labels (``pseudo_labels``), alternating with fitting until the labels no longer
       change. The first labels come from ``initial_llr``. ``margin`` is in LLR units (in the
       first round in units of the summed standardized scores, which are of similar size).
    2. EM under "every side has exactly one partner": soft labels from
       ``candidate_posteriors``, refit with them, until the LLR change less than ``tolerance``.

    Step 1 alone is overconfident when many sides are ambiguous: only clear winners become
    positives, so true pairs look better than they are (synthetic data with 60 % top-1:
    predicted 95 %, actual 66 % for confident sides). EM removes this selection bias; on the
    real puzzles, where nearly all pairs are clear, it changes the weights by < 10 %.
    ``truth`` (1 for true pairs) only serves to report the precision of the pseudo-labels.
    """
    llr = initial_llr(x)
    labels = None
    rounds = []
    for _ in range(max_rounds):
        new = pseudo_labels(llr, tabs, blanks, margin)
        if labels is not None and np.array_equal(new, labels):
            break
        labels = new
        used = labels >= 0
        model = fit(x[used], labels[used].astype(float), features, reg)
        precision = float(truth[labels == 1].mean()) if truth is not None else float("nan")
        rounds.append(Round(model.positives, model.negatives, precision))
        llr = model.llr(x)

    converged = False
    iterations = 0
    while iterations < max_em_iterations:
        iterations += 1
        model = fit(x, candidate_posteriors(llr, tabs, blanks), features, reg)
        new_llr = model.llr(x)
        change = np.abs(new_llr - llr).max()
        llr = new_llr
        if change < tolerance:
            converged = True
            break
    model.labels = "pseudo"
    return SelfCalibration(model, rounds, iterations, converged)


def rank1_posteriors(
    llr: np.ndarray, tabs: list[str], blanks: list[str]
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Per side: probability that its best candidate is its partner, assuming exactly one of its
    candidates is (softmax over the candidates' LLR). Returns side keys, posteriors and the
    index of each side's best candidate."""
    index = side_index(tabs, blanks)
    keys = sorted(index)
    post = np.empty(len(keys))
    best = np.empty(len(keys), int)
    for n, key in enumerate(keys):
        ks = index[key]
        e = np.exp(llr[ks] - llr[ks].max())
        k = int(e.argmax())
        post[n] = e[k] / e.sum()
        best[n] = ks[k]
    return keys, post, best


CALIBRATION_BINS = (0.0, 0.5, 0.9, 0.99, 0.999)


def calibration_table(
    posterior: np.ndarray, correct: np.ndarray, bins: tuple[float, ...] = CALIBRATION_BINS
) -> list[tuple[float, float, int, float, float]]:
    """(lower, upper, count, mean predicted, actual hit rate) per non-empty posterior bin."""
    edges = [*bins, np.inf]
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (posterior >= lo) & (posterior < hi)
        if m.any():
            rows.append(
                (
                    lo,
                    min(hi, 1.0),
                    int(m.sum()),
                    float(posterior[m].mean()),
                    float(correct[m].mean()),
                )
            )
    return rows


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
