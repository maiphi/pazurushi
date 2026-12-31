"""Calibrated pair scores.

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
puzzles of 24 and 150 pieces this reproduces the ground-truth model (labels 100 % precise, weights
within 0.3).
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from pazurushi import border, loops, seam_profile, store
from pazurushi.geometry import MATCHES_FILE, from_columns, to_columns
from pazurushi.puzzle import Puzzle, PuzzleError
from pazurushi.segment import PIECES_FILE
from pazurushi.sides import SIDES_FILE

SCORES_FILE = "scores.json"
MODEL_FILE = "model.json"
# 2: geometry score in mm, 3: learned profile and loops, one list per field
FORMAT_VERSION = 3

# Features used by the model. Geometry score and MGC were the best pair on 24 pieces (leave-one-
# tab-out: all true pairs ranked first, true and wrong pairs separated by a global threshold);
# adding the colour difference or splitting the geometry score changed nothing.
DEFAULT_FEATURES = ("geo", "mgc")
# Scores that can serve as features (PairScore attributes; lower is better for all of them).
FEATURES = ("geo", "mgc", "diff")
# Used together with "geo" once it has been learned (``learn_profile``).
PROFILE = "profile"


def parse_features(text: str) -> tuple[str, ...]:
    """Comma-separated feature names, e.g. "geo,mgc"."""
    features = tuple(name.strip() for name in text.split(","))
    unknown = [name for name in features if name not in FEATURES]
    if unknown:
        raise ValueError(f"unknown feature {unknown[0]!r} (choose from {', '.join(FEATURES)})")
    if len(set(features)) < len(features):
        raise ValueError(f"duplicate feature in {text!r}")
    return features


@dataclass
class PairScore:
    tab: str
    blank: str
    geo: float  # score of the geometric match in mm (lower is better)
    diff: float  # colour difference across the seam (Delta E)
    mgc: float  # Mahalanobis gradient compatibility (lower is better)
    overlap: int  # number of colour correspondences
    llr: float  # calibrated log-likelihood ratio (higher is better)
    # Rating of the differences along the seam (``seam_profile``), 0 if not learned.
    profile: float = 0.0
    # Evidence of the closed loops the seam belongs to, and the probability that it is a true one
    # (``loops``).
    loops: float = 0.0
    probability: float = 0.0
    # Evidence of the straight border, for seams between border pieces (``border``). ``llr``
    # contains it.
    border: float = 0.0

    @property
    def score(self) -> float:
        """Cost for ranking helpers shared with ``geometry`` (lower is better)."""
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
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    features: tuple[str, ...],
    reg: float = 1.0,
    max_folds: int = 50,
) -> np.ndarray:
    """Out-of-fold LLR for every sample; groups (e.g. the pairs of a tab side) are never split.
    One fold per group, or ``max_folds`` folds of several groups if there are more."""
    out = np.empty(len(y))
    _, folds = np.unique(groups, return_inverse=True)
    folds = folds % max_folds
    for fold in np.unique(folds):
        test = folds == fold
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
    kind: str = "pairs"  # "pairs" (clear pairs) or "loops" (loop labels)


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


def clear_pairs(llr: np.ndarray, tabs: list[str], blanks: list[str], margin: float) -> list[int]:
    """Pairs that are the best candidate of both sides, ahead of each side's second best by at
    least ``margin``."""
    index = side_index(tabs, blanks)
    best: dict[str, int] = {}
    gap: dict[str, float] = {}
    for key, ks in index.items():
        order = np.argsort(-llr[ks])
        best[key] = int(ks[order[0]])
        gap[key] = llr[ks[order[0]]] - llr[ks[order[1]]] if len(ks) > 1 else np.inf
    return [
        k
        for k, (t, b) in enumerate(zip(tabs, blanks, strict=True))
        if best[t] == k and best[b] == k and min(gap[t], gap[b]) >= margin
    ]


def labels_from_positives(positives, tabs: list[str], blanks: list[str]) -> np.ndarray:
    """1 for the positives, 0 for all other candidates of their sides (every side has exactly
    one partner), -1 (unlabelled) else."""
    index = side_index(tabs, blanks)
    labels = np.full(len(tabs), -1)
    positives = list(positives)
    for k in positives:
        for key in (tabs[k], blanks[k]):
            labels[index[key]] = 0
    labels[positives] = 1
    return labels


def pseudo_labels(llr: np.ndarray, tabs: list[str], blanks: list[str], margin: float) -> np.ndarray:
    """Labels from the clear pairs (``clear_pairs``)."""
    return labels_from_positives(clear_pairs(llr, tabs, blanks, margin), tabs, blanks)


def confirmed_labels(
    tabs: list[str],
    blanks: list[str],
    confirmed: list[tuple[str, str]],
    index: dict[tuple[str, str], int] | None = None,
) -> np.ndarray:
    """Labels from seams confirmed by the user (true pairs): the confirmed pairs that are
    stored candidates are positives, all other candidates of their sides negatives. ``index``:
    the number of every pair, if known already."""
    if index is None:
        index = {(t, b): k for k, (t, b) in enumerate(zip(tabs, blanks, strict=True))}
    return labels_from_positives(sorted(index[p] for p in confirmed if p in index), tabs, blanks)


class Recalibrator:
    """Recalibration from seams confirmed by the user (assisted mode, ``solver.assist``):
    called with the confirmed seams (tab key, blank key), returns new LLR for all pairs of
    ``scores`` (PairScore), fitted on ``confirmed_labels``, or None while fewer than
    ``min_positives`` confirmed seams are stored candidates.

    Confirmed seams are true pairs and every other candidate of their sides is wrong, so these
    labels are not biased towards pairs with good scores (only mildly through the order in
    which the solver grows the confirmed region). On 150 with noisy geometry the weights reach
    the ground-truth fit within the first 20-30 confirmations.
    """

    def __init__(
        self,
        scores: list[PairScore],
        features: tuple[str, ...],
        reg: float = 1.0,
        min_positives: int = 10,
    ):
        self.features, self.reg, self.min_positives = features, reg, min_positives
        self.tabs = [s.tab for s in scores]
        self.blanks = [s.blank for s in scores]
        self.x = np.array([s.values(features) for s in scores])
        self.border = np.array([s.border for s in scores])
        self._number_pairs()

    def _number_pairs(self) -> None:
        self._index = {pair: k for k, pair in enumerate(zip(self.tabs, self.blanks, strict=True))}

    def __getstate__(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "_index"}

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._number_pairs()

    def __call__(self, confirmed: list[tuple[str, str]]) -> dict[tuple[str, str], float] | None:
        llr = self.values(confirmed)
        return None if llr is None else dict(zip(self._index, llr.tolist(), strict=True))

    def values(self, confirmed: list[tuple[str, str]]) -> np.ndarray | None:
        """The new LLR only, in the order of the scores."""
        labels = confirmed_labels(self.tabs, self.blanks, confirmed, self._index)
        if (labels == 1).sum() < self.min_positives or not (labels == 0).any():
            return None
        used = labels >= 0
        y = labels[used].astype(float)
        return fit(self.x[used], y, self.features, self.reg).llr(self.x) + self.border


def loop_labels(llr: np.ndarray, tabs: list[str], blanks: list[str], margin: float) -> np.ndarray:
    """Labels from 2x2 loops with one seam left out.

    If three seams A-B, B-C, C-D of a 2x2 loop are right, the fourth, D-A, is right as well;
    its own score plays no part in selecting it. Positives chosen like this are not biased
    towards good scores, unlike clear pairs (``clear_pairs``), which are selected on their own
    score and make the model too steep when many sides are ambiguous. The three chained seams
    must be clear pairs with ``margin``. The left-out seam must be a stored candidate; it then
    is a positive, and the other candidates of its two sides are negatives.

    Directions are numbered clockwise (0 = top); a piece with rotation r has side
    ``(d - r) % 4`` facing direction d.
    """
    partner: dict[str, str] = {}
    for k in clear_pairs(llr, tabs, blanks, margin):
        partner[tabs[k]] = blanks[k]
        partner[blanks[k]] = tabs[k]
    index = {(t, b): k for k, (t, b) in enumerate(zip(tabs, blanks, strict=True))}
    pieces = sorted({key.rsplit("/", 1)[0] for key in partner})
    positives = set()
    for start in pieces:
        for first in range(4):
            # Start piece with rotation 0; walk clockwise around the loop.
            piece, rotation, chain = start, 0, [start]
            for step in range(3):
                d = (first + step) % 4
                key = partner.get(f"{piece}/{(d - rotation) % 4}")
                if key is None:
                    break
                piece, side = key.rsplit("/", 1)
                rotation = ((d + 2) % 4 - int(side)) % 4
                chain.append(piece)
            if len(chain) < 4 or len(set(chain)) < 4:
                continue
            last = (first + 3) % 4
            a, b = f"{piece}/{(last - rotation) % 4}", f"{start}/{(last + 2) % 4}"
            k = index.get((a, b), index.get((b, a)))
            if k is not None:
                positives.add(k)
    return labels_from_positives(sorted(positives), tabs, blanks)


@dataclass
class SelfCalibration:
    model: Model
    rounds: list[Round]
    converged: bool  # labels stopped changing within max_rounds
    # Whether the final model is fitted on loop labels (else on clear pairs), and with which
    # margin for the chained seams.
    loops: bool = False
    loop_margin: float | None = None


def _iterate(
    llr: np.ndarray,
    x: np.ndarray,
    features: tuple[str, ...],
    reg: float,
    max_rounds: int,
    labelling,
    kind: str,
    truth: np.ndarray | None,
    min_positives: int = 1,
) -> tuple[Model | None, list[Round], bool]:
    """Alternate labelling and fitting until the labels stop changing. Returns no model if a
    round has fewer than ``min_positives`` positives."""
    labels = None
    rounds: list[Round] = []
    model = None
    for _ in range(max_rounds):
        new = labelling(llr)
        if labels is not None and np.array_equal(new, labels):
            return model, rounds, True
        labels = new
        positives = int((labels == 1).sum())
        if positives < min_positives or positives == (labels >= 0).sum():
            return None, rounds, False
        used = labels >= 0
        model = fit(x[used], labels[used].astype(float), features, reg)
        precision = float(truth[labels == 1].mean()) if truth is not None else float("nan")
        rounds.append(Round(model.positives, model.negatives, precision, kind))
        llr = model.llr(x)
    return model, rounds, False


def self_calibrate(
    x: np.ndarray,
    tabs: list[str],
    blanks: list[str],
    features: tuple[str, ...],
    reg: float = 1.0,
    margin: float = 1.0,
    max_rounds: int = 5,
    loop_margins: tuple[float, ...] = (0.5, 0.0),
    min_loop_positives: int = 20,
    truth: np.ndarray | None = None,
) -> SelfCalibration:
    """Fit a model without ground truth.

    1. Clear pairs (``pseudo_labels``) alternating with fitting until the labels no longer
       change. The first labels come from ``initial_llr``. ``margin`` is in LLR units (in the
       first round in units of the summed standardized scores, which are of similar size).
    2. Starting from that model, loop labels (``loop_labels``) alternating with fitting, with
       the first margin of ``loop_margins`` for the chained seams at which every round has at
       least ``min_loop_positives`` positives; if none works, the model of step 1 is kept.

    Step 1 alone is too steep when many sides are ambiguous: only clear winners become
    positives, so true pairs look better than they are (150, geometry only with noise, 60 %
    top-1: weight -5.3 instead of -3.1 with ground truth). Loop labels are not selected on
    their own score and come close to the ground-truth fit (-2.1 to -3.4); on clean data they
    are slightly worse than step 1 (log-loss 0.382 vs 0.371, ground truth 0.365).
    With margin 0 the loop labels are less precise (56-91 %), which makes the model flatter
    than the ground-truth fit; that is the safe direction, and the assisted mode recalibrates
    from confirmed seams (``Recalibrator``). On 150 with noisy geometry at < 50 % top-1, margin
    0.5 never finds enough loops; falling back to margin 0 instead of step 1 brought confident
    suggestions from 97.8 % to 99.3 % right.

    Also tried: EM under "every side has exactly one partner" (soft labels from the softmax
    over each side's candidates). Fixes the bias on synthetic data but collapses to the
    uninformative model on real ones, even from the ground-truth fit: the linear logit is
    underconfident there, and its posteriors as soft labels give an ever flatter model.

    ``truth`` (1 for true pairs) only serves to report the precision of the labels.
    """
    model, rounds, converged = _iterate(
        initial_llr(x),
        x,
        features,
        reg,
        max_rounds,
        lambda llr: pseudo_labels(llr, tabs, blanks, margin),
        "pairs",
        truth,
    )
    if model is None:
        raise PuzzleError("no clear pairs to start the self-calibration")
    start = model
    loop_margin = None
    for m in loop_margins:
        looped, loop_rounds, loop_converged = _iterate(
            start.llr(x),
            x,
            features,
            reg,
            max_rounds,
            lambda llr, m=m: loop_labels(llr, tabs, blanks, m),
            f"loops {m:g}",
            truth,
            min_loop_positives,
        )
        rounds += loop_rounds
        if looped is not None:
            model, converged, loop_margin = looped, loop_converged, m
            break
    model.labels = "pseudo"
    return SelfCalibration(model, rounds, converged, loop_margin is not None, loop_margin)


# --- learning from closed loops ---------------------------------------------------------------


@dataclass(frozen=True)
class LearnParams:
    rounds: int = 2
    # Probability from which a seam counts as certain.
    sure: float = 0.95
    # Fewer certain seams do not suffice for the covariances of a profile.
    min_seams: int = 200


@dataclass
class Learned:
    model: Model
    llr: np.ndarray
    rating: np.ndarray  # of the profiles
    beliefs: loops.Beliefs
    seams: list[int]  # number of certain seams per round


def learn_profile(
    x: np.ndarray,
    profiles: np.ndarray,
    llr: np.ndarray,
    tabs: np.ndarray,
    blanks: np.ndarray,
    kinds: np.ndarray,
    features: tuple[str, ...],
    reg: float = 1.0,
    params: LearnParams | None = None,
    loop_params: loops.LoopParams | None = None,
) -> Learned | None:
    """Add a rating of the whole seam (``seam_profile``) to the features, learned from the seams
    the loops confirm. Those come from ``llr`` first, then from the learned scores. ``x``: raw
    scores of ``features``; ``tabs``, ``blanks``, ``kinds`` as in ``loops``. None if there are too
    few certain seams."""
    params = params or LearnParams()
    beliefs = loops.reinforce(llr, tabs, blanks, kinds, loop_params)
    count = []
    for _ in range(params.rounds):
        sure = beliefs.probability > params.sure
        count.append(int(sure.sum()))
        if count[-1] < params.min_seams:
            return None
        rating = seam_profile.learn(profiles, sure).rate(profiles)
        more = np.column_stack([x, rating])
        model = fit(more, sure.astype(float), (*features, PROFILE), reg)
        model.labels = "pseudo"
        llr = model.llr(more)
        beliefs = loops.reinforce(llr, tabs, blanks, kinds, loop_params)
    return Learned(model, llr, rating, beliefs, count)


def add_border(
    measured: np.ndarray,
    llr: np.ndarray,
    beliefs: loops.Beliefs,
    tabs: np.ndarray,
    blanks: np.ndarray,
    kinds: np.ndarray,
    params: LearnParams | None = None,
    loop_params: loops.LoopParams | None = None,
) -> tuple[np.ndarray, loops.Beliefs]:
    """Evidence of the straight border per pair, and the beliefs with it. ``measured``:
    ``border.measure``. Learned from the certain seams, among which are fewer wrong ones each
    round."""
    params = params or LearnParams()
    rated = np.zeros(len(llr))
    for _ in range(params.rounds + 1):
        rated = border.rate(measured, beliefs.probability > params.sure)
        if not rated.any():
            break
        beliefs = loops.reinforce(llr + rated, tabs, blanks, kinds, loop_params)
    return rated, beliefs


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
    store.write_json(path, {"version": FORMAT_VERSION, **model.to_dict()}, indent=1)


def load_model(path) -> Model:
    doc = store.read_json(path, "score", (FORMAT_VERSION,))
    return Model.from_dict(doc)


def save_scores(puzzle: Puzzle, scores: list[PairScore], model: Model) -> None:
    made_from = store.inputs(
        puzzle,
        puzzle.pieces_dir / PIECES_FILE,
        puzzle.pieces_dir / SIDES_FILE,
        puzzle.work_dir / MATCHES_FILE,
    )
    doc = {
        "version": FORMAT_VERSION,
        store.INPUTS: made_from,
        "model": model.to_dict(),
        "scores": to_columns(sorted(scores, key=lambda s: -s.llr), PairScore),
    }
    store.write_json(puzzle.work_dir / SCORES_FILE, doc)


def load_scores(puzzle: Puzzle) -> list[PairScore]:
    path = puzzle.work_dir / SCORES_FILE
    doc = store.read_json(path, "score", (FORMAT_VERSION,))
    store.check(puzzle, path, doc)
    return from_columns(doc["scores"], PairScore)
