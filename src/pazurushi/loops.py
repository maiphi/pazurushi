"""Neighbours found by closed loops.

A single seam says little in a large puzzle: with ragged cuts several blanks fit a tab about
equally well. Two facts about the whole puzzle help:

* Every side is used once. A side that fits many others may only go to one of them, so its other
  seams lose what the best one gains (Sinkhorn normalization of the likelihood ratios).
* Around every inner corner four pieces meet, so the four seams there form a closed loop. A wrong
  pair hardly ever finds two more pieces that close the loop with good seams, a true one always
  does.

For every candidate pair, the probability that its two loops close is summed over all choices of
the other two pieces, using the present match probabilities of the other three seams. Compared to
what chance would give, this is evidence of its own, which is added to the likelihood ratio of the
seam. A few rounds of this make the true seams support each other. No position, picture or
threshold is involved.

Only the ranking and the probabilities use this evidence. The seams of a loop share it, so adding
it up over the seams of a placement would count it several times.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from pazurushi import sides as sides_mod


@dataclass(frozen=True)
class LoopParams:
    # Rounds of reinforcement, 0: off. Most is gained in the first four; many more rounds let wrong
    # loops support each other.
    rounds: int = 8
    # Share of the evidence taken over from the round before: neighbouring loops would swing.
    damping: float = 0.5
    # Weight of "the partner is not among the candidates" relative to a random partner.
    unlisted: float = 0.05
    # Probability that the loop of a true seam does not close, as one of the other seams is not
    # listed or badly cut.
    broken: float = 0.15
    # Seams with a lower probability do not take part in loops.
    min_probability: float = 3e-4
    # Iterations of the normalization.
    iterations: int = 60


@dataclass
class Beliefs:
    """Per candidate pair, in the order of the input."""

    evidence: np.ndarray  # log-likelihood ratio of the loops alone
    probability: np.ndarray  # that the two sides are neighbours


class SideIndex:
    """Numbers for the sides: 4 * piece + index. Neighbours on a piece are found by counting."""

    def __init__(self, kinds: dict[str, list[str]]):
        self.pieces = sorted(kinds)
        self.number = {pid: n for n, pid in enumerate(self.pieces)}
        self.kinds = np.array([k for pid in self.pieces for k in kinds[pid]])

    def __len__(self) -> int:
        return len(self.kinds)

    def of(self, keys: list[str]) -> np.ndarray:
        """Numbers of side keys ("<piece>/<index>")."""
        parts = (key.rsplit("/", 1) for key in keys)
        return np.array([4 * self.number[pid] + int(i) for pid, i in parts], np.int64)

    def key(self, side: int) -> str:
        return f"{self.pieces[side // 4]}/{side % 4}"


def turned(side: np.ndarray, by: int) -> np.ndarray:
    """The side ``by`` steps clockwise on the same piece."""
    return side // 4 * 4 + (side + by) % 4


def match_probabilities(
    llr: np.ndarray, tabs: np.ndarray, blanks: np.ndarray, count: int, params: LoopParams
) -> np.ndarray:
    """Probability of every pair if each side has one partner, which may not be listed."""
    weight = np.exp(np.clip(llr, -40.0, 40.0))
    u, v = np.ones(count), np.ones(count)
    for _ in range(params.iterations):
        u = 1.0 / (np.bincount(tabs, weight * v[blanks], count) + params.unlisted)
        v = 1.0 / (np.bincount(blanks, weight * u[tabs], count) + params.unlisted)
    return weight * u[tabs] * v[blanks]


def _closing(
    probability: np.ndarray, tabs: np.ndarray, blanks: np.ndarray, kinds: np.ndarray, p: LoopParams
) -> np.ndarray:
    """Evidence of the two loops of every pair."""
    count = len(kinds)
    used = probability > p.min_probability
    t, b, w = tabs[used], blanks[used], probability[used]
    seams = csr_matrix((np.r_[w, w], (np.r_[t, b], np.r_[b, t])), (count, count))
    sides = np.arange(count)
    flat = kinds == sides_mod.FLAT
    partners = max(int((kinds == sides_mod.BLANK).sum()), 1)
    out = np.zeros(len(tabs))
    for by in (1, -1):
        # One corner of the walk around the loop: turn on the piece, then cross the seam there.
        step = seams[turned(sides, by)]
        two = (step @ step).tocsr()
        back = step.T.tocsr()
        # From the blank over two seams, and from there back onto the piece of the tab.
        last = turned(tabs, -by)
        closed = np.empty(len(tabs))
        for lo in range(0, len(tabs), 200_000):
            part = slice(lo, lo + 200_000)
            product = two[blanks[part]].multiply(back[last[part]])
            closed[part] = np.asarray(product.sum(axis=1)).ravel()
        gain = np.log(p.broken + (1.0 - p.broken) * closed * partners)
        # Along the border there is only one loop.
        out += np.where(flat[last] | flat[turned(blanks, by)], 0.0, gain)
    return out


def reinforce(
    llr: np.ndarray,
    tabs: np.ndarray,
    blanks: np.ndarray,
    kinds: np.ndarray,
    params: LoopParams | None = None,
) -> Beliefs:
    """``llr``: log-likelihood ratio per candidate pair of the sides ``tabs`` and ``blanks``
    (numbers as in ``SideIndex``), ``kinds``: kind of every side."""
    params = params or LoopParams()
    evidence = np.zeros(len(llr))
    probability = match_probabilities(llr, tabs, blanks, len(kinds), params)
    for n in range(params.rounds):
        new = _closing(probability, tabs, blanks, kinds, params)
        evidence = new if n == 0 else params.damping * evidence + (1 - params.damping) * new
        probability = match_probabilities(llr + evidence, tabs, blanks, len(kinds), params)
    return Beliefs(evidence, probability)
