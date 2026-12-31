"""Which outline to compare the pieces by: the cut or the edge of the print.

Frayed cuts are better taken from the edge of the print (``print_edge``), clean ones from the
outline without its regular rim (``rim``), because finding the print by its colour has errors of
its own. How rough an outline looks does not tell which case it is: that depends on the resolution
of the scan as much as on the cut.

So both are tried for what they are needed for. A sample of tabs is compared with all blanks, once
with each kind of outline. The better kind is the one with which the best partner stands out more
from the others. In a large puzzle so many sides are similar that nothing stands out with either
of them; then the one whose best partners fit more closely is taken.
"""

from dataclasses import dataclass, replace

import numpy as np

from pazurushi import geometry, sides
from pazurushi.segment import Piece

CUT, PRINT = "cut", "print"


@dataclass(frozen=True)
class ChoiceParams:
    # Tabs that are compared, spread over all pieces.
    tabs: int = 300
    # The best partner is compared with the one of this rank.
    rank: int = 5
    # From this t value on, the difference between both kinds is no coincidence.
    certain: float = 3.0
    # Otherwise the print has to fit this much more closely.
    closer: float = 0.8


@dataclass(frozen=True)
class Choice:
    edge: str
    # Median residual of the best partners (px).
    cut_fit: float
    print_fit: float
    # How much more the best partner stands out with the print than with the cut, as t value.
    lead: float

    def telling(self, params: ChoiceParams | None = None) -> str:
        """How well the print tells the partners apart, compared with the cut."""
        if abs(self.lead) < (params or ChoiceParams()).certain:
            return "about as well"
        return "better" if self.lead > 0 else "worse"


def choose(cut: list[Piece], print_: list[Piece], params: ChoiceParams | None = None) -> Choice:
    """The better kind of outline for these pieces, given with both."""
    params = params or ChoiceParams()
    curves = []
    for pieces in (cut, print_):
        found, _ = sides.analyze_pieces(pieces, sides.SidesParams())
        sampled = geometry.side_curves(pieces, found, geometry.MatchParams())
        curves.append({c.key: c for c in sampled})
    tabs = sorted(
        key
        for key, c in curves[0].items()
        if c.kind == sides.TAB and key in curves[1] and curves[1][key].kind == sides.TAB
    )
    if tabs:
        spread = np.linspace(0, len(tabs) - 1, min(len(tabs), params.tabs))
        tabs = [tabs[int(i)] for i in np.unique(spread.astype(int))]
    clear, fits = zip(*(_rate(tabs, c, params) for c in curves), strict=True)
    both = clear[0].keys() & clear[1].keys()
    if len(both) < 2:
        return Choice(CUT, np.nan, np.nan, 0.0)
    return decide(
        np.array([clear[1][k] - clear[0][k] for k in sorted(both)]), fits[0], fits[1], params
    )


def decide(gain: np.ndarray, cut_fit: float, print_fit: float, params: ChoiceParams) -> Choice:
    """``gain``: by how much the best partner of every tab stands out more with the print."""
    error = float(gain.std(ddof=1)) / np.sqrt(len(gain))
    lead = float(gain.mean() / max(error, 1e-9))
    if abs(lead) >= params.certain:
        edge = PRINT if lead > 0 else CUT
    else:
        edge = PRINT if print_fit < params.closer * cut_fit else CUT
    return Choice(edge, cut_fit, print_fit, lead)


def _rate(
    tabs: list[str], curves: dict[str, geometry.SideCurve], params: ChoiceParams
) -> tuple[dict[str, float], float]:
    """How much the best partner of every tab stands out, and the median residual of the best."""
    blanks = [c for c in curves.values() if c.kind == sides.BLANK]
    wanted = replace(geometry.MatchParams(), keep=max(params.rank, 5))
    matches = geometry.match_all([curves[k] for k in tabs] + blanks, wanted, for_tabs=True)
    ranked = geometry.ranked(matches)
    clear, fits = {}, []
    for key in tabs:
        found = ranked.get(key, [])
        if found:
            fits.append(found[0].rms)
        if len(found) >= params.rank:
            best, other = found[0].score, found[params.rank - 1].score
            clear[key] = float(np.log(max(other, 1e-9) / max(best, 1e-9)))
    return clear, float(np.median(fits)) if fits else np.nan
