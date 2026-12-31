import numpy as np
from test_twins import cut_pieces

from pazurushi import geometry, seam_profile, twins


def test_profile_shows_where_the_outlines_differ() -> None:
    x = np.linspace(-50.0, 50.0, 201)
    line = np.column_stack([x, np.zeros_like(x)])
    # The blank is traversed the other way round and seen from the other side.
    bump = np.column_stack([x, np.where(np.abs(x - 20.0) < 5.0, 0.8, 0.0)])
    zero = np.zeros(4)
    tab = geometry.SideCurve("a", 0, "tab", 100.0, 0, line, zero)
    blank = geometry.SideCurve("b", 0, "blank", 100.0, 0, bump, zero)
    m = geometry.Match("a/0", "b/0", 0, 0, 0, 0, 0, 0.0, (0.0, 0.0))
    profile = seam_profile.measure([tab, blank], [m])[0]
    sections = np.abs(profile[: seam_profile.SECTIONS])
    middle = (sections.argmax() + 0.5) / seam_profile.SECTIONS
    # x = 20 on the blank is x = -20 on the tab.
    assert abs(middle - 0.3) < 0.06
    assert (sections > 0.1).sum() <= 4
    assert np.allclose(profile[seam_profile.SECTIONS :], 0.0)


def test_learned_rating_uses_the_shape_of_the_noise() -> None:
    # True seams are off in some sections only; the wrong pairs by the same RMS, but anywhere.
    rng = np.random.default_rng(0)
    n = 3000
    spread = np.full(seam_profile.WIDTH, 0.05)
    spread[:4] = 0.5
    good = rng.normal(0, 1, (n, seam_profile.WIDTH)) * spread
    level = np.sqrt((spread**2).mean())
    bad = rng.normal(0, 1, (n, seam_profile.WIDTH)) * level
    profiles = np.concatenate([good, bad])
    true = np.arange(2 * n) < n
    known = true & (rng.random(2 * n) < 0.2)
    rating = seam_profile.learn(profiles, known).rate(profiles)
    assert (rating > 0).all()
    assert np.quantile(rating[true], 0.95) < np.quantile(rating[~true], 0.05)


def test_averaged_twins_fit_better() -> None:
    pieces, all_sides, place = cut_pieces(4, noise=0.3)
    found = twins.find(pieces, all_sides)
    assert found.of
    shapes, shape_sides = twins.average(pieces, all_sides, found)
    assert [len(p.contour) for p in shapes] == [len(p.contour) for p in pieces]
    params = geometry.MatchParams()

    def seam_rms(p, s):
        curves = {c.key: c for c in geometry.side_curves(p, s, params)}
        by_place = {cell: pid for pid, cell in place.items() if pid.startswith("0-")}
        out = []
        for (r, c), pid in by_place.items():
            other = by_place.get((r, c + 1))
            if other is None or pid not in found.of or other not in found.of:
                continue
            pairs = [
                geometry.match_pair(a, b, geometry.cKDTree(a.points), params).rms
                for a in curves.values()
                for b in curves.values()
                if {a.piece, b.piece} == {pid, other} and a.kind == "tab" and b.kind == "blank"
            ]
            out.append(min(pairs))
        return np.median(out)

    assert seam_rms(shapes, shape_sides) < 0.85 * seam_rms(pieces, all_sides)
