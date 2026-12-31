"""The work of the larger commands: ``score``, ``solve`` and adopting a checked solution.

Everything here returns its results and writes the files of its step. What happens on the way is
reported line by line to ``say``; the command line prints it and adds the evaluation.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from pazurushi import (
    assemble,
    board,
    border,
    calibrate,
    color,
    geometry,
    groundtruth,
    islands,
    loops,
    margin,
    reference,
    seam_profile,
    segment,
    sides,
    solver,
    twin_choice,
    twins,
)
from pazurushi.puzzle import Puzzle, PuzzleError

Say = Callable[[str], None]
Sides = list[sides.PieceSides]


def silent(_: str) -> None:
    """Default for ``say``."""


# --- score -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class ScoreOptions:
    features: tuple[str, ...] | None = None  # None: the default, or those of the model
    model: Path | None = None  # use this model instead of fitting one
    truth: bool = False  # fit the model on the ground truth
    reg: float = 1.0  # L2 regularization of the fit
    margin: float = 1.0  # LLR lead that makes a pair a label of the self-calibration


@dataclass
class Scored:
    scores: list[calibrate.PairScore]
    model: calibrate.Model
    features: tuple[str, ...]
    # Per score: the model's inputs, and its LLR with the border.
    x: np.ndarray
    llr: np.ndarray
    beliefs: loops.Beliefs
    kinds: np.ndarray  # of all sides
    # Ground truth: the pairs, the partner per side, and which scores are true; None without.
    truth: list | None
    partner: dict[str, str]
    is_true: np.ndarray | None
    matches: list[geometry.Match]
    strips: dict[str, color.SideStrip]
    colour: color.ColorParams


def score(pz: Puzzle, options: ScoreOptions | None = None, say: Say = silent) -> Scored:
    """Compare the colours of all matched pairs, fit the model and write scores and model."""
    options = options or ScoreOptions()
    features = options.features or calibrate.DEFAULT_FEATURES
    if options.model:
        model = calibrate.load_model(options.model)
        if options.features and set(options.features) != set(model.features):
            raise PuzzleError(
                f"--features {','.join(options.features)} contradicts {options.model} "
                f"(fitted on {','.join(model.features)})"
            )
        features = model.features
    pieces = segment.load(pz)
    all_sides = sides.load(pz)
    matches = geometry.load(pz)
    params = color.ColorParams()
    start = time.perf_counter()
    # The matches are in the frames of the averaged corners.
    same = twins.load(pz)
    shapes, shape_sides = twins.average(pieces, all_sides, same)
    strips = color.side_strips(pz, pieces, shape_sides, params)
    scores = []
    skipped = []
    kept = []
    for m, f in zip(matches, color.compare_all(strips, matches, params), strict=True):
        if f is None:
            skipped.append(f"{m.tab}+{m.blank}")
            continue
        kept.append(m)
        scores.append(
            calibrate.PairScore(
                tab=m.tab,
                blank=m.blank,
                geo=pz.px_to_mm(m.score),
                diff=f["diff"],
                mgc=f["mgc"],
                overlap=f["overlap"],
                llr=0.0,
            )
        )
    elapsed = time.perf_counter() - start
    say(f"colour    {len(strips)} sides, {len(scores)} pairs in {elapsed:.1f} s")
    if skipped:
        listed = ", ".join(skipped[:10]) + (", ..." if len(skipped) > 10 else "")
        say(f"warning   too little colour overlap, {len(skipped)} pairs dropped: {listed}")

    known = groundtruth.for_evaluation(pz, all_sides, say)
    has_truth = known is not None
    truth = known.pairs if has_truth else []
    truth_map: dict[str, str] = {}
    for a, i, b, j in truth:
        truth_map[f"{a}/{i}"] = f"{b}/{j}"
        truth_map[f"{b}/{j}"] = f"{a}/{i}"

    tabs = [s.tab for s in scores]
    blanks = [s.blank for s in scores]
    x = np.array([s.values(features) for s in scores])
    y = np.array([truth_map.get(s.tab) == s.blank for s in scores], float)
    index = loops.SideIndex({ps.id: [s.kind for s in ps.sides] for ps in all_sides})
    loop_params = loops.LoopParams(rounds=pz.matching.loops)
    tab_numbers, blank_numbers = index.of(tabs), index.of(blanks)
    learned = None
    model_path = pz.work_dir / calibrate.MODEL_FILE
    if options.model:
        # model.json always belongs to scores.json: solve recalibrates with its features.
        calibrate.save_model(model_path, model)
        say(f"model     {options.model} ({model.positives} {model.labels} positives)")
    elif options.truth:
        if not has_truth:
            raise PuzzleError("--truth needs ground truth")
        model = calibrate.fit(x, y, features, options.reg)
        calibrate.save_model(model_path, model)
        say(
            f"model     fitted on {model.positives} true / {model.negatives} wrong pairs "
            f"-> {model_path}"
        )
    else:
        result = calibrate.self_calibrate(
            x, tabs, blanks, features, options.reg, options.margin, truth=y if has_truth else None
        )
        model = result.model
        for n, r in enumerate(result.rounds):
            precision = f", precision {r.precision:.1%}" if has_truth else ""
            say(
                f"pseudo    round {n} ({r.kind}): {r.positives} positives, {r.negatives} "
                f"negatives{precision}"
            )
        if not result.loops:
            say("pseudo    too few loop labels, model from clear pairs")
        if not result.converged:
            say("warning   pseudo-labels still changing after the last round")
        if pz.matching.learn and pz.matching.loops and "geo" in features:
            curves = geometry.side_curves(shapes, shape_sides, geometry.MatchParams())
            profiles = seam_profile.measure(curves, kept, same.classes())
            learned = calibrate.learn_profile(
                x,
                profiles,
                model.llr(x),
                tab_numbers,
                blank_numbers,
                index.kinds,
                features,
                options.reg,
                loop_params=loop_params,
            )
        if learned is not None:
            model = learned.model
            x = np.column_stack([x, learned.rating])
            for s, v in zip(scores, learned.rating, strict=True):
                s.profile = float(v)
            counts = " -> ".join(str(n) for n in learned.seams)
            say(f"learned   profile of the seams from {counts} certain ones")
        calibrate.save_model(model_path, model)
        say(f"model     self-calibrated -> {model_path}")
    weights = ", ".join(f"{f} {w:.2f}" for f, w in zip(model.features, model.weights, strict=True))
    say(f"model     weights (standardized log inputs): {weights}, bias {model.bias:.2f}")
    if not pz.matching.loops:
        off = [k for k in ("learn", "border") if getattr(pz.matching, k)]
        if off:
            say(f"loops     off, and with them {' and '.join(off)}, which need their certain seams")
    llr = model.llr(x)
    beliefs = (
        learned.beliefs
        if learned is not None
        else loops.reinforce(llr, tab_numbers, blank_numbers, index.kinds, loop_params)
    )
    if pz.matching.border and pz.matching.loops:
        # With the pieces' own outlines: twins differ here.
        measured = border.measure(pieces, all_sides, list(zip(tabs, blanks, strict=True)))
        rated, beliefs = calibrate.add_border(
            measured,
            llr,
            beliefs,
            tab_numbers,
            blank_numbers,
            index.kinds,
            loop_params=loop_params,
        )
        if rated.any():
            llr = llr + rated
            for s, v in zip(scores, rated, strict=True):
                s.border = float(v)
            known = ~np.isnan(measured).any(axis=1)
            sure = known & (beliefs.probability > calibrate.LearnParams.sure)
            step = pz.px_to_mm(float(np.median(np.abs(measured[sure, 0]))))
            say(
                f"border    {int(known.sum())} pairs of border pieces compared, median step "
                f"{step:.3f} mm at {int(sure.sum())} certain seams"
            )
    for s, v, e, p in zip(scores, llr, beliefs.evidence, beliefs.probability, strict=True):
        s.llr, s.loops, s.probability = float(v), float(e), float(p)
    calibrate.save_scores(pz, scores, model)
    return Scored(
        scores=scores,
        model=model,
        features=features,
        x=x,
        llr=llr,
        beliefs=beliefs,
        kinds=index.kinds,
        truth=truth if has_truth else None,
        partner=truth_map,
        is_true=y if has_truth else None,
        matches=matches,
        strips=strips,
        colour=params,
    )


# --- solve -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class SolveOptions:
    reference: bool = True  # use the places found by ``locate``
    islands: bool = True  # may be switched off in puzzle.toml as well
    method: str = "auto"  # "lookahead", "greedy", or "auto": whatever suits the start


@dataclass
class Solved:
    result: solver.Result
    board: board.Board  # empty, with frame, scores and prior
    sides: Sides
    scores: list[calibrate.PairScore]
    labels: str  # what the model was fitted on
    params: solver.SolverParams
    islands: islands.Built | None  # None: switched off
    elapsed: float  # seconds


def describe_derived_grid(frame, others, all_sides) -> str:
    """One line about a grid that is not from puzzle.toml."""
    border_pieces = sum(ps.flats > 0 for ps in all_sides)
    listed = ", ".join(f"{f.rows} x {f.cols}" for f in others[:3]) or "none"
    return (
        f"grid      {frame.rows} x {frame.cols} from {border_pieces} border pieces "
        f"(other: {listed}); set rows and cols in puzzle.toml if this is wrong"
    )


def solve(pz: Puzzle, options: SolveOptions | None = None, say: Say = silent) -> Solved:
    """Assemble the puzzle and write the solution."""
    options = options or SolveOptions()
    all_sides = sides.load(pz)
    scores = calibrate.load_scores(pz)
    labels = calibrate.load_model(pz.work_dir / calibrate.MODEL_FILE).labels
    frames = board.possible_frames(pz, all_sides)
    frame = frames[0]
    if not pz.rows:
        # The same grid as in ``locate``, which knows from the picture whether it stands or lies.
        if options.reference and reference.stored_shape(pz) == (frame.cols, frame.rows):
            frame = board.Frame(frame.cols, frame.rows, pz.border)
        say(describe_derived_grid(frame, frames[1:], all_sides))
    rows, cols = frame.rows, frame.cols
    prior = reference.load_prior(pz, frame) if options.reference else None
    if prior is not None:
        say(
            f"reference {len(prior.located)}/{len(all_sides)} pieces located "
            f"({pz.work_dir / reference.REFERENCE_FILE})"
        )
    b = board.Board.create(frame, all_sides, scores, prior=prior)
    missing = sum(b.missing.values())
    if missing:
        kinds = {2: "corner", 1: "border", 0: "interior"}
        parts = ", ".join(f"{n} {kinds.get(f, f)}" for f, n in sorted(b.missing.items()) if n)
        say(f"missing   {missing} of {rows * cols} pieces ({parts})")
    params = solver.SolverParams(lookahead=options.method != "greedy")
    if not pz.solve.blocks:
        params = replace(params, block_tries=0)
    start = time.perf_counter()
    plain = frozenset() if prior is None else margin.find(pz, all_sides)
    built = None
    if pz.solve.islands and options.islands:
        # A sample of the certain seams shows how closely neighbours usually fit.
        sure = [(s.tab, s.blank) for s in scores if s.probability > calibrate.LearnParams.sure]
        closeness = None
        if sure:
            sample = sure[:: max(1, len(sure) // 500)]
            closeness = geometry.Closeness(segment.load(pz), all_sides, sample)
        built = islands.build(b, scores, closeness=closeness)
    if built is not None:
        say(
            f"islands   {len(built.cores)} from closed loops ({sum(built.cores)} pieces), "
            f"{len(built.joined)} after joining, largest {max(built.joined, default=0)}; "
            f"{len(built.placements)}/{len(all_sides)} pieces on the grid "
            f"({time.perf_counter() - start:.1f} s)"
        )
        if built.shift != (0, 0):
            say(f"shift     {built.shift} (rows, columns) from the reference, by the border")
        if prior is not None and prior.located and not built.placements:
            say(
                "warning   the reference does not tell where the islands lie; if 'locate' was not "
                "sure about the grid, compare with 'solve --no-reference'"
            )
    if built is not None and len(built.placements) >= pz.solve.min_share * len(all_sides):
        around = replace(params, lookahead=options.method == "lookahead")
        result = solver.solve_from(b, built.placements, built.shift, around)
        result = replace(result, margin=plain)
    elif plain:
        model = calibrate.load_model(pz.work_dir / calibrate.MODEL_FILE)

        def report(core, ranked) -> None:
            say(
                f"core      {len(core.steps)}/{len(all_sides) - len(plain)} motif pieces placed, "
                f"{len(plain)} pieces in the plain margin ({time.perf_counter() - start:.1f} s)"
            )
            tried = "; ".join(f"{shift}: llr {llr:.0f}" for llr, shift in ranked[:3])
            say(f"shift     {len(ranked)} positions of the core tried, best {tried}")

        refit = calibrate.Recalibrator(scores, model.features, model.reg, solver.REFIT_MIN_SEAMS)
        result = solver.solve_in_stages(b, plain, params, refit, report)
        if result.shift_lead is not None:
            say(f"shift     {result.shift} chosen, llr lead {result.shift_lead:.0f}")
        if solver.MAX_SHIFT in map(abs, result.shift):
            say("warning   the core lies at the end of the tried range, it may belong further out")
    else:
        result = solver.solve(b, params)
    if pz.solve.blocks:
        blocks = "; ".join(
            f"{m.pieces} pieces from {m.start} to {m.end}, llr {m.gain:+.1f}" for m in result.moved
        )
        say(f"blocks    {len(result.moved)} moved{': ' if blocks else ''}{blocks}")
    if pz.solve.twins:
        result = settle_misplaced(pz, all_sides, result, params, say)
        result = settle_twins(pz, all_sides, result, params, say)
    elapsed = time.perf_counter() - start
    made_from = [
        pz.pieces_dir / segment.PIECES_FILE,
        pz.pieces_dir / sides.SIDES_FILE,
        *([pz.work_dir / reference.REFERENCE_FILE] if options.reference else []),
        pz.work_dir / geometry.MATCHES_FILE,
        pz.work_dir / calibrate.SCORES_FILE,
    ]
    solver.save(pz, result, labels, made_from)
    return Solved(result, b, all_sides, scores, labels, params, built, elapsed)


def straightness(pz, pieces, all_sides, b, seams):
    """``border.evidence`` for seams, learned from those of a board; nothing if switched off."""
    if not pz.matching.border:
        return {}
    return border.evidence(pieces, all_sides, seams, b.pairs())


def shapes_of_unusual(pieces, all_sides, b, exchanges):
    """The supposed twins at an unusual distance, and the costs of their seams by shape."""
    unusual = twin_choice.unusual(exchanges)
    seams = twin_choice.seams_needed(b, unusual)
    pairs = b.pairs()
    # A sample of the board is enough for the usual residual.
    usual = pairs[:: max(1, len(pairs) // 500)]
    return unusual, twin_choice.shape_costs(pieces, all_sides, seams, usual)


def settle_misplaced(
    pz: Puzzle, all_sides: Sides, result: solver.Result, params: solver.SolverParams, say: Say
) -> solver.Result:
    """The solution with badly fitting pieces exchanged if outlines and colours both allow it."""
    b = result.board
    exchanges = twin_choice.misplaced(b)
    if not exchanges:
        return result
    pieces = segment.load(pz)
    pairs = b.pairs()
    seams = twin_choice.seams_needed(b, exchanges)
    usual = pairs[:: max(1, len(pairs) // 500)]
    shape = twin_choice.shape_costs(pieces, all_sides, seams, usual)

    def new_cells(e):
        return {e.first: e.on_first, e.second: e.on_second}

    # Most are ruled out by their outlines, which saves the comparison of colours.
    allowed = [
        e
        for e in exchanges
        if twin_choice.gain(b, b.cells, new_cells(e), shape.get) > -twin_choice.CLEAR
    ]
    seams = twin_choice.seams_needed(b, allowed)
    colour = twin_choice.step_costs(pz, pieces, all_sides, seams)

    def cost(seam):
        step = colour.get(seam)
        return None if step is None else step + shape[seam]

    new = twin_choice.choose(b, allowed, cost)
    say(
        f"misplaced {len(exchanges)} exchanges of badly fitting pieces compared, "
        f"{len(new)} pieces exchanged"
    )
    return solver.exchanged(result, new, params)


def settle_twins(
    pz: Puzzle, all_sides: Sides, result: solver.Result, params: solver.SolverParams, say: Say
) -> solver.Result:
    """The solution with twins exchanged where that is clearly better."""
    if not (pz.work_dir / twins.TWINS_FILE).exists():
        return result
    found = twins.load(pz)
    if not found.of:
        return result
    pieces = segment.load(pz)
    # Pieces of nearly the same shape that are no twins: here the outlines have the last word.
    pairs = twin_choice.possible(result.board, found)
    unusual, shape = shapes_of_unusual(pieces, all_sides, result.board, pairs)
    by_shape = twin_choice.choose(result.board, unusual, shape.get)
    result = solver.exchanged(result, by_shape, params)
    no_twins = {frozenset((e.on_first.piece, e.on_second.piece)) for e in unusual}
    # Without any motif only the straight border can tell them apart.
    blank = margin.find(pz, all_sides, margin.BLANK_SHARE)
    blank -= {pid for pid, flats in result.board.classes.items() if flats}
    possible = [
        e
        for e in twin_choice.possible(result.board, found, blank)
        if frozenset((e.on_first.piece, e.on_second.piece)) not in no_twins
    ]
    count = len(possible)
    possible += twin_choice.alike(result.board, possible)
    seams = twin_choice.seams_needed(result.board, possible)
    costs = twin_choice.step_costs(pz, pieces, all_sides, seams)
    straight = straightness(pz, pieces, all_sides, result.board, seams)

    def cost(seam):
        known = costs.get(seam)
        line = straight.get(seam, 0.0)
        return None if known is None and not line else (known or 0.0) - line

    new = twin_choice.choose(result.board, possible, cost)
    say(
        f"twins     {count} pairs compared, {len(new)} pieces exchanged; {len(unusual)} pairs of "
        f"similar shape, {len(by_shape)} pieces exchanged"
    )
    return solver.exchanged(result, new, params)


# --- ground truth from a solution ------------------------------------------------------------


def adopt_solution(pz: Puzzle, path: Path, say: Say = silent) -> None:
    """A solution that was checked by eye becomes the ground truth."""
    stored = solver.load(pz, path)
    pieces = segment.load(pz)
    all_sides = sides.load(pz)
    b = board.Board.create(stored.frame, all_sides, [])
    for step in stored.steps:
        b.place(step.cell, step.placement)
    seams = assemble.solution_seams(b, pieces, all_sides)
    layout = assemble.layout(b, seams, all_sides)
    # Twins without any motif are the same piece for everyone.
    blank = margin.find(pz, all_sides, margin.BLANK_SHARE)
    same = twins.find(pieces, all_sides).of if blank else {}
    same = {
        pid: kept
        for pid, others in same.items()
        if pid in blank and (kept := {q: turn for q, turn in others.items() if q in blank})
    }
    same = without_clear_twins(pz, pieces, all_sides, b, same)
    solution = groundtruth.from_layout(b, layout, all_sides, same)
    out = groundtruth.save(pz, solution, [], [])
    residuals = sorted(pz.px_to_mm(r) for r in layout.residuals.values())
    say(f"adopted   {len(solution.poses)} pieces, {len(solution.pairs)} seams from {path}")
    if residuals:
        say(
            f"seams     residual median {residuals[len(residuals) // 2]:.2f} mm, "
            f"max {residuals[-1]:.2f} mm"
        )
    if same:
        say(f"twins     {len(same)} plain pieces cannot be told apart from their twins")
    say(f"written   {out}")


def without_clear_twins(pz, pieces, all_sides, b, same):
    """Interchangeable pieces (``Solution.interchangeable``) without the pairs that can be told
    apart after all: by the straight border, which has a step with the wrong one, or by their
    outlines, if they only look like twins."""
    exchanges = twin_choice.possible(b, twins.Twins(same))
    at_border = [e for e in exchanges if b.classes[e.on_first.piece]]
    straight = straightness(pz, pieces, all_sides, b, twin_choice.seams_needed(b, at_border))
    unusual, shape = shapes_of_unusual(pieces, all_sides, b, exchanges)
    out = {p: dict(q) for p, q in same.items()}
    for group, cost in ((at_border, lambda s: -straight.get(s, 0.0)), (unusual, shape.get)):
        for e in group:
            new = {e.first: e.on_first, e.second: e.on_second}
            if twin_choice.gain(b, b.cells, new, cost) < -twin_choice.CLEAR:
                p, q = e.on_first.piece, e.on_second.piece
                out[p].pop(q, None)
                out[q].pop(p, None)
    return {p: q for p, q in out.items() if q}
