"""Command line interface: ``pazurushi <command> <puzzle-dir>``."""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from pazurushi import images as images_mod
from pazurushi import puzzle

REFERENCE_STEM = "reference"
# Embedded dpi may be stored with rounding error (e.g. PNG stores pixels per metre).
DPI_TOLERANCE = 0.5


def cmd_init(args: argparse.Namespace) -> int:
    root: Path = args.puzzle_dir
    if not root.is_dir():
        print(f"error: {root} is not a directory", file=sys.stderr)
        return 1
    if (root / puzzle.PUZZLE_FILE).exists() and not args.force:
        print(f"error: {root / puzzle.PUZZLE_FILE} exists (use --force)", file=sys.stderr)
        return 1

    images = sorted(
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in puzzle.IMAGE_SUFFIXES
        and p.relative_to(root).parts[0] not in {"pieces", "ground_truth", "work"}
    )
    reference = next((p for p in images if p.stem == REFERENCE_STEM), None)
    scans = [p for p in images if p != reference]
    if not scans:
        print(f"error: no scan images found in {root}", file=sys.stderr)
        return 1

    dpi = args.dpi
    if dpi is None:
        embedded = images_mod.image_info(scans[0]).dpi
        if embedded is None:
            print("error: scans carry no resolution metadata, pass --dpi", file=sys.stderr)
            return 1
        dpi = round(embedded[0])

    toml_path = puzzle.write_template(
        root,
        scans=[p.relative_to(root).as_posix() for p in scans],
        reference=reference.relative_to(root).as_posix() if reference else None,
        dpi=dpi,
    )
    print(f"wrote {toml_path}: {len(scans)} scan(s), dpi {dpi:g}; set piece_count before use")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    pz = puzzle.load(args.puzzle_dir)
    print(f"puzzle    {pz.name} ({pz.root})")
    grid = f", grid {pz.rows} x {pz.cols}" if pz.rows else ""
    print(f"pieces    {pz.piece_count}{grid}")
    if pz.width_mm and pz.height_mm:
        print(f"size      {pz.width_mm:g} x {pz.height_mm:g} mm")
    print(f"dpi       {pz.dpi:g} ({pz.px_to_mm(1) * 1000:.1f} um/px)")

    for scan in pz.scans:
        info = images_mod.image_info(scan.path)
        w_mm, h_mm = pz.px_to_mm(info.width), pz.px_to_mm(info.height)
        print(
            f"scan      {scan.tray:<8} {info.width} x {info.height} px "
            f"({w_mm:.0f} x {h_mm:.0f} mm) {info.mode}  {scan.path.name}"
        )
        if info.dpi and abs(info.dpi[0] - pz.dpi) > DPI_TOLERANCE:
            print(f"warning   {scan.path.name}: embedded dpi {info.dpi[0]:.1f} != {pz.dpi:g}")
    if pz.reference:
        info = images_mod.image_info(pz.reference)
        print(f"reference {info.width} x {info.height} px {info.mode}  {pz.reference.name}")
    else:
        print("reference (none)")
    return 0


def cmd_segment(args: argparse.Namespace) -> int:
    # Imported here so that light commands do not pay for loading OpenCV.
    from pazurushi import segment

    pz = puzzle.load(args.puzzle_dir)
    params = segment.SegmentParams(threshold=args.threshold)
    done = segment.segment_scans(pz, params)
    results, rim = done.scans, done.rim
    images = {scan.tray: segment.read_scan(scan) for scan in pz.scans}
    segment.save(pz, results, images, rim, done.edge)

    total = 0
    for result in results:
        total += len(result.pieces)
        areas = [pz.px_to_mm(pz.px_to_mm(p.area_px)) for p in result.pieces]
        area_text = f", area {min(areas):.0f}-{max(areas):.0f} mm2" if areas else ""
        print(
            f"tray {result.tray:<8} {len(result.pieces):4d} pieces"
            f"{area_text}, threshold {result.threshold:g}"
        )
        if args.debug:
            segment.write_debug(pz, result, images[result.tray])
        for warning in result.warnings:
            print(f"warning   {warning}")
    print_rim(rim)
    if done.choice is not None:
        c = done.choice
        print(
            f"outline   by the {'edge of the print' if c.edge == 'print' else 'cut'}: best "
            f"partners fit to {pz.px_to_mm(c.cut_fit):.3f} mm by the cut, "
            f"{pz.px_to_mm(c.print_fit):.3f} mm by the print, which tells them apart "
            f"{c.telling()} (t {c.lead:+.1f})"
        )
    fluffy = [pid for result in results for pid in result.fluffy]
    if fluffy:
        more = ", ..." if len(fluffy) > 10 else ""
        print(f"fluff     cut off {len(fluffy)} pieces: {', '.join(fluffy[:10])}{more}")
    print(f"total     {total} of {pz.piece_count} pieces -> {pz.pieces_dir}")
    if total != pz.piece_count:
        print(f"warning   expected {pz.piece_count} pieces, found {total}")
    return 0


def print_rim(rim) -> None:
    if rim is None:
        print("cut edge  kept (remove = false in puzzle.toml)")
        return
    source = (
        f"{rim.samples} edges, median deviation {rim.residual:.2f} px"
        if rim.samples
        else "set in puzzle.toml"
    )
    print(f"cut edge  removed, {rim.taper:.1f} px, at most {rim.widest():.1f} px wide ({source})")


def cmd_rim(args: argparse.Namespace) -> int:
    from pazurushi import segment

    pz = puzzle.load(args.puzzle_dir)
    results, rim = segment.measure_rim(pz, segment.SegmentParams())
    print_rim(rim)
    if rim is None:
        return 0
    path = segment.write_rim_preview(pz, results, rim)
    print("values in use; to change one, copy it to puzzle.toml, then run 'segment':")
    print("[rim]")
    print(f"taper_mm = {pz.px_to_mm(rim.taper):.3f}")
    print(f"shift_mm = [{pz.px_to_mm(rim.shift[0]):.3f}, {pz.px_to_mm(rim.shift[1]):.3f}]")
    print(f"parallax = [{rim.parallax[0]:.5f}, {rim.parallax[1]:.5f}]")
    print(f"margin_mm = {pz.px_to_mm(rim.margin):.3f}")
    print(f"preview   {path}")
    return 0


def warn_if_outdated(root: Path, with_sides: bool) -> None:
    """Results of the later steps depend on the contours, so do not let old ones go unnoticed."""
    from pazurushi import segment, sides

    pz = puzzle.load(root)
    reason = segment.outdated(pz)
    if reason:
        print(
            f"warning: {reason}; run 'pazurushi segment' and the later steps again", file=sys.stderr
        )
    pieces, found = pz.pieces_dir / segment.PIECES_FILE, pz.pieces_dir / sides.SIDES_FILE
    if not (with_sides and found.exists() and pieces.exists()):
        return
    if found.stat().st_mtime < pieces.stat().st_mtime:
        print(
            "warning: the sides are older than the pieces; run 'pazurushi sides' and the later "
            "steps again",
            file=sys.stderr,
        )


def cmd_sides(args: argparse.Namespace) -> int:
    from pazurushi import segment, sides

    pz = puzzle.load(args.puzzle_dir)
    pieces = segment.load(pz)
    results, failed = sides.analyze_pieces(pieces, sides.SidesParams())
    sides.save(pz, results, failed)

    found = sides.counts(results)
    expected = sides.expected_counts(pz.rows, pz.cols) if pz.rows else None
    for key in (
        sides.CORNER,
        sides.EDGE,
        sides.INTERIOR,
        sides.INVALID,
        sides.FLAT,
        sides.TAB,
        sides.BLANK,
    ):
        exp = expected.get(key, 0) if expected else None
        mark = "" if exp is None or exp == found[key] else "   <-- mismatch"
        exp_text = "" if exp is None else f" (expected {exp})"
        print(f"{key:<9} {found[key]:5d}{exp_text}{mark}")
    for pid, reason in failed.items():
        print(f"warning   {pid}: {reason}")
    worst = sorted(results, key=lambda r: r.cost, reverse=True)[:3]
    print("worst fit " + ", ".join(f"{r.id} ({r.cost:.2f})" for r in worst))
    if args.debug:
        print(f"debug     {sides.write_contact_sheet(pz, pieces, results)}")
    return 0


def adopt_solution(pz: puzzle.Puzzle, path: Path) -> int:
    """A solution that was checked by eye becomes the ground truth."""
    from pazurushi import assemble, board, groundtruth, margin, segment, sides, solver, twins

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
    print(f"adopted   {len(solution.poses)} pieces, {len(solution.pairs)} seams from {path}")
    if residuals:
        print(
            f"seams     residual median {residuals[len(residuals) // 2]:.2f} mm, "
            f"max {residuals[-1]:.2f} mm"
        )
    if same:
        print(f"twins     {len(same)} plain pieces cannot be told apart from their twins")
    print(f"written   {out}")
    return 0


def without_clear_twins(pz, pieces, all_sides, b, same):
    """Interchangeable pieces (``Solution.interchangeable``) without the pairs that can be told
    apart after all: by the straight border, which has a step with the wrong one, or by their
    outlines, if they only look like twins."""
    from pazurushi import twin_choice, twins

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


def cmd_groundtruth(args: argparse.Namespace) -> int:
    import numpy as np

    from pazurushi import groundtruth, mosaic, segment, sides

    pz = puzzle.load(args.puzzle_dir)
    if args.solution:
        return adopt_solution(pz, args.solution)
    images = args.image or groundtruth.default_images(pz)
    if not images:
        print(f"error: no images in {pz.ground_truth_dir}", file=sys.stderr)
        return 1
    try:
        loaded = [groundtruth.load_image(p, pz.dpi, args.image_dpi) for p in images]
        tiles = [img for img, _ in loaded]
        stitched = mosaic.stitch(tiles)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for path, (_, scale) in zip(images, loaded, strict=True):
        if scale != 1.0:
            print(f"scaled    {path.name} by {scale:.4f} to {pz.dpi:g} dpi")
    if len(tiles) > 1:
        h, w = stitched.image.shape[:2]
        print(f"mosaic    {len(tiles)} tiles -> {w} x {h} px")
        for link in stitched.links:
            print(
                f"link      {images[link.i].name} - {images[link.j].name}: "
                f"{link.inliers} matches, residual {link.rms:.2f} px"
            )
        for warning in stitched.warnings:
            print(f"warning   {warning}")
    assembled = stitched.image
    pieces = segment.load(pz)
    all_sides = sides.load(pz)
    params = groundtruth.GroundTruthParams()
    solution = groundtruth.solve(pz, pieces, all_sides, assembled, params)
    # Saved transforms map pixels of the image files, i.e. include the resampling.
    transforms = [
        m @ np.diag([scale, scale, 1.0])
        for m, (_, scale) in zip(stitched.transforms, loaded, strict=True)
    ]
    path = groundtruth.save(pz, solution, images, transforms)

    scores = [p.score for p in solution.poses.values()]
    worst = min(solution.poses.values(), key=lambda p: p.score)
    print(
        f"located   {len(solution.poses)} pieces, score {min(scores):.3f}-{max(scores):.3f} "
        f"(worst {worst.id})"
    )
    if pz.rows:
        expected = pz.rows * (pz.cols - 1) + pz.cols * (pz.rows - 1)
        print(f"pairs     {len(solution.pairs)} (expected {expected})")
    else:
        print(f"pairs     {len(solution.pairs)}")
    seams = groundtruth.seam_residuals(pieces, all_sides, solution)
    if seams:
        values = sorted(seams.values())
        print(f"seam rms  median {values[len(values) // 2]:.2f} px, max {values[-1]:.2f} px")
    if solution.cells:
        rows = 1 + max(r for r, _ in solution.cells.values())
        cols = 1 + max(c for _, c in solution.cells.values())
        print(f"grid      {rows} x {cols}")
    for warning in solution.warnings:
        print(f"warning   {warning}")
    if args.debug:
        print(f"debug     {groundtruth.write_debug(pz, pieces, all_sides, solution, assembled)}")
        if len(tiles) > 1:
            out = pz.ground_truth_dir / "debug" / "mosaic.png"
            images_mod.write(out, mosaic.draw_tiles(stitched, [t.shape[:2] for t in tiles]))
            print(f"debug     {out}")
    print(f"saved     {path}")
    return 0


def cmd_reference(args: argparse.Namespace) -> int:
    from concurrent.futures import ThreadPoolExecutor

    import cv2
    import numpy as np

    from pazurushi import box, mosaic

    out = args.puzzle_dir / "reference.png"
    paths = sorted(p for p in args.puzzle_dir.glob(args.scans) if p != out)
    if not paths:
        raise puzzle.PuzzleError(f"no scan matches {args.puzzle_dir / args.scans}")
    if out.exists() and not args.force:
        raise puzzle.PuzzleError(f"{out} exists (overwrite it with --force)")
    if out.exists() and images_mod.made_by(out) != "reference":
        raise puzzle.PuzzleError(
            f"{out} was not made by this command, it may be an original: move or rename it first"
        )
    if not 0 < args.scale <= 1:
        raise puzzle.PuzzleError("--scale must be in (0, 1]")

    def read(path: Path):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise puzzle.PuzzleError(f"cannot read {path}")
        if args.scale == 1:
            return image
        return cv2.resize(image, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)

    with ThreadPoolExecutor(4) as pool:
        tiles = list(pool.map(read, paths))
    try:
        result = box.compose(tiles)
    except (box.BoxError, ValueError) as e:
        raise puzzle.PuzzleError(str(e)) from None
    for link in result.stitched.links:
        names = f"{paths[link.i].name} - {paths[link.j].name}"
        print(f"  {names}  {link.inliers} matches, rms {link.rms:.2f} px")
    offsets = result.stitched.offsets
    if offsets is not None and len(offsets):
        print(
            f"offset between overlapping scans: median {np.median(offsets):.2f} px, "
            f"99% below {np.percentile(offsets, 99):.1f} px, max {offsets.max():.1f} px "
            f"({len(offsets)} blocks)"
        )
    h, w = result.image.shape[:2]
    masked = (result.image[..., 3] == 0).mean()
    print(f"reference {w} x {h} px, turned by {result.angle_deg:.2f} deg, {masked:.1%} masked")
    if result.margin_px is not None:
        widths = zip(box.SIDES, result.margin_px, (h, w, h, w), strict=True)
        text = ", ".join(f"{side} {px:.0f} px ({px / full:.1%})" for side, px, full in widths)
        print(f"margin    {text}")
    for warning in result.warnings:
        print(f"warning: {warning}")
    images_mod.write(out, result.image, made_by="reference")
    print(f"wrote {out}")
    if args.debug:
        path = args.puzzle_dir / "work" / "debug" / "reference_scans.jpg"
        outline = mosaic.draw_tiles(result.stitched, [t.shape[:2] for t in tiles])
        images_mod.write(
            path, cv2.resize(outline, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        )
        print(f"wrote {path}")
    return 0


def cmd_match(args: argparse.Namespace) -> int:
    import time

    from pazurushi import geometry, groundtruth, segment, sides, twins

    pz = puzzle.load(args.puzzle_dir)
    pieces = segment.load(pz)
    all_sides = sides.load(pz)
    params = geometry.MatchParams(prefilter=args.prefilter)
    found = twins.find(pieces, all_sides) if pz.matching.twins else twins.Twins()
    twins.save(pz, found)
    if found.of:
        print(f"twins     {len(found.of)} of {len(pieces)} pieces are cut by a repeated pattern")
    start = time.perf_counter()
    curves = geometry.side_curves(*twins.average(pieces, all_sides, found), params)
    matches = geometry.match_all(curves, params, found.classes())
    elapsed = time.perf_counter() - start
    geometry.save(pz, matches, params.keep, found.classes())
    tabs = sum(c.kind == sides.TAB for c in curves)
    print(
        f"matched   {tabs} tabs x {len(curves) - tabs} blanks: {len(matches)} pairs aligned "
        f"in {elapsed:.1f} s"
    )

    truth_map: dict[str, str] = {}
    has_truth = (pz.ground_truth_dir / groundtruth.SOLUTION_FILE).exists()
    if has_truth:
        truth = groundtruth.load(pz).pairs
        for a, i, b, j in truth:
            truth_map[f"{a}/{i}"] = f"{b}/{j}"
            truth_map[f"{b}/{j}"] = f"{a}/{i}"
    for key in args.show or []:
        path = geometry.write_side_report(pz, curves, matches, key, truth_map)
        print(f"debug     {path}")
    if not has_truth:
        return 0
    ev = geometry.evaluate(matches, truth)
    print(f"truth     {ev.pairs} pairs, {ev.sides} sides")
    print_evaluation(ev)
    for k in (5, 10):
        print(f"features  recall@{k} {geometry.feature_recall(curves, truth, k):.1%}")
    print_misranked(ev)
    return 0


def print_evaluation(ev, prefix: str = "", negate: bool = False) -> None:
    """Ranking metrics of a geometry.Evaluation. negate: scores are costs of the form -llr and
    are printed as llr (higher is better)."""
    p = f"{prefix:<10}" if prefix else ""
    missing = sum(r is None for r in ev.ranks.values())
    ranks = sorted(r for r in ev.ranks.values() if r is not None)
    print(
        f"{p}top-1     {ev.top(1):.1%}   top-3 {ev.top(3):.1%}   top-5 {ev.top(5):.1%}   "
        f"top-20 {ev.top(20):.1%}"
    )
    if ranks:
        print(
            f"{p}rank      median {ranks[len(ranks) // 2]}, worst {ranks[-1]}, not found {missing}"
        )
    print(
        f"{p}mutual    {ev.mutual_best}/{ev.pairs} true pairs are mutual best, "
        f"{ev.false_mutual_best} false mutual best"
    )
    if not ev.true_scores:
        return
    if negate:
        t = sorted(-v for v in ev.true_scores)
        f = sorted((-v for v in ev.best_false_scores), reverse=True)
        print(f"{p}llr       true pairs: min {t[0]:.1f}, median {t[len(t) // 2]:.1f}")
        print(
            f"{p}llr       best wrong candidate per side: max {f[0]:.1f}, "
            f"median {f[len(f) // 2]:.1f}"
        )
    else:
        t = sorted(ev.true_scores)
        f = sorted(ev.best_false_scores)
        print(f"{p}score     true pairs: median {t[len(t) // 2]:.2f}, max {t[-1]:.2f}")
        print(
            f"{p}score     best wrong candidate per side: min {f[0]:.2f}, "
            f"median {f[len(f) // 2]:.2f}"
        )


# Longest list of misranked sides.
MISRANKED = 50


def print_misranked(ev, prefix: str = "") -> None:
    p = f"{prefix:<10}" if prefix else ""
    bad = sorted(((r or 999, key) for key, r in ev.ranks.items() if r != 1), reverse=True)
    if bad:
        print(
            f"{p}not top-1 "
            + ", ".join(f"{key} (rank {r if r != 999 else '-'})" for r, key in bad[:MISRANKED])
            + (f", and {len(bad) - MISRANKED} more" if len(bad) > MISRANKED else "")
        )


def print_calibration(
    posterior, correct, prefix: str = "", what: str = "rank-1    posterior per side"
) -> None:
    """Rank-1 posterior per side in bins; with ground truth (correct per side) against the
    actual hit rate."""
    from pazurushi import calibrate

    p = f"{prefix:<10}" if prefix else ""
    parts = []
    for lo, hi, n, pred, actual in calibrate.calibration_table(
        posterior, correct if correct is not None else posterior
    ):
        hit = f" -> {actual:.3f}" if correct is not None else ""
        parts.append(f"[{lo:g}, {hi:g}) {n}: {pred:.3f}{hit}")
    print(f"{p}{what}: " + "; ".join(parts))


def cmd_score(args: argparse.Namespace) -> int:
    import time

    import numpy as np

    from pazurushi import (
        border,
        calibrate,
        color,
        geometry,
        groundtruth,
        loops,
        seam_profile,
        segment,
        sides,
        twins,
    )

    pz = puzzle.load(args.puzzle_dir)
    features = args.features or calibrate.DEFAULT_FEATURES
    if args.model:
        model = calibrate.load_model(args.model)
        if args.features and set(args.features) != set(model.features):
            print(
                f"error: --features {','.join(args.features)} contradicts {args.model} "
                f"(fitted on {','.join(model.features)})",
                file=sys.stderr,
            )
            return 1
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
    print(f"colour    {len(strips)} sides, {len(scores)} pairs in {elapsed:.1f} s")
    if skipped:
        listed = ", ".join(skipped[:10]) + (", ..." if len(skipped) > 10 else "")
        print(f"warning   too little colour overlap, {len(skipped)} pairs dropped: {listed}")

    has_truth = (pz.ground_truth_dir / groundtruth.SOLUTION_FILE).exists()
    truth = groundtruth.load(pz).pairs if has_truth else []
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
    if args.model:
        # model.json always belongs to scores.json: solve recalibrates with its features.
        calibrate.save_model(model_path, model)
        print(f"model     {args.model} ({model.positives} {model.labels} positives)")
    elif args.truth:
        if not has_truth:
            print("error: --truth needs ground truth", file=sys.stderr)
            return 1
        model = calibrate.fit(x, y, features, args.reg)
        calibrate.save_model(model_path, model)
        print(
            f"model     fitted on {model.positives} true / {model.negatives} wrong pairs "
            f"-> {model_path}"
        )
    else:
        result = calibrate.self_calibrate(
            x, tabs, blanks, features, args.reg, args.margin, truth=y if has_truth else None
        )
        model = result.model
        for n, r in enumerate(result.rounds):
            precision = f", precision {r.precision:.1%}" if has_truth else ""
            print(
                f"pseudo    round {n} ({r.kind}): {r.positives} positives, {r.negatives} "
                f"negatives{precision}"
            )
        if not result.loops:
            print("pseudo    too few loop labels, model from clear pairs")
        if not result.converged:
            print("warning   pseudo-labels still changing after the last round")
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
                args.reg,
                loop_params=loop_params,
            )
        if learned is not None:
            model = learned.model
            x = np.column_stack([x, learned.rating])
            for s, v in zip(scores, learned.rating, strict=True):
                s.profile = float(v)
            counts = " -> ".join(str(n) for n in learned.seams)
            print(f"learned   profile of the seams from {counts} certain ones")
        calibrate.save_model(model_path, model)
        print(f"model     self-calibrated -> {model_path}")
    weights = ", ".join(f"{f} {w:.2f}" for f, w in zip(model.features, model.weights, strict=True))
    print(f"model     weights (standardized log inputs): {weights}, bias {model.bias:.2f}")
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
            print(
                f"border    {int(known.sum())} pairs of border pieces compared, median step "
                f"{step:.3f} mm at {int(sure.sum())} certain seams"
            )
    for s, v, e, p in zip(scores, llr, beliefs.evidence, beliefs.probability, strict=True):
        s.llr, s.loops, s.probability = float(v), float(e), float(p)
    calibrate.save_scores(pz, scores, model)
    _, posterior, best = calibrate.rank1_posteriors(llr, tabs, blanks)
    print_calibration(posterior, y[best] if has_truth else None, "model")
    if pz.matching.loops:
        sure = beliefs.probability > calibrate.LearnParams.sure
        right = f", {int(y[sure].sum())} of them right" if has_truth else ""
        count = int((index.kinds == sides.TAB).sum())
        print(f"loops     {int(sure.sum())} of {count} seams certain{right}")

    if args.show:
        by_pair = {(m.tab, m.blank): m for m in matches}
        per_side = geometry.ranked(sorted(scores, key=lambda s: s.score))
        for key in args.show:
            path = color.write_seam_report(
                pz, strips, by_pair, per_side.get(key, []), key, params, truth_map.get(key)
            )
            print(f"debug     {path}")
    if not has_truth:
        return 0

    print(f"truth     {len(truth)} pairs; {model.labels} model:")
    ev = geometry.evaluate(sorted(scores, key=lambda s: s.score), truth)
    print_evaluation(ev, "model", negate=True)
    print_misranked(ev, "model")
    if pz.matching.loops:
        with_loops = [calibrate.PairScore(**{**vars(s), "llr": s.llr + s.loops}) for s in scores]
        ev = geometry.evaluate(sorted(with_loops, key=lambda s: s.score), truth)
        print_evaluation(ev, "loops", negate=True)
        print_misranked(ev, "loops")
    if model.labels != "truth" or args.model:
        reference = calibrate.fit(x, y, model.features, args.reg)
        _, posterior, best = calibrate.rank1_posteriors(reference.llr(x), tabs, blanks)
        weights = ", ".join(f"{w:.2f}" for w in reference.weights)
        print(
            f"truth     model fitted on ground truth: weights {weights}, bias {reference.bias:.2f}"
        )
        print_calibration(posterior, y[best], "truth")

    # Out-of-fold scores (one fold per tab side), so that the evaluation is not optimistic.
    print(f"truth     {len(truth)} pairs; cross-validated (leave one tab side out):")
    groups = np.array([s.tab for s in scores])
    variants = {"geometry": ("geo",), "colour": ("mgc",)}
    if features not in variants.values():
        variants["combined" if len(features) > 1 else features[0]] = features
    for name, feats in variants.items():
        xv = np.array([s.values(feats) for s in scores])
        llr = calibrate.cross_validated_llr(xv, y, groups, feats, args.reg)
        ranked_scores = sorted(
            (
                calibrate.PairScore(**{**vars(s), "llr": float(v)})
                for s, v in zip(scores, llr, strict=True)
            ),
            key=lambda s: s.score,
        )
        ev = geometry.evaluate(ranked_scores, truth)
        print_evaluation(ev, name, negate=True)
        print_misranked(ev, name)
    return 0


def cmd_locate(args: argparse.Namespace) -> int:
    import time

    import numpy as np

    from pazurushi import board, groundtruth, margin, reference, sides

    pz = puzzle.load(args.puzzle_dir)
    if pz.reference is None:
        print("error: no reference image in puzzle.toml", file=sys.stderr)
        return 1
    loaded = reference.read_image(pz.reference)
    if loaded is None:
        print(f"error: cannot read {pz.reference}", file=sys.stderr)
        return 1
    image, visible = loaded
    start = time.perf_counter()
    try:
        all_sides = sides.load(pz)
        plain = margin.find(pz, all_sides)
        if plain:
            print(f"margin    {len(plain)} pieces in the plain margin are not searched")
        loc = reference.locate(pz, all_sides, image, visible=visible, plain=plain)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    elapsed = time.perf_counter() - start
    placements = list(loc.placements.values())
    confident = sum(p.confident for p in placements)
    print(
        f"located   {len(placements)} pieces in {elapsed:.1f} s: {confident} by features, "
        f"{len(placements) - confident} by correlation"
    )
    if visible is not None:
        print(f"masked    {(visible == 0).mean():.1%} of the reference")
    if loc.unlocated:
        print(f"unlocated {len(loc.unlocated)} without a clear cell: {', '.join(loc.unlocated)}")
    if loc.fits:
        print(f"cells     {len(loc.fits.row)} pieces compared with every cell")
    print(f"scale     {loc.scale:.4f} (reference px per scan px)")
    if not pz.rows:
        print_derived_grid(loc.frame, board.possible_frames(pz, all_sides)[1:], all_sides)
    g = loc.grid
    print(
        f"grid      cell {g.width:.1f} x {g.height:.1f} px, angle {g.angle_deg:.2f} deg, "
        f"origin from border pieces: columns {g.from_border[0]}, rows {g.from_border[1]}"
    )
    for warning in loc.warnings:
        print(f"warning   {warning}")
    path = reference.save(pz, loc)

    wrong: set[str] = set()
    if (pz.ground_truth_dir / groundtruth.SOLUTION_FILE).exists():
        ev = reference.evaluate(loc, groundtruth.load(pz))
        print(
            f"truth     cell {ev.cell}/{ev.pieces} ({ev.cell / ev.pieces:.1%}), "
            f"within 1 cell {ev.near}/{ev.pieces}, rotation {ev.rotation}/{ev.pieces}"
        )
        print(f"truth     by features: cell {ev.confident_cell}/{ev.confident}")
        wrong_ids = {w[0] for w in ev.wrong}
        rated = [p for p in placements if p.reliability is not None]
        if rated:
            conf = np.array([p.reliability for p in rated])
            right = np.array([p.id not in wrong_ids for p in rated], float)
            print_calibration(conf, right, "truth", "probability by correlation")
        if ev.wrong:
            listed = ", ".join(f"{pid} {got} != {exp} ({m})" for pid, got, exp, m in ev.wrong)
            print(f"wrong     {listed}")
        wrong = {w[0] for w in ev.wrong}
    if args.debug:
        print(f"debug     {reference.write_debug(pz, loc, image, wrong)}")
    print(f"saved     {path}")
    return 0


def straightness(pz, pieces, all_sides, b, seams):
    """``border.evidence`` for seams, learned from those of a board; nothing if switched off."""
    from pazurushi import border

    if not pz.matching.border:
        return {}
    return border.evidence(pieces, all_sides, seams, b.pairs())


def shapes_of_unusual(pieces, all_sides, b, exchanges):
    """The supposed twins at an unusual distance, and the costs of their seams by shape."""
    from pazurushi import twin_choice

    unusual = twin_choice.unusual(exchanges)
    seams = twin_choice.seams_needed(b, unusual)
    pairs = b.pairs()
    # A sample of the board is enough for the usual residual.
    usual = pairs[:: max(1, len(pairs) // 500)]
    return unusual, twin_choice.shape_costs(pieces, all_sides, seams, usual)


def settle_misplaced(pz, all_sides, result, params):
    """The solution with badly fitting pieces exchanged if outlines and colours both allow it."""
    from pazurushi import segment, solver, twin_choice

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
    print(
        f"misplaced {len(exchanges)} exchanges of badly fitting pieces compared, "
        f"{len(new)} pieces exchanged"
    )
    return solver.exchanged(result, new, params)


def settle_twins(pz, all_sides, result, params):
    """The solution with twins exchanged where that is clearly better."""
    from pazurushi import margin, segment, solver, twin_choice, twins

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
    print(
        f"twins     {count} pairs compared, {len(new)} pieces exchanged; {len(unusual)} pairs of "
        f"similar shape, {len(by_shape)} pieces exchanged"
    )
    return solver.exchanged(result, new, params)


def print_derived_grid(frame, others, all_sides) -> None:
    border_pieces = sum(ps.flats > 0 for ps in all_sides)
    listed = ", ".join(f"{f.rows} x {f.cols}" for f in others[:3]) or "none"
    print(
        f"grid      {frame.rows} x {frame.cols} from {border_pieces} border pieces "
        f"(other: {listed}); set rows and cols in puzzle.toml if this is wrong"
    )


def cmd_solve(args: argparse.Namespace) -> int:
    import time

    import numpy as np

    from pazurushi import (
        assemble,
        board,
        calibrate,
        geometry,
        groundtruth,
        islands,
        margin,
        reference,
        segment,
        sides,
        solver,
    )

    pz = puzzle.load(args.puzzle_dir)
    all_sides = sides.load(pz)
    scores = calibrate.load_scores(pz)
    labels = calibrate.load_model(pz.work_dir / calibrate.MODEL_FILE).labels
    frames = board.possible_frames(pz, all_sides)
    frame = frames[0]
    if not pz.rows:
        # The same grid as in ``locate``, which knows from the picture whether it stands or lies.
        if not args.no_reference and reference.stored_shape(pz) == (frame.cols, frame.rows):
            frame = board.Frame(frame.cols, frame.rows, pz.border)
        print_derived_grid(frame, frames[1:], all_sides)
    rows, cols = frame.rows, frame.cols
    try:
        prior = None if args.no_reference else reference.load_prior(pz, frame)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if prior is not None:
        print(
            f"reference {len(prior.located)}/{len(all_sides)} pieces located "
            f"({pz.work_dir / reference.REFERENCE_FILE})"
        )
    b = board.Board.create(frame, all_sides, scores, prior=prior)
    missing = sum(b.missing.values())
    if missing:
        kinds = {2: "corner", 1: "border", 0: "interior"}
        parts = ", ".join(f"{n} {kinds.get(f, f)}" for f, n in sorted(b.missing.items()) if n)
        print(f"missing   {missing} of {rows * cols} pieces ({parts})")
    params = solver.SolverParams(lookahead=args.method != "greedy")
    if not pz.solve.blocks:
        params = replace(params, block_tries=0)
    start = time.perf_counter()
    plain = frozenset() if prior is None else margin.find(pz, all_sides)
    built = None
    if pz.solve.islands and not args.no_islands:
        # A sample of the certain seams shows how closely neighbours usually fit.
        sure = [(s.tab, s.blank) for s in scores if s.probability > calibrate.LearnParams.sure]
        closeness = None
        if sure:
            sample = sure[:: max(1, len(sure) // 500)]
            closeness = geometry.Closeness(segment.load(pz), all_sides, sample)
        built = islands.build(b, scores, closeness=closeness)
    if built is not None:
        print(
            f"islands   {len(built.cores)} from closed loops ({sum(built.cores)} pieces), "
            f"{len(built.joined)} after joining, largest {max(built.joined, default=0)}; "
            f"{len(built.placements)}/{len(all_sides)} pieces on the grid "
            f"({time.perf_counter() - start:.1f} s)"
        )
        if built.shift != (0, 0):
            print(f"shift     {built.shift} (rows, columns) from the reference, by the border")
    if built is not None and len(built.placements) >= pz.solve.min_share * len(all_sides):
        around = replace(params, lookahead=args.method == "lookahead")
        result = solver.solve_from(b, built.placements, built.shift, around)
        result = replace(result, margin=plain)
    elif plain:
        model = calibrate.load_model(pz.work_dir / calibrate.MODEL_FILE)

        def report(core, ranked) -> None:
            print(
                f"core      {len(core.steps)}/{len(all_sides) - len(plain)} motif pieces placed, "
                f"{len(plain)} pieces in the plain margin ({time.perf_counter() - start:.1f} s)"
            )
            tried = "; ".join(f"{shift}: llr {llr:.0f}" for llr, shift in ranked[:3])
            print(f"shift     {len(ranked)} positions of the core tried, best {tried}")

        refit = calibrate.Recalibrator(scores, model.features, model.reg, solver.REFIT_MIN_SEAMS)
        result = solver.solve_in_stages(b, plain, params, refit, report)
        if result.shift_lead is not None:
            print(f"shift     {result.shift} chosen, llr lead {result.shift_lead:.0f}")
        if solver.MAX_SHIFT in map(abs, result.shift):
            print(
                "warning   the core lies at the end of the tried range, it may belong further out"
            )
    else:
        result = solver.solve(b, params)
    if pz.solve.blocks:
        blocks = "; ".join(
            f"{m.pieces} pieces from {m.start} to {m.end}, llr {m.gain:+.1f}" for m in result.moved
        )
        print(f"blocks    {len(result.moved)} moved{': ' if blocks else ''}{blocks}")
    if pz.solve.twins:
        result = settle_misplaced(pz, all_sides, result, params)
        result = settle_twins(pz, all_sides, result, params)
    elapsed = time.perf_counter() - start
    solver.save(pz, result, labels)
    conf = np.array([s.confidence for s in result.steps if not np.isnan(s.confidence)])
    confident = int((conf >= args.threshold).sum())
    print(
        f"solved    {len(result.board.cells)}/{rows * cols} cells ({result.method}, {labels} LLR) "
        f"in {elapsed:.1f} s, total llr {result.board.total_llr():.1f}; "
        f"{confident}/{len(conf)} placements with confidence >= {args.threshold:g}"
    )
    if result.unfilled:
        left = len(result.board.free_pieces())
        reason = f"no piece fits, {left} pieces left over" if left else "missing pieces"
        cells = ", ".join(str(c) for c in result.unfilled[:10])
        print(f"empty     {len(result.unfilled)} cells ({reason}): {cells}")
    print(f"written   {pz.work_dir / solver.SOLUTION_FILE}")

    wrong = None
    if (pz.ground_truth_dir / groundtruth.SOLUTION_FILE).exists():
        solution = groundtruth.load(pz)
        truth = board.truth_board(b, solution)
        ev = solver.evaluate(result, truth, solution.interchangeable)
        wrong = ev.wrong_cells
        print(
            f"truth     seams {ev.true_seams}/{ev.seams} correct ({ev.truth_seams} true seams), "
            f"cells {ev.cells}/{ev.pieces} right (up to turning), first error at step "
            f"{ev.first_error if ev.first_error is not None else '-'}"
        )
        sure = ev.confidence >= args.threshold
        if sure.any():
            print(
                f"truth     confident placements: {int(ev.correct[sure].sum())}/{int(sure.sum())} "
                f"correct; others {int(ev.correct[~sure].sum())}/{int((~sure).sum())}"
            )
        print_calibration(ev.confidence, ev.correct, "truth", "confidence per placement")
        if args.simulate_user:
            start = time.perf_counter()
            recalibrate = None
            if not args.no_recalibrate:
                model = calibrate.load_model(pz.work_dir / calibrate.MODEL_FILE)
                recalibrate = calibrate.Recalibrator(scores, model.features, model.reg)
            a = solver.assist(b, truth, params, args.threshold, recalibrate, 5)
            elapsed = time.perf_counter() - start
            print(
                f"assist    simulated user: {a.rejections} rejected suggestions, {a.manual} cells "
                f"placed by hand, {a.confident_wrong}/{a.confident} confident suggestions wrong "
                f"({elapsed:.1f} s, {a.recalibrations} recalibrations)"
            )
            print_calibration(
                a.confidence,
                (a.rejected_before == 0).astype(float),
                "assist",
                "confidence -> right at first try",
            )
    elif args.simulate_user:
        print("error: --simulate-user needs ground truth", file=sys.stderr)
        return 1
    if args.debug:
        path = pz.work_dir / "debug" / "solution.png"
        pieces = segment.load(pz)
        seams = assemble.solution_seams(result.board, pieces, all_sides)
        assembly = assemble.align_to_board(assemble.assemble(seams), result.board, all_sides)
        res = np.array([pz.px_to_mm(v) for v in assembly.residuals.values()])
        print(
            f"assembled {len(assembly.poses)} pieces from {len(seams)} seams; residual per seam "
            f"median {np.median(res):.2f} mm, max {res.max():.2f} mm"
        )
        images_mod.write(path, solver.render(pz, result, assembly, pieces, all_sides, wrong))
        print(f"debug     {path}")
    return 0


def cmd_gui(args: argparse.Namespace) -> int:
    from importlib.util import find_spec

    if find_spec("PySide6") is None:
        print("error: PySide6 is not installed (uv sync --extra gui)", file=sys.stderr)
        return 1
    from pazurushi import gui

    return gui.run(puzzle.load(args.puzzle_dir), not args.no_reference)


def feature_list(text: str) -> tuple[str, ...]:
    from pazurushi import calibrate

    try:
        return calibrate.parse_features(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pazurushi", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init", help="create puzzle.toml from the images in a directory")
    p.add_argument("puzzle_dir", type=Path)
    p.add_argument("--dpi", type=float, help="scan resolution (default: from image metadata)")
    p.add_argument("--force", action="store_true", help="overwrite an existing puzzle.toml")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("info", help="validate a puzzle directory and show a summary")
    p.add_argument("puzzle_dir", type=Path)
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("reference", help="stitch scans of the box lid into reference.png")
    p.add_argument("puzzle_dir", type=Path, help="needs no puzzle.toml yet")
    p.add_argument(
        "--scans", default="reference-*.png", metavar="GLOB", help="scans (default: %(default)s)"
    )
    p.add_argument(
        "--scale", type=float, default=0.75, help="resize the scans first (default: %(default)s)"
    )
    p.add_argument("--force", action="store_true", help="overwrite an existing reference.png")
    p.add_argument("--debug", action="store_true", help="write work/debug/reference_scans.jpg")
    p.set_defaults(func=cmd_reference)

    p = sub.add_parser("segment", help="find pieces in the scans")
    p.add_argument("puzzle_dir", type=Path)
    p.add_argument(
        "--threshold",
        type=float,
        help="absolute foreground threshold (default: local background + 10)",
    )
    p.add_argument("--debug", action="store_true", help="write overlay images to pieces/debug/")
    p.set_defaults(func=cmd_segment)

    p = sub.add_parser("rim", help="measure the visible cut edges and preview their removal")
    p.add_argument("puzzle_dir", type=Path)
    p.set_defaults(func=cmd_rim)

    p = sub.add_parser("sides", help="find corners and classify piece sides")
    p.add_argument("puzzle_dir", type=Path)
    p.add_argument("--debug", action="store_true", help="write pieces/debug/sides.png")
    p.set_defaults(func=cmd_sides, uses_pieces=True)

    p = sub.add_parser("groundtruth", help="locate pieces in the assembled puzzle")
    p.add_argument("puzzle_dir", type=Path)
    p.add_argument(
        "--image",
        type=Path,
        action="append",
        help="scan of the assembled puzzle, repeat for overlapping tiles "
        "(default: all images directly in ground_truth/)",
    )
    p.add_argument(
        "--image-dpi",
        type=float,
        help="resolution of the assembled scans, resampled to the puzzle's dpi "
        "(default: from image metadata)",
    )
    p.add_argument(
        "--solution",
        type=Path,
        metavar="FILE",
        help="take over a solution written by 'solve' and checked by eye instead of scans",
    )
    p.add_argument("--debug", action="store_true", help="write ground_truth/debug/solution.png")
    p.set_defaults(func=cmd_groundtruth, uses_pieces=True)

    p = sub.add_parser("match", help="geometric side matching, evaluated if ground truth exists")
    p.add_argument("puzzle_dir", type=Path)
    p.add_argument(
        "--prefilter", type=int, default=0, help="only match the k nearest blanks in feature space"
    )
    p.add_argument(
        "--show", action="append", metavar="SIDE", help="write candidates of a side, e.g. 1-04/0"
    )
    p.set_defaults(func=cmd_match, uses_pieces=True)

    p = sub.add_parser("score", help="colour features and calibrated pair scores")
    p.add_argument("puzzle_dir", type=Path)
    p.add_argument(
        "--model", type=Path, help="calibration model (default: self-calibrate on this puzzle)"
    )
    p.add_argument(
        "--truth",
        action="store_true",
        help="fit the model on ground truth (default: self-calibrate)",
    )
    p.add_argument(
        "--features",
        type=feature_list,
        metavar="LIST",
        help="comma-separated features: geo, mgc, diff (default: geo,mgc or those of --model)",
    )
    p.add_argument("--reg", type=float, default=1.0, help="L2 regularization of the model fit")
    p.add_argument(
        "--margin",
        type=float,
        default=1.0,
        help="self-calibration: LLR lead over the second best candidate for a pseudo-label",
    )
    p.add_argument(
        "--show", action="append", metavar="SIDE", help="write seam strips of a side, e.g. 1-04/0"
    )
    p.set_defaults(func=cmd_score, uses_pieces=True)

    p = sub.add_parser("locate", help="locate pieces in the reference image")
    p.add_argument("puzzle_dir", type=Path)
    p.add_argument("--debug", action="store_true", help="write work/debug/reference.png")
    p.set_defaults(func=cmd_locate, uses_pieces=True)

    p = sub.add_parser("solve", help="assemble the puzzle from the pair scores")
    p.add_argument("puzzle_dir", type=Path)
    p.add_argument(
        "--threshold", type=float, default=0.99, help="confidence of a 'confident' placement"
    )
    p.add_argument(
        "--method",
        choices=("auto", "lookahead", "greedy"),
        default="auto",
        help="solver variant; auto: greedy around islands, where the gaps have many neighbours, "
        "otherwise with lookahead, which is slower",
    )
    p.add_argument(
        "--simulate-user",
        action="store_true",
        help="also run the assisted mode against a user simulated from the ground truth",
    )
    p.add_argument(
        "--no-recalibrate",
        action="store_true",
        help="assisted mode: keep the LLR instead of refitting them on confirmed seams",
    )
    p.add_argument(
        "--no-reference",
        action="store_true",
        help="ignore work/reference.json (the placement prior from the reference image)",
    )
    p.add_argument(
        "--no-islands", action="store_true", help="start from the reference or a corner instead"
    )
    p.add_argument("--debug", action="store_true", help="write work/debug/solution.png")
    p.set_defaults(func=cmd_solve, uses_pieces=True)

    p = sub.add_parser("gui", help="build the puzzle with the solution as a guide")
    p.add_argument("puzzle_dir", type=Path)
    p.add_argument(
        "--no-reference",
        action="store_true",
        help="ignore work/reference.json, as for a solution made with solve --no-reference",
    )
    p.set_defaults(func=cmd_gui, uses_pieces=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if getattr(args, "uses_pieces", False):
            warn_if_outdated(args.puzzle_dir, with_sides=args.func is not cmd_sides)
        return args.func(args)
    except puzzle.PuzzleError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
