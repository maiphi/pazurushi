"""Command line interface: ``pazurushi <command> <puzzle-dir>``."""

import argparse
import glob
import math
import sys
from collections.abc import Callable
from pathlib import Path

from pazurushi import images as images_mod
from pazurushi import puzzle

REFERENCE_STEM = "reference"
# Embedded dpi may be stored with rounding error (e.g. PNG stores pixels per metre).
DPI_TOLERANCE = 0.5


def shortened(names: list[str], limit: int = 10) -> str:
    return ", ".join(names[:limit]) + (", ..." if len(names) > limit else "")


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
        formats = ", ".join(sorted(s.lstrip(".").upper() for s in puzzle.IMAGE_SUFFIXES))
        print(f"error: no scan images ({formats}) found in {root}", file=sys.stderr)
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
        scans=[glob.escape(p.relative_to(root).as_posix()) for p in scans],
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
    from pazurushi import extraction, segment

    pz = puzzle.load(args.puzzle_dir)
    params = segment.SegmentParams(threshold=args.threshold)
    done = extraction.segment_scans(pz, params)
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
    if done.numbers is not None and (done.numbers.new or done.numbers.gone):
        new, gone = done.numbers.new, done.numbers.gone
        kept = total - len(new)
        text = f"numbers   {kept} pieces keep their numbers"
        for what, pids in (("new", new), ("not found any more", gone)):
            if pids:
                text += f"; {what}: {shortened(pids)}"
        print(text)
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
    from pazurushi import extraction, segment

    pz = puzzle.load(args.puzzle_dir)
    results, rim = extraction.measure_rim(pz, segment.SegmentParams())
    print_rim(rim)
    if rim is None:
        return 0
    path = extraction.write_rim_preview(pz, results, rim)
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
    from pazurushi import segment, sides, store

    pz = puzzle.load(root)
    reason = segment.outdated(pz)
    if reason:
        print(
            f"warning: {reason}; run 'pazurushi segment' and the later steps again", file=sys.stderr
        )
    pieces, found = pz.pieces_dir / segment.PIECES_FILE, pz.pieces_dir / sides.SIDES_FILE
    if not (with_sides and found.exists() and pieces.exists()):
        return
    if store.INPUTS in store.read_json(found, "sides"):
        return  # checked when they are loaded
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
    expected = sides.expected_counts(pz.rows, pz.cols, pz.border) if pz.rows else None
    for key in (
        sides.CORNER,
        sides.EDGE,
        sides.INTERIOR,
        sides.INVALID,
        sides.FLAT,
        sides.TAB,
        sides.BLANK,
        *([sides.JOINED] if len(pz.border) < 4 else []),
    ):
        # None: not known.
        exp = expected.get(key, 0 if key == sides.INVALID else None) if expected else None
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


def cmd_groundtruth(args: argparse.Namespace) -> int:
    import numpy as np

    from pazurushi import groundtruth, mosaic, pipeline, segment, sides

    pz = puzzle.load(args.puzzle_dir)
    if args.solution:
        pipeline.adopt_solution(pz, args.solution, print)
        return 0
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
    try:
        paths = sorted(p for p in args.puzzle_dir.glob(args.scans) if p != out)
    except (NotImplementedError, ValueError):
        raise puzzle.PuzzleError(
            f"--scans '{args.scans}' must be a path relative to {args.puzzle_dir}"
        ) from None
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
    params = geometry.MatchParams()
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

    check_side_names(args.show, all_sides)
    known = groundtruth.for_evaluation(pz, all_sides, print)
    has_truth = known is not None
    truth_map = known.partners() if has_truth else {}
    for key in args.show or []:
        path = geometry.write_side_report(pz, curves, matches, key, truth_map)
        print(f"debug     {path}")
    if not has_truth:
        return 0
    ev = geometry.evaluate(matches, known.pairs)
    print(f"truth     {ev.pairs} pairs, {ev.sides} sides")
    print_evaluation(ev)
    print_misranked(ev)
    return 0


def check_side_names(names: list[str] | None, all_sides) -> None:
    """Whether the sides of ``--show`` exist and have a partner."""
    kinds = {f"{ps.id}/{n}": s.kind for ps in all_sides for n, s in enumerate(ps.sides)}
    for name in names or []:
        if name not in kinds:
            example = next(iter(kinds), "1-04/0")
            raise puzzle.PuzzleError(f"--show: there is no side {name!r} (for example {example})")
        if kinds[name] == "flat":
            raise puzzle.PuzzleError(f"--show: {name} is a straight side, it has no partner")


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
    import numpy as np

    from pazurushi import calibrate, color, geometry, pipeline, sides

    pz = puzzle.load(args.puzzle_dir)
    if args.show:
        check_side_names(args.show, sides.load(pz))
    options = pipeline.ScoreOptions(args.features, args.truth, args.reg, args.margin)
    done = pipeline.score(pz, options, print)
    scores, model, features = done.scores, done.model, done.features
    truth, y = done.truth, done.is_true
    has_truth = truth is not None
    tabs = [s.tab for s in scores]
    blanks = [s.blank for s in scores]
    _, posterior, best = calibrate.rank1_posteriors(done.llr, tabs, blanks)
    print_calibration(posterior, y[best] if has_truth else None, "model")
    if pz.matching.loops:
        sure = done.beliefs.probability > calibrate.LearnParams.sure
        right = f", {int(y[sure].sum())} of them right" if has_truth else ""
        count = int((done.kinds == sides.TAB).sum())
        print(f"loops     {int(sure.sum())} of {count} seams certain{right}")

    if args.show:
        by_pair = {(m.tab, m.blank): m for m in done.matches}
        per_side = geometry.ranked(sorted(scores, key=lambda s: s.score))
        for key in args.show:
            path = color.write_seam_report(
                pz,
                done.strips,
                by_pair,
                per_side.get(key, []),
                key,
                done.colour,
                done.partner.get(key),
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
    if model.labels != "truth":
        reference = calibrate.fit(done.x, y, model.features, args.reg)
        _, posterior, best = calibrate.rank1_posteriors(reference.llr(done.x), tabs, blanks)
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

    from pazurushi import board, groundtruth, margin, pipeline, reference, sides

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
    except reference.LocateError as e:
        # Otherwise 'solve' would go on with the places in an earlier picture.
        reference.discard(pz)
        raise puzzle.PuzzleError(f"{e}; 'solve' will do without the reference image") from None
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
        print(f"unlocated {len(loc.unlocated)} without a clear cell: {shortened(loc.unlocated)}")
    if loc.fits:
        print(f"cells     {len(loc.fits.row)} pieces compared with every cell")
    print(f"scale     {loc.scale:.4f} (reference px per scan px)")
    if not pz.rows:
        others = board.possible_frames(pz, all_sides)[1:]
        print(pipeline.describe_derived_grid(loc.frame, others, all_sides))
    g = loc.grid
    print(
        f"grid      cell {g.width:.1f} x {g.height:.1f} px, angle {g.angle_deg:.2f} deg, "
        f"origin from border pieces: columns {g.from_border[0]}, rows {g.from_border[1]}"
    )
    for warning in loc.warnings:
        print(f"warning   {warning}")
    path = reference.save(pz, loc)

    wrong: set[str] = set()
    known = groundtruth.for_evaluation(pz, all_sides, print)
    if known is not None:
        ev = reference.evaluate(loc, known)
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


def cmd_solve(args: argparse.Namespace) -> int:
    import time

    import numpy as np

    from pazurushi import assemble, calibrate, groundtruth, pipeline, segment, sides, solver

    pz = puzzle.load(args.puzzle_dir)
    if args.simulate_user and groundtruth.for_evaluation(pz, sides.load(pz), print) is None:
        raise puzzle.PuzzleError("--simulate-user needs ground truth")
    options = pipeline.SolveOptions(not args.no_reference, not args.no_islands, args.method)
    done = pipeline.solve(pz, options, print)
    result, b = done.result, done.board
    conf = np.array([s.confidence for s in result.steps if not np.isnan(s.confidence)])
    confident = int((conf >= args.threshold).sum())
    print(
        f"solved    {len(result.board.cells)}/{b.frame.rows * b.frame.cols} cells "
        f"({result.method}, {done.model.labels} LLR) "
        f"in {done.elapsed:.1f} s, total llr {result.board.total_llr():.1f}; "
        f"{confident}/{len(conf)} placements with confidence >= {args.threshold:g}"
    )
    if result.unfilled:
        left = len(result.board.free_pieces())
        reason = f"no piece fits, {left} pieces left over" if left else "missing pieces"
        cells = ", ".join(str(c) for c in result.unfilled[:10])
        print(f"empty     {len(result.unfilled)} cells ({reason}): {cells}")
    print(f"written   {pz.work_dir / solver.SOLUTION_FILE}")

    wrong = None
    solution = groundtruth.for_evaluation(pz, done.sides, print)
    if solution is not None:
        truth = groundtruth.truth_board(b, solution)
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
                model = done.model
                recalibrate = calibrate.Recalibrator(done.scores, model.features, model.reg)
            a = solver.assist(b, truth, done.params, args.threshold, recalibrate, 5)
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
    if args.debug:
        path = pz.work_dir / "debug" / "solution.png"
        pieces = segment.load(pz)
        seams = assemble.solution_seams(result.board, pieces, done.sides)
        assembly = assemble.align_to_board(assemble.assemble(seams), result.board, done.sides)
        res = np.array([pz.px_to_mm(v) for v in assembly.residuals.values()])
        print(
            f"assembled {len(assembly.poses)} pieces from {len(seams)} seams; residual per seam "
            f"median {np.median(res):.2f} mm, max {res.max():.2f} mm"
        )
        images_mod.write(path, solver.render(pz, result, assembly, pieces, done.sides, wrong))
        print(f"debug     {path}")
    return 0


def cmd_gui(args: argparse.Namespace) -> int:
    from importlib.util import find_spec

    if find_spec("PySide6") is None:
        print(
            "error: PySide6 is not installed: run 'uv sync --extra gui' in the source "
            "directory, or install 'pazurushi[gui]'",
            file=sys.stderr,
        )
        return 1
    from pazurushi import gui

    return gui.run(puzzle.load(args.puzzle_dir), not args.no_reference)


def number(
    above: float = -math.inf, below: float = math.inf, least: float = -math.inf
) -> Callable[[str], float]:
    """Argument type for a finite number in a range."""

    def parse(text: str) -> float:
        value = float(text)
        if not (above < value < below and value >= least):
            limits = [
                f"above {above:g}" if math.isfinite(above) else "",
                f"below {below:g}" if math.isfinite(below) else "",
                f"at least {least:g}" if math.isfinite(least) else "",
            ]
            wanted = " and ".join(limit for limit in limits if limit)
            raise argparse.ArgumentTypeError(f"{text} is invalid, it must be {wanted}")
        return value

    parse.__name__ = "number"  # for the message about text that is none
    return parse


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
    p.add_argument(
        "--dpi", type=number(above=0), help="scan resolution (default: from image metadata)"
    )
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
        type=number(above=0, below=255),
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
        type=number(above=0),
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
        "--show", action="append", metavar="SIDE", help="write candidates of a side, e.g. 1-04/0"
    )
    p.set_defaults(func=cmd_match, uses_pieces=True)

    p = sub.add_parser("score", help="colour features and calibrated pair scores")
    p.add_argument("puzzle_dir", type=Path)
    p.add_argument(
        "--truth",
        action="store_true",
        help="fit the model on ground truth (default: self-calibrate)",
    )
    p.add_argument(
        "--features",
        type=feature_list,
        default="geo,mgc",
        metavar="LIST",
        help="comma-separated features: geo, mgc, diff (default: %(default)s)",
    )
    p.add_argument(
        "--reg", type=number(least=0), default=1.0, help="L2 regularization of the model fit"
    )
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
