"""Command line interface: ``puzzled <command> <puzzle-dir>``."""

import argparse
import sys
from pathlib import Path

from puzzled import puzzle
from puzzled.images import image_info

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
        embedded = image_info(scans[0]).dpi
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
        info = image_info(scan.path)
        w_mm, h_mm = pz.px_to_mm(info.width), pz.px_to_mm(info.height)
        print(
            f"scan      {scan.tray:<8} {info.width} x {info.height} px "
            f"({w_mm:.0f} x {h_mm:.0f} mm) {info.mode}  {scan.path.name}"
        )
        if info.dpi and abs(info.dpi[0] - pz.dpi) > DPI_TOLERANCE:
            print(f"warning   {scan.path.name}: embedded dpi {info.dpi[0]:.1f} != {pz.dpi:g}")
    if pz.reference:
        info = image_info(pz.reference)
        print(f"reference {info.width} x {info.height} px {info.mode}  {pz.reference.name}")
    else:
        print("reference (none)")
    return 0


def cmd_segment(args: argparse.Namespace) -> int:
    # Imported here so that light commands do not pay for loading OpenCV.
    from puzzled import segment

    pz = puzzle.load(args.puzzle_dir)
    params = segment.SegmentParams(threshold=args.threshold)
    images = {}
    results = []
    for scan in pz.scans:
        img = segment.read_scan(scan)
        images[scan.tray] = img
        results.append(segment.segment_scan(img, scan.tray, params))
    segment.save(pz, results, images)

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
    print(f"total     {total} of {pz.piece_count} pieces -> {pz.pieces_dir}")
    if total != pz.piece_count:
        print(f"warning   expected {pz.piece_count} pieces, found {total}")
    return 0


def cmd_sides(args: argparse.Namespace) -> int:
    from puzzled import segment, sides

    pz = puzzle.load(args.puzzle_dir)
    pieces = segment.load(pz)
    params = sides.SidesParams()
    results = []
    failed = {}
    for piece in pieces:
        try:
            results.append(sides.analyze_piece(piece, params))
        except sides.SidesError as e:
            failed[piece.id] = str(e)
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


def cmd_groundtruth(args: argparse.Namespace) -> int:
    from puzzled import groundtruth, segment, sides

    pz = puzzle.load(args.puzzle_dir)
    image = args.image or pz.ground_truth_dir / groundtruth.DEFAULT_IMAGE
    assembled = cv2_imread(image)
    pieces = segment.load(pz)
    all_sides = sides.load(pz)
    params = groundtruth.GroundTruthParams()
    solution = groundtruth.solve(pz, pieces, all_sides, assembled, params)
    path = groundtruth.save(pz, solution, image.resolve())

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
    print(f"saved     {path}")
    return 0


def cmd_match(args: argparse.Namespace) -> int:
    import time

    from puzzled import geometry, groundtruth, segment, sides

    pz = puzzle.load(args.puzzle_dir)
    pieces = segment.load(pz)
    all_sides = sides.load(pz)
    params = geometry.MatchParams(prefilter=args.prefilter)
    start = time.perf_counter()
    curves = geometry.side_curves(pieces, all_sides, params)
    matches = geometry.match_all(curves, params)
    elapsed = time.perf_counter() - start
    geometry.save(pz, matches, params.keep)
    tabs = sum(c.kind == sides.TAB for c in curves)
    print(
        f"matched   {tabs} tabs x {len(curves) - tabs} blanks: {len(matches)} compatible pairs "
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
    missing = sum(r is None for r in ev.ranks.values())
    ranks = sorted(r for r in ev.ranks.values() if r is not None)
    print(f"truth     {ev.pairs} pairs, {ev.sides} sides")
    print(
        f"top-1     {ev.top(1):.1%}   top-3 {ev.top(3):.1%}   top-5 {ev.top(5):.1%}   "
        f"top-20 {ev.top(20):.1%}"
    )
    if ranks:
        print(f"rank      median {ranks[len(ranks) // 2]}, worst {ranks[-1]}, not found {missing}")
    print(
        f"mutual    {ev.mutual_best}/{ev.pairs} true pairs are mutual best, "
        f"{ev.false_mutual_best} false mutual best"
    )
    if ev.true_scores:
        t = sorted(ev.true_scores)
        f = sorted(ev.best_false_scores)
        print(f"score     true pairs: median {t[len(t) // 2]:.2f}, max {t[-1]:.2f}")
        print(
            f"score     best wrong candidate per side: min {f[0]:.2f}, median {f[len(f) // 2]:.2f}"
        )
    for k in (5, 10):
        print(f"features  recall@{k} {geometry.feature_recall(curves, truth, k):.1%}")
    bad = sorted(((r or 999, key) for key, r in ev.ranks.items() if r != 1), reverse=True)
    if bad:
        print("not top-1 " + ", ".join(f"{key} (rank {r if r != 999 else '-'})" for r, key in bad))
    return 0


def cv2_imread(path: Path):
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise puzzle.PuzzleError(f"cannot read image {path}")
    return img


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="puzzled", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init", help="create puzzle.toml from the images in a directory")
    p.add_argument("puzzle_dir", type=Path)
    p.add_argument("--dpi", type=float, help="scan resolution (default: from image metadata)")
    p.add_argument("--force", action="store_true", help="overwrite an existing puzzle.toml")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("info", help="validate a puzzle directory and show a summary")
    p.add_argument("puzzle_dir", type=Path)
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("segment", help="find pieces in the scans (phase 1)")
    p.add_argument("puzzle_dir", type=Path)
    p.add_argument(
        "--threshold", type=float, help="absolute foreground threshold (default: background + 20)"
    )
    p.add_argument("--debug", action="store_true", help="write overlay images to pieces/debug/")
    p.set_defaults(func=cmd_segment)

    p = sub.add_parser("sides", help="find corners and classify piece sides (phase 2)")
    p.add_argument("puzzle_dir", type=Path)
    p.add_argument("--debug", action="store_true", help="write pieces/debug/sides.png")
    p.set_defaults(func=cmd_sides)

    p = sub.add_parser("groundtruth", help="locate pieces in the assembled puzzle (phase 3)")
    p.add_argument("puzzle_dir", type=Path)
    p.add_argument(
        "--image", type=Path, help="assembled scan (default: ground_truth/assembled.png)"
    )
    p.add_argument("--debug", action="store_true", help="write ground_truth/debug/solution.png")
    p.set_defaults(func=cmd_groundtruth)

    p = sub.add_parser("match", help="geometric side matching, evaluated if ground truth exists")
    p.add_argument("puzzle_dir", type=Path)
    p.add_argument(
        "--prefilter", type=int, default=0, help="only match the k nearest blanks in feature space"
    )
    p.add_argument(
        "--show", action="append", metavar="SIDE", help="write candidates of a side, e.g. 1-04/0"
    )
    p.set_defaults(func=cmd_match)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except puzzle.PuzzleError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
