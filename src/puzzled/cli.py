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
