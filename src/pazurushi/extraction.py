"""From the scans to the pieces, the work of ``segment``.

All scans are segmented, the visible cut edges are measured on all of them together and removed
(``rim``, ``print_edge``), the better kind of outline is chosen (``edge_choice``), and pieces that
were found before keep their numbers.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from pazurushi import edge_choice, fluff, print_edge, workers
from pazurushi import images as images_mod
from pazurushi import rim as rim_mod
from pazurushi.puzzle import Puzzle, PuzzleError, Scan
from pazurushi.segment import (
    Piece,
    ScanResult,
    SegmentParams,
    max_channel,
    read_scan,
    remove_fluff,
    remove_rims,
    segment_scan,
    stored_numbers,
    typical_size,
    with_contour,
)


@dataclass(frozen=True)
class Numbers:
    """What became of the numbers of an earlier run."""

    new: list[str]  # pieces that were not there before
    gone: list[str]  # numbers without a piece now


@dataclass(frozen=True)
class Segmentation:
    scans: list[ScanResult]
    rim: rim_mod.Rim | None = None  # None: the cut edges were kept
    # Kind of the outlines ("cut" or "print"), and why if both were compared.
    edge: str = "cut"
    choice: edge_choice.Choice | None = None
    # Compared with the pieces there were before.
    numbers: Numbers | None = None


def segment_scans(puzzle: Puzzle, params: SegmentParams) -> Segmentation:
    """Segment all scans and remove the visible cut edges, unless switched off for the puzzle.
    Pieces that were found before keep their numbers."""
    done = _segment_scans(puzzle, params)
    scans, numbers = keep_numbers(puzzle, done.scans)
    return replace(done, scans=scans, numbers=numbers)


def _segment_scans(puzzle: Puzzle, params: SegmentParams) -> Segmentation:
    results, rim = measure_rim(puzzle, params)
    if rim is None:
        return Segmentation(results)
    edge = puzzle.rim.edge
    found = {}
    if edge != edge_choice.PRINT:
        found[edge_choice.CUT] = workers.in_workers(_rim_job, results, _job_state, (rim,), 4)
    if edge != edge_choice.CUT:
        found[edge_choice.PRINT] = find_print_edges(puzzle, results, rim)
    if edge != "auto":
        return Segmentation(found[edge], rim, edge)
    cut, print_ = ([p for r in found[k] for p in r.pieces] for k in ("cut", "print"))
    choice = edge_choice.choose(cut, print_)
    return Segmentation(found[choice.edge], rim, choice.edge, choice)


def find_print_edges(
    puzzle: Puzzle, results: list[ScanResult], rim: rim_mod.Rim
) -> list[ScanResult]:
    """Replace the outlines by the edges of the printed surface."""
    params = print_edge.PrintEdgeParams()
    scans = {scan.tray: scan for scan in puzzle.scans}
    jobs = [(scans[result.tray], result) for result in results]
    counted = workers.in_workers(_count_job, jobs, _job_state, (rim, puzzle.dpi, params), 2)
    colours = print_edge.ColourModel(sum(counts for counts, _ in counted))
    jobs = [(scan, r, edges) for (scan, r), (_, edges) in zip(jobs, counted, strict=True)]

    # The usual depth from every tenth piece, then all pieces.
    state = (rim, puzzle.dpi, params, colours, puzzle.rim.remove_fluff, 0.0)
    sample = [(scan, replace(r, pieces=r.pieces[::10]), edges[::10]) for scan, r, edges in jobs]
    found = workers.in_workers(_print_edge_job, sample, _job_state, state, 2)
    depths = np.concatenate([depth for _, depth in found])
    state = (*state[:-1], float(np.median(depths)) if len(depths) else 0.0)
    return [r for r, _ in workers.in_workers(_print_edge_job, jobs, _job_state, state, 2)]


def _count_job(state: tuple, job: tuple[Scan, ScanResult]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Colours around the pieces of a scan, and where the rim model expects their print to end."""
    rim, dpi, params = state
    scan, result = job
    img = read_scan(scan)
    outlines = [piece.contour + piece.bbox[:2] for piece in result.pieces]
    edges = [rim_mod.correct(outline, replace(rim, margin=0.0))[1] for outline in outlines]
    counts = np.zeros((3, np.prod(print_edge.BINS)))
    for outline, edge in zip(outlines, edges, strict=True):
        counts += print_edge.count_colours(img, outline, edge, dpi, params)
    return counts, edges


def _print_edge_job(
    state: tuple, job: tuple[Scan, ScanResult, list[np.ndarray]]
) -> tuple[ScanResult, np.ndarray]:
    rim, dpi, params, colours, without_fluff, usual_depth = state
    scan, result, edges = job
    img = read_scan(scan)
    size = typical_size(result.pieces)
    pieces, depths, fluffy = [], [np.zeros(0)], list(result.fluffy)
    for piece, edge in zip(result.pieces, edges, strict=True):
        contour, depth = print_edge.find(img, edge, colours, dpi, params, usual_depth)
        if without_fluff:
            # Some lumps stand out only now that the rim around them is gone.
            contour, parts = fluff.remove(contour, size)
            if parts and piece.id not in fluffy:
                fluffy.append(piece.id)
        pieces.append(with_contour(piece, contour, print_edge.inset(contour, rim.margin)))
        depths.append(depth)
    return replace(result, pieces=pieces, fluffy=fluffy), np.concatenate(depths)


def measure_rim(
    puzzle: Puzzle, params: SegmentParams
) -> tuple[list[ScanResult], rim_mod.Rim | None]:
    """Segment all scans and measure the cut edges, without removing them."""
    rim_params = rim_mod.RimParams()
    parts = workers.in_workers(
        _segment_job,
        list(puzzle.scans),
        _job_state,
        (params, rim_params, puzzle.dpi, not puzzle.rim.remove_fluff),
        4,
    )
    results = [result for result, _, _ in parts]
    if not puzzle.rim.remove:
        return results, None
    warnings = [warning for result in results for warning in result.warnings]
    if not any(result.pieces for result in results):
        raise PuzzleError(
            "no pieces found in the scans: the background has to be darker than the pieces"
            + "".join(f"; {warning}" for warning in warnings[:3])
        )
    size = tuple(int(n) for n in np.max([size for _, _, size in parts], axis=0))
    edges = [edge for _, found, _ in parts for edge in found]
    try:
        return results, rim_mod.fit(edges, size, puzzle.dpi, puzzle.rim, rim_params)
    except rim_mod.RimError as e:
        raise PuzzleError(
            f"cannot measure the visible cut edges of the pieces: {e}. In the table [rim] of "
            "puzzle.toml, set taper_mm, shift_mm and parallax (for example those of a larger "
            "puzzle from the same scanner), or remove = false to keep the cut edges"
            + "".join(f"; {warning}" for warning in warnings[:3])
        ) from None


def _job_state(*args) -> tuple:
    return args


def _segment_job(state: tuple, scan: Scan) -> tuple[ScanResult, list[tuple], tuple[int, int]]:
    params, rim_params, dpi, keep_fluff = state
    img = read_scan(scan)
    result = segment_scan(img, scan.tray, params)
    if not keep_fluff:
        result = remove_fluff(result)
    v = max_channel(img).astype(np.float32)
    edges = [
        edge
        for piece in result.pieces
        for edge in rim_mod.measure_edges(v, piece.contour + piece.bbox[:2], dpi, rim_params)
    ]
    return result, edges, (v.shape[1], v.shape[0])


def _rim_job(state: tuple, result: ScanResult) -> ScanResult:
    return remove_rims(result, *state)


# --- numbers ---------------------------------------------------------------------------------

# Largest move of the centroid and largest change of the area of a piece that is still the same,
# relative to its size and area.
SAME_PLACE = 0.15
SAME_AREA = 0.2


def keep_numbers(
    puzzle: Puzzle, results: list[ScanResult]
) -> tuple[list[ScanResult], Numbers | None]:
    """Give the pieces the numbers they had in an earlier run. Sessions and ground truth refer to
    the numbers, but the reading order changes if a piece is missed or a border moves a little."""
    scans, stored = stored_numbers(puzzle)
    if not stored:
        return results, None
    out, new = [], []
    for result in results:
        before = scans.get(result.tray)
        old = [e for e in stored if e["tray"] == result.tray]
        if before and before != result.fingerprint:
            old = []  # another picture: the same place means nothing
        if not old:
            out.append(result)
            new += [p.id for p in result.pieces]
            continue
        same = _same_pieces(result.pieces, old)
        free = max(e["index"] for e in old)
        width = len(old[0]["id"]) - len(result.tray) - 1
        renamed, pieces = {}, []
        for i, piece in enumerate(result.pieces):
            if i in same:
                pid, index = old[same[i]]["id"], old[same[i]]["index"]
            else:
                free += 1
                pid, index = f"{result.tray}-{free:0{width}d}", free
                new.append(pid)
            renamed[piece.id] = pid
            pieces.append(replace(piece, id=pid, index=index))
        pieces.sort(key=lambda p: p.index)
        out.append(replace(result, pieces=pieces, fluffy=[renamed[p] for p in result.fluffy]))
    now = {p.id for result in out for p in result.pieces}
    return out, Numbers(new, sorted(e["id"] for e in stored if e["id"] not in now))


def _same_pieces(pieces: list[Piece], old: list[dict]) -> dict[int, int]:
    """Index of the old entry per piece at the same place."""
    if not pieces:
        return {}
    at = np.array([p.centroid for p in pieces])
    distance, nearest = cKDTree([e["centroid"] for e in old]).query(at)
    _, back = cKDTree(at).query([e["centroid"] for e in old])
    return {
        i: int(k)
        for i, (piece, d, k) in enumerate(zip(pieces, distance, nearest, strict=True))
        if back[k] == i
        and d < SAME_PLACE * np.sqrt(piece.area_px)
        and abs(piece.area_px / old[k]["area_px"] - 1) < SAME_AREA
    }


# --- preview ---------------------------------------------------------------------------------


def write_rim_preview(puzzle: Puzzle, results: list[ScanResult], rim: rim_mod.Rim) -> Path:
    """Pieces from nine places on the scans: contours (left) and what the crops will show."""
    pieces = [(result, piece) for result in results for piece in result.pieces]
    half = round(np.percentile([max(piece.bbox[2:]) for _, piece in pieces], 90) / 2)
    zoom = max(1, round(300 / half))
    centroids = np.array([piece.centroid for _, piece in pieces])
    rows = []
    for fy in (0.05, 1.0, 1.95):
        row = []
        for fx in (0.05, 1.0, 1.95):
            place = np.array(rim.middle) * (fx, fy)
            result, piece = pieces[int(np.argmin(np.linalg.norm(centroids - place, axis=1)))]
            piece = remove_rims(replace(result, pieces=[piece]), rim).pieces[0]
            img = read_scan(next(s for s in puzzle.scans if s.tray == piece.tray))
            corner = np.round(piece.centroid).astype(int) - half
            padded = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_CONSTANT)
            x, y = corner + half
            view = padded[y : y + 2 * half, x : x + 2 * half]
            view = cv2.resize(view, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
            offset = np.array(piece.bbox[:2]) - corner

            def polygon(outline: np.ndarray, offset: np.ndarray = offset) -> np.ndarray:
                return np.round(((outline + offset + 0.5) * zoom - 0.5) * 16).astype(np.int32)

            crop = np.full_like(view, (200, 0, 200))
            mask = np.zeros(view.shape[:2], np.uint8)
            cv2.fillPoly(mask, [polygon(piece.motif)], 1, shift=4)
            crop[mask > 0] = view[mask > 0]
            lines = view.copy()
            for outline, color in ((piece.contour, (0, 255, 0)), (piece.motif, (255, 0, 255))):
                cv2.polylines(lines, [polygon(outline)], True, color, 1, cv2.LINE_AA, 4)
            cv2.putText(lines, piece.id, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,) * 3, 2)
            row.append(np.hstack([lines, crop]))
        rows.append(np.hstack(row))
    path = puzzle.work_dir / "debug" / "rim.png"
    images_mod.write(path, np.vstack(rows))
    return path
