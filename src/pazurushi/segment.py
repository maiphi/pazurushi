"""Segment scans into individual pieces.

Pieces lie on a dark background. Per scan:

1. Foreground mask from the brightest colour channel (dark motif areas are mostly not black in all
   channels) with a threshold relative to the local background: the scanner's illumination varies
   smoothly across the bed by more than the contrast of the darkest motif areas. Close to bright
   motif the threshold is higher, because white areas cast a faint halo onto the background.
2. Connected components; holes are filled, dust is dropped, pieces that touch each other in a
   narrow bridge are separated, pieces cut off by the scan border are dropped and reported,
   components with suspicious area are reported.
3. Sub-pixel contour per piece: marching squares at half the local edge height, i.e. halfway
   between the background level and the piece's intensity just inside the edge. A fixed level
   would shift the contour depending on local contrast (bright motif vs. dark motif at the edge).
   The search is restricted to a narrow band around the binary outline so that motif features
   inside the piece and neighbouring pieces cannot affect it.

The visible cut edges are removed afterwards (``extraction``). The stored contour is then the cut
contour, and the alpha channel of the crops covers the motif only.

Contours are stored in pixel coordinates of the piece's crop (x right, y down), closed implicitly
(first point not repeated), oriented so that the shoelace area in these coordinates is positive.
"""

import contextlib
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from skimage import measure
from skimage.segmentation import watershed

from pazurushi import fluff, store
from pazurushi import images as images_mod
from pazurushi import rim as rim_mod
from pazurushi.puzzle import Puzzle, PuzzleError, RimSettings, Scan

PIECES_FILE = "pieces.json"
CONTOURS_FILE = "contours.npz"
DEBUG_DIR = "debug"
FORMAT_VERSION = 1


@dataclass(frozen=True)
class SegmentParams:
    # Threshold = local background + offset, on the max-channel image.
    threshold_offset: float = 10.0
    # Absolute threshold on a uniform background; overrides the automatic one when set.
    threshold: float | None = None
    # The threshold is at least this fraction of the brightest motif within halo_px. Dark motif
    # next to white reaches down to about 0.1, halos of the scanner up to about 0.05.
    halo_ratio: float = 0.06
    halo_px: int = 30
    # A piece at the scan border is kept if at most this length (px) of its outline is cut off.
    # For a tab bulb this means that less than one pixel is missing.
    max_border_cut_px: float = 12.0
    # The background model is fitted to pixels at most this far above the background peak.
    background_range: float = 20.0
    # Gaussian sigma (px) applied before thresholding and contour extraction.
    blur_sigma: float = 0.8
    # Components smaller than this fraction of the median component area are dust.
    min_area_ratio: float = 0.2
    # Components larger than this multiple of the median area are probably merged pieces.
    max_area_ratio: float = 1.5
    # Pieces touching in a bridge up to twice this width (px) are separated; tab necks are wider.
    max_bridge_px: int = 10
    # Width (px) of the band around the binary outline in which the sub-pixel contour is searched.
    band_px: int = 2
    # Gaussian sigma (px) for estimating the piece intensity just inside the edge.
    inner_sigma: float = 3.0
    # Margin (px) around the piece's bounding box in the stored crop.
    crop_margin: int = 4


@dataclass
class Piece:
    id: str
    tray: str
    index: int
    # Crop rectangle in scan pixel coordinates: x, y, width, height.
    bbox: tuple[int, int, int, int]
    # Centroid in scan pixel coordinates.
    centroid: tuple[float, float]
    area_px: float
    contour: np.ndarray = field(repr=False)  # (N, 2) float64, crop coordinates (x, y)
    # Outline of the motif if the cut edges were removed, crop coordinates. Not stored.
    motif: np.ndarray | None = field(default=None, repr=False)


@dataclass
class ScanResult:
    tray: str
    background: float
    threshold: float
    pieces: list[Piece]
    warnings: list[str]
    # Pieces from which fluff was cut off.
    fluffy: list[str] = field(default_factory=list)
    # Of the pixels of the scan.
    fingerprint: str = ""


def remove_rims(result: ScanResult, rim: rim_mod.Rim) -> ScanResult:
    """Replace the outlines by the cut contours and add the outlines of the motif."""
    pieces = []
    for piece in result.pieces:
        origin = np.array(piece.bbox[:2])
        pieces.append(with_contour(piece, *rim_mod.correct(piece.contour + origin, rim)))
    return replace(result, pieces=pieces)


def typical_size(pieces: list[Piece]) -> float:
    return float(np.sqrt(np.median([piece.area_px for piece in pieces]))) if pieces else 0.0


def remove_fluff(result: ScanResult) -> ScanResult:
    """Cut fibres and flakes off the outlines."""
    size = typical_size(result.pieces)
    pieces, fluffy = [], []
    for piece in result.pieces:
        contour, parts = fluff.remove(piece.contour, size)
        if parts:
            fluffy.append(piece.id)
            origin = np.array(piece.bbox[:2])
            piece = replace(with_contour(piece, contour + origin, contour), motif=piece.motif)
        pieces.append(piece)
    return replace(result, pieces=pieces, fluffy=fluffy)


def with_contour(piece: Piece, contour: np.ndarray, motif: np.ndarray) -> Piece:
    """The piece with another contour and motif outline, both in scan coordinates."""
    origin = np.array(piece.bbox[:2])
    centroid = _centroid(contour)
    return replace(
        piece,
        contour=contour - origin,
        motif=motif - origin,
        centroid=(float(centroid[0]), float(centroid[1])),
        area_px=_signed_area(contour),
    )


def max_channel(img: np.ndarray) -> np.ndarray:
    return img.max(axis=2) if img.ndim == 3 else img


def background_level(v: np.ndarray) -> float:
    """Most frequent intensity; the background covers most of a scan."""
    return float(np.argmax(np.bincount(v.ravel(), minlength=256)))


def background_map(v: np.ndarray, level: float, value_range: float) -> np.ndarray:
    """Smooth background brightness: cubic polynomial fitted to the background pixels."""
    h, w = v.shape
    step = max(1, min(h, w) // 300)
    y, x = np.mgrid[0:h:step, 0:w:step]
    z = cv2.blur(v, (3, 3))[::step, ::step].astype(np.float64)

    def basis(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.stack([x**i * y**j for i in range(4) for j in range(4 - i)], axis=-1)

    x, y = 2 * x / w - 1, 2 * y / h - 1
    used = np.abs(z - level) < value_range
    coef = np.zeros(10)
    coef[0] = level
    if used.sum() < 100:
        return np.full(v.shape, level, np.float32)
    # Trim dark motif areas and the pieces' glow, which lie above the background.
    for _ in range(10):
        coef = np.linalg.lstsq(basis(x[used], y[used]), z[used], rcond=None)[0]
        residual = z - basis(x, y) @ coef
        spread = 1.4826 * float(np.median(np.abs(residual[used])))
        used = np.abs(residual) < max(3 * spread, 1.0)
        if used.sum() < 100:
            return np.full(v.shape, level, np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    return (basis(2 * xx / w - 1, 2 * yy / h - 1) @ coef).astype(np.float32)


def _typical_area(areas: np.ndarray) -> float:
    """Median area of the components of piece size; any number of dust specks does not matter."""
    ordered = np.sort(areas)
    # Half of the total area lies in components of at least this size.
    large = ordered[np.searchsorted(np.cumsum(ordered), ordered.sum() / 2)]
    return float(np.median(ordered[ordered > 0.2 * large]))


def split_touching(mask: np.ndarray, min_area: float, max_bridge_px: int) -> list[np.ndarray]:
    """Separate pieces that touch in a narrow bridge; returns [mask] if there is none.

    The mask is eroded until it falls apart into several parts of piece size. Growing these parts
    back inside the mask puts the cut across the bridge.
    """
    padded = np.pad(mask, 1)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
    for radius in range(1, max_bridge_px + 1):
        n, labels, stats, _ = cv2.connectedComponentsWithStats((distance > radius).astype(np.uint8))
        # Tabs and corners lose area by the erosion, hence only half the minimum here.
        cores = [k for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] >= min_area / 2]
        if len(cores) < 2:
            continue
        markers = np.zeros(padded.shape, np.int32)
        for i, k in enumerate(cores, start=1):
            markers[labels == k] = i
        grown = watershed(-distance, markers, mask=padded.astype(bool))[1:-1, 1:-1]
        return [
            part
            for i in range(1, len(cores) + 1)
            for part in split_touching((grown == i).astype(np.uint8), min_area, max_bridge_px)
        ]
    return [mask]


def segment_scan(img: np.ndarray, tray: str, params: SegmentParams) -> ScanResult:
    """Segment one scan (BGR or grey, uint8) into pieces, ordered in reading order."""
    v = max_channel(img)
    background = background_level(v)
    if params.threshold is None:
        offset = params.threshold_offset
        local = background_map(v, background, params.background_range)
    else:
        offset = params.threshold - background
        local = np.full(v.shape, background, np.float32)
    threshold = background + offset
    # Brightness above the local background.
    smooth = cv2.GaussianBlur(v.astype(np.float32) - local, (0, 0), params.blur_sigma)

    binary = (smooth > np.maximum(offset, _halo_level(smooth, params))).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # Fill holes: draw every external outline filled.
    outlines, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(binary)
    cv2.drawContours(filled, outlines, -1, 1, thickness=cv2.FILLED)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(filled, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    warnings: list[str] = []
    if n <= 1:
        return ScanResult(tray, background, threshold, [], [f"tray {tray}: no pieces found"])

    median_area = _typical_area(areas)
    h, w = v.shape
    for label in range(1, n):
        x, y, bw, bh, area = stats[label]
        if area <= params.max_area_ratio * median_area:
            continue
        window = np.s_[y : y + bh, x : x + bw]
        mask = (labels[window] == label).astype(np.uint8)
        parts = split_touching(mask, 0.5 * median_area, params.max_bridge_px)
        for part in parts[1:]:
            labels[window][part > 0] = labels.max() + 1
        if len(parts) > 1:
            warnings.append(
                f"tray {tray}: separated {len(parts)} touching pieces at "
                f"({x + bw / 2:.0f}, {y + bh / 2:.0f})"
            )
    boxes = _label_boxes(labels)

    candidates = []
    for label, (x, y, bw, bh, area) in boxes.items():
        if area < params.min_area_ratio * median_area:
            continue
        cx, cy = x + bw / 2, y + bh / 2
        if (x == 0 or y == 0 or x + bw == w or y + bh == h) and _is_cut_off(
            smooth, labels, label, offset, params
        ):
            warnings.append(f"tray {tray}: piece at ({cx:.0f}, {cy:.0f}) touches the scan border")
            continue
        if area > params.max_area_ratio * median_area:
            warnings.append(
                f"tray {tray}: component at ({cx:.0f}, {cy:.0f}) has {area / median_area:.1f}x "
                "the median area (merged pieces?)"
            )
        candidates.append(label)

    order = _reading_order([boxes[label] for label in candidates])
    width = max(2, len(str(len(candidates))))
    pieces = []
    for index, k in enumerate(order, start=1):
        label = candidates[k]
        x, y, bw, bh, _ = boxes[label]
        m = params.crop_margin
        x0, y0 = max(x - m, 0), max(y - m, 0)
        x1, y1 = min(x + bw + m, w), min(y + bh + m, h)
        window = labels[y0:y1, x0:x1]
        mask = (window == label).astype(np.uint8)
        # Other pieces must not attract the contour, in particular across a cut bridge.
        crop = np.where((window == 0) | (window == label), smooth[y0:y1, x0:x1], 0.0)
        contour = _subpixel_contour(crop, mask, offset, params)
        area = _signed_area(contour)
        centroid = _centroid(contour) + (x0, y0)
        pieces.append(
            Piece(
                id=f"{tray}-{index:0{width}d}",
                tray=tray,
                index=index,
                bbox=(int(x0), int(y0), int(x1 - x0), int(y1 - y0)),
                centroid=(float(centroid[0]), float(centroid[1])),
                area_px=area,
                contour=contour,
            )
        )
    fingerprint = hashlib.blake2b(np.ascontiguousarray(img), digest_size=16).hexdigest()
    return ScanResult(tray, background, threshold, pieces, warnings, fingerprint=fingerprint)


def _halo_level(smooth: np.ndarray, params: SegmentParams) -> np.ndarray:
    """Brightness up to which a pixel may be the halo of bright motif nearby."""
    size = 2 * params.halo_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    # Blurred first, so that single bright dust specks do not count.
    return params.halo_ratio * cv2.dilate(cv2.GaussianBlur(smooth, (0, 0), 2.0), kernel)


def _is_cut_off(
    smooth: np.ndarray, labels: np.ndarray, label: int, offset: float, params: SegmentParams
) -> bool:
    """Whether a relevant part of a component at the scan border is outside the scan.

    The blur alone makes the mask of a piece touch the border from one or two pixels away.
    """
    contour = _subpixel_contour(smooth, (labels == label).astype(np.uint8), offset, params)
    h, w = smooth.shape
    outside = (contour <= 0) | (contour >= (w - 1, h - 1))
    # The cut runs along x at the top and bottom border and along y at the left and right one.
    cuts = [contour[outside[:, 1 - axis], axis] for axis in (0, 1)]
    return any(c.size > 0 and np.ptp(c) > params.max_border_cut_px for c in cuts)


def _label_boxes(labels: np.ndarray) -> dict[int, tuple[int, int, int, int, int]]:
    """Bounding box x, y, width, height and pixel count per label."""
    counts = np.bincount(labels.ravel())
    return {
        label: (cols.start, rows.start, cols.stop - cols.start, rows.stop - rows.start, area)
        for label, window in enumerate(ndimage.find_objects(labels), start=1)
        if window is not None
        for rows, cols, area in [(*window, int(counts[label]))]
    }


def _reading_order(stats: list[tuple[int, int, int, int, int]]) -> list[int]:
    """Indices sorted into rows (top to bottom), then left to right within a row.

    A new row starts when a piece's vertical centre lies below the current row's top edge plus
    half the median piece height.
    """
    if not stats:
        return []
    centers = [(s[0] + s[2] / 2, s[1] + s[3] / 2) for s in stats]
    half_height = float(np.median([s[3] for s in stats])) / 2
    by_y = sorted(range(len(stats)), key=lambda i: centers[i][1])
    rows: list[list[int]] = []
    row_start = None
    for i in by_y:
        if row_start is None or centers[i][1] > row_start + half_height:
            rows.append([])
            row_start = centers[i][1]
        rows[-1].append(i)
    return [i for row in rows for i in sorted(row, key=lambda i: centers[i][0])]


def _subpixel_contour(
    smooth: np.ndarray,
    mask: np.ndarray,
    min_contrast: float,
    params: SegmentParams,
) -> np.ndarray:
    level = _edge_level(smooth, mask, min_contrast, params)
    # Pad so that the contour is always closed.
    level = np.pad(level, 1, constant_values=0.0)
    contours = measure.find_contours(level, 0.5)
    rc = max(contours, key=len)
    xy = rc[:, ::-1] - 1.0  # (row, col) -> (x, y), undo padding
    if np.allclose(xy[0], xy[-1]):
        xy = xy[:-1]
    if _signed_area(xy) < 0:
        xy = xy[::-1]
    return np.ascontiguousarray(xy)


def _edge_level(
    smooth: np.ndarray, mask: np.ndarray, min_contrast: float, params: SegmentParams
) -> np.ndarray:
    """Brightness relative to the piece's intensity near the edge, 0/1 outside/inside the band."""
    b = params.band_px
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * b + 1, 2 * b + 1))
    inner = cv2.erode(mask, kernel).astype(np.float32)
    outer = ~cv2.dilate(mask, kernel).astype(bool)

    # Piece intensity near the edge: normalized convolution of the interior, extended outwards.
    weight = cv2.GaussianBlur(inner, (0, 0), params.inner_sigma)
    inner_sum = cv2.GaussianBlur(smooth * inner, (0, 0), params.inner_sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        foreground = np.where(weight > 1e-3, inner_sum / weight, min_contrast)
    level = smooth / np.maximum(foreground, min_contrast)
    level[inner.astype(bool)] = 1.0
    level[outer] = 0.0
    return level


def _signed_area(xy: np.ndarray) -> float:
    x, y = xy[:, 0], xy[:, 1]
    return float(0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _centroid(xy: np.ndarray) -> np.ndarray:
    """Area centroid of the polygon."""
    x, y = xy[:, 0], xy[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cross = x * yn - xn * y
    return np.array([((x + xn) * cross).sum(), ((y + yn) * cross).sum()]) / (3 * cross.sum())


# --- numbers ---------------------------------------------------------------------------------


def stored_numbers(puzzle: Puzzle) -> tuple[dict[str, str], list[dict]]:
    """Fingerprints of the scans, and all pieces that have a number, also those that are gone."""
    with contextlib.suppress(PuzzleError):
        doc = store.read_json(puzzle.pieces_dir / PIECES_FILE, "segment")
        scans = {tray: scan.get("fingerprint", "") for tray, scan in doc["scans"].items()}
        by_id = {entry["id"]: entry for entry in [*doc.get("gone", []), *doc["pieces"]]}
        return scans, list(by_id.values())
    return {}, []


def scan_fingerprints(puzzle: Puzzle) -> dict[str, str]:
    """Fingerprints of the scans that the stored pieces are from."""
    return stored_numbers(puzzle)[0]


# --- persistence -----------------------------------------------------------------------------


def save(
    puzzle: Puzzle,
    results: list[ScanResult],
    images: dict[str, np.ndarray],
    rim: rim_mod.Rim | None = None,
    edge: str = "cut",
) -> None:
    """Write piece crops, contours and metadata to the puzzle's pieces directory.

    Files of an earlier run are removed first so that no stale pieces remain. The directory may
    also contain the scans themselves or other pictures: only crops listed in the metadata are
    deleted or replaced, and only if they still look like them.
    """
    out = puzzle.pieces_dir
    originals = {scan.path.resolve() for scan in puzzle.scans}
    if puzzle.reference is not None:
        originals.add(puzzle.reference.resolve())
    meta = []
    contours = {}
    for result in results:
        for piece in result.pieces:
            contours[piece.id] = piece.contour
            entry = asdict(piece)
            del entry["contour"], entry["motif"]
            meta.append(entry)
    crops = {out / f"{entry['id']}.png" for entry in meta}
    debug = (out / DEBUG_DIR).resolve()
    for path in originals:
        if debug in path.parents or path in {crop.resolve() for crop in crops}:
            raise PuzzleError(f"image {path} is in the way of the output, move or rename it")

    old = {"pieces": [], "scans": {}}
    if (out / PIECES_FILE).exists():
        # If it cannot be read, no crop counts as an own one.
        with contextlib.suppress(PuzzleError):
            old = store.read_json(out / PIECES_FILE, "segment")
    own = {
        path
        for entry in old["pieces"]
        if _is_crop(path := out / f"{entry['id']}.png", entry) and path.resolve() not in originals
    }
    foreign = sorted(path for path in crops - own if path.exists() or path.is_symlink())
    if foreign:
        raise PuzzleError(
            f"{foreign[0]} was not made by 'segment', it may be an original: move or rename it "
            f"first ({len(foreign)} such files)"
        )

    out.mkdir(parents=True, exist_ok=True)
    # If this run is interrupted, the next one still knows which crops are its own.
    unfinished = {**old, "unfinished": True, "pieces": [*old["pieces"], *meta]}
    store.write_json(out / PIECES_FILE, unfinished)
    for path in own:
        path.unlink(missing_ok=True)
    (out / CONTOURS_FILE).unlink(missing_ok=True)
    for name in [*old["scans"], "sides"]:
        (out / DEBUG_DIR / f"{name}.png").unlink(missing_ok=True)

    with ThreadPoolExecutor() as pool:
        jobs = [(images[result.tray], piece) for result in results for piece in result.pieces]
        list(pool.map(lambda job: _write_crop(out / f"{job[1].id}.png", *job), jobs))

    store.write_arrays(out / CONTOURS_FILE, **contours)
    doc = {
        "version": FORMAT_VERSION,
        store.INPUTS: store.inputs(puzzle, out / CONTOURS_FILE),
        "dpi": puzzle.dpi,
        "scans": {
            r.tray: {
                "background": r.background,
                "threshold": r.threshold,
                "fingerprint": r.fingerprint,
            }
            for r in results
        },
        "rim": asdict(rim) if rim else None,
        "rim_settings": _settings_doc(puzzle),
        "edge": edge,
        "pieces": meta,
        # Their numbers are not given to other pieces.
        "gone": _gone(old, results),
    }
    store.write_json(out / PIECES_FILE, doc, indent=1)


def _gone(old: dict, results: list[ScanResult]) -> list[dict]:
    """Entries of earlier pieces that were not found this time."""
    now = {piece.id for result in results for piece in result.pieces}
    # Numbers of a replaced scan have started again.
    replaced = {
        r.tray
        for r in results
        if old["scans"].get(r.tray, {}).get("fingerprint", r.fingerprint) != r.fingerprint
    }
    entries = {e["id"]: e for e in [*old.get("gone", []), *old["pieces"]]}
    return [e for e in entries.values() if e["id"] not in now and e["tray"] not in replaced]


def _is_crop(path: Path, entry: dict) -> bool:
    """Whether the file still is the crop of this piece, and not a picture with the same name."""
    if path.is_symlink() or not path.is_file():
        return False
    try:
        info = images_mod.image_info(path)
    except PuzzleError:
        return False
    return info.mode == "RGBA" and (info.width, info.height) == tuple(entry["bbox"][2:])


def _settings_doc(puzzle: Puzzle) -> dict:
    # As it looks after reading it back.
    return json.loads(json.dumps(asdict(puzzle.rim)))


def outdated(puzzle: Puzzle) -> str | None:
    """Why the stored pieces do not match the settings, None if they do."""
    path = puzzle.pieces_dir / PIECES_FILE
    if not path.exists():
        return None
    doc = store.read_json(path, "segment")
    if "unfinished" in doc:
        return "'segment' was interrupted"
    if doc.get("dpi", puzzle.dpi) != puzzle.dpi:
        return "dpi in puzzle.toml has changed since the pieces were cut out"
    if "rim_settings" not in doc:
        return "the pieces were cut out before cut edges were removed"
    # Settings added since then had no effect.
    stored, now = {**asdict(RimSettings()), **doc["rim_settings"]}, _settings_doc(puzzle)
    # What counts is the outline that was used, whoever chose it.
    stored["edge"] = doc.get("edge", stored["edge"])
    if now["edge"] == "auto":
        now["edge"] = stored["edge"]
    if stored != now:
        return "[rim] in puzzle.toml has changed since the pieces were cut out"
    return None


def _write_crop(path: Path, img: np.ndarray, piece: Piece) -> None:
    """RGBA crop; alpha is the motif polygon rasterized with anti-aliasing."""
    x, y, w, h = piece.bbox
    crop = img[y : y + h, x : x + w]
    alpha = np.zeros((h, w), np.uint8)
    shift = 4
    outline = piece.contour if piece.motif is None else piece.motif
    pts = np.round(outline * (1 << shift)).astype(np.int32)
    cv2.fillPoly(alpha, [pts], 255, lineType=cv2.LINE_AA, shift=shift)
    bgra = cv2.cvtColor(crop, cv2.COLOR_BGR2BGRA) if crop.ndim == 3 else cv2.merge([crop] * 4)
    bgra[:, :, 3] = alpha
    images_mod.write(path, bgra)


def load(puzzle: Puzzle) -> list[Piece]:
    out = puzzle.pieces_dir
    doc = store.read_json(out / PIECES_FILE, "segment")
    if "unfinished" in doc:
        raise PuzzleError("'segment' was interrupted, run it again")
    doc = store.read_json(out / PIECES_FILE, "segment", (FORMAT_VERSION,))
    store.check(puzzle, out / PIECES_FILE, doc)
    contours = store.read_arrays(out / CONTOURS_FILE, "segment")
    known = {f.name for f in fields(Piece)}  # older files have more
    return [
        Piece(
            **{
                k: tuple(v) if k in ("bbox", "centroid") else v
                for k, v in entry.items()
                if k in known
            },
            contour=contours[entry["id"]],
        )
        for entry in doc["pieces"]
    ]


def write_debug(puzzle: Puzzle, result: ScanResult, img: np.ndarray) -> Path:
    """Scan with contours (green), motif outlines (magenta) and piece ids, upscaled."""
    scale = max(1, round(2000 / max(img.shape[:2])))
    canvas = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    shift = 4
    for piece in result.pieces:
        x, y, _, _ = piece.bbox
        for outline, color in ((piece.contour, (0, 255, 0)), (piece.motif, (255, 0, 255))):
            if outline is None:
                continue
            pts = (outline + (x, y) + 0.5) * scale - 0.5
            pts = np.round(pts * (1 << shift)).astype(np.int32)
            cv2.polylines(canvas, [pts], True, color, 1, cv2.LINE_AA, shift)
        cx, cy = (np.array(piece.centroid) * scale).astype(int)
        for color, thickness in (((0, 0, 0), 5), ((255, 255, 255), 2)):
            cv2.putText(
                canvas, piece.id, (cx - 30, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, thickness
            )
    out = puzzle.pieces_dir / DEBUG_DIR
    path = out / f"{result.tray}.png"
    images_mod.write(path, canvas)
    return path


def read_scan(scan: Scan) -> np.ndarray:
    img = cv2.imread(str(scan.path), cv2.IMREAD_COLOR)
    if img is None:
        raise PuzzleError(f"cannot read {scan.path}")
    return img
