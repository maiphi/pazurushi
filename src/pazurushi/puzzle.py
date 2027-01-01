"""Puzzle directory layout and metadata (``puzzle.toml``).

A puzzle directory contains the scans, the reference image and everything derived from them::

    <puzzle>/
      puzzle.toml     # metadata, see Puzzle
      <scans>         # one image per tray, located via glob patterns in puzzle.toml
      <reference>     # scanned box image
      pieces/         # segmentation results
      ground_truth/   # solved-puzzle scans and piece-to-cell assignment
      work/           # matching results, solver state

Each scan corresponds to one physical tray; the tray id is the scan's file stem.
"""

import json
import math
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

PUZZLE_FILE = "puzzle.toml"
IMAGE_SUFFIXES = frozenset({".png", ".tif", ".tiff"})
MM_PER_INCH = 25.4
# Names of the puzzle edges in puzzle.toml; the index is the direction used everywhere else.
EDGES = ("top", "right", "bottom", "left")


class PuzzleError(Exception):
    """Invalid or inconsistent puzzle directory."""


@dataclass(frozen=True)
class Scan:
    tray: str
    path: Path


@dataclass(frozen=True)
class RimSettings:
    """Table ``[rim]``: removal of the visible cut edges (``rim``). None: measured."""

    remove: bool = True
    taper_mm: float | None = None
    # x and y
    shift_mm: tuple[float, float] | None = None
    parallax: tuple[float, float] | None = None
    margin_mm: float | None = None
    # Contours for matching: "cut" (outline minus the regular rim), "print" (edge of the printed
    # surface, found by colour; for frayed cuts, see ``print_edge``) or "auto" (the better one, see
    # ``edge_choice``).
    edge: str = "auto"
    # Cut off fibres and flakes that stick out of the outlines (``fluff``).
    remove_fluff: bool = True


@dataclass(frozen=True)
class MatchingSettings:
    """Table ``[matching]``: what ``match`` and ``score`` learn from the puzzle itself."""

    # Average the outlines of pieces cut by a repeated die pattern (``twins``).
    twins: bool = True
    # Learn from certain seams what differences along a seam are normal (``seam_profile``).
    learn: bool = True
    # Rounds in which closed loops of four pieces confirm their seams (``loops``). 0: off.
    loops: int = 8
    # The straight sides of neighbouring border pieces have to be on one line (``border``).
    border: bool = True


@dataclass(frozen=True)
class SolveSettings:
    """Table ``[solve]``."""

    # Start from groups of pieces that certainly belong together (``islands``).
    islands: bool = True
    # Share of the pieces the islands must bring to their place; otherwise the solver starts over
    # from the reference or a corner.
    min_share: float = 0.5
    # Move whole blocks of pieces that ended up some cells off (``displaced``).
    blocks: bool = True
    # Compare twins directly at the end (``twin_choice``).
    twins: bool = True


@dataclass(frozen=True)
class Puzzle:
    root: Path
    name: str
    piece_count: int
    dpi: float
    scans: tuple[Scan, ...]
    reference: Path | None = None
    rows: int | None = None
    cols: int | None = None
    width_mm: float | None = None
    height_mm: float | None = None
    # Edges (directions) with a straight border. The others are open: there the puzzle goes on in
    # a neighbouring segment.
    border: frozenset[int] = frozenset(range(4))
    rim: RimSettings = RimSettings()
    matching: MatchingSettings = MatchingSettings()
    solve: SolveSettings = SolveSettings()

    @property
    def pieces_dir(self) -> Path:
        return self.root / "pieces"

    @property
    def ground_truth_dir(self) -> Path:
        return self.root / "ground_truth"

    @property
    def work_dir(self) -> Path:
        return self.root / "work"

    def px_to_mm(self, px: float) -> float:
        return px * MM_PER_INCH / self.dpi

    def mm_to_px(self, mm: float) -> float:
        return mm * self.dpi / MM_PER_INCH


def load(root: Path) -> Puzzle:
    """Load and validate ``puzzle.toml`` in ``root``."""
    root = root.resolve()
    toml_path = root / PUZZLE_FILE
    try:
        # Some editors on Windows write a byte order mark.
        data = tomllib.loads(toml_path.read_bytes().decode("utf-8-sig"))
    except FileNotFoundError:
        raise PuzzleError(f"{toml_path} not found (create it with 'pazurushi init')") from None
    except tomllib.TOMLDecodeError as e:
        raise PuzzleError(f"{toml_path}: {e}") from None
    except UnicodeDecodeError:
        raise PuzzleError(f"{toml_path} is not saved as UTF-8") from None
    except OSError as e:
        raise PuzzleError(f"cannot read {toml_path}: {e.strerror}") from None

    def get(key: str, kind: type | tuple[type, ...], required: bool = True):
        value = data.get(key)
        if value is None:
            if required:
                raise PuzzleError(f"{toml_path}: missing key '{key}'")
            return None
        # bool is a subclass of int; reject it explicitly for numeric keys.
        if not isinstance(value, kind) or isinstance(value, bool):
            raise PuzzleError(f"{toml_path}: '{key}' has wrong type {type(value).__name__}")
        return value

    known = [f.name for f in fields(Puzzle) if f.name != "root"]
    for key in data:
        if key not in known:
            raise PuzzleError(f"{toml_path}: unknown key '{key}' (known: {', '.join(known)})")

    name = get("name", str)
    piece_count = get("piece_count", int)
    dpi = float(get("dpi", (int, float)))
    rows = get("rows", int, required=False)
    cols = get("cols", int, required=False)
    width_mm = get("width_mm", (int, float), required=False)
    height_mm = get("height_mm", (int, float), required=False)
    reference_rel = get("reference", str, required=False)
    scan_patterns = get("scans", list)

    if piece_count <= 0:
        raise PuzzleError(f"{toml_path}: 'piece_count' must be positive")
    if not (0 < dpi < math.inf):
        raise PuzzleError(f"{toml_path}: 'dpi' must be positive")
    for key, size in (("width_mm", width_mm), ("height_mm", height_mm)):
        if size is not None and not (0 < size < math.inf):
            raise PuzzleError(f"{toml_path}: '{key}' must be positive")
    if (rows is None) != (cols is None):
        raise PuzzleError(f"{toml_path}: 'rows' and 'cols' must be given together")
    if rows is not None and min(rows, cols) < 2:
        raise PuzzleError(f"{toml_path}: 'rows' and 'cols' must be at least 2")
    if rows is not None and rows * cols != piece_count:
        raise PuzzleError(
            f"{toml_path}: rows * cols = {rows * cols} does not match piece_count {piece_count}"
        )

    border_names = get("border", list, required=False)
    if border_names is None:
        border = frozenset(range(4))
    else:
        unknown = [name for name in border_names if name not in EDGES]
        if unknown:
            raise PuzzleError(
                f"{toml_path}: 'border' has unknown edge {unknown[0]!r} (known: {', '.join(EDGES)})"
            )
        border = frozenset(EDGES.index(name) for name in border_names)
        if len(border) < 4 and rows is None:
            raise PuzzleError(f"{toml_path}: a segment with open edges needs 'rows' and 'cols'")

    reference = None
    if reference_rel is not None:
        reference = root / reference_rel
        if not reference.is_file():
            raise PuzzleError(f"{toml_path}: reference image {reference} not found")

    scans = _resolve_scans(root, scan_patterns, toml_path, exclude=reference)

    return Puzzle(
        root=root,
        name=name,
        piece_count=piece_count,
        dpi=dpi,
        scans=scans,
        reference=reference,
        rows=rows,
        cols=cols,
        width_mm=None if width_mm is None else float(width_mm),
        height_mm=None if height_mm is None else float(height_mm),
        border=border,
        rim=_rim_settings(get("rim", dict, required=False) or {}, toml_path),
        matching=_settings(
            get("matching", dict, required=False) or {}, "matching", MatchingSettings, toml_path
        ),
        solve=_settings(
            get("solve", dict, required=False) or {}, "solve", SolveSettings, toml_path
        ),
    )


def _rim_settings(table: dict, toml_path: Path) -> RimSettings:
    def is_number(value: object) -> bool:
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        return number and math.isfinite(value)

    known = {f.name for f in fields(RimSettings)}
    values: dict = {}
    for key, value in table.items():
        if key not in known:
            raise PuzzleError(
                f"{toml_path}: [rim] has unknown key '{key}' (known: {', '.join(sorted(known))})"
            )
        if key in ("remove", "remove_fluff"):
            valid = isinstance(value, bool)
        elif key == "edge":
            valid = value in ("auto", "cut", "print")
        elif key in ("shift_mm", "parallax"):
            valid = isinstance(value, list) and len(value) == 2 and all(map(is_number, value))
            value = tuple(map(float, value)) if valid else value
        else:
            valid = is_number(value) and (value >= 0 or key == "margin_mm")
            value = float(value) if valid else value
        if not valid:
            raise PuzzleError(f"{toml_path}: [rim] '{key}' has invalid value {value!r}")
        values[key] = value
    settings = RimSettings(**values)
    if settings.edge == "print" and not settings.remove:
        raise PuzzleError(f'{toml_path}: [rim] edge = "print" has no effect with remove = false')
    return settings


def _settings(table: dict, name: str, cls: type, toml_path: Path):
    """A table of switches, counts (>= 0) and shares (0 to 1); the type of each default says which
    one it is."""
    defaults = {f.name: f.default for f in fields(cls)}
    for key, value in table.items():
        if key not in defaults:
            known = ", ".join(sorted(defaults))
            raise PuzzleError(f"{toml_path}: [{name}] has unknown key '{key}' (known: {known})")
        kind = type(defaults[key])
        if kind is bool:
            valid = isinstance(value, bool)
        elif kind is int:
            valid = isinstance(value, int) and not isinstance(value, bool) and value >= 0
        else:
            number = isinstance(value, (int, float)) and not isinstance(value, bool)
            valid = number and 0 <= value <= 1
        if not valid:
            raise PuzzleError(f"{toml_path}: [{name}] '{key}' has invalid value {value!r}")
    return cls(**table)


def _resolve_scans(
    root: Path, patterns: list, toml_path: Path, exclude: Path | None
) -> tuple[Scan, ...]:
    if not patterns or not all(isinstance(p, str) for p in patterns):
        raise PuzzleError(f"{toml_path}: 'scans' must be a non-empty list of glob patterns")

    paths: list[Path] = []
    for pattern in patterns:
        try:
            found = list(root.glob(pattern))
        except (NotImplementedError, ValueError):
            raise PuzzleError(
                f"{toml_path}: scan pattern '{pattern}' must be a path relative to {root}"
            ) from None
        matches = sorted(p for p in found if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        if not matches:
            raise PuzzleError(f"{toml_path}: scan pattern '{pattern}' matches no image")
        paths.extend(p for p in matches if p not in paths and p != exclude)
    if not paths:
        raise PuzzleError(f"{toml_path}: 'scans' matches no image but the reference")

    scans = tuple(Scan(tray=p.stem, path=p) for p in paths)
    seen: dict[str, Path] = {}
    for scan in scans:
        if scan.tray in seen:
            raise PuzzleError(
                f"{toml_path}: duplicate tray id '{scan.tray}' ({seen[scan.tray]}, {scan.path})"
            )
        seen[scan.tray] = scan.path
    return scans


def _quoted(text: str) -> str:
    """A TOML string; its escapes are those of JSON."""
    return json.dumps(text, ensure_ascii=False)


def write_template(
    root: Path,
    scans: list[str],
    reference: str | None,
    dpi: float,
    name: str | None = None,
) -> Path:
    """Write an initial ``puzzle.toml``; unknown values are left as commented placeholders."""
    toml_path = root / PUZZLE_FILE
    scan_list = ", ".join(_quoted(s) for s in scans)
    ref_line = f"reference = {_quoted(reference)}" if reference else '# reference = "reference.png"'
    dpi_text = f"{dpi:g}"
    text = f"""\
name = {_quoted(name or root.resolve().name)}
piece_count = 0  # TODO: set

# Scan resolution; must match the actual scanner setting.
dpi = {dpi_text}

# Glob patterns relative to this directory; tray id = file stem.
scans = [{scan_list}]
{ref_line}

# Optional: grid layout and finished size of the puzzle.
# rows = 0
# cols = 0
# Edges with a straight border, if this is a segment of a larger puzzle.
# border = ["top", "left"]
# width_mm = 0.0
# height_mm = 0.0

# The visible cut edges of the pieces are measured and removed by 'segment'. To adjust this, look at
# the preview of 'pazurushi rim' and set only the values that need it (it prints the measured ones).
# [rim]
# margin_mm = 0.1  # cut this much more off the motif in the piece images
# remove = false   # keep the cut edges

# What 'match' and 'score' learn from the puzzle itself. The defaults suit all puzzles so far.
# [matching]
# twins = true  # average pieces cut by a repeated die pattern
# learn = true  # learn from certain seams how the outlines differ
# loops = 8     # rounds in which closed loops of four pieces confirm their seams, 0: off
# border = true # straight sides of neighbouring border pieces have to be on one line
# [solve]
# islands = true   # start from groups of pieces that certainly belong together
# min_share = 0.5  # share of the pieces these must place, otherwise start over from a corner
# blocks = true    # move whole blocks of pieces that ended up some cells off
# twins = true     # compare pieces of the same shape directly at the end
"""
    toml_path.write_text(text, encoding="utf-8")
    return toml_path
