"""Files with the results of the steps.

Every result remembers the files it was made from by their fingerprints. If one of them has changed
since then, loading the result fails and names the step to run again, instead of mixing results
that do not belong together. Results without fingerprints (from older versions) are accepted.
"""

import hashlib
import json
import zipfile
import zlib
from collections.abc import Collection
from pathlib import Path

import numpy as np

from pazurushi.puzzle import Puzzle, PuzzleError

INPUTS = "inputs"

# The command that writes a file.
STEPS = {
    "pieces/contours.npz": "segment",
    "pieces/pieces.json": "segment",
    "pieces/sides.json": "sides",
    "work/twins.json": "match",
    "work/matches.json": "match",
    "work/scores.json": "score",
    "work/reference_cells.npz": "locate",
    "work/reference.json": "locate",
    "work/solution.json": "solve",
}


def replace_file(path: Path, write) -> None:
    """``write(f)`` fills the file, which appears only when it is complete; a symlink is replaced,
    not followed."""
    part = path.with_name(f".{path.name}.part")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with part.open("wb") as f:
            write(f)
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def _write(path: Path, write) -> None:
    try:
        replace_file(path, write)
    except OSError as e:
        raise PuzzleError(f"cannot write {path}: {e}") from None


def write_json(path: Path, doc: dict, indent: int | None = None) -> None:
    data = json.dumps(doc, indent=indent).encode()
    _write(path, lambda f: f.write(data))


def write_arrays(path: Path, **arrays: np.ndarray) -> None:
    _write(path, lambda f: np.savez_compressed(f, **arrays))


def read_json(path: Path, command: str, versions: Collection[int] | None = None) -> dict:
    """The document written by ``command``, in one of the format ``versions``."""
    try:
        doc = json.loads(path.read_bytes())
    except FileNotFoundError:
        raise PuzzleError(f"{path} not found (run 'pazurushi {command}' first)") from None
    except (OSError, ValueError) as e:
        raise PuzzleError(f"cannot read {path} (run 'pazurushi {command}' again): {e}") from None
    if not isinstance(doc, dict):
        raise PuzzleError(f"cannot read {path} (run 'pazurushi {command}' again)")
    if versions is not None and doc.get("version") not in versions:
        raise PuzzleError(
            f"{path}: unsupported format version {doc.get('version')} "
            f"(run 'pazurushi {command}' again)"
        )
    return doc


def read_arrays(path: Path, command: str) -> dict[str, np.ndarray]:
    try:
        with np.load(path) as f:
            return dict(f)
    except FileNotFoundError:
        raise PuzzleError(f"{path} not found (run 'pazurushi {command}' first)") from None
    except (OSError, ValueError, EOFError, zipfile.BadZipFile, zlib.error) as e:
        raise PuzzleError(f"cannot read {path} (run 'pazurushi {command}' again): {e}") from None


def _name(puzzle: Puzzle, path: Path) -> str:
    """Relative to the puzzle if possible, so that its directory may be moved."""
    return (
        path.relative_to(puzzle.root).as_posix() if path.is_relative_to(puzzle.root) else str(path)
    )


def _fingerprint(path: Path) -> str | None:
    try:
        with path.open("rb") as f:
            return hashlib.file_digest(f, "blake2b").hexdigest()[:32]
    except OSError:
        return None


def inputs(puzzle: Puzzle, *paths: Path) -> dict[str, str]:
    """Fingerprints of the files a result is made from, in the order of the steps."""
    found = {_name(puzzle, path): _fingerprint(path) for path in paths}
    return {name: value for name, value in found.items() if value is not None}


def is_input(puzzle: Puzzle, doc: dict, path: Path) -> bool:
    """Whether the result was made from this file; also true if that is not known."""
    return INPUTS not in doc or _name(puzzle, path) in doc[INPUTS]


def check(puzzle: Puzzle, path: Path, doc: dict) -> None:
    """Raise ``PuzzleError`` if the result was made from other files than those there are now.
    Files that are gone are not needed any more, or are missed by whoever reads them."""
    stored = doc.get(INPUTS, {})
    now = {name: _fingerprint(puzzle.root / name) for name in stored}
    changed = [name for name in stored if now[name] not in (None, stored[name])]
    if not changed:
        return
    # The files between the changed one and this one are out of date as well: start with them.
    names = list(stored)
    between = [name for name in names[names.index(changed[0]) + 1 :] if name not in changed]
    step = next((STEPS[name] for name in between if name in STEPS), STEPS[_name(puzzle, path)])
    raise PuzzleError(
        f"{path} was made from a different {changed[0]}: run 'pazurushi {step}' and the steps "
        "after it again"
    )
