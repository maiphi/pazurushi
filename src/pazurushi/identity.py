"""Which piece a name means.

Names are numbers in a scan. After another scan or other settings of ``segment`` the same name can
belong to another piece, or a side can have another number. What was decided or measured for the
pieces by name (the session, the ground truth) is therefore stored with their places."""

import math
from collections.abc import Collection, Iterable

from pazurushi import segment
from pazurushi.puzzle import Puzzle
from pazurushi.sides import PieceSides

# Largest move of a piece in its scan, relative to the distance from its middle to a corner.
SAME_PLACE = 0.25


def places(
    puzzle: Puzzle, pieces: Iterable[segment.Piece], all_sides: Iterable[PieceSides]
) -> dict:
    """Per scan its fingerprint, and per piece its centroid and first corner, to which the
    rotations refer. Sides or pieces with another number are noticed."""
    scans = segment.scan_fingerprints(puzzle)
    corner = {ps.id: ps.corners[0] for ps in all_sides}
    out: dict = {}
    for p in pieces:
        if p.id not in corner:
            continue
        scan = out.setdefault(p.tray, {"scan": scans.get(p.tray, ""), "pieces": {}})
        first = corner[p.id] + p.bbox[:2]
        scan["pieces"][p.id] = [round(float(v), 1) for v in (*p.centroid, *first)]
    return out


def changed(before: dict, now: dict, used: Collection[str]) -> list[str]:
    """The used pieces that are not the same any more (see ``places``)."""
    out = []
    for tray, scan in before.items():
        other = now.get(tray, {"scan": "", "pieces": {}})
        replaced = scan["scan"] and other["scan"] and scan["scan"] != other["scan"]
        for pid in scan["pieces"].keys() & used:
            x, y, cx, cy = scan["pieces"][pid]
            u, v, cu, cv = other["pieces"].get(pid, [math.inf] * 4)
            tolerance = SAME_PLACE * math.dist((x, y), (cx, cy))
            if (
                replaced
                or max(math.dist((x, y), (u, v)), math.dist((cx, cy), (cu, cv))) > tolerance
            ):
                out.append(pid)
    return sorted(out)


def check_places(places: dict) -> None:
    """Raise if this is not what ``places`` returns."""
    for scan in places.values():
        if not isinstance(scan["scan"], str):
            raise ValueError("invalid fingerprint of a scan")
        for at in scan["pieces"].values():
            if len([float(v) for v in at]) != 4:
                raise ValueError("the place of a piece needs 4 numbers")
