"""Piece images for display."""

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QImage, QPainterPath, QPixmap, QPolygonF, QTransform

from pazurushi.assemble import Pose, upright_angle
from pazurushi.segment import Piece
from pazurushi.sides import PieceSides

# Median side length of a piece in the reduced images, px. Full scans of a large puzzle would need
# gigabytes.
SIDE_PX = 120


def _read_reduced(path: Path, scale: float) -> QImage:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        return QImage()
    # Premultiplied before scaling, or the scan background shines through at the edges.
    alpha = image[:, :, 3:].astype(np.float32) / 255.0
    image[:, :, :3] = np.round(image[:, :, :3] * alpha)
    if scale < 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = image.shape[:2]
    fmt = QImage.Format.Format_ARGB32_Premultiplied
    return QImage(image.data, w, h, image.strides[0], fmt).copy()


# By how much the drawn outline may be off, px of the scan. A tenth of the points is enough for it.
OUTLINE_ERROR = 0.5


def outline(piece: Piece) -> QPainterPath:
    """Closed contour in crop coordinates."""
    contour = np.asarray(piece.contour, np.float32)
    points = cv2.approxPolyDP(contour[:, None], OUTLINE_ERROR, True)[:, 0].tolist()
    path = QPainterPath()
    path.addPolygon(QPolygonF([QPointF(x, y) for x, y in points]))
    path.closeSubpath()
    return path


def pose_transform(pose: Pose) -> QTransform:
    m = pose.matrix()
    return QTransform(m[0, 0], m[1, 0], m[0, 1], m[1, 1], m[0, 2], m[1, 2])


class PiecePixmaps:
    """Reduced images of all pieces, loaded at once."""

    def __init__(self, folder: Path, pieces: dict[str, Piece], sides: dict[str, PieceSides]):
        self.sides = sides
        length = float(np.median([s.length for ps in sides.values() for s in ps.sides]))
        self.scale = min(1.0, SIDE_PX / length)
        ids = list(pieces)
        with ThreadPoolExecutor() as pool:
            images = pool.map(lambda pid: _read_reduced(folder / f"{pid}.png", self.scale), ids)
            # Pixmaps may only be made in the GUI thread.
            self._pixmaps = {
                pid: QPixmap.fromImage(image) for pid, image in zip(ids, images, strict=True)
            }

    def __getitem__(self, piece: str) -> QPixmap:
        return self._pixmaps[piece]

    def laid_out(self, piece: str, rotation: int) -> QPixmap:
        """The piece turned as it has to be put down."""
        angle = math.degrees(upright_angle(self.sides[piece], rotation))
        smooth = Qt.TransformationMode.SmoothTransformation
        return self[piece].transformed(QTransform().rotate(angle), smooth)
