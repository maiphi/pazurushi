"""Where a piece lies: the scan of its tray with the piece marked."""

from collections import OrderedDict

import cv2
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPixmap, QTransform
from PySide6.QtWidgets import QGraphicsPathItem, QGraphicsPixmapItem, QGraphicsView

from pazurushi.gui.board_view import cosmetic_pen
from pazurushi.gui.pixmaps import PiecePixmaps, outline
from pazurushi.gui.views import SELECTED, ZoomView, moved_enough
from pazurushi.puzzle import Puzzle, PuzzleError
from pazurushi.segment import Piece, read_scan

# Scans kept in memory, and the size (px) to which larger ones are reduced, up to 64 MB each.
CACHED_SCANS = 4
MAX_SIZE = 4000


def load_scan(scan) -> tuple[QPixmap, tuple[int, int]]:
    """The picture, reduced if it is large, and the width and height of the scan. Read like in
    ``segment``: Qt refuses large files and ignores a stored rotation."""
    try:
        img = read_scan(scan)
    except PuzzleError:
        return QPixmap(), (0, 0)
    h, w = img.shape[:2]
    scale = min(1.0, MAX_SIZE / max(h, w))
    if scale < 1:
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    rows, cols = img.shape[:2]
    image = QImage(img.data, cols, rows, img.strides[0], QImage.Format.Format_BGR888)
    return QPixmap.fromImage(image), (w, h)


class TrayView(ZoomView):
    """Shows one tray. Pieces that are already built are dimmed: they are not there any more."""

    piece_clicked = Signal(str)

    def __init__(self, puzzle: Puzzle, pieces: dict[str, Piece], pixmaps: PiecePixmaps):
        super().__init__()
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.tray: str | None = None
        self._files = {scan.tray: scan for scan in puzzle.scans}
        self._pixmaps = pixmaps
        self._scans: OrderedDict[str, tuple[QPixmap, tuple[int, int]]] = OrderedDict()
        self._in_tray: dict[str, list[Piece]] = {tray: [] for tray in self._files}
        for piece in pieces.values():
            self._in_tray.setdefault(piece.tray, []).append(piece)
        self._image = QGraphicsPixmapItem()
        # The middle of a pixel has whole coordinates.
        self._image.setPos(-0.5, -0.5)
        self.scene().addItem(self._image)
        self._outlines: dict[str, QGraphicsPathItem] = {}
        self._press: tuple[QPointF, str | None] | None = None

    @property
    def trays(self) -> list[str]:
        return list(self._in_tray)

    def show_tray(self, tray: str) -> None:
        if tray == self.tray:
            return
        self.tray = tray
        picture, (w, h) = self._scan(tray)
        self._image.setPixmap(picture)
        if not picture.isNull():
            scale = QTransform.fromScale(w / picture.width(), h / picture.height())
            self._image.setTransform(scale)
        for item in self._outlines.values():
            self.scene().removeItem(item)
        self._outlines = {}
        for piece in self._in_tray[tray]:
            item = self.scene().addPath(outline(piece))
            item.setPos(*piece.bbox[:2])
            self._outlines[piece.id] = item
        self.scene().setSceneRect(QRectF(0, 0, w, h))
        self.show_all()

    def _scan(self, tray: str) -> tuple[QPixmap, tuple[int, int]]:
        if tray not in self._scans:
            known = tray in self._files
            self._scans[tray] = load_scan(self._files[tray]) if known else (QPixmap(), (0, 0))
            if len(self._scans) > CACHED_SCANS:
                self._scans.popitem(last=False)
        self._scans.move_to_end(tray)
        return self._scans[tray]

    def mark(self, wanted: set[str], built: set[str]) -> None:
        """Highlight the wanted pieces and dim the built ones."""
        for piece, item in self._outlines.items():
            item.setBrush(QBrush(QColor(0, 0, 0, 170)) if piece in built else QBrush())
            if piece in wanted:
                item.setPen(cosmetic_pen(SELECTED, 4.0))
                item.setZValue(2)
            else:
                item.setPen(Qt.PenStyle.NoPen)
                item.setZValue(1)

    def show_all(self) -> None:
        self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.show_all()

    def _piece_at(self, event) -> str | None:
        point = self.mapToScene(event.position().toPoint())
        for piece, item in self._outlines.items():
            if item.path().contains(item.mapFromScene(point)):
                return piece
        return None

    def mousePressEvent(self, event) -> None:
        super().mousePressEvent(event)
        if event.button() == Qt.MouseButton.LeftButton:
            self._press = (event.position(), self._piece_at(event))

    def mouseMoveEvent(self, event) -> None:
        super().mouseMoveEvent(event)
        if self._press is None or self._press[1] is None:
            return
        if moved_enough(self._press[0].toPoint(), event.position().toPoint()):
            piece, self._press = self._press[1], None
            self.drag_piece(piece, self._pixmaps[piece])

    def mouseReleaseEvent(self, event) -> None:
        super().mouseReleaseEvent(event)
        press, self._press = self._press, None
        if press is not None and press[1] is not None:
            self.piece_clicked.emit(press[1])
