"""Where a piece lies: the scan of its tray with the piece marked."""

from collections import OrderedDict

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPixmap
from PySide6.QtWidgets import QGraphicsPathItem, QGraphicsPixmapItem, QGraphicsView

from pazurushi.gui.board_view import cosmetic_pen
from pazurushi.gui.pixmaps import PiecePixmaps, outline
from pazurushi.gui.views import SELECTED, ZoomView, moved_enough
from pazurushi.puzzle import Puzzle
from pazurushi.segment import Piece

# Scans kept in memory; one is about 15 MB at 200 dpi.
CACHED_SCANS = 4


class TrayView(ZoomView):
    """Shows one tray. Pieces that are already built are dimmed: they are not there any more."""

    piece_clicked = Signal(str)

    def __init__(self, puzzle: Puzzle, pieces: dict[str, Piece], pixmaps: PiecePixmaps):
        super().__init__()
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.tray: str | None = None
        self._paths = {scan.tray: scan.path for scan in puzzle.scans}
        self._pixmaps = pixmaps
        self._scans: OrderedDict[str, QPixmap] = OrderedDict()
        self._in_tray: dict[str, list[Piece]] = {tray: [] for tray in self._paths}
        for piece in pieces.values():
            self._in_tray.setdefault(piece.tray, []).append(piece)
        self._image = QGraphicsPixmapItem()
        self._image.setOffset(-0.5, -0.5)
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
        scan = self._scan(tray)
        self._image.setPixmap(scan)
        for item in self._outlines.values():
            self.scene().removeItem(item)
        self._outlines = {}
        for piece in self._in_tray[tray]:
            item = self.scene().addPath(outline(piece))
            item.setPos(*piece.bbox[:2])
            self._outlines[piece.id] = item
        self.scene().setSceneRect(QRectF(scan.rect()))
        self.show_all()

    def _scan(self, tray: str) -> QPixmap:
        if tray not in self._scans:
            self._scans[tray] = (
                QPixmap(str(self._paths[tray])) if tray in self._paths else QPixmap()
            )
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
