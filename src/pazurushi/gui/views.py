"""Common behaviour of the board and the tray view: zoom, pan and dragging pieces."""

from PySide6.QtCore import QMimeData, QPoint, Qt
from PySide6.QtGui import QColor, QDrag, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QGraphicsScene, QGraphicsView

PIECE_MIME = "application/x-pazurushi-piece"
BACKGROUND = QColor(40, 42, 46)
SELECTED = QColor(255, 210, 0)


class ZoomView(QGraphicsView):
    """Wheel zooms at the cursor, the middle button pans."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(BACKGROUND)
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        # Panned with the mouse; without scroll bars the size does not change while fitting.
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._pan_from: QPoint | None = None

    def wheelEvent(self, event) -> None:
        factor = 1.0015 ** event.angleDelta().y()
        if 0.01 < self.transform().m11() * factor < 20.0:
            self.scale(factor, factor)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            self._pan_from = event.position().toPoint()
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._pan_from is None:
            super().mouseMoveEvent(event)
            return
        to = event.position().toPoint()
        delta, self._pan_from = to - self._pan_from, to
        for bar, d in (
            (self.horizontalScrollBar(), delta.x()),
            (self.verticalScrollBar(), delta.y()),
        ):
            bar.setValue(bar.value() - d)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            self._pan_from = None
            self.viewport().unsetCursor()
        else:
            super().mouseReleaseEvent(event)

    def drag_piece(self, piece: str, pixmap: QPixmap) -> None:
        """Blocks until the piece is dropped."""
        drag = QDrag(self)
        mime = QMimeData()
        mime.setData(PIECE_MIME, piece.encode())
        drag.setMimeData(mime)
        drag.setPixmap(pixmap)
        drag.setHotSpot(pixmap.rect().center())
        drag.exec(Qt.DropAction.MoveAction)


def moved_enough(start: QPoint, now: QPoint) -> bool:
    return (now - start).manhattanLength() >= QApplication.startDragDistance()
