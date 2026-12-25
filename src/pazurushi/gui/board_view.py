"""The puzzle: confirmed pieces solid, the solver's proposal faded."""

import math

from PySide6.QtCore import QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainterPath, QPen
from PySide6.QtWidgets import QGraphicsItem, QGraphicsPathItem, QGraphicsPixmapItem, QGraphicsView

from pazurushi.board import Cell, Placement
from pazurushi.gui.pixmaps import PiecePixmaps, outline, pose_transform
from pazurushi.gui.views import PIECE_MIME, SELECTED, ZoomView, moved_enough
from pazurushi.segment import Piece
from pazurushi.session import Session

PROPOSAL_OPACITY = 0.45
PREVIEW_OPACITY = 0.8
SURE, LIKELY = 0.99, 0.9


def confidence_color(confidence: float) -> QColor:
    """Same colours as in the debug image of the solver."""
    if math.isnan(confidence):
        return QColor(200, 200, 200)
    if confidence >= SURE:
        return QColor(0, 200, 0)
    if confidence >= LIKELY:
        return QColor(220, 220, 0)
    return QColor(255, 60, 60)


def cosmetic_pen(color: QColor, width: float, style=Qt.PenStyle.SolidLine) -> QPen:
    """A pen with the same width at every zoom."""
    pen = QPen(color, width, style)
    pen.setCosmetic(True)
    return pen


class PieceItem(QGraphicsPathItem):
    """Outline in crop coordinates with the image below it."""

    def __init__(self, piece: Piece, pixmaps: PiecePixmaps):
        super().__init__(outline(piece))
        self._image = QGraphicsPixmapItem(pixmaps[piece.id], self)
        self._image.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._image.setScale(1.0 / pixmaps.scale)
        # Contour coordinates are integer at pixel centres, pixmaps at pixel corners.
        self._image.setPos(-0.5, -0.5)
        # The outline is painted by the parent, on top of the image.
        self._image.setFlag(QGraphicsItem.GraphicsItemFlag.ItemStacksBehindParent)
        self._state: tuple | None = None

    def show_as(
        self,
        session: Session,
        cell: Cell,
        placement: Placement,
        confirmed: bool,
        previewed: bool,
        selected: bool,
    ) -> None:
        self.setVisible(True)
        step = session.steps.get(cell)
        own = step is not None and step.placement == placement
        confidence = step.confidence if own else math.nan
        # Most pieces do not change from one action to the next.
        pose = session.pose(cell, placement)
        look = (confirmed, previewed, selected, confidence_color(confidence).rgb())
        state = (pose.angle, *pose.translation, look)
        if state == self._state:
            return
        self._state = state
        self.setTransform(pose_transform(pose))
        if confirmed:
            pen, opacity, level = cosmetic_pen(QColor(20, 20, 20), 1.0), 1.0, 1
        else:
            pen = cosmetic_pen(confidence_color(confidence), 1.0)
            opacity, level = PREVIEW_OPACITY if previewed else PROPOSAL_OPACITY, 0
        if selected:
            pen, level = cosmetic_pen(SELECTED, 3.0), 2
        self.setPen(pen)
        self._image.setOpacity(opacity)
        self.setZValue(level)


class BoardView(ZoomView):
    """Works on cells: selecting, and dropping pieces on them. Changes nothing by itself."""

    selection_changed = Signal()
    piece_dropped = Signal(str, tuple)  # piece, cell

    def __init__(self, session: Session, pieces: dict[str, Piece], pixmaps: PiecePixmaps):
        super().__init__()
        self.session = session
        self.selection: set[Cell] = set()
        self.preview: tuple[Cell, Placement] | None = None
        self.show_proposals = True
        self._pieces = pieces
        self._pixmaps = pixmaps
        self._items: dict[str, PieceItem] = {}
        self._holes: dict[Cell, QGraphicsPathItem] = {}
        # Where the left button went down, the cell there and, if a drag moves it, its piece.
        self._press: tuple[QPointF, Cell | None, Placement | None] | None = None
        self._before_band: set[Cell] = set()
        self.setAcceptDrops(True)
        self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        self.rubberBandChanged.connect(self._band_changed)

    # --- drawing ---

    def refresh(self) -> None:
        """Bring the scene in line with the session, the selection and the preview."""
        session = self.session
        shown = session.placements()
        if self.preview is not None:
            cell, placement = self.preview
            # The previewed piece is shown once, on the cell in question.
            shown = {c: p for c, p in shown.items() if p.piece != placement.piece}
            shown[cell] = placement
        used = set()
        for cell, placement in shown.items():
            confirmed = session.confirmed.get(cell) == placement
            previewed = self.preview == (cell, placement)
            if not (confirmed or previewed or self.show_proposals):
                continue
            used.add(placement.piece)
            self._item(placement.piece).show_as(
                session, cell, placement, confirmed, previewed, cell in self.selection
            )
        for piece, item in self._items.items():
            if piece not in used:
                item.setVisible(False)
        self._draw_holes({c for c in session.frame.cells() if c not in shown})

    def _item(self, piece: str) -> PieceItem:
        if piece not in self._items:
            self._items[piece] = PieceItem(self._pieces[piece], self._pixmaps)
            self.scene().addItem(self._items[piece])
        return self._items[piece]

    def _draw_holes(self, cells: set[Cell]) -> None:
        for cell in self._holes.keys() - cells:
            self.scene().removeItem(self._holes.pop(cell))
        for cell in cells:
            if cell not in self._holes:
                self._holes[cell] = self.scene().addPath(outline_of(QRectF()))
            hole = self._holes[cell]
            hole.setPath(outline_of(self.cell_rect(cell)))
            chosen = cell in self.selection
            color = SELECTED if chosen else QColor(130, 130, 130)
            hole.setPen(cosmetic_pen(color, 3.0 if chosen else 1.0, Qt.PenStyle.DashLine))
            hole.setZValue(2 if chosen else 0)

    # --- cells ---

    def cell_rect(self, cell: Cell) -> QRectF:
        w, h = self.session.layout.pitch
        x, y = self.session.layout.cell_centre(cell)
        return QRectF(x - w / 2, y - h / 2, w, h)

    def cell_at(self, point: QPointF) -> Cell | None:
        """The cell whose centre is closest. Cut lines may be wavy, so the regular grid is only
        a first guess."""
        layout, frame = self.session.layout, self.session.frame
        w, h = layout.pitch
        row, col = math.floor(point.y() / h), math.floor(point.x() / w)
        best = None
        for r in range(row - 2, row + 3):
            for c in range(col - 2, col + 3):
                if frame.contains((r, c)):
                    x, y = layout.cell_centre((r, c))
                    distance = max(abs(point.x() - x) / w, abs(point.y() - y) / h)
                    if best is None or distance < best[0]:
                        best = (distance, (r, c))
        return best[1] if best is not None and best[0] < 0.75 else None

    def select(self, cells: set[Cell]) -> None:
        if cells != self.selection:
            self.selection = set(cells)
            self.selection_changed.emit()

    def show_all(self) -> None:
        w, h = self.session.layout.pitch
        rect = QRectF(0, 0, w * self.session.frame.cols, h * self.session.frame.rows)
        self.scene().setSceneRect(rect.adjusted(-2 * w, -2 * h, 2 * w, 2 * h))
        self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)

    def show_cell(self, cell: Cell) -> None:
        self.ensureVisible(self.cell_rect(cell), 80, 80)

    # --- mouse ---

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        cell = self.cell_at(self.mapToScene(event.position().toPoint()))
        additive = event.modifiers() & Qt.KeyboardModifier.ControlModifier
        self._before_band = set(self.selection) if additive else set()
        # Dragging the selected piece moves it; anywhere else a drag selects a region.
        placement = None if additive else self._draggable(cell)
        self._press = (event.position(), cell, placement)
        if placement is None:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._press is not None and self._press[2] is not None:
            start, _, placement = self._press
            if moved_enough(start.toPoint(), event.position().toPoint()):
                self._press = None
                pixmap = self._pixmaps.laid_out(placement.piece, placement.rotation)
                self.drag_piece(placement.piece, pixmap)
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        press, self._press = self._press, None
        clicked = (
            press is not None
            and event.button() == Qt.MouseButton.LeftButton
            and not moved_enough(press[0].toPoint(), event.position().toPoint())
        )
        super().mouseReleaseEvent(event)
        if clicked:
            cells = {press[1]} if press[1] is not None else set()
            self.select(self._before_band ^ cells)

    def _draggable(self, cell: Cell | None) -> Placement | None:
        """The piece on the cell if it is the only selected one."""
        if cell is None or self.selection != {cell}:
            return None
        if self.preview is not None and self.preview[0] == cell:
            return self.preview[1]
        return self.session.placement(cell)

    def _band_changed(self, rect: QRect) -> None:
        if rect.isNull():
            return
        area = self.mapToScene(rect).boundingRect()
        centre = self.session.layout.cell_centre
        inside = {c for c in self.session.frame.cells() if area.contains(QPointF(*centre(c)))}
        self.select(self._before_band | inside)

    # --- drop target ---

    def dragEnterEvent(self, event) -> None:
        self.dragMoveEvent(event)

    def dragMoveEvent(self, event) -> None:
        cell = self.cell_at(self.mapToScene(event.position().toPoint()))
        if event.mimeData().hasFormat(PIECE_MIME) and cell is not None:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event) -> None:
        cell = self.cell_at(self.mapToScene(event.position().toPoint()))
        if event.mimeData().hasFormat(PIECE_MIME) and cell is not None:
            event.acceptProposedAction()
            self.piece_dropped.emit(event.mimeData().data(PIECE_MIME).data().decode(), cell)


def outline_of(rect: QRectF):
    path = QPainterPath()
    path.addRect(rect)
    return path
